#!/usr/bin/env python3
"""Distributed, order-preserving readout; one input-file reader, one block owner.

Slurm launches one rank per allocated node. Standard-library authenticated TCP
connections exchange bounded numeric messages (no pickle, MPI install, or scratch
exchange files). CPU pools use a memory-admitted subset of the per-node allocation. No physics or
floating-point reduction is changed. Each pair is added in manifest/row order.
"""
import concurrent.futures as cf
import hashlib
import io
import heapq
import queue
import json
import math
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from multiprocessing.connection import Listener, Client, wait
from types import SimpleNamespace
import miphys_native_bootstrap_v215 as native_runtime
native_runtime.restore()
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_intrinsic_psf_v93 as psf
from miphys_readout_assembly_v151 import PairReader, COMPACT, _layout

CONTRACT = 'miphys-readout-cluster-v152'
RECORD = np.dtype([('index','<u8'),('value','<f8')])
FRAME = 32*2**20


def read(path): return json.loads(Path(path).read_text())
def dump(conn, value): conn.send_bytes(json.dumps(value,allow_nan=False,separators=(',',':')).encode())
def receive(conn): return json.loads(conn.recv_bytes(4*2**20))
def write_json(path, value):
    path=Path(path); temp=path.with_suffix(path.suffix+'.pending')
    temp.write_text(json.dumps(value,allow_nan=False,indent=2));temp.replace(path)


def tune_connection(conn):
    # Small control/header frames must not incur delayed-ACK/Nagle round trips.
    with socket.socket(fileno=os.dup(conn.fileno())) as channel:
        channel.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    return conn

def tcp_client(address,authkey):return tune_connection(Client(address,authkey=authkey))
def tcp_accept(listener):return tune_connection(listener.accept())


def balanced(items, sizes, nodes):
    loads=[0]*nodes; result={}
    for key in sorted(items,key=lambda k:(-sizes[k],str(k))):
        owner=min(range(nodes),key=lambda r:(loads[r],r));result[key]=owner;loads[owner]+=sizes[key]
    return result,loads


def geometry_spec(cache, chunk):
    if chunk.get('compactRoutingV301'):
        size=chunk['compactRoutingV301']['bytes']
        return str((Path(cache)/chunk['folder']/'coordinates.npz').absolute()),0,size,size
    spec=chunk.get('factorized')
    if spec:
        name='pairs.bin' if spec['format'] in COMPACT else 'rays.bin'
        return str((Path(cache)/chunk['folder']/name).absolute()),int(spec['pairOffset']),int(spec['pairBytes']),int(chunk['files'][name]['bytes'])
    size=int(chunk['pairs'])*8
    return str((Path(cache)/chunk['folder']/'pairs.bin').absolute()),0,size,size


def plan(op, response, source, nodes, workers, budget, subsets=1, selected=None, face_filter=None, *, estimated_bins=None):
    sizes,offsets,_=_layout(response,subsets,selected,face_filter)
    blocks=[]
    for a in range(len(sizes)):
        for b in range(a+1,len(sizes)):
            if offsets[a,b]>=0:blocks.append(dict(a=a,b=b,size=int(sizes[a]*sizes[b]),offset=int(offsets[a,b])))
    owners,block_bytes=balanced(range(len(blocks)),{k:b['size']*8 for k,b in enumerate(blocks)},nodes)
    for k,b in enumerate(blocks):b.update(id=k,owner=owners[k])
    # Preflight uses the same round-robin rank ownership as the projection writer,
    # without creating placeholder scientific data or reading payload files.
    index=arrays._index(source) if estimated_bins is None else {};entries={};files={};geom={};geom_files={}
    for i,c in enumerate(op.chunks):
        name=f'{i:06d}.npy'; e=index.get(name)
        if estimated_bins is not None:
            e=dict(pack=f'estimated-rank-{i%nodes:04d}',offset=0,bytes=int(c['pairs'])*8*estimated_bins+256,sha256=None)
        elif e is None:
            path=Path(source)/name;e=dict(pack=str(path.absolute()),offset=0,bytes=path.stat().st_size,sha256=None)
        else:e={**e,'pack':str((Path(source)/e['pack']).absolute())}
        entries[str(i)]=e;files[e['pack']]=files.get(e['pack'],0)+e['bytes']
        p,off,length,total=geometry_spec(op.root,c);geom[str(i)]=dict(path=p,offset=off,bytes=length,total=total)
        geom_files.setdefault(p,{})[(off,length)]=length
    file_owners,input_bytes=balanced(files,files,nodes)
    chunk_owners={i:file_owners[e['pack']] for i,e in entries.items()}
    geo_owners,_=balanced(geom_files,{p:sum(v.values()) for p,v in geom_files.items()},nodes)
    geo_received=[0]*nodes;geo_read=[0]*nodes
    for i,g in geom.items():geo_received[chunk_owners[i]]+=g['bytes']
    for p,v in geom_files.items():geo_read[geo_owners[p]]+=sum(v.values())
    max_rows=max((int(c['pairs']) for c in op.chunks),default=0)
    # Worst-case skew: every input in a window can target the same block owner.
    # Include incoming records, stable routing copies, decoders, output and staging.
    # Full timing records can be substantially wider than scalar projections.
    # Reserve extra room for the raw record, BytesIO, decoded array and copies.
    extra_record=max((max(0,e['bytes']-8*int(op.chunks[int(i)]['pairs'])-256) for i,e in entries.items()),default=0)
    reserve=max(block_bytes,default=0)+max(geo_received,default=0)+max(geo_read,default=0)+workers*(max_rows*160+3*extra_record)+nodes*max_rows*16+2*2**30
    remaining=budget-reserve
    if remaining<=max_rows*64:raise MemoryError('Readout per-node input/decoder buffers exceed the configured memory budget')
    window=max(1,nodes*workers)
    def peak_rows(width):
        peaks=[0]*nodes
        for start in range(0,len(op.chunks),width):
            current=[0]*nodes
            for i in range(start,min(len(op.chunks),start+width)):
                current[chunk_owners[str(i)]]+=int(op.chunks[i]['pairs'])*48+max(0,entries[str(i)]['bytes']-8*int(op.chunks[i]['pairs'])-256)
            peaks=[max(a,b) for a,b in zip(peaks,current)]
        return peaks
    peak=peak_rows(window)
    while max(peak,default=0)>remaining and window>1:
        window=max(1,window//2);peak=peak_rows(window)
    if max(peak,default=0)>remaining:raise MemoryError('One readout chunk exceeds network/RAM budget')
    preload=[v+peak[r]<=remaining for r,v in enumerate(input_bytes)]
    return dict(blocks=blocks,sizes=sizes.tolist(),offsets=offsets.tolist(),projectionEntries=entries,
                projectionOwners=file_owners,chunkOwners=chunk_owners,geometry=geom,geometryOwners=geo_owners,
                windowChunks=window,preload=preload,projectionBytesByRank=input_bytes,
                geometryBytesByRank=geo_received,residentBlockBytesByRank=block_bytes,
                requestedWorkersPerNode=workers,plannedTransientBytes=reserve,memoryBudgetBytes=budget,
                memoryLimitReason=None if window==nodes*workers else 'bounded worst-case receive and decoder memory',
                extraRecordBytes=extra_record,estimatedInput=estimated_bins is not None)


def allocation_budget(budget,nodes,*,local=False,acquisition=False):
    """Use the recovery's conservative 60% ceiling on multi-node Slurm jobs."""
    if not local and os.environ.get('SLURM_MEM_PER_NODE','').isdigit():
        allocated=int(os.environ['SLURM_MEM_PER_NODE'])*2**20
        return min(int(allocated*.60),int(budget*1.5)) if nodes>1 and acquisition else min(budget,int(allocated*.60))
    return int(budget)


def adaptive_plan(op,response,source,nodes,workers,budget,subsets=1,selected=None,face_filter=None,*,estimated_bins=None):
    """Reduce decoder/accumulator threads, never truncate geometry or data."""
    requested=int(workers)
    if min(nodes,requested,budget)<1:raise ValueError('Invalid readout allocation')
    last=None
    # Admission is monotone in worker count for a fixed input layout; use binary
    # search to avoid dozens of full geometry/index planning passes.
    lo,hi=1,requested;best=None
    while lo<=hi:
        count=hi if best is None and hi==requested else (lo+hi)//2
        try:
            kw={} if estimated_bins is None else {'estimated_bins':estimated_bins}
            candidate=plan(op,response,source,nodes,count,budget,subsets,selected,face_filter,**kw)
        except MemoryError as error:
            last=error;hi=count-1
        else:
            best=(count,candidate);lo=count+1
    if best is None:raise MemoryError('Readout cannot fit even one worker per node; no readout ranks launched. '+str(last))
    count,result=best
    result['requestedWorkersPerNode']=requested;result['selectedWorkersPerNode']=count
    if count<requested:
        reason='decoder/input memory budget reduced workers from %d to %d per node'%(requested,count)
        result['memoryLimitReason']='; '.join(filter(None,(reason,result.get('memoryLimitReason'))))
    return result


class Inputs:
    def __init__(self, context, rank, report):
        self.c=context;self.rank=rank;self.report=report;self.memory={};self.handles={}
        self.stats=defaultdict(float,projectionFileOpens=0,projectionBytesRead=0,projectionReadSeconds=0);self.lock=threading.Lock()
    def _open(self,path):
        if path not in self.handles:
            self.handles[path]=os.open(path,os.O_RDONLY);self.stats['projectionFileOpens']+=1
        return self.handles[path]
    def preload(self):
        if not self.c['plan']['preload'][self.rank]:return
        paths=[p for p,r in self.c['plan']['projectionOwners'].items() if r==self.rank]
        for path in paths:
            self.report(operation='read packed projection into RAM',file=Path(path).name)
            fd=self._open(path);size=os.fstat(fd).st_size
            required=sum(e['bytes'] for e in self.c['plan']['projectionEntries'].values() if e['pack']==path)
            # Avoid reading obsolete/unreferenced portions of an append-only pack.
            if size>required*1.05:continue
            tick=time.perf_counter();buf=bytearray(size);view=memoryview(buf)
            for off in range(0,size,FRAME):
                part=os.pread(fd,min(FRAME,size-off),off)
                if len(part)!=min(FRAME,size-off):raise IOError('Short projection stream')
                view[off:off+len(part)]=part;self.stats['projectionBytesRead']+=len(part)
                self.report(operation='read packed projection into RAM',file=Path(path).name,fileBytesRead=off+len(part),fileBytesTotal=size,io=dict(self.stats))
            self.memory[path]=buf;self.stats['projectionResidentBytes']+=len(buf);self.stats['projectionReadSeconds']+=time.perf_counter()-tick
    def batch(self,indices):
        result={};byfile=defaultdict(list)
        for i in indices:byfile[self.c['plan']['projectionEntries'][str(i)]['pack']].append(i)
        for path,ids in byfile.items():
            for i in sorted(ids,key=lambda k:self.c['plan']['projectionEntries'][str(k)]['offset']):
                e=self.c['plan']['projectionEntries'][str(i)];off,n=e['offset'],e['bytes']
                if path in self.memory:raw=memoryview(self.memory[path])[off:off+n]
                else:
                    self.report(operation='read assigned projection record',chunk=i,file=Path(path).name)
                    tick=time.perf_counter();fd=self._open(path);raw=bytearray(n);view=memoryview(raw)
                    for start in range(0,n,FRAME):
                        piece=os.pread(fd,min(FRAME,n-start),off+start)
                        if len(piece)!=min(FRAME,n-start):raise IOError('Short projection record')
                        view[start:start+len(piece)]=piece
                    self.stats['projectionBytesRead']+=n;self.stats['projectionReadSeconds']+=time.perf_counter()-tick
                result[i]=raw
        return result
    def close(self):
        for fd in self.handles.values():os.close(fd)
        self.handles.clear();self.memory.clear()


class PacketReader(PairReader):
    def __init__(self,root,raw):self.root=Path(root);self.raw=raw
    def extent(self,path,offset,length,total):
        value=self.raw[(str(path.absolute()),offset,length)]
        if len(value)!=length:raise ValueError('Incorrect geometry packet length')
        return value


def send_items(conn,phase,items):
    dump(conn,dict(phase=phase,count=len(items)))
    for meta,payload in items:
        view=memoryview(payload).cast('B')
        dump(conn,dict(meta=meta,bytes=len(view),sha256=hashlib.sha256(view).hexdigest()))
        for offset in range(0,len(view),FRAME):conn.send_bytes(view[offset:offset+FRAME])


def receive_items(conn,phase):
    header=receive(conn)
    if header['phase']!=phase or not 0<=header['count']<=1_000_000:raise ValueError('Readout exchange phase/count mismatch')
    out=[]
    for _ in range(header['count']):
        h=receive(conn);n=h['bytes']
        if not isinstance(n,int) or not 0<=n<=2**34:raise ValueError('Invalid readout message size')
        data=bytearray(n);view=memoryview(data)
        for off in range(0,n,FRAME):
            part=conn.recv_bytes(min(FRAME,n-off))
            if len(part)!=min(FRAME,n-off):raise ValueError('Short readout network message')
            view[off:off+len(part)]=part
        if hashlib.sha256(view).hexdigest()!=h['sha256']:raise ValueError('Readout network checksum mismatch')
        out.append((h['meta'],data))
    return out


def exchange(peers,phase,outbound,rank):
    if not peers:return list(outbound.get(rank,[]))
    # Dedicated send/receive I/O threads prevent reciprocal large-message deadlock.
    with cf.ThreadPoolExecutor(max_workers=2*len(peers)) as pool:
        sends=[pool.submit(send_items,c,phase,outbound.get(r,[])) for r,c in peers.items()]
        receives=[pool.submit(receive_items,c,phase) for r,c in peers.items()]
        result=list(outbound.get(rank,[]))
        for f in receives:result.extend(f.result())
        for f in sends:f.result()
    return result


def read_geometry(c,rank,peers,report):
    p=c['plan'];byfile=defaultdict(dict);stats=defaultdict(float,pairFileOpens=0,pairBytesRead=0,pairReadSeconds=0)
    for i,g in p['geometry'].items():
        if p['geometryOwners'][g['path']]==rank:
            key=(g['offset'],g['bytes']);byfile[g['path']].setdefault(key,dict(total=g['total'],targets=[]))['targets'].append((int(i),p['chunkOwners'][i]))
    outbound=defaultdict(list)
    for path,extents in byfile.items():
        report(operation='read assigned geometry packets',file=Path(path).name)
        tick=time.perf_counter()
        fd=os.open(path,os.O_RDONLY)
        try:
            stats['pairFileOpens']+=1;size=os.fstat(fd).st_size
            groups=[]
            for (offset,length),info in sorted(extents.items()):
                if size!=info['total'] or min(offset,length)<0 or offset+length>size:raise ValueError('Invalid geometry packet bounds')
                if groups and groups[-1][1]==offset and offset+length-groups[-1][0]<=FRAME:
                    groups[-1][1]=offset+length;groups[-1][2].append((offset,length,info))
                else:groups.append([offset,offset+length,[(offset,length,info)]])
            for start,stop,parts in groups:
                raw=bytearray(stop-start);view=memoryview(raw)
                for off in range(start,stop,FRAME):
                    data=os.pread(fd,min(FRAME,stop-off),off)
                    if len(data)!=min(FRAME,stop-off):raise IOError('Short geometry packet')
                    view[off-start:off-start+len(data)]=data;stats['pairBytesRead']+=len(data)
                for offset,length,info in parts:
                    packet=view[offset-start:offset-start+length]
                    for i,target in info['targets']:outbound[target].append((dict(chunk=i,path=path,offset=offset,bytes=length),packet))
        finally:os.close(fd)
        stats['pairReadSeconds']+=time.perf_counter()-tick
    report(operation='exchange geometry in memory');tick=time.perf_counter()
    received=exchange(peers,'geometry',outbound,rank);stats['geometryExchangeSeconds']=time.perf_counter()-tick
    stats['geometryBytesSent']=sum(len(raw) for r,items in outbound.items() if r!=rank for _,raw in items)
    stats['geometryBytesReceived']=sum(len(raw) for _,raw in received)-sum(len(raw) for _,raw in outbound.get(rank,[]))
    packets={}
    for meta,raw in received:
        if p['chunkOwners'][str(meta['chunk'])]!=rank:raise ValueError('Misrouted geometry packet')
        packets[(meta['path'],meta['offset'],meta['bytes'])]=raw
    return packets,stats


def decode(c,i,raw,reader,response,owners,block_ids):
    tick=time.perf_counter();pairs,unique=reader.pairs(c['chunks'][i]);decoded=time.perf_counter()
    entry=c['plan']['projectionEntries'][str(i)]
    if entry['sha256'] and hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('Projection checksum mismatch')
    from miphys_compact_values_v301 import decode as decode_compact
    values=decode_compact(np.load(io.BytesIO(raw),allow_pickle=False))
    from miphys_subset_latent_v199 import decode as decode_subset
    values=decode_subset(values,pairs,response,i,c['subsets'],c['selected'])
    if c['timingBin'] is not None:values=values[:,c['timingBin']]
    if values.shape!=(len(pairs),) or not np.isfinite(values).all() or np.any(values<0):raise ValueError('Invalid projection values')
    loaded=time.perf_counter();a,b,ii,jj=response.split(pairs)
    ids=block_ids[a,b];keep=ids>=0
    ids=ids[keep];row=ii[keep]*np.asarray(c['plan']['sizes'])[b[keep]]+jj[keep];values=values[keep]
    order=np.argsort(ids,kind='stable');ids=ids[order];row=row[order];values=values[order]
    starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)] if len(ids) else np.array([0])
    byrank=defaultdict(list)
    for left,right in zip(starts[:-1],starts[1:]):byrank[int(owners[ids[left]])].append((int(ids[left]),int(left),int(right)))
    result={}
    for rank,parts in byrank.items():
        count=sum(r-l for _,l,r in parts);records=np.empty(count,dtype=RECORD);segments=[];at=0
        for block,left,right in parts:
            n=right-left;records['index'][at:at+n]=row[left:right];records['value'][at:at+n]=values[left:right]
            segments.append([block,at,n]);at+=n
        result[rank]=(dict(chunk=i,unique=unique,segments=segments),records)
    return result,dict(pairDecodeCpuWallSeconds=decoded-tick,projectionDecodeCpuWallSeconds=loaded-decoded,routingCpuWallSeconds=time.perf_counter()-loaded),len(pairs)


class BlockAccumulator:
    """One FIFO CPU owner per block; bounded standalone queue records."""
    def __init__(self,blocks,rank,workers,owned,first_seen):
        self.blocks=blocks;self.rank=rank;self.owned=owned;self.first_seen=first_seen
        self.queues=[queue.Queue() for _ in range(workers)];self.condition=threading.Condition()
        self.cpu_owner={b['id']:i%workers for i,b in enumerate(b for b in blocks if b['owner']==rank)}
        self.pending=0;self.limit=512*2**20;self.error=None;self.times=[0.]*workers
        self.threads=[threading.Thread(target=self.run,args=(k,),daemon=True) for k in range(workers)]
        for t in self.threads:t.start()
    def run(self,k):
        try:
            while True:
                item=self.queues[k].get()
                if item is None:return
                block,unique,records=item;tick=time.perf_counter();values=self.owned[block]
                if np.any(records['index']>=len(values)):raise ValueError('Readout index outside owned block')
                if unique:values[records['index']]+=records['value']
                else:np.add.at(values,records['index'],records['value'])
                self.times[k]+=time.perf_counter()-tick
                with self.condition:self.pending-=records.nbytes;self.condition.notify_all()
        except BaseException as exc:
            with self.condition:self.error=exc;self.condition.notify_all()
    def submit(self,meta,payload):
        records=np.frombuffer(payload,dtype=RECORD);i=meta['chunk']
        for block,left,length in meta['segments']:
            if not 0<=block<len(self.blocks) or self.blocks[block]['owner']!=self.rank or min(left,length)<0 or left+length>len(records):raise ValueError('Misrouted readout block')
            if block not in self.owned:self.owned[block]=np.zeros(self.blocks[block]['size'],dtype=np.float64)
            self.first_seen[block]=min(self.first_seen.get(block,i),i)
            size=length*RECORD.itemsize
            with self.condition:
                while self.pending and self.pending+size>self.limit and self.error is None:self.condition.wait(.1)
                if self.error is not None:raise self.error
                self.pending+=size
            # Copy the segment so a tiny queued view cannot retain a large packet.
            self.queues[self.cpu_owner[block]].put((block,meta['unique'],records[left:left+length].copy()))
    def finish(self):
        for q in self.queues:q.put(None)
        for t in self.threads:t.join()
        if self.error is not None:raise self.error


def ordered_exchange(peers,phase,outbound,rank,consume,first,last):
    """Merge sorted peer streams with one lookahead packet per peer, in RAM."""
    def messages(conn):
        header=receive(conn)
        if header['phase']!=phase or not 0<=header['count']<=last-first:raise ValueError('Readout exchange phase/count mismatch')
        previous=-1
        for _ in range(header['count']):
            h=receive(conn);n=h['bytes'];meta=h['meta'];chunk=meta['chunk']
            if not first<=chunk<last or chunk<=previous or not 0<=n<=2**34 or n%RECORD.itemsize:raise ValueError('Invalid ordered contribution packet')
            previous=chunk;data=bytearray(n);view=memoryview(data)
            for off in range(0,n,FRAME):
                piece=conn.recv_bytes(min(FRAME,n-off))
                if len(piece)!=min(FRAME,n-off):raise IOError('Short contribution message')
                view[off:off+len(piece)]=piece
            if hashlib.sha256(view).hexdigest()!=h['sha256']:raise ValueError('Contribution checksum mismatch')
            yield meta,data
    transferred=dict(contributionBytesSent=sum(memoryview(raw).nbytes for r,v in outbound.items() if r!=rank for _,raw in v),contributionBytesReceived=0)
    ordered={r:sorted(v,key=lambda x:x[0]['chunk']) for r,v in outbound.items()}
    with cf.ThreadPoolExecutor(max_workers=max(1,len(peers))) as pool:
        sends=[pool.submit(send_items,conn,phase,ordered.get(r,[])) for r,conn in peers.items()]
        streams={r:iter(messages(conn)) for r,conn in peers.items()};streams[rank]=iter(ordered.get(rank,[]));heap=[]
        for r,stream in streams.items():
            item=next(stream,None)
            if item is not None:heapq.heappush(heap,(item[0]['chunk'],r,item))
        previous=-1
        while heap:
            chunk,r,(meta,data)=heapq.heappop(heap)
            if chunk<=previous:raise ValueError('Duplicate/out-of-order chunk contribution')
            previous=chunk
            if r!=rank:transferred['contributionBytesReceived']+=memoryview(data).nbytes
            consume(meta,data)
            item=next(streams[r],None)
            if item is not None:heapq.heappush(heap,(item[0]['chunk'],r,item))
        for f in sends:f.result()
    return transferred


def finish_block(block,values,response):
    a,b=block['a'],block['b'];x=values.reshape(len(response.groups[a]),len(response.groups[b]))
    if not np.isfinite(x).all() or np.any(x<0):raise ValueError('Invalid accumulated readout')
    s=response.model['settings']
    y=np.asfortranarray(x) if s['tangentialFwhmMm']==0 and s['axialFwhmMm']==0 else response.apply(a,b,x)
    return block,y,float(x.sum()),float(y.sum())


def rank_main(context_path,local_rank=None):
    c=read(context_path);rank=int(os.environ['SLURM_PROCID']) if local_rank is None else local_rank
    nodes=c['nodes'];cpus=c['workers'];token=bytes.fromhex(c['token']);control=None;peers={};listener=None;inputs=None
    if not 0<=rank<nodes:raise ValueError('Invalid readout rank')
    if local_rank is None:
        if int(os.environ['SLURM_NTASKS'])!=nodes or int(os.environ.get('SLURM_CPUS_PER_TASK','0'))<cpus:raise RuntimeError('Readout Slurm resources do not match projection allocation')
    lock=threading.Lock();stats=defaultdict(float);done=0;phase='input';blocks_done=0;blocks_total=0;start=time.perf_counter();cpu=time.process_time()
    def report(**fields):
        value=dict(rank=rank,done=done,workers=cpus,phase=phase,blocksDone=blocks_done,blocksTotal=blocks_total,elapsedSec=time.perf_counter()-start);value.update(fields)
        with lock:dump(control,value)
    try:
        listener=Listener(('0.0.0.0',0),backlog=max(16,nodes),authkey=token)
        host='127.0.0.1' if c.get('local') else os.environ.get('MIPHYS_READOUT_HOST',socket.getfqdn())
        control=tcp_client(tuple(c['control']),authkey=token)
        dump(control,dict(rank=rank,host=host,port=listener.address[1]))
        endpoints=receive(control)['peers']
        for other in range(rank):
            conn=tcp_client(tuple(endpoints[other]),authkey=token);dump(conn,dict(rank=rank));peers[other]=conn
        for _ in range(rank+1,nodes):
            conn=tcp_accept(listener);other=receive(conn)['rank']
            if not rank<other<nodes or other in peers:raise ValueError('Invalid peer handshake')
            peers[other]=conn
        listener.close();listener=None
        report(operation='prepare resident detector blocks')
        response=psf.Response.load(c['cache'],c['model']);n=len(response.groups)
        blocks=c['plan']['blocks'];ids=np.full((n,n),-1,dtype=np.int64);owners=np.zeros(len(blocks),dtype=int)
        owned={};first_seen={}
        for block in blocks:
            ids[block['a'],block['b']]=block['id'];owners[block['id']]=block['owner']
        packets,io_stats=read_geometry(c,rank,peers,report);stats.update(io_stats)
        reader=PacketReader(c['cache'],packets);inputs=Inputs(c,rank,report);inputs.preload()
        window=c['plan']['windowChunks'];total=len(c['chunks'])
        with cf.ThreadPoolExecutor(max_workers=cpus) as pool:
            for first in range(0,total,window):
                last=min(total,first+window);assigned=[i for i in range(first,last) if c['plan']['chunkOwners'][str(i)]==rank]
                report(operation='read assigned projection window',windowStart=first,windowEnd=last)
                raw=inputs.batch(assigned);decode_started=time.perf_counter();futures={pool.submit(decode,c,i,raw[i],reader,response,owners,ids):i for i in assigned};outbound=defaultdict(list)
                for future in cf.as_completed(futures):
                    routed,times,pairs=future.result();i=futures[future]
                    for destination,packet in routed.items():outbound[destination].append(packet)
                    for key,value in times.items():stats[key]+=value
                    stats['pairsDecoded']+=pairs;done+=1
                    report(operation='decoded and routed chunk',chunk=i,pairsDecoded=int(stats['pairsDecoded']),timings=dict(stats),io=dict(inputs.stats))
                stats['decodeAndRouteWallSeconds']+=time.perf_counter()-decode_started
                del raw,futures
                report(operation='exchange contributions in memory',windowStart=first,windowEnd=last)
                tick=time.perf_counter();accumulator=BlockAccumulator(blocks,rank,cpus,owned,first_seen)
                traffic=ordered_exchange(peers,f'window-{first}',outbound,rank,accumulator.submit,first,last)
                for key,value in traffic.items():stats[key]+=value
                stats['exchangeAndAccumulateSeconds']+=time.perf_counter()-tick
                tick=time.perf_counter();accumulator.finish();stats['accumulationDrainSeconds']+=time.perf_counter()-tick
                stats['accumulationThreadSeconds']+=sum(accumulator.times)
                del outbound,accumulator
                report(operation='window complete',windowStart=first,windowEnd=last,timings=dict(stats),io=dict(inputs.stats))
            dest=Path(c['destination']);writer=arrays.Writer(dest,shard=f'readout-{rank}');items=[]
            try:
                keys=sorted(owned,key=lambda k:(blocks[k]['a'],first_seen[k],blocks[k]['b']));phase='output';blocks_total=len(keys)
                report(operation='apply response to owned blocks')
                # Bounded parallel response work; the single writer streams in order.
                for first in range(0,len(keys),cpus):
                    batch=keys[first:first+cpus];tick=time.perf_counter()
                    futures=[pool.submit(finish_block,blocks[k],owned[k],response) for k in batch]
                    for f in futures:
                        block,y,before,after=f.result();k=block['id'];name=psf.block_name(block['a'],block['b'])
                        at=time.perf_counter();entry=writer.save(name,y);stats['outputWriteSeconds']+=time.perf_counter()-at
                        items.append(dict(faces=[block['a'],block['b']],file=name,shape=list(y.shape),bytes=entry['bytes'],sha256=entry['sha256'],inputSum=before,outputSum=after,firstChunk=first_seen[k]))
                        del owned[k];blocks_done=len(items)
                        report(operation='write owned packed block',blocksDone=len(items),blocksTotal=len(keys))
                    stats['responseAndOutputWallSeconds']+=time.perf_counter()-tick
                report(operation='commit owned output stream');tick=time.perf_counter();writer.commit()
                if not writer.entries:arrays._atomic(dest/f'arrays-readout-{rank}.json',dict(contract=arrays.CONTRACT,arrays={}))
                stats['commitSeconds']=time.perf_counter()-tick
            finally:writer.abort()
        import resource
        result=dict(rank=rank,state='complete',workers=cpus,chunksRead=done,blocks=items,timings=dict(stats),io=dict(inputs.stats),
                    wallSeconds=time.perf_counter()-start,cpuSeconds=time.process_time()-cpu,maxRssKiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write_json(Path(c['attempt'])/f'result-{rank}.json',result)
        phase='complete';report(operation='complete',state='complete',result=result)
    except BaseException as exc:
        if control is not None:
            try:report(state='failed',operation='failed',error=str(exc))
            except Exception:pass
        raise
    finally:
        if inputs is not None:inputs.close()
        for conn in peers.values():conn.close()
        if control is not None:control.close()
        if listener is not None:listener.close()


resident_team=None


def pack(op,response,source,destination,progress=lambda x:None,subsets=1,selected=None,budget=2**30,timing_bin=None,face_filter=None,*,nodes=None,workers=None,local=False):
    nodes=int(nodes or os.environ.get('SLURM_JOB_NUM_NODES',os.environ.get('SLURM_NNODES','1')))
    workers=int(workers or os.environ.get('SLURM_CPUS_PER_TASK','1'))
    if nodes<1 or workers<1:raise ValueError('Invalid readout allocation')
    if not local and not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Distributed readout requires a Slurm allocation')
    source_path=Path(source);request_path=source_path.parent/'request.json'
    scalar_acquisition=source_path.name=='projection' and request_path.is_file() and json.loads(request_path.read_text()).get('kind')=='acquisition' and timing_bin is None
    budget=allocation_budget(budget,nodes,local=local,acquisition=scalar_acquisition)
    arrays.commit();arrays.invalidate(source)
    execution_plan=adaptive_plan(op,response,source,nodes,workers,budget,subsets,selected,face_filter)
    workers=execution_plan['selectedWorkersPerNode']
    destination=Path(destination).absolute()
    if destination.resolve()==Path(source).resolve():raise ValueError('Readout output must differ from input')
    destination.mkdir(parents=True,exist_ok=True)
    previous_packs={e['pack'] for e in arrays._index(destination).values()}
    attempt=destination.parent/('readout-attempt-v152-'+uuid.uuid4().hex);attempt.mkdir(mode=0o700)
    token=secrets.token_bytes(32);listener=Listener(('0.0.0.0',0),backlog=max(16,nodes),authkey=token)
    host='127.0.0.1' if local else os.environ.get('MIPHYS_READOUT_HOST',socket.getfqdn())
    context=dict(contract=CONTRACT,attempt=str(attempt),cache=str(Path(op.root).absolute()),source=str(Path(source).absolute()),destination=str(destination),
                 chunks=op.chunks,model=response.model,nodes=nodes,workers=workers,budget=budget,subsets=subsets,selected=selected,timingBin=timing_bin,
                 control=[host,listener.address[1]],token=token.hex(),local=local)
    context['plan']=execution_plan
    path=attempt/'context.json';write_json(path,context);path.chmod(0o600)
    script=str(Path(__file__).resolve());env=dict(native_runtime.child_environment(),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env['PYTHONPATH']=os.pathsep.join(dict.fromkeys([str(Path(script).parent)]+[p for p in sys.path if p]+env.get('PYTHONPATH','').split(os.pathsep)))
    processes=[];controls={};reports={};completed={};started=time.perf_counter();progress_count=0
    def emit(**extra):
        nonlocal progress_count
        progress_count+=1
        extra.setdefault('workerPlan',{k:execution_plan[k] for k in ('windowChunks','requestedWorkersPerNode','selectedWorkersPerNode','memoryBudgetBytes','plannedTransientBytes','memoryLimitReason')})
        saving=len(reports)==nodes and all(r.get('phase') in ('output','complete') for r in reports.values())
        input_done=sum(r.get('done',0) for r in reports.values())
        done=sum(r.get('blocksDone',0) for r in reports.values()) if saving else input_done
        total=sum(r.get('blocksTotal',0) for r in reports.values()) if saving else len(op.chunks)
        progress(dict(stage='Distributed detector readout · '+('saving blocks' if saving else 'reading and accumulating'),nodes=nodes,nodesReported=len(reports),nodesDone=len(completed),actualWorkers=nodes*workers,
                      chunksDone=done,chunksTotal=total,inputChunksRead=input_done,inputChunksTotal=len(op.chunks),
                      progressUnit='detector blocks' if saving else 'input chunks',elapsedSec=time.perf_counter()-started,
                      runtime=CONTRACT,progressEvents=progress_count,**extra))
    try:
        emit(operation='launch ranks',workerPlan={k:context['plan'][k] for k in ('windowChunks','requestedWorkersPerNode','selectedWorkersPerNode','memoryBudgetBytes','plannedTransientBytes','memoryLimitReason')})
        if resident_team is not None:
            # Execute the existing readout ranks inside the current Slurm step.
            # A second exclusive srun would wait forever for its own allocation.
            if local or nodes!=resident_team.nodes:raise RuntimeError('Inconsistent resident rank count')
            resident_team.start('readout',context=str(path))
            processes.append(resident_team)
        elif local:
            for rank in range(nodes):processes.append(subprocess.Popen(native_runtime.rank_command(script,['--local-rank',str(rank),str(path)],nodes,workers,distributed=False,env=env),env=env,start_new_session=True))
        else:
            command=native_runtime.rank_command(script,['--rank',str(path)],nodes,workers,env=env)
            processes.append(subprocess.Popen(command,env=env,start_new_session=True))
        # Accept in a thread so rank startup failures/time limits cannot hang accept().
        import queue
        arrivals=queue.Queue()
        def accept_all():
            try:
                for _ in range(nodes):
                    conn=tcp_accept(listener);hello=receive(conn);arrivals.put((conn,hello))
            except BaseException as exc:arrivals.put(exc)
        threading.Thread(target=accept_all,daemon=True).start();hello={}
        while len(controls)<nodes:
            if time.perf_counter()-started>180:raise TimeoutError('Readout rank network startup exceeded 180 seconds')
            if any(p.poll() not in (None,0) for p in processes):raise RuntimeError('Readout rank failed during startup')
            try:item=arrivals.get(timeout=.5)
            except queue.Empty:continue
            if isinstance(item,BaseException):raise item
            conn,h=item;r=h['rank']
            if not 0<=r<nodes or r in controls:raise ValueError('Duplicate/invalid readout rank')
            controls[r]=conn;hello[r]=[h['host'],h['port']]
        endpoints=[hello[r] for r in range(nodes)]
        for conn in controls.values():dump(conn,dict(peers=endpoints))
        listener.close();listener=None;live=dict(controls)
        while live:
            ready=wait(list(live.values()),timeout=.5)
            for conn in ready:
                rank=next(r for r,c in live.items() if c is conn)
                try:event=receive(conn)
                except EOFError:raise RuntimeError(f'Readout node {rank} disconnected without completion')
                if event['rank']!=rank:raise ValueError('Readout progress rank mismatch')
                reports[rank]=event
                if event.get('state')=='failed':raise RuntimeError(f"Readout node {rank}: {event.get('error')}")
                if event.get('state')=='complete':completed[rank]=event['result'];del live[rank]
                emit(operation=event.get('operation'),reportingRank=rank,rankProgress={k:v for k,v in event.items() if k!='result'})
            if any(p.poll() not in (None,0) for p in processes):raise RuntimeError('Distributed readout Slurm step failed')
        for process in processes:
            if process.wait(timeout=30):raise RuntimeError('Distributed readout exited unsuccessfully')
        items=[item for rank in range(nodes) for item in completed[rank]['blocks']]
        items.sort(key=lambda b:(b['faces'][0],b['firstChunk'],b['faces'][1]))
        if sum(r['chunksRead'] for r in completed.values())!=len(op.chunks):raise ValueError('Incomplete readout input coverage')
        names=[b['file'] for b in items]
        if len(names)!=len(set(names)):raise ValueError('Overlapping distributed readout outputs')
        before=after=0.
        for item in items:before+=item.pop('inputSum');after+=item.pop('outputSum');item.pop('firstChunk')
        if not math.isclose(before,after,rel_tol=2e-12,abs_tol=1e-10):raise ValueError('Readout count conservation failed')
        emit(operation='publish packed readout index')
        arrays.merge_shards(destination,[f'readout-{r}' for r in range(nodes)],names)
        meta=dict(contract=psf.CONTRACT,model=response.model,blocks=items,inputSum=before,outputSum=after,subset=selected,subsets=subsets)
        write_json(destination/'blocks.json',meta)
        report=dict(contract=CONTRACT,status='complete',source=str(Path(source).absolute()),cache=str(Path(op.root).absolute()),nodes=nodes,workersPerNode=workers,actualWorkers=nodes*workers,chunksRead=len(op.chunks),
                    wallSeconds=time.perf_counter()-started,progressEvents=progress_count,precision='float64; original per-pair manifest/row addition order',
                    transport='authenticated persistent TCP; numeric frames; no scratch exchange files',plan=context['plan']|{'projectionEntries':None,'geometry':None,'projectionOwners':None,'geometryOwners':None,'chunkOwners':None,'offsets':None,'blocks':None},
                    ranks=[{k:v for k,v in completed[r].items() if k!='blocks'} for r in range(nodes)])
        write_json(destination/'assembly-v152.json',report)
        current_packs={e['pack'] for e in arrays._index(destination).values()}
        for name in previous_packs-current_packs:(destination/name).unlink(missing_ok=True)
        # Successful rank receipts are consolidated above; avoid retaining a large
        # duplicate manifest and authentication token after every OSEM/TOF call.
        for r in range(nodes):(attempt/f'result-{r}.json').unlink()
        path.unlink();attempt.rmdir()
        emit(operation='complete')
        return meta
    finally:
        for process in processes:
            if process is resident_team:continue
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        for conn in controls.values():conn.close()
        if listener is not None:listener.close()


if __name__=='__main__':
    if native_runtime.launch_check(): raise SystemExit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--rank':rank_main(sys.argv[2])
    elif len(sys.argv)==4 and sys.argv[1]=='--local-rank':rank_main(sys.argv[3],int(sys.argv[2]))
    else:raise SystemExit('Expected --rank CONTEXT or --local-rank RANK CONTEXT')
