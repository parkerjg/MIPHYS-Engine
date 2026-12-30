"""Durable, lossless physical-ray TOF kernels; no source or effect weights.

One immutable bundle per physical chunk/timing model. Each compressed frame is
bounded to 64 MiB uncompressed. Publication and accounting are atomic; interrupted
chunks are regenerated, completed chunks are reusable by any later operator.
"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import time
import uuid
import zlib
import numpy as np
from miphys_cpu_recipe_store_v253 import atomic,canonical,token,lock
CONTRACT='physical-tof-kernel-v273'
PREFIX=struct.Struct('<8sQQ32s');MAGIC=b'MIPHT273'
FRAME=64*2**20;INDEX=8*2**20;HEADROOM=2*2**30

def add(metrics,name,value=1):metrics[name]=metrics.get(name,0)+value

def frames(records,op,bins):
    # Bound every frame using the maximum number of crossings in the full grid.
    step=max(1,min(256,FRAME//((op.nx+op.ny+op.nz+3)*(bins+2)*8)))
    for arrays in records:
        n=len(arrays['weight'])
        for first in range(0,n,step):
            end=min(n,first+step)
            yield {k:np.ascontiguousarray(v.reshape(n,-1)[first:end]).reshape(-1) if k in ('a','b') else np.ascontiguousarray(v[first:end]) for k,v in arrays.items()}

def signature(arrays):
    digest=hashlib.sha256()
    for name in ('a','b','weight','enter','leave'):
        a=np.ascontiguousarray(arrays[name],dtype='<f8');digest.update(name.encode());digest.update(memoryview(a).cast('B'))
    return digest.hexdigest()

def sync_directory(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

class Store:
    def __init__(self,folder,owner):
        self.folder=Path(folder);self.owner=owner
        if len(owner)!=64 or any(c not in '0123456789abcdef' for c in owner):raise ValueError('Invalid TOF cache owner')
        self.folder.mkdir(parents=True,exist_ok=True)
        for n in ('bundles','pending','locks'):(self.folder/n).mkdir(exist_ok=True)
        self.guard=self.folder/'budget.lock';self.state=self.folder/'budget.json'
        self.lease=(self.folder/('lease-'+owner)).open('a+b');fcntl.flock(self.lease,fcntl.LOCK_SH)
    def close(self):
        if self.lease:self.lease.close();self.lease=None
    def path(self,key):return self.folder/'bundles'/key[:2]/(key+'.bin')
    def read_budget(self):
        d=json.loads(self.state.read_text())
        if d.get('contract')!=CONTRACT or type(d['limitBytes']) is not int or d['limitBytes']<0 or d['committedBytes']<0:raise ValueError('Invalid TOF cache budget')
        return d
    def initialize(self,gib=None):
        if gib is not None and (type(gib) is not int or not 0<=gib<=1048576):raise ValueError('TOF kernel budget must be 0–1048576 GiB')
        with lock(self.guard):
            d=self.read_budget() if self.state.exists() else dict(contract=CONTRACT,limitBytes=64*2**30,committedBytes=0,reservations={})
            if gib is not None:d['limitBytes']=gib*2**30
            for key,r in list(d['reservations'].items()):
                if r['owner']==self.owner:continue
                with (self.folder/('lease-'+r['owner'])).open('a+b') as lease:
                    try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    final=self.path(key)
                    if final.exists():d['committedBytes']+=final.stat().st_size
                    (self.folder/'pending'/key).unlink(missing_ok=True);del d['reservations'][key]
            atomic(self.state,d)
        return {k:v for k,v in d.items() if k!='reservations'}
    def reserve(self,key,size):
        with lock(self.guard):
            d=self.read_budget();old=d['reservations'].get(key)
            if old and old['owner']!=self.owner:return False
            used=d['committedBytes']+sum(r['bytes'] for k,r in d['reservations'].items() if k!=key)
            if used+size>d['limitBytes'] or shutil.disk_usage(self.folder).free<max(0,size-(old or {}).get('bytes',0))+HEADROOM:return False
            d['reservations'][key]=dict(owner=self.owner,bytes=size);atomic(self.state,d)
        return True
    def release(self,key,size=0):
        with lock(self.guard):
            d=self.read_budget();r=d['reservations'].get(key)
            if not r or r['owner']!=self.owner or size>r['bytes']:raise ValueError('TOF reservation ownership changed')
            d['committedBytes']+=size;del d['reservations'][key];atomic(self.state,d)
    @contextlib.contextmanager
    def chunk(self,identity,metrics):
        key=token(identity);path=self.path(key)
        if path.exists():
            with Bundle(self,identity,metrics,read=True) as bundle:yield bundle
            return
        with lock(self.folder/'locks'/key[:2]):
            with Bundle(self,identity,metrics,read=path.exists()) as bundle:yield bundle

class Bundle:
    def __init__(self,store,identity,metrics,read):
        self.store=store;self.identity=identity;self.metrics=metrics;self.key=token(identity);self.path=store.path(self.key)
        self.pending=store.folder/'pending'/self.key;self.read=read;self.rows=[];self.index=0;self.f=None;self.reserved=False;self.published=False;self.done=False
    def __enter__(self):
        if self.read:
            self.f=self.path.open('rb')
            try:
                raw=self.f.read(PREFIX.size)
                if len(raw)!=PREFIX.size:raise ValueError('Truncated TOF kernel header')
                magic,offset,size,digest=PREFIX.unpack(raw);length=os.fstat(self.f.fileno()).st_size
                if magic!=MAGIC or offset<PREFIX.size or not 0<size<=INDEX or offset+size!=length:raise ValueError('Invalid TOF kernel index bounds')
                self.f.seek(offset);raw=self.f.read(size)
                if hashlib.sha256(raw).digest()!=digest:raise ValueError('TOF kernel index checksum mismatch')
                doc=json.loads(raw)
                if doc.get('contract')!=CONTRACT or doc['identity']!=self.identity:raise ValueError('TOF kernel identity mismatch')
                self.rows=doc['frames'];end=PREFIX.size
                for row in self.rows:
                    pos,packed,n,segments,bins,sha,geo=row
                    if pos!=end or not 0<packed<=FRAME+65536 or not 1<=n<=256 or not 3<=bins<=129 or not 0<=segments*(bins+2)*8<=FRAME:raise ValueError('Invalid TOF kernel frame bounds')
                    end+=packed
                if end!=offset:raise ValueError('Incomplete TOF kernel bundle')
                add(self.metrics,'tofKernelChunkHits')
            except BaseException:self.f.close();raise
        else:
            self.reserved=self.store.reserve(self.key,PREFIX.size+INDEX)
            if self.reserved:
                try:self.f=self.pending.open('xb');self.f.write(b'\0'*PREFIX.size)
                except BaseException:self.store.release(self.key);raise
            else:add(self.metrics,'tofKernelChunkBypasses')
        return self
    def frame(self,arrays,plan,bins,edges,sigma):
        geo=signature(arrays);n=len(arrays['weight']);tick=time.perf_counter()
        if self.read:
            if self.index>=len(self.rows):raise ValueError('TOF kernel has too few frames')
            pos,packed,rays,segments,stored_bins,sha,expected=self.rows[self.index]
            if (rays,stored_bins,expected)!=(n,bins,geo):raise ValueError('TOF kernel physical-ray signature changed')
            self.f.seek(pos);blob=self.f.read(packed)
            expected_size=(n+1)*8+segments*(bins+2)*8
            dec=zlib.decompressobj();raw=dec.decompress(blob,expected_size+1)
            if len(raw)!=expected_size or not dec.eof or dec.unused_data or dec.unconsumed_tail or hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('TOF kernel payload checksum/length mismatch')
            ptr=np.frombuffer(raw,dtype='<u8',count=n+1);data=np.frombuffer(raw,dtype='<f8',offset=(n+1)*8).reshape(segments,bins+2)
            add(self.metrics,'tofKernelReadBytes',packed)
        else:
            ptr,data=plan.build_timing(bins,edges,sigma)
            add(self.metrics,'tofKernelWeightsBuilt',int(len(data)*bins))
            if self.f:
                # Lossless compression only: no bin pruning, fitting, or quantization.
                digest=hashlib.sha256();codec=zlib.compressobj(1);parts=[]
                for a in (ptr,data):
                    buf=memoryview(a.reshape(-1)).cast('B')
                    for start in range(0,len(buf),4*2**20):
                        part=buf[start:start+4*2**20];digest.update(part);parts.append(codec.compress(part))
                parts.append(codec.flush());blob=b''.join(parts);pos=self.f.tell()
                if not self.store.reserve(self.key,pos+len(blob)+INDEX):
                    self.f.close();self.f=None;self.pending.unlink(missing_ok=True);self.store.release(self.key);self.reserved=False
                    add(self.metrics,'tofKernelChunkBypasses')
                else:
                    self.f.write(blob);self.rows.append([pos,len(blob),n,len(data),bins,digest.hexdigest(),geo])
                    add(self.metrics,'tofKernelRawBytes',(n+1)*8+data.nbytes)
        self.index+=1
        add(self.metrics,'tofKernelSeconds',time.perf_counter()-tick)
        plan.attach_timing((ptr,data),bins,edges,sigma)
    def finish(self):
        if self.read:
            if self.index!=len(self.rows):raise ValueError('TOF kernel frame interval incomplete')
        elif self.f:
            raw=canonical(dict(contract=CONTRACT,identity=self.identity,frames=self.rows))
            if len(raw)>INDEX:raise ValueError('TOF kernel index exceeds bound')
            offset=self.f.tell();self.f.write(raw);self.f.seek(0);self.f.write(PREFIX.pack(MAGIC,offset,len(raw),hashlib.sha256(raw).digest()));self.f.flush();os.fsync(self.f.fileno());self.f.close();self.f=None
            self.path.parent.mkdir(exist_ok=True);os.replace(self.pending,self.path);self.published=True;sync_directory(self.path.parent);sync_directory(self.store.folder/'bundles')
            self.store.release(self.key,offset+len(raw));self.reserved=False
            add(self.metrics,'tofKernelChunkBuilds');add(self.metrics,'tofKernelWrittenBytes',offset+len(raw))
        self.done=True
    def __exit__(self,*exc):
        if self.f:self.f.close()
        if self.reserved and not self.published:self.pending.unlink(missing_ok=True);self.store.release(self.key)
        if not exc[0] and not self.done:raise ValueError('TOF kernel transaction was not finished')

def admission(folder,owner,gib=None):
    store=Store(folder,owner)
    try:budget=store.initialize(gib)
    finally:store.close()
    return dict(folder=str(folder),owner=owner,budget=budget,frameWorkspaceBytes=256*2**20,contract=CONTRACT)

def summarize(root,total_chunks=None,force=False):
    """Read only this run's bounded worker reports, at most once per 30 seconds."""
    root=Path(root);target=root/'tof-kernel-report-v273.json';config=root/'directional-cpu-v257.json'
    if not config.exists():return
    doc=json.loads(config.read_text());cache=doc.get('tofKernelCache')
    if not force and target.exists() and time.time()-target.stat().st_mtime<30 and json.loads(target.read_text()).get('attempt')==doc.get('owner'):return
    if not cache:return
    totals={};files=0
    names=('tofKernelChunkHits','tofKernelChunkBuilds','tofKernelChunkBypasses','tofKernelWrittenBytes','tofKernelReadBytes','tofKernelRawBytes','timingWeightsComputed','timingCachedSegmentsUsed')
    for path in (root/'cpu-profiles-v257').glob('*.json'):
        p=json.loads(path.read_text())
        if p.get('attempt')!=doc['owner']:continue
        files+=1
        for name in names:totals[name]=totals.get(name,0)+p.get(name,0)
    budget=json.loads((Path(cache['folder'])/'budget.json').read_text())
    result=dict(contract=CONTRACT,attempt=doc['owner'],updatedAt=time.time(),workerReports=files,cacheFolder=cache['folder'],budgetGiB=budget['limitBytes']/2**30,committedGiB=budget['committedBytes']/2**30,**totals,
        scope='Reusable physical timing kernels; chunk applications may repeat across subsets and iterations. Source-dependent primary projection cache reported separately.')
    if total_chunks and totals.get('tofKernelChunkBuilds'):
        result['estimatedFullKernelGiB']=totals['tofKernelWrittenBytes']/totals['tofKernelChunkBuilds']*total_chunks/2**30
        result['estimateScope']='Extrapolated from newly completed chunks; chunk sizes can vary. Not a reservation or final size.'
    if totals.get('tofKernelChunkBypasses'):result['warning']='Timing cache budget or free-space limit reached. Completed chunks remain cached; uncached chunks are calculated again until the budget/space is increased.'
    atomic(target,result)
