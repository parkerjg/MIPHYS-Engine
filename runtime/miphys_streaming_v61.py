"""Bounded, exact CSR row batches and subset packet I/O.

All coefficients remain float64 in their original row/voxel order. A row larger
than the buffer is read in pieces by the existing projector; its complete forward
sum is obtained before the backprojection ratio is evaluated.
"""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import uuid
import numpy as np

ENTRIES = 262144
ROWS = 65536
HEADER = 4096
VERIFIED = set()
IO_READ_BYTES = 0
IO_WRITE_BYTES = 0


def guarded(gate):
    return gate if gate is not None else contextlib.nullcontext()


def plan(request, op):
    """Conservative node-wide budget, including parent/IPC copies and page cache.

    No term is proportional to the coefficient count of a whole chunk. Pair
    vectors remain resident, and are explicitly accounted for. 30% is left for
    filesystem cache, allocator overhead and non-worker runtime overhead.
    """
    memory = int(request.get('memoryGbPerNode', 128) * 1024**3)
    if os.environ.get('SLURM_MEM_PER_NODE'):
        memory = min(memory, int(os.environ['SLURM_MEM_PER_NODE']) * 1024**2)
    requested = int(request['workers'])
    cpus = min(requested, int(os.environ.get('SLURM_CPUS_PER_TASK', requested)))
    nodes = int(request.get('nodes', 1))
    available_chunks = max(1, math.ceil(len(op.chunks)/nodes))
    image = max(int(np.prod(op.shape)), op.nx*op.ny*op.nz)*8
    pairs = max((int(c['pairs']) for c in op.chunks), default=0)
    directional_state=int(getattr(op,'manifest',{}).get('compactDirectional',{}).get('workerStateBytes',0))
    directional_memory=max(1024**3,directional_state*12+384*1024**2) if directional_state else 0
    optimized = bool(getattr(op,'manifest',{}).get('compactDirectional'))
    cpu_auxiliary = cpu_coordinator = 0
    if optimized:
        from miphys_directional_cpu_v193 import AUXILIARY_BYTES, COORDINATOR_BYTES
        cpu_auxiliary, cpu_coordinator = AUXILIARY_BYTES, COORDINATOR_BYTES
    shared_recipe = getattr(op,'_cpu257',None) is not None
    fast_recipe = shared_recipe or getattr(op,'_cpu253',None) is not None
    if fast_recipe:
        from miphys_directional_cpu_v253 import AUXILIARY_BYTES as RECIPE_BYTES
        cpu_auxiliary += RECIPE_BYTES
    packed_read_cache=256*1024**2
    if getattr(op,'compact_pipeline_v301',False):directional_memory+=512*1024**2
    if getattr(op,'shared_ab6',False):
        directional_memory+=op.ab6_bytes
    common = packed_read_cache + 256*1024**2 + ENTRIES*192 + pairs*192 + directional_memory + cpu_auxiliary
    if (shared_recipe or getattr(op,'compact_pipeline_v301',False)) and request.get('tofModel'):
        common += pairs*(int(request['tofModel']['settings']['binCount'])+2)*32
    subsets = int(request.get('subsets', 1)) if request['kind']=='reconstruction' else 1
    fixed = 1024*1024**2 + (8+4*subsets)*image + cpu_coordinator
    stages = {'projection': common+4*image}
    if request['kind']=='reconstruction':
        stages = {'sensitivity': common+(3*subsets+3)*image,
                  'update': common+6*image}
    budget = int(memory*.70)-fixed
    per_worker = max(stages.values())
    if budget < per_worker:
        raise ValueError('Insufficient node memory for one bounded worker and image buffers; increase memory per node or use a smaller image grid')
    workers = min(cpus, available_chunks, budget//per_worker)
    if workers < 1: raise ValueError('No CPU workers available in this allocation')
    reasons=[]
    if workers < requested:
        if cpus < requested: reasons.append('Slurm CPU allocation')
        if available_chunks < requested: reasons.append('available chunks per node')
        if budget//per_worker < requested: reasons.append('node memory budget')
    return dict(contract='bounded-csr-workers-v61', requestedWorkersPerNode=requested,
        allocatedCpusPerNode=cpus, workersPerNode=int(workers), readersPerNode=min(8,int(workers)),
        directionalCpuOptimization='directional-cpu-v257' if shared_recipe else 'directional-cpu-v253' if fast_recipe else 'directional-cpu-v193' if optimized else None,
        directionalCpuAuxiliaryBytesPerWorker=cpu_auxiliary, directionalCpuCoordinatorBytesPerNode=cpu_coordinator,
        coefficientEntriesPerBuffer=ENTRIES, memoryBytesPerNode=memory,
        fixedBytesPerNode=fixed, workerBudgetBytesPerNode=budget,
        estimatedBytesPerWorker=per_worker, stageBytesPerWorker=stages,
        packedReadCacheBytesPerWorker=packed_read_cache, packedWriterReserveBytesPerNode=512*1024**2, retainedGeometryBytesPerNode=0, directionalStateBytesPerWorker=directional_memory, reservedFraction=.30,
        limitReason=', '.join(reasons) or 'requested CPU workers', nodes=nodes)


def read_array(path, dtype, count, offset=0, gate=None):
    global IO_READ_BYTES
    with guarded(gate):
        with Path(path).open('rb') as f:
            f.seek(offset)
            a = np.fromfile(f, dtype=dtype, count=count)
    if len(a) != count: raise ValueError('Short projector/packet read: '+str(path))
    IO_READ_BYTES += a.nbytes
    return a


class FileSlice:
    """Bounded reads with one open handle per coefficient stream, not per block."""
    def __init__(self,path,dtype,count,offset=0,gate=None,owner=None):
        self.path=Path(path);self.dtype=np.dtype(dtype);self.count=int(count)
        self.offset=int(offset);self.gate=gate;self.nbytes=self.count*self.dtype.itemsize
        self.owner=owner;self.handle=None
    def __getitem__(self,key):
        global IO_READ_BYTES
        if not isinstance(key,slice) or key.step not in (None,1):raise ValueError('Expected a contiguous bounded slice')
        first,last,_=key.indices(self.count);count=max(0,last-first)
        owner=self.owner or self
        with guarded(self.gate):
            if owner.handle is None:owner.handle=self.path.open('rb')
            owner.handle.seek(self.offset+first*self.dtype.itemsize)
            a=np.fromfile(owner.handle,dtype=self.dtype,count=count)
        if len(a)!=count:raise ValueError('Short projector/packet read: '+str(self.path))
        IO_READ_BYTES+=a.nbytes
        return a
    def subslice(self,start,count):
        return FileSlice(self.path,self.dtype,count,self.offset+start*self.dtype.itemsize,self.gate,owner=self.owner or self)
    def close(self):
        if self.handle is not None:self.handle.close();self.handle=None
    def __del__(self):self.close()


def row_info(op, chunk, y=None, subset=0, subsets=1, offset=0, gate=None, timing=False):
    if getattr(op,'factorized',False):
        rows=np.arange(int(chunk['pairs']),dtype=np.int64)
        if y is not None:
            y=np.asarray(y)
            if y.shape!=(len(rows),) or not np.isfinite(y).all() or np.any(y<0):raise ValueError('Invalid measured projection')
            rows=rows[(y>0)&((rows+offset)%subsets==subset)]
        return dict(factorized=True,rows=rows,y=None if y is None else y[rows],readBytes=0,gate=gate)
    folder=op.root/chunk['folder']; pairs=int(chunk['pairs']); entries=int(chunk['entries'])
    for name,dtype,count in [('indptr.bin','<u8',pairs+1),('voxel.bin','<u4',entries),(op.coefficient_file,'<f8',entries)]:
        if (folder/name).stat().st_size != count*np.dtype(dtype).itemsize:
            raise ValueError('Corrupt cache file: '+str(folder/name))
    ptr=read_array(folder/'indptr.bin','<u8',pairs+1,gate=gate)
    if ptr[0]!=0 or ptr[-1]!=entries or np.any(ptr[1:]<ptr[:-1]): raise ValueError('Invalid cache row offsets')
    rows=np.arange(pairs,dtype=np.int64)
    if y is not None:
        y=np.asarray(y)
        if y.shape!=(pairs,) or not np.all(np.isfinite(y)) or np.any(y<0):raise ValueError('Invalid measured projection')
        rows=rows[(y>0)&((rows+offset)%subsets==subset)]
    sizes=ptr[rows+1]-ptr[rows]
    compact=np.zeros(len(rows)+1,dtype='<u8');np.cumsum(sizes,out=compact[1:])
    files={'voxel.bin':FileSlice(folder/'voxel.bin','<u4',entries,gate=gate),
               'length_mm.bin':FileSlice(folder/op.coefficient_file,'<f8',entries,gate=gate)}
    if timing and op.manifest.get('directionalDetectorOperator',{}).get('timing'):
        path=folder/'arrival_ps.bin'
        if path.stat().st_size!=entries*8:raise ValueError('Directional timing cache length mismatch')
        files['arrival_ps.bin']=FileSlice(path,'<f8',entries,gate=gate)
    return dict(ptr=ptr,rows=rows,compact=compact,y=None if y is None else y[rows].astype('<f8'),files=files,
        readBytes=ptr.nbytes+(0 if y is None else y.nbytes))


def batches(chunk, info, limit=ENTRIES):
    """Yield complete rows, bounded by entry count and pair count.

    An exceptional long row uses FileSlice so even that row never requires a
    full coefficient array. The existing block projector handles both forms.
    """
    if info.get('factorized'):
        # Complete measured rows see every contributing ray before a ratio is used.
        rows=info['rows']
        if len(rows):
            data=dict(chunk=dict(chunk,pairs=len(rows),_selectedRows=rows),arrays={},rowIndices=rows,readBytes=0,_directional_gate=info.get('gate'))
            if info['y'] is not None:data['y']=info['y']
            yield data
        return
    try:
        rows=info['rows']; ptr=info['ptr']; compact=info['compact']; first=0
        while first<len(rows):
            stop=min(len(rows), first+ROWS, max(first+1,int(np.searchsorted(compact,int(compact[first])+limit,side='right')-1)))
            chosen=rows[first:stop]; local=compact[first:stop+1]-compact[first]; count=int(local[-1])
            arrays={'indptr.bin':local.copy()}
            for name,source in info['files'].items():
                if count>limit:
                    start=int(ptr[chosen[0]])
                    arrays[name]=source.subslice(start,count)
                elif len(chosen)==1 or np.all(np.diff(chosen)==1):
                    arrays[name]=source[int(ptr[chosen[0]]):int(ptr[chosen[-1]+1])]
                else:
                    dest=np.empty(count,dtype=source.dtype)
                    # Coalesce nearby selected rows into bounded sequential reads.
                    begin=0
                    while begin<len(chosen):
                        start=int(ptr[chosen[begin]]); end=int(ptr[chosen[begin]+1]); endrow=begin+1
                        while endrow<len(chosen):
                            a=int(ptr[chosen[endrow]]); b=int(ptr[chosen[endrow]+1])
                            if a-end>4096 or b-start>limit:break
                            end=b;endrow+=1
                        block=source[start:end]
                        for k in range(begin,endrow):
                            a=int(ptr[chosen[k]])-start;b=int(ptr[chosen[k]+1])-start
                            dest[int(local[k]):int(local[k+1])]=block[a:b]
                        begin=endrow
                    arrays[name]=dest
            data=dict(chunk=dict(chunk,pairs=len(chosen),entries=count),arrays=arrays,
                      rowIndices=chosen,first=first,stop=stop,readBytes=12*count)
            if info['y'] is not None:data['y']=info['y'][first:stop]
            if info.get('background') is not None:data['backgroundOverFactor']=info['background'][first:stop]
            yield data
            # Do not retain the previous coefficient arrays while allocating the next.
            del data,arrays
            first=stop
    finally:
        for source in info['files'].values():source.close()


@contextlib.contextmanager
def resident(op,data):
    previous_gate=getattr(op,'_directional_gate',None);op._directional_gate=data.get('_directional_gate')
    previous=getattr(op,'_resident',None); oldblock=op.block
    op._resident=(data['chunk']['folder'],data['arrays']);op.block=min(oldblock,ENTRIES)
    try:yield
    finally:op._resident=previous;op.block=oldblock;op._directional_gate=previous_gate


def packet_stream(root,token,index,subset,op,chunk,prepare,background=None,gate=None):
    """Same immutable v1 packet format, written and read without giant arrays."""
    global IO_READ_BYTES, IO_WRITE_BYTES
    folder=Path(root)/'subset-packets-v1'/token;folder.mkdir(parents=True,exist_ok=True)
    path=folder/('%06d-%02d.bin'%(index,subset));built=False;source_reads=0
    if not path.exists():
        info=prepare();built=True;source_reads=info['readBytes']
        count=int(info['compact'][-1]);pairs=len(info['rows'])
        specs=[('indptr.bin','<u8',pairs+1),('voxel.bin','<u4',count),('length_mm.bin','<f8',count),('y','<f8',pairs)]
        if background is not None:specs.append(('backgroundOverFactor','<f8',pairs))
        meta=dict(token=token,index=index,subset=subset,chunk=dict(chunk,pairs=pairs,entries=count),arrays={})
        offset=HEADER
        for name,dtype,n in specs:
            size=n*np.dtype(dtype).itemsize
            meta['arrays'][name]=dict(dtype=dtype,shape=[n],offset=offset,bytes=size)
            offset+=size
        meta['bytes']=offset;hashes={name:hashlib.sha256() for name,_,_ in specs}
        positions={name:0 for name,_,_ in specs}
        temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
        try:
            with temp.open('w+b') as f:
                f.truncate(offset)
                def write(name,a):
                    global IO_WRITE_BYTES
                    a=np.ascontiguousarray(a);raw=memoryview(a).cast('B')
                    with guarded(gate):
                        f.seek(meta['arrays'][name]['offset']+positions[name]);f.write(raw)
                    hashes[name].update(raw);positions[name]+=len(raw);IO_WRITE_BYTES+=len(raw)
                write('indptr.bin',info['compact']);write('y',info['y'])
                for data in batches(chunk,info):
                    for name in ('voxel.bin','length_mm.bin'):
                        a=data['arrays'][name]
                        if isinstance(a,FileSlice):
                            for start in range(0,a.count,ENTRIES):write(name,a[start:start+ENTRIES])
                        else:write(name,a)
                    if background is not None:write('backgroundOverFactor',background(data['rowIndices']))
                    del data
                for name,m in meta['arrays'].items():
                    if positions[name]!=m['bytes']:raise ValueError('Incomplete subset packet')
                    m['sha256']=hashes[name].hexdigest()
                header=json.dumps(meta,separators=(',',':')).encode()
                if len(header)>HEADER-8:raise ValueError('Subset packet header overflow')
                f.seek(0);f.write(len(header).to_bytes(8,'little'));f.write(header);f.write(b'\0'*(HEADER-8-len(header)))
                f.flush();os.fsync(f.fileno())
            temp.replace(path)
        finally:
            if temp.exists():temp.unlink()
        source_reads+=12*count
        del info
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 0<n<=HEADER-8:raise ValueError('Invalid subset packet header')
        meta=json.loads(f.read(n));size=os.fstat(f.fileno()).st_size
    if meta['token']!=token or meta['index']!=index or meta['subset']!=subset or size!=meta['bytes']:
        raise ValueError('Subset packet identity/size mismatch')
    pairs=int(meta['chunk']['pairs']);entries=int(meta['chunk']['entries'])
    expected={'indptr.bin':('<u8',pairs+1),'voxel.bin':('<u4',entries),'length_mm.bin':('<f8',entries),'y':('<f8',pairs)}
    if 'backgroundOverFactor' in meta['arrays']:expected['backgroundOverFactor']=('<f8',pairs)
    if set(expected)!=set(meta['arrays']):raise ValueError('Invalid subset packet arrays')
    offset=HEADER
    for name,(dtype,count) in expected.items():
        m=meta['arrays'][name]
        if m['dtype']!=dtype or m['shape']!=[count] or m['offset']!=offset or m['bytes']!=count*np.dtype(dtype).itemsize:
            raise ValueError('Invalid subset packet layout')
        offset+=m['bytes']
        key=(str(path),name)
        if key not in VERIFIED:
            h=hashlib.sha256()
            with path.open('rb') as f:
                f.seek(m['offset']);remaining=m['bytes']
                while remaining:
                    with guarded(gate):part=f.read(min(8*1024**2,remaining))
                    if not part:raise ValueError('Short subset packet checksum read')
                    h.update(part);remaining-=len(part);IO_READ_BYTES+=len(part)
            if h.hexdigest()!=m['sha256']:raise ValueError('Subset packet checksum mismatch')
            VERIFIED.add(key)
    if offset!=size:raise ValueError('Invalid subset packet size')
    arrays={}
    for name in ('indptr.bin','y','backgroundOverFactor'):
        if name in meta['arrays']:
            m=meta['arrays'][name];arrays[name]=read_array(path,m['dtype'],m['shape'][0],m['offset'],gate)
    ptr=arrays['indptr.bin']
    if ptr[0]!=0 or ptr[-1]!=entries or np.any(ptr[1:]<ptr[:-1]):raise ValueError('Invalid packet row offsets')
    if not np.all(np.isfinite(arrays['y'])) or np.any(arrays['y']<=0):raise ValueError('Invalid positive packet values')
    info=dict(ptr=ptr,compact=ptr,rows=np.arange(pairs,dtype=np.int64),y=arrays['y'],background=arrays.get('backgroundOverFactor'),files={})
    for name in ('voxel.bin','length_mm.bin'):
        m=meta['arrays'][name];info['files'][name]=FileSlice(path,m['dtype'],entries,m['offset'],gate)
    stats=dict(packetsBuilt=int(built),diskCacheHits=int(not built),packetBytes=size,
               readBytes=source_reads,activePairs=pairs,selectedEntries=entries)
    return batches(meta['chunk'],info),stats
