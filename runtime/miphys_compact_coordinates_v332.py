"""Parallel, restartable integer routing; shared immutable packets, 2 GiB total cap.
No response weights or subrays are generated. The v301 measured domain is exact.
"""
import contextlib, ctypes as C, fcntl, hashlib, io, json, os, threading, time
from functools import lru_cache
from pathlib import Path
import numpy as np
from miphys_projector_v2 import digest, save_json

CONTRACT='miphys-compact-coordinates-v332'
BUDGET=2*2**30
OVERHEAD=32*2**20  # manifests, receipts, progress and dispatch metadata
MIN_FREE=2*2**30

def load(path):return json.loads(Path(path).read_text())
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def decode(raw,count):
    """Read legacy delta packets or lossless v332 contiguous-key runs."""
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        if 'delta' in z:
            d=z['delta']
            if d.dtype!=np.dtype('<u8') or d.shape!=(count,):raise ValueError('Invalid coordinate deltas')
            keys=np.cumsum(d,dtype=np.uint64)
        else:
            if set(z.files)=={'runs332'}:
                values=unpack_unsigned(z['runs332'])
                if len(values)%2:raise ValueError('Invalid packed coordinate runs')
                gaps=values[::2];minus=values[1::2]
                if np.any(minus==np.iinfo(np.uint64).max):raise ValueError('Coordinate length overflow')
                length=minus+np.uint64(1)
                if np.any(gaps>np.iinfo(np.uint64).max-length) or np.any(gaps[1:]==0):raise ValueError('Invalid coordinate run gaps')
                ends=np.cumsum(gaps+length,dtype=np.uint64)
                if (len(ends) and ends[0]<length[0]) or np.any(ends[1:]<=ends[:-1]):raise ValueError('Coordinate key overflow')
                starts=ends-length
            else:
                if set(z.files)!={'start_delta','length'}:raise ValueError('Invalid coordinate packet fields')
                delta=z['start_delta'];length=z['length']
                if delta.dtype!=np.dtype('<u8') or length.dtype!=np.dtype('<u8') or delta.ndim!=1 or length.shape!=delta.shape:raise ValueError('Invalid coordinate runs')
                starts=np.cumsum(delta,dtype=np.uint64)
            # Validate before allocating the expanded scientific vector.
            if np.any(length==0) or sum(map(int,length))!=count:raise ValueError('Invalid coordinate run lengths')
            if len(starts) and (np.any(starts>np.iinfo(np.uint64).max-length) or np.any(starts[1:]<=starts[:-1]+length[:-1])):raise ValueError('Invalid coordinate run order')
            keys=np.empty(count,dtype='<u8');offset=0
            for start,size in zip(starts,length):
                size=int(size)
                for first in range(0,size,1_000_000):
                    take=min(size-first,1_000_000);keys[offset+first:offset+first+take]=np.arange(take,dtype='<u8')+start+np.uint64(first)
                offset+=size
    if len(keys)>1 and np.any(keys[1:]<=keys[:-1]):raise ValueError('Unordered coordinate keys')
    return keys

def pack_unsigned(values):
    values=np.asarray(values,dtype='<u8');width=np.ones(len(values),dtype=np.uint8)
    for shift in range(7,64,7):width+=(values>>shift)!=0
    offsets=np.r_[np.uint64(0),np.cumsum(width,dtype=np.uint64)];out=np.empty(int(offsets[-1]),dtype=np.uint8)
    for k in range(int(width.max()) if len(width) else 0):
        mask=width>k;out[offsets[:-1][mask]+k]=((values[mask]>>(7*k))&127).astype(np.uint8)|np.where(width[mask]>k+1,128,0).astype(np.uint8)
    return out

def unpack_unsigned(data):
    if data.dtype!=np.uint8 or data.ndim!=1:raise ValueError('Invalid packed coordinate integers')
    if len(data) and data[-1]&128:raise ValueError('Truncated packed coordinate integer')
    ends=np.flatnonzero((data&128)==0);starts=np.r_[0,ends[:-1]+1] if len(ends) else np.empty(0,dtype=np.int64);width=ends-starts+1
    if np.any(width>10) or np.any((width>1)&(data[ends]==0)):raise ValueError('Invalid packed coordinate integer width')
    out=np.zeros(len(ends),dtype='<u8')
    for k in range(int(width.max()) if len(width) else 0):
        mask=width>k;part=data[starts[mask]+k]&127
        if k==9 and np.any(part>1):raise ValueError('Packed coordinate integer overflow')
        out[mask]|=part.astype('<u8')<<(7*k)
    return out

def encode(starts,length):
    # Encode gaps between runs and run lengths as variable-width integers, then
    # DEFLATE. No floating point, quantization, truncation or coordinate pruning.
    starts=np.asarray(starts,dtype='<u8');length=np.asarray(length,dtype='<u8')
    gaps=starts.copy()
    if len(gaps)>1:gaps[1:]-=starts[:-1]+length[:-1]
    values=np.empty(2*len(starts),dtype='<u8');values[::2]=gaps;values[1::2]=length-1
    b=io.BytesIO();np.savez_compressed(b,runs332=pack_unsigned(values));return b.getvalue()

def runs_from_keys(keys):
    keys=np.unique(np.asarray(keys,dtype='<u8'))
    if not len(keys):return keys,keys.copy()
    cuts=np.r_[0,np.flatnonzero(np.diff(keys)!=1)+1];ends=np.r_[cuts[1:],len(keys)]
    return keys[cuts],(ends-cuts).astype('<u8')

@lru_cache(maxsize=1)
def native(path):
    lib=C.CDLL(str(path));P=C.c_void_p;U=C.c_uint64
    lib.coordinates_build332.argtypes=[U,U,P,U,P,P,U,U];lib.coordinates_build332.restype=P
    lib.coordinates_count332.argtypes=[P,P];lib.coordinates_count332.restype=U
    lib.coordinates_fill332.argtypes=[P,P,P];lib.coordinates_fill332.restype=None;lib.coordinates_free332.argtypes=[P];lib.coordinates_free332.restype=None
    lib.coordinates_error332.restype=C.c_char_p
    return lib

def support_runs(pairs,ptr,dest,n,positions,budget,library):
    pair=np.asarray(pairs,dtype='<u4').reshape(-1,2)
    remaining=budget-pair.nbytes*3-ptr.nbytes-dest.nbytes-2**20
    if remaining<=0:raise MemoryError('Incident coordinates exceed worker memory budget')
    pair=np.ascontiguousarray(pair[np.argsort(pair[:,0],kind='stable')])
    lib=native(str(library));p=lambda a:C.c_void_p(a.ctypes.data)
    handle=lib.coordinates_build332(n,positions,p(pair),len(pair),p(ptr),p(dest),len(dest),remaining)
    if not handle:raise MemoryError(lib.coordinates_error332().decode())
    try:
        count=C.c_uint64();nr=int(lib.coordinates_count332(handle,C.byref(count)))
        # Includes native bitset, pair sorting, outputs and compression temporaries.
        if n*((n+63)//64)*8+n*16+pair.nbytes*3+nr*160+ptr.nbytes+dest.nbytes>budget:raise MemoryError('Coordinate runs exceed per-worker memory limit')
        starts=np.empty(nr,dtype='<u8');length=np.empty(nr,dtype='<u8')
        lib.coordinates_fill332(handle,p(starts),p(length));return starts,length,int(count.value)
    finally:lib.coordinates_free332(handle)

@contextlib.contextmanager
def lock(path,report=None):
    with Path(path).open('a+b') as f:
        while True:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                if report:report('Waiting for matching shared coordinate preparation',0,0)
                time.sleep(2)
        yield

def commit(parent,path,raw):
    """Reserve before writing; disjoint packets share one atomic budget ledger.
    A crash can over-reserve space but cannot undercount or exceed the cap.
    """
    parent=Path(parent);path=Path(path);key=str(path.relative_to(parent))
    with lock(parent/'budget.lock'):
        ledger=load(parent/'budget.json') if (parent/'budget.json').exists() else {}
        old=ledger.get(key,0);amount=len(raw)
        # Account for both the old packet and its temporary replacement.
        if OVERHEAD+sum(ledger.values())+amount>BUDGET:raise RuntimeError('Shared compact coordinates would exceed 2 GiB; completed packets retained. No response weights were written.')
        if __import__('shutil').disk_usage(parent).free<MIN_FREE+amount:raise RuntimeError('Insufficient free space for compact coordinates')
        ledger[key]=old+amount;save_json(parent/'budget.json',ledger)
        path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.partial')
        with tmp.open('wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        tmp.replace(path);ledger[key]=amount;save_json(parent/'budget.json',ledger)

def valid_packet(root,index,identity):
    folder=Path(root)/'chunks'/f'{index:06d}';receipt=folder/'receipt.json'
    if not receipt.exists():return None
    r=load(receipt);p=folder/'coordinates.npz'
    if r.get('identity')!=identity or r.get('index')!=index:raise ValueError('Coordinate checkpoint identity mismatch')
    if not p.exists() or p.stat().st_size!=r['bytes'] or digest(p)!=r['sha256']:raise ValueError('Coordinate checkpoint checksum mismatch')
    return r

@lru_cache(maxsize=1)
def worker_inputs(path):
    spec=load(path);root=Path(spec['root'])
    ptr=np.load(root/'support-ptr.npy',mmap_mode='r',allow_pickle=False) if spec['support'] else None
    dest=np.load(root/'support-dest.npy',mmap_mode='r',allow_pickle=False) if spec['support'] else None
    return spec,ptr,dest

_CPU_PAIRS=0

def task(state,index):
    global _CPU_PAIRS
    spec,ptr,dest=worker_inputs(state['spec']);root=Path(spec['root']);item=spec['inputs'][index]
    phase=['checking checkpoint'];done=threading.Event();heartbeat=Path(state['heartbeatDir'])/f'{os.getpid()}.json'
    def publish():
        save_json(heartbeat,dict(updatedAt=time.time(),pathsDone=_CPU_PAIRS,workerCpuSeconds=time.process_time(),phase=phase[0],chunk=index))
    def beat():
        while not done.wait(2):publish()
    publish();thread=threading.Thread(target=beat,daemon=True);thread.start()
    try:
        if valid_packet(root,index,spec['key']):return
        phase[0]='reading incident detector pairs';path=Path(item['path'])
        if path.stat().st_size!=item['bytes'] or digest(path)!=item['sha256']:raise ValueError('Incident coordinate checksum mismatch')
        if item['codec']=='pairs':
            # v340: zero-pair chunks have a valid zero-byte pairs.bin. mmap
            # cannot represent them. Require the declared layout before using
            # an empty array so a truncated nonempty chunk still fails closed.
            count=item['pairs']
            if type(count) is not int or count<0 or item['bytes']!=count*8:
                raise ValueError(f'Incident pair layout mismatch for chunk {index} at {path}: declared {count!r} pairs, {item["bytes"]!r} bytes; expected 8 bytes per pair')
            pairs=np.empty((0,2),dtype='<u4') if count==0 else np.memmap(path,mode='r',dtype='<u4').reshape(-1,2)
        else:
            keys=decode(path.read_bytes(),item['pairs']);pairs=np.column_stack((keys//spec['n'],keys%spec['n'])).astype('<u4');del keys
        if len(pairs)!=item['pairs']:raise ValueError('Incident pair count mismatch')
        phase[0]='building integer detector support'
        if ptr is None:
            starts,length=runs_from_keys(pairs[:,0].astype('<u8')*spec['n']+pairs[:,1]);count=int(length.sum())
        else:starts,length,count=support_runs(pairs,ptr,dest,spec['n'],spec['positions'],spec['workerBytes'],spec['library'])
        phase[0]='compressing coordinate runs';raw=encode(starts,length)
        phase[0]='committing bounded coordinate packet';folder=root/'chunks'/f'{index:06d}'
        commit(root.parent,folder/'coordinates.npz',raw)
        r=dict(identity=spec['key'],index=index,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),pairs=count,incidentPairs=len(pairs),runs=len(starts),codec=CONTRACT)
        save_json(folder/'receipt.json',r);_CPU_PAIRS+=len(pairs)
    finally:done.set();thread.join();publish()

@contextlib.contextmanager
def phase_heartbeat(report,message,completed,total):
    stop=threading.Event()
    def beat():
        while not stop.wait(2):report(message,completed,total)
    report(message,completed,total);t=threading.Thread(target=beat,daemon=True);t.start()
    try:yield
    finally:stop.set();t.join()

def prepare(request,core,compact,support_class,report):
    base=Path(request['cache']);parent=base/'compact-coordinates-v332';parent.mkdir(exist_ok=True)
    n=core.manifest['detectorCount'];inputs=[]
    for c in core.chunks:
        if getattr(core,'saved_angular_v313',False):
            r=c['compactRoutingV301'];inputs.append(dict(path=str(core.root/c['folder']/'coordinates.npz'),codec='runs-or-delta',pairs=c['pairs'],bytes=r['bytes'],sha256=r['sha256']))
        else:
            r=c['files']['pairs.bin'];inputs.append(dict(path=str(core.root/c['folder']/'pairs.bin'),codec='pairs',pairs=c['pairs'],bytes=r['bytes'],sha256=r['sha256']))
    # Coverage depends only on incident coordinates and endpoint support, not mu,
    # activity, correction toggles or probability values. Include response identity
    # conservatively to prevent reuse across different detector models.
    identity=dict(contract=CONTRACT,detectors=n,inputs=[{k:v for k,v in i.items() if k!='path'} for i in inputs],response=(compact.manifest['key'] if compact else None),implementation={p:digest(Path(__file__).with_name(p)) for p in ('miphys_compact_coordinates_v332.py','miphys_compact_coordinates_v332.cpp')})
    key=fingerprint(identity);root=parent/key;root.mkdir(exist_ok=True)
    total=len(inputs);specpath=root/'input.json'
    with lock(root/'prepare.lock',report):
        if (root/'complete.json').exists():
            with phase_heartbeat(report,'Verifying shared compact coordinates',0,total):
                completed=load(root/'complete.json')
                if completed['identity']!=identity:raise ValueError('Shared coordinate identity mismatch')
                receipts=[]
                for i in range(total):
                    r=valid_packet(root,i,key)
                    if r is None:raise ValueError('Missing shared coordinate packet')
                    receipts.append(r)
            return root,receipts
        memory=int(request.get('memoryGbPerNode',128)*2**30)
        workers=min(4,max(1,int(request.get('workers',1))))
        worker_bytes=min(4*2**30,int(memory*.50)//workers)
        if n*((n+63)//64)*8+n*16>worker_bytes:raise MemoryError('Detector support exceeds coordinate worker budget')
        library=None;positions=1
        with phase_heartbeat(report,'Preparing shared endpoint support and native coordinate kernel',0,total):
            if compact:
                positions=compact.table.nt*compact.table.nz
                from miphys_native_runtime_v212 import prepare as compile_native,FLAGS
                library=str(compile_native(Path(request.get('_applicationRootV286',Path.cwd()/'merged-application-v286'))/'native332',Path(__file__).with_suffix('.cpp'),FLAGS,['coordinates_build332','coordinates_count332','coordinates_fill332','coordinates_free332','coordinates_error332']))
                # Reuse verified support arrays on restart; no duplicated response tables.
                marker=root/'support.json'
                if marker.exists():
                    for name,r in load(marker).items():
                        p=root/name
                        if p.stat().st_size!=r['bytes'] or digest(p)!=r['sha256']:raise ValueError('Shared endpoint support changed')
                else:
                    support=support_class(compact);ptr=np.zeros(n+1,dtype='<u8')
                    for a in range(n):ptr[a+1]=ptr[a]+len(support.destinations(a))
                    if int(ptr[-1])*4+ptr.nbytes>min(worker_bytes//4,128*2**20):raise MemoryError('Shared endpoint index exceeds bounded support budget')
                    dest=np.empty(int(ptr[-1]),dtype='<u4')
                    for a in range(n):dest[ptr[a]:ptr[a+1]]=support.destinations(a)
                    files={}
                    for name,array in [('support-ptr.npy',ptr),('support-dest.npy',dest)]:
                        b=io.BytesIO();np.save(b,array,allow_pickle=False);raw=b.getvalue();commit(parent,root/name,raw);files[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
                    save_json(marker,files)
        spec=dict(root=str(root),key=key,n=n,positions=positions,inputs=inputs,support=bool(compact),library=library,workerBytes=worker_bytes)
        # Small input descriptor is also included in the global storage budget.
        raw=json.dumps(spec,separators=(',',':')).encode()
        if not specpath.exists() or specpath.read_bytes()!=raw:commit(parent,specpath,raw)
        nodes=max(1,int(request.get('nodes',1)))
        report('Preparing compact measured coordinates',0,total,dict(nodes=nodes,workersPerNode=workers,workerMemoryLimitBytes=worker_bytes))
        def update(done,total,extra=None):
            extra=extra or {};used=sum(load(parent/'budget.json').values())
            details={k:extra[k] for k in ('activeWorkerHeartbeats','workerCpuCores','lastWorkAt') if k in extra}
            details.update(routingBytes=used,routingBudgetBytes=BUDGET,nodes=nodes,workersPerNode=workers)
            report('Preparing compact measured coordinates',done,total,details)
        from miphys_saved_jobs_v309 import dispatch
        dispatch(__name__,'task',dict(spec=str(specpath)),total,root/'work',workers,nodes,update)
        with phase_heartbeat(report,'Finalizing compact coordinate receipts',total,total):
            receipts=[]
            for i in range(total):
                r=valid_packet(root,i,key)
                if r is None:raise ValueError('Incomplete shared coordinate preparation')
                receipts.append(r)
            save_json(root/'complete.json',dict(identity=identity,chunks=total,coordinateBytes=sum(r['bytes'] for r in receipts)))
    return root,receipts
