"""Compact, map-independent attenuation geometry. All intersections occur in build().
Saved-event readers receive no scanner endpoint generation or ray tracer.
"""
import ctypes as ct, hashlib, json, math, os, time
from functools import lru_cache
from pathlib import Path
import numpy as np
from miphys_projector_v2 import digest, save_json as atomic
CONTRACT='miphys-saved-attenuation-geometry-v309'
XY=np.dtype([('t','<u8'),('bits','<u8'),('n','<u4'),('first','<u4'),('dx','<i4'),('dy','<i4')])
Z=np.dtype([('t','<u8'),('n','<u2'),('first','<u2'),('dz','<i4')])
PER_BLOCK=65536
ORDER_WIDTH=8
NONE=2**32-1
P=ct.c_void_p

def ptr(a):return ct.c_void_p(a.ctypes.data) if a is not None else None

def native(root):
    from miphys_native_runtime_v212 import prepare_spec
    path=prepare_spec(root,'attenuation309');lib=ct.CDLL(path)
    lib.order309.argtypes=[P]*5;lib.order309.restype=ct.c_uint64
    lib.pair309.argtypes=[ct.c_int]+[P]*12+[ct.c_uint64,P,ct.c_uint32,P,P,ct.c_uint32]
    lib.pair309.restype=ct.c_int
    return lib

def load(p):return json.loads(Path(p).read_text())
def mm(p,dtype):
    return np.memmap(p,mode='r',dtype=dtype) if Path(p).stat().st_size else np.empty(0,dtype)
def npy(p):return np.load(p,mmap_mode='r',allow_pickle=False)
def inventory(root,names):return {n:dict(bytes=(root/n).stat().st_size,sha256=digest(root/n)) for n in names}
def checked(root,files,hashes=True):
    return all((root/n).is_file() and (root/n).stat().st_size==v['bytes'] and (not hashes or digest(root/n)==v['sha256']) for n,v in files.items())
_HEARTBEATS={}
def heartbeat(state,units,task='task'):
    if 'heartbeatDir' in state:
        key=state['heartbeatDir'];h=_HEARTBEATS.setdefault(key,dict(pathsDone=0,tasks={}))
        h['pathsDone']+=int(units)-h['tasks'].get(task,0);h['tasks'][task]=int(units)
        atomic(Path(key)/str(os.getpid()),dict(pathsDone=h['pathsDone'],workerCpuSeconds=time.process_time(),updatedAt=time.time()))

def family(a,b,axes,grid,low,step):
    times=[];axis=[];stride=np.array([1,grid[0],grid[0]*grid[1]],dtype=np.int64)
    for j,k in enumerate(axes):
        if a[j]==b[j]:continue
        t=(np.linspace(low[k],low[k]+step[k]*grid[k],int(grid[k])+1)[1:-1]-a[j])/(b[j]-a[j])
        t=t[(t>0)&(t<1)];times.extend(t);axis.extend([j]*len(t))
    times=np.asarray(times,dtype='<f8');axis=np.asarray(axis,dtype=np.uint8);order=np.argsort(times,kind='stable')
    first=np.floor((a-low[list(axes)])/step[list(axes)]).astype(np.int64)
    # Endpoints exactly on a plane belong to the cell entered by the first interval.
    relative=(a-low[list(axes)])/step[list(axes)]
    first-=((b<a)&(relative==np.floor(relative))).astype(np.int64)
    first=np.clip(first,0,grid[list(axes)]-1)
    return times[order],axis[order],int(first@stride[list(axes)]),np.sign(b-a).astype(np.int64)*stride[list(axes)]

def grid_for(nodes,cfg):
    dims=np.asarray(cfg['grid'],dtype=np.int64);step=np.asarray(cfg['fovMm'],float)/dims
    low=np.asarray(cfg['centerMm'],float)-np.asarray(cfg['fovMm'],float)/2;high=low+step*dims
    points=nodes.reshape(-1,3)
    left=np.maximum(0,np.ceil((low-points.min(axis=0))/step).astype(int));right=np.maximum(0,np.ceil((points.max(axis=0)-high)/step).astype(int))
    left+=left>0;right+=right>0;dims=dims+left+right;low=low-left*step
    if math.prod(map(int,dims))>=2**32 or dims[2]>65535 or sum(dims)>4094:raise ValueError('Attenuation grid exceeds compact index limits; choose a coarser projector grid')
    return dict(dims=dims.tolist(),lowMm=low.tolist(),spacingMm=step.tolist(),emissionOffset=left.tolist())

def plan(root,base,c,cfg,manifest):
    from miphys_projector_v2 import endpoint_nodes
    normal=c['boreNormals'][c['blocks']];nodes=endpoint_nodes(c['centers'],normal,c['crystalSizeMm'])
    if np.any(normal[:,2]!=0) or not np.array_equal(nodes[:,0,:2],nodes[:,1,:2]) or not np.array_equal(nodes[:,2,:2],nodes[:,3,:2]):raise ValueError('Compact attenuation geometry requires axial detector faces; no fallback tracing is permitted')
    xy,xid=np.unique(nodes[:,[0,2],:2],axis=0,return_inverse=True);zz,zid=np.unique(nodes[:,[0,1],2],axis=0,return_inverse=True)
    nxy,nz=len(xy),len(zz)
    if 4*nxy*nxy+64*nz*nz>2**31:raise ValueError('Shared attenuation family indexes exceed the 2 GiB planning limit')
    from miphys_angular_geometry_v313 import layout
    atomic(root/'angular-layout-v313.json',layout(c,cfg))
    grid=grid_for(nodes,cfg);dims=np.asarray(grid['dims']);low=np.asarray(grid['lowMm']);step=np.asarray(grid['spacingMm'])
    # Only families used by actual admitted physical pairs are represented.
    used=np.zeros(nxy*nxy,dtype=bool)
    for ch in manifest['chunks']:
        p=mm(base/ch['folder']/'pairs.bin','<u4').reshape(-1,2);used[xid[p[:,0]]*nxy+xid[p[:,1]]]=True
    keys=np.flatnonzero(used);lookup=np.full(nxy*nxy,-1,dtype='<i4');lookup[keys]=np.arange(len(keys))
    np.save(root/'xy-lookup.npy',lookup);np.save(root/'detector-families.npy',np.column_stack((xid,zid)).astype('<u4'))
    np.save(root/'nodes.npy',nodes);np.save(root/'normals.npy',normal)
    xheaders=np.empty((len(keys),4),XY);zheaders=np.empty((nz*nz,4),Z)
    bore=np.zeros((len(keys),4,2),dtype='<f8')
    with (root/'xy-t.bin').open('wb') as tf,(root/'xy-axis.bin').open('wb') as bf:
        nt=nb=0;last=time.monotonic()
        for k,key in enumerate(keys):
            i,j=divmod(int(key),nxy)
            for q in range(4):
                a=xy[i,q//2];b=xy[j,q%2];delta=b-a;enter=0.;leave=1.
                for normal in c['boreNormals']:
                    den=float(delta@normal[:2]);bound=float(c['boreRadius']-a@normal[:2])
                    if den>0:leave=min(leave,bound/den)
                    elif den<0:enter=max(enter,bound/den)
                    elif bound<0:enter,leave=1.,0.
                bore[k,q]=np.clip([enter,leave],0.,1.)
                t,ax,first,st=family(a,b,(0,1),dims,low,step)
                packed=np.packbits(ax,bitorder='little');xheaders[k,q]=(nt,nb*8,len(t),first,*st);t.tofile(tf);packed.tofile(bf);nt+=len(t);nb+=len(packed)
            if time.monotonic()-last>5:print(f'Attenuation geometry: transverse tables {k+1}/{len(keys)}',flush=True);last=time.monotonic()
    np.save(root/'bore-clips-v311.npy',bore)
    groups={};group=[];representatives=[]
    with (root/'z-t.bin').open('wb') as f:
        nt=0
        for k in range(nz*nz):
            i,j=divmod(k,nz);signature=b''
            for q in range(4):
                t,ax,first,st=family(zz[i,q//2:q//2+1],zz[j,q%2:q%2+1],(2,),dims,low,step)
                zheaders[k,q]=(nt,len(t),first//(dims[0]*dims[1]),st[0]);t.tofile(f);nt+=len(t)
                signature+=len(t).to_bytes(4,'little')+t.tobytes()
            if signature not in groups:groups[signature]=len(groups);representatives.append(k)
            group.append(groups[signature])
    group=np.asarray(group,dtype='<u4');representatives=np.asarray(representatives,dtype='<u4');ng=len(representatives)
    np.save(root/'xy-headers.npy',xheaders);np.save(root/'z-headers.npy',zheaders);np.save(root/'z-groups.npy',group);np.save(root/'z-representatives.npy',representatives)
    if len(keys)*ng>2**31:raise ValueError('Attenuation family presence map exceeds the 2 GiB planning limit')
    present=np.lib.format.open_memmap(root/'present.npy',mode='w+',dtype='u1',shape=(len(keys),ng));present[:]=0
    scale_tasks=[]
    for ci,ch in enumerate(manifest['chunks']):
        p=mm(base/ch['folder']/'pairs.bin','<u4').reshape(-1,2)
        t=lookup[xid[p[:,0]]*nxy+xid[p[:,1]]];z=zid[p[:,0]]*nz+zid[p[:,1]];present[t,group[z]]=1
        for begin in range(0,len(p),PER_BLOCK):scale_tasks.append(dict(chunk=ci,begin=begin,count=min(PER_BLOCK,len(p)-begin)))
    present.flush()
    countsx=xheaders['n'].sum(axis=1,dtype=np.uint64)*4;countsz=zheaders['n'][representatives].sum(axis=1,dtype=np.uint64)*4
    orderbytes=0
    for t in range(len(keys)):orderbytes+=int(np.sum(((countsx[t]+countsz+7)//8)*present[t],dtype=np.uint64))
    blocks=math.ceil(len(keys)/ORDER_WIDTH);indexbytes=256*blocks+20*len(keys)*ng
    fixed=sum(p.stat().st_size for p in root.iterdir() if p.is_file())
    # Exception records are allocated a strict remaining budget, independently per task.
    geometry=sum(v['bytes'] for ch in manifest['chunks'] for n,v in ch['files'].items() if n.endswith('.bin'))
    limit=geometry//5;angular_reserve=min(2*2**30,max(65536,geometry//200));minimum=fixed+orderbytes+indexbytes+336*manifest['pairs']+angular_reserve+65536+3072*(blocks+len(scale_tasks))
    if minimum>limit:raise ValueError(f'Compact attenuation estimate {minimum/2**30:.3f} GiB exceeds the 20% geometry limit ({limit/2**30:.3f} GiB). No order/scale payload written. Use a larger geometry matrix or review this geometry; the limit is not bypassed.')
    result=dict(contract=CONTRACT,baseKey=manifest['key'],grid=grid,nxy=nxy,nz=nz,transverseFamilies=len(keys),axialGroups=ng,orderBlocks=blocks,
        scaleTasks=scale_tasks,chunks=manifest['chunks'],pairs=manifest['pairs'],geometryBytes=geometry,limitBytes=limit,plannedBytes=minimum,angularRoutingReserveBytes=angular_reserve,angularRawBytes=80*manifest['pairs'],
        exceptionBytesPerTask=((limit-minimum)//max(1,len(scale_tasks))//8)*8,crystalSizeMm=list(c['crystalSizeMm']),codeSha256=digest(__file__),nativeSha256=digest(Path(__file__).with_suffix('.cpp')))
    atomic(root/'plan.json',result);return result

class Reader:
    def __init__(self,root,need_attenuation=True):
        self.root=Path(root);self.plan=load(self.root/'plan.json');s=self.plan
        self.xh=npy(self.root/'xy-headers.npy');self.zh=npy(self.root/'z-headers.npy');self.xt=mm(self.root/'xy-t.bin','<f8');self.zt=mm(self.root/'z-t.bin','<f8');self.axes=mm(self.root/'xy-axis.bin','u1')
        self.lookup=npy(self.root/'xy-lookup.npy');self.det=npy(self.root/'detector-families.npy');self.groups=npy(self.root/'z-groups.npy');self.reps=npy(self.root/'z-representatives.npy')
        self.dims=np.asarray(s['grid']['dims'],dtype='<i4');self.low=np.asarray(s['grid']['lowMm'],dtype='<f8');self.spacing=np.asarray(s['grid']['spacingMm'],dtype='<f8')
        self.lib=native(self.root.parent/'native309') if need_attenuation else None;self.blocks={};self.verified_indexes={};self.exception_scratch=None
    def ids(self,p):
        a,b=self.det[p[0]],self.det[p[1]];t=int(self.lookup[int(a[0])*self.plan['nxy']+int(b[0])]);z=int(a[1])*self.plan['nz']+int(b[1]);return t,z
    def record(self,t,z):
        block=t//ORDER_WIDTH
        if block not in self.blocks:
            if len(self.blocks)>=2:self.blocks.pop(next(iter(self.blocks)))
            path=self.root/'orders'/f'{block:06d}.bin';receipt=load(path.with_suffix('.json'))
            stat=path.stat();item=receipt['files'][path.name]
            if stat.st_size!=item['bytes']:raise ValueError('Saved crossing-order size mismatch')
            data=mm(path,'u1');signature=(stat.st_ino,stat.st_size,stat.st_mtime_ns)
            if self.verified_indexes.get(block)!=signature:
                if hashlib.sha256(data[:receipt['indexBytes']]).hexdigest()!=receipt['indexSha256']:raise ValueError('Saved crossing-order index checksum mismatch')
                self.verified_indexes[block]=signature
            self.blocks[block]=data
        data=self.blocks[block];n=min(ORDER_WIDTH,self.plan['transverseFamilies']-block*ORDER_WIDTH);ng=self.plan['axialGroups']
        offsets=data[256:256+4*n*ng].view('<u4').reshape(n,ng);offset=int(offsets[t%ORDER_WIDTH,int(self.groups[z])])
        if offset==NONE:raise ValueError('Pair has no saved crossing order')
        count=4*(int(self.xh[t]['n'].sum())+int(self.zh[z]['n'].sum()));size=(count+7)//8
        if offset+size>len(data):raise ValueError('Truncated saved crossing order')
        record=data[offset:offset+size];hashes=data[256+4*n*ng:256+20*n*ng].reshape(n,ng,16)
        if hashlib.blake2s(record,digest_size=16).digest()!=hashes[t%ORDER_WIDTH,int(self.groups[z])].tobytes():raise ValueError('Saved crossing-order record checksum mismatch')
        return record
    def call(self,mode,t,z,order,scales,endpoints=None,mu=None,overrides=None):
        overrides=np.empty((0,2),dtype='<u4') if overrides is None else np.ascontiguousarray(overrides,dtype='<u4')
        out=np.zeros(1,dtype='<f8')
        if mode==0 and self.exception_scratch is None:self.exception_scratch=np.empty((4096*16,2),dtype='<u4')
        found=self.exception_scratch if mode==0 else None
        r=self.lib.pair309(mode,ptr(self.xh[t]),ptr(self.zh[z]),ptr(self.xt),ptr(self.zt),ptr(self.axes),ptr(order),ptr(scales),ptr(endpoints),ptr(self.low),ptr(self.spacing),ptr(self.dims),ptr(mu),len(mu) if mu is not None else 0,ptr(overrides),len(overrides),ptr(out),ptr(found),len(found) if found is not None else 0)
        if r<0:raise ValueError('Invalid saved attenuation geometry, decoder error '+str(r))
        return found[:r].copy() if mode==0 else float(out[0])

@lru_cache(maxsize=1)
def reader(root):return Reader(root)

def order_task(state,index):
    root=Path(state['root']);r=reader(str(root));s=r.plan;start=index*ORDER_WIDTH;stop=min(start+ORDER_WIDTH,s['transverseFamilies']);ng=s['axialGroups'];folder=root/'orders';path=folder/f'{index:06d}.bin';done=path.with_suffix('.json')
    if done.exists():
        if checked(folder,load(done)['files']):return
        raise ValueError('Committed attenuation block checksum mismatch; refusing to overwrite it')
    present=npy(root/'present.npy');offsets=np.full((stop-start,ng),NONE,dtype='<u4');hashes=np.zeros((stop-start,ng,16),dtype='u1');tmp=path.with_suffix('.partial');last=time.monotonic();units=0
    if path.exists():path.replace(tmp)  # Uncommitted rename from an interrupted task.
    with tmp.open('w+b') as f:
        f.write(b'MIPHYS attenuation order v309\0'.ljust(256,b'\0'));offsets.tofile(f);hashes.tofile(f)
        for t in range(start,stop):
            for g in np.flatnonzero(present[t]):
                z=int(r.reps[g]);count=4*(int(r.xh[t]['n'].sum())+int(r.zh[z]['n'].sum()));data=np.zeros((count+7)//8,dtype='u1');pos=f.tell()
                if pos+len(data)>=NONE:raise ValueError('Order block exceeds uint32 offset range')
                offsets[t-start,g]=pos;n=r.lib.order309(ptr(r.xh[t]),ptr(r.zh[z]),ptr(r.xt),ptr(r.zt),ptr(data))
                if n!=len(data):raise ValueError('Order byte count mismatch')
                hashes[t-start,g]=np.frombuffer(hashlib.blake2s(data,digest_size=16).digest(),dtype='u1')
                data.tofile(f);units+=16
                if time.monotonic()-last>5:heartbeat(state,units,'order-'+str(index));last=time.monotonic()
        f.seek(256);offsets.tofile(f);hashes.tofile(f);f.flush();os.fsync(f.fileno())
    heartbeat(state,units,'order-'+str(index))
    tmp.replace(path)
    indexbytes=256+offsets.nbytes+hashes.nbytes
    with path.open('rb') as f:indexsha=hashlib.sha256(f.read(indexbytes)).hexdigest()
    atomic(done,dict(files=inventory(folder,[path.name]),paths=units,indexBytes=indexbytes,indexSha256=indexsha))

def scale_task(state,index):
    root=Path(state['root']);r=reader(str(root));s=r.plan;task=s['scaleTasks'][index];ch=s['chunks'][task['chunk']];folder=root/'scales';prefix=f'{index:06d}';done=folder/(prefix+'.json')
    if done.exists():
        if checked(folder,load(done)['files']):return
        raise ValueError('Committed attenuation block checksum mismatch; refusing to overwrite it')
    pairs=mm(Path(state['base'])/ch['folder']/'pairs.bin','<u4').reshape(-1,2)[task['begin']:task['begin']+task['count']]
    nodes=npy(root/'nodes.npy');normal=npy(root/'normals.npy');out=folder/(prefix+'.s312');exc=folder/(prefix+'.exc');last=time.monotonic();exception_bytes=0
    if out.exists():out.replace(out.with_suffix('.partial'))
    if exc.exists():exc.replace(exc.with_suffix('.partial-exc'))
    with out.with_suffix('.partial').open('wb') as f,exc.with_suffix('.partial-exc').open('wb') as ef:
        for begin in range(0,len(pairs),128):
            p=pairs[begin:begin+128];a=np.repeat(nodes[p[:,0]],4,axis=1);b=np.tile(nodes[p[:,1]],(1,4,1));d=b-a;length=np.linalg.norm(d,axis=2);u=d/length[...,None]
            ca=np.maximum(0,-np.sum(u*normal[p[:,0],None,:],axis=2));cb=np.maximum(0,np.sum(u*normal[p[:,1],None,:],axis=2));w=ca*cb/(length*length);denom=w.sum(axis=1)[:,None];w=np.divide(w,denom,out=np.full_like(w,1/16),where=denom>0)
            scales=np.column_stack((length,w)).astype('<f8');scales.tofile(f)
            endpoints=np.concatenate((a,b),axis=2).astype('<f8')
            for j,pair in enumerate(p):
                t,z=r.ids(pair);data=r.record(t,z);over=r.call(0,t,z,data,scales[j],endpoints[j])
                if len(over):
                    over[:,0]|=np.uint32((begin+j)<<16);exception_bytes+=over.nbytes
                    if exception_bytes>s['exceptionBytesPerTask']:raise ValueError('Boundary exception budget would exceed the 20% geometry cap; build stopped before writing excess')
                    over.tofile(ef)
            if time.monotonic()-last>5:heartbeat(state,(begin+len(p))*16,'scale-'+str(index));last=time.monotonic()
        for stream in (f,ef):stream.flush();os.fsync(stream.fileno())
    heartbeat(state,len(pairs)*16,'scale-'+str(index))
    temporary=out.with_suffix('.partial');packed,storage=encode_scales_v312(temporary.read_bytes(),len(pairs))
    with temporary.open('wb') as stream:stream.write(packed);stream.flush();os.fsync(stream.fileno())
    from miphys_angular_geometry_v313 import parameters,write_block
    angular=folder/(prefix+'.a313');angular_meta=write_block(angular,parameters(nodes,normal,pairs))
    temporary.replace(out);exc.with_suffix('.partial-exc').replace(exc);atomic(done,dict(files=inventory(folder,[out.name,exc.name,angular.name]),pairs=len(pairs),exceptions=exception_bytes//8,scaleStorageV312=storage,angularGeometryV313=angular_meta))

def encode_scales_v312(raw,pairs):
    """Lossless byte shuffle, then bounded stdlib compression; no quantization."""
    import zlib
    if type(pairs) is not int or not 0<pairs<=PER_BLOCK or len(raw)!=pairs*256:
        raise ValueError('Invalid saved path scale dimensions')
    values=np.frombuffer(raw,dtype='u1').reshape(pairs,32,8)
    # Small tiles keep repeated finite-face values inside zlib's history window.
    shuffled=b''.join(values[first:first+1024].transpose(2,1,0).tobytes() for first in range(0,pairs,1024))
    packed=zlib.compress(shuffled,level=1)
    codec='byte-shuffle1024-zlib-v312'
    if len(packed)>=len(raw):packed=raw;codec='raw-fp64-v312'
    return packed,dict(version=312,codec=codec,rawBytes=len(raw),storedBytes=len(packed),rawSha256=hashlib.sha256(raw).hexdigest(),lossless=True)

def read_scales(root,index,receipt=None,verify=True):
    """One bounded scale block in RAM, or an old read-only FP64 mapping.

    Callers own their cache (TOF retains one block). No shared scratch writes,
    process-shared lock, or expansion of a whole projector is needed.
    """
    import zlib
    folder=Path(root)/'scales';stem=f'{index:06d}';d=load(folder/(stem+'.json')) if receipt is None else receipt
    pairs=d.get('pairs')
    if type(pairs) is not int or not 0<pairs<=PER_BLOCK:raise ValueError('Invalid saved scale count')
    meta=d.get('scaleStorageV312');filename=stem+('.s312' if meta else '.f64');path=folder/filename
    if filename not in d['files'] or (verify and not checked(folder,{filename:d['files'][filename]})):raise ValueError('Saved path scale checksum mismatch')
    if meta is None:
        if path.stat().st_size!=pairs*256:raise ValueError('Invalid legacy scale size')
        return mm(path,'<f8').reshape(pairs,32)
    size=pairs*256
    if meta.get('version')!=312 or meta.get('lossless') is not True or meta.get('rawBytes')!=size or meta.get('storedBytes')!=path.stat().st_size or not 0<path.stat().st_size<=size:
        raise ValueError('Invalid compressed scale envelope')
    data=path.read_bytes()
    if meta.get('codec')=='byte-shuffle1024-zlib-v312':
        decoder=zlib.decompressobj();raw=decoder.decompress(data,size+1)
        if len(raw)!=size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError('Truncated, trailing or oversized compressed scale block')
        encoded=np.frombuffer(raw,dtype='u1');decoded=np.empty((pairs,32,8),dtype='u1')
        for first in range(0,pairs,1024):
            count=min(1024,pairs-first);decoded[first:first+count]=encoded[first*256:(first+count)*256].reshape(8,32,count).transpose(2,1,0)
        raw=decoded.tobytes()
    elif meta.get('codec')=='raw-fp64-v312':raw=data
    else:raise ValueError('Unsupported saved scale codec')
    if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=meta.get('rawSha256'):raise ValueError('Decoded path scale checksum mismatch')
    return np.frombuffer(raw,dtype='<f8').reshape(pairs,32)

def build(base,c,cfg,manifest,workers=1,nodes=1,progress_path=None):
    base=Path(base);root=base/'attenuation-geometry-v309';root.mkdir(exist_ok=True)
    receipt=root/'manifest.json'
    if receipt.exists():
        saved=load(receipt)
        if saved['baseKey']!=manifest['key']:raise ValueError('Attenuation geometry identity mismatch')
        verify(root,full=False);manifest['attenuationGeometryV309']=dict(file=str(receipt.relative_to(base)),sha256=digest(receipt),**saved['summary']);return
    if (root/'plan.json').exists():
        s=load(root/'plan.json')
        if s['baseKey']!=manifest['key'] or s['codeSha256']!=digest(__file__) or s['nativeSha256']!=digest(Path(__file__).with_suffix('.cpp')):raise ValueError('Attenuation geometry code/configuration changed; build a new projector')
    else:s=plan(root,base,c,cfg,manifest)
    native(base/'native309')
    from miphys_saved_jobs_v309 import dispatch
    for phase,count,fn in [('crossing order',s['orderBlocks'],'order_task'),('path scales and verification',len(s['scaleTasks']),'scale_task')]:
        (root/('orders' if fn=='order_task' else 'scales')).mkdir(exist_ok=True)
        def report(done,total,extra=None):
            p=dict(stage='Building saved attenuation/TOF/angular geometry: '+phase,chunksDone=done,chunksTotal=total,done=done,total=total,plannedBytes=s['plannedBytes'],storageLimitBytes=s['limitBytes'],actualWorkers=workers*nodes,updatedAt=time.time(),**(extra or {}))
            atomic(base/'attenuation-progress.json',p)
            if progress_path:atomic(Path(progress_path),p)
            print(f"Attenuation geometry · {phase}: {done}/{total} blocks; budget {s['plannedBytes']/2**30:.3f}/{s['limitBytes']/2**30:.3f} GiB; {(extra or {}).get('detail','')}",flush=True)
        dispatch(__name__,fn,dict(root=str(root),base=str(base)),count,root/'work',workers,nodes,report)
    names=[p.name for p in root.iterdir() if p.is_file() and p.name!='manifest.json']
    files=inventory(root,names);exceptions=0;raw_scales=0;stored_scales=0;stored_angular=0
    for folder in ('orders','scales'):
        for p in sorted((root/folder).glob('*.json')):
            d=load(p);exceptions+=d.get('exceptions',0)
            if folder=='scales':
                stored_angular+=d.get('angularGeometryV313',{}).get('storedBytes',0)
                scale=d.get('scaleStorageV312',{});raw_scales+=d['pairs']*256;stored_scales+=scale.get('storedBytes',d['pairs']*256)
            for name,v in d['files'].items():files[folder+'/'+name]=v
            files[folder+'/'+p.name]=dict(bytes=p.stat().st_size,sha256=digest(p))
    size=sum(x['bytes'] for x in files.values());summary=dict(contract=CONTRACT,passed=True,bytes=size,increasePercent=100*size/s['geometryBytes'],grid=s['grid'],pairs=s['pairs'],exceptions=exceptions,
        averaging='normalized cos(A)*cos(B)/distance^2 weights; A[p]=sum_q w[p,q]*exp(-sum_v mu[v]*length[p,q,v]); H=R A G',
        approximation='Pair-averaged attenuation on merged emission rows; mu is sampled on the fixed saved attenuation grid. Does not retain emission-location/path-transmission correlation.',runtimeRayTracing=False)
    summary['scaleStorageV312']=dict(version=312,lossless=True,rawBytes=raw_scales,storedBytes=stored_scales,savedBytes=raw_scales-stored_scales,maxDecodedBlockBytes=PER_BLOCK*256)
    clip=root/'bore-clips-v311.npy'
    summary['timingGeometryV311']=dict(contract='miphys-saved-timing-geometry-v311',passed=True,file=clip.name,bytes=clip.stat().st_size,sha256=digest(clip),runtimeRayTracing=False)
    summary['angularGeometryV313']=dict(contract='miphys-factorized-angular-geometry-v313',passed=True,file='angular-layout-v313.json',rawBytes=s['angularRawBytes'],storedBytes=stored_angular,lossless=True,columnsPerPair=10,routingReserveBytes=s['angularRoutingReserveBytes'],runtimeRayTracing=False)
    summary['combinedStorageV313']=dict(geometryBytes=s['geometryBytes'],limitBytes=s['limitBytes'],routingReserveBytes=s['angularRoutingReserveBytes'],plannedUpperBoundBytes=s['plannedBytes'],scope='All saved attenuation, TOF and angular geometry, including receipts and reserved angular coordinates')
    doc=dict(contract=CONTRACT,status='complete',baseKey=manifest['key'],summary=summary,files=files)
    for _ in range(6):
        actual=size+len(json.dumps(doc,indent=2,allow_nan=False).encode());summary['combinedStorageV313'].update(savedBytesIncludingManifest=actual,withRoutingReserveBytes=actual+s['angularRoutingReserveBytes'],increasePercentIncludingReserve=100*(actual+s['angularRoutingReserveBytes'])/s['geometryBytes'])
    if size+len(json.dumps(doc,indent=2,allow_nan=False).encode())+s['angularRoutingReserveBytes']>s['limitBytes']:raise ValueError('Final attenuation geometry exceeds the 20% cap; no PASS published')
    atomic(receipt,doc);manifest['attenuationGeometryV309']=dict(file=str(receipt.relative_to(base)),sha256=digest(receipt),**summary)
    print(f"SAVED ATTENUATION/TOF/ANGULAR GEOMETRY PASS: {size/2**30:.3f} GiB, +{summary['increasePercent']:.3f}%; no runtime ray tracing",flush=True)

def verify(root,full=False,sizes=True):
    root=Path(root);m=load(root/'manifest.json')
    if m.get('contract')!=CONTRACT or m.get('status')!='complete' or ((full or sizes) and not checked(root,m['files'],hashes=full)):raise ValueError('Incomplete or corrupt saved attenuation geometry; rebuild or resume projector')
    return m
