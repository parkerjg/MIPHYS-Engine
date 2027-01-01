"""H = R A G: saved-geometry attenuation, then the existing post-projection readout.
A is one FP64 scalar per admitted pair; no per-voxel or per-subray response cache.
"""
import fcntl, hashlib, json, os, time
from pathlib import Path
import numpy as np
from miphys_attenuation_geometry_v309 import Reader, load, mm, inventory, checked, atomic, digest, heartbeat, verify
from miphys_cached_projector import CachedProjector
CONTRACT='miphys-pair-averaged-attenuation-v309'
CACHE_LIMIT=10*2**30

def validate(request):
    from miphys_source_effects_v287 import source
    s=source(request)
    if s.get('savedAttenuationVersion')!=309:raise ValueError('Missing frozen saved-geometry operator version')
    if request['kind']!='acquisition' and request.get('savedAttenuationVersion')!=309:raise ValueError('Reconstruction must use the frozen acquisition attenuation operator')
    p=s.get('acquisitionPhysics',{})
    if p.get('tof') and (s.get('savedTimingVersion')!=311 or request.get('savedTimingVersion')!=311):raise ValueError('TOF requires a frozen v311 saved-timing operator; no tracing or expanded-cache fallback is permitted.')
    if p.get('nonCollinearity') and s.get('nonCollinearityModel',{}).get('contract')=='miphys-material-acollinearity-v75' and (s.get('savedAngularVersion')!=313 or request.get('savedAngularVersion')!=313):raise ValueError('Full angular vertex transport is incompatible with the saved straight-path attenuation operator. Select the explicit Gaussian non-collinearity model or turn this effect off; it is never substituted automatically.')
    return s

def rasterize(base,source,geometry,out,progress):
    from miphys_attenuation_v66 import descriptor
    from miphys_voxel_attenuation_v68 import metadata,location
    desc=descriptor(base,source);g=geometry['grid'];dims=np.asarray(g['dims']);spacing=np.asarray(g['spacingMm']);low=np.asarray(g['lowMm']);count=int(np.prod(dims))
    data=np.memmap(out,mode='w+',dtype='<f8',shape=(count,));voxel=desc.get('voxelMap');native=None
    if voxel:
        vd,aff=metadata(voxel);inv=np.linalg.inv(aff[:,:3]);path=location(base,voxel)
        if digest(path)!=voxel['sha256']:raise ValueError('Frozen mu-map checksum mismatch')
        native=mm(path,'<f4')
    shapes=desc['shapes'];last=time.monotonic()
    contact=voxel and voxel.get('composition')=='support-contact-v1'
    if contact:background=np.float32(voxel['supportBackgroundCmInv'])
    for begin in range(0,count,262144):
        ids=np.arange(begin,min(count,begin+262144));xyz=np.column_stack((ids%dims[0],ids//dims[0]%dims[1],ids//(dims[0]*dims[1])));points=low+(xyz+.5)*spacing
        values=np.zeros(len(ids));occupied=np.zeros(len(ids),bool)
        if native is not None:
            pos=np.floor((points-aff[:,3])@inv.T+.5).astype(np.int64);inside=np.all((pos>=0)&(pos<vd),axis=1);v=pos[inside]
            sampled=native[v[:,0]+vd[0]*(v[:,1]+vd[1]*v[:,2])]
            values[inside]=sampled.astype(np.float64)/10.
            occupied[inside]=sampled!=background if contact else True
        for shape in shapes:
            if contact:
                # Segments are disjoint along X. Test Y and Z only within
                # the segment, preserving the foreground at surface contact.
                center,half=shape['center'],shape['half']
                dx=points[:,0]-center[0]
                candidates=np.flatnonzero((dx>=-half[0])&(dx<half[0])&~occupied)
                dy=points[candidates,1]-center[1]
                dz=points[candidates,2]-center[2]
                mask=(dy>=-half[1])&(dy<half[1])&(dz>=-half[2])&(dz<half[2])
                values[candidates[mask]]=shape['mu']
                continue
            p=points-shape['center'];kind=shape['type']
            if kind=='box':
                half=np.asarray(shape['half']);inside=np.all((p>=-half)&(p<half),axis=1)
            elif kind=='sphere':inside=np.sum(p*p,axis=1)<=shape['radius']**2
            else:inside=(np.sum(p[:,:2]**2,axis=1)<=shape['radius']**2)&(np.abs(p[:,2])<=shape['halfZ'])
            if np.any(inside&occupied):raise ValueError('Overlapping attenuation materials require a resolved combined mu-map; no material was omitted')
            values[inside]=shape['mu'];occupied|=inside
        if np.any(values<0) or not np.all(np.isfinite(values)):raise ValueError('Invalid sampled attenuation values')
        data[begin:begin+len(ids)]=values
        if time.monotonic()-last>5:progress('Sampling mu on saved attenuation grid',begin+len(ids),count);last=time.monotonic()
    data.flush();del data
    return desc

_STATE=None

def factor_task(state,index):
    global _STATE
    if _STATE is None or _STATE[0]!=state['root']:
        r=Reader(state['geometry']);mu=mm(Path(state['root'])/'mu.f64','<f8');_STATE=(state['root'],r,mu)
    _,r,mu=_STATE;root=Path(state['root']);task=r.plan['scaleTasks'][index];ch=r.plan['chunks'][task['chunk']];name=f'{index:06d}';out=root/'factors'/(name+'.f64');receipt=out.with_suffix('.json')
    if receipt.exists():
        if checked(out.parent,load(receipt)['files']):return
        raise ValueError('Committed pair attenuation checksum mismatch; refusing to overwrite it')
    p=mm(Path(state['base'])/ch['folder']/'pairs.bin','<u4').reshape(-1,2)[task['begin']:task['begin']+task['count']]
    sroot=Path(state['geometry'])/'scales';sr=load(sroot/(name+'.json'))
    if not checked(sroot,sr['files']):raise ValueError('Saved path scale checksum mismatch')
    from miphys_attenuation_geometry_v309 import read_scales
    scales=read_scales(state['geometry'],index,sr,verify=False);exceptions=mm(sroot/(name+'.exc'),'<u4').reshape(-1,2);exrows=exceptions[:,0]>>16;last=time.monotonic()
    if out.exists():out.replace(out.with_suffix('.partial'))
    with out.with_suffix('.partial').open('wb') as f:
        for begin in range(0,len(p),256):
            values=[]
            for j in range(begin,min(len(p),begin+256)):
                t,z=r.ids(p[j]);lo,hi=np.searchsorted(exrows,[j,j+1]);ov=exceptions[lo:hi].copy();ov[:,0]&=65535
                values.append(r.call(1,t,z,r.record(t,z),scales[j],mu=mu,overrides=ov))
            np.asarray(values,dtype='<f8').tofile(f)
            if time.monotonic()-last>5:heartbeat(state,(begin+len(values))*16,'factor-'+str(index));last=time.monotonic()
        f.flush();os.fsync(f.fileno())
    heartbeat(state,len(p)*16,'factor-'+str(index))
    out.with_suffix('.partial').replace(out);atomic(receipt,dict(files=inventory(out.parent,[out.name]),pairs=len(p)))

def prepare(request,base,source):
    from miphys_attenuation_v66 import descriptor
    geometry=base/'attenuation-geometry-v309';gm=verify(geometry,sizes=bool(request.get('_verifyFullV286')));g=gm['summary'];gd=digest(geometry/'manifest.json');d=descriptor(base,source)
    # Numeric scene/map identity, code identity, fixed grid and averaging are frozen.
    identity=dict(contract=CONTRACT,geometrySha256=gd,attenuation=d,averaging=g['averaging'],rasterization='nearest piecewise-constant voxel-centre sample on saved grid; analytic centre occupancy',code={n:digest(Path(__file__).with_name(n)) for n in ('miphys_pair_attenuation_v309.py','miphys_attenuation_geometry_v309.py','miphys_attenuation_geometry_v309.cpp')})
    key=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest();parent=base/'pair-attenuation-v309';root=parent/key;parent.mkdir(exist_ok=True)
    expected=g['pairs']*8+int(np.prod(g['grid']['dims']))*8+2048*len(load(geometry/'plan.json')['scaleTasks'])+1048576
    complete=root/'manifest.json'
    if complete.exists():
        m=load(complete)
        if m['identity']!=identity or (request.get('_verifyFullV286') and not checked(root,m['files'],False)):raise ValueError('Attenuation cache identity/size mismatch')
        return root
    # Serialize reservations, not numerical work. Distinct maps cannot overbook storage.
    with (parent/'reservation.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);reserved=sum(load(p)['bytes'] for p in parent.glob('*/reservation.json') if p.parent!=root)
        if reserved+expected>CACHE_LIMIT:raise ValueError('Saved attenuation caches would exceed the 10 GiB per-projector budget. Remove an unused map cache explicitly before preparing another; no existing cache was deleted.')
        root.mkdir(exist_ok=True);atomic(root/'reservation.json',dict(bytes=expected,identity=key));(root/'factors').mkdir(exist_ok=True)
    with (root/'prepare.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if complete.exists():return root
        progress_path=Path(request.get('_applicationRootV286',str(Path.cwd()/'merged-application-v286'))).parent/'progress.json'
        progress_path.parent.mkdir(parents=True,exist_ok=True)
        def report(stage,done,total,extra=None):
            p=dict(stage=stage,done=done,total=total,chunksDone=done,chunksTotal=total,updatedAt=time.time(),storageFormat=CONTRACT,coefficientBytes=g['pairs']*8,**(extra or {}));atomic(progress_path,p)
            print(f'{stage}: {done:,}/{total:,}; '+str((extra or {}).get('detail','')),flush=True)
        shared={n:v for n,v in gm['files'].items() if '/' not in n}
        if not checked(geometry,shared):raise ValueError('Saved attenuation shared-table checksum mismatch')
        mup=root/'mu.f64'
        if not (root/'mu.json').exists():
            tmp=root/'mu.partial';rasterize(base,source,g,tmp,report);tmp.replace(mup);atomic(root/'mu.json',inventory(root,['mu.f64']))
        elif not checked(root,load(root/'mu.json')):raise ValueError('Saved mu-grid checksum mismatch')
        from miphys_saved_jobs_v309 import dispatch
        state=dict(root=str(root),geometry=str(geometry),base=str(base));tasks=len(load(geometry/'plan.json')['scaleTasks'])
        def update(done,total,extra=None):report('Evaluating attenuation from saved crossings',done,total,extra)
        dispatch(__name__,'factor_task',state,tasks,root/'work',request.get('workers',1),request.get('nodes',1),update)
        files=inventory(root,['mu.f64']);pairs=0
        for i in range(tasks):
            rec=load(root/'factors'/f'{i:06d}.json');pairs+=rec['pairs']
            for n,v in rec['files'].items():files['factors/'+n]=v
        if pairs!=g['pairs']:raise ValueError('Incomplete pair attenuation cache')
        atomic(complete,dict(contract=CONTRACT,status='complete',identity=identity,files=files,pairs=pairs,factorBytes=pairs*8,runtimeRayTracing=False))
    return root

class SavedAttenuationProjector(CachedProjector):
    def __init__(self,request,selection=None):
        source=validate(request);super().__init__(request['cache'],**(selection or request['selection']),response='geometric-density-v1',allow_merged_v2=True)
        self.saved_attenuation_v309=True;flags=source.get('acquisitionPhysics',{})
        self.use_attenuation=bool(flags.get('attenuation') and (request['kind']=='acquisition' or request.get('corrections',{}).get('attenuation',request.get('attenuationCorrection',False))))
        self.attenuation_root=None;self.scale_tasks={};self._factor_cache={}
        if self.use_attenuation:
            desc=self.manifest.get('attenuationGeometryV309',{})
            if desc.get('passed') is not True or digest(self.root/desc['file'])!=desc.get('sha256'):raise ValueError('Rebuild this projector with saved attenuation geometry before using attenuation')
            self.attenuation_root=prepare(request,self.root,source)
            for i,t in enumerate(load(self.root/'attenuation-geometry-v309'/'plan.json')['scaleTasks']):self.scale_tasks.setdefault(t['chunk'],[]).append((i,t))
        # Fingerprint affects downstream coordinate/operator identity, without copying G.
        self.attenuation_identity=digest(self.attenuation_root/'manifest.json') if self.attenuation_root else 'off'
    def factors(self,chunk):
        if not self.use_attenuation:return 1.
        ci=next(i for i,c in enumerate(self.chunks) if c['folder']==chunk['folder'])
        if ci not in self._factor_cache:
            values=[]
            for i,t in self.scale_tasks[ci]:
                folder=self.attenuation_root/'factors';rec=load(folder/f'{i:06d}.json')
                if not checked(folder,rec['files']):raise ValueError('Pair attenuation checksum mismatch')
                values.append(np.asarray(mm(folder/f'{i:06d}.f64','<f8')))
            v=np.concatenate(values) if values else np.empty(0)
            if len(v)!=self.chunks[ci]['pairs'] or np.any(v<0) or np.any(v>1) or not np.isfinite(v).all():raise ValueError('Invalid pair attenuation factors')
            self._factor_cache={ci:v}
        value=self._factor_cache[ci];selected=chunk.get('_selectedRows');return value if selected is None else value[selected]
    def forward_chunk(self,image,chunk):return self.factors(chunk)*super().forward_chunk(image,chunk)
    def back_chunk(self,values,chunk,out=None):return super().back_chunk(np.asarray(values)*self.factors(chunk),chunk,out)
    def forward_sensitivity_chunk(self,image,chunk,weights=None,out=None):return self.forward_chunk(image,chunk),self.back_chunk(np.ones(int(chunk['pairs'])) if weights is None else weights,chunk,out)
