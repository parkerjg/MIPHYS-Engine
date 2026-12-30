"""Production TOF consumer for saved crossings plus build-time bore intervals.

Conditional timing splits existing G coefficients in bounded per-pair RAM.
No timing matrix is persisted; scalar forward/backprojection is unchanged.
"""
import ctypes as ct,hashlib,json,os,socket,time
from pathlib import Path
import numpy as np
from miphys_attenuation_geometry_v309 import Reader,load,mm,checked,digest,ptr,atomic,read_scales
from miphys_pair_attenuation_v309 import SavedAttenuationProjector

CONTRACT='miphys-saved-conditional-timing-v311'

class SavedTimingProjector(SavedAttenuationProjector):
    def __init__(self,request,selection=None):
        super().__init__(request,selection)
        from miphys_source_effects_v287 import source
        frozen=source(request)
        if frozen.get('savedTimingVersion')!=311 or request.get('savedTimingVersion')!=311 or not frozen.get('tofModel'):raise ValueError('Missing frozen saved-timing version/model')
        if request.get('tofModel')!=frozen['tofModel']:raise ValueError('Cannot replace frozen saved timing')
        geometry=self.root/'attenuation-geometry-v309';self.timing_reader=Reader(geometry);gm=load(geometry/'manifest.json');desc=gm['summary'].get('timingGeometryV311',{})
        if desc.get('passed') is not True or desc.get('contract')!='miphys-saved-timing-geometry-v311' or desc.get('file')!='bore-clips-v311.npy':raise ValueError('Projector lacks build-time TOF clipping geometry; no tracing fallback')
        shared={k:v for k,v in gm['files'].items() if '/' not in k}
        if not checked(geometry,shared):raise ValueError('Saved timing shared geometry checksum mismatch')
        self.bore=np.load(geometry/desc['file'],mmap_mode='r',allow_pickle=False)
        if digest(geometry/desc['file'])!=desc.get('sha256') or self.bore.shape!=(self.timing_reader.plan['transverseFamilies'],4,2) or self.bore.dtype!=np.dtype('<f8'):raise ValueError('Saved TOF clipping checksum/shape mismatch')
        from miphys_native_runtime_v212 import prepare_spec
        self.timing_lib=ct.CDLL(prepare_spec(Path(request.get('_applicationRootV286',str(Path.cwd()/'merged-application-v286')))/'native311','timing311'))
        self.timing_fn=self.timing_lib.timing311
        self.timing_fn.argtypes=[ct.c_void_p]*6+[ct.c_uint64]+[ct.c_void_p]*3+[ct.c_uint32]+[ct.c_void_p]*4+[ct.c_uint32,ct.c_void_p,ct.c_uint32,ct.c_double,ct.c_void_p]
        self.timing_fn.restype=ct.c_int
        self.timing_model=frozen['tofModel'];self.saved_timing_v311=True
        identity=dict(contract=CONTRACT,model=self.timing_model,geometrySha256=digest(geometry/'manifest.json'),source={name:digest(Path(__file__).with_name(name)) for name in ('miphys_saved_timing_v311.py','miphys_saved_timing_v311.cpp')})
        self.timing_identity=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.timing_tasks={};self.timing_scales={};self.timing_checked=set()
        for index,task in enumerate(self.timing_reader.plan['scaleTasks']):self.timing_tasks.setdefault(task['chunk'],[]).append((index,task))
        self.emission=np.asarray(self.manifest['configuration']['grid'],dtype='<i4');self.offset=np.asarray(self.timing_reader.plan['grid']['emissionOffset'],dtype='<i4')
        self.progress_root=Path(request.get('_applicationRootV286',str(Path.cwd()/'merged-application-v286'))).parent/'saved-timing-progress-v311'
        self.progress_root.mkdir(parents=True,exist_ok=True);self.timing_pairs=0;self.timing_seconds=0.;self._timing_last=0.

    def scale_block(self,index):
        if index not in self.timing_scales:
            folder=self.timing_reader.root/'scales';stem=f'{index:06d}';receipt=load(folder/(stem+'.json'))
            if index not in self.timing_checked:
                if not checked(folder,receipt['files']):raise ValueError('Saved timing path scales checksum mismatch')
                self.timing_checked.add(index)
            scales=read_scales(self.timing_reader.root,index,receipt,verify=False);ex=mm(folder/(stem+'.exc'),'<u4').reshape(-1,2)
            self.timing_scales={index:(scales,ex,ex[:,0]>>16)}
        return self.timing_scales[index]

    def kernel(self,pair,voxels,scale,overrides,edges):
        r=self.timing_reader;t,z=r.ids(pair);order=r.record(t,z)
        voxels=np.ascontiguousarray(voxels,dtype='<u4');edges=np.ascontiguousarray(edges,dtype='<f8');overrides=np.ascontiguousarray(overrides,dtype='<u4')
        bins=len(edges)-1
        if len(voxels)*bins>8388608:raise ValueError('Per-pair saved TOF buffer exceeds 64 MiB')
        result=np.empty((len(voxels),bins),dtype='<f8')
        code=self.timing_fn(ptr(r.xh[t]),ptr(r.zh[z]),ptr(r.xt),ptr(r.zt),ptr(r.axes),ptr(order),len(order),ptr(scale),ptr(r.dims),ptr(overrides),len(overrides),ptr(self.bore[t]),ptr(self.emission),ptr(self.offset),ptr(voxels),len(voxels),ptr(edges),bins,self.timing_model['settings']['timingFwhmPs'],ptr(result))
        if code:raise ValueError('Saved timing decoder rejected geometry: '+str(code))
        return result

    def project(self,chunk,image=None,values=None,out=None,timing=None):
        if timing!=self.timing_model:raise ValueError('TOF differs from frozen saved timing model')
        if (image is None)==(values is None):raise ValueError('Choose timing forward or transpose')
        from miphys_tof_v106 import edges
        bins=timing['settings']['binCount']+2;ee=edges(timing);count=int(chunk['pairs'])
        if image is not None:
            if np.shape(image)!=self.shape or not np.isfinite(image).all():raise ValueError('Invalid timing image')
            result=np.zeros((count,bins));x=np.asarray(image).ravel()
        else:
            values=np.asarray(values)
            if values.shape!=(count,bins) or not np.isfinite(values).all():raise ValueError('Invalid timing vector')
            result=np.zeros(self.shape) if out is None else out
            if result.shape!=self.shape or not result.flags.c_contiguous:raise ValueError('Invalid timing transpose output')
        ci=next(i for i,c in enumerate(self.chunks) if c['folder']==chunk['folder']);full=self.chunks[ci];selected=chunk.get('_selectedRows');selected=np.arange(full['pairs']) if selected is None else np.asarray(selected)
        if len(selected)!=count or np.any(selected<0) or np.any(selected>=full['pairs']) or (len(selected)>1 and np.any(np.diff(selected)<=0)):raise ValueError('Invalid selected timing rows')
        pairs=mm(self.root/full['folder']/'pairs.bin','<u4').reshape(-1,2)
        offsets=self._array(full,'indptr.bin','<u8',int(full['pairs'])+1);vmap=self._array(full,'voxel.bin','<u4',int(full['entries']));coeff=self._array(full,'length_mm.bin','<f8',int(full['entries']))
        factor=self.factors(chunk);plane=self.nx*self.ny;started=time.perf_counter()
        tasks=self.timing_tasks[ci];begins=[v['begin'] for i,v in tasks]
        for local,row in enumerate(selected):
            task_index=int(np.searchsorted(begins,int(row),side='right'))-1;index,task=tasks[task_index];scales,ex,exrows=self.scale_block(index);within=int(row)-task['begin']
            first,last=map(int,offsets[int(row):int(row)+2]);v=vmap[first:last];z=v//plane;keep=(z>=self.start)&(z<self.stop)
            if np.any(keep):
                a,b=np.searchsorted(exrows,[within,within+1]);ov=ex[a:b].copy();ov[:,0]&=65535
                k=self.kernel(pairs[row],v[keep],scales[within],ov,ee);column=((z[keep]-self.start)//self.factor)*plane+v[keep]%plane
                w=np.asarray(coeff[first:last])[keep]*self.coefficient_scale*(factor if np.isscalar(factor) else factor[local])
                if image is not None:result[local]=(w*x[column])@k
                else:np.add.at(result.ravel(),column,w*(k@values[local]))
            self.timing_pairs+=1
            now=time.perf_counter()
            if now-self._timing_last>=5 or local+1==count:
                self._timing_last=now
                atomic(self.progress_root/(socket.gethostname()+'-'+str(os.getpid())+'.json'),dict(stage='Saved-geometry TOF '+('forward' if image is not None else 'transpose'),chunk=ci,pairsDone=local+1,pairsTotal=count,totalPairsProcessed=self.timing_pairs,elapsedChunkSeconds=now-started,processCpuSeconds=time.process_time(),updatedAt=time.time(),expandedTimingBytes=0))
                print(f'Saved TOF: chunk {ci}, pairs {local+1}/{count}, {((local+1)/max(1e-9,now-started)):.1f} pairs/s; no timing matrix written',flush=True)
        self.timing_seconds+=time.perf_counter()-started
        return result
