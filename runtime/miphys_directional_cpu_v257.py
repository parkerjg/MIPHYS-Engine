"""Website adapter for the shared acquisition/reconstruction directional CPU recipe kernel.

No reconstruction update, detector response law, measured data, or checkpoint
algorithm is replaced here. Recipes are lossless; plans stay bounded and are
released after each 4096-ray block. Selected rows retain their original order.
"""
import atexit
import contextlib
from collections import OrderedDict
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import numpy as np
import miphys_cpu_recipe_native_v257 as N
from miphys_cpu_recipe_store_v253 import admission,explicit_admission,open_store,atomic

VERSION='directional-cpu-v257'
REPORT='directional-cpu-v257.json'
ROUTING_BYTES=256*2**20
AUXILIARY_BYTES=ROUTING_BYTES+256*2**20
REFERENCE_RESPONSE_SHA='7b5fef73d6ff5f13774ba7aef19f94cb2378e85726ef7fe9a513a3634cbfdeb5'
NATIVE={}

def eligibility(request,source,op):
    reconstruction=request.get('kind')=='reconstruction'
    effects=request.get('corrections',{}) if reconstruction else request.get('acquisitionPhysics',{})
    checks=[
        (request.get('cpuProjectorVersion',0)==257,'Existing CPU backend requested'),
        (request.get('kind') in ('acquisition','reconstruction') and source.get('kind')=='acquisition','Acquisition or saved-acquisition reconstruction required'),
        (bool(effects.get('empiricalDetector')),'Directional #12 is off'),
        (bool(source.get('empiricalDetectorModel')),'Saved #12 model required'),
        (bool(op.manifest.get('compactDirectional')),'Compact directional operator required'),
        (bool(op.chunks) and all(c.get('factorized',{}).get('format')=='directional-regenerated-f64-v142' for c in op.chunks),'Angular/packed operator retains its existing shared implementation'),
        (not reconstruction or 1<=request.get('subsets',1)<=8,'Supported subset count is 1 through 8'),
        (not request.get('reportUnsupportedMcBins'),'Unsupported-bin controls retain the existing backend'),
        (op.factor==1 and op.start==0 and op.stop==op.nz,'Full native axial grid required'),
    ]
    return dict(enabled=all(ok for ok,_ in checks),reason=next((why for ok,why in checks if not ok),'Shared scalar/TOF forward, transpose and fused sensitivity'))

def libraries(base):
    from miphys_native_runtime_v212 import prepare_spec
    paths=[prepare_spec(base,k) for k in ('recipe257','recipe-encode253')]
    key=tuple(paths)
    if key not in NATIVE:
        lib=N.library(paths[0]);encoder=C.CDLL(paths[1]);encoder.encode230.argtypes=[C.c_int]*7+[C.c_void_p]*10+[C.c_int];encoder.encode230.restype=C.c_int
        NATIVE[key]=(lib,encoder)
    return (*NATIVE[key],paths)

def account_root(request):
    cache=Path(request['cache']).resolve()
    for p in cache.parents:
        if p.name=='geometry_jobs':return p.parent
    # Custom installations use an explicitly saved root, never a filesystem root.
    if request.get('scratchRoot'):
        root=Path(request['scratchRoot']).resolve()
        if root!=Path('/') and cache.is_relative_to(root):return root
    raise ValueError('Cannot identify the MIPHYS directory for the shared recipe cache')

def prepare(root,request,op):
    root=Path(root);source=json.loads((Path(request['acquisition'])/'request.json').read_text()) if request.get('acquisition') else request
    selected=eligibility(request,source,op)
    report=dict(contract=VERSION,**selected,precision='float64; no fast-math, pruning or quantization',
                scope='Shared acquisition/reconstruction scalar and TOF application; fused forward/sensitivity; unchanged readout and OSEM updates',
                applicationModes=['forward','transpose','fused-forward-sensitivity'],timingModes=['scalar','binned-tof-with-tails'],
                productionSpeedupMeasured=False,reference='v253 factorized CPU kernel; v257 shared scalar/TOF and fused validation; full-job speedup unmeasured')
    if not selected['enabled']:atomic(root/REPORT,report);return report
    from miphys_directional_compact_v142 import load_state
    state=load_state(op)
    if not state.get('use') or state.get('angular'):raise ValueError('Selected fast CPU operator requires straight-ray directional MC')
    if hashlib.sha256(Path(__file__).with_name('miphys_directional_native_v146.cpp').read_bytes()).hexdigest()!=REFERENCE_RESPONSE_SHA:
        raise ValueError('The MC response implementation differs from the validated recipe encoder')
    _,_,paths=libraries(state['base'])
    scratch=account_root(request);folder=scratch/'cpu_recipe_cache_v253'
    owner=hashlib.sha256(uuid.uuid4().bytes).hexdigest()
    cache=explicit_admission(folder,owner,request.get('cpuRecipeCacheGiB'));budget=cache['budget']
    report.update(cacheFolder=str(folder),owner=owner,operatorManifestSha256=hashlib.sha256((op.root/'manifest.json').read_bytes()).hexdigest(),
                  operatorRoot=str(op.root),**cache,libraries=paths,
                  cachePolicy='Source- and attenuation-independent recipes; default 64 GiB managed budget. Always read matching bundles; build missing bundles within the explicit budget.',
                  budgetScope='Explicit recipe budget; 10 GiB filesystem headroom. No recursive scratch inventory. Provider quotas still apply. Projection checkpoints are scientific stage results and are retained separately.',
                  runStartedAt=time.time())
    if source.get('tofModel') and (request.get('kind')!='reconstruction' or request.get('corrections',{}).get('tof')):
        from miphys_tof_kernel_cache_v273 import admission as kernel_admission
        folder=Path(source['cache']).resolve()/'tof-kernel-cache-v273'
        report['tofKernelCache']=kernel_admission(folder,owner,request.get('tofKernelCacheGiB'))
        report['tofPreparationModel']=source['tofModel']
        print('TOF KERNEL v273: exact Gaussian bin weights, geometric segments, and tails cached independently of source/effect weights; budget %.1f GiB'%(report['tofKernelCache']['budget']['limitBytes']/2**30),flush=True)
    atomic(root/REPORT,report)
    print('CPU PROJECTOR v257: enabled; shared acquisition/reconstruction FP64; scalar + TOF + fused sensitivity; '+('exact streaming; recipe cache disabled: '+cache['cacheWarning'] if cache['cacheMode']=='streaming' else 'cache budget %.1f GiB; completed bundles survive jobs'%(budget['limitBytes']/2**30)),flush=True)
    return report

def attach(op,root):
    path=Path(root)/REPORT
    if not path.exists():return
    doc=json.loads(path.read_text())
    if not doc.get('enabled'):return
    if doc.get('contract')!=VERSION or str(op.root)!=doc['operatorRoot'] or hashlib.sha256((op.root/'manifest.json').read_bytes()).hexdigest()!=doc['operatorManifestSha256']:raise ValueError('Fast CPU operator identity changed after preparation')
    op._cpu257=Backend(op,doc)

def encode(lib,table,index,direction,entry):
    index=np.ascontiguousarray(index,dtype='<u4');direction=np.ascontiguousarray(direction,dtype='<f8');entry=np.ascontiguousarray(entry,dtype='<f8')
    n=len(index);tag=np.empty(n,dtype='<u8');coord=np.empty((n,2),dtype='<f8');error=C.create_string_buffer(1024)
    if direction.shape!=(n,3) or entry.shape!=(n,2):raise ValueError('Invalid MC interpolation input shape')
    data=(table.p,table.a,table.normals,table.size,index,direction,entry,tag,coord)
    rc=lib.encode230(n,table.nf,table.nt,table.nz,table.grid,len(table.p),len(table.a),*[a.ctypes.data for a in data],error,len(error))
    if rc:raise ValueError(error.value.decode())
    return tag,coord

def generate(op,state,chunk,encoder,metrics):
    from miphys_directional_projector_v149 import compact_batches
    from miphys_directional_cpu_v193 import batches
    from miphys_directional_attenuation_v141 import compact_runtime_cache
    spec=chunk['factorized'];cache=compact_runtime_cache(op,state);pending={};held=0;count=0
    started=time.perf_counter()
    for batch,left,right,begin,end in batches(op,state,spec,compact_batches):
        a,b,d,w,ea,eb,jj,en,ex=batch;n=end-begin
        if n<=0:continue
        aa=np.ascontiguousarray(a[begin:end]);bb=np.ascontiguousarray(b[begin:end]);trans=np.ones(n)
        # Patient transmission is applied after loading a reusable ray recipe.
        lt,lc=encode(encoder,state['table'],np.full(n,spec['incident'],dtype='<u4'),-d[begin:end],ea[begin:end])
        rt,rc=encode(encoder,state['table'],jj[begin:end],d[begin:end],eb[begin:end])
        block=dict(a=aa,b=bb,weight=w[begin:end],enter=en[begin:end],leave=ex[begin:end],trans=trans,ltag=lt,lcoord=lc,rtag=rt,rcoord=rc)
        first=0
        while first<n:
            take=min(n-first,4096-held)
            for key,value in block.items():pending.setdefault(key,[]).append(np.ascontiguousarray(value[first:first+take]).copy())
            first+=take;held+=take
            if held==4096:
                result={k:np.concatenate(v,axis=0) for k,v in pending.items()};result['a']=result['a'].ravel();result['b']=result['b'].ravel()
                metrics['generationSeconds']=metrics.get('generationSeconds',0.)+time.perf_counter()-started
                yield result;started=time.perf_counter();pending={};held=0
        count+=n
    if count!=spec['rayStop']-spec['rayStart']:raise ValueError('Generated recipe interval differs from saved geometry')
    if held:
        result={k:np.concatenate(v,axis=0) for k,v in pending.items()};result['a']=result['a'].ravel();result['b']=result['b'].ravel()
        metrics['generationSeconds']=metrics.get('generationSeconds',0.)+time.perf_counter()-started
        yield result

class Backend:
    def __init__(self,op,doc):
        from miphys_directional_compact_v142 import load_state
        from miphys_prepared_cache_v274 import cache_source_digest
        self.op=op;self.doc=doc;self.state=load_state(op);self.lib,self.encoder,_=libraries(self.state['base'])
        self.store=open_store(doc);self.entries=OrderedDict();self.bytes=0;self.metrics={}
        from miphys_directional_cluster_v134 import encode as encode_state
        scanner_identity={k:self.state.get(k) for k in ('scanner','cfg','model','use','angular')}
        scanner_sha=hashlib.sha256(json.dumps(scanner_identity,default=encode_state,sort_keys=True,allow_nan=False).encode()).hexdigest()
        self.identity=dict(contract='directional-rays-v272',scanner=scanner_sha,
                           kernel=cache_source_digest(Path(__file__).with_name('miphys_cpu_recipe_v257.cpp')),
                           encoder=hashlib.sha256(Path(__file__).with_name('miphys_cpu_recipe_encode_v253.cpp').read_bytes()).hexdigest(),
                           generator=cache_source_digest(Path(__file__)),
                           runtimeSources={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in (
                               'miphys_cpu_recipe_native_v257.py','miphys_cpu_recipe_native_v253.py',
                               'miphys_directional_cpu_v193.py','miphys_directional_clip_v193.cpp',
                               'miphys_directional_compact_v142.py','miphys_directional_detector_v111.py',
                               'miphys_directional_native_v146.cpp','miphys_directional_attenuation_v141.py',
                               'miphys_voxel_attenuation_v68.py','cached_effects.py')})
        self.kernel_store=None
        if doc.get('tofKernelCache'):
            from miphys_tof_kernel_cache_v273 import Store
            kd=doc['tofKernelCache'];self.kernel_store=Store(kd['folder'],kd['owner'])
        # Only physical geometry and the numerical timing law belong here.
        physical={k:self.state.get(k) for k in ('scanner','cfg')}
        self.kernel_identity=dict(contract='physical-tof-kernel-v273',geometry=hashlib.sha256(json.dumps(physical,default=encode_state,sort_keys=True,allow_nan=False).encode()).hexdigest(),selection=[op.start,op.stop,op.factor],coefficientScale=op.coefficient_scale,kernel=self.identity['kernel'],generator=self.identity['generator'],storageCode=hashlib.sha256(Path(__file__).with_name('miphys_tof_kernel_cache_v273.py').read_bytes()).hexdigest(),raySources={k:self.identity['runtimeSources'][k] for k in ('miphys_directional_cpu_v193.py','miphys_directional_clip_v193.cpp','miphys_directional_compact_v142.py')})
        atexit.register(self.close)

    def close(self):
        for ctx,size in self.entries.values():ctx.close()
        self.entries.clear();self.bytes=0;self.store.close()
        if self.kernel_store:self.kernel_store.close()

    def context(self,chunk,selected):
        from miphys_directional_attenuation_v141 import compact_runtime_cache
        keys=compact_runtime_cache(self.op,self.state).pairs(chunk)
        labels=np.ones(len(keys),dtype='<i4');labels[selected]=0
        identity=(chunk['factorized']['pairSha256'],hashlib.sha256(labels.tobytes()).hexdigest())
        if identity in self.entries:
            value=self.entries.pop(identity);self.entries[identity]=value;self.metrics['routingHits']=self.metrics.get('routingHits',0)+1;return value[0],False
        reserve=128*2**20+keys.nbytes+labels.nbytes+65536
        while self.entries and self.bytes+reserve>ROUTING_BYTES:
            _,(old,size)=self.entries.popitem(last=False);old.close();self.bytes-=size
        ctx=N.Context(self.lib,self.op,self.state,keys,labels,2)
        size=ctx.stats['routingOwnedBytes']+keys.nbytes+labels.nbytes+ctx.refs['edges'].nbytes+65536
        retained=self.bytes+size<=ROUTING_BYTES
        if retained:self.entries[identity]=(ctx,size);self.bytes+=size
        self.metrics['routingMisses']=self.metrics.get('routingMisses',0)+1
        return ctx,not retained

    def project(self,chunk,image=None,values=None,out=None,timing=None,backvalues=None,fused=False):
        if (image is None)==(values is None):raise ValueError('Choose forward or transpose')
        if fused and image is None:raise ValueError('Fused projection requires an image')
        if backvalues is not None and not fused:raise ValueError('Sensitivity weights require fused projection')
        if timing and not self.state.get('timing'):raise ValueError('Directional TOF requires path-specific timing')
        t=time.perf_counter();forward=image is not None;mode='fused' if fused else 'forward' if forward else 'back';op=self.op
        bins,edges,sigma=N.timing_parameters(timing)
        count=int(chunk['factorized']['pairCount']);selected=np.asarray(chunk.get('_selectedRows',np.arange(count)),dtype='<i8')
        if selected.ndim!=1 or len(selected)!=chunk['pairs'] or np.any(selected<0) or np.any(selected>=count) or np.any(selected[1:]<=selected[:-1]):raise ValueError('Invalid selected directional rows')
        shape=(len(selected),bins) if timing else (len(selected),)
        x=np.ascontiguousarray(image if forward else values,dtype='<f8')
        if x.shape!=(op.shape if forward else shape) or not np.isfinite(x).all():raise ValueError('Invalid projector input')
        y=None if backvalues is None else np.ascontiguousarray(backvalues,dtype='<f8')
        if y is not None and (y.shape!=shape or not np.isfinite(y).all()):raise ValueError('Invalid sensitivity weights')
        if out is not None and (out.shape!=op.shape or out.dtype!=np.float64 or not out.flags.c_contiguous or not out.flags.writeable or np.shares_memory(out,x) or (y is not None and np.shares_memory(out,y))):raise ValueError('Invalid projector accumulation output')
        projection=np.zeros(shape) if forward else None
        back=np.zeros(op.shape) if fused or not forward else None
        metrics={}
        if len(selected):
            ctx,owned=self.context(chunk,selected)
            rowmap=np.full(count,-1,dtype='<i8');rowmap[selected]=np.arange(len(selected))
            spec=chunk['factorized'];identity={**self.identity,'physicalChunk':{k:spec[k] for k in ('incident','rayStart','rayStop','pairSha256')}}
            records=self.store.records(identity,spec['rayStop']-spec['rayStart'],lambda:generate(op,self.state,chunk,self.encoder,metrics),metrics)
            try:
                with contextlib.closing(self.plans(chunk,ctx,records,timing,metrics)) as plans:
                 for plan in plans:
                     tick=time.perf_counter()
                     plan.project_into(x if forward else None,y if fused else None if forward else x,projection,back,rowmap,len(selected),bins,edges,sigma,0)
                     stats=plan.stats();metrics['voxelSegments']=metrics.get('voxelSegments',0)+stats['traversedSegments']
                     metrics['nativeSeconds']=metrics.get('nativeSeconds',0.)+time.perf_counter()-tick
            finally:
                records.close()
                if owned:ctx.close()
        for result in (projection,back):
            if result is not None and not np.isfinite(result).all():raise ValueError('Nonfinite shared CPU result')
        for k,v in metrics.items():self.metrics[k]=self.metrics.get(k,0)+v
        elapsed=time.perf_counter()-t
        self.metrics['calls']=self.metrics.get('calls',0)+1;self.metrics['elapsedWorkerSeconds']=self.metrics.get('elapsedWorkerSeconds',0.)+elapsed
        self.metrics[mode+'Calls']=self.metrics.get(mode+'Calls',0)+1;self.metrics[mode+'WorkerSeconds']=self.metrics.get(mode+'WorkerSeconds',0.)+elapsed
        if timing:self.metrics['tofCalls']=self.metrics.get('tofCalls',0)+1
        if back is not None and out is not None:out+=back;back=out
        return (projection,back) if fused else projection if forward else back

    def plans(self,chunk,ctx,records,timing,metrics):
        from miphys_tof_kernel_cache_v273 import frames
        spec=chunk['factorized'];bins,edges,sigma=N.timing_parameters(timing)
        kernel=None
        if timing and self.kernel_store:
            identity={**self.kernel_identity,'physicalChunk':{k:spec[k] for k in ('incident','rayStart','rayStop')},'bins':bins,'finiteEdges':edges[1:-1].tolist(),'sigmaPs':sigma}
            kernel=self.kernel_store.chunk(identity,metrics)
        # Same bounded frames on cold and warm calls, including prebuild and OSEM.
        source=frames(records,self.op,bins) if kernel else records
        with kernel if kernel else contextlib.nullcontext() as bundle:
            ordinal=spec['rayStart']
            for arrays in source:
                n=len(arrays['weight'])
                if 'transmission' in self.state:
                    from miphys_directional_attenuation_v141 import compact_runtime_cache
                    cache=compact_runtime_cache(self.op,self.state)
                    trans=cache.factors(spec['incident'],np.arange(ordinal,ordinal+n,dtype='<i8')) if cache.manifest is not None else self.state['transmission'](arrays['a'].reshape(-1,3),arrays['b'].reshape(-1,3))
                    arrays={**arrays,'trans':np.ascontiguousarray(trans,dtype='<f8')}
                ordinal+=n
                plan=N.Plan(ctx,arrays)
                try:
                    plan.trace_mode(True)
                    if bundle:bundle.frame(arrays,plan,bins,edges,sigma)
                    yield plan
                    for k,v in plan.timing_stats().items():metrics[k]=metrics.get(k,0)+v
                finally:plan.close()
            if ordinal!=spec['rayStop']:raise ValueError('TOF physical ray interval incomplete')
            if bundle:bundle.finish()

    def prebuild(self,chunk):
        spec=chunk['factorized'];metrics={}
        identity={**self.identity,'physicalChunk':{k:spec[k] for k in ('incident','rayStart','rayStop','pairSha256')}}
        records=self.store.records(identity,spec['rayStop']-spec['rayStart'],lambda:generate(self.op,self.state,chunk,self.encoder,metrics),metrics)
        timing=self.doc.get('tofPreparationModel')
        try:
            if timing:
                ctx,owned=self.context(chunk,np.arange(spec['pairCount']))
                try:
                    for _ in self.plans(chunk,ctx,records,timing,metrics):pass
                finally:
                    if owned:ctx.close()
            else:
                for _ in records:pass
        finally:records.close()
        for k,v in metrics.items():self.metrics[k]=self.metrics.get(k,0)+v
        if metrics.get('cacheBypasses') or metrics.get('tofKernelChunkBypasses'):raise RuntimeError('Preparation cache budget or free space exhausted. Completed bundles are retained. Increase the displayed cache budget and resume preparation.')
        return metrics

    def report(self,root):
        import socket
        folder=Path(root)/'cpu-profiles-v257';folder.mkdir(exist_ok=True)
        atomic(folder/(socket.gethostname()+'-'+str(os.getpid())+'.json'),dict(contract=VERSION,updatedAt=time.time(),
               attempt=self.doc['owner'],scope='Cumulative worker seconds, not elapsed wall time; use job stage timings for wall time',**self.metrics))
