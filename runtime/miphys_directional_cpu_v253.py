"""Website adapter for the v249-tested scalar directional CPU recipe kernel.

No reconstruction update, detector response law, measured data, or checkpoint
algorithm is replaced here. Recipes are lossless; plans stay bounded and are
released after each 4096-ray block. Selected rows retain their original order.
"""
import atexit
from collections import OrderedDict
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import numpy as np
import miphys_cpu_recipe_native_v253 as N
from miphys_cpu_recipe_store_v253 import admission,open_store,atomic

VERSION='directional-cpu-v253'
REPORT='directional-cpu-v253.json'
ROUTING_BYTES=256*2**20
AUXILIARY_BYTES=ROUTING_BYTES+256*2**20
REFERENCE_RESPONSE_SHA='7b5fef73d6ff5f13774ba7aef19f94cb2378e85726ef7fe9a513a3634cbfdeb5'
NATIVE={}

def eligibility(request,source,op):
    corrections=request.get('corrections',{})
    checks=[
        (request.get('cpuProjectorVersion',0)==253,'Existing CPU backend requested'),
        (request.get('kind')=='reconstruction' and source.get('kind')=='acquisition','Saved acquisition reconstruction required'),
        (bool(corrections.get('empiricalDetector')),'Directional #12 correction is off'),
        (bool(source.get('empiricalDetectorModel')),'Saved #12 model required'),
        (bool(op.manifest.get('compactDirectional')),'Compact directional operator required'),
        (bool(op.chunks) and all(c.get('factorized',{}).get('format')=='directional-regenerated-f64-v142' for c in op.chunks),'Operator is outside scalar v142 scope'),
        (1<=request.get('subsets',1)<=8,'Supported subset count is 1 through 8'),
        (not any(v for k,v in corrections.items() if k not in ('empiricalDetector','attenuation')),'Additional reconstruction corrections retain the existing backend'),
        (not request.get('reportUnsupportedMcBins'),'Unsupported-bin controls retain the existing backend'),
        (op.factor==1 and op.start==0 and op.stop==op.nz,'Full native axial grid required for this release'),
    ]
    return dict(enabled=all(ok for ok,_ in checks),reason=next((why for ok,why in checks if not ok),'Validated scalar directional #12 CPU recipe path'))

def libraries(base):
    from miphys_native_runtime_v212 import prepare_spec
    paths=[prepare_spec(base,k) for k in ('recipe253','recipe-encode253')]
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
    raise ValueError('Cannot identify the MIPHYS scratch root for the 500 GB budget')

def prepare(root,request,op):
    root=Path(root);source=json.loads((Path(request['acquisition'])/'request.json').read_text()) if request.get('acquisition') else request
    selected=eligibility(request,source,op)
    report=dict(contract=VERSION,**selected,precision='float64; no fast-math, pruning or quantization',
                scope='Projector application and lossless recipes; existing measured readout, OSEM update and checkpoints retained',
                productionSpeedupMeasured=False,reference='v249 sampled CPU validation; no full-job speedup promised')
    if not selected['enabled']:atomic(root/REPORT,report);return report
    from miphys_directional_compact_v142 import load_state
    state=load_state(op)
    if not state.get('use') or state.get('angular') or state.get('timing'):raise ValueError('Selected fast CPU operator is not scalar directional MC')
    if hashlib.sha256(Path(__file__).with_name('miphys_directional_native_v146.cpp').read_bytes()).hexdigest()!=REFERENCE_RESPONSE_SHA:
        raise ValueError('The MC response implementation differs from the validated recipe encoder')
    _,_,paths=libraries(state['base'])
    scratch=account_root(request);folder=scratch/'cpu_recipe_cache_v253'
    owner=hashlib.sha256(uuid.uuid4().bytes).hexdigest()
    cache=admission(scratch,folder,owner);budget=cache['budget']
    report.update(cacheFolder=str(folder),owner=owner,operatorManifestSha256=hashlib.sha256((op.root/'manifest.json').read_bytes()).hexdigest(),
                  operatorRoot=str(op.root),**cache,libraries=paths,
                  cachePolicy='One immutable bundle per physical chunk, maximum 256 MB/bundle; at most 350 GB shared recipe cache. If admission is exhausted, regenerate exact recipes in bounded RAM.',
                  budgetScope='The 500 decimal GB ceiling governs optional recipe admission, not whether an acquisition or reconstruction may run. Unknown or exhausted space uses exact streaming without recipe-cache writes. Scientific outputs still need provider storage; unrelated writes are outside this budget.',
                  runStartedAt=time.time())
    atomic(root/REPORT,report)
    print('CPU PROJECTOR v253: enabled; exact FP64 directional #12; '+('exact streaming; recipe cache disabled: '+cache['cacheWarning'] if cache['cacheMode']=='streaming' else 'cache admission %.1f GB; measured other scratch %.1f GB'%(budget['limitBytes']/1e9,budget['otherScratch']['bytes']/1e9)),flush=True)
    return report

def attach(op,root):
    path=Path(root)/REPORT
    if not path.exists():return
    doc=json.loads(path.read_text())
    if not doc.get('enabled'):return
    if doc.get('contract')!=VERSION or str(op.root)!=doc['operatorRoot'] or hashlib.sha256((op.root/'manifest.json').read_bytes()).hexdigest()!=doc['operatorManifestSha256']:raise ValueError('Fast CPU operator identity changed after preparation')
    op._cpu253=Backend(op,doc)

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
        if 'transmission' in state:
            if cache.manifest is not None:trans=cache.factors(spec['incident'],np.arange(spec['rayStart']+count,spec['rayStart']+count+n,dtype='<i8'))
            else:trans=np.ascontiguousarray(state['transmission'](aa,bb),dtype='<f8')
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
        self.op=op;self.doc=doc;self.state=load_state(op);self.lib,self.encoder,_=libraries(self.state['base'])
        self.store=open_store(doc);self.entries=OrderedDict();self.bytes=0;self.metrics={}
        self.identity=dict(contract=VERSION,manifest=doc['operatorManifestSha256'],
                           kernel=hashlib.sha256(Path(__file__).with_name('miphys_cpu_recipe_v253.cpp').read_bytes()).hexdigest(),
                           encoder=hashlib.sha256(Path(__file__).with_name('miphys_cpu_recipe_encode_v253.cpp').read_bytes()).hexdigest(),
                           generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           runtimeSources={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in (
                               'miphys_directional_cpu_v193.py','miphys_directional_clip_v193.cpp',
                               'miphys_directional_compact_v142.py','miphys_directional_detector_v111.py',
                               'miphys_directional_native_v146.cpp','miphys_directional_attenuation_v141.py',
                               'miphys_voxel_attenuation_v68.py','cached_effects.py')})
        atexit.register(self.close)

    def close(self):
        for ctx,size in self.entries.values():ctx.close()
        self.entries.clear();self.bytes=0;self.store.close()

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

    def project(self,chunk,image=None,values=None,out=None):
        if (image is None)==(values is None):raise ValueError('Choose forward or transpose')
        t=time.perf_counter();mode='forward' if image is not None else 'back';op=self.op
        count=int(chunk['factorized']['pairCount']);selected=np.asarray(chunk.get('_selectedRows',np.arange(count)),dtype='<i8')
        if len(selected)!=chunk['pairs'] or np.any(selected<0) or np.any(selected>=count) or np.any(selected[1:]<=selected[:-1]):raise ValueError('Invalid selected directional rows')
        x=np.ascontiguousarray(image if image is not None else values,dtype='<f8')
        if x.shape!=(op.shape if mode=='forward' else (len(selected),)) or not np.isfinite(x).all():raise ValueError('Invalid projector input')
        if out is not None and (out.shape!=op.shape or out.dtype!=np.float64 or not out.flags.c_contiguous or not out.flags.writeable or np.shares_memory(out,x)):raise ValueError('Invalid projector accumulation output')
        if not len(selected):return np.zeros(0) if mode=='forward' else np.zeros(op.shape) if out is None else out
        ctx,owned=self.context(chunk,selected);result=np.zeros(count if mode=='forward' else op.shape)
        if mode=='back':value=np.zeros(count);value[selected]=x
        else:value=x
        spec=chunk['factorized'];identity={**self.identity,'physicalChunk':{k:spec[k] for k in ('incident','rayStart','rayStop','pairSha256')}}
        metrics={};records=self.store.records(identity,spec['rayStop']-spec['rayStart'],lambda:generate(op,self.state,chunk,self.encoder,metrics),metrics)
        try:
            for arrays in records:
                tick=time.perf_counter();plan=N.Plan(ctx,arrays)
                try:plan.trace_mode(True);plan.apply_into(mode,value,result,0)
                finally:plan.close()
                metrics['nativeSeconds']=metrics.get('nativeSeconds',0.)+time.perf_counter()-tick
            if not np.isfinite(result).all():raise ValueError('Nonfinite fast CPU result')
        finally:
            records.close()
            if owned:ctx.close()
        for k,v in metrics.items():self.metrics[k]=self.metrics.get(k,0)+v
        elapsed=time.perf_counter()-t
        self.metrics['calls']=self.metrics.get('calls',0)+1;self.metrics['elapsedWorkerSeconds']=self.metrics.get('elapsedWorkerSeconds',0.)+elapsed
        self.metrics[mode+'Calls']=self.metrics.get(mode+'Calls',0)+1;self.metrics[mode+'WorkerSeconds']=self.metrics.get(mode+'WorkerSeconds',0.)+elapsed
        if mode=='forward':return result[selected]
        if out is not None:out+=result;return out
        return result

    def report(self,root):
        import socket
        folder=Path(root)/'cpu-profiles-v253';folder.mkdir(exist_ok=True)
        atomic(folder/(socket.gethostname()+'-'+str(os.getpid())+'.json'),dict(contract=VERSION,updatedAt=time.time(),
               attempt=self.doc['owner'],scope='Cumulative worker seconds; production wall times remain in reconstruction stage timings',**self.metrics))
