"""Compiled float64 directional FP/adjoint, with fused acquisition sensitivity.

Retains the immutable v140--146 model, quadrature, caches and patient law.
No coefficient matrix, response pruning, quantization or fast-math is introduced.
"""
import ctypes as C
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
import numpy as np

CONTRACT='miphys-directional-projector-v149'
LIBRARIES={}
PREPARED={}

class Frame(C.Structure):
    _fields_=[(n,C.c_int64) for n in 'rays detectors nx ny nz start stop factor bins begin end'.split()]+[(n,C.c_double) for n in ('scale','sigma')]+[(n,C.c_void_p) for n in 'lptr rptr lid rid lp rp blocks channels a b weight enter leave trans low high edges image values backvalues tofedges projection back active counts'.split()]

def prepare(folder):
    from miphys_native_runtime_v212 import prepare_spec
    return prepare_spec(folder,'projector')

def library(op):
    if hasattr(op,'_projector149_library'):return op._projector149_library
    if op.manifest.get('compactDirectional'):
        from miphys_directional_compact_v142 import load_state
        folder=load_state(op)['base']
    else:folder=op.root
    path=prepare(folder)
    if path not in LIBRARIES:
        lib=C.CDLL(path);lib.projector_frame_size.restype=C.c_size_t
        if lib.projector_frame_size()!=C.sizeof(Frame):raise RuntimeError('Directional projector ABI mismatch')
        lib.projector_index.argtypes=[C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_int];lib.projector_index.restype=C.c_void_p
        lib.projector_index_free.argtypes=[C.c_void_p];lib.projector_index_free.restype=None
        for name in ('projector_active','projector_batch'):
            f=getattr(lib,name);f.argtypes=[C.c_void_p,C.POINTER(Frame),C.c_void_p,C.c_int];f.restype=C.c_int
        lib.projector_record.argtypes=[C.POINTER(Frame),C.c_int64,C.c_int64]+[C.c_void_p]*7+[C.c_int];lib.projector_record.restype=C.c_int
        from miphys_directional_cpu_v193 import configure
        configure(lib)
        LIBRARIES[path]=lib
    op._projector149_library=LIBRARIES[path];op._projector149_path=path
    return LIBRARIES[path]

def bind(frame,refs,name,value,dtype='<f8'):
    if value is None:setattr(frame,name,None);return
    a=np.ascontiguousarray(value,dtype=dtype);refs[name]=a;setattr(frame,name,a.ctypes.data)

def checked(status,error):
    if status:raise ValueError(error.value.decode())

def skip_response(cache,indices,directions,entries):
    """Seek past an unused prefix without interpolating/decompressing it.

Input signatures and frame bounds remain checked. Only requested ray intervals
are evaluated; skipped packets cannot contribute to this measured chunk.
"""
    cache.calls+=1
    if cache.reader is None or cache.calls>cache.saved['calls']:return
    h=hashlib.sha256()
    for a,dtype in ((indices,'<u4'),(directions,'<f8'),(entries,'<f8')):h.update(memoryview(np.ascontiguousarray(a,dtype=dtype)).cast('B'))
    header=cache.reader.read(40)
    if len(header)!=40 or header[:32]!=h.digest():raise ValueError('Directional response cache input checksum mismatch')
    size=struct.unpack('<Q',header[32:])[0];offset=cache.reader.tell()
    if size>64*1024**2 or offset+size>cache.saved['bytes']:raise ValueError('Invalid directional response cache frame')
    cache.reader.seek(offset+size)

def compact_batches(s,spec):
    from miphys_directional_compact_v142 import groups
    from miphys_directional_response_cache_v146 import session
    ordinal=0;i=spec['incident']
    with session(s,i):
        for batch in groups(s,i):
            a,b,d,weights,ea,eb,jj,en,ex=batch;n=len(jj)
            begin=max(0,spec['rayStart']-ordinal);end=min(n,spec['rayStop']-ordinal);ordinal+=n
            if begin>=end:
                if ordinal>=spec['rayStop']:break
                if s['use']:
                    cache=s['table'].session
                    skip_response(cache,np.full(n,i,dtype='<u4'),-d,ea);skip_response(cache,jj,d,eb)
                continue
            if s['use']:
                left=s['table'].many(np.full(n,i,dtype='<u4'),-d,ea);right=s['table'].many(jj,d,eb)
            else:
                ptr=np.arange(n+1,dtype='<u8');left=(ptr,np.full(n,i,dtype='<u4'),np.ones(n));right=(ptr,jj.astype('<u4'),np.ones(n))
            yield batch,left,right,begin,end
            if ordinal>=spec['rayStop']:break

def compact(op,chunk,lib,f,refs,error,metrics):
    from miphys_directional_compact_v142 import load_state
    from miphys_directional_attenuation_v141 import compact_runtime_cache
    s=load_state(op);spec=chunk['factorized'];cfg=s['cfg'];n=len(s['scanner']['ids'])
    if not (0<=spec['incident']<n-1 and 0<=spec['rayStart']<spec['rayStop']):raise ValueError('Invalid compact ray interval')
    if f.bins>1 and not s['timing']:raise ValueError('Directional TOF requires path-specific timing')
    cache=compact_runtime_cache(op,s);keys=cache.pairs(chunk);selected=chunk.get('_selectedRows');rows=None
    if selected is not None:
        selected=np.asarray(selected,dtype=np.int64)
        if len(selected)!=chunk['pairs'] or np.any(selected<0) or np.any(selected>=len(keys)) or np.any(selected[1:]<=selected[:-1]):raise ValueError('Invalid selected directional rows')
        if not len(selected):return
        rows=np.full(len(keys),-1,dtype='<i8');rows[selected]=np.arange(len(selected))
    elif len(keys)!=chunk['pairs']:raise ValueError('Directional pair count mismatch')
    index=lib.projector_index(keys.ctypes.data,None if rows is None else rows.ctypes.data,len(keys),error,len(error))
    if not index:raise ValueError(error.value.decode())
    low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2;high=low+cfg['fovMm']
    f.detectors=n
    for name,value,dtype in [('blocks',s['scanner']['blocks'],'<i8'),('channels',s['channelWeights'],'<f8'),('low',low,'<f8'),('high',high,'<f8'),('edges',np.concatenate([np.linspace(low[j],high[j],int(cfg['grid'][j])+1)[1:-1] for j in range(3)]),'<f8')]:bind(f,refs,name,value,dtype)
    t=time.perf_counter();previous=dict(s.get('_responseMetrics',{}));ordinal=None
    prior_reads=cache.readSeconds;prior_bytes=cache.bytesRead
    try:
        from miphys_directional_cpu_v193 import batches
        for batch,left,right,begin,end in batches(op,s,spec,compact_batches):
            metrics['generationSeconds']+=time.perf_counter()-t
            a,b,d,w,ea,eb,jj,en,ex=batch;f.rays=len(a);f.begin=begin;f.end=end
            if ordinal is None:ordinal=spec['rayStart']-begin
            for name,value,dtype in [('lptr',left[0],'<u8'),('lid',left[1],'<u4'),('lp',left[2],'<f8'),('rptr',right[0],'<u8'),('rid',right[1],'<u4'),('rp',right[2],'<f8'),('a',a,'<f8'),('b',b,'<f8'),('weight',w,'<f8'),('enter',en,'<f8'),('leave',ex,'<f8'),('active',np.zeros(len(a),dtype='u1'),'u1')]:bind(f,refs,name,value,dtype)
            t=time.perf_counter();checked(lib.projector_active(index,C.byref(f),error,len(error)),error);metrics['nativeSeconds']+=time.perf_counter()-t
            ix=np.flatnonzero(refs['active']);trans=np.ones(len(a))
            t=time.perf_counter()
            if len(ix) and 'transmission' in s:
                if cache.manifest is not None:
                    trans[ix]=cache.factors(spec['incident'],ordinal+ix)
                    metrics['attenuationCachedRays']=metrics.get('attenuationCachedRays',0)+len(ix)
                else:
                    trans[ix]=s['transmission'](a[ix],b[ix])
                    metrics['attenuationIntegratedRays']=metrics.get('attenuationIntegratedRays',0)+len(ix)
            ordinal+=len(a)
            if not np.isfinite(trans).all() or np.any(trans<0) or np.any(trans>1):raise ValueError('Invalid regenerated patient transmission')
            metrics['attenuationSeconds']+=time.perf_counter()-t;bind(f,refs,'trans',trans)
            t=time.perf_counter();checked(lib.projector_batch(index,C.byref(f),error,len(error)),error);metrics['nativeSeconds']+=time.perf_counter()-t;t=time.perf_counter()
    finally:
        lib.projector_index_free(index)
        metrics['attenuationCacheReadSeconds']=cache.readSeconds-prior_reads
        metrics['attenuationCacheBytesRead']=cache.bytesRead-prior_bytes
        current=s.get('_responseMetrics',{})
        for key in ('cachedRays','regeneratedRays','cacheReadSeconds','nativeSeconds'):
            metrics['response'+key[0].upper()+key[1:]]=current.get(key,0)-previous.get(key,0)

def project(op,chunk,image=None,values=None,out=None,timing=None,backvalues=None,fused=False):
    if (image is None)==(values is None):raise ValueError('Choose directional forward or transpose')
    if fused and image is None:raise ValueError('Fused projection requires an image')
    if backvalues is not None and not fused:raise ValueError('Sensitivity weights require fused projection')
    if getattr(op,'_cpu257',None) is not None:
        return op._cpu257.project(chunk,image=image,values=values,out=out,timing=timing,backvalues=backvalues,fused=fused)
    if getattr(op,'_cpu253',None) is not None and not timing and not fused:
        return op._cpu253.project(chunk,image=image,values=values,out=out)
    total=time.perf_counter();forward=image is not None;bins=timing['settings']['binCount']+2 if timing else 1;shape=(chunk['pairs'],bins) if timing else (chunk['pairs'],)
    f=Frame(nx=op.nx,ny=op.ny,nz=op.nz,start=op.start,stop=op.stop,factor=op.factor,bins=bins,scale=op.coefficient_scale);refs={}
    projection=np.zeros(shape) if forward else None
    back=(np.zeros(op.shape) if out is None else out) if not forward or fused else None
    if back is not None and (back.shape!=op.shape or back.dtype!=np.float64 or not back.flags.c_contiguous or not back.flags.writeable):raise ValueError('Directional output must be writable contiguous float64 with image shape')
    if forward and np.shape(image)!=op.shape:raise ValueError('Directional image shape mismatch')
    if not forward and np.shape(values)!=shape:raise ValueError('Directional projection shape mismatch')
    if backvalues is not None and np.shape(backvalues)!=shape:raise ValueError('Directional sensitivity weight shape mismatch')
    for name,value in [('image',image),('values',values),('backvalues',backvalues),('projection',projection),('back',back)]:bind(f,refs,name,value)
    bind(f,refs,'counts',np.zeros(3,dtype='<u8'),'<u8')
    if timing:
        from miphys_tof_v106 import edges
        bind(f,refs,'tofedges',edges(timing));f.sigma=timing['settings']['timingFwhmPs']/math.sqrt(8*math.log(2))
    lib=library(op);error=C.create_string_buffer(1024)
    from miphys_directional_cpu_v193 import begin_pass
    begin_pass(lib)
    metrics=dict(calls=1,fusedCalls=int(fused),generationSeconds=0.,nativeSeconds=0.,attenuationSeconds=0.)
    if chunk['factorized']['format']=='directional-regenerated-f64-v142':compact(op,chunk,lib,f,refs,error,metrics)
    else:
        from miphys_directional_packed_v140 import records
        t=time.perf_counter()
        for row,p,reverse,col,w,delay in records(op,chunk):
            metrics['generationSeconds']+=time.perf_counter()-t
            if timing and delay is None:raise ValueError('Directional TOF requires path-specific timing')
            arrays=[np.ascontiguousarray(v,dtype=dtype) if v is not None else None for v,dtype in zip((row,p,reverse,col,w,delay),('<i8','<f8','u1','<i8','<f8','<f8'))]
            t=time.perf_counter();checked(lib.projector_record(C.byref(f),len(row),len(col),*[a.ctypes.data if a is not None else None for a in arrays],error,len(error)),error);metrics['nativeSeconds']+=time.perf_counter()-t
            refs['counts']+=np.array([1,len(col),len(row)],dtype='<u8');t=time.perf_counter()
    metrics.update(zip(('rays','voxelSegments','pairOutcomes'),map(int,refs['counts'])));metrics['elapsedWorkerSeconds']=time.perf_counter()-total
    accumulated=getattr(op,'_projector149_metrics',{})
    for key,value in metrics.items():accumulated[key]=accumulated.get(key,0)+value
    op._projector149_metrics=accumulated
    return (projection,back) if fused else projection if forward else back

def report(op,root):
    """One small cumulative file per worker, overwritten at chunk boundaries."""
    if getattr(op,'post_response_v290',False):op.report(root)
    if getattr(op,'_cpu257',None) is not None:op._cpu257.report(root)
    if getattr(op,'_cpu253',None) is not None:op._cpu253.report(root)
    if not hasattr(op,'_projector149_metrics'):return
    from miphys_directional_cluster_v134 import atomic
    folder=Path(root)/'projection-profile-v149';folder.mkdir(exist_ok=True)
    import socket
    atomic(folder/('%s-%s.json'%(socket.gethostname(),os.getpid())),dict(contract=CONTRACT,cpuOptimization='directional-cpu-v193',backend=op._projector149_path,cacheKey=op.manifest.get('key'),precision='float64; no fast-math',updatedAt=time.time(),timingScope='cumulative worker seconds, not wall time',**op._projector149_metrics))


def summarize(root):
    profiles=[]
    for path in sorted((Path(root)/'projection-profile-v149').glob('*.json')):
        value=json.loads(path.read_text())
        if value.get('contract')!=CONTRACT:raise ValueError('Unknown projector profile contract')
        profiles.append(value)
    names=('calls','fusedCalls','rays','voxelSegments','pairOutcomes','generationSeconds','nativeSeconds','attenuationSeconds','responseCachedRays','responseRegeneratedRays','responseCacheReadSeconds','responseNativeSeconds','attenuationCachedRays','attenuationIntegratedRays','attenuationCacheReadSeconds','attenuationCacheBytesRead','elapsedWorkerSeconds')
    result=dict(contract=CONTRACT,workersReporting=len(profiles),lastUpdatedAt=max((v['updatedAt'] for v in profiles),default=None),
        scope='Completed legacy chunk calls; cumulative worker seconds, not elapsed wall time. Response read/native timings are included within generationSeconds.',
        totals={name:sum(v.get(name,0) for v in profiles) for name in names})
    version='257' if (Path(root)/'directional-cpu-v257.json').exists() else '253'
    selection=Path(root)/('directional-cpu-v'+version+'.json')
    if selection.exists():
        plan=json.loads(selection.read_text());attempt=plan.get('owner');fast=[]
        for path in sorted((Path(root)/('cpu-profiles-v'+version)).glob('*.json')):
            v=json.loads(path.read_text())
            if v.get('contract')=='directional-cpu-v'+version and v.get('attempt')==attempt:fast.append(v)
        fields=('calls','fusedCalls','tofCalls','fusedWorkerSeconds','voxelSegments','forwardCalls','backCalls','forwardWorkerSeconds','backWorkerSeconds','elapsedWorkerSeconds','generationSeconds','nativeSeconds','packingSeconds','cacheHits','cacheBuilds','cacheBypasses','cacheReadBytes','cacheWrittenBytes','cacheReadSeconds','routingHits','routingMisses')
        result['cpuRecipe']=dict(enabled=plan.get('enabled',False),reason=plan.get('reason'),workersReporting=len(fast),
            scope='Current attempt only; cumulative worker seconds, not wall time. Consult job stage timings for production wall time.',
            totals={name:sum(v.get(name,0) for v in fast) for name in fields})
    post=[]
    for path in sorted((Path(root)/'post-response-profiles-v290').glob('*.json')):
        value=json.loads(path.read_text())
        if value.get('contract')!='miphys-post-projection-response-v290':raise ValueError('Unknown post-response profile')
        post.append(value)
    if post:
        result['postResponseV290']=dict(workersReporting=len(post),incidentRoots=sorted({p['incidentRoot'] for p in post}),scope='Cumulative worker seconds including retries; not wall time. Detector response is excluded from projectionSeconds.',totals={k:sum(p.get(k,0) for p in post) for k in ('projectionSeconds','responseSeconds','projectionCalls','responseCalls','backprojectionSeconds','responseTransposeSeconds')})

    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True,help='Saved run directory; summarize existing projection profiles without changing data')
    print(json.dumps(summarize(parser.parse_args().report),indent=2))
