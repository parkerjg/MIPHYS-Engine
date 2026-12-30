#!/usr/bin/env python3
"""Website acquisition / reconstruction jobs using an immutable native cache."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
import concurrent.futures as cf, multiprocessing as mp, json, time, base64, gzip
from pathlib import Path
import miphys_native_bootstrap_v215 as native_runtime
native_runtime.restore()
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
from miphys_cached_projector import CachedProjector
import miphys_streaming_v61 as streaming
ROOT=None;OP=None;READERS=None;COUNTS=None;PROJECTION_ROOT=None;OUTPUT_QUEUE=None;OUTPUT_FAILED=None;COLLECTOR=None

def atomic(path,obj):
 if Path(path).name=='progress.json':
  from miphys_tof_kernel_cache_v273 import summarize
  summarize(Path(path).parent,obj.get('chunksTotal'))
  from miphys_prepared_cache_v274 import record_timing_run
  record_timing_run(Path(path).parent)
 if progress_io.publish(path,obj):return
 arrays.commit()
 p=Path(path);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj));arrays.replace(t,p)
def init(root,readers=None,counts=None,output_queue=None,output_failed=None,verify_merged=False):
 global ROOT,OP,READERS,COUNTS,OUTPUT_QUEUE,OUTPUT_FAILED,PROJECTION_ROOT
 OUTPUT_QUEUE=output_queue;OUTPUT_FAILED=output_failed;PROJECTION_ROOT=None
 ROOT=Path(root);s=json.loads((ROOT/'request.json').read_text())
 from miphys_response_cache_runtime_v254 import install as install_response_cache_runtime
 install_response_cache_runtime()
 if s.get('manifestSha256'):
  import hashlib
  if hashlib.sha256((Path(s['cache'])/'manifest.json').read_bytes()).hexdigest()!=s['manifestSha256']:raise ValueError('Projector manifest changed after submission')
 if s.get('kind')!='acquisition' and s.get('acquisition'):
  parent=json.loads((Path(s['acquisition'])/'request.json').read_text())
  if parent.get('response','lengths')!=s.get('response','lengths'):raise ValueError('Acquisition/reconstruction projector response mismatch')
 from miphys_gaussian_noncollinearity_v82 import resolve
 if s.get('mergedProjectorV286'):s.update(_applicationRootV286=str(ROOT/'merged-application-v286'),_verifyFullV286=verify_merged)
 OP=resolve(s)
 READERS=readers;COUNTS=counts
 from miphys_intrinsic_pipeline_v93 import configure_native
 configure_native(__import__(__name__),ROOT)
 if s.get('cpuProjectorVersion')==257:
  from miphys_directional_cpu_v257 import attach as attach_cpu
 else:
  from miphys_directional_cpu_v253 import attach as attach_cpu
 attach_cpu(OP,ROOT)

def save_projection(path, values):
 if OUTPUT_QUEUE is None:
  raise RuntimeError('Projection output collector is not configured')
 if getattr(OP,'compact_pipeline_v301',False):
  from miphys_compact_values_v301 import encode
  values=encode(values)
 arrays.enqueue(OUTPUT_QUEUE,OUTPUT_FAILED,('array',str(path),values.copy()))

def worker(task):
 result=_worker_impl(task)
 if OUTPUT_QUEUE is not None:arrays.enqueue(OUTPUT_QUEUE,OUTPUT_FAILED,('worker_done',))
 return result

def _worker_impl(task):
 arrays.invalidate(ROOT)
 if getattr(OP,'_cpu257',None) is not None:
  # Share CPUs between memory-bounded processes; use the otherwise idle CPUs
  # for independent native TOF bins/rays, without duplicating pair vectors.
  allocated=min(int(os.environ.get('SLURM_CPUS_PER_TASK',len(COUNTS))),int(json.loads((ROOT/'request.json').read_text())['workers']))
  count=len(COUNTS);threads=max(1,allocated//count+(task[1]<allocated%count))
  OP._cpu257.metrics['nativeThreads']=OP._cpu257.lib.native_threads272(threads)
 if task[0]=='recipe_prebuild':
  from miphys_prebuild_recipes_v272 import worker as prepare_worker
  return prepare_worker(__import__(__name__),task)
 if task[0].startswith('intrinsic_'):
  from miphys_intrinsic_pipeline_v93 import worker as intrinsic_worker
  return intrinsic_worker(__import__(__name__),task)
 mode,group,indices=task;s=json.loads((ROOT/'request.json').read_text());out=np.zeros(OP.shape)
 if mode=='operator_sensitivity':
  from miphys_gaussian_noncollinearity_v82 import resolve
  op=resolve(s,selection={'start_native':0})
 else:op=OP
 out=np.zeros(op.shape)
 x=None if mode in ('attenuation_sensitivity','operator_sensitivity') else arrays.load(ROOT/('effective-source.npy' if mode=='effects_forward' else 'detector-source.npy' if mode=='forward' and s.get('detectorPsfModel',{}).get('contract')=='miphys-detector-psf-v90' else 'photon-source.npy' if mode=='forward' and s.get('nonCollinearityModel',{}).get('contract') in ('miphys-material-gaussian-acollinearity-v82','miphys-material-gaussian-mixture-v84') else 'annihilation-source.npy' if mode=='forward' and s.get('positronRangeModel') else 'truth.npy' if mode=='forward' else 'current.npy'))
 centers=None
 if mode=='attenuation_sensitivity':
  from cached_attenuation import model
  from cached_effects import transmission
  correction=model(s['acquisition'])
  with arrays.load(op.root/'detectors.npz',allow_pickle=False) as det:centers=det['centers_mm']
 for completed,i in enumerate(indices,1):
  c=op.chunks[i]
  from miphys_attenuation_v66 import ensure_chunk
  ensure_chunk(op,c)
  from miphys_energy_efficiency_v95 import pair_factors
  efficiency=pair_factors(op,c,s) if mode=='forward' else None
  info=streaming.row_info(op,c,gate=READERS)
  y=None if mode in ('forward','effects_forward','attenuation_sensitivity','operator_sensitivity') else arrays.load(Path(s['acquisition'])/'projection'/f'{i:06d}.npy')
  projection=np.zeros(int(c['pairs'])) if mode in ('forward','effects_forward') else None
  factor=pair_transmission(op,c,correction,centers,READERS) if mode=='attenuation_sensitivity' else None
  for data in streaming.batches(c,info):
   rows=data['rowIndices'];chunk=data['chunk']
   with streaming.resident(op,data):
    if projection is not None:
     if mode=='forward':projection[rows],_=op.forward_sensitivity_chunk(x,chunk,weights=efficiency[rows] if efficiency is not None else None,out=out)
     else:projection[rows]=op.forward_chunk(x,chunk)
     if efficiency is not None:projection[rows]*=efficiency[rows]
    elif mode=='operator_sensitivity':op.back_chunk(np.ones(len(rows)),chunk,out)
    elif mode=='attenuation_sensitivity':op.back_chunk(factor[rows],chunk,out)
    else:
     pred=op.forward_chunk(x,chunk);measured=y[rows]
     if np.any((measured>0)&(pred<=0)):raise ValueError('Positive data outside selected reconstruction support; reconstruct full coverage')
     op.back_chunk(np.divide(measured,pred,out=np.zeros_like(pred),where=pred>0),chunk,out)
   del data
  if projection is not None:
   save_projection((PROJECTION_ROOT or ROOT/('primary' if mode=='effects_forward' else 'projection'))/f'{i:06d}.npy',projection)
  from miphys_directional_projector_v149 import report as projection_report
  projection_report(op,ROOT)
  with COUNTS.get_lock():COUNTS[group]=completed
 return out

def pair_transmission(op,chunk,correction,centers,gate):
 from cached_effects import transmission
 path=op.root/chunk['folder']/'pairs.bin'
 if arrays.size(path)!=int(chunk['pairs'])*8:raise ValueError('Invalid detector pair file')
 pairs=streaming.read_array(path,'<u4',int(chunk['pairs'])*2,gate=gate).reshape(-1,2)
 if np.any(pairs>=len(centers)):raise ValueError('Invalid detector pair index')
 # Bound attenuation temporaries independently of the number of pairs in a chunk.
 factor=np.empty(len(pairs))
 for first in range(0,len(pairs),streaming.ROWS):
  selected=pairs[first:first+streaming.ROWS]
  factor[first:first+len(selected)]=transmission(centers[selected[:,0]],centers[selected[:,1]],correction['shapes'])
 if not np.all(np.isfinite(factor)) or np.any(factor<=0):raise ValueError('Invalid/nonpositive pair transmission')
 return factor

def phase(pool,mode,groups):
 futures=[pool.submit(worker,(mode,k,v)) for k,v in enumerate(groups)];result=np.zeros(OP.shape);done=0
 while futures:
  if COLLECTOR is not None:COLLECTOR.check()
  ready,_=cf.wait(futures,timeout=5,return_when=cf.FIRST_COMPLETED)
  for f in ready:
   result+=f.result();futures.remove(f);done+=1
  with COUNTS.get_lock():counts=sum(COUNTS[:])
  progress=progress_io.read(ROOT/'progress.json');progress.update(chunksDone=counts,chunksTotal=len(OP.chunks),workersDone=done,updatedAt=time.time(),actualWorkers=len(groups),nodes=1,nodesReported=1,workerPlan=json.loads((ROOT/'execution-resources.json').read_text()) if arrays.exists(ROOT/'execution-resources.json') else None)
  atomic(ROOT/'progress.json',progress)
  print(f"{progress.get('stage')} iteration {progress.get('iteration',0)}: {counts}/{len(OP.chunks)} chunks",flush=True)
 if COLLECTOR is not None:COLLECTOR.commit(expected_workers=len(groups))
 arrays.invalidate(ROOT)
 return result

def positive_worker(root,group,indices,image_buffer,shape,gate,counts,pipe,budget):
 import traceback
 global OP
 try:
  init(root);request=json.loads((ROOT/'request.json').read_text())
  from cached_corrections import model,has_blur
  correction_model=model(request,OP)
  if has_blur(correction_model):
   from miphys_gaussian_noncollinearity_v82 import resolve
   OP=resolve(request,dict(slice_mm=OP.native,start_native=0,slices=OP.nz))
  centers=None
  if correction_model['shapes']:
   with arrays.load(OP.root/'detectors.npz',allow_pickle=False) as det:centers=det['centers_mm']
  image=np.frombuffer(image_buffer,dtype=np.float64).reshape(shape)
  subsets=request.get('subsets',1)
  offsets=np.cumsum([0]+[int(c['pairs']) for c in OP.chunks[:-1]],dtype=np.int64)
  from miphys_subset_store_v1 import identity
  token=identity(request)
  while True:
   command=pipe.recv()
   if command is None:break
   if isinstance(command,dict) and command.get('sensitivity'):
    out=np.zeros((subsets,)+tuple(shape));flat=out.reshape(subsets,-1)
    for completed,i in enumerate(indices,1):
     c=OP.chunks[i]
     from miphys_attenuation_v66 import ensure_chunk
     ensure_chunk(OP,c)
     info=streaming.row_info(OP,c,gate=gate)
     factor=pair_transmission(OP,c,correction_model,centers,gate) if correction_model['shapes'] else None
     for data in streaming.batches(c,info):
      with streaming.resident(OP,data):
       for rows,voxels,weights in OP.blocks(data['chunk']):
        original_rows=data['rowIndices'][rows]
        values=weights*correction_model['gain']
        if factor is not None:values=values*factor[original_rows]
        np.add.at(flat,((original_rows+offsets[i])%subsets,voxels),values)
      del data
     with counts.get_lock():counts[group]=completed
    pipe.send(('done',out,{}));continue
   subset=command.get('subset',0) if isinstance(command,dict) else 0
   out=np.zeros(shape);stats=dict(activePairs=0,totalPairs=0,selectedEntries=0,readBytes=0,cacheHits=0,cacheMisses=0,retainedBytes=0)
   cpu_start=time.process_time()
   for completed,i in enumerate(indices,1):
    c=OP.chunks[i]
    from miphys_attenuation_v66 import ensure_chunk
    ensure_chunk(OP,c)
    read_started=time.perf_counter();factor=None
    io_start=streaming.IO_READ_BYTES;write_start=streaming.IO_WRITE_BYTES
    y=arrays.load(Path(request['acquisition'])/'projection'/f'{i:06d}.npy',allow_pickle=False)
    if correction_model['background'] and correction_model['shapes']:
     factor=pair_transmission(OP,c,correction_model,centers,gate)
    def background(rows):
     f=correction_model['gain']*(factor[rows] if factor is not None else 1.)
     a=np.broadcast_to(correction_model['background']/f,(len(rows),)).copy()
     if not np.all(np.isfinite(a)) or np.any(a<0):raise ValueError('Invalid background in projector units')
     return a
    from miphys_projector_layout_v62 import records
    records,io=records(OP,c,subsets,subset,int(offsets[i]),y,
        background if correction_model['background'] else None,gate)
    for key,value in io.items():
     if key!='readBytes':stats[key]=stats.get(key,0)+value
    stats['totalPairs']+=int(c['pairs']);stats['cacheMisses']+=io['layoutsBuilt'];stats['cacheHits']+=io['layoutCacheHits']
    stats['prepareWorkerSeconds']=stats.get('prepareWorkerSeconds',0)+time.perf_counter()-read_started
    iterator=iter(records)
    while True:
     read_started=time.perf_counter()
     try:data=next(iterator)
     except StopIteration:break
     stats['prepareWorkerSeconds']+=time.perf_counter()-read_started
     update_started=time.perf_counter()
     try:
      # Nested resident context bounds oversized rows too; no partial-row ratios.
      with streaming.resident(OP,data):OP.positive_back_update(image,data,out)
     except ValueError as error:
      if subsets>1 and 'Positive data outside' in str(error):raise ValueError('OSEM subset predicts zero for positive measured data. Check reconstruction support and subset coverage; try fewer subsets (1 = MLEM). No counts were discarded.') from error
      raise
     stats['projectionWorkerSeconds']=stats.get('projectionWorkerSeconds',0)+time.perf_counter()-update_started
     del data
    stats['readBytes']+=streaming.IO_READ_BYTES-io_start
    stats['writtenBytes']=stats.get('writtenBytes',0)+streaming.IO_WRITE_BYTES-write_start
    from miphys_directional_projector_v149 import report as projection_report
    projection_report(OP,ROOT)
    with counts.get_lock():counts[group]=completed
   stats['workerCpuSeconds']=time.process_time()-cpu_start
   pipe.send(('done',out,stats))
 except BaseException:
  try:pipe.send(('error',traceback.format_exc()))
  except Exception:pass
 finally:pipe.close()

def positive_reconstruction(root,s,op,sens,ctx,groups,gate,counts):
 from multiprocessing.connection import wait
 from cached_corrections import model,has_blur,blur,transpose,expand,reduce
 correction_model=model(s,op);use_blur=has_blur(correction_model)
 work_shape=(op.nz,op.ny,op.nx) if use_blur else op.shape
 result=np.where(sens>0,1.,0.);buffer=ctx.RawArray('d',int(np.prod(work_shape)))
 image=np.frombuffer(buffer,dtype=np.float64).reshape(work_shape)
 processes=[];connections=[];reports=[]
 per_worker_budget=0
 print(f'Exact streamed MLEM: {len(groups)} persistent workers; bounded coefficient buffers; reusable projector-owned layouts; FULL sensitivity (including zero-count pairs)',flush=True)
 try:
  for k,indices in enumerate(groups):
   parent,child=ctx.Pipe()
   process=ctx.Process(target=positive_worker,args=(str(root),k,indices,buffer,work_shape,gate,counts,child,per_worker_budget))
   process.start();child.close();processes.append(process);connections.append(parent)
  for iteration in range(s['iterations']):
   image[:]=blur(expand(result,op),op,correction_model) if use_blur else result
   with counts.get_lock():
    for k in range(len(groups)):counts[k]=0
   started=time.perf_counter();pending=set(connections);correction=np.zeros(work_shape);totals={}
   progress=dict(stage='Preparing/reusing projector layout + MLEM' if iteration==0 else 'MLEM (nonzero pairs)',iteration=iteration+1,iterations=s['iterations'],chunksDone=0,chunksTotal=len(op.chunks),workersDone=0)
   atomic(root/'progress.json',progress)
   for conn in connections:conn.send(iteration)
   while pending:
    ready=wait(pending,timeout=5)
    for conn in ready:
     try:message=conn.recv()
     except EOFError:raise RuntimeError('Nonzero-pair worker exited without returning a result')
     if message[0]=='error':raise RuntimeError(message[1])
     correction+=message[1]
     for key,value in message[2].items():totals[key]=totals.get(key,0)+value
     pending.remove(conn)
    for conn,process in zip(connections,processes):
     if conn in pending and process.exitcode is not None and not conn.poll():
      raise RuntimeError(f'Nonzero-pair worker exited with code {process.exitcode}')
    with counts.get_lock():progress['chunksDone']=sum(counts[:])
    progress.update(workersDone=len(connections)-len(pending),updatedAt=time.time(),elapsedIterationSec=time.perf_counter()-started,actualWorkers=len(groups),nodes=1,nodesReported=1,workerPlan=json.loads((root/'execution-resources.json').read_text()) if arrays.exists(root/'execution-resources.json') else None)
    atomic(root/'progress.json',progress)
    print(f"Nonzero-pair MLEM {iteration+1}/{s['iterations']}: {progress['chunksDone']}/{len(op.chunks)} chunks",flush=True)
   if use_blur:correction=reduce(transpose(correction,op,correction_model),op)
   result*=np.divide(correction,sens,out=np.zeros_like(sens),where=sens>0)
   arrays.save(root/'reconstruction.npy',result)
   record=dict(iteration=iteration+1,elapsedSeconds=time.perf_counter()-started,**totals);reports.append(record)
   atomic(root/'reconstruction-io.json',dict(mode='exact-positive-rows-v1',geometryLayout='projector-subset-layout-v62',fullSensitivity=True,iterations=reports))
   print('ITERATION IO: '+json.dumps(record),flush=True)
  for conn in connections:conn.send(None)
  return result
 finally:
  for process in processes:
   process.join(timeout=1)
   if process.is_alive():process.terminate();process.join(timeout=2)
  for conn in connections:conn.close()

def images(root,truth,result,op,title,acquisition=False):
 import matplotlib.pyplot as plt
 (root/'slices').mkdir(exist_ok=True);vmax=max(float(truth.max()),1e-12)
 cfg=op.manifest['configuration'];xy=cfg['fovMm'][:2];center=cfg['centerMm'][:2]
 extent=[center[0]-xy[0]/2,center[0]+xy[0]/2,center[1]-xy[1]/2,center[1]+xy[1]/2]
 def render(k,path):
  fig,ax=plt.subplots(1,1 if acquisition else 3,figsize=(5,4) if acquisition else (11,3.6),constrained_layout=True)
  views=[truth[k]] if acquisition else [truth[k],result[k],result[k]-truth[k]]
  labels=['Input source · not a reconstruction'] if acquisition else ['Source truth',title,'Difference']
  for a,v,label in zip(np.atleast_1d(ax),views,labels):
   im=a.imshow(v,origin='lower',extent=extent,cmap='coolwarm' if label=='Difference' else 'inferno',vmin=-vmax if label=='Difference' else 0,vmax=vmax);a.set_title(__import__('textwrap').fill(label,38),fontsize=9);a.set_xlabel('x (mm)');fig.colorbar(im,ax=a,shrink=.8)
  fig.suptitle(f'{op.nx} × {op.ny} · z={op.origin+(k+.5)*op.slice_mm:.2f} mm · {op.slice_mm:g} mm slices');fig.savefig(path,dpi=110);plt.close(fig)
 for k in range(op.shape[0]):
  render(k,root/'slices'/f'{k:05d}.png')
  atomic(root/'progress.json',dict(stage='rendering slices',slicesDone=k+1,slicesTotal=op.shape[0],updatedAt=time.time()))
 render(op.shape[0]//2,root/'preview.png')
 atomic(root/'volume.json',{'shapeZYX':list(op.shape),'sliceMm':op.slice_mm,'zLowMm':op.origin,'title':title})

def main():
 global COLLECTOR
 import fcntl
 root=Path.cwd()
 early=json.loads((root/'request.json').read_text())
 if early.get('responsePreparationV285'):
  from run_response_preparation_v285 import main as prepare_response
  return prepare_response(root,early)
 lock=(root/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if early.get('kind')=='mc_import':
  mode=early.get('mcMode','absolute' if early.get('mcAbsolute') else 'shape')
  if mode=='absolute' and early.get('mcAbsolute')=='miphys-mc-absolute-v346':
   from miphys_mc_absolute_v346 import run
   return run(root,early)
  if mode!='shape' or early.get('mcAbsolute') or early.get('mergedProjectorV286') or early.get('mc',{}).get('selection') not in ('prompts','true'):
   raise ValueError('Invalid MC import mode or missing absolute calibration contract')
 if early.get('scannerNormalizationOnly'):
  (root/'complete').unlink(missing_ok=True)
  from miphys_randoms_v104 import scanner_normalization
  return scanner_normalization(root,early)
 (root/'intrinsic-command.json').unlink(missing_ok=True)
 # Re-admit this attempt under a fresh lease before any science workers start.
 (root/'directional-cpu-v253.json').unlink(missing_ok=True)
 (root/'directional-cpu-v257.json').unlink(missing_ok=True)
 import hashlib
 atomic(root/'runtime-fingerprint-v276.json',dict(contract='miphys-runtime-fingerprint-v276',release=332 if early.get('compactPipelineVersion')==301 else (313 if early.get('savedAttenuationVersion')==309 else 307),recordedAt=time.time(),recipeCacheReads=True,
  sourceSha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('miphys_compact_coordinates_v332.py','miphys_compact_coordinates_v332.cpp','miphys_compact_pipeline_v301.py','run_cached_web.py','miphys_directional_cluster_v134.py','miphys_directional_storage_v140.py','miphys_transport_v288.py','miphys_directional_cpu_v257.py','miphys_cpu_recipe_v257.cpp','miphys_cpu_recipe_store_v253.py','miphys_attenuation_geometry_v309.py','miphys_attenuation_geometry_v309.cpp','miphys_pair_attenuation_v309.py','miphys_saved_timing_v311.py','miphys_saved_timing_v311.cpp','miphys_angular_geometry_v313.py','miphys_angular_redistribution_v313.py','miphys_angular_redistribution_v313.cpp')}))
 started=time.time();s=json.loads((root/'request.json').read_text())
 if s.get('sensitivityPreparationV274'):
  from miphys_sensitivity_preparation_v274 import main as prepare_sensitivity
  return prepare_sensitivity(root,s)
 if s.get('cpuRecipePreparationV272'):
  from miphys_prebuild_recipes_v272 import main as prepare_recipes
  return prepare_recipes(root,s)
 import hashlib
 atomic(root/'storage-runtime-v150.json',dict(contract=arrays.CONTRACT,layout='one indexed stream per node and dataset',writeBufferBytes=arrays.PACK_BYTES,workerReadCacheBytes=256*2**20,progressJournal=progress_io.NAME,progressPolicy='every callback retained',runtimeSha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('miphys_array_store_v150.py','miphys_progress_v150.py','miphys_count_statistics_v96.py','miphys_acquisition_cluster_v1.py','run_cached_web.py')}))
 print('Packed storage v150: RAM arrays; sequential per-node streams; all progress events retained',flush=True)
 print('Readout v152: all allocated nodes/CPUs; one input owner; ordered in-memory exchange; packed output',flush=True)
 atomic(root/'readout-runtime-v152.json',dict(contract='miphys-readout-cluster-v152',runtimeSha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('miphys_readout_cluster_v152.py','miphys_readout_assembly_v151.py','miphys_intrinsic_psf_v93.py')}))
 if s['kind'] in ('acquisition','reconstruction'):
  (root/'complete').unlink(missing_ok=True)
  from miphys_empirical_detector_v109 import source as empirical_source,validate as empirical_validate
  es=empirical_source(s)
  if es.get('empiricalDetectorModel') or es.get('acquisitionPhysics',{}).get('empiricalDetector') or s.get('corrections',{}).get('empiricalDetector'):empirical_validate(s)
 if s['kind']=='reconstruction':(root/'complete').unlink(missing_ok=True)
 from miphys_count_statistics_v96 import verify_reconstruction
 verify_reconstruction(root,s)
 if s.get('kind')=='reconstruction':
  from miphys_mc_absolute_v346 import verify_reconstruction as verify_mc_absolute
  verify_mc_absolute(root,s)
 from miphys_gaussian_noncollinearity_v82 import prepare as prepare_angular
 s=prepare_angular(root,s)
 if s.get('buildAngularWeights')==1 and s['kind']=='acquisition' and s.get('savedAngularVersion')==313:
  from miphys_build_angular_weights import build as build_angular_weights
  atomic(root/'progress.json',dict(stage='Building material-angular projector weights',updatedAt=time.time()))
  report=build_angular_weights(s,root,'build',workers=int(s['workers']),nodes=int(s['nodes']))
  print('Material-angular weights ready: {:.3f} GiB, {} entries'.format(report['payloadGiB'],report['entries']),flush=True)
 resolution_started=time.perf_counter();init(root,verify_merged=True);resolution_seconds=time.perf_counter()-resolution_started
 if s.get('sharedAb6'):
  if not getattr(OP,'shared_ab6',False):raise ValueError('HM10 requires the shared AB6 operator')
  print('HM10 shared AB6 geometry, detector response and transpose active',flush=True)
 if s.get('mergedProjectorV286'):
  atomic(root/'merged-response-v286.json',dict(OP.description(),frozen=s['mergedProjectorV286'],noiseAfterGlobalMerge=True,sensitivity='G.T R.T 1 over measured subsets',geometryRebuilt=False))
  if getattr(OP,'post_response_v290',False):
   atomic(root/'post-response-v290.json',OP.description());print('AB6 projection with compact measured coordinates' if getattr(OP,'shared_ab6',False) else 'V301: shared incident projection, then compact on-demand detector response; no expanded response matrix' if getattr(OP,'compact_pipeline_v301',False) else 'V290: shared incident projection, then saved detector response; #12 never enters projection coefficients',flush=True)
  elif getattr(OP,'transport_v288',False):
   atomic(root/'transport-v288.json',OP.description());print('V288: cached conditional transport with matching transpose; base projector unchanged',flush=True)
  else:print('V286: merged geometry followed by saved pair response; exact matching transpose',flush=True)
 else:print('RESPONSE CACHE v254: exact regeneration enabled for missing or wrong-length optional cache entries',flush=True)
 from miphys_directional_attenuation_v141 import prepare_compact
 patient_cache=prepare_compact(OP,s,root)
 if s.get('cpuProjectorVersion')==257:
  from miphys_directional_cpu_v257 import prepare as prepare_cpu,attach as attach_cpu
 else:
  from miphys_directional_cpu_v253 import prepare as prepare_cpu,attach as attach_cpu
 cpu_plan=prepare_cpu(root,s,OP)
 attach_cpu(OP,root)
 if s.get('cpuProjectorVersion') in (253,257) and not cpu_plan['enabled']:print('CPU PROJECTOR v%s: existing backend retained: '%s['cpuProjectorVersion']+cpu_plan['reason'],flush=True)
 if hasattr(OP,'_directional_scanner_folder'):
  report=json.loads((OP._directional_scanner_folder/'build-report.json').read_text())
  atomic(root/'directional-cache-report.json',dict(contract='miphys-directional-cache-report-v146',scannerCacheReused=OP._directional_scanner_reused,operatorResolutionSeconds=resolution_seconds,responseCache=report.get('responseCache',{}),responseCacheBudgetBytes=report.get('responseCacheBudgetBytes',0),pairIndexBytes=report.get('storedBytes',0),scope=OP.manifest.get('cacheScope'),patientAttenuation=('cached full-segment transmission' if patient_cache else 'evaluated at runtime'),patientAttenuationCache=patient_cache,cacheLocation=str(OP._directional_scanner_folder)))
 if OP.factorized and not getattr(OP,'merged_v286',False):
  from miphys_directional_projector_v149 import library as projector_library,CONTRACT as projector_contract
  projector_library(OP)
  from miphys_directional_cpu_v193 import VERSION as cpu_version
  if cpu_plan['enabled']:cpu_version=cpu_plan['contract']
  atomic(root/'projector-execution-v149.json',dict(contract=projector_contract,cpuOptimization=cpu_version,library=cpu_plan['libraries'][0] if cpu_plan['enabled'] else OP._projector149_path,precision='float64; no fast-math, pruning or quantization',cacheKey=OP.manifest['key'],scannerCacheUnchanged=True,acquisitionSensitivity='one shared traversal with forward projection',profiles=('cpu-profiles-v257/*.json' if cpu_plan.get('contract')=='directional-cpu-v257' and cpu_plan['enabled'] else 'cpu-profiles-v253/*.json' if cpu_plan['enabled'] else 'projection-profile-v149/*.json')+'; cumulative worker seconds, not wall time'))
  if not cpu_plan['enabled']:print('Directional CPU v193: v192-tested float64 projection/transpose; bounded integer routing; existing scanner cache retained',flush=True)
 if s.get('nodes',1)>1 and s['kind'] not in ('acquisition','reconstruction'):raise ValueError('Multi-node execution supports acquisition and reconstruction')
 if s['kind'] in ('acquisition','reconstruction'):(root/'complete').unlink(missing_ok=True)
 if type(s.get('subsets',1)) is not int or not 1<=s.get('subsets',1)<=32:raise ValueError('Subsets must be 1–32')
 from miphys_prepared_cache_v274 import resources as execution_plan
 resources=execution_plan(s,OP);workers=resources['workersPerNode']
 if getattr(OP,'_cpu257',None) is not None:
  if cpu_plan.get('tofKernelCache'):
   extra=cpu_plan['tofKernelCache']['frameWorkspaceBytes'];resources['tofKernelWorkspaceBytesPerWorker']=extra
   resources['estimatedBytesPerWorker']+=extra
   resources['workersPerNode']=min(workers,resources['workerBudgetBytesPerNode']//resources['estimatedBytesPerWorker'])
   if resources['workersPerNode']<1:raise MemoryError('Insufficient memory for one bounded TOF kernel worker')
   workers=resources['workersPerNode'];resources['readersPerNode']=min(resources['readersPerNode'],workers)
  cpus=resources['allocatedCpusPerNode']
  resources.update(nativeThreadsPerWorker=cpus//workers,nativeThreadsExtraWorkers=cpus%workers,cpuPolicy='Memory-bounded processes; additional CPUs serve scalar transpose and TOF native work; small groups stay serial')
 atomic(root/'execution-resources.json',resources)
 groups=[list(range(k,len(OP.chunks),workers)) for k in range(workers)]
 global READERS,COUNTS
 ctx=mp.get_context('spawn');READERS=ctx.BoundedSemaphore(resources['readersPerNode']);COUNTS=ctx.Array('q',workers)
 print(f"Bounded projector: {workers}/{s['workers']} CPU workers per node; {resources['readersPerNode']} readers; {streaming.ENTRIES} coefficient entries/buffer; limit: {resources['limitReason']}",flush=True)
 atomic(root/'progress.json',{'stage':'starting','chunksDone':0,'chunksTotal':len(OP.chunks),'iteration':0,'workerPlan':resources})
 if s['kind']=='poisson':
  from cached_poisson import sample_acquisition
  sample_acquisition(root,s,OP,ctx,groups,READERS,COUNTS);return
 if s['kind']=='comparison':
  from cached_mc_compare import compare
  compare(root,s,OP);return
 if s['kind']=='mc_import':
  from cached_mc_compare import import_mc
  import_mc(root,s,OP);truth=arrays.load(root/'truth.npy')
 elif s['kind']=='acquisition':
  from miphys_scatter_pipeline_v94 import active as scatter_enabled,validate_domain as validate_scatter_domain
  if scatter_enabled(s):validate_scatter_domain(s,OP.manifest['configuration'])
  raw=gzip.decompress(base64.b64decode(s['sourceGzip']));truth=np.frombuffer(raw,dtype='<f4').reshape(OP.shape).astype(float)
  if not np.all(np.isfinite(truth)) or np.any(truth<0) or not truth.any():raise ValueError('Source must contain finite nonnegative activity')
  arrays.save(root/'truth.npy',truth);(root/'projection').mkdir(exist_ok=True)
  if s.get('positronRangeModel'):
   from miphys_positron_range_v69 import descriptor,operator,freeze,summary
   atomic(root/'progress.json',dict(stage='Preparing isotope-dependent positron range kernel',updatedAt=time.time()))
   s['positronRangeModel']=freeze(descriptor(s));atomic(root/'request.json',s)
   range_op=operator(OP.manifest['configuration'],descriptor(s))
   if np.any(truth[range_op.labels==65535]>0):raise ValueError('Source activity in undefined/vacuum medium')
   annihilation=range_op.forward(truth)
   arrays.save(root/'annihilation-source.npy',annihilation)
   atomic(root/'positron-range.json',dict(model=summary(descriptor(s)),kernels={label:{k:v for k,v in report.items() if k!='descriptor'} for label,report in range_op.reports.items()},sourceSum=float(truth.sum()),annihilationSum=float(annihilation.sum()),outsideProjectorFraction=float(1-annihilation.sum()/truth.sum()),boundary='Zero exterior, no renormalization; out-of-projector annihilations are not modeled'))

  from miphys_gaussian_noncollinearity_v82 import descriptor as gaussian_descriptor,operator as gaussian_operator,summary as gaussian_summary
  gd=gaussian_descriptor(s)
  if gd:
   atomic(root/'progress.json',dict(stage='Applying material Gaussian non-collinearity',updatedAt=time.time()))
   gop=gaussian_operator(OP.manifest['configuration'],gd)
   before=annihilation if s.get('positronRangeModel') else truth
   after=gop.forward(before);arrays.save(root/'photon-source.npy',after)
   atomic(root/'noncollinearity-operator.json',dict(enabled=True,**gaussian_summary(gd),sourceSum=float(before.sum()),photonSourceSum=float(after.sum()),undefinedMaterialSum=float(before[gop.labels==65535].sum()),outsideOrUndefinedFraction=float(1-after.sum()/before.sum()) if before.sum()>0 else 0.,discretization=gop.reports))

  from miphys_detector_psf_v90 import descriptor as psf_descriptor,operator as psf_operator,summary as psf_summary
  pd=psf_descriptor(s)
  if pd:
   atomic(root/'progress.json',dict(stage='Applying additional detector PSF',updatedAt=time.time()))
   before=after if gd else annihilation if s.get('positronRangeModel') else truth
   psf_source=psf_operator(OP.manifest['configuration'],pd).forward(before)
   arrays.save(root/'detector-source.npy',psf_source)
   atomic(root/'detector-psf.json',dict(enabled=True,model=psf_summary(pd),sourceSum=float(before.sum()),outputSum=float(psf_source.sum()),outsideProjectorFraction=float(1-psf_source.sum()/before.sum()) if before.sum()>0 else 0.))

 else:
  report=Path(s['acquisition'])/'poisson-report.json'
  if arrays.exists(report):
   acquisition_report=json.loads(report.read_text());acquisition_report['acquisitionDefaultReconstruction']=acquisition_report.pop('reconstruction',None)
   acquisition_report.get('models',{}).pop('reconstructionCorrections',None)
   acquisition_report['reconstruction']='See the separate reconstruction-corrections report for this reconstruction'
   atomic(root/'poisson-report.json',acquisition_report)
  fine=CachedProjector(s['cache'],response=s.get('response','lengths'),allow_merged_v2=bool(s.get('mergedProjectorV286')));src=arrays.load(Path(s['acquisition'])/'truth.npy',mmap_mode='r')
  truth=src[OP.start:OP.stop].reshape(OP.shape[0],OP.factor,OP.ny,OP.nx).mean(axis=1);arrays.save(root/'truth.npy',truth)
 arrays.configure_cache(min(8*2**30,int(s.get('memoryGbPerNode',128)*2**30*.1)))
 with arrays.Collector(ctx) as collector, cf.ProcessPoolExecutor(max_workers=len(groups),mp_context=ctx,initializer=init,initargs=(str(root),READERS,COUNTS,collector.queue,collector.failed)) as pool:
  COLLECTOR=collector
  if s['kind'] in ('acquisition','mc_import'):
   if s['kind']=='acquisition':
    atomic(root/'progress.json',{'stage':'preparing/reusing per-ray attenuation and projecting' if getattr(OP,'attenuation_v66',None) else 'forward projection and sensitivity','iteration':0})
    if s.get('sharedAb6'):
     from miphys_ab6_phase import forward
     sens=forward(root,s,OP,workers)
    elif s.get('nodes',1)>1:
     from miphys_acquisition_cluster_v1 import forward
     sens=forward(root,s,OP,workers)
    else:sens=phase(pool,'forward',groups)
    # Projection workers are finished; release their resident geometry before readout ranks start.
    pool.shutdown(wait=True)
    arrays.save(root/'sensitivity.npy',sens)
    if OP.response=='geometric-density-v1' and OP.start==0 and OP.stop==OP.nz and OP.factor==1 and not s.get('energyEfficiencyModel') and not s.get('crystalModel'):
     from miphys_attenuation_v66 import publish_full
     folder=OP.root/'full-sensitivity-v66';folder.mkdir(exist_ok=True)
     with (folder/'build.lock').open('a+b') as shared_lock:
      fcntl.flock(shared_lock,fcntl.LOCK_EX)
      # One existing image-sized store; no repeated publication on warm acquisitions.
      if not (folder/'complete.json').is_file():publish_full(OP,sens)
    if getattr(OP,'attenuation_v66',None) or OP.manifest.get('nonCollinearityOperator'):
     atomic(root/'attenuation-operator.json',dict(contract='miphys-ray-attenuation-v66',path=str(OP.root),manifest=OP.manifest.get('attenuationOperator',OP.manifest.get('nonCollinearityOperator')),scaling='Physical source density preserved; no total-count normalization'))
   if s['kind']=='acquisition':
    if s.get('mergedProjectorV286') and s.get('sourceEffectsVersion') in (287,288,289,290):
     from miphys_source_effects_v287 import acquisition_sensitivity,description as source_description
     arrays.save(root/'photon-sensitivity-v287.npy',sens)
     arrays.save(root/'sensitivity.npy',acquisition_sensitivity(s,OP,sens))
     atomic(root/'source-effects-v287.json',source_description(s))
    if s.get('energyEfficiencyModel'):
     from miphys_energy_efficiency_v95 import operator
     energy=operator(s);atomic(root/'energy-efficiency.json',dict(enabled=True,model=s['energyEfficiencyModel'],efficiencyRange=[float(energy.values.min()),float(energy.values.max())],location='per photon before intrinsic detector PSF',absoluteCounts=bool(s.get('countStatisticsModel'))))
    atomic(root/'projection'/'projection.json',OP.description())
    from miphys_intrinsic_pipeline_v93 import active,acquisition
    from miphys_scatter_pipeline_v94 import active as scatter_active,acquisition as scatter_acquisition
    from miphys_scatter_histories_v123 import coupled, acquisition as coupled_acquisition
    if coupled(s):coupled_acquisition(root,s,OP,workers)
    elif scatter_active(s):scatter_acquisition(root,s,OP,workers)
    elif active(s):acquisition(root,s,OP)
    if s.get('crystalModel'):
     from miphys_crystals_v107 import acquisition as crystal_acquisition
     crystal_acquisition(root,s,OP)
    if s.get('acquisitionPhysics',{}).get('randoms') or s.get('randomsModel'):
     from miphys_randoms_v104 import acquisition as randoms_acquisition
     randoms_acquisition(root,s,OP,lambda p:atomic(root/'progress.json',p))
    if s.get('rateEffectsModel'):
     from miphys_rate_effects_v105 import acquisition as rate_acquisition
     rate_acquisition(root,s,OP,lambda p:atomic(root/'progress.json',p))
    if early.get('inlineAb6Version')=='experiment-ab6-inline-v2':
     # The native background models need these intermediate arrays. Only
     # acquire.py samples prompts and commits the final, shared measurement.
     atomic(root/'progress.json',{'stage':'Background models ready for the AB6 readout'})
     (root/'ab6-background-ready').write_text('ready\n')
     return
    if s.get('sourceEffectsVersion',0)>=289 and (s.get('crystalModel') or s.get('rateEffectsModel')):
     from miphys_detector_effects_v289 import acquisition_sensitivity as detector_sensitivity
     detector_sensitivity(root,s,OP)
    from miphys_count_statistics_v96 import apply as apply_counts
    apply_counts(root,s,OP,lambda p:atomic(root/'progress.json',p))
    if s.get('tofModel'):
     from miphys_tof_v106 import acquisition as tof_acquisition
     tof_acquisition(root,s,OP,workers)
   # Save an interactive display while making the normal static preview.
   try:
    from miphys_projection_display_v72 import build
    hist,hits,span=build(root,str(OP.root),lambda p:atomic(root/'progress.json',p))
   except Exception as display_error:
    if s.get('countStatisticsModel') or arrays.exists(root/'detector-readout'/'blocks.json'):raise
    print('Interactive projection preview unavailable: '+str(display_error),flush=True)
    det=arrays.load(OP.root/'detectors.npz');centers=det['centers_mm'];hist=np.zeros((180,128));hits=np.zeros_like(hist)
    span=np.hypot(*OP.manifest['configuration']['fovMm'][:2])/2
    for i,c in enumerate(OP.chunks):
     if i%16==0:atomic(root/'progress.json',dict(stage='building projection preview',chunksDone=i,chunksTotal=len(OP.chunks),updatedAt=time.time()))
     from miphys_intrinsic_psf_v93 import pairs as read_pairs
     pairs=read_pairs(OP,c)
     if not len(pairs):continue
     a=centers[pairs[:,0]];b=centers[pairs[:,1]];d=b-a;t=np.arctan2(d[:,0],-d[:,1])%np.pi;rad=np.cos(t)*a[:,0]+np.sin(t)*a[:,1]
     rows=np.minimum((t/np.pi*180).astype(int),179);cols=np.floor((rad+span)/(2*span)*128).astype(int);ok=(cols>=0)&(cols<128)
     np.add.at(hist,(rows[ok],cols[ok]),arrays.load(root/'projection'/f'{i:06d}.npy')[ok]);np.add.at(hits,(rows[ok],cols[ok]),1)
   import matplotlib.pyplot as plt
   fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
   for a,v,label in zip(ax,[hist,np.divide(hist,hits,out=np.zeros_like(hist),where=hits>0)],['Summed projection values','Mean per pair']):
    im=a.imshow(v,extent=[-span,span,180,0],aspect='auto');a.set_title(__import__('textwrap').fill(label,38),fontsize=9);a.set_xlabel('radial mm');a.set_ylabel('angle degrees');fig.colorbar(im,ax=a)
   fig.suptitle(f'{"MC · acquisition-total matched" if s["kind"]=="mc_import" else "Actual experiment"} · {OP.nx}×{OP.ny}×{OP.nz} · native {OP.native:g} mm · {OP.response}');fig.savefig(root/'projection.png',dpi=120);plt.close(fig)
   result=truth;title='Source (acquisition complete)'
  else:
   from miphys_intrinsic_pipeline_v93 import active,reconstruct as intrinsic_reconstruct
   if active(s):result=intrinsic_reconstruct(root,s,OP,workers)
   else:
    from cached_corrections import sensitivity
    sens=sensitivity(root,s,OP,ctx,groups,READERS,COUNTS)
    arrays.save(root/'sensitivity.npy',sens)
    if not np.all(np.isfinite(sens)) or np.any(sens<0):raise ValueError('Invalid full sensitivity map')
    if s.get('nodes',1)>1 or s.get('subsets',1)>1:
     from miphys_reconstruction_cluster_v1 import reconstruct
     result=reconstruct(root,s,OP,sens,workers)
    else:result=positive_reconstruction(root,s,OP,sens,ctx,groups,READERS,COUNTS)
   title=f'{"MC absolute · " if s.get("mcAbsolute") else "MC total-matched · " if s.get("backend")=="mc" else "Discrete variant · " if s.get("backend")=="poisson" else ""}{"OSEM" if s.get("subsets",1)>1 else "MLEM"} {s["iterations"]} iterations · {s.get("subsets",1)} subsets'
 from contextlib import nullcontext
 if s['kind']=='reconstruction' and arrays.exists(root/'reconstruction-timings.json'):
  from miphys_intrinsic_checkpoint_v131 import Timings
  final_timing=Timings(root,new_attempt=False)
  final_stage=final_timing.stage('Volume, preview and report finalization')
 else:final_stage=nullcontext()
 with final_stage:
  if s['kind']=='reconstruction':
   import struct
   header=bytearray(352);struct.pack_into('<i',header,0,348);struct.pack_into('<4h',header,40,3,OP.nx,OP.ny,OP.shape[0]);struct.pack_into('<2h',header,70,16,32)
   cfg=OP.manifest['configuration'];spacing=[cfg['fovMm'][0]/OP.nx,cfg['fovMm'][1]/OP.ny,OP.slice_mm]
   struct.pack_into('<4f',header,76,1,*spacing);struct.pack_into('<f',header,108,352);struct.pack_into('<f',header,112,1);header[123]=2;struct.pack_into('<h',header,254,1)
   origin=[cfg['centerMm'][0]-cfg['fovMm'][0]/2+spacing[0]/2,cfg['centerMm'][1]-cfg['fovMm'][1]/2+spacing[1]/2,OP.origin+spacing[2]/2]
   for axis in range(3):struct.pack_into('<f',header,280+axis*16+axis*4,spacing[axis]);struct.pack_into('<f',header,292+axis*16,origin[axis])
   header[344:348]=b'n+1\x00'
   with (root/'reconstruction.nii').open('wb') as f:f.write(header);f.write(np.asarray(result,dtype='<f4').tobytes())
  if s['kind']=='reconstruction':title+=' · corrections: '+json.loads((root/'reconstruction-corrections.json').read_text())['label']
  atomic(root/'progress.json',{'stage':'rendering slices','elapsedSec':time.time()-started})
  (root/'quantitation.json').write_text(json.dumps(s.get('quantitation'))+'\n')
  images(root,truth,result,OP,title,acquisition=s['kind'] in ('acquisition','mc_import'))
  mask=truth>0;metrics={'relativeL2Error':float(np.linalg.norm(result-truth)/max(np.linalg.norm(truth),1e-30)),'meanInSource':float(result[mask].mean()),'elapsedSec':time.time()-started}
  if s['kind']=='reconstruction':metrics['attenuationCorrection']=bool(s.get('attenuationCorrection',False))
  if s['kind'] in ('acquisition','mc_import'):metrics={'elapsedSec':time.time()-started,'note':'Acquisition complete; source preview is not a reconstruction accuracy test'}
  atomic(root/'metrics.json',metrics)
 atomic(root/'progress.json',{'stage':'complete',**metrics});(root/'complete').write_text('complete\n')
if __name__=='__main__':
 if native_runtime.launch_check(): raise SystemExit(0)
 try:main()
 except Exception as e:
  path=Path.cwd()/'progress.json'
  try:previous=progress_io.read(path)
  except (OSError,ValueError):previous={}
  try:atomic(path,{**previous,'stage':'failed','error':str(e),'updatedAt':time.time()})
  except OSError as status_error:print('Could not save failure status: '+str(status_error),flush=True)
  raise
