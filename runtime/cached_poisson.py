"""Independent Poisson sampling of saved pair projections; no geometry reads."""
import json, shutil, time
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io

def sample_chunk(values, scale, seed, index):
 values=np.asarray(values,dtype=np.float64)
 if values.ndim!=1 or not np.all(np.isfinite(values)) or np.any(values<0):
  raise ValueError('Projection must be finite, nonnegative and one-dimensional')
 rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,index])))
 return rng.poisson(values*scale)

@arrays.transaction
def sample_acquisition(root,s,op,ctx=None,groups=None,gate=None,counters=None):
 from run_cached_web import atomic, images
 from cached_effects import settings, attenuation_shapes, transmission, effect_description
 root=Path(root);parent=Path(s['acquisition']);target=s['expectedCounts'];seed=s['seed']
 effects=settings(s.get('effects'))
 if not np.isfinite(target) or not 0<target<=1e12:raise ValueError('Expected counts must be in (0, 1e12]')
 if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<=4294967295:raise ValueError('Seed must be an unsigned 32-bit integer')
 req=json.loads((parent/'request.json').read_text())
 if req['kind']!='acquisition' or req['cache']!=s['cache'] or req['selection']!=s['selection']:
  raise ValueError('Poisson source must be a noiseless acquisition on the same full native grid')
 started=time.time();total=0.;original_total=0.;reference_total=0.;shapes=[];blur_report=None
 primary=parent/'projection'
 if effects['attenuation']:
  experiment_path=parent/'experiment.json'
  if not arrays.exists(experiment_path):raise ValueError('Frozen experiment is missing; cannot infer attenuation')
  shapes=attenuation_shapes(json.loads(experiment_path.read_text()))
  with arrays.load(op.root/'detectors.npz',allow_pickle=False) as det:centers=det['centers_mm']
  if centers.ndim!=2 or centers.shape[1]!=3 or not np.all(np.isfinite(centers)):raise ValueError('Invalid detector centers')
 if effects['rangeFwhmMm'] or effects['noncollinearityFwhmMm']:
  blur_report=reproject(root,s,op,effects,ctx,groups,gate,counters);primary=root/'primary'
 expected_primary=root/'expected-primary' if shapes else primary
 if shapes:expected_primary.mkdir(exist_ok=True)
 for i,c in enumerate(op.chunks):
  y=arrays.load(primary/f'{i:06d}.npy',allow_pickle=False)
  if y.shape!=(int(c['pairs']),) or not np.all(np.isfinite(y)) or np.any(y<0):raise ValueError('Invalid source projection')
  base=y if primary==parent/'projection' else arrays.load(parent/'projection'/f'{i:06d}.npy',allow_pickle=False)
  if base.shape!=y.shape or not np.all(np.isfinite(base)) or np.any(base<0):raise ValueError('Invalid original projection')
  reference_total+=float(base.sum(dtype=np.float64))
  original_total+=float(y.sum(dtype=np.float64))
  if shapes:
   pair_path=op.root/c['folder']/'pairs.bin'
   if arrays.size(pair_path)!=int(c['pairs'])*8:raise ValueError('Invalid detector pair file')
   pairs=np.fromfile(pair_path,dtype='<u4').reshape(-1,2)
   if np.any(pairs>=len(centers)):raise ValueError('Invalid detector pair index')
   y=y*transmission(centers[pairs[:,0]],centers[pairs[:,1]],shapes)
  if shapes:arrays.save(expected_primary/f'{i:06d}.npy',y)
  total+=float(y.sum(dtype=np.float64))
  if i%32==0:
   atomic(root/'progress.json',dict(stage='Applying acquisition effects',chunksDone=i+1,chunksTotal=len(op.chunks)))
   print(f'Acquisition effects: {i+1}/{len(op.chunks)} chunks',flush=True)
 if not np.isfinite(total) or total<=0:raise ValueError('Empty or invalid source projection')
 pair_count=sum(int(c['pairs']) for c in op.chunks)
 scatter=effects['scatterFraction'];random=effects['randomFraction'];primary_total=total
 total=primary_total/(1-scatter-random)
 background_per_pair=total*(scatter+random)/pair_count
 scale=target/total;actual=0
 if not np.isfinite(reference_total) or reference_total<=0:raise ValueError('Empty original reference')
 output_scale=target/reference_total
 for name in ['projection','counts']:(root/name).mkdir(exist_ok=True)
 for i,c in enumerate(op.chunks):
  y=arrays.load(expected_primary/f'{i:06d}.npy',allow_pickle=False)+background_per_pair
  counts=sample_chunk(y,scale,seed,i) if effects['poisson'] else y*scale
  actual+=int(counts.sum()) if effects['poisson'] else float(counts.sum())
  if effects['poisson']:arrays.save(root/'counts'/f'{i:06d}.npy',counts)
  # Same whole-acquisition scale used by MC import, fixed before sampling.
  # Total matching changes exposure; report attenuation losses separately.
  if not effects['poisson'] and total==reference_total:projection=y
  else:projection=counts.astype(np.float64)/output_scale
  arrays.save(root/'projection'/f'{i:06d}.npy',projection)
  if i%32==0:atomic(root/'progress.json',dict(stage='Sampling Poisson counts',chunksDone=i+1,chunksTotal=len(op.chunks)))
 for name in ['truth.npy','sensitivity.npy']:shutil.copyfile(parent/name,root/name)
 report=dict(contract='miphys-poisson-acquisition-v1',expectedCounts=target,sampledCounts=actual if effects['poisson'] else None,seed=seed,rng='PCG64 / SeedSequence([seed, manifest chunk index])',referenceProjectionSum=reference_total,effectedProjectionSum=total,samplingCountsPerEffectedUnit=scale,countsPerProjectionUnit=output_scale,projectionUnitsPerCount=1/output_scale,reference=str(parent),matchedMc=s.get('matchedMc'),scaling='Fixed expected total including backgrounds; output uses the same original-reference total scale as MC import. No sampled-total renormalization. This normalizes global attenuation loss: shape comparison, not absolute efficiency.',fullSensitivity=True,effects=effects,models=effect_description(effects),attenuators=shapes,blur=blur_report,primarySumBeforeAttenuation=original_total,primarySumAfterAttenuation=primary_total,expectedPrimaryCounts=target*(1-scatter-random),expectedScatterSurrogateCounts=target*scatter,expectedRandomSurrogateCounts=target*random,reconstruction='Uncorrected saved-projector MLEM; original full geometric sensitivity',detectorGeometry=op.manifest['configuration'].get('detectorGeometry','center-ray'))
 atomic(root/'poisson-report.json',report)
 atomic(root/'projection'/'projection.json',{**op.description(),'noise':report})
 # Keep newly computed expected primary data; reuse the immutable parent when
 # no physical transform was requested. Avoid another 4+ GB write in that case.
 if arrays.exists(root/'primary'):
  if shapes:arrays.remove_tree(root/'primary')
  else:(root/'primary').rename(root/'expected-primary')
 truth=arrays.load(root/'truth.npy');images(root,truth,truth,op,'Acquisition variant: source preview',acquisition=True)
 atomic(root/'metrics.json',dict(elapsedSec=time.time()-started,**report));atomic(root/'progress.json',dict(stage='complete',sampledCounts=actual));(root/'complete').write_text('complete\n')


def reproject(root,s,op,e,ctx,groups,gate,counts):
 from cached_effects import blurred_source
 import run_cached_web as native
 import concurrent.futures as cf
 truth=arrays.load(Path(s['acquisition'])/'truth.npy',allow_pickle=False)
 blurred=blurred_source(truth,op.manifest['configuration'],e)
 arrays.save(Path(root)/'effective-source.npy',blurred)
 (Path(root)/'primary').mkdir(exist_ok=True)
 native.atomic(Path(root)/'progress.json',dict(stage='Reprojecting Gaussian source model (geometry read)',iteration=0))
 native.init(str(root),gate,counts)
 previous=native.COLLECTOR
 try:
  with arrays.Collector(ctx) as collector, cf.ProcessPoolExecutor(max_workers=len(groups),mp_context=ctx,initializer=native.init,initargs=(str(root),gate,counts,collector.queue,collector.failed)) as pool:
   native.COLLECTOR=collector;native.phase(pool,'effects_forward',groups)
 finally:native.COLLECTOR=previous
 return dict(sourceSum=float(truth.sum()),effectiveSourceSum=float(blurred.sum()),lostOutsideGrid=float(truth.sum()-blurred.sum()))
