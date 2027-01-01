"""Quantitative per-quadrature-ray attenuation; reusable object-specific operator.

Base CSR geometry is linked, never copied or modified. Only attenuated probability
coefficients are saved. No count matching, activity rescaling, or image correction.
Analytic nonoverlapping materials or one native voxel μ-map; unsupported combinations are rejected.
"""
import fcntl,hashlib,json,os,uuid
from pathlib import Path
import numpy as np
from miphys_cached_projector import CachedProjector
from cached_effects import attenuation_shapes
CONTRACT='miphys-ray-attenuation-v66'

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def atomic(p,value):
 p=Path(p);tmp=p.with_name(p.name+'.tmp-'+uuid.uuid4().hex)
 with tmp.open('w') as f:json.dump(value,f,sort_keys=True);f.flush();os.fsync(f.fileno())
 tmp.replace(p)

def enabled(request):return request.get('acquisitionPhysics',{}).get('attenuation') is True

def source_request(request):
 if request['kind']=='acquisition':return request
 if request.get('acquisition'):
  return json.loads((Path(request['acquisition'])/'request.json').read_text())
 return {}

def descriptor(base,request):
 if request.get('response')!='geometric-density-v1':raise ValueError('Quantitative attenuation requires geometric-density-v1')
 experiment=request['experiment']
 if experiment.get('environment',{}).get('sourceAssembly',{}).get('enabled'):raise ValueError('Resolve the source assembly into analytic material objects before attenuation')
 if experiment.get('environment',{}).get('world',{}).get('material','vacuum')!='vacuum':raise ValueError('Quantitative analytic attenuation currently requires a vacuum world; add supported material objects explicitly')
 voxel=request.get('attenuationMap')
 if voxel:voxel={k:v for k,v in voxel.items() if k not in ('additionalShapes','composition')}
 shapes=[{k:v for k,v in shape.items() if k!='id'} for shape in attenuation_shapes(experiment,skip_voxel=bool(voxel))]
 if voxel and shapes:
  contact='supportBackgroundCmInv' in voxel
  voxel={**voxel,'additionalShapes':list(shapes) if contact else shapes,'composition':'support-contact-v1' if contact else 'disjoint-map-and-analytic-v292'}
  from miphys_voxel_attenuation_v68 import validate_additional_shapes
  if not contact:validate_additional_shapes(voxel)
 if voxel:
  from miphys_voxel_attenuation_v68 import prepare
  path=prepare(base,voxel)
  if 'supportBackgroundCmInv' in voxel:
   if not shapes:raise ValueError('Missing frozen attenuation support')
   validate_additional_shapes(voxel,np.memmap(path,dtype='<f4',mode='r'))

 shapes.sort(key=lambda shape:json.dumps(shape,sort_keys=True))
 code=Path(__file__).parent
 return dict(contract=CONTRACT,baseManifestSha256=digest(base/'manifest.json'),
  shapes=shapes,voxelMap={k:v for k,v in voxel.items() if k!='path'} if voxel else None,implementation={n:digest(code/n) for n in ('miphys_attenuation_v66.py','miphys_siddon_part1.py','cached_effects.py','miphys_voxel_attenuation_v68.py','miphys_endpoint_psf_v92.py')})

def resolve(request,selection=None):
 """Resolve once per worker. Acquisitions build chunks lazily; recons require them."""
 from miphys_noncollinearity_v75 import selected,resolve as angular_resolve
 if selected(request):return angular_resolve(request,selection)
 source=source_request(request)
 use=enabled(source) and (request['kind']=='acquisition' or request.get('corrections',{}).get('attenuation',request.get('attenuationCorrection',False)))
 base=Path(request['cache']).resolve()
 if not use:return CachedProjector(base,**(selection or request['selection']),response=request.get('response','lengths'))
 d=descriptor(base,source);key=hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 folder=base/'attenuation-v66'/key;folder.mkdir(parents=True,exist_ok=True)
 with (folder/'operator.lock').open('a+b') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  path=folder/'manifest.json'
  if not path.exists():
   manifest=json.loads((base/'manifest.json').read_text());manifest['key']=key
   for chunk in manifest['chunks']:
    chunk['files']['geometric_probability.bin']={'bytes':8*int(chunk['entries'])}
   manifest['attenuationOperator']=dict(descriptor=d,base=str(base))
   # "complete" is the immutable topology. Per-chunk readiness is checked before reads.
   atomic(path,manifest)
  elif json.loads(path.read_text()).get('attenuationOperator')!=dict(descriptor=d,base=str(base)):
   raise ValueError('Attenuation operator identity mismatch')
  det=folder/'detectors.npz'
  if not det.exists():det.symlink_to(base/'detectors.npz')
 op=CachedProjector(folder,**(selection or request['selection']),response=request['response'])
 import copy
 op.chunks=copy.deepcopy(op.chunks)
 op.attenuation_v66=dict(base=base,descriptor=d,experiment=source['experiment'],build=request['kind']=='acquisition')
 if d.get('voxelMap'):
  from miphys_voxel_attenuation_v68 import VoxelTransmission,location
  op.attenuation_v66['transmission']=VoxelTransmission(location(base,d['voxelMap']),d['voxelMap'])
 return op

def ensure_chunk(op,chunk):
 """Reintegrate only existing accepted pairs; verify topology against saved CSR."""
 cfg=getattr(op,'attenuation_v66',None)
 if cfg is None:return
 base=cfg['base']/chunk['folder'];folder=op.root/chunk['folder'];folder.mkdir(parents=True,exist_ok=True)
 with (folder/'attenuation.lock').open('a+b') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  done=folder/'attenuation-complete.json';weight=folder/'geometric_probability.bin'
  if done.exists():
   receipt=json.loads(done.read_text())
   if receipt.get('entries')!=int(chunk['entries']) or weight.stat().st_size!=8*int(chunk['entries']):raise ValueError('Invalid attenuation coefficient cache')
   chunk['files']['geometric_probability.bin']={'bytes':8*int(chunk['entries']),'sha256':receipt['sha256']}
   return
  if not cfg['build']:raise ValueError('Attenuation preparation incomplete; finish the acquisition before reconstructing')
  print('Preparing per-ray attenuation: '+chunk['folder']+' ('+str(chunk['pairs'])+' pairs)',flush=True)
  from miphys_siddon_part1 import scanner,pair_coefficients
  scene=op.root/'scanner-input.json'
  # One shared scene is immutable; independent workers may arrive together.
  if not scene.exists():atomic(scene,dict(scanner=cfg['experiment']['scanner']))
  c=scanner(scene)
  with np.load(cfg['base']/'detectors.npz',allow_pickle=False) as det:
   if not np.array_equal(c['centers'],det['centers_mm']):raise ValueError('Frozen scanner differs from saved projector detectors')
  pairs=np.memmap(base/'pairs.bin',dtype='<u4',mode='r',shape=(int(chunk['pairs']),2)) if chunk['pairs'] else np.empty((0,2),dtype='<u4')
  ptr=np.memmap(base/'indptr.bin',dtype='<u8',mode='r',shape=(int(chunk['pairs'])+1,))
  vox=np.memmap(base/'voxel.bin',dtype='<u4',mode='r',shape=(int(chunk['entries']),)) if chunk['entries'] else np.empty(0,dtype='<u4')
  original=np.memmap(base/'geometric_probability.bin',dtype='<f8',mode='r',shape=(int(chunk['entries']),)) if chunk['entries'] else np.empty(0)
  temp=folder/('probability.tmp-'+uuid.uuid4().hex);sha=hashlib.sha256();position=0
  try:
   with temp.open('wb') as out:
    first=0
    while first<len(pairs):
     i=int(pairs[first,0]);stop=first+1
     while stop<len(pairs) and stop-first<128 and pairs[stop,0]==i:stop+=1
     js=pairs[first:stop,1]
     kept,rows,v,length,p=pair_coefficients(c,op.manifest['configuration'],i,js,cfg.get('transmission',cfg['descriptor']['shapes']))
     lo=int(ptr[first]);hi=int(ptr[stop]);expected_rows=np.repeat(np.arange(stop-first),np.diff(ptr[first:stop+1]).astype(int))
     if not np.array_equal(kept,js) or not np.array_equal(rows,expected_rows) or not np.array_equal(v,vox[lo:hi]):raise ValueError('Ray regeneration does not match saved projector topology; rebuild this projector with the current builder')
     if not np.all(np.isfinite(p)) or np.any(p<0) or np.any(p>original[lo:hi]*(1+1e-10)+1e-15):raise ValueError('Invalid attenuated probability coefficients')
     b=p.astype('<f8').tobytes();out.write(b);sha.update(b);position+=len(p);first=stop
    if position!=int(chunk['entries']):raise ValueError('Incomplete attenuation chunk')
    out.flush();os.fsync(out.fileno())
   temp.replace(weight)
   for name in ('pairs.bin','indptr.bin','voxel.bin','length_mm.bin'):
    link=folder/name
    if not link.exists():link.symlink_to(base/name)
   atomic(done,dict(contract=CONTRACT,entries=position,sha256=sha.hexdigest(),base=str(base)))
   chunk['files']['geometric_probability.bin']={'bytes':8*position,'sha256':sha.hexdigest()}
  finally:
   if temp.exists():temp.unlink()

def full_sensitivity(root,request,op,ctx,groups,gate,counts):
 """Reusable full H.T(1), independent of source/result and recon selection."""
 import run_cached_web as native
 folder=op.root/'full-sensitivity-v66';folder.mkdir(exist_ok=True)
 path=folder/'sensitivity.npy';meta=folder/'complete.json'
 with (folder/'build.lock').open('a+b') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if meta.exists():
   if digest(path)!=json.loads(meta.read_text())['sha256']:raise ValueError('Full sensitivity checksum mismatch')
   value=np.load(path,allow_pickle=False)
   if value.shape!=(op.nz,op.ny,op.nx) or not np.all(np.isfinite(value)) or np.any(value<0):raise ValueError('Invalid shared full sensitivity')
   return value
  fine=CachedProjector(op.root,response=op.response)
  fine.attenuation_v66=getattr(op,'attenuation_v66',None)
  if request.get('nodes',1)>1:
   from miphys_acquisition_cluster_v1 import forward
   value=forward(root,request,fine,len(groups),mode='operator_sensitivity')
  else:
   import concurrent.futures as cf
   # Workers resolve the current reconstruction operator, then use full native coverage.
   with cf.ProcessPoolExecutor(max_workers=len(groups),mp_context=ctx,initializer=native.init,initargs=(str(root),gate,counts)) as pool:
    value=sum((f.result() for f in [pool.submit(native.worker,('operator_sensitivity',k,g)) for k,g in enumerate(groups)]),np.zeros(fine.shape))
  publish_full(op,value)
  return value

def publish_full(op,value):
 if value.shape!=(op.nz,op.ny,op.nx) or not np.all(np.isfinite(value)) or np.any(value<0):raise ValueError('Invalid full sensitivity publication')
 folder=op.root/'full-sensitivity-v66';folder.mkdir(exist_ok=True)
 p=folder/'sensitivity.npy';temp=folder/('sensitivity.tmp-'+uuid.uuid4().hex)
 with temp.open('wb') as f:np.save(f,value,allow_pickle=False);f.flush();os.fsync(f.fileno())
 temp.replace(p);atomic(folder/'complete.json',dict(sha256=digest(p)))
