"""MC event import and shape comparisons. Does not modify MC transport or cache weights."""
import concurrent.futures as cf
import hashlib,json,sqlite3,shutil,zipfile,re
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io

def atomic(p,obj):
 if progress_io.publish(p,obj):return
 arrays.commit()
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj));arrays.replace(tmp,p)

def read_json_member(z,name):
 info=z.getinfo(name)
 if info.file_size>16*1024*1024:raise ValueError('Experiment metadata exceeds limit')
 return json.loads(z.read(name))

def detector_lookup(detfile, geometry):
 """Exact hierarchy aliases for existing flat cache IDs; never use hit positions."""
 seg=geometry.get('segmentation',{})
 if seg.get('mode')!='physical-crystals':
  raise ValueError('MC cache import requires physical-crystals segmentation')
 def count(key, obj=seg):
  value=obj.get(key)
  if isinstance(value,bool) or not isinstance(value,(int,float)) or value<1 or int(value)!=value:
   raise ValueError('Invalid scanner hierarchy count: '+key)
  return int(value)
 mt_n=count('miniBlocksTangential');mz_n=count('miniBlocksAxial')
 ct_n=count('crystalsPerMiniTangential');cz_n=count('crystalsPerMiniAxial')
 r_n=count('axialBlockRings');nt=mt_n*ct_n;nz=r_n*mz_n*cz_n
 kind=geometry.get('type')
 if kind=='ring':
  nb=count('blocks',geometry.get('ring',{}));cache_labels=[f'{b+1:02d}' for b in range(nb)]
 elif kind=='opposed_heads':
  nb=2;cache_labels=['A','B']
 else:raise ValueError('Unsupported scanner geometry for MC crystal mapping')
 with arrays.load(detfile) as data:ids=[str(x) for x in data['ids']]
 if len(ids)!=nb*nt*nz or len(set(ids))!=len(ids):
  raise ValueError('Cache detector inventory does not match scanner hierarchy')
 labels={label:b for b,label in enumerate(cache_labels)};lookup={};seen=set()
 for i,key in enumerate(ids):
  match=re.fullmatch(r'([^:]+):([1-9][0-9]*):([1-9][0-9]*)',key)
  if not match or match[1] not in labels:
   raise ValueError('Unsupported cache crystal ID: '+key)
  b=labels[match[1]];t=int(match[2])-1;z=int(match[3])-1
  if not (0<=t<nt and 0<=z<nz):raise ValueError('Cache crystal index outside scanner hierarchy: '+key)
  seen.add((b,t,z));mt,ct=divmod(t,ct_n);r,within=divmod(z,mz_n*cz_n);mz,cz=divmod(within,cz_n)
  # G4 physical touchables use numeric block labels, including opposed heads.
  label=str(b+1).zfill(max(2,len(str(nb))))
  alias=f'{label}:R{r+1:02d}:MT{mt+1:02d}:MZ{mz+1:02d}:CT{ct+1:02d}:CZ{cz+1:02d}'
  for name in (key,alias):
   if name in lookup:raise ValueError('Ambiguous crystal ID mapping: '+name)
   lookup[name]=i
 if len(seen)!=nb*nt*nz:raise ValueError('Incomplete cache detector inventory')
 return lookup,len(ids)

def import_part(task):
 prepared,part,detfile,destination,selection,geometry,*options=task
 physical=bool(options and options[0])
 name=part['file']
 if Path(name).name!=name:raise ValueError('Invalid prepared part path')
 path=Path(prepared)/name
 lookup,n=detector_lookup(detfile,geometry)
 db=sqlite3.connect(destination);db.execute('CREATE TABLE counts (key INTEGER PRIMARY KEY, n INTEGER NOT NULL)')
 totals={'events':0,'selected':0,'sameDetector':0,'unknownClassification':0};classes={};batch=[];digest=hashlib.sha256();size=0
 def flush():
  if not batch:return
  keys,counts=np.unique(np.asarray(batch,dtype=np.int64),return_counts=True)
  db.executemany('INSERT INTO counts VALUES (?,?) ON CONFLICT(key) DO UPDATE SET n=n+excluded.n',((int(k),int(v)) for k,v in zip(keys,counts)));db.commit();batch.clear()
 try:
  with path.open('rb') as stream:
   for line in stream:
    digest.update(line);size+=len(line)
    if not line.strip():continue
    row=json.loads(line)
    if physical and any(x.get('weight',1)!=1 or x.get('event_weight',1)!=1 or x.get('history_weight',1)!=1 for x in (row,row.get('single_1',{}),row.get('single_2',{}))):raise ValueError('Weighted MC histories are not supported in absolute v346')
    totals['events']+=1;cl=str(row.get('classification','unknown'));classes[cl]=classes.get(cl,0)+1
    if selection=='true' and cl!='true':
     if cl=='unknown':totals['unknownClassification']+=1
     continue
    singles=[row.get('single_1',{}),row.get('single_2',{})];inds=[]
    for single in singles:
     key=single.get('detector_element_id')
     if key is None or str(key) not in lookup:raise ValueError('MC crystal ID not in cache: '+str(key)+'. No position-based guessing is allowed.')
     inds.append(lookup[str(key)])
    i,j=sorted(inds)
    if i==j:totals['sameDetector']+=1;continue
    batch.append(i*n+j);totals['selected']+=1
    if len(batch)>=200000:flush()
  flush()
  if digest.hexdigest()!=part['sha256'] or size!=part['byteLength'] or totals['events']!=part['coincidences']:raise ValueError('Prepared coincidence part integrity mismatch: '+name)
 finally:db.close()
 return dict(path=destination,totals=totals,classes=classes)

@arrays.transaction
def import_mc(root,s,op):
 root=Path(root);parent=Path(s['acquisition']);provenance=json.loads((parent/'request.json').read_text()).get('experiment')
 if not provenance:raise ValueError('Create a new discrete acquisition with this update to freeze its source settings before pairing MC.')
 with zipfile.ZipFile(s['mc']['source']) as z:
  experiment=read_json_member(z,'experiment.miphys.json')
  export=read_json_member(z,'manifest/export-manifest.json')
 if experiment.get('scanner',{}).get('geometry')!=provenance.get('scanner',{}).get('geometry'):raise ValueError('MC scanner geometry differs from the frozen discrete experiment')
 if not experiment.get('source') or experiment['source']!=provenance.get('source'):raise ValueError('MC source definition differs from the frozen discrete experiment. Run both from the same saved source.')
 prepared=Path(s['mc']['prepared']);raw=(prepared/'manifest.json').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=s['mc']['manifestSha256']:raise ValueError('Prepared manifest changed after submission')
 meta=json.loads(raw)
 if meta.get('contract')!='miphys-prepared-coincidences-v1' or meta.get('sourceSha256')!=s['mc']['sha256']:raise ValueError('Prepared data does not match selected MC source')
 if meta.get('experimentFingerprint') and meta['experimentFingerprint']!=export.get('experimentFingerprint'):raise ValueError('MC experiment fingerprint differs from prepared data')
 shutil.copyfile(parent/'truth.npy',root/'truth.npy');shutil.copyfile(parent/'sensitivity.npy',root/'sensitivity.npy')
 (root/'projection').mkdir(exist_ok=True);(root/'counts').mkdir(exist_ok=True)
 totals={'events':0,'selected':0,'sameDetector':0,'unknownClassification':0};classes={};db=sqlite3.connect(root/'pair-counts.sqlite');db.execute('CREATE TABLE IF NOT EXISTS counts (key INTEGER PRIMARY KEY,n INTEGER NOT NULL)');db.execute('DELETE FROM counts');db.commit()
 parts=meta['parts'];completed=0
 with cf.ProcessPoolExecutor(max_workers=min(s['workers'],max(1,len(parts)))) as pool:
  tasks=[(str(prepared),p,str(Path(s['cache'])/'detectors.npz'),str(root/f'events-{i}.sqlite'),s['mc']['selection'],experiment['scanner']['geometry']) for i,p in enumerate(parts)]
  # Files are private to this import; a failed retry starts clean.
  for t in tasks:Path(t[3]).unlink(missing_ok=True)
  futures=[pool.submit(import_part,t) for t in tasks]
  for f in cf.as_completed(futures):
   result=f.result();other=sqlite3.connect(result['path']);cur=other.execute('SELECT key,n FROM counts')
   while True:
    batch=cur.fetchmany(100000)
    if not batch:break
    db.executemany('INSERT INTO counts VALUES (?,?) ON CONFLICT(key) DO UPDATE SET n=n+excluded.n',batch);db.commit()
   other.close();Path(result['path']).unlink()
   for k,v in result['totals'].items():totals[k]+=v
   for k,v in result['classes'].items():classes[k]=classes.get(k,0)+v
   completed+=1;atomic(root/'progress.json',dict(stage='Mapping MC coincidences',chunksDone=completed,chunksTotal=len(parts)))
 if totals['events']!=meta['coincidences']:raise ValueError('Prepared event total mismatch')
 if s['mc']['selection']=='true' and totals['unknownClassification']:raise ValueError('True-only import encountered unknown classifications; choose all prompts explicitly or fix MC truth labels')
 n=len(arrays.load(Path(s['cache'])/'detectors.npz')['ids']);retained=0;reference_sum=0.
 for i,c in enumerate(op.chunks):
  pairs=np.fromfile(Path(s['cache'])/c['folder']/'pairs.bin',dtype='<u4').reshape(-1,2);keys=pairs[:,0].astype(np.int64)*n+pairs[:,1];values=np.zeros(len(keys),dtype=np.float64)
  if len(keys):
   order=np.argsort(keys);sortedkeys=keys[order]
   cursor=db.execute('SELECT key,n FROM counts WHERE key>=? AND key<=?',(int(keys.min()),int(keys.max())))
   while True:
    records=cursor.fetchmany(100000)
    if not records:break
    records=np.asarray(records,dtype=np.int64);idx=np.searchsorted(sortedkeys,records[:,0]);ok=idx<len(keys);ok[ok]=sortedkeys[idx[ok]]==records[ok,0];values[order[idx[ok]]]=records[ok,1]
  arrays.save(root/'counts'/f'{i:06d}.npy',values);retained+=int(values.sum());reference_sum+=float(arrays.load(parent/'projection'/f'{i:06d}.npy',mmap_mode='r').sum())
  atomic(root/'progress.json',dict(stage='Writing exact cache pair order',chunksDone=i+1,chunksTotal=len(op.chunks)))
 db.close()
 if retained<=0 or reference_sum<=0:raise ValueError('No usable MC counts or empty discrete reference')
 scale=reference_sum/retained
 for i,c in enumerate(op.chunks):arrays.save(root/'projection'/f'{i:06d}.npy',arrays.load(root/'counts'/f'{i:06d}.npy')*scale)
 report=dict(detectorIdMapping='exact scanner hierarchy to flat cache indices v1; no position matching',contract='miphys-mc-cache-import-v1',**totals,classes=classes,retained=retained,outsideCache=totals['selected']-retained,referenceProjectionSum=reference_sum,mcToReferenceScale=scale,selection=s['mc']['selection'],sourceSha256=s['mc']['sha256'],sourceDefinitionMatch=True,sourceRasterMatch='not verified: discrete uses native-grid sampling; MC retains original source representation',scaling='One whole-acquisition total match for shape comparison only; not absolute sensitivity calibration',model='MC physical detector response reconstructed with selected saved projector; model mismatch remains',detectorGeometry=op.manifest['configuration'].get('detectorGeometry','center-ray'),mcRequestedSettings={k:experiment.get(k) for k in ['source','acquisition','attenuation','environment','execution','physics']},mcDetectorResponse=experiment.get('scanner',{}).get('detector',{}),physicsVerification='Frozen requested settings only; this import does not certify that every transport toggle was honored',sorterConfig=meta.get('sorterConfig',{}))
 atomic(root/'import-report.json',report);atomic(root/'provenance.json',dict(discrete=provenance,mc=experiment,report=report));atomic(root/'projection'/'projection.json',{**op.description(),'units':'MC counts scaled to reference line-integral total','scale':scale});return report

def compare(root,s,op):
 import matplotlib.pyplot as plt
 a=arrays.load(Path(s['reference'])/'reconstruction.npy',mmap_mode='r');b=arrays.load(Path(s['candidate'])/'reconstruction.npy',mmap_mode='r');truth=arrays.load(Path(s['reference'])/'truth.npy',mmap_mode='r')
 noise=arrays.load(Path(s['poisson'])/'reconstruction.npy',mmap_mode='r') if s.get('poisson') else None
 volumes=[a,b]+([] if noise is None else [noise])
 if any(v.shape!=op.shape or not np.all(np.isfinite(v)) for v in volumes):raise ValueError('Comparison grids differ or contain invalid values')
 def ac_report(directory):
  p=Path(directory)/'reconstruction-corrections.json'
  if not arrays.exists(p):p=Path(directory)/'attenuation-correction.json'
  return json.loads(p.read_text()) if arrays.exists(p) else {'enabled':False}
 corrections={label:ac_report(directory) for label,directory in [('discrete',s['reference']),('mc',s['candidate'])]+([('variant',s['poisson'])] if noise is not None else [])}
 for directory in [s['candidate']]+([s['poisson']] if noise is not None else []):
  if not np.array_equal(truth,arrays.load(Path(directory)/'truth.npy')):raise ValueError('Comparison truth differs')
  if not np.array_equal(arrays.load(Path(s['reference'])/'sensitivity.npy'),arrays.load(Path(directory)/'sensitivity.npy')):
   if not (corrections['discrete'].get('enabled') or ac_report(directory).get('enabled')):raise ValueError('Comparison full sensitivity differs without a recorded reconstruction correction')
   reference_request=json.loads((Path(s['reference'])/'request.json').read_text());other_request=json.loads((Path(directory)/'request.json').read_text())
   if reference_request['cache']!=other_request['cache'] or reference_request['selection']!=other_request['selection']:raise ValueError('Corrected comparison cache or selection differs')
 (root/'slices').mkdir(exist_ok=True);cfg=op.manifest['configuration'];xy=cfg['fovMm'][:2];center=cfg['centerMm'][:2];extent=[center[0]-xy[0]/2,center[0]+xy[0]/2,center[1]-xy[1]/2,center[1]+xy[1]/2];vmax=max(float(a.max()),float(b.max()),float(truth.max()),1e-12);diffmax=max(float(np.max(np.abs(b-a))),1e-12)
 if noise is not None:vmax=max(vmax,float(noise.max()))
 def render(k,path):
  fig,axs=plt.subplots(1,3 if noise is not None else 4,figsize=(13,4) if noise is not None else (15,3.7),constrained_layout=True)
  views=[a[k],noise[k],b[k]] if noise is not None else [truth[k],a[k],b[k],b[k]-a[k]]
  titles=['Discrete · noiseless','Discrete variant (see models)','MC · total-matched'] if noise is not None else ['Native-grid source','Discrete MLEM','MC MLEM · total-matched','MC − discrete']
  if noise is not None:titles=[t+' · corrections: '+corrections[k].get('label', 'attenuation' if corrections[k].get('enabled') else 'none') for t,k in zip(titles,['discrete','variant','mc'])]
  else:
   titles[1]+=' · corrections: '+corrections['discrete'].get('label','attenuation' if corrections['discrete'].get('enabled') else 'none');titles[2]+=' · corrections: '+corrections['mc'].get('label','attenuation' if corrections['mc'].get('enabled') else 'none')
  for ax,data,title in zip(axs,views,titles):
   diff=title=='MC − discrete';im=ax.imshow(data,origin='lower',extent=extent,cmap='coolwarm' if diff else 'inferno',vmin=-diffmax if diff else 0,vmax=diffmax if diff else vmax);ax.set_title(__import__('textwrap').fill(title,38),fontsize=9);ax.set_xlabel('x mm');fig.colorbar(im,ax=ax,shrink=.8)
  fig.suptitle(f'Shape comparison · z={op.origin+(k+.5)*op.slice_mm:g} mm · {s["iterations"]} MLEM iterations · same geometric cache; corrections per panel');fig.savefig(path,dpi=110);plt.close(fig)
 for k in range(op.shape[0]):
  render(k,root/'slices'/f'{k:05d}.png');atomic(root/'progress.json',dict(stage='Rendering comparison',chunksDone=k+1,chunksTotal=op.shape[0]))
 render(op.shape[0]//2,root/'preview.png')
 # Profiles and numerical volumes preserve values; no per-slice or per-image normalization.
 np.savez(root/'comparison.npz',discrete=a,mc=b,truth=truth,**({'poisson':noise} if noise is not None else {}))
 metrics=dict(reconstructionCorrections=corrections,relativeL2McVsDiscrete=float(np.linalg.norm(b-a)/max(np.linalg.norm(a),1e-30)),mcTotal=float(b.sum()),discreteTotal=float(a.sum()),scaling='MC acquisition total matched once, before reconstruction',interpretation='Includes MC noise and detector/source model differences; not a physics-equivalence validation')
 if noise is not None:
  noise_request=json.loads((Path(s['poisson'])/'request.json').read_text())
  metrics['poisson']=json.loads((Path(noise_request['acquisition'])/'poisson-report.json').read_text())
  metrics['relativeL2PoissonVsDiscrete']=float(np.linalg.norm(noise-a)/max(np.linalg.norm(a),1e-30))
  metrics['sharedDisplayRange']=[0,vmax]
 atomic(root/'profiles.json',dict(xMm=(center[0]-xy[0]/2+(np.arange(op.nx)+.5)*xy[0]/op.nx).tolist(),discreteXSum=a.sum(axis=(0,1)).tolist(),mcXSum=b.sum(axis=(0,1)).tolist(),zMm=(op.origin+(np.arange(op.shape[0])+.5)*op.slice_mm).tolist(),discreteZSum=a.sum(axis=(1,2)).tolist(),mcZSum=b.sum(axis=(1,2)).tolist()))
 atomic(root/'metrics.json',metrics);atomic(root/'progress.json',{'stage':'complete',**metrics});(root/'complete').write_text('complete\n')
