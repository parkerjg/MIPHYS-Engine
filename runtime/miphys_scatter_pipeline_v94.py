"""Object-specific scatter acquisition and verified, fixed additive correction.

Path preparation runs on the coordinator. Face-pair quadrature uses CPU workers
on all requested Slurm nodes; every completed face pair is restartable.
"""
import concurrent.futures as cf
import json, math, multiprocessing as mp, os, shutil, subprocess, sys, time
from pathlib import Path
import miphys_native_bootstrap_v215 as native_runtime
native_runtime.restore()
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
from scipy.interpolate import RegularGridInterpolator
import miphys_scatter_v94 as physics
import miphys_intrinsic_psf_v93 as psf
from miphys_progress_v150 import atomic


def active(s):return bool(s.get('scatterModel',{}).get('contract')==physics.CONTRACT)

def response_model(s):return psf.descriptor(s) or psf.freeze(dict(tangentialFwhmMm=0,axialFwhmMm=0))

def save_array(path,a):
    path=Path(path);tmp=path.with_suffix('.pending.npy');arrays.save(tmp,a);arrays.replace(tmp,path)

def receipt(folder,a,b):
    p=Path(folder)/psf.block_name(a,b);v=arrays.load(p,mmap_mode='r',allow_pickle=False)
    return dict(faces=[a,b],file=p.name,shape=list(v.shape),bytes=arrays.size(p),sha256=arrays.digest(p))

def set_acceptance(c,rule):
    c['rule']=rule;lookup={name:i for i,name in enumerate(c['ids'])}
    c['excluded']=[sorted([lookup[a],lookup[b]]) for a,b in rule['excludedPairs']]

def acceptance(c,cfg,ia,ib):
    d=c['centers'][ib][None,:,:]-c['centers'][ia][:,None,:];trans=np.linalg.norm(d[:,:,:2],axis=2)
    angle=cfg['maxObliquityDeg'];rule=c['rule']
    if rule['mode']!='ring-difference':angle=min(angle,rule['maxAngleDeg'])
    keep=trans>0
    if angle<90:keep&=abs(d[:,:,2])<=trans*math.tan(math.radians(angle))+1e-10
    limit=rule['maxRingDifference'] if rule['mode']!='pair-angle' else None
    if cfg.get('maxRingDifference') is not None:limit=min(limit,cfg['maxRingDifference']) if limit is not None else cfg['maxRingDifference']
    if limit is not None:keep&=abs(c['rings'][ia][:,None]-c['rings'][ib][None,:])<=limit
    ai={int(v):i for i,v in enumerate(ia)};bi={int(v):i for i,v in enumerate(ib)}
    for i,j in c['excluded']:
        if i in ai and j in bi:keep[ai[i],bi[j]]=False
    return keep

def detector_grid(response,opt):
    faces=[];selected=[]
    for indices in response.groups:
        z=np.unique(response.centres[indices,2]);nt=len(indices)//len(z);xyz=response.centres[indices].reshape(nt,len(z),3)
        t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz[:,0,:2],axis=0),axis=1))]
        ti=np.unique(np.round(np.linspace(0,nt-1,min(nt,opt['detectorTangential']))).astype(int))
        zi=np.unique(np.round(np.linspace(0,len(z)-1,min(len(z),opt['detectorAxial']))).astype(int))
        nodes=indices.reshape(nt,len(z))[np.ix_(ti,zi)].ravel();offset=len(selected);selected.extend(nodes.tolist())
        faces.append(dict(axes=[t.tolist(),z.tolist()],sampleAxes=[t[ti].tolist(),z[zi].tolist()],nodes=list(range(offset,len(selected))),shape=[len(ti),len(zi)]))
    return np.asarray(selected),faces

def init_worker(folder):
    global DATA,JOB,RESPONSE,SCANNER,FOLDER,EFFICIENCY
    from miphys_siddon_part1 import scanner
    FOLDER=Path(folder);JOB=json.loads((FOLDER/'job.json').read_text())
    from miphys_energy_efficiency_v95 import frozen
    EFFICIENCY=frozen(json.dumps(JOB['energyEfficiencyModel'],sort_keys=True)) if JOB.get('energyEfficiencyModel') else None
    DATA={p.stem:arrays.load(p,mmap_mode='r',allow_pickle=False) for p in (FOLDER/'paths').glob('*.npy')}
    RESPONSE=psf.Response.load(JOB['cache'],JOB['response']);SCANNER=scanner(JOB['experiment']);set_acceptance(SCANNER,JOB['acceptance'])

def face_values(a, b, job, data, scanner, efficiency, response):
    """Evaluate the original detector-face quadrature independently of storage."""
    fa,fb=job['faces'][a],job['faces'][b];sample=np.empty((len(fa['nodes']),len(fb['nodes']),3))
    for ai,A in enumerate(fa['nodes']):
        for bi,B in enumerate(fb['nodes']):sample[ai,bi]=physics.evaluate(data,A,B,job['window'],job['resolution'],efficiency=efficiency)
    interp=RegularGridInterpolator(tuple(map(np.asarray,fa['sampleAxes']+fb['sampleAxes'])),sample.reshape(*fa['shape'],*fb['shape'],3),bounds_error=True)
    # Chunk interpolation to avoid a full 4D coordinate tensor for large faces.
    coordsA=np.stack(np.meshgrid(*fa['axes'],indexing='ij'),-1).reshape(-1,2)
    coordsB=np.stack(np.meshgrid(*fb['axes'],indexing='ij'),-1).reshape(-1,2)
    values=np.empty((len(coordsA),len(coordsB),3))
    for start in range(0,len(coordsA),32):
        aa=coordsA[start:start+32];q=np.empty((len(aa),len(coordsB),4));q[:,:,:2]=aa[:,None,:];q[:,:,2:]=coordsB[None,:,:]
        values[start:start+len(aa)]=interp(q)
    keep=acceptance(scanner,job['configuration'],response.groups[a],response.groups[b]);values*=keep[:,:,None]
    return values


def face_task(pair):
    a,b=pair;name=psf.block_name(a,b);done=FOLDER/(name+'.json')
    if arrays.exists(done):
        old=json.loads(done.read_text())
        if old.get('identity')!=JOB['identity']:raise ValueError('Scatter checkpoint identity mismatch')
        for part in ('single','double'):
            entry=old[part];p=FOLDER/part/name
            if not arrays.exists(p) or arrays.size(p)!=entry['bytes'] or arrays.digest(p)!=entry['sha256']:raise ValueError('Scatter checkpoint checksum mismatch')
        return old
    values = face_values(a, b, JOB, DATA, SCANNER, EFFICIENCY, RESPONSE)
    totals=values.sum(axis=(0,1));out=dict(identity=JOB['identity'],totals=totals.tolist())
    for part,value in [('single',values[:,:,0]),('double',values[:,:,1]+values[:,:,2])]:
        value=RESPONSE.apply(a,b,value);save_array(FOLDER/part/name,value);out[part]=receipt(FOLDER/part,a,b)
    atomic(done,out);return out

def run_rank(folder,rank=0,nodes=1):
    folder=Path(folder);job=json.loads((folder/'job.json').read_text());pairs=job['pairs'][rank::nodes];completed=0
    with cf.ProcessPoolExecutor(max_workers=job['workers'],mp_context=mp.get_context('spawn'),initializer=init_worker,initargs=(str(folder),)) as pool:
        pending={pool.submit(face_task,p) for p in pairs}
        while pending:
            ready,pending=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
            for future in ready:future.result();completed+=1
            atomic(folder/('rank-%d.json'%rank),dict(completed=completed,total=len(pairs),updatedAt=time.time()))

def validate_domain(s,cfg):
    """Never silently truncate known attenuating support outside the native grid."""
    lo=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2;hi=lo+cfg['fovMm']
    if s.get('attenuationMap'):
        d=s['attenuationMap'];aff=np.asarray(d['affineMm']).reshape(3,4)
        # Entire voxel-map envelope must fit; this conservative check includes air.
        corners=np.array(np.meshgrid(*[[-.5,n-.5] for n in d['dims']],indexing='ij')).reshape(3,-1).T
        corners=corners@aff[:,:3].T+aff[:,3]
        if np.any(corners<lo-1e-6) or np.any(corners>hi+1e-6):raise ValueError('Scatter requires the entire material-map envelope inside the native projector grid. Enlarge the grid or crop the map without removing material.')
    else:
        from cached_effects import attenuation_shapes
        for shape in attenuation_shapes(s['experiment']):
            # Shape parser provides exact world bounds used by primary attenuation.
            kind=shape['type'];center=np.asarray(shape['center'])
            if kind=='sphere':extent=np.full(3,shape['radius'])
            elif kind=='box':extent=np.asarray(shape['half'])
            elif kind=='cylinder':extent=np.array([shape['radius'],shape['radius'],shape['halfZ']])
            else:raise ValueError('Unsupported scatter material geometry')
            if np.any(center-extent<lo-1e-6) or np.any(center+extent>hi+1e-6):raise ValueError('Scatter material extends outside the native projector grid. Enlarge the grid before acquisition.')

@progress_io.stage('Object scatter')
@arrays.transaction
def acquisition(root,s,op,workers):
    from miphys_siddon_part1 import scanner
    root=Path(root);d=s['scatterModel'];opt=physics.settings(d['settings']);cfg=op.manifest['configuration']
    if not s.get('acquisitionPhysics',{}).get('attenuation') or s.get('response')!='geometric-density-v1':raise ValueError('SSS+DSS requires quantitative attenuation and geometric-density-v1')
    if d.get('crossSectionsSha256')!=arrays.digest(Path(__file__).with_name('miphys_scatter_xsections_v94.json')):raise ValueError('Scatter cross-section table differs from frozen acquisition')
    validate_domain(s,cfg)
    experiment=root/'experiment.json';atomic(experiment,s['experiment']);c=scanner(experiment);model=response_model(s);response=psf.Response.load(op.root,model)
    if list(c['ids'])!=response.ids or not np.allclose(c['centers'],response.centres,rtol=0,atol=1e-8):raise ValueError('Scatter scanner differs from saved detector geometry')
    set_acceptance(c,op.manifest['scannerAcceptance'])
    material=d['materialMap'];path=Path(material['path'])
    if arrays.digest(path)!=material['sha256']:raise ValueError('Scatter material checksum mismatch')
    source=root/('photon-source.npy' if arrays.exists(root/'photon-source.npy') else 'annihilation-source.npy' if arrays.exists(root/'annihilation-source.npy') else 'truth.npy')
    code=Path(__file__).parent
    identity=__import__('hashlib').sha256(json.dumps(dict(model=d,energyEfficiencyModel=s.get('energyEfficiencyModel'),settings=opt,configuration=cfg,projector=arrays.digest(Path(s['cache'])/'manifest.json'),experiment=s['experiment'],source=arrays.digest(source),detectors=arrays.digest(op.root/'detectors.npz'),implementation={n:arrays.digest(code/n) for n in ['miphys_energy_efficiency_v95.py','miphys_scatter_v94.py','miphys_scatter_pipeline_v94.py','miphys_scatter_xsections_v94.json','miphys_positron_range_catalog_v1.json','miphys_siddon_part1.py','miphys_intrinsic_psf_v93.py']}),sort_keys=True).encode()).hexdigest()
    folder=root/'scatter-v94';folder.mkdir(exist_ok=True);prior=folder/'identity.json'
    if arrays.exists(prior) and json.loads(prior.read_text())['identity']!=identity:raise ValueError('Scatter restart inputs changed; create a new acquisition')
    atomic(prior,dict(identity=identity))
    report=lambda p:atomic(root/'progress.json',{**p,'updatedAt':time.time()})
    selected,faces=detector_grid(response,opt);pairs=[[a,b] for b in range(len(faces)) for a in range(b)]
    storage=sum(len(response.groups[a])*len(response.groups[b])*8 for a,b in pairs)*4
    if shutil.disk_usage(root).free<storage*1.05:raise ValueError('Insufficient free space for full primary/scatter detector blocks: need approximately %.1f GiB'%(storage/2**30))
    paths=folder/'paths';paths.mkdir(exist_ok=True);manifest=paths/'complete.json'
    if arrays.exists(manifest):
        for name,sha in json.loads(manifest.read_text()).items():
            if arrays.digest(paths/name)!=sha:raise ValueError('Scatter path-cache checksum mismatch')
    else:
        medium=physics.Medium(cfg,np.fromfile(path,dtype='<u2'),d['materials'],arrays.load(source,allow_pickle=False))
        n=len(medium.points(opt['scatterGrid'],opt['seed'])[0]);estimated=(len(selected)*n+n*opt['pairMultiplicity']*4)*len(medium.energy)*8*3
        if estimated>s.get('memoryGbPerNode',128)*2**30*.4:raise ValueError('Scatter path cache exceeds memory budget; reduce sampling or increase memory')
        data=physics.prepare(medium,c['centers'][selected],c['boreNormals'][c['blocks'][selected]],np.full(len(selected),np.prod(c['crystalSizeMm'][:2])),opt,report)
        for name,value in data.items():save_array(paths/(name+'.npy'),value)
        atomic(manifest,{p.name:arrays.digest(p) for p in paths.glob('*.npy')});del data,medium
    for part in ('single','double'):(folder/part).mkdir(exist_ok=True)
    max_block=max(len(response.groups[a])*len(response.groups[b]) for a,b in pairs)
    effective=max(1,min(workers,8,int(s.get('memoryGbPerNode',128)*2**30*.3/max(1,max_block*100))))
    job=dict(identity=identity,energyEfficiencyModel=s.get('energyEfficiencyModel'),cache=str(op.root),response=model,experiment=str(experiment),configuration=cfg,acceptance=c['rule'],faces=faces,pairs=pairs,workers=effective,window=d['energyWindowKeV'],resolution=d['energyResolutionFwhmPercentAt511'])
    atomic(folder/'job.json',job);nodes=s.get('nodes',1)
    for p in folder.glob('rank-*.json'):p.unlink()
    if nodes>1:
        command=native_runtime.rank_command(Path(__file__).resolve(),['--rank',str(folder)],nodes,workers,exclusive=False,cpu_bind=False,unbuffered=False)
        with (folder/'workers.log').open('a') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=native_runtime.child_environment())
            while process.poll() is None:
                done=sum(json.loads(p.read_text()).get('completed',0) for p in folder.glob('rank-*.json'))
                report(dict(stage='SSS+DSS: detector-pair quadrature',facePairsDone=done,facePairsTotal=len(pairs),nodes=nodes,workersPerNode=effective));time.sleep(2)
            if process.returncode:raise RuntimeError('Scatter worker failed; see scatter-v94/workers.log')
    else:
        # Coordinator thread publishes progress while spawned CPU workers run.
        with cf.ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(run_rank,folder)
            while not future.done():
                p=folder/'rank-0.json';done=json.loads(p.read_text()).get('completed',0) if arrays.exists(p) else 0
                report(dict(stage='SSS+DSS: detector-pair quadrature',facePairsDone=done,facePairsTotal=len(pairs),workersPerNode=effective));cf.wait([future],timeout=2)
            future.result()
    records=[json.loads((folder/(psf.block_name(a,b)+'.json')).read_text()) for a,b in pairs]
    for part in ('single','double'):
        atomic(folder/part/'blocks.json',dict(contract=psf.CONTRACT,model=model,scatterContract=physics.CONTRACT,identity=identity,blocks=[r[part] for r in records]))
    primary=root/'primary-readout';meta=psf.pack(op,response,root/'projection',primary,report,budget=int(s.get('memoryGbPerNode',128)*2**30*.4))
    measured=root/'detector-readout';measured.mkdir(exist_ok=True);blocks=[];sums=np.zeros(3)
    matched_blocks=[]
    for a,b in pairs:
        name=psf.block_name(a,b);one=arrays.load(folder/'single'/name,allow_pickle=False);two=arrays.load(folder/'double'/name,allow_pickle=False)
        if s.get('matchedScatterVersion')==1:
            import hashlib
            matched_blocks.append(dict(faces=[a,b],file=name,single=hashlib.sha256(np.ascontiguousarray(one)).hexdigest(),
                double=hashlib.sha256(np.ascontiguousarray(two)).hexdigest(),bins=int(np.count_nonzero((one>0)|(two>0)))))
        p=primary/name;true=arrays.load(p,allow_pickle=False) if arrays.exists(p) else np.zeros_like(one)
        sums+=np.array([true.sum(),one.sum(),two.sum()]);save_array(measured/name,true+one+two);blocks.append(receipt(measured,a,b))
    atomic(measured/'blocks.json',dict(contract=psf.CONTRACT,model=model,scatterContract=physics.CONTRACT,identity=identity,blocks=blocks,inputSum=float(sums.sum()),outputSum=float(sums.sum())))
    totals=np.sum([r['totals'] for r in records],axis=0)
    audit=dict(contract=physics.CONTRACT,identity=identity,settings=opt,sourceFile=source.name,primarySum=float(sums[0]),singleSum=float(sums[1]),doubleSum=float(sums[2]),doubleSamePhotonSum=float(totals[1]),doubleBothPhotonsSum=float(totals[2]),scatterFraction=float(sums[1:].sum()/sums.sum()) if sums.sum()>0 else 0.,nodes=nodes,workersPerNode=effective,detectorSamples=len(selected),scatterPoints=int(arrays.load(paths/'points.npy',mmap_mode='r').shape[0]),scatterPairs=int(arrays.load(paths/'pairI.npy',mmap_mode='r').size),acceptance=c['rule'],energyWindowKeV=job['window'],energyResolutionFwhmPercentAt511=job['resolution'],correction='fixed saved simulator estimate from known activity and material maps; not independently estimated from prompts',units='existing ideal-511-keV geometric primary scale; no exposure or detection-efficiency calibration',limitations=['non-TOF','orders >=3 omitted','unpolarized free-electron Compton scattering','no Rayleigh or detector scatter','antiparallel annihilation approximation for scatter','coarse detector interpolation and finite-volume self-pair approximation','scatter attenuation uses composition/density xraylib total coefficients; primary retains its frozen mu511 model','numerical verification only; G4 validation required'])
    if s.get('energyEfficiencyModel'):
        audit.update(energyEfficiency=s['energyEfficiencyModel'],units=s['energyEfficiencyModel']['units'])
        audit['limitations']=[x.replace('no Rayleigh or detector scatter','no object Rayleigh; isolated-crystal detector response') for x in audit['limitations']]
    if s.get('matchedScatterVersion')==1:
        inventory=folder/'matched-inventory.json'
        atomic(inventory,dict(identity=identity,entries=matched_blocks))
        audit.update(matchedScatterVersion=1,geometrySha256=s['mergedProjectorV286']['geometryManifestSha256'],
                     responseSha256=None,inventorySha256=psf.digest(inventory),positiveScatterBins=sum(r['bins'] for r in matched_blocks))
    atomic(root/'scatter-report.json',audit)
    atomic(root/'detector-psf.json',dict(enabled=psf.descriptor(s) is not None,model=model,inputSum=float(sums.sum()),outputSum=float(sums.sum()),location='identical readout applied to primary, single and double scatter'))

def background(parent,expected_model):
    parent=Path(parent);s=json.loads((parent/'request.json').read_text())
    if not active(s):raise ValueError('Scatter correction needs a frozen SSS+DSS acquisition')
    audit=json.loads((parent/'scatter-report.json').read_text());measured=psf.inventory(parent/'detector-readout',expected_model)
    from miphys_scatter_histories_v123 import CONTRACT as coupled_contract,Background
    if audit['contract']==coupled_contract:
        sampled=Background(parent,expected_model)
        survival=None
        if s.get('rateEffectsModel'):
            from miphys_rate_effects_v105 import load as load_rate
            survival,_,_=load_rate(parent,expected_model)
        def read_sampled(a,b,t=None):
            value=sampled.plane(a,b,t)
            return value*survival(a,b) if survival else value
        return read_sampled,audit
    if measured.get('identity')!=audit['identity']:raise ValueError('Scatter/readout acquisition identity mismatch')
    folders=[parent/'scatter-v94'/p for p in ('single','double')];maps=[]
    for folder in folders:
        info=psf.inventory(folder,expected_model)
        if info.get('identity')!=audit['identity']:raise ValueError('Scatter component identity mismatch')
        entries={tuple(e['faces']):e for e in info['blocks']}
        if set(entries)!={tuple(e['faces']) for e in measured['blocks']}:raise ValueError('Scatter component topology mismatch')
        for a,b,value in psf.iter_blocks(folder,verify=True):
            e=next(x for x in measured['blocks'] if x['faces']==[a,b])
            if list(value.shape)!=e['shape']:raise ValueError('Scatter component shape mismatch')
        maps.append(entries)
    def load(a,b):return sum(arrays.load(folder/psf.block_name(a,b),allow_pickle=False) for folder in folders)
    return load,audit

if __name__=='__main__':
    if native_runtime.launch_check(): raise SystemExit(0)
    if len(sys.argv)!=3 or sys.argv[1]!='--rank':raise SystemExit('Use --rank ACQUISITION/scatter-v94')
    run_rank(sys.argv[2],int(os.environ.get('SLURM_PROCID','0')),int(os.environ.get('SLURM_NTASKS','1')))
