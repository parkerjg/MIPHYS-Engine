"""Projector-owned material angular response caches and distributed preparation.

Component caches depend on scanner/grid/material angular law, exact material mask and optional mu,
never on source activity or result IDs. Assembly depends on annihilation labels.
All scanner-admitted pairs remain in a common order, including empty rows.
"""
import concurrent.futures as cf
import copy,fcntl,hashlib,json,multiprocessing as mp,os,shutil,signal,socket,subprocess,sys,time,uuid
from pathlib import Path
import miphys_native_bootstrap_v215 as native_runtime
native_runtime.restore()
import numpy as np
from miphys_noncollinearity_physics_v75 import CONTRACT,canonical,digest,quadrature,material

PAIR_COUNTS=None
PAIR_INDICES={}
PROGRESS_COUNTS=None
PROGRESS_FIELDS=('fragmentsBuilt','fragmentsReused','rowsCommitted','componentsCompleted','activeMaterial','assembling','chunksReused')
def initialize_counts(counts,indices,progress=None):
    global PAIR_COUNTS,PAIR_INDICES,PROGRESS_COUNTS
    PAIR_COUNTS=counts;PAIR_INDICES={v:k for k,v in enumerate(indices)};PROGRESS_COUNTS=progress

def count_progress(index,field,n=1,replace=False):
    if PROGRESS_COUNTS is not None:
        offset=PAIR_INDICES[index]*len(PROGRESS_FIELDS)+PROGRESS_FIELDS.index(field)
        with PROGRESS_COUNTS.get_lock():
            PROGRESS_COUNTS[offset]=n if replace else PROGRESS_COUNTS[offset]+n

def progress_snapshot(progress):
    with progress.get_lock():values=list(progress[:])
    rows=[values[i:i+len(PROGRESS_FIELDS)] for i in range(0,len(values),len(PROGRESS_FIELDS))]
    result={k:sum(row[i] for row in rows) for i,k in enumerate(PROGRESS_FIELDS) if k!='activeMaterial'}
    materials={}
    for row in rows:
        encoded=row[4]
        if encoded:materials[str(encoded-1)]=materials.get(str(encoded-1),0)+1
    result['activeMaterialWorkers']=materials
    return result
def count_pairs(index,n):
    if PAIR_COUNTS is not None:
        with PAIR_COUNTS.get_lock():PAIR_COUNTS[PAIR_INDICES[index]]+=n

def atomic(path,value):
    path=Path(path);temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with temp.open('w') as f:json.dump(value,f,sort_keys=True);f.flush();os.fsync(f.fileno())
    temp.replace(path)

def read(path):return json.loads(Path(path).read_text())
def key(value):return hashlib.sha256(canonical(value).encode()).hexdigest()
def enabled(source):return source.get('acquisitionPhysics',{}).get('nonCollinearity') is True

def selected(request):
    if request.get('kind') not in ('acquisition','reconstruction'):return False
    from miphys_attenuation_v66 import source_request
    source=source_request(request)
    return enabled(source)

def config(root,request):
    from miphys_attenuation_v66 import source_request,descriptor as attenuation_descriptor
    source=source_request(request);model=source.get('nonCollinearityModel')
    if not enabled(source) or not model or model.get('contract')!=CONTRACT:raise ValueError('Missing saved material non-collinearity model')
    code=Path(__file__).parent;lib=code/'miphys_noncollinearity_library_v75.json'
    if digest(lib)!=model.get('librarySha256'):raise ValueError('Non-collinearity library differs from the frozen acquisition; keep its original runtime/library')
    base=Path(request['cache']).resolve();manifest=read(base/'manifest.json');cfg=manifest['configuration']
    if request.get('response')!='geometric-density-v1':raise ValueError('Non-collinearity requires quantitative geometric probability coefficients')
    use_nc=request['kind']=='acquisition' or request.get('corrections',{}).get('nonCollinearity',False)
    use_ac=source.get('acquisitionPhysics',{}).get('attenuation',False) and (request['kind']=='acquisition' or request.get('corrections',{}).get('attenuation',False))
    mu=attenuation_descriptor(base,source) if use_ac else None
    mat=copy.deepcopy(model['materialMap']);mat.pop('path',None)
    cfgid=dict(contract=CONTRACT,baseManifestSha256=digest(base/'manifest.json'),
       angular=use_nc,attenuation=mu,materialMap=mat if use_nc else None,
       materials=[dict(label=m['label'],massFractions=material(m)['massFractions']) for m in model['materials']] if use_nc else None,librarySha256=model['librarySha256'],
       integration=model.get('integration',dict(radial=16,azimuth=32,path=4)),
       pairOrder='all-scanner-admitted-i-j-v75',preparation='native-masked-coefficients-v81',
       implementation={name:digest(code/name) for name in ('miphys_noncollinearity_v75.py','miphys_noncollinearity_physics_v75.py','miphys_noncollinearity_geometry_v75.py','miphys_noncollinearity_native_v75.py','miphys_noncollinearity_native_v75.cpp','miphys_siddon_part1.py','miphys_voxel_attenuation_v68.py','cached_effects.py','miphys_endpoint_psf_v92.py')})
    folder=base/'noncollinearity-v75'/'operators'/key(cfgid);folder.mkdir(parents=True,exist_ok=True)
    maps=base/'noncollinearity-v75'/'materials'/model['materialMap']['sha256'];maps.mkdir(parents=True,exist_ok=True)
    labels=maps/'labels.u16'
    with (maps/'prepare.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not labels.exists():
            incoming=Path(model['materialMap']['path']);tmp=maps/('labels.tmp-'+uuid.uuid4().hex)
            try:
                shutil.copyfile(incoming,tmp)
                if tmp.stat().st_size!=2*int(np.prod(cfg['grid'])) or digest(tmp)!=model['materialMap']['sha256']:raise ValueError('Material label checksum mismatch')
                tmp.replace(labels)
            finally:tmp.unlink(missing_ok=True)
        elif labels.stat().st_size!=2*int(np.prod(cfg['grid'])) or digest(labels)!=model['materialMap']['sha256']:raise ValueError('Invalid shared material map')
    scanner_path=folder/'scanner.json'
    # Pair admission belongs to the saved scanner/projector, not whichever
    # acquisition controls happen to be visible when a new run is submitted.
    if not scanner_path.exists():atomic(scanner_path,dict(scanner=source['experiment']['scanner'],acquisition=dict(coincidence=dict(acceptance=manifest['scannerAcceptance']))))
    from miphys_siddon_part1 import scanner
    c=scanner(scanner_path)
    with np.load(base/'detectors.npz',allow_pickle=False) as detectors:
        if not np.array_equal(c['centers'],detectors['centers_mm']):raise ValueError('Frozen scanner differs from selected projector')
    identity_path=base/'identity.json'
    if identity_path.exists() and read(identity_path).get('scannerSha256'):
        scanner_only={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in c.items()}
        if key(scanner_only)!=read(identity_path)['scannerSha256']:raise ValueError('Frozen scanner acceptance or geometry differs from selected projector')
    parts=[]
    if use_nc:
        for m in model['materials']:
            q=quadrature(m,cfgid['integration']['radial'],cfgid['integration']['azimuth'])
            definition=dict(baseManifestSha256=cfgid['baseManifestSha256'],quadrature=q,
              attenuation=mu,pathOrder=cfgid['integration']['path'],implementation=cfgid['implementation'],pairOrder=cfgid['pairOrder'],materialSupport=dict(map=mat,label=int(m['label']),selection='exact-native-label-v81'))
            parts.append(dict(label=m['label'],key=key(definition),definition=definition))
    else:
        definition=dict(baseManifestSha256=cfgid['baseManifestSha256'],collinear=True,attenuation=mu,implementation=cfgid['implementation'],pairOrder=cfgid['pairOrder'])
        parts=[dict(label=None,key=key(definition),definition=definition)]
    planes=sum(cfg['grid'])+3+len(c['boreNormals'])
    peak=512*1024**2+192*max(262144,2*planes*cfgid['integration']['path']*cfgid['integration']['azimuth'])+24*int(np.prod(cfg['grid']))
    if mu and mu.get('voxelMap'):
        from miphys_noncollinearity_native_v75 import hierarchy_bytes
        peak+=hierarchy_bytes(mu['voxelMap']['dims'])
    cap=max(1,int((request.get('memoryGbPerNode',128)-2)*1024**3//peak))
    return dict(root=str(root),base=str(base),folder=str(folder),identity=cfgid,source=source,
        scanner=str(scanner_path),labels=str(labels),parts=parts,chunks=manifest['chunks'],nodes=request.get('nodes',1),workers=min(request['workers'],cap),workersRequested=request['workers'],estimatedWorkerBytes=peak)

def transmission(context):
    d=context['identity']['attenuation']
    if d is None:return None
    if d.get('voxelMap'):
        from miphys_noncollinearity_native_v75 import cached_voxel_transmission
        return cached_voxel_transmission(str(context['base']),canonical(d['voxelMap']),os.environ.get('MIPHYS_ANGULAR_NATIVE',''))
    from cached_effects import transmission as tr
    return lambda a,b:tr(a,b,d['shapes'])

def checked_receipt(folder):
    p=folder/'complete.json'
    if not p.exists():return None
    d=read(p)
    for name,record in d['files'].items():
        f=folder/name
        if not f.is_file() or f.stat().st_size!=record['bytes']:raise ValueError('Incomplete/corrupt response component '+str(folder))
    return d

def component(context,part,index,c,cfg,attenuation):
    from miphys_noncollinearity_geometry_v75 import accepted_partners,pair_response,cached_material_support
    from miphys_siddon_part1 import pair_coefficients
    support=None
    scope=part['definition'].get('materialSupport')
    if scope:
        if scope['label']!=part['label'] or scope['map']!=context['identity']['materialMap']:raise ValueError('Material support identity mismatch')
        support=cached_material_support(context['labels'],scope['map']['sha256'],part['label'],tuple(cfg['grid']),tuple(cfg['fovMm']),tuple(cfg['centerMm']))
    chunk=context['chunks'][index];folder=Path(context['base'])/'noncollinearity-v75'/'components'/part['key']/chunk['folder']
    count_progress(index,'activeMaterial',int(part.get('label') or 0)+1,replace=True)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'build.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipt=checked_receipt(folder)
        if receipt:
            count_pairs(index,receipt['pairs']);count_progress(index,'rowsCommitted',receipt['pairs']);count_progress(index,'componentsCompleted')
            count_progress(index,'activeMaterial',0,replace=True);return folder,receipt
        atomic(folder/'definition.json',part['definition'])
        # A detector-sized fragment is durable, so a retry resumes inside a chunk.
        fragments=[]
        start=int(chunk.get('start',int(Path(chunk['folder']).name.split('-')[0])))
        end=int(chunk.get('end',int(Path(chunk['folder']).name.split('-')[1])))
        for i in range(start,end):
            js=accepted_partners(c,cfg,i)
            # Small pair groups also bound restart cost and temporary memory.
            for first in range(0,len(js),512):
                tag='%06d-%06d'%(i,first);frag=folder/tag;frag.mkdir(exist_ok=True)
                d=checked_receipt(frag)
                if d is None:
                    rows=js[first:first+512];ptr=[0];vv=[];pp=[]
                    for j in rows:
                        if part['definition'].get('collinear'):
                            _,_,v,_,p=pair_coefficients(c,cfg,i,np.array([j]),attenuation)
                        else:
                            args=(c,cfg,i,int(j),part['definition']['quadrature'],attenuation,part['definition']['pathOrder'])
                            v,p=pair_response(*args,support=support) if support is not None else pair_response(*args)
                        vv.append(v);pp.append(p);ptr.append(ptr[-1]+len(v));count_pairs(index,1)
                    arrays={'pairs.bin':np.column_stack((np.full(len(rows),i),rows)).astype('<u4'),
                        'indptr.bin':np.array(ptr,dtype='<u8'),'voxel.bin':np.concatenate(vv).astype('<u4'),
                        'geometric_probability.bin':np.concatenate(pp).astype('<f8')}
                    records={}
                    for name,a in arrays.items():
                        temp=frag/(name+'.tmp');a.tofile(temp);temp.replace(frag/name)
                        records[name]=dict(bytes=a.nbytes,sha256=digest(frag/name))
                    d=dict(pairs=len(rows),entries=ptr[-1],files=records);atomic(frag/'complete.json',d)
                    count_progress(index,'fragmentsBuilt')
                else:
                    count_pairs(index,d['pairs']);count_progress(index,'fragmentsReused')
                count_progress(index,'rowsCommitted',d['pairs'])
                fragments.append((frag,d))
                atomic(folder/'progress.json',dict(detector=i,start=start,end=end,pairWithinDetector=min(first+512,len(js)),pairsForDetector=len(js),materialLabel=part.get('label'),fragmentsCommitted=len(fragments),updatedAt=time.time()))
        names=('pairs.bin','indptr.bin','voxel.bin','geometric_probability.bin');streams={name:(folder/(name+'.tmp')).open('wb') for name in names}
        pairs=nnz=0
        try:
            np.array([0],dtype='<u8').tofile(streams['indptr.bin'])
            for frag,d in fragments:
                for name in names:
                    if name=='indptr.bin':(np.fromfile(frag/name,dtype='<u8')[1:]+nnz).tofile(streams[name])
                    else:
                        with (frag/name).open('rb') as source:shutil.copyfileobj(source,streams[name],1048576)
                pairs+=d['pairs'];nnz+=d['entries']
        finally:
            for f in streams.values():f.flush();os.fsync(f.fileno());f.close()
        files={}
        for name in names:
            temp=folder/(name+'.tmp');temp.replace(folder/name);files[name]=dict(bytes=(folder/name).stat().st_size,sha256=digest(folder/name))
        d=dict(pairs=pairs,entries=nnz,files=files);atomic(folder/'complete.json',d)
        # Only committed internal fragments are removed; the component survives run deletion.
        for frag,_ in fragments:shutil.rmtree(frag)
        count_progress(index,'componentsCompleted');count_progress(index,'activeMaterial',0,replace=True)
        return folder,d

def build_chunk(context,index):
    from miphys_siddon_part1 import scanner
    os.environ['MIPHYS_ANGULAR_NATIVE']=context['nativeLibrary']
    base=Path(context['base']);cfg=read(base/'manifest.json')['configuration'];c=scanner(context['scanner'])
    chunk=context['chunks'][index];folder=Path(context['folder'])/chunk['folder'];folder.mkdir(parents=True,exist_ok=True)
    with (folder/'assemble.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipt=checked_receipt(folder)
        if receipt:count_progress(index,'chunksReused');return receipt
        tr=transmission(context);parts=[component(context,p,index,c,cfg,tr) for p in context['parts']]
        count_progress(index,'assembling',1,replace=True)
        ref,first=parts[0];rows=first['pairs'];labels=np.memmap(context['labels'],dtype='<u2',mode='r')
        arrays=[]
        for (path,info),p in zip(parts,context['parts']):
            if info['pairs']!=rows or info['files']['pairs.bin']['sha256']!=first['files']['pairs.bin']['sha256']:raise ValueError('Angular component pair order mismatch')
            def mapped(name,dtype,n):return np.memmap(path/name,dtype=dtype,mode='r',shape=(n,)) if n else np.empty(0,dtype=dtype)
            arrays.append((mapped('indptr.bin','<u8',rows+1),mapped('voxel.bin','<u4',info['entries']),mapped('geometric_probability.bin','<f8',info['entries']),p['label']))
        ptr=[0];pv=(folder/'voxel.bin.tmp').open('wb');pp=(folder/'geometric_probability.bin.tmp').open('wb')
        try:
            for row in range(rows):
                vv=[];ww=[]
                for ix,v,w,label in arrays:
                    lo,hi=int(ix[row]),int(ix[row+1]);voxel=v[lo:hi];prob=w[lo:hi]
                    take=np.ones(len(voxel),dtype=bool) if label is None else labels[voxel]==label
                    vv.append(voxel[take]);ww.append(prob[take])
                voxel=np.concatenate(vv);prob=np.concatenate(ww);order=np.argsort(voxel,kind='stable')
                voxel=voxel[order];prob=prob[order]
                if len(voxel)>1 and np.any(voxel[1:]==voxel[:-1]):raise ValueError('Duplicated material assignment')
                voxel.astype('<u4').tofile(pv);prob.astype('<f8').tofile(pp);ptr.append(ptr[-1]+len(voxel))
        finally:
            for f in (pv,pp):f.flush();os.fsync(f.fileno());f.close()
        np.array(ptr,dtype='<u8').tofile(folder/'indptr.bin.tmp')
        if not (folder/'pairs.bin').exists():(folder/'pairs.bin').symlink_to(ref/'pairs.bin')
        for name in ('indptr.bin','voxel.bin','geometric_probability.bin'):(folder/(name+'.tmp')).replace(folder/name)
        files={name:dict(bytes=(folder/name).stat().st_size,sha256=digest(folder/name)) for name in ('pairs.bin','indptr.bin','voxel.bin','geometric_probability.bin')}
        receipt=dict(folder=chunk['folder'],start=chunk.get('start'),end=chunk.get('end'),pairs=rows,entries=ptr[-1],files=files)
        atomic(folder/'complete.json',receipt);count_progress(index,'assembling',0,replace=True);return receipt

def rank_main(path,rank=None):
    context=read(path);rank=int(os.environ.get('SLURM_PROCID','0')) if rank is None else rank
    nodes=context['nodes'];indices=list(range(rank,len(context['chunks']),nodes));workers=min(context['workers'],len(indices))
    status=Path(context['attempt'])/('rank-%d.json'%rank)
    report=dict(rank=rank,nodes=nodes,host=socket.gethostname(),workers=workers,done=0,total=len(indices),state='running')
    atomic(status,report)
    try:
        if workers:
            ctx=mp.get_context('spawn');counts=ctx.Array('q',len(indices));progress=ctx.Array('q',len(indices)*len(PROGRESS_FIELDS))
            with cf.ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=initialize_counts,initargs=(counts,indices,progress)) as pool:
                pending={pool.submit(build_chunk,context,i):i for i in indices}
                while pending:
                    ready,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
                    for f in ready:f.result();pending.pop(f);report['done']+=1
                    with counts.get_lock():report['pairsPreparedOrReused']=sum(counts[:])
                    report.update(progress_snapshot(progress))
                    atomic(status,{**report,'updatedAt':time.time()})
        atomic(status,{**report,'state':'complete','updatedAt':time.time()})
    except BaseException as exc:
        atomic(status,{**report,'state':'failed','error':str(exc),'updatedAt':time.time()});raise

def prepare(root,request):
    if not selected(request):return request
    started=time.monotonic();root=Path(root);context=config(root,request)
    folder=Path(context['folder']);manifest_path=folder/'manifest.json'
    # Serialize publication of the same scientific operator, not unrelated jobs.
    reused=manifest_path.exists()
    with (folder/'operator.lock').open('a+b') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                atomic(root/'progress.json',dict(stage='Waiting for shared angular-response preparation',updatedAt=time.time()));time.sleep(5)
        if not manifest_path.exists():
            from miphys_noncollinearity_native_v75 import prepare as prepare_native
            atomic(root/'progress.json',dict(stage='Preparing angular integration runtime',updatedAt=time.time()))
            context['nativeLibrary']=prepare_native(context['base'])
            attempt=root/('angular-preparation-'+uuid.uuid4().hex);attempt.mkdir();context['attempt']=str(attempt)
            atomic(attempt/'context.json',context);nodes=context['nodes']
            if nodes>1:
                if not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_JOB_NUM_NODES','0'))!=nodes:raise ValueError('Angular preparation needs the requested Slurm allocation')
            command=native_runtime.rank_command(Path(__file__).resolve(),['--rank',str(attempt/'context.json')],nodes,context['workers'],distributed=nodes>1)
            started=time.monotonic();process=subprocess.Popen(command,start_new_session=True,env=native_runtime.child_environment())
            try:
                while True:
                    reports=[read(attempt/('rank-%d.json'%r)) for r in range(nodes) if (attempt/('rank-%d.json'%r)).exists()]
                    error=next((r for r in reports if r['state']=='failed'),None)
                    if error:raise RuntimeError(error['error'])
                    totals={k:sum(r.get(k,0) for r in reports) for k in ('fragmentsBuilt','fragmentsReused','rowsCommitted','componentsCompleted','assembling','chunksReused','pairsPreparedOrReused')}
                    materials={}
                    for report in reports:
                        for label,n in report.get('activeMaterialWorkers',{}).items():materials[label]=materials.get(label,0)+n
                    stage=('Material angular response · '+format(totals['pairsPreparedOrReused'],',')+' rows evaluated/reused · '+format(totals['fragmentsBuilt'],',')+' fragments saved + '+format(totals['fragmentsReused'],',')+' reused')
                    if materials:stage+=' · material labels '+','.join(sorted(materials,key=int))
                    if totals['assembling']:stage+=' · assembling '+str(totals['assembling'])+' chunks'
                    atomic(root/'progress.json',dict(stage=stage,chunksDone=sum(r['done'] for r in reports),chunksTotal=len(context['chunks']),nodes=nodes,nodesReported=len(reports),actualWorkers=sum(r['workers'] for r in reports),activeMaterialWorkers=materials,updatedAt=time.time(),elapsedSec=time.monotonic()-started,cache=str(folder),**totals))
                    code=process.poll()
                    if code is not None:
                        if code:raise RuntimeError('Angular-response preparation failed (exit '+str(code)+')')
                        break
                    time.sleep(5)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            for r in range(nodes):
                report=read(attempt/('rank-%d.json'%r))
                if report['state']!='complete' or report['done']!=report['total']:raise RuntimeError('Incomplete angular preparation rank')
            manifest=read(Path(context['base'])/'manifest.json');manifest['chunks']=[checked_receipt(folder/c['folder']) for c in context['chunks']]
            if any(c is None for c in manifest['chunks']):raise ValueError('Incomplete angular operator')
            manifest.update(contract='miphys-photon-response-v75',units='dimensionless probability',matrix='P[p,v]=selected material photon response per annihilation in voxel',solidAngleIncluded=True)
            manifest['key']=key(context['identity']);manifest['nonCollinearityOperator']=context['identity'];manifest['status']='complete'
            manifest['geometricResponse']={**manifest['geometricResponse'],'contract':'miphys-angular-geometric-probability-v75','angularEnabled':context['identity']['angular'],'attenuationIncluded':context['identity']['attenuation'] is not None,'pairOrder':context['identity']['pairOrder']}
            model=manifest['geometricResponse'];model.pop('lengthMeaning',None)
            model['formula']='Voxel integral of two-detector solid-angle factors and material angular density' if context['identity']['angular'] else 'Original collinear coefficients with expanded detector-pair rows'
            model['angularIntegration']=context['identity']['integration'] if context['identity']['angular'] else None
            model['limitations']=['Bound-electron independent-atom approximation; no chemical bonding, conduction electrons, positronium or in-flight annihilation','Finite angular quadrature requires convergence testing',('Calibrated zero-mean detector-local response; no material-derived interaction/readout or mean DOI model' if manifest['configuration'].get('endpointPsf') else 'Crystal-center depth; no depth-of-interaction integration'),'Energy dependence of attenuation across Doppler-broadened photon energies is not modeled; uses existing mu511 map','Detector efficiency, scatter, randoms, energy/timing acceptance and dead time remain separate']
            model['rangeLocation']='Range is applied separately before this photon operator'
            manifest['integrationRuntime']=read(Path(context['nativeLibrary']).parent/'complete.json')
            for field in ('pairs','entries'):
                if field in manifest:manifest[field]=sum(c[field] for c in manifest['chunks'])
            for field in ('totalPairs','totalEntries'):
                if field in manifest:manifest[field]=sum(c['pairs' if field=='totalPairs' else 'entries'] for c in manifest['chunks'])
            if not (folder/'detectors.npz').exists():(folder/'detectors.npz').symlink_to(Path(context['base'])/'detectors.npz')
            atomic(manifest_path,manifest)
        if read(manifest_path)['nonCollinearityOperator']!=context['identity']:raise ValueError('Angular response cache identity mismatch')
    request=copy.deepcopy(request);request['resolvedPhotonOperator']=dict(path=str(folder),manifestSha256=digest(manifest_path))
    atomic(root/'request.json',request)
    atomic(root/'noncollinearity-operator.json',dict(contract=CONTRACT,enabled=context['identity']['angular'],attenuation=context['identity']['attenuation'] is not None,
        path=str(folder),identity=context['identity'],cacheReused=reused,preparationSeconds=time.monotonic()-started,scope='Bound-electron independent-atom angular response; not yet independently validated against material measurements.',
        scaling='Physical source density; no image/count renormalization',pairOrder=context['identity']['pairOrder']))
    return request

def resolve(request,selection=None):
    from miphys_cached_projector import CachedProjector
    d=request.get('resolvedPhotonOperator')
    if not d:raise ValueError('Prepare the material angular-response operator before projection/reconstruction')
    path=Path(d['path'])
    if digest(path/'manifest.json')!=d['manifestSha256']:raise ValueError('Saved angular response manifest changed')
    return CachedProjector(path,**(selection or request['selection']),response=request['response'])

if __name__=='__main__':
    if native_runtime.launch_check(): raise SystemExit(0)
    if len(sys.argv)!=3 or sys.argv[1]!='--rank':raise SystemExit('Expected --rank CONTEXT_JSON')
    rank_main(sys.argv[2])
