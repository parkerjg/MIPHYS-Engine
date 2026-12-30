"""Independent, fixed-history Geant4 coincidence ingestion into V301 measured blocks.

No scaling to a native measurement. The parent provides a frozen operator,
activity definition and a comparison expectation, not a calibration fit.
v346b retains unit-history, classified prompt and signed TOF measurements.
"""
import concurrent.futures as cf
import copy, hashlib, json, math, sqlite3, time, zipfile
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
from miphys_count_statistics_v96 import validate as native_exposure, receipt
from cached_mc_compare import atomic, read_json_member, detector_lookup

CONTRACT = 'miphys-mc-absolute-v346'
CLASSES = ('true','scatter','random','other','mixed','same-photon','unknown')
SELECTIONS = ('matched','prompts','true','scatter','random')
RELEASE = '346b'


def positive(v, name):
    if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
        raise ValueError('Missing or invalid '+name)
    return float(v)


AC3 = 'miphys-ac3-timed-v1'
STATIONARY = 'miphys-stationary-source-clock-v346b'


def verify_clock(c, summary, document, export, model, unit, rate, activity, yield_, n):
    def require(field, actual, expected, ok=None):
        if not (actual == expected if ok is None else ok):
            raise ValueError(f'HM9g source clock receipt mismatch for {field}: got {actual!r}, expected {expected!r}')

    other = summary.get('sourceClockV346b')
    if c is None and other is None:
        return None
    if not isinstance(c, dict) or not isinstance(other, dict):
        raise ValueError('HM9g source clock receipt missing or invalid in export or summary')
    for key in sorted(c.keys() | other.keys()):
        require('summary.' + key, other.get(key), c.get(key),
                key in c and key in other and other[key] == c[key] and
                isinstance(other[key], bool) == isinstance(c[key], bool))
    kind = c.get('contract')
    require('contract', kind, (STATIONARY, AC3), kind in (STATIONARY, AC3))
    require('isotope', c.get('isotope'), model['isotope'])
    require('historyUnit', c.get('historyUnit'), unit)
    require('positronYield', positive(c.get('positronYield'), 'positronYield'), yield_)
    for key, expected in [('historyRateHz', rate), ('scanStartActivityBq', activity)]:
        actual = positive(c.get(key), key)
        require(key, actual, expected, math.isclose(actual, expected, rel_tol=2e-6))
    ns = positive(summary.get('sourceDurationNs'), 'sourceDurationNs')
    if kind == STATIONARY:
        return kind

    # Mirror the exporter. AC3 samples times conditional on the fixed history count.
    require('model', c.get('model'), 'AC3 exponential decay')
    require('sampling', c.get('sampling'), 'conditional fixed count')
    half = positive(c.get('halfLifeSeconds'), 'halfLifeSeconds')
    require('halfLifeSeconds', half, model['nuclearData']['halfLifeSeconds'])
    seconds = positive(c.get('durationSeconds'), 'durationSeconds')
    require('durationSeconds', seconds, model['settings']['durationSeconds'])
    require('sourceDurationNs', ns, seconds*1e9, math.isclose(ns, seconds*1e9, rel_tol=1e-12, abs_tol=.01))
    plan = document.get('miphysScannerAcquisition') or {}
    require('scanner plan', (plan.get('armed'), plan.get('stopBy')), (True, 'time'))
    require('durationSec', positive(plan.get('durationSec'), 'durationSec'), seconds)
    target = (plan.get('internalMonteCarlo') or {}).get('target')
    if target is None:
        target = plan.get('integratedPhysicalDecays')
    parents = c.get('plannedParentDecays')
    for key in ('plannedParentDecays', 'histories', 'partitionJobs'):
        require(key, c.get(key), 'positive integer', type(c.get(key)) is int and c[key] > 0)
    require('plannedParentDecays', parents, math.floor(positive(target, 'scanner target') + .5))
    lam = math.log(2)/half
    expected = math.floor(c['scanStartActivityBq'] * (-math.expm1(-lam*seconds)) / lam + .5)
    require('integrated decays', parents, expected, abs(parents-expected) <= max(1, expected*2e-6))
    require('histories', c['histories'], n)
    require('executed histories', n, parents if unit == 'parent radioactive decay' else math.floor(parents*yield_ + .5))
    hpc = export.get('hpc')
    jobs = hpc.get('jobCount') if hpc is not None else 1
    require('partitionJobs', c['partitionJobs'], jobs)
    require('partitionJobs', jobs, 'at most histories', jobs <= n)
    return kind


def history_exposure(model, export, run, summary, document):
    native_k = native_exposure(model)
    effects = export.get('geant4Effects') or {}
    if effects.get('contract') != 'miphys-geant4-effects-v145' or export.get('referenceBenchmark'):
        raise ValueError('Explicit ordinary Geant4 effect receipt required for physical import')
    if export.get('phaseSpaceReplayV347'):raise ValueError('Controlled phase-space replay is a separate diagnostic reference, not an ordinary absolute acquisition.')
    if export.get('pssource',{}).get('enabled') or export.get('optical',{}).get('enabled') or export.get('intrinsicBackground',{}).get('enabled'):
        raise ValueError('Absolute MC requires ordinary annihilation (no PsSource, optical or intrinsic background)')
    unit = effects.get('historyUnit')
    if unit not in ('parent radioactive decay','emitted photon pair') or run.get('reference_history_unit') != unit or run.get('reference_contract') != effects['contract']:
        raise ValueError('Missing or inconsistent executed history unit')
    fingerprint = export.get('experimentFingerprint')
    if not fingerprint or run.get('experiment_fingerprint') != fingerprint or run.get('experiment_id') != document.get('id'):
        raise ValueError('Run receipt does not match exported experiment')
    n = run.get('events_requested')
    if type(n) is not int or not 0 < n <= 10**12 or export.get('acquisition',{}).get('executionEvents') != n or summary.get('eventsRequested') != n or summary.get('eventIdOffset') != 0 or summary.get('eventIdEnd') != n:
        raise ValueError('Missing, partial or inconsistent history range')
    if summary.get('geant4Effects') != effects or summary.get('timestampOrigin') != 'experiment-start':
        raise ValueError('Listmode effect/clock receipt mismatch')
    source = model['source']; activity = positive(source.get('fullSourceActivityBq'),'scan-start activity')
    if not math.isclose(activity, positive(source.get('rasterActivityBq'),'raster activity'),rel_tol=2e-6,abs_tol=1e-5):
        raise ValueError('Complete emitting activity must lie inside the native grid')
    sources=export.get('sources') or []
    if not sources or any(x.get('radionuclide',{}).get('id')!=model['isotope'] or not isinstance(x.get('weightBq'),(int,float)) or not math.isfinite(x['weightBq']) or x['weightBq']<0 for x in sources) or not math.isclose(sum(x['weightBq'] for x in sources),activity,rel_tol=2e-6,abs_tol=1e-5):
        raise ValueError('Exported single-isotope source activity does not match the quantitative reference')
    if document.get('source',{}).get('radionuclide',{}).get('id')!=model['isotope']:
        raise ValueError('Source isotope mismatch')
    yield_ = positive(model['nuclearData']['positronYield'],'positron yield')
    if yield_>1:raise ValueError('Unsupported positron yield')
    # Fixed histories determine an equivalent integrated exposure independently of
    # detector counts. The reducer's constant-activity synthetic clock is NOT a
    # decay-integrated wall-clock exposure and is not used for calibration.
    parent_equivalent = n if unit=='parent radioactive decay' else n/yield_
    pair_equivalent = n*yield_ if unit=='parent radioactive decay' else n
    k=pair_equivalent/activity
    lam=math.log(2)/positive(model['nuclearData']['halfLifeSeconds'],'half-life')
    fraction=parent_equivalent*lam/activity
    if not 0<fraction<1 and not export.get('sourceClockV346b'):raise ValueError('Histories exceed finite integrated decays for the specified scan-start activity; no finite equivalent duration')
    duration=-math.log1p(-fraction)/lam if 0<fraction<1 else None
    clock=summary.get('sourceDurationNs')
    if type(clock) not in (int,float) or not math.isfinite(clock) or clock<0:raise ValueError('Missing listmode source-clock evidence')
    clock_receipt=export.get('sourceClockV346b')
    expected_rate=activity*(1 if unit=='parent radioactive decay' else yield_)
    kind=verify_clock(clock_receipt,summary,document,export,model,unit,expected_rate,activity,yield_,n)
    timed=kind==AC3
    i1=-math.expm1(-lam*model['settings']['durationSeconds'])/lam
    i2=-math.expm1(-2*lam*model['settings']['durationSeconds'])/(2*lam)
    return dict(contract=CONTRACT,release=RELEASE,historyUnit=unit,simulatedHistories=n,
        sourceClockVerified=kind is not None,timedClockVerified=timed,
        stationaryClockVerified=kind==STATIONARY,stationaryHistoryRateHz=None if timed else expected_rate,
        timedDurationSeconds=clock/1e9 if timed else None,
        clockReceipt=clock_receipt,nativeIntegratedToStationaryRandomFactor=1.0 if timed else i1/i2,
        realizedStationaryPairExposureSeconds=clock/1e9*yield_ if kind==STATIONARY else None,
        parentDecays=n if unit=='parent radioactive decay' else None,
        emittedPairs=n if unit=='emitted photon pair' else None,
        expectedEmittedPairs=pair_equivalent,exposureEquivalentParentDecays=parent_equivalent,
        scanStartActivityBq=activity,activityReferenceTime='scan-start',isotope=model['isotope'],
        positronYield=yield_,halfLifeSeconds=model['nuclearData']['halfLifeSeconds'],
        exposureSeconds=k,equivalentDecayIntegratedDurationSeconds=duration,
        syntheticClockSeconds=clock/1e9,nativeExposureSeconds=native_k,
        nativeDurationSeconds=model['settings']['durationSeconds'],
        exposureRatio=k/native_k,weights='unit histories only',
        exposureConvention='AC3 timed conditional histories; executed pair-equivalent exposure' if timed else 'fixed-history equivalent pair exposure; not a realized fixed-duration acquisition',
        sourceClockConvention=summary.get('timeNormalization'))


def _difference(a, b, path):
    """Report one differing field without dumping scene payloads into the log."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            child = path + '.' + key[:80].replace('\n', ' ').replace('\r', ' ')
            if key not in a or key not in b:
                return child + (' missing in registry' if key not in a else ' missing in archive')
            if a[key] != b[key]:
                return _difference(a[key], b[key], child)
    if isinstance(a, list) and isinstance(b, list):
        for i, (left, right) in enumerate(zip(a, b)):
            if left != right:
                return _difference(left, right, f'{path}[{i}]')
        return f'{path} length {len(a)} vs {len(b)}'
    return f'{path} (registry {type(a).__name__}, archive {type(b).__name__})'


def _hm_scene_view(native, mc):
    """PHP associative JSON round trips empty metadata objects as empty lists."""
    a, b = native.get('scene'), mc.get('scene')
    if not all(isinstance(x, dict) and x.get('contract') == 'miphys-scene-v1'
               and isinstance(x.get('objects'), list) for x in (a, b)):
        return native, []
    objects = list(a['objects'])
    restored = []
    for i, (x, y) in enumerate(zip(objects, b['objects'])):
        if (isinstance(x, dict) and isinstance(y, dict)
                and x.get('metadata') == [] and y.get('metadata') == {}):
            objects[i] = dict(x, metadata={})
            restored.append(f'scene.objects[{i}].metadata')
    return dict(native, scene=dict(a, objects=objects)), restored


def match_definition(native, mc, export):
    for key in ('scanner','source','scene','attenuation','environment','externalFiles'):
        if native.get(key)!=mc.get(key):raise ValueError('Frozen MC/native definition differs: '+_difference(native.get(key),mc.get(key),key))
    for key in ('coincidence','throughput'):
        if native.get('acquisition',{}).get(key)!=mc.get('acquisition',{}).get(key):raise ValueError('Frozen acquisition selection differs: '+key)
    if native.get('pipelineDefinition',{}).get('reconstructions')!=mc.get('pipelineDefinition',{}).get('reconstructions'):
        raise ValueError('Frozen reconstruction recipes differ')
    a=native.get('miphysMatchedExperiment');b=mc.get('miphysMatchedExperiment')
    if a or b:
        if not a or not b or a.get('pairId')!=b.get('pairId') or a.get('engine')!='native' or b.get('engine')!='geant4' or a.get('partnerExperimentId')!=mc.get('id') or b.get('partnerExperimentId')!=native.get('id'):
            raise ValueError('MC result is not the frozen partner of the native acquisition')
    # Do not infer readout or scatter equivalence from identical scene geometry.
    p=native.get('execution',{}).get('deterministic',{}).get('acquisitionPhysics',{})
    e=export.get('geant4Effects') or {}
    for k,g in [('positronRange','positronRange'),('nonCollinearity','nonCollinearity'),('attenuation','attenuation'),('scatter','objectScatter')]:
        if type(e.get(g)) is not bool or bool(p.get(k))!=e[g]:raise ValueError('Requested MC/native effect differs: '+k)
    if type(e.get('detectorTransport')) is not bool or bool(p.get('empiricalDetector') or p.get('energyEfficiency') or p.get('detectorPsf'))!=e['detectorTransport']:raise ValueError('Physical detector transport differs from frozen native effect family')


def checked_json(path):return json.loads(Path(path).read_text())


def selected_classes(selection,physics):
    if selection not in SELECTIONS:raise ValueError('Unknown MC event selection')
    if selection=='prompts':return list(CLASSES)
    if selection!='matched':return [selection]
    return ['true']+(['scatter'] if physics.get('scatter') else [])+(['random'] if physics.get('randoms') else [])


def timing_bin(row,first,second,edges):
    # Sorter dt_ps = timestamp(single_2)-timestamp(single_1). Native is t_i-t_j, i<j.
    dt=row.get('dt_ps')
    if type(dt) not in (int,float) or not math.isfinite(dt):raise ValueError('Missing/nonfinite measured coincidence timing')
    signed=-dt if first<second else dt
    return int(np.searchsorted(edges[1:-1],signed,side='right'))


def collect_part(task):
    prepared,part,detfile,destination,geometry,edges=task
    name=part['file']
    if Path(name).name!=name:raise ValueError('Invalid prepared part path')
    lookup,n=detector_lookup(detfile,geometry)
    db=sqlite3.connect(destination);db.execute('CREATE TABLE events (key INTEGER,t INTEGER,cl TEXT,n INTEGER,PRIMARY KEY(key,t,cl)) WITHOUT ROWID')
    classes={};same={};batch={};digest=hashlib.sha256();size=0;total=0
    def flush():
        db.executemany('INSERT INTO events VALUES(?,?,?,?) ON CONFLICT(key,t,cl) DO UPDATE SET n=n+excluded.n',((*k,v) for k,v in batch.items()));db.commit();batch.clear()
    try:
        with (Path(prepared)/name).open('rb') as f:
            for line in f:
                digest.update(line);size+=len(line)
                if not line.strip():continue
                row=json.loads(line);total+=1
                cl=str(row.get('classification','unknown'));cl=cl if cl in CLASSES else 'unknown';classes[cl]=classes.get(cl,0)+1
                singles=(row.get('single_1',{}),row.get('single_2',{}))
                if any(x.get(k,1)!=1 for x in (row,*singles) for k in ('weight','event_weight','history_weight')):raise ValueError('Non-unit MC weights require an explicit weighted-history contract; ordinary Geant4 exports use unit histories')
                indices=[]
                for x in singles:
                    key=str(x.get('detector_element_id',''))
                    if key not in lookup:raise ValueError('MC crystal ID not in frozen detector inventory: '+key)
                    indices.append(lookup[key])
                i,j=indices
                if i==j:same[cl]=same.get(cl,0)+1;continue
                t=timing_bin(row,i,j,edges) if edges is not None else -1
                a,b=sorted((i,j));key=(a*n+b,t,cl);batch[key]=batch.get(key,0)+1
                if len(batch)>=100000:flush()
        flush()
        if digest.hexdigest()!=part['sha256'] or size!=part['byteLength'] or total!=part['coincidences']:raise ValueError('Prepared coincidence part integrity mismatch: '+name)
    finally:db.close()
    return dict(path=destination,classes=classes,same=same,total=total)


def collect(root,s,meta,geometry,physics=None,timing=None):
    """Preserve sparse integer counts by detector pair, timing bin AND truth class."""
    from miphys_tof_v106 import edges as timing_edges
    included=selected_classes(s['mc']['selection'],physics or {})
    dbpath=root/'mc-pair-counts.sqlite';dbpath.unlink(missing_ok=True)
    db=sqlite3.connect(dbpath)
    db.execute("PRAGMA cache_size=-524288")
    db.execute('CREATE TABLE events (key INTEGER,t INTEGER,cl TEXT,n INTEGER,PRIMARY KEY(key,t,cl)) WITHOUT ROWID')
    db.execute('CREATE TABLE counts (key INTEGER PRIMARY KEY,n INTEGER NOT NULL,admitted INTEGER NOT NULL DEFAULT 0)')
    classes={};same={};parts=meta['parts'];names=[p['file'] for p in parts]
    if len(names)!=len(set(names)):raise ValueError('Duplicate prepared coincidence parts')
    with cf.ProcessPoolExecutor(max_workers=min(s['workers'],max(1,len(parts)))) as pool:
        tasks=[]
        for i,p in enumerate(parts):
            path=root/f'mc-events-{i}.sqlite';path.unlink(missing_ok=True)
            tasks.append((s['mc']['prepared'],p,str(Path(s['cache'])/'detectors.npz'),str(path),geometry,timing_edges(timing) if timing else None))
        for done,f in enumerate(cf.as_completed([pool.submit(collect_part,t) for t in tasks]),1):
            r=f.result()
            with sqlite3.connect(r['path']) as part:
                cur=part.execute('SELECT key,t,cl,n FROM events')
                while True:
                    batch=cur.fetchmany(100000)
                    if not batch:break
                    db.executemany('INSERT INTO events VALUES(?,?,?,?) ON CONFLICT(key,t,cl) DO UPDATE SET n=n+excluded.n',batch)
                db.commit()
            Path(r['path']).unlink()
            for dest,src in ((classes,r['classes']),(same,r['same'])):
                for k,v in src.items():dest[k]=dest.get(k,0)+v
            atomic(root/'progress.json',dict(stage='Absolute MC: verified integer event mapping',chunksDone=done,chunksTotal=len(parts),updatedAt=time.time()))
    query=','.join('?' for _ in included)
    db.execute(f'INSERT INTO counts(key,n) SELECT key,SUM(n) FROM events WHERE cl IN ({query}) GROUP BY key',included);db.commit()
    total=sum(classes.values());selected=sum(classes.get(k,0)-same.get(k,0) for k in included);same_selected=sum(same.get(k,0) for k in included)
    if total!=meta['coincidences'] or selected!=db.execute('SELECT COALESCE(SUM(n),0) FROM counts').fetchone()[0] or total-sum(same.values())!=db.execute('SELECT COALESCE(SUM(n),0) FROM events').fetchone()[0]:raise ValueError('Incomplete coincidence accounting')
    return db,dict(events=total,selected=selected,sameDetector=same_selected,unknownClassification=classes.get('unknown',0),sameDetectorByClass=same,includedClasses=included),classes


def support_intervals(op,ch,n,measured):
    """Map exact contiguous detector-key runs to half-open measured index ranges."""
    import io
    from miphys_compact_coordinates_v332 import unpack_unsigned,decode
    r=ch.get('compactRoutingV301')
    if r:
        raw=(Path(op.root)/ch['folder']/'coordinates.npz').read_bytes()
        if r['detectors']!=n or hashlib.sha256(raw).hexdigest()!=r['sha256']:
            raise ValueError('Compact measured-coordinate checksum or detector mismatch')
        with np.load(io.BytesIO(raw),allow_pickle=False) as packet:
            if set(packet.files)=={'runs332'}:
                v=unpack_unsigned(packet['runs332'])
                if len(v)%2 or np.any(v>=n*n) or np.any(v[2::2]==0):
                    raise ValueError('Invalid measured coordinate encoding')
                sizes=v[1::2]+np.uint64(1)
                ends=np.cumsum(v[::2]+sizes,dtype=np.uint64)
                starts=ends-sizes
                if np.any(ends>n*n) or int(sizes.sum())!=ch['pairs']:
                    raise ValueError('Invalid measured coordinate coverage')
            else:
                starts=decode(raw,ch['pairs'])
                ends=starts+np.uint64(1)
    else:
        from miphys_intrinsic_psf_v93 import pairs
        p=pairs(op,ch)
        starts=np.unique(p[:,0].astype(np.uint64)*n+p[:,1])
        ends=starts+np.uint64(1)
    if np.any(starts>=n*n) or np.any(starts//n>=starts%n) or np.any(starts//n!=(ends-1)//n):
        raise ValueError('Invalid measured detector pair')
    left=measured.searchsorted(starts)
    right=measured.searchsorted(ends)
    nonempty=left<right
    return left[nonempty],right[nonempty]

def mark_support(db,op,root,n,workers=1):
    """Read measured keys once. Union overlapping chunks via an integer difference array."""
    keys=np.fromiter((row[0] for row in db.execute('SELECT key FROM counts ORDER BY key')),dtype=np.uint64)
    delta=np.zeros(len(keys)+1,dtype=np.int64)
    width=max(1,min(int(workers),12))
    total=len(op.chunks)
    with cf.ThreadPoolExecutor(max_workers=width) as pool:
        for i in range(0,total,width):
            tasks=[pool.submit(support_intervals,op,ch,n,keys) for ch in op.chunks[i:i+width]]
            for task in tasks:
                left,right=task.result()
                # Disjoint nonempty runs within one sorted packet have unique starts and ends.
                delta[left]+=1
                delta[right]-=1
            atomic(root/'progress.json',dict(stage='HM11: measured coordinate union',chunksDone=i+len(tasks),chunksTotal=total,updatedAt=time.time()))
    np.cumsum(delta,out=delta)
    if delta[-1] or np.any(delta<0):raise ValueError('Invalid measured union')
    atomic(root/'progress.json',dict(stage='HM11: recording measured coordinate membership'))
    db.executemany('UPDATE counts SET admitted=1 WHERE key=?',((int(k),) for k in keys[delta[:-1]>0]))
    db.commit()


def write_blocks(root,db,reference,op,cal,timing=None,comparison_aligned=True,workers=1):
    import miphys_intrinsic_psf_v93 as psf
    ref=psf.inventory(reference/'detector-readout')
    response=psf.Response.load(op.root,ref['model']);n=len(response.ids)
    mark_support(db,op,root,n,workers)
    # The incident/routing union is not the full measurement domain. Additive
    # scatter/randoms and migration may have nonzero counts outside that union.
    # Retain all bins represented by frozen measured face blocks, report both losses.
    db.execute('ALTER TABLE counts ADD COLUMN geometry_admitted INTEGER NOT NULL DEFAULT 0')
    db.execute('UPDATE counts SET geometry_admitted=admitted,admitted=0')
    db.execute('CREATE TABLE routed (a INTEGER,b INTEGER,i INTEGER,j INTEGER,key INTEGER,n INTEGER,PRIMARY KEY(a,b,i,j)) WITHOUT ROWID')
    topology=np.zeros((len(response.groups),)*2,dtype=bool)
    for item in ref['blocks']:topology[tuple(item['faces'])]=True
    atomic(root/'progress.json',dict(stage='HM11: routing measured counts to detector faces'))
    cur=db.execute('SELECT key,n FROM counts')
    while True:
        batch=cur.fetchmany(100000)
        if not batch:break
        x=np.asarray(batch,dtype=np.int64);p=np.column_stack((x[:,0]//n,x[:,0]%n));g=response.group[p];keep=topology[g[:,0],g[:,1]]
        if not np.any(keep):continue
        a,b,i,j=response.split(p[keep]);z=x[keep]
        db.executemany('INSERT INTO routed VALUES(?,?,?,?,?,?)',((int(v),int(w),int(y),int(t),int(k),int(c)) for v,w,y,t,(k,c) in zip(a,b,i,j,z)))
    atomic(root/'progress.json',dict(stage='HM11: checking readout coverage'))
    db.execute('UPDATE counts SET admitted=1 WHERE key IN (SELECT key FROM routed)');db.commit()
    measured=root/'mc-measured-v346';rate=root/'detector-readout';measured.mkdir(exist_ok=True);rate.mkdir(exist_ok=True)
    expected_report=checked_json(reference/'count-statistics.json');expected=reference/expected_report['expectedDirectory']
    if expected_report.get('model') is None or expected_report['model']['exposureSeconds']!=cal['nativeExposureSeconds'] or not expected_report.get('readout'):
        raise ValueError('Native reference has no matched physical expected readout')
    expected_meta=psf.inventory(expected,ref['model']);expected_by_file={item['file']:item for item in expected_meta['blocks']}
    out_int=copy.deepcopy(ref);out_rate=copy.deepcopy(ref);out_int['blocks']=[];out_rate['blocks']=[];files=[];retained=0;native_total=0.;l1=0.;face=[]
    nbin=timing['settings']['binCount']+2 if timing else 0
    bins=np.zeros(nbin,dtype=np.int64);timing_dir=root/'mc-tof-v346b'
    if timing:
        from miphys_tof_v106 import edges
        timing_dir.mkdir(exist_ok=True)
        for t in range(nbin):(timing_dir/('%03d'%t)).mkdir(exist_ok=True)
        import shutil
        needed=sum(int(np.prod(v['shape']))*8 for v in ref['blocks'])*(nbin+2)
        if shutil.disk_usage(root).free<needed*1.05:raise ValueError('Insufficient disk for independent integer timing planes; need approximately %.1f GiB'%(needed/2**30))
        native_tof=checked_json(reference/'tof-report.json')
        if native_tof.get('model')!=timing or len(native_tof.get('bins',[]))!=nbin:raise ValueError('Missing matched native TOF evidence')
    has_events=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone() is not None
    included=cal.get('includedClasses',[])
    native_random=None;native_decay_total=0.
    if not cal.get('timedClockVerified') and comparison_aligned and cal.get('nativeRandoms') and 'random' in included:
        if cal.get('digitizerV347',{}).get('rateEffects'):
            from miphys_rate_effects_v105 import background
        else:
            from miphys_randoms_v104 import background
        native_random,_=background(reference,ref['model'])
    for index,item in enumerate(ref['blocks']):
        a,b=item['faces'];name=item['file'];shape=(len(response.groups[a]),len(response.groups[b]))
        if list(shape)!=item['shape']:raise ValueError('Reference readout shape mismatch')
        y=np.zeros(shape,dtype='<i8')
        for i,j,c in db.execute('SELECT i,j,n FROM routed WHERE a=? AND b=?',(a,b)):y[i,j]=c
        r=y/cal['exposureSeconds'];native_item=expected_by_file.pop(name);target=expected/name
        if arrays.size(target)!=native_item['bytes'] or arrays.digest(target)!=native_item['sha256']:raise ValueError('Native expected block checksum mismatch')
        e=arrays.load(target,allow_pickle=False)
        if e.shape!=shape or np.any(e<0) or not np.isfinite(e).all():raise ValueError('Invalid native expected counts')
        e_rate=e/cal['nativeExposureSeconds'];decay_sum=float(e_rate.sum());native_decay_total+=decay_sum
        if native_random:e_rate=e_rate+(cal['nativeIntegratedToStationaryRandomFactor']-1)*native_random(a,b)
        ref_sum=float(e_rate.sum());raw=int(y.sum());retained+=raw;native_total+=ref_sum;l1+=float(np.abs(r-e_rate).sum())
        face.append(dict(faces=[a,b],measuredCounts=raw,mcRate=float(r.sum()),nativeExpectedRate=ref_sum,nativeDecayIntegratedExpectedRate=decay_sum))
        for path,data,out in ((measured,y,out_int),(rate,r,out_rate)):
            dest=path/name;arrays.save(dest,data);arrays.commit();f=receipt(root,dest);files.append(f);out['blocks'].append(dict(faces=[a,b],file=name,shape=list(shape),bytes=f['bytes'],sha256=f['sha256']))
        if timing:
            if not has_events or not included:raise ValueError('Missing timing event inventory')
            marginal=np.zeros(shape,dtype='<i8');params=','.join('?' for _ in included)
            for t in range(nbin):
                plane=np.zeros(shape,dtype='<i8')
                for i,j,c in db.execute(f'SELECT r.i,r.j,SUM(e.n) FROM routed r JOIN events e ON r.key=e.key WHERE r.a=? AND r.b=? AND e.t=? AND e.cl IN ({params}) GROUP BY r.i,r.j',(a,b,t,*included)):plane[i,j]=c
                marginal+=plane;bins[t]+=plane.sum(dtype=np.int64);dest=timing_dir/('%03d'%t)/name;arrays.save(dest,plane);arrays.commit();files.append(receipt(root,dest))
            if not np.array_equal(marginal,y):raise ValueError('Measured TOF bins do not conserve the exact non-TOF marginal')
        if index%16==0:atomic(root/'progress.json',dict(stage='Absolute MC: measured and calibrated readout blocks',chunksDone=index+1,chunksTotal=len(ref['blocks']),updatedAt=time.time()))
    if expected_by_file or retained!=db.execute('SELECT COALESCE(SUM(n),0) FROM routed').fetchone()[0]:raise ValueError('Measured readout coverage differs from frozen reference')
    for path,out,total,units in ((measured,out_int,retained,'integer measured coincidences'),(rate,out_rate,retained/cal['exposureSeconds'],'counts / equivalent pair exposureSeconds')):
        out.update(inputSum=total,outputSum=total,units=units,measurementOrigin='independent Geant4; no detector response applied to data')
        atomic(path/'blocks.json',out);files.append(receipt(root,path/'blocks.json'))
    geom_out=db.execute('SELECT COALESCE(SUM(n),0) FROM counts WHERE geometry_admitted=0').fetchone()[0]
    retained_classes={}
    if has_events and included:
        params=','.join('?' for _ in included)
        retained_classes=dict(db.execute(f'SELECT e.cl,SUM(e.n) FROM events e JOIN counts c ON c.key=e.key WHERE c.admitted=1 AND e.cl IN ({params}) GROUP BY e.cl',included))
        if sum(retained_classes.values())!=retained:raise ValueError('Retained class totals disagree with measured counts')
    if timing:
        if int(bins.sum())!=retained:raise ValueError('TOF total mismatch')
        report=dict(contract='miphys-mc-measured-tof-v346b',model=timing,bins=nbin,finiteEdgesPs=edges(timing)[1:-1].tolist(),tailBins=[0,nbin-1],measuredCountsByBin=bins.tolist(),nativeDecayIntegratedExpectedCountsByBin=[v['expectedCounts'] for v in native_tof['bins']],units='integer measured coincidences',sign='t_i - t_j in ascending frozen detector index order',marginalConserved=True)
        atomic(root/'mc-tof-v346b.json',report);files.append(receipt(root,root/'mc-tof-v346b.json'))
    # Unaligned truth selections are diagnostic. Never report a spurious ratio as an aligned comparison.
    atomic(root/'mc-measurement-space-v346.json',dict(contract=CONTRACT,release=RELEASE,facePairs=face,mcRate=retained/cal['exposureSeconds'],nativeExpectedRate=native_total,nativeDecayIntegratedExpectedRate=native_decay_total,nativeStationaryRandomAdjustment=bool(native_random),nativeExpectedCountsAtMcExposure=native_total*cal['exposureSeconds'],rateRatio=(retained/cal['exposureSeconds']/native_total if native_total and comparison_aligned else None),relativeL1=(l1/native_total if native_total and comparison_aligned else None),comparisonAligned=comparison_aligned,retainedClassCounts=retained_classes,outsideGeometryUnion=geom_out,interpretation='Independent measurement rate versus native full-acquisition expectation; mismatched truth selections are diagnostic. Aligned native random expectation is adjusted to stationary scan-start rate; its original decay-integrated rate is also recorded. No scaling to native counts.'))
    files.append(receipt(root,root/'mc-measurement-space-v346.json'))
    return retained,native_total,l1,files


def load_measured_tof(parent,model):
    """The integer planes were verified by verify_reconstruction before operator initialization."""
    import miphys_intrinsic_psf_v93 as psf
    parent=Path(parent);meta=checked_json(parent/'mc-tof-v346b.json');report=checked_json(parent/'import-report.json')
    if meta.get('contract')!='miphys-mc-measured-tof-v346b' or not meta.get('marginalConserved') or meta.get('model')!=model or meta.get('bins')!=model['settings']['binCount']+2:raise ValueError('MC measured TOF model mismatch')
    k=positive(report['calibration']['exposureSeconds'],'MC exposure')
    def load(a,b,t):
        if not 0<=t<meta['bins']:raise ValueError('Invalid MC timing bin')
        x=arrays.load(parent/'mc-tof-v346b'/('%03d'%t)/psf.block_name(a,b),allow_pickle=False)
        if x.dtype!=np.dtype('<i8') or np.any(x<0):raise ValueError('Invalid integer MC timing counts')
        return x/k
    return load,dict(model=model,identity=arrays.digest(parent/'mc-tof-v346b.json'),contract=meta['contract'])


def correction_reference(parent):
    """The native correction estimate is not a measurement and must remain independent of MC truth."""
    parent=Path(parent);s=checked_json(parent/'request.json')
    if not s.get('mcAbsolute'):return parent,1.
    r=checked_json(parent/'import-report.json');reference=Path(s['acquisition'])
    if r.get('ab6Reference'):
        if arrays.digest(reference/'request.json')!=r['ab6Reference']['requestSha256']:
            raise ValueError('Original AB6 request changed')
        reference=parent/'compact-reference'
    if arrays.digest(reference/'request.json')!=r['nativeRequestSha256']:raise ValueError('Frozen correction reference changed')
    return reference,r['calibration']['nativeIntegratedToStationaryRandomFactor']


def verify_digitizer_v347(p,export,summary,meta,cache):
    """Require actual applied electronics receipts, not just requested switches."""
    physics=p.get('acquisitionPhysics',{});e=export['geant4Effects'];digitizer=export.get('digitizerV347') or {}
    result={}
    for key,kind in [('rateEffects','rate'),('crystalVariation','crystal')]:
        if bool(physics.get(key))!=bool(e.get(key)) or bool(physics.get(key))!=bool(digitizer.get(kind)):
            raise ValueError('Requested/executed Geant4 digitizer differs: '+key)
    if digitizer.get('genericThroughput'):raise ValueError('Generic electronics have no frozen native quantitative counterpart; use matched #9.')
    if physics.get('rateEffects'):
        model=p.get('rateEffectsModel',{});receipt=summary.get('electronicsV347') or {};prep=meta.get('electronicsV347') or {}
        if digitizer.get('contract')!='miphys-geant4-digitizer-v347' or digitizer['rate']!=model.get('settings') or receipt.get('model')!=digitizer or receipt.get('contract')!=digitizer['contract'] or receipt.get('chronological') is not True:
            raise ValueError('Missing or mismatched chronological electronics execution receipt')
        if not all(type(receipt.get(k)) is int and receipt[k]>=0 for k in ('input','accepted','rejectedDeadTime','rejectedPileup')) or receipt['input']!=receipt['accepted']+receipt['rejectedDeadTime']+receipt['rejectedPileup'] or receipt['accepted']!=summary['measuredSingles']:
            raise ValueError('Electronics singles accounting mismatch')
        if prep.get('contract')!=digitizer['contract'] or prep.get('model')!=digitizer['rate'] or prep.get('sourceSinglesAccepted')!=receipt['accepted'] or not all(type(prep.get(k)) is int and prep[k]>=0 for k in ('coincidenceInput','coincidenceAccepted','coincidenceRejected')) or prep['coincidenceInput']!=prep['coincidenceAccepted']+prep['coincidenceRejected'] or prep['coincidenceAccepted']!=meta['coincidences']:
            raise ValueError('Missing/mismatched global coincidence electronics receipt')
        result['rateEffects']=dict(singles=receipt,coincidences=prep,nativeComparison='Native decay-integrated rate correction/expectation retained as independent approximation; do not rescale by the uncorrected randoms exposure factor.')
    if physics.get('crystalVariation'):
        from miphys_crystals_v107 import _state
        model=p.get('crystalModel',{});receipt=summary.get('crystalMapV347') or {}
        if digitizer.get('contract')!='miphys-geant4-digitizer-v347' or digitizer['crystal']!=model.get('settings') or receipt.get('settings')!=model.get('settings') or receipt.get('contract')!=digitizer['contract']:
            raise ValueError('Missing or mismatched crystal map execution receipt')
        with arrays.load(Path(cache)/'detectors.npz',allow_pickle=False) as f:ids=list(map(str,f['ids']))
        eff,gain,enabled=_state(str(cache),json.dumps(model,sort_keys=True))
        expected=hashlib.sha256(('\n'.join(ids)+'\n').encode()+np.asarray(eff,dtype='<f8').tobytes()+np.asarray(gain,dtype='<f8').tobytes()+np.asarray(enabled,dtype='u1').tobytes()).hexdigest()
        if receipt.get('crystals')!=len(ids) or receipt.get('mapSha256')!=expected:raise ValueError('Executed Geant4 crystal map differs from native physical IDs/gains/efficiencies')
        result['crystalVariation']=receipt
    return result


def inline_reference(root, parent, p, s):
    """Reproduce the compact operator in private import storage. Never alter AB6."""
    import subprocess, sys
    seal=checked_json(parent/'ab6-measurement.json')
    readout=Path(seal['readout'])
    sha=arrays.digest(parent/'request.json')
    if (p.get('inlineAb6Version')!='experiment-ab6-inline-v2' or
        seal.get('contract')!='miphys-inline-ab6-readout-v2' or
        seal.get('pipelineRunId')!=p['pipelineRunId'] or seal.get('acquisitionRequestSha')!=sha or
        readout.resolve().parent!=parent.resolve() or readout.name!=s['ab6Reference']['directory'] or
        seal['readoutSha256']!=s['ab6Reference']['sha256'] or
        arrays.digest(readout/'blocks.json')!=seal['readoutSha256']):
        raise ValueError('Inline AB6 measurement identity changed')
    doc=checked_json(readout/'blocks.json')
    counts=doc.get('physicalCounts') or {}
    if (not doc.get('complete') or not doc.get('blocks') or doc['identity']['acquisitionRequestSha']!=sha
        or counts.get('exposureSeconds')!=p['countStatisticsModel']['exposureSeconds']
        or counts.get('measuredCounts') is None or p['cache']!=s['cache']
        or p['mergedProjectorV286']!=s['mergedProjectorV286']):
        raise ValueError('Missing or incompatible inline AB6 physical measurement')
    ref=root/'compact-reference'
    ref.mkdir()
    q=p.copy()
    q.pop('inlineAb6Version')
    for key in ('workers','nodes','memoryGbPerNode','wallTimeHours','directionalResponseCacheGiB'):
        if key in s:q[key]=s[key]
    q['nodes']=1
    if s.get('sharedAb6'):q['sharedAb6']=s['sharedAb6']
    atomic(ref/'request.json',q)
    atomic(root/'progress.json',dict(stage='Preparing compact expectation from sealed AB6 settings'))
    subprocess.run([sys.executable,str(Path(__file__).resolve().with_name('run_cached_web.py'))],cwd=ref,check=True)
    if not (ref/'complete').is_file() or arrays.digest(parent/'request.json')!=sha:
        raise ValueError('Incomplete compact expectation or changed AB6 source')
    return ref,dict(requestSha256=sha,readoutSha256=seal['readoutSha256'],
                    expectation=('AB6' if q.get('sharedAb6') else 'V301')+' forward calculation from frozen AB6 settings')


HM9='miphys-standalone-geant4-v1'

def standalone_plan(root,s):
    """Compile a private expectation using the same validated projector request."""
    if (s.get('hmStandalone')!=HM9 or s.get('kind')!='mc_import' or s.get('mcAbsolute')!=CONTRACT
        or s.get('mcMode')!='absolute' or s.get('ab6Reference') or s.get('inlineAb6Version')
        or (s.get('nodes')!=1 and not s.get('sharedAb6')) or s.get('acquisition') or s.get('experiment',{}).get('miphysMatchedExperiment')):
        raise ValueError('Invalid standalone Geant4 request')
    q={k:v for k,v in s.items() if k not in ('hmStandalone','mc','mcAbsolute','mcMode')}
    q.update(kind='acquisition',backend='discrete')
    if q.get('countStatisticsModel',{}).get('settings',{}).get('poisson',False):
        raise ValueError('Standalone corrections require an unsampled expectation')
    return root/'hm-expectation',q


def prepare_expectation(root,reference,q):
    import sys, subprocess
    reference.mkdir()
    atomic(reference/'request.json',q)
    atomic(reference/'experiment.json',q['experiment'])
    atomic(root/'progress.json',dict(stage='Computing projector sensitivity and independent correction estimates'))
    subprocess.run([sys.executable,str(Path(__file__).resolve().with_name('run_cached_web.py'))],cwd=reference,check=True)
    if not (reference/'complete').is_file():
        raise ValueError('Incomplete projector expectation')


def resume_expectation(root,s):
    from miphys_hm11 import resume_expectation as reuse
    return reuse(root,s)


def run(root,s):
    root=Path(root);(root/'complete').unlink(missing_ok=True)
    standalone='hmStandalone' in s
    if 'hmResume' in s:
        standalone_plan(root,s)
        reference,p=resume_expectation(root,s)
    elif standalone:
        reference,p=standalone_plan(root,s)
    else:
        reference=Path(s['acquisition']);p=checked_json(reference/'request.json')
        if not (reference/'complete').exists():raise ValueError('Incomplete native reference')
    if p.get('kind')!='acquisition' or p.get('compactPipelineVersion')!=301 or p.get('response')!='geometric-density-v1' or not p.get('countStatisticsModel'):
        raise ValueError('Select completed V301 physical-count native reference')
    physics=p.get('acquisitionPhysics',{});selection=s['mc']['selection']
    included=selected_classes(selection,physics);timing=p.get('tofModel')
    if bool(timing)!=bool(physics.get('tof')):raise ValueError('Frozen TOF model mismatch')
    if p.get('manifestSha256')!=s.get('manifestSha256') or arrays.digest(Path(s['cache'])/'manifest.json')!=s.get('manifestSha256'):raise ValueError('Frozen projector manifest mismatch')
    if arrays.digest(Path(s['mc']['source']))!=s['mc']['sha256']:raise ValueError('Finalized MC source SHA-256 changed')
    with zipfile.ZipFile(s['mc']['source']) as z:
        mc=read_json_member(z,'experiment.miphys.json');export=read_json_member(z,'manifest/export-manifest.json');run_report=read_json_member(z,'output/run_summary.json');summary=read_json_member(z,'output/import_summary.json')
    if standalone and (p['experiment'].get('id')!=mc.get('id') or mc.get('miphysMatchedExperiment')):
        raise ValueError('Standalone run identity mismatch')
    comparison, restored = _hm_scene_view(p['experiment'], mc) if standalone else (p['experiment'], [])
    match_definition(comparison,mc,export)
    if restored:
        print('HM9f: verified empty metadata object conversion on', len(restored), 'scene objects', flush=True)
    for k,g in [('positronRange','positronRange'),('nonCollinearity','nonCollinearity'),('attenuation','attenuation'),('scatter','objectScatter')]:
        if bool(p.get('acquisitionPhysics',{}).get(k))!=export['geant4Effects'].get(g):raise ValueError('Executed native settings differ: '+k)
    cal=history_exposure(p['countStatisticsModel'],export,run_report,summary,mc);cal['includedClasses']=included;cal['nativeRandoms']=bool(physics.get('randoms'))
    if ('random' in included or physics.get('rateEffects')) and not cal['sourceClockVerified']:
        raise ValueError('Random-containing quantitative data require a v346b yield-aware source-clock receipt; regenerate Geant4 acquisition from the same definition')
    print('HM9g source clock', (cal['clockReceipt'] or {}).get('contract'), 'histories', cal['simulatedHistories'], 'pair exposure seconds', cal['exposureSeconds'], flush=True)
    if timing:
        from miphys_tof_v106 import validate as validate_tof
        validate_tof(p);e=export['geant4Effects'];ctr=float(e.get('timingFwhmPs',0))*(math.sqrt(2) if e.get('timingMode')!='ctr' else 1)
        cal['timingComparison']=dict(nativeCtrFwhmPs=timing['settings']['timingFwhmPs'],geant4AddedCtrFwhmPs=ctr,matchedAddedWidth=math.isclose(ctr,timing['settings']['timingFwhmPs'],rel_tol=1e-8),note='Measured flight/deposition timing is not identical to native entrance-path timing; no artificial jitter added on import')
    raw=(Path(s['mc']['prepared'])/'manifest.json').read_bytes();meta=json.loads(raw)
    if hashlib.sha256(raw).hexdigest()!=s['mc']['manifestSha256'] or meta.get('contract')!='miphys-prepared-coincidences-v1' or meta.get('sourceSha256')!=s['mc']['sha256'] or meta.get('experimentFingerprint')!=export['experimentFingerprint'] or meta.get('measuredSingles')!=summary.get('measuredSingles'):
        raise ValueError('Prepared coincidence receipt mismatch')
    cal['digitizerV347']=verify_digitizer_v347(p,export,summary,meta,s['cache'])
    if physics.get('rateEffects'):
        cal['nativeIntegratedToStationaryRandomFactor']=1.0
        cal['rateComparison']='AC3 timed data and native electronics use the same decay interval.' if cal['timedClockVerified'] else 'Native decay-integrated electronics model versus measured stationary scan-start MC electronics. No false rate conversion; short exposures recommended for isolated contrasts.'
    if standalone:
        if 'hmResume' not in s:prepare_expectation(root,reference,p)
        s['acquisition']=str(reference)
        if p.get('sharedAb6'):
            cal['ab6Forward']=checked_json(reference/'ab6-forward.json')
        s.pop('sourceGzip',None)
    bridge=None
    if p.get('inlineAb6Version') or s.get('ab6Reference'):
        reference,bridge=inline_reference(root,reference,p,s)
    # Read the completed native coordinate inventory without resolving/building
    # any projector, compilation or modifying the completed reference directory.
    # The native projection description names the exact run-specific cache key.
    desc=checked_json(reference/'projection'/'projection.json')
    candidates=[]
    for path in (reference/'merged-application-v286').glob('compact301-*/manifest.json'):
        m=checked_json(path)
        if m.get('key')==desc.get('cacheKey') and m.get('postResponseV290',{}).get('identity',{}).get('descriptor')==p['mergedProjectorV286']:
            candidates.append((path.parent,m))
    if len(candidates)!=1:raise ValueError('Missing or ambiguous frozen compact coordinate inventory; never rebuild the native reference during import')
    folder,m=candidates[0]
    if 'hmResume' in s:
        if len(m['chunks'])!=cal['ab6Forward']['chunks']:raise ValueError('Incomplete AB6 chunk inventory')
        cal['hmResume']=s['hmResume']
        if p.get('randomsModel'):
            atomic(root/'progress.json',dict(stage='HM11: verifying saved randoms corrections'))
            from miphys_randoms_v104 import background
            background(reference,checked_json(reference/'detector-readout/blocks.json')['model'])
    if any(not c.get('compactRoutingV301') for c in m['chunks']):raise ValueError('Missing compact routing packet')
    cfg=m['configuration'];shape=tuple(desc['imageShapeZYX'])
    op=SimpleNamespace(root=folder,manifest=m,chunks=m['chunks'],shape=shape,nx=shape[2],ny=shape[1],slice_mm=desc['sliceMm'],origin=desc['zLowMm'],description=lambda:desc.copy())
    if p.get('empiricalDetectorModel'):
        frozen=p['empiricalDetectorModel'];payload=frozen['payload']
        if hashlib.sha256(payload.encode()).hexdigest()!=frozen['sha256']:raise ValueError('Frozen detector model checksum mismatch')
        detector=json.loads(payload);e=export['geant4Effects']
        if detector.get('readout')!=e.get('readout') or detector.get('windowKeV')!=mc['acquisition']['coincidence']['energyWindowKeV'] or not math.isclose(float(detector['resolutionPercent']),float(e.get('energyBlurPercent',-1)),abs_tol=1e-8):
            raise ValueError('Geant4 readout aggregation, window or smearing differs from frozen #12 characterization')
    s['resolvedPhotonOperator']=dict(path=str(op.root),cacheKey=m['key'])
    db,totals,classes=collect(root,s,meta,mc['scanner']['geometry'],physics,timing)
    native_classes=set(selected_classes('matched',physics));aligned=set(included)==native_classes or (selection=='prompts' and not any(classes.get(k,0) for k in set(CLASSES)-native_classes))
    try:retained,native_total,l1,files=write_blocks(root,db,reference,op,cal,timing,aligned,s["workers"])
    finally:db.close()
    atomic(root/'progress.json',dict(stage='Absolute MC: validating count conservation and finalizing inventory'))
    measurement=checked_json(root/'mc-measurement-space-v346.json')
    outside=totals['selected']-retained
    if outside<0 or totals['selected']+totals['sameDetector']!=sum(classes.get(k,0) for k in included):raise ValueError('Duplicate or incomplete MC count mapping')
    files.append(receipt(root,root/'mc-pair-counts.sqlite'))
    # Keep the reference's frozen scientific model for RECONSTRUCTION ONLY.
    # Never pass the measured MC data through that model as an acquisition.
    for k in ('experiment','acquisitionPhysics','empiricalDetectorModel','positronRangeModel','nonCollinearityModel','attenuationMap','savedAttenuationGeometry','mergedProjectorV286','compactPipelineVersion','sourceEffectsVersion','savedAttenuationVersion','savedAngularVersion','savedTimingVersion','tofModel','scatterModel','randomsModel','energyEfficiencyModel','detectorPsfModel','crystalModel','rateEffectsModel','crystalCalibration','countStatisticsModel'):
        if k in p:s[k]=p[k]
    s['mcAbsolute']=CONTRACT;s['mcExperiment']=mc;s['quantitation']=dict(p['quantitation'],exposure='Geant4 fixed-history equivalent pair exposure; scan-start activity');s['mcNativeCountModelOnly']=True
    atomic(root/'request.json',s)
    arrays.save(root/'truth.npy',arrays.load(reference/'truth.npy'));arrays.save(root/'sensitivity.npy',arrays.load(reference/'sensitivity.npy'))
    for name in ('truth.npy','sensitivity.npy'):files.append(receipt(root,root/name))
    (root/'projection').mkdir(exist_ok=True)
    report=dict(contract=CONTRACT,**totals,classes=classes,retained=retained,outsideCache=outside,
        sourceSha256=s['mc']['sha256'],mcExperimentId=mc['id'],nativeExperimentId=p['experiment']['id'],
        selection=selection,calibration=cal,release=RELEASE,retainedClassCounts=measurement['retainedClassCounts'],outsideGeometryUnion=measurement['outsideGeometryUnion'],nativeDecayIntegratedExpectedRate=measurement['nativeDecayIntegratedExpectedRate'],nativeStationaryRandomAdjustment=measurement['nativeStationaryRandomAdjustment'],nativeRequestSha256=arrays.digest(reference/'request.json'),comparisonAligned=aligned,correctionModelOrigin='frozen native acquisition expectation, not MC truth',selectionRejected=totals['events']-totals['selected']-totals['sameDetector'],
        measuredSingles=meta['measuredSingles'],thresholdRejected=summary.get('thresholdRejected'),rawHitRows=summary.get('rawHitRows'),
        sorterConfig=meta.get('sorterConfig'),detectorIdMapping='exact hierarchy; unique measured-coordinate union',
        scaling='integer counts / history-derived equivalent exposure; never matched to native totals',
        nativeExpectedRate=native_total,mcRate=retained/cal['exposureSeconds'],
        rateRatio=(retained/cal['exposureSeconds']/native_total if native_total and aligned else None),relativeL1=(l1/native_total if native_total and aligned else None),
        quantitation=s['quantitation'],sourceRasterMatch='definition matched; sampled source/material parity remains independent evidence',
        unsupportedPolicy='Every represented measured-face bin retained. Outside topology and outside conservative geometry union reported; all mapped classes retained in sparse database. No renormalization',
        scientificValidation='not-assessed',measuredDirectory='mc-measured-v346',
        inventory=None)
    if standalone:
        report.update(emptySceneMetadataRestoredForComparison=restored,hmStandalone=HM9,correctionModelOrigin='Independent compact forward expectation from the frozen Geant4 source')
    if bridge:report['ab6Reference']=bridge
    atomic(root/'mc-inventory-v346.json',dict(files=files));report['inventory']=receipt(root,root/'mc-inventory-v346.json')
    atomic(root/'import-report.json',report)
    projection=op.description();projection.pop('countStatisticsModel',None);projection.update(units='counts / equivalent exposureSeconds',displayUnits='detected coincidence counts',calibration=cal);atomic(root/'projection'/'projection.json',projection)
    from miphys_projection_display_v72 import build
    hist,hits,span=build(root,str(op.root),lambda v:atomic(root/'progress.json',v))
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();im=ax.imshow(hist,extent=[-span,span,180,0],aspect='auto');fig.colorbar(im,ax=ax,label='Measured counts');ax.set_title('Geant4 absolute counts · '+selection);fig.savefig(root/'projection.png');plt.close(fig)
    from run_cached_web import images
    truth=arrays.load(root/'truth.npy');images(root,truth,truth,op,'Reference source (not a reconstruction)',acquisition=True)
    atomic(root/'quantitation.json',s['quantitation']);atomic(root/'metrics.json',dict(note='Absolute MC import; measurement-space report before reconstruction',retained=retained,outsideCache=outside))
    atomic(root/'progress.json',dict(stage='complete',chunksDone=1,chunksTotal=1));(root/'complete').write_text('complete\n')


def verify_reconstruction(root,s):
    if s.get('kind')!='reconstruction' or not s.get('acquisition'):return
    parent=Path(s['acquisition']);p=checked_json(parent/'request.json')
    if p.get('mcAbsolute')!=CONTRACT:
        if s.get('mcAbsolute'):raise ValueError('Unexpected MC calibration')
        return
    if s.get('mcAbsolute')!=CONTRACT or not (parent/'complete').exists():raise ValueError('Absolute MC acquisition not complete or calibration missing')
    raw=(parent/'import-report.json').read_bytes()
    if s.get('mcReportSha256')!=hashlib.sha256(raw).hexdigest():
        raise ValueError('Absolute MC calibration report changed after verification')
    report=json.loads(raw)
    if report.get('sourceSha256')!=p['mc']['sha256'] or report.get('selection')!=p['mc']['selection']:
        raise ValueError('MC import source or event selection differs from the saved measurement')
    if report.get('contract')!=CONTRACT or report.get('release')!=RELEASE or s.get('quantitation')!=report.get('quantitation') or p.get('quantitation')!=s.get('quantitation') or s.get('countStatisticsModel'):
        raise ValueError('Absolute MC calibration mismatch')
    inv=report['inventory'];ip=parent/'mc-inventory-v346.json'
    if inv['file']!=ip.name or arrays.digest(ip)!=inv['sha256'] or arrays.size(ip)!=inv['bytes']:raise ValueError('Absolute MC inventory checksum mismatch')
    for f in checked_json(ip)['files']:
        path=(parent/f['file']).resolve()
        if not path.is_relative_to(parent.resolve()) or arrays.size(path)!=f['bytes'] or arrays.digest(path)!=f['sha256']:raise ValueError('Absolute MC input checksum mismatch')
    correction_reference(parent)
    if report['selection'] in ('scatter','random'):raise ValueError('Component-only MC data are diagnostic, not an activity reconstruction')
    for correction,cl in (('scatter','scatter'),('randoms','random')):
        if s.get('corrections',{}).get(correction) and cl not in report['includedClasses']:raise ValueError('Correction requires the corresponding measured event class: '+cl)
    if any('hmStandalone' in x for x in (p,s,report)):
        expected=parent/'hm-expectation'
        if 'hmResume' in p:
            import re
            ticket=p['hmResume']
            if not re.fullmatch('[a-f0-9]{32}',ticket['id']) or report['calibration'].get('hmResume')!=ticket:
                raise ValueError('Invalid saved HM11 dependency')
            expected=parent.parent/ticket['id']/'hm-expectation'
            if arrays.digest(expected/'request.json')!=ticket['request'] or arrays.digest(expected/'ab6-forward.json')!=ticket['forward']:
                raise ValueError('HM11 projection changed')
        if (not all(x.get('hmStandalone')==HM9 for x in (p,s,report))
            or Path(p['acquisition']).resolve()!=expected.resolve()
            or not (expected/'complete').is_file()
            or s.get('mergedProjectorV286')!=p.get('mergedProjectorV286')
            or s.get('manifestSha256')!=p.get('manifestSha256')
            or s.get('cache')!=p.get('cache')
            or s.get('mcNativeReconstructionPath') or s.get('mcNativeReconstructionId')):
            raise ValueError('Standalone Geant4 projector or provenance mismatch')
    else:
        native=checked_json(Path(s['mcNativeReconstructionPath'])/'request.json')
        if native.get('kind')!='reconstruction' or native.get('mcAbsolute') or native.get('mergedProjectorV286')!=p.get('mergedProjectorV286'):
            raise ValueError('The native reconstruction must use the original frozen projector')
        if native.get('acquisition')!=p['acquisition'] or any(native.get(k)!=s.get(k) for k in ('selection','iterations','subsets','corrections','crystalNormalization','reportUnsupportedMcBins') if k!='reportUnsupportedMcBins') or bool(native.get('reportUnsupportedMcBins'))!=bool(s.get('reportUnsupportedMcBins')):
            raise ValueError('Actual native reconstruction recipe differs from MC reconstruction')
    atomic(Path(root)/'mc-calibration-v346.json',dict(contract=CONTRACT,acquisition=str(parent),calibration=report['calibration'],retained=report['retained'],outsideCache=report['outsideCache'],sourceSha256=report['sourceSha256'],matchedNativeReconstructionId=s.get('mcNativeReconstructionId'),correctionModelOrigin=report['correctionModelOrigin'],includedClasses=report['includedClasses'],selection=report['selection'],comparisonAligned=report['comparisonAligned']))
