"""Uncollided single-photon quadrature and independent-stream randoms.

Singles are calculated without requiring a detected partner. Rates are at scan
start; radioactive decay is integrated at twice lambda for random coincidences.
The fixed additive background is stored in the same counts/k domain as Hx.
"""
import csv, hashlib, json, math, shutil, time
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
from scipy.interpolate import RegularGridInterpolator
import miphys_intrinsic_psf_v93 as psf
from miphys_count_statistics_v96 import validate as count_exposure
from miphys_scatter_pipeline_v94 import detector_grid, response_model, set_acceptance, acceptance, receipt, save_array
from miphys_progress_v150 import atomic

CONTRACT = 'miphys-uncollided-singles-randoms-v104'
DEFAULTS = dict(sourceGrid=12, detectorTangential=3, detectorAxial=5)
LIMITS = dict(sourceGrid=(2,32), detectorTangential=(2,64), detectorAxial=(2,128))

def settings(raw=None):
    raw = {} if raw is None else raw
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS): raise ValueError('Unknown singles setting')
    out = {**DEFAULTS, **raw}
    for key,(lo,hi) in LIMITS.items():
        if type(out[key]) is not int or not lo <= out[key] <= hi: raise ValueError('Invalid singles '+key)
    return out

def freeze(raw,window_ns):
    if type(window_ns) not in (int,float) or not math.isfinite(window_ns) or not .05 <= window_ns <= 50:
        raise ValueError('Coincidence window must be 0.05–50 ns')
    return dict(contract=CONTRACT,settings=settings(raw),windowNs=float(window_ns),
                windowConvention='abs(delta_t) <= windowNs; full width = 2 * windowNs',
                singles='uncollided annihilation photons',sorting='independent streams; all accepted unordered pairs',
                correction='fixed known-source expectation; counts / exposureSeconds')

def active(s): return s.get('randomsModel',{}).get('contract') == CONTRACT

def validate(s):
    d=s.get('randomsModel')
    if not d or d != freeze(d.get('settings'),d.get('windowNs')): raise ValueError('Invalid frozen singles/randoms model')
    if not (s.get('acquisitionPhysics',{}).get('randoms') or s.get('rateEffectsModel') or s.get('crystalCalibration')) or not s.get('countStatisticsModel'):
        raise ValueError('Singles/randoms requires physical counts')
    if s.get('acquisitionPhysics',{}).get('scatter') and not s.get('scatterModel'):
        raise ValueError('Scattered singles require a frozen object-scatter model')
    if s.get('detectorPsfModel') and psf.descriptor(s) is None: raise ValueError('Singles needs the separate intrinsic detector readout')
    q=s['countStatisticsModel']['source']
    if q.get('fullSourceActivityBq',q['rasterActivityBq'])>q['rasterActivityBq']*(1+2e-6): raise ValueError('Singles/randoms requires the complete emitting source inside the native grid; cropped external activity can produce singles')
    return count_exposure(s['countStatisticsModel'])

def integrals(model):
    n=model['nuclearData'];lam=math.log(2)/n['halfLifeSeconds'];t=model['settings']['durationSeconds']
    return -math.expm1(-lam*t)/lam, -math.expm1(-2*lam*t)/(2*lam)

def source_nodes(activity,cfg,grid):
    """Conservative activity-weighted centroids, one per nonempty coarse cell.
    At native-grid resolution this is the voxel-midpoint rule. No normalization
    after loss out of the source grid. Grouping changes quadrature, never Bq.
    """
    a=np.asarray(activity);dims=np.asarray(cfg['grid'],int);shape=tuple(dims[::-1])
    if a.shape!=shape or not np.isfinite(a).all() or np.any(a<0): raise ValueError('Invalid singles source')
    bins=np.minimum(dims,grid);n=int(np.prod(bins));weight=np.zeros(n);moment=np.zeros((n,3))
    spacing=np.asarray(cfg['fovMm'])/dims;low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2
    flat=a.ravel();voxel_volume=float(np.prod(spacing))
    for start in range(0,flat.size,262144):
        ix=np.flatnonzero(flat[start:start+262144]>0)+start
        xyz=np.column_stack((ix%dims[0],ix//dims[0]%dims[1],ix//(dims[0]*dims[1])))
        cell=xyz*bins//dims;key=cell[:,0]+bins[0]*(cell[:,1]+bins[1]*cell[:,2]);w=flat[ix]*voxel_volume
        p=low+(xyz+.5)*spacing;weight+=np.bincount(key,weights=w,minlength=n)
        for k in range(3): moment[:,k]+=np.bincount(key,weights=w*p[:,k],minlength=n)
    keep=weight>0
    return moment[keep]/weight[keep,None],weight[keep]

def rectangle_solid_angle(points,detector,normal,size):
    """Exact rectangular reference-plane solid angle; no small-area 1/r² rule."""
    delta=np.asarray(detector)-points;normal=np.asarray(normal);h=delta@normal
    if np.any(h<=1e-9): raise ValueError('Singles source must be inside every detector reference plane')
    tangent=np.array([-normal[1],normal[0],0.]);u=delta@tangent;v=delta[:,2]
    omega=np.zeros(len(points))
    for i,x in enumerate((u-size[0]/2,u+size[0]/2)):
        for j,y in enumerate((v-size[1]/2,v+size[1]/2)):
            omega+=(-1 if i!=j else 1)*np.arctan2(x*y,h*np.sqrt(h*h+x*x+y*y))
    return np.maximum(omega,0.)

def photon_rates(points,activity,detector,normal,size,yield_,transmission=None,efficiency=None):
    total=0.
    for start in range(0,len(points),2048):
        p=points[start:start+2048];w=activity[start:start+2048];end=np.broadcast_to(detector,p.shape)
        delta=end-p;u=delta/np.linalg.norm(delta,axis=1)[:,None]
        prob=rectangle_solid_angle(p,detector,normal,size)/(4*np.pi)
        if transmission is not None: prob*=transmission(p,end)
        if efficiency is not None: prob*=efficiency.probability(511.,u,normal)
        total+=float(w@prob)
    return 2*yield_*total

def _singles_terms(table,points,activity,yield_,transmission,finite,restrict,lo,hi):
    """Emit incident and migrated contributions in entrance and aperture order."""
    c=table.c;size=np.asarray(c['crystalSizeMm']);parts=table.grid*(2 if finite else 1)
    tile=size[:2]/parts
    offsets=((np.arange(parts)+.5)/parts-.5)[:,None]*size[:2]
    for i in range(lo,hi):
        centre=c['centers'][i]
        normal=c['boreNormals'][c['blocks'][i]];tangent=np.array([-normal[1],normal[0],0.])
        entrance=centre-normal*size[2]/2
        for du in offsets[:,0]:
            for dv in offsets[:,1]:
                endpoint=entrance+tangent*du+[0.,0.,dv]
                for start in range(0,len(points),512):
                    p=points[start:start+512];delta=endpoint-p
                    mass=activity[start:start+len(p)]*(2*yield_/(4*np.pi))*rectangle_solid_angle(p,endpoint,normal,tile)
                    if transmission is not None:mass*=transmission(p,np.broadcast_to(endpoint,p.shape))
                    active=mass>0
                    if not np.any(active):continue
                    mass=mass[active];delta=delta[active];yield i,mass.sum()
                    direction=delta/np.linalg.norm(delta,axis=1)[:,None]
                    for dest,prob in table.columns(i,direction,[du,dv]).items():
                        if restrict:
                            dt=(dest//table.nz-i//table.nz)%(table.nf*table.nt)
                            if min(dt,table.nf*table.nt-dt)>4 or abs(dest%table.nz-i%table.nz)>4:
                                continue
                        yield len(c['ids'])+dest,mass@prob

def directional_singles(table,points,activity,yield_,transmission,progress,finite,*,centered_qc=False,matched_9x9=False,world=None):
    """Integrate absolute solid angle for each entrance sub-aperture and transport its photons."""
    n=len(table.c['ids'])
    sums=np.zeros(2*n)
    incident,measured=sums[:n],sums[n:]
    total=table.nt*table.nz if centered_qc else n

    def terms(lo,hi):
        return _singles_terms(table,points,activity,yield_,transmission,finite,
                              centered_qc or matched_9x9,lo,hi)

    def report(done):
        progress(dict(stage='Uniform-source normalization' if centered_qc else 'Directional singles at crystal entrance',
                      detectorsDone=done,detectorsTotal=total,updatedAt=time.time()))

    if world is None:
        for i in range(total):
            for index,value in terms(i,i+1):
                sums[index]+=value
            if i%8==0 or i+1==total:report(i+1)
    else:
        from ab6_scatter import _ordered
        # Each worker sends one detector's FP64 addends at a time. A rank sum
        # would change the addition order for overlapping 9x9 neighbourhoods.
        dtype=np.dtype([('index','<i8'),('value','<f8')])
        def produce(i):
            return np.fromiter(terms(i,i+1),dtype=dtype).tobytes()
        for i,raw in _ordered(world,total,produce):
            entries=np.frombuffer(raw,dtype=dtype)
            np.add.at(sums,entries['index'],entries['value'])
            if i%8==0 or i+1==total:report(i+1)
        if world.rank:return
    if centered_qc:
        incident=np.tile(incident[:total],table.nf)
        measured=np.tile(measured.reshape(table.nf,total).sum(axis=0),table.nf)
    if measured.sum()>incident.sum()*(1+2e-12):raise ValueError('Directional singles create probability')
    return incident,measured

def mpi_singles(w,root,*,table=None,points=None,weights=None,yield_=None,
                transmission=None,progress=None,finite=None):
    """Distribute the attenuated directional quadrature inside the acquisition."""
    from ram_scanner import fan,immutable,share
    from miphys_voxel_attenuation_v68 import VoxelTransmission
    from miphys_directional_detector_v111 import Table
    from miphys_empirical_detector_v109 import descriptor
    from miphys_siddon_part1 import scanner
    finite=share(w,finite)
    coords=fan(w,None if w.rank else np.ascontiguousarray(points,dtype='<f8'))
    mass=fan(w,None if w.rank else np.ascontiguousarray(weights,dtype='<f8'))
    raw=fan(w,None if w.rank else transmission.data)
    if w.rank:
        # The scanner and model are already present from MPI setup. Workers
        # never open the acquisition request, the source or the attenuation file.
        q=json.loads(immutable[Path(root)/'request.json'])
        table=Table(descriptor(q),scanner(q['experiment']))
        yield_=q['countStatisticsModel']['nuclearData']['positronYield']
        points=np.frombuffer(coords,'<f8').reshape(-1,3)
        weights=np.frombuffer(mass,'<f8')
        transmission=VoxelTransmission(None,q['attenuationMap'],in_memory=True,buffer=raw)
    else:
        print(f"Attenuated directional singles on {w.size} MPI ranks for {len(table.c['ids'])} detectors",flush=True)
    return directional_singles(table,points,weights,yield_,transmission,progress,finite,matched_9x9=True,world=w)


def scanner_normalization(root,s):
    import base64, gzip
    from types import SimpleNamespace
    from miphys_siddon_part1 import scanner
    from miphys_crystals_v107 import calibrate, mc_weights
    from miphys_empirical_detector_v109 import validate as validate_response
    from miphys_directional_detector_v111 import Table

    validate(s)
    cache=Path(s['cache'])
    cfg=json.loads((cache/'manifest.json').read_text())['configuration']
    model=validate_response(s) if s['acquisitionPhysics'].get('empiricalDetector') else None
    geo=s['experiment']['source']['geometry']
    if (s.get('compactPipelineVersion')!=301 or (model and model['mode']!='directional-v111')
            or not s.get('crystalCalibration') or geo['type']!='cylinder'
            or any(float(geo.get('centerCm',{}).get(k,0))!=0 for k in ('x','y','z'))
            or (model and s['experiment']['scanner']['geometry']!=model['geometry'])):
        raise ValueError('Select the saved directional scanner and centered uniform calibration cylinder')
    c=scanner(root/'experiment.json')
    with arrays.load(cache/'detectors.npz',allow_pickle=False) as saved:
        if list(map(str,saved['ids']))!=c['ids'] or not np.allclose(saved['centers_mm'],c['centers'],atol=1e-7,rtol=0):
            raise ValueError('Calibration scanner differs from the saved projector')
    raw=gzip.decompress(base64.b64decode(s['sourceGzip'],validate=True))
    activity=np.frombuffer(raw,dtype='<f4').reshape(tuple(cfg['grid'][::-1]))
    points,weights=source_nodes(activity,cfg,s['randomsModel']['settings']['sourceGrid'])
    if not np.isclose(weights.sum(),s['countStatisticsModel']['source']['rasterActivityBq'],rtol=2e-6):
        raise ValueError('Calibration raster activity differs from the physical count source')
    op=SimpleNamespace(root=cache)
    emit=lambda detail:atomic(root/'progress.json',detail)
    yield_=s['countStatisticsModel']['nuclearData']['positronYield']
    if model:
        _,ideal=directional_singles(Table(model,c),points,weights,yield_,None,emit,
                                    cfg.get('detectorGeometry')=='finite-face-gauss2',centered_qc=True)
        actual=ideal*mc_weights(op,s,model)
    else:
        from miphys_crystals_v107 import endpoint
        def singles(ideal):
            response=endpoint(op,s,ideal=ideal)
            return np.array([photon_rates(points,weights,center,c['boreNormals'][c['blocks'][i]],
                             c['crystalSizeMm'],yield_,None,response.channel(i)) for i,center in enumerate(c['centers'])])
        actual,ideal=singles(False),singles(True)
    profile=calibrate(root,s,op,actual,ideal)
    emit(dict(stage='complete',profileId=profile['id'],qc=profile['qc']))
    (root/'complete').write_text('complete\n')
    print('Completed static normalization',profile['id'],profile['qc'],flush=True)


@progress_io.stage('Singles and randoms')
@arrays.transaction
def acquisition(root,s,op,progress=lambda p:None,*,background_only=False,world=None):
    # In a matrix-free AB6 job, the primary projection is performed exactly once,
    # in acquire.py. The one-photon singles model is independent of that result.
    standalone = bool(background_only and s.get('fileContract'))
    randoms = s['acquisitionPhysics'].get('randoms') and s.get('matchedRandomsVersion') == 1
    rates = standalone and s['acquisitionPhysics'].get('rateEffects') and s.get('matchedRateVersion') == 1
    if background_only and (s.get('kind') != 'acquisition' or not (randoms or rates)
            or op.manifest.get('contract') not in ('miphys-otf-pair-plan-v1','miphys-merged-angular-projector-v2')
            or (not standalone and (s.get('scatterModel') or s.get('rateEffectsModel')))
            or s.get('crystalCalibration')):
        raise ValueError('Expected a matched AB6 singles request')
    root=Path(root);k=validate(s);d=s['randomsModel'];opt=d['settings'];cfg=op.manifest['configuration']
    if cfg.get('endpointPsf'): raise ValueError('Singles requires a projector without embedded endpoint PSF')
    (root/'randoms-report.json').unlink(missing_ok=True)
    from miphys_siddon_part1 import scanner
    from miphys_energy_efficiency_v95 import operator as efficiency_operator
    if standalone:
        c=scanner(s['experiment'])
    else:
        exp=root/'experiment-randoms.json';atomic(exp,s['experiment']);c=scanner(exp)
    response=psf.Response.load(op.root,response_model(s))
    if c['ids']!=response.ids or not np.allclose(c['centers'],response.centres,rtol=0,atol=1e-8):
        raise ValueError('Singles scanner differs from saved projector')
    set_acceptance(c,op.manifest['scannerAcceptance'])
    # Acollinearity changes pair correlation, not the isotropic photon marginal.
    # Do NOT use the Gaussian image-surrogate photon-source.npy for singles.
    source=root/('annihilation-source.npy' if s.get('positronRangeModel') else 'truth.npy')
    if s.get('nativeActivitySha256') and not s.get('positronRangeModel'):
        from ram_scanner import activity
        density=activity(s)
        source_sha=s['nativeActivitySha256']
    else:
        density=arrays.load(source,mmap_mode=None if standalone or s.get('ramPlan') else 'r')
        source_sha=psf.digest(source)
    points,weights=source_nodes(density,cfg,opt['sourceGrid'])
    del density
    if not len(points): raise ValueError('No retained activity for singles')
    transmission=None
    if s.get('acquisitionPhysics',{}).get('attenuation'):
        if s.get('attenuationMap'):
            from miphys_voxel_attenuation_v68 import prepare,VoxelTransmission
            mu=s['attenuationMap']
            transmission=VoxelTransmission(mu['path'] if standalone else prepare(op.root,mu),mu,in_memory=standalone)
        else:
            from cached_effects import attenuation_shapes,transmission as analytic
            shapes=attenuation_shapes(s['experiment']);transmission=lambda a,b:analytic(a,b,shapes)
    efficiency=efficiency_operator(s);selected,faces=detector_grid(response,opt)
    crystal=s.get('crystalModel');reference=None
    matched = s.get('matchedRandomsVersion') == 1 or s.get('matchedRateVersion') == 1
    directional=bool(s.get('empiricalDetectorModel') and (matched or op.manifest.get('directionalDetectorOperator')))
    if directional:
        from miphys_directional_detector_v111 import Table
        from miphys_empirical_detector_v109 import descriptor
        m=descriptor(s);selected=np.arange(len(response.ids));yield_=s['countStatisticsModel']['nuclearData']['positronYield']
        if matched and (m.get('mode')!='directional-v111' or
                        any(not np.array_equal(g,np.arange(i*len(g),(i+1)*len(g))) for i,g in enumerate(response.groups))):
            raise ValueError('Matched randoms require canonical directional detector channels')
        finite=cfg['detectorGeometry']=='finite-face-gauss2'
        if world is not None:
            incident,singles=mpi_singles(world,root,table=Table(m,c),points=points,weights=weights,
                yield_=yield_,transmission=transmission,progress=progress,finite=finite)
        else:
            incident,singles=directional_singles(Table(m,c),points,weights,yield_,transmission,progress,
                finite,matched_9x9=matched)
        if crystal:
            from miphys_crystals_v107 import mc_weights
            if s.get('crystalCalibration'):reference=singles
            singles=singles*mc_weights(op,s,m)
    else:
        incident_crystals=crystal and not s.get('empiricalDetectorModel')
        if incident_crystals:
            from miphys_crystals_v107 import endpoint
            actual_response=endpoint(op,s);ideal_response=endpoint(op,s,ideal=True) if s.get('crystalCalibration') else None
            selected=np.arange(len(response.ids));reference=np.zeros(len(selected)) if ideal_response else None
        samples=np.empty(len(selected));yield_=s['countStatisticsModel']['nuclearData']['positronYield']
        for j,idx in enumerate(selected):
            samples[j]=photon_rates(points,weights,c['centers'][idx],c['boreNormals'][c['blocks'][idx]],c['crystalSizeMm'],yield_,transmission,actual_response.channel(idx) if incident_crystals else efficiency)
            if reference is not None:reference[j]=photon_rates(points,weights,c['centers'][idx],c['boreNormals'][c['blocks'][idx]],c['crystalSizeMm'],yield_,transmission,ideal_response.channel(idx))
            if j%8==0 or j==len(selected)-1:
                progress(dict(stage='Singles: independent one-photon quadrature',detectorsDone=j+1,detectorsTotal=len(selected),sourcePoints=len(points),updatedAt=time.time()))
        incident=np.zeros(len(response.ids));singles=incident.copy()
        if incident_crystals:incident[:]=samples
        else:
            for face,idx in zip(faces,response.groups):
                interp=RegularGridInterpolator(tuple(map(np.asarray,face['sampleAxes'])),samples[face['nodes']].reshape(face['shape']),bounds_error=True)
                coords=np.stack(np.meshgrid(*face['axes'],indexing='ij'),-1).reshape(-1,2)
                incident[idx]=interp(coords)
        if s.get('empiricalDetectorModel'):
            from miphys_empirical_detector_v109 import Response
            mc=Response.load(op,s,unit_channels=True)
            ideal_singles=mc.singles(incident)
            if crystal:
                from miphys_crystals_v107 import mc_weights
                singles=ideal_singles*mc_weights(op,s,mc.model)
                if s.get('crystalCalibration'):reference=ideal_singles
            else:singles=ideal_singles
        else:
            for idx,matrix in zip(response.groups,response.matrices): singles[idx]=matrix.dot(incident[idx])
        if incident_crystals:singles*=actual_response.enabled
    if s.get('scatterModel'):
        if standalone:
            audit = json.loads((root/'scatter-report.json').read_bytes())
            inventory = root/'scatter-v123/inventory.json'
            if (audit.get('matchedScatterVersion') != 1 or audit.get('inventorySha256') != psf.digest(inventory)
                    or json.loads(inventory.read_bytes())['singlesSha256'] != psf.digest(root/'scatter-v123/singles.npy')):
                raise ValueError('Unverified matched scatter singles')
        else:
            from miphys_scatter_histories_v123 import Background
            Background(root,response.model)
        scattered=arrays.load(root/'scatter-v123/singles.npy',allow_pickle=False)*yield_
        if scattered.shape!=singles.shape or np.any(scattered<0):raise ValueError('Scattered singles topology mismatch')
        singles+=scattered
    if not np.isfinite(singles).all() or np.any(singles<0): raise ValueError('Invalid singles rates')
    pairs=[(a,b) for b in range(len(faces)) for a in range(b)]
    if standalone and not randoms:
        pairs=[]  # #9 uses the load curves without any #8 additive pair background.
    # Full detector blocks are required, including pairs with no direct-source CSR row.
    size=sum(len(response.groups[a])*len(response.groups[b])*8 for a,b in pairs)
    largest=max((len(response.groups[a])*len(response.groups[b]) for a,b in pairs),default=0)
    if largest*96>s.get('memoryGbPerNode',128)*2**30*.3: raise MemoryError('Randoms face-pair buffers exceed memory budget; increase Run memory')
    needed=size*(4 if s['countStatisticsModel']['settings']['poisson'] else 3)
    if shutil.disk_usage(root).free < needed*1.05: raise ValueError('Insufficient disk for randoms and physical counts: need approximately %.1f GiB'%(needed/2**30))
    folder=root/'randoms-v104';folder.mkdir(exist_ok=True);background=folder/'background';background.mkdir(exist_ok=True)
    save_array(folder/'singles-start-cps.npy',singles);save_array(folder/'singles-before-readout-cps.npy',incident)
    i1,i2=integrals(s['countStatisticsModel']);save_array(folder/'singles-expected-counts.npy',singles*i1)
    with (folder/'singles.csv').open('w',newline='') as f:
        out=csv.writer(f);out.writerow(['detector_id','singles_start_cps','expected_singles_counts'])
        out.writerows(zip(response.ids,singles,singles*i1))
    identity=hashlib.sha256(json.dumps(dict(model=d,countModel=s['countStatisticsModel'],source=source_sha,singles=psf.digest(folder/'singles-start-cps.npy'),projector=psf.digest(op.root/'manifest.json'),readout=response.model,acceptance=c['rule'],implementation=psf.digest(Path(__file__))),sort_keys=True).encode()).hexdigest()
    if not background_only:
        measured=root/'detector-readout';meta=psf.inventory(measured,response.model);old={tuple(v['faces']):v for v in meta['blocks']}
    blocks=[];bg_blocks=[];total=primary=0.;factor=2*d['windowNs']*1e-9*i2/k if s.get('acquisitionPhysics',{}).get('randoms') else 0.
    for j,(a,b) in enumerate(pairs):
        ia,ib=response.groups[a],response.groups[b];name=psf.block_name(a,b)
        # Singles already include readout. Pair acceptance belongs to coincidence processing.
        value=factor*np.outer(singles[ia],singles[ib])*acceptance(c,cfg,ia,ib)
        total+=float(value.sum())
        if not background_only:
            prior=measured/name
            if (a,b) in old:
                if psf.digest(prior)!=old[a,b]['sha256']: raise ValueError('Primary readout checksum mismatch')
                true=arrays.load(prior,allow_pickle=False)
            else: true=np.zeros_like(value)
            if true.shape!=value.shape: raise ValueError('Randoms/readout topology mismatch')
            primary+=float(true.sum())
        save_array(background/name,value);bg_blocks.append(receipt(background,a,b))
        if matched:
            bg_blocks[-1]['dataSha256']=hashlib.sha256(np.ascontiguousarray(value,dtype='<f8')).hexdigest()
        if not background_only:
            save_array(prior,true+value);blocks.append(receipt(measured,a,b))
        progress(dict(stage='Randoms: accepted detector-pair expectations',facePairsDone=j+1,facePairsTotal=len(pairs),updatedAt=time.time()))
    atomic(background/'blocks.json',dict(contract=psf.CONTRACT,model=response.model,identity=identity,blocks=bg_blocks,units='expected random counts / exposureSeconds'))
    if not background_only:
        meta.update(blocks=blocks,inputSum=primary+total,outputSum=primary+total,randomsIdentity=identity)
        atomic(measured/'blocks.json',meta)
    inventory=[]
    arrays.commit()
    for p in sorted(folder.rglob('*')):
        if p.is_file() and p.name!='inventory.json': inventory.append(dict(file=str(p.relative_to(root)),bytes=arrays.size(p),sha256=psf.digest(p)))
    atomic(folder/'inventory.json',dict(files=inventory));ip=folder/'inventory.json'
    audit=dict(contract=CONTRACT,enabled=bool(s.get('acquisitionPhysics',{}).get('randoms')),model=d,identity=identity,inventory=dict(file=str(ip.relative_to(root)),bytes=arrays.size(ip),sha256=psf.digest(ip)),
               sourceFile=source.name,sourcePoints=len(points),detectorSamples=len(selected),detectors=len(singles),
               retainedActivityBq=float(weights.sum()),singlesStartCps=float(singles.sum()),expectedSingles=float(singles.sum()*i1),
               decayIntegralSeconds=i1,randomDecayIntegralSeconds=i2,primaryExpectedCounts=primary*k,randomExpectedCounts=total*k,
               randomEquivalentRateSum=total,randomFraction=total/(primary+total) if primary+total else 0.,
               fullWindowNs=2*d['windowNs'],windowOccupancy=2*d['windowNs']*1e-9*float(singles.sum()),
               acceptance=c['rule'],readout=response.model,energyEfficiency=bool(efficiency),
               correction=d['correction'],limitations=['uncollided annihilation singles only; object-scatter combination rejected','no prompt gamma or intrinsic Lu-176 singles','no dead time, pileup or multiple-window competition','one energy/attenuation center direction per rectangular crystal aperture','source centroids and detector interpolation require convergence checks','same-face pairs excluded','true-coincidence timing acceptance and TOF not modeled','independent-bin Poisson approximation; no shared-single covariance'])
    if s.get('empiricalDetectorModel'):
        audit['empiricalResponseSha256']=s['empiricalDetectorModel']['sha256']
        audit['incidentUnscatteredSinglesStartCps']=float(incident.sum())
    if s.get('scatterModel'):
        audit['scatteredSinglesStartCps']=float(scattered.sum())
        audit['unscatteredSinglesStartCps']=float(singles.sum()-scattered.sum())
        audit['limitations'][0]='one- and two-collision scattered photon singles included regardless of partner detection'
    if directional:
        audit['detectorSampling']='all entrance crystals and all entry bins; finite-face uses four solid-angle sub-apertures per bin'
        audit['limitations'][3]='direction and transmission sampled at each entrance sub-aperture centroid'
        audit['limitations'][4]='source-grid and sub-aperture quadrature require convergence checks'
    if crystal:
        audit['crystalVariation']=True
        audit['detectorSampling']='all physical crystals' if not s.get('empiricalDetectorModel') else ('all physical entrances and subcells' if directional else 'incident grid interpolated before stationary migration and measured-channel weighting')
    if matched:
        projector=s['mergedProjectorV286']
        audit.update(matchedRandomsVersion=1,geometrySha256=projector['geometryManifestSha256'],
                     responseSha256=projector.get('responseManifestSha256'),
                     backgroundManifestSha256=psf.digest(background/'blocks.json'))
    if background_only:
        audit.update(primaryFromAb6=True,primaryExpectedCounts=None,randomFraction=None)
        if standalone and s.get('nativeActivitySha256') and not s.get('positronRangeModel'):
            audit.update(sourceFile=None,nativeActivitySha256=source_sha)
        if rates:
            audit.update(randomBeforeRateCounts=total*k,preLossRandomEquivalentRateSum=total)
            audit['limitations'][2]='pre-loss blocks, grouped survival applied in AB6'
    atomic(root/'randoms-report.json',audit)
    if reference is not None:
        from miphys_crystals_v107 import calibrate
        calibrate(root,s,op,singles,reference)
    return audit

def background(parent,expected_model):
    parent=Path(parent);s=json.loads((parent/'request.json').read_text());validate(s)
    if not s.get('acquisitionPhysics',{}).get('randoms'):raise ValueError('Saved acquisition has no random coincidence component')
    if s.get('rateEffectsModel'):
        from miphys_rate_effects_v105 import background as post_loss_background
        return post_loss_background(parent,expected_model)
    audit=json.loads((parent/'randoms-report.json').read_text())
    if audit.get('contract')!=CONTRACT or audit.get('model')!=s['randomsModel']: raise ValueError('Frozen randoms model mismatch')
    inv=audit['inventory'];ip=parent/inv['file']
    if inv['file']!='randoms-v104/inventory.json' or arrays.size(ip)!=inv['bytes'] or psf.digest(ip)!=inv['sha256']: raise ValueError('Randoms inventory checksum mismatch')
    for entry in json.loads(ip.read_text())['files']:
        p=(parent/entry['file']).resolve()
        if not p.is_relative_to((parent/'randoms-v104').resolve()) or arrays.size(p)!=entry['bytes'] or psf.digest(p)!=entry['sha256']: raise ValueError('Randoms component checksum mismatch')
    folder=parent/'randoms-v104/background';meta=psf.inventory(folder,expected_model);measured=psf.inventory(parent/'detector-readout',expected_model)
    if meta.get('identity')!=audit['identity'] or measured.get('randomsIdentity')!=audit['identity']: raise ValueError('Randoms acquisition identity mismatch')
    if [(x['faces'],x['shape']) for x in meta['blocks']] != [(x['faces'],x['shape']) for x in measured['blocks']]: raise ValueError('Randoms topology mismatch')
    for a,b,x in psf.iter_blocks(folder,verify=True): pass
    return lambda a,b:arrays.load(folder/psf.block_name(a,b),allow_pickle=False),audit
