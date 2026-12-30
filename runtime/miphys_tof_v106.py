"""Count-preserving TOF bins on cached native-voxel coefficients.

Timing uses native voxel centres and detector centres, including for finite-face
and angular caches. Gaussian CDF bin integrals include two explicit tail bins.
The ordinary pair marginal is unchanged; this does not impose a new true timing
acceptance cut. Random differences are uniform in the frozen +/- window.
"""
import csv, hashlib, json, math, shutil, time
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
from scipy.special import ndtr
import miphys_intrinsic_psf_v93 as psf
from miphys_progress_v150 import atomic

CONTRACT='miphys-binned-tof-v106'
C_MM_PS=.299792458
DEFAULTS=dict(timingFwhmPs=214.,binWidthPs=100.,binCount=41)

def settings(raw=None):
    raw={} if raw is None else raw
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS):raise ValueError('Unknown TOF setting')
    s={**DEFAULTS,**raw}
    for key,lo,hi in [('timingFwhmPs',1.,10000.),('binWidthPs',10.,5000.)]:
        if type(s[key]) not in (int,float) or not math.isfinite(s[key]) or not lo<=s[key]<=hi:raise ValueError('Invalid '+key)
        s[key]=float(s[key])
    if type(s['binCount']) is not int or not 1<=s['binCount']<=127 or s['binCount']%2!=1:raise ValueError('TOF finite bin count must be odd, 1–127')
    return s

def freeze(raw,window_ns,directional=False):
    if type(window_ns) not in (int,float) or not math.isfinite(window_ns) or not .05<=window_ns<=50:raise ValueError('TOF random window must be 0.05–50 ns')
    return dict(contract=CONTRACT,settings=settings(raw),randomHalfWindowPs=float(window_ns)*1000,
        sign='delta_t = t_i - t_j; i < j in saved detector order',
        timing='path-specific entrance flight difference in measured detector order; Gaussian coincidence FWHM' if directional else 'native voxel-centre distance difference to detector centres; Gaussian coincidence FWHM',
        tails='separate underflow and overflow bins; no dropped or renormalized Gaussian tail',
        acceptance='preserves existing pair marginal; no additional true-coincidence timing rejection',
        randoms='uniform measured time difference over frozen +/- coincidence window')

def validate(s):
    d=s.get('tofModel')
    directional=s.get('sourceEffectsVersion',0)>=288 and bool(s.get('mergedProjectorV286'))
    if s.get('empiricalDetectorModel'):
        from miphys_empirical_detector_v109 import descriptor
        directional=directional or descriptor(s)['mode']=='directional-v111'
    if not d or d!=freeze(d.get('settings'),d.get('randomHalfWindowPs',0)/1000,directional):raise ValueError('Invalid frozen TOF model')
    if not s.get('acquisitionPhysics',{}).get('tof') or not s.get('countStatisticsModel'):raise ValueError('TOF requires Physical counts')
    if s.get('detectorPsfModel',{}).get('contract')=='miphys-detector-psf-v90':raise ValueError('TOF requires separate detector-count readout, not the legacy image PSF')
    from miphys_count_statistics_v96 import validate as counts_validate
    return counts_validate(s['countStatisticsModel'])

def edges(model):
    s=model['settings'];n=s['binCount'];finite=(np.arange(n+1)-n/2)*s['binWidthPs']
    return np.r_[-np.inf,finite,np.inf]

def bin_probability(mean,lo,hi,sigma):
    a=(lo-np.asarray(mean))/sigma;b=(hi-np.asarray(mean))/sigma
    return np.maximum(np.where(a>=0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a)),0.)

def kernel(mean,model):
    e=edges(model);sigma=model['settings']['timingFwhmPs']/math.sqrt(8*math.log(2))
    return np.stack([bin_probability(mean,a,b,sigma) for a,b in zip(e[:-1],e[1:])],axis=-1)

def random_weights(model):
    e=edges(model);w=model['randomHalfWindowPs']
    return np.maximum(0,np.minimum(e[1:],w)-np.maximum(e[:-1],-w))/(2*w)

def timing_mean(points,first,second):
    return (np.linalg.norm(points-first,axis=-1)-np.linalg.norm(points-second,axis=-1))/C_MM_PS

def entries(op,chunk,pairs,centres):
    """Retain native timing coordinates when reconstruction merges axial voxels."""
    if getattr(op,'factorized',False):
        from miphys_directional_packed_v140 import expanded_blocks
        yield from expanded_blocks(op,chunk,timing=True)
        return
    n=int(chunk['entries']);ptr=op._array(chunk,'indptr.bin','<u8',int(chunk['pairs'])+1)
    vmap=op._array(chunk,'voxel.bin','<u4',n);coeff=op._array(chunk,'length_mm.bin','<f8',n)
    if ptr[0]!=0 or ptr[-1]!=n or np.any(ptr[1:]<ptr[:-1]):raise ValueError('Invalid TOF CSR offsets')
    cfg=op.manifest['configuration'];dims=np.asarray(cfg['grid']);step=np.asarray(cfg['fovMm'])/dims;low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2
    directional=op.manifest.get('directionalDetectorOperator')
    if directional and not directional.get('timing'):
        raise ValueError('Directional TOF requires a derived projector with path-specific entrance timing')
    delays=op._array(chunk,'arrival_ps.bin','<f8',n) if directional else None
    plane=op.nx*op.ny
    for begin in range(0,n,65536):
        stop=min(n,begin+65536);v=np.asarray(vmap[begin:stop],dtype=np.int64);z=v//plane
        if np.any(v<0) or np.any(v>=op.nx*op.ny*op.nz):raise ValueError('Invalid TOF native voxel')
        keep=(z>=op.start)&(z<op.stop)
        row=(np.searchsorted(ptr,np.arange(begin,stop,dtype=np.uint64),side='right')-1)[keep];v=v[keep];z=z[keep]
        coef=np.asarray(coeff[begin:stop])[keep]*op.coefficient_scale
        if not np.isfinite(coef).all() or np.any(coef<0):raise ValueError('Invalid TOF coefficient')
        xyz=np.column_stack((v%op.nx,v//op.nx%op.ny,z));points=low+(xyz+.5)*step
        if delays is None:
            endpoints=pairs[row];mean=timing_mean(points,centres[endpoints[:,0]],centres[endpoints[:,1]])
        else:
            mean=np.asarray(delays[begin:stop])[keep]
            if not np.isfinite(mean).all():raise ValueError('Nonfinite directional arrival time')
        col=((z-op.start)//op.factor)*plane+v%plane
        yield row,col,coef,mean

def project(op,chunk,pairs,centres,model,image=None,values=None,out=None):
    if getattr(op,'post_response_v290',False):return op.project(chunk,image=image,values=values,out=out,timing=model)
    if getattr(op,'transport_v288',False):return op.project(chunk,image=image,values=values,out=out,timing=model)
    if getattr(op,'factorized',False):
        from miphys_directional_projector_v149 import project as packed_project
        return packed_project(op,chunk,image=image,values=values,out=out,timing=model)
    nbin=model['settings']['binCount']+2;e=edges(model);sigma=model['settings']['timingFwhmPs']/math.sqrt(8*math.log(2))
    if (image is None)==(values is None):raise ValueError('Choose TOF forward or backprojection')
    if image is not None:
        if np.shape(image)!=op.shape:raise ValueError('TOF image shape mismatch')
        result=np.zeros((int(chunk['pairs']),nbin));x=np.asarray(image).ravel()
    else:
        if np.shape(values)!=(int(chunk['pairs']),nbin):raise ValueError('TOF data shape mismatch')
        result=np.zeros(op.shape) if out is None else out
    for row,col,w,mean in entries(op,chunk,pairs,centres):
        accumulator=np.zeros(len(row)) if values is not None else None
        for b,(lo,hi) in enumerate(zip(e[:-1],e[1:])):
            p=bin_probability(mean,lo,hi,sigma)
            if image is not None:np.add.at(result[:,b],row,w*x[col]*p)
            else:accumulator+=values[row,b]*p
        if values is not None:np.add.at(result.ravel(),col,w*accumulator)
    return result

def extract(op,chunk,response,folder,nbin):
    p=psf.pairs(op,chunk);a,b,ii,jj=response.split(p);out=np.zeros((len(p),nbin))
    for aa,bb in set(zip(a.tolist(),b.tolist())):
        mask=(a==aa)&(b==bb)
        for t in range(nbin):
            path=Path(folder)/('%03d'%t)/psf.block_name(aa,bb)
            if not arrays.exists(path):continue  # Other OSEM subsets have zero contribution.
            x=arrays.load(path,mmap_mode='r',allow_pickle=False)
            out[mask,t]=x[ii[mask],jj[mask]]
    return out

def bounded_workers(s,op,workers,model):
    largest=max(int(c['pairs']) for c in op.chunks);n=model['settings']['binCount']+2
    per_worker=largest*n*32+96*65536+np.prod(op.shape)*24
    available=s.get('memoryGbPerNode',128)*2**30*.45
    if per_worker>available:raise MemoryError('TOF chunk buffers exceed per-node memory; increase Run memory or use fewer bins')
    return max(1,min(workers,int(available//per_worker)))

@progress_io.stage('Time of flight')
@arrays.transaction
def acquisition(root,s,op,workers):
    import concurrent.futures as cf,multiprocessing as mp
    import run_cached_web as native
    from miphys_intrinsic_pipeline_v93 import detector_model
    from miphys_count_statistics_v96 import rng
    root=Path(root);k=validate(s);model=s['tofModel'];nbin=model['settings']['binCount']+2
    if op.manifest['configuration'].get('endpointPsf'):raise ValueError('TOF requires a geometric projector without embedded endpoint PSF')
    empirical=None
    if s.get('empiricalDetectorModel') and not op.manifest.get('directionalDetectorOperator'):
        from miphys_empirical_detector_v109 import Response,pack as mc_pack
        empirical=Response.load(op,s)
    response=psf.Response.load(op.root,detector_model(s));meta=psf.inventory(root/'detector-readout',response.model)
    block_bytes=sum(int(np.prod(v['shape']))*8 for v in meta['blocks']);latent_bytes=sum(int(v['pairs']) for v in op.chunks)*nbin*8
    # Data + expected TOF counts; noise-off data aliases the expectation directory.
    poisson=s['countStatisticsModel']['settings']['poisson'];needed=block_bytes*(nbin*(2 if poisson else 1)+4)+latent_bytes
    if empirical:needed+=2*empirical.pair_plane_bytes()
    if shutil.disk_usage(root).free<needed*1.05:raise ValueError('TOF needs approximately %.1f GiB additional disk; reduce bin count or use a larger allocation'%(needed/2**30))
    workers=bounded_workers(s,op,workers,model);folder=root/'tof-v106';folder.mkdir(exist_ok=True)
    resources_path=root/'execution-resources.json'
    if resources_path.exists() and getattr(op,'_cpu257',None) is not None:
        resources=json.loads(resources_path.read_text());cpus=resources['allocatedCpusPerNode']
        resources.update(workersPerNode=workers,readersPerNode=min(8,workers),nativeThreadsPerWorker=cpus//workers,nativeThreadsExtraWorkers=cpus%workers)
        atomic(resources_path,resources)
    for name in ('expected','measured','remaining','marginal-check'): (folder/name).mkdir(exist_ok=True)
    source=next((root/name for name in ('detector-source.npy','photon-source.npy','annihilation-source.npy','truth.npy') if arrays.exists(root/name)))
    arrays.save(root/'intrinsic-current.npy',arrays.load(source));(root/'intrinsic-latent').mkdir(exist_ok=True)
    profile_folder=root/'tof-cache-profiles-v272'
    if profile_folder.exists():
        for old in profile_folder.glob('*.json'):old.unlink()
    print('TOF cache v272: completed primary chunks retained for retry/reuse; up to %.2f GiB additional checkpoint storage'%(latent_bytes/2**30),flush=True)
    atomic(root/'intrinsic-command.json',dict(native=True,subsets=1,subset=0,tofModel=model,cachePrimaryTofV272=True,progress=dict(stage='TOF timing-bin forward projection')))
    atomic(root/'progress.json',dict(stage='TOF timing-bin forward projection',updatedAt=time.time()))
    if s.get('nodes',1)>1:
        from miphys_acquisition_cluster_v1 import forward
        forward(root,s,op,workers,mode='intrinsic_forward')
    else:
        ctx=mp.get_context('spawn');gate=ctx.BoundedSemaphore(min(8,workers));counts=ctx.Array('q',workers);native.OP=op;native.COUNTS=counts;native.ROOT=root
        with arrays.Collector(ctx) as collector, cf.ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=native.init,initargs=(str(root),gate,counts,collector.queue,collector.failed)) as pool:
            native.COLLECTOR=collector
            native.phase(pool,'intrinsic_forward',[list(range(j,len(op.chunks),workers)) for j in range(workers)])
    from miphys_tof_kernel_cache_v273 import summarize
    summarize(root,len(op.chunks),force=True)
    from miphys_cpu_recipe_store_v253 import atomic as cache_atomic
    profiles=[json.loads(p.read_text()) for p in (root/'tof-cache-profiles-v272').glob('*.json')]
    cache_atomic(root/'tof-cache-report-v272.json',dict(contract='miphys-tof-primary-cache-v272',chunksReused=sum(p['chunksReused'] for p in profiles),chunksBuilt=sum(p['chunksBuilt'] for p in profiles),scope='Exact primary timing-bin projection before downstream readout, scatter, count statistics, randoms and rate processing; completed chunks survive interruption.'))
    rate=None;random=None
    if s.get('rateEffectsModel'):
        from miphys_rate_effects_v105 import load
        rate,random,_=load(root,response.model)
    elif s.get('acquisitionPhysics',{}).get('randoms'):
        from miphys_randoms_v104 import background
        random,_=background(root,response.model)
    scatter=None
    if s.get('scatterModel'):
        from miphys_scatter_histories_v123 import Background
        scatter=Background(root,response.model)
    weights=random_weights(model);audit=json.loads((root/'count-statistics.json').read_text());reports=[];inventory=[];total_expected=total_measured=0.
    for a,b,x in psf.iter_blocks(root/'detector-readout'):
        name=psf.block_name(a,b);mu=arrays.load(root/'count-statistics-v96/expected'/name,allow_pickle=False)
        measured=arrays.load(root/audit['measuredDirectory']/name,allow_pickle=False)
        arrays.save(folder/'remaining'/name,mu);arrays.save(folder/'marginal-check'/name,measured)
    for t in range(nbin):
        temp=folder/'primary-plane'
        if arrays.exists(temp):arrays.remove_tree(temp)
        temp.mkdir()
        progress=lambda p:atomic(root/'progress.json',{**p,'tofBin':t+1,'tofBins':nbin,'updatedAt':time.time()})
        budget=int(s.get('memoryGbPerNode',128)*2**30*.35)
        if empirical:mc_pack(op,empirical,root/'intrinsic-latent',temp,progress,budget,timing_bin=t,timing_bins=nbin)
        else:psf.pack(op,response,root/'intrinsic-latent',temp,progress,budget=budget,timing_bin=t)
        exp=folder/'expected'/('%03d'%t);data=folder/('measured' if poisson else 'expected')/('%03d'%t);exp.mkdir(exist_ok=True);data.mkdir(exist_ok=True)
        e_sum=m_sum=0.
        for item in meta['blocks']:
            a,b=item['faces'];name=item['file'];path=temp/name
            mu=arrays.load(path,allow_pickle=False) if arrays.exists(path) else np.zeros(item['shape'])
            if s.get('crystalModel') and not s.get('empiricalDetectorModel'):
                from miphys_crystals_v107 import mask
                mu*=mask(op,s,response,a,b)
            if scatter:mu+=scatter.plane(a,b,t)
            if rate:mu*=rate(a,b)
            if random:mu+=random(a,b)*weights[t]
            mu*=k
            remain=arrays.load(folder/'remaining'/name,allow_pickle=False);unassigned=arrays.load(folder/'marginal-check'/name,allow_pickle=False)
            tolerance=2e-10*np.maximum(1,arrays.load(root/'count-statistics-v96/expected'/name,allow_pickle=False))
            if np.any(mu>remain+tolerance):raise ValueError('TOF expectation exceeds saved pair marginal')
            if t==nbin-1:
                if np.any(np.abs(mu-remain)>tolerance):raise ValueError('TOF sum does not match saved non-TOF expectation')
                mu=np.maximum(remain,0.)
            mu=np.minimum(np.maximum(mu,0.),np.maximum(remain,0.))
            if poisson:
                if t==nbin-1:y=unassigned
                else:
                    prob=np.divide(mu,remain,out=np.zeros_like(mu),where=remain>0)
                    y=rng(s['countStatisticsModel']['settings']['seed'],'tof-v106:%d:%d:%d'%(a,b,t)).binomial(unassigned.astype(np.int64),np.clip(prob,0,1))
            else:y=mu
            arrays.save(exp/name,mu)
            if poisson:arrays.save(data/name,y)
            arrays.save(folder/'remaining'/name,np.maximum(remain-mu,0.));arrays.save(folder/'marginal-check'/name,unassigned-y)
            e_sum+=float(mu.sum());m_sum+=float(y.sum())
            for p in set((exp/name,data/name)):inventory.append(dict(file=str(p.relative_to(root)),bytes=arrays.size(p),sha256=psf.digest(p)))
        reports.append(dict(bin=t,kind='underflow' if t==0 else 'overflow' if t==nbin-1 else 'finite',expectedCounts=e_sum,measuredCounts=m_sum));total_expected+=e_sum;total_measured+=m_sum
        atomic(root/'progress.json',dict(stage='TOF counts and timing-bin publication',tofBin=t+1,tofBins=nbin,updatedAt=time.time()))
    for item in meta['blocks']:
        residual=arrays.load(folder/'marginal-check'/item['file'])
        if poisson and np.any(residual):raise ValueError('TOF sampled marginal changed')
    for name in ('remaining','marginal-check','primary-plane'):arrays.remove_tree(folder/name)
    arrays.remove_tree(root/'intrinsic-latent');(root/'intrinsic-command.json').unlink(missing_ok=True);(root/'intrinsic-current.npy').unlink(missing_ok=True)
    e=edges(model);metadata=dict(contract=CONTRACT,model=model,shape='one face-pair matrix per timing bin',units='coincidence counts',bins=nbin,finiteEdgesPs=e[1:-1].tolist(),tailBins=[0,nbin-1],randomBinWeights=weights.tolist(),blocks=meta['blocks'],measuredDirectory=str((folder/('measured' if poisson else 'expected')).relative_to(root)))
    atomic(folder/'bins.json',metadata);inventory.append(dict(file='tof-v106/bins.json',bytes=arrays.size(folder/'bins.json'),sha256=psf.digest(folder/'bins.json')))
    with (folder/'bin-totals.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(reports[0]));writer.writeheader();writer.writerows(reports)
    atomic(folder/'inventory.json',dict(files=inventory));ip=folder/'inventory.json'
    identity=hashlib.sha256(json.dumps(dict(model=model,countModel=s['countStatisticsModel'],inventory=psf.digest(ip),implementation=psf.digest(Path(__file__))),sort_keys=True).encode()).hexdigest()
    report=dict(contract=CONTRACT,model=model,identity=identity,acquisitionRequestSha256=psf.digest(root/'request.json'),inventory=dict(file='tof-v106/inventory.json',bytes=arrays.size(ip),sha256=psf.digest(ip)),bins=reports,expectedCounts=total_expected,measuredCounts=total_measured,tailExpectedCounts=reports[0]['expectedCounts']+reports[-1]['expectedCounts'],pairMarginal='existing count-statistics and detector-readout data; conserved by conditional multinomial splitting',rng='Philox conditional binomials; independent Poisson timing bins when pair marginal is Poisson',spatialFwhmMm=C_MM_PS*model['settings']['timingFwhmPs']/2,workersPerNode=workers,additionalDiskUpperBoundBytes=int(needed),limitations=['voxel-centre timing factorization of cached finite-face/angular coefficients','residual readout reassigns channels without changing the latent timing bin','Gaussian/source-blur approximations also affect timing coordinates','no scattered-path timing, timing offsets, DOI timing or non-Gaussian tails','tail bins preserve counts; no new true timing-window cut'])
    if op.manifest.get('directionalDetectorOperator'):
        report['limitations'][0]='Midpoint timing within each collinear voxel chord and quadrature sampling for material angular paths'
        report['detectorTiming']='Signed entrance flight difference for each contributing path before migration; collinear chord midpoint or material angular vertex.'
    if empirical:report['detectorTiming']='Timing at the incident crystal centres; stationary MC migration exchanges signed timing bins when measured endpoint order reverses. No detector-transit delay.'
    if scatter:report['limitations']=[x.replace('no scattered-path timing, timing offsets, DOI timing or non-Gaussian tails','scattered flight lengths included; no timing offsets, DOI timing or non-Gaussian tails') for x in report['limitations']]
    if op.manifest.get('savedTimingOperator'):
        report['savedTimingOperator']=op.manifest['savedTimingOperator']
        report['limitations'][0]='Conditional timing on merged G; uniform emission in each saved native segment, Gaussian bin integrals; pair-averaged attenuation does not retain path-transmission correlation'
        report['detectorTiming']='Saved entrance-path flight intervals; compact directional response follows incident timing, reversing bins on measured detector-order swaps. No detector-transit delay.'
    atomic(root/'tof-report.json',report)
    return report

def load(parent,expected_model):
    parent=Path(parent);s=json.loads((parent/'request.json').read_text());k=validate(s)
    report=json.loads((parent/'tof-report.json').read_text())
    if report.get('contract')!=CONTRACT or report.get('model')!=s['tofModel']:raise ValueError('TOF acquisition model mismatch')
    if report.get('acquisitionRequestSha256')!=psf.digest(parent/'request.json'):raise ValueError('TOF acquisition request identity mismatch')
    inv=report['inventory'];ip=parent/inv['file']
    if inv['file']!='tof-v106/inventory.json' or arrays.size(ip)!=inv['bytes'] or psf.digest(ip)!=inv['sha256']:raise ValueError('TOF inventory checksum mismatch')
    for v in json.loads(ip.read_text())['files']:
        p=(parent/v['file']).resolve()
        if not p.is_relative_to((parent/'tof-v106').resolve()) or arrays.size(p)!=v['bytes'] or psf.digest(p)!=v['sha256']:raise ValueError('TOF dataset checksum mismatch')
    meta=json.loads((parent/'tof-v106/bins.json').read_text());measured=psf.inventory(parent/'detector-readout',expected_model)
    if meta.get('model')!=s['tofModel'] or [(v['faces'],v['shape']) for v in meta['blocks']]!=[(v['faces'],v['shape']) for v in measured['blocks']]:raise ValueError('TOF readout topology mismatch')
    folder=(parent/meta['measuredDirectory']).resolve()
    if not folder.is_relative_to((parent/'tof-v106').resolve()):raise ValueError('Invalid TOF data path')
    def data(a,b,t):
        v=arrays.load(folder/('%03d'%t)/psf.block_name(a,b),allow_pickle=False)
        if not np.isfinite(v).all() or np.any(v<0):raise ValueError('Invalid TOF counts')
        return v/k
    return data,report
