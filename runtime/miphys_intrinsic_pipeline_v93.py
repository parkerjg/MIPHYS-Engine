"""Execution bridge for independent detector-count response and matched OSEM."""
import hashlib,json,time,fcntl,shutil
from pathlib import Path
from miphys_native_bootstrap_v215 import restore as _restore_native_runtime
_restore_native_runtime()
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
import miphys_intrinsic_psf_v93 as psf

def atomic(path,data):
    if progress_io.publish(path,data):return
    arrays.commit()
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,allow_nan=False));arrays.replace(temp,path)

def source(request):
    s=request
    if s.get('kind')!='acquisition':s=json.loads((Path(s['acquisition'])/'request.json').read_text())
    return s

def detector_model(request):
    from miphys_scatter_pipeline_v94 import response_model
    return response_model(source(request))

def active(request):
    if request.get('mergedProjectorV286'):return True
    from miphys_scatter_pipeline_v94 import active as scatter_active
    return psf.descriptor(source(request)) is not None or scatter_active(source(request)) or bool(source(request).get('energyEfficiencyModel')) or bool(source(request).get('randomsModel')) or bool(source(request).get('tofModel')) or bool(source(request).get('crystalModel')) or bool(source(request).get('empiricalDetectorModel'))

def subset_image_update(image,numerator,sensitivity,*,preserve_positive):
    """OSEM with a half step only at the zero boundary (v160).

    A subset with no positive observations through a voxel can have numerator=0
    even when another subset needs that voxel. An exact multiplicative zero is
    irreversible. For multi-subset OSEM, move halfway toward that zero instead.
    This is a coordinate-wise generalized-EM step: for numerator=0 the subset
    surrogate is -sensitivity*x, so the decrease still improves that surrogate.
    It is not an activity/prediction floor and does not change measured data.
    Normal finite positive updates retain the original operation order exactly.

    Exponent scaling recovers representable x*n/s when the intermediate n/s
    underflows or overflows. True product underflow uses the same boundary rule;
    true overflow and invalid inputs remain errors. No global OSEM convergence
    or protection from every possible forward-projection underflow is implied.
    """
    image=np.asarray(image);numerator=np.asarray(numerator);sensitivity=np.asarray(sensitivity)
    if any(a.shape!=image.shape or a.dtype!=np.dtype('float64') for a in (image,numerator,sensitivity)):
        raise ValueError('OSEM update requires matching float64 image, numerator and sensitivity')
    if any(not np.isfinite(a).all() or np.any(a<0) for a in (image,numerator,sensitivity)):
        raise ValueError('Invalid OSEM update input; no image update committed')
    observed=sensitivity>0
    with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
        factor=np.divide(numerator,sensitivity,out=np.ones_like(image),where=observed)
        result=image*factor
    # A zero image times an overflowing intermediate ratio is still zero.
    result[image==0]=0.
    repair=(image>0)&(numerator>0)&observed&((factor==0)|~np.isfinite(factor)|(result==0)|~np.isfinite(result))
    repaired=int(np.count_nonzero(repair))
    if repaired:
        x,xe=np.frexp(image[repair]);n,ne=np.frexp(numerator[repair]);s,se=np.frexp(sensitivity[repair])
        with np.errstate(over='ignore',under='ignore'):
            result[repair]=np.ldexp((x*n)/s,xe+ne-se)
    boundary=(image>0)&observed&(result==0) if preserve_positive else np.zeros(image.shape,dtype=bool)
    guarded=int(np.count_nonzero(boundary));retained=0
    if guarded:
        old=image[boundary]
        with np.errstate(under='ignore'):half=old*.5
        at_limit=half==0;retained=int(np.count_nonzero(at_limit))
        half[at_limit]=old[at_limit]
        result[boundary]=half
    if not np.isfinite(result).all() or np.any(result<0):
        raise ValueError('Invalid intrinsic OSEM result; no image update committed')
    return result,dict(contract='miphys-osem-boundary-update-v160',guardedVoxels=guarded,
        zeroNumeratorVoxels=int(np.count_nonzero(boundary&(numerator==0))),
        productUnderflowVoxels=int(np.count_nonzero(boundary&(numerator>0))),
        rescaledProducts=repaired,retainedAtFloat64Limit=retained)

@progress_io.stage('Detector readout')
def acquisition(root,s,op):
    root=Path(root);model=detector_model(s);response=psf.Response.load(op.root,model)
    directional=op.manifest.get('directionalDetectorOperator')
    if s.get('empiricalDetectorModel') and not directional:
        from miphys_empirical_detector_v109 import Response,pack
        empirical=Response.load(op,s)
        meta=pack(op,empirical,root/'projection',root/'detector-readout',lambda p:atomic(root/'progress.json',{**p,'updatedAt':time.time()}),budget=int(s.get('memoryGbPerNode',128)*2**30*.4))
        atomic(root/'empirical-detector-report.json',dict(contract=empirical.model['contract'],model=s['empiricalDetectorModel'],inputSum=meta['inputSum'],outputSum=meta['outputSum'],lostSum=meta['inputSum']-meta['outputSum'],endpointSurvivalRange=[float(empirical.survival.min()),float(empirical.survival.max())],approximation=empirical.model['approximation'],responseBeforeNoise=True))
    else:
        meta=psf.pack(op,response,root/'projection',root/'detector-readout',
            lambda p:atomic(root/'progress.json',{**p,'updatedAt':time.time()}),budget=int(s.get('memoryGbPerNode',128)*2**30*.4))
    if directional and s.get('empiricalDetectorModel'):
        from miphys_empirical_detector_v109 import descriptor
        meta['empiricalDetector']=descriptor(s);atomic(root/'detector-readout'/'blocks.json',meta)
        atomic(root/'empirical-detector-report.json',dict(contract='miphys-post-projection-response-v290' if getattr(op,'post_response_v290',False) else 'miphys-conditional-transport-v288' if getattr(op,'transport_v288',False) else 'miphys-merged-response-v286' if getattr(op,'merged_v286',False) else 'miphys-directional-projector-v111',modelSha256=s['empiricalDetectorModel']['sha256'],operator=str(op.root),outputSum=meta['outputSum'],responseBeforeNoise=True,referenceSurface='crystal entrance face',coverage='strict bounded interpolation; face rotation only',approximation=op.description()['approximation'] if getattr(op,'merged_v286',False) else descriptor(s)['approximation']))
    atomic(root/'detector-psf.json',dict(enabled=psf.descriptor(s) is not None,model=model,inputSum=meta['inputSum'],outputSum=meta['outputSum'],
        location='after projection, before counting noise',readoutBlocks=len(meta['blocks']),
        rawProjection='projection/*.npy retains pre-readout geometric pair values',measuredProjection='detector-readout/blocks.json'))

def configure_native(native,root):
    """Called in each spawned/rank worker after normal photon-operator init."""
    path=Path(root)/'intrinsic-command.json'
    if arrays.exists(path):
        command=json.loads(path.read_text())
        if command.get('native'):
            from miphys_gaussian_noncollinearity_v82 import resolve
            request=json.loads((Path(root)/'request.json').read_text())
            native.OP=resolve(request,selection={'start_native':0})

def worker(native,task):
    mode,group,indices=task;root=native.ROOT;op=native.OP
    request=json.loads((root/'request.json').read_text());cmd=json.loads((root/'intrinsic-command.json').read_text())
    response=psf.Response.load(op.root,detector_model(request))
    subset_weights=None
    if cmd.get('empiricalSubset') and mode!='intrinsic_back':
        from miphys_empirical_detector_v109 import SubsetWeights
        if not hasattr(native,'MC_SUBSET_WEIGHTS'):native.MC_SUBSET_WEIGHTS=SubsetWeights.load(root/'mc-endpoint-weights.npz')
        subset_weights=native.MC_SUBSET_WEIGHTS
    face_support=subset_weights.support(cmd['subsets'],cmd['subset']) if subset_weights and mode=='intrinsic_forward' else None
    timing=cmd.get('tofModel')
    if timing:
        from miphys_tof_v106 import project as tof_project,extract as tof_extract
        with arrays.load(op.root/'detectors.npz',allow_pickle=False) as det:centres=det['centers_mm']
    out=np.zeros(op.shape);x=arrays.load(root/'intrinsic-current.npy',allow_pickle=False) if mode=='intrinsic_forward' else None
    from miphys_attenuation_v66 import ensure_chunk
    import miphys_streaming_v61 as streaming
    cache=None
    if timing and mode=='intrinsic_forward' and cmd.get('cachePrimaryTofV272'):
        from miphys_tof_cache_v272 import Cache,stage_identity
        cache=Cache(Path(request['cache'])/'tof-primary-cache-v272',stage_identity(op,x,timing,request,cmd))
    for completed,i in enumerate(indices,1):
        from contextlib import nullcontext
        shape=(int(op.chunks[i]['pairs']),timing['settings']['binCount']+2) if cache else None
        with cache.chunk(i,shape) if cache else nullcontext(None) as cached:
            if cached is not None:
                native.save_projection((native.PROJECTION_ROOT or root/'intrinsic-latent')/('%06d.npy'%i),cached)
            else:
                c=op.chunks[i];ensure_chunk(op,c);p=psf.pairs(op,c);a,b,ii,jj=response.split(p)
                from miphys_energy_efficiency_v95 import pair_factors
                efficiency=pair_factors(op,c,request)
                weights=subset_weights.rows(a,b,ii,jj,cmd['subsets'],cmd['subset']) if subset_weights and mode=='intrinsic_sensitivity' and not cmd.get('weightedEmpirical') else None
                mask=(face_support[a,b] if face_support is not None else psf.subset(a,b,cmd['subsets'])==cmd['subset'])
                values=np.zeros((len(p),timing['settings']['binCount']+2)) if timing and mode!='intrinsic_sensitivity' else np.zeros(len(p))
                if mode=='intrinsic_sensitivity':
                    values=weights if weights is not None else mask.astype(float)
                    if cmd.get('weightedEmpirical'):
                        values=psf.extract(op,c,response,root/'mc-rate-sensitivity')
                    elif request.get('corrections',{}).get('rateEffects') or request.get('corrections',{}).get('crystalNormalization'):values*=psf.extract(op,c,response,root/'rate-sensitivity-back')
                elif mode=='intrinsic_back':values=tof_extract(op,c,response,root/cmd['backFolder'],timing['settings']['binCount']+2) if timing else psf.extract(op,c,response,root/cmd['backFolder'])
                info=streaming.row_info(op,c,y=mask.astype(float) if mode=='intrinsic_forward' else values.sum(axis=1) if values.ndim==2 else values,gate=native.READERS,timing=bool(timing))
                for data in streaming.batches(c,info):
                    rows=data['rowIndices']
                    with streaming.resident(op,data):
                        factor=efficiency[rows] if efficiency is not None else 1.
                        if timing and mode!='intrinsic_sensitivity':
                            if mode=='intrinsic_forward':values[rows]=tof_project(op,data['chunk'],p[rows],centres,timing,image=x)*mask[rows,None]*(factor[:,None] if isinstance(factor,np.ndarray) else factor)
                            else:tof_project(op,data['chunk'],p[rows],centres,timing,values=values[rows]*(factor[:,None] if isinstance(factor,np.ndarray) else factor),out=out)
                        elif mode=='intrinsic_forward':values[rows]=op.forward_chunk(x,data['chunk'])*mask[rows]*factor
                        else:op.back_chunk(values[rows]*factor,data['chunk'],out)
                if mode=='intrinsic_forward':
                    if cmd.get('subsetLatentStorageVersion',0)==199:
                        if timing or cmd.get('empiricalSubset') or not op.manifest.get('directionalDetectorOperator'):
                            raise ValueError('v199 requires non-TOF directional measured subsets')
                        from miphys_subset_latent_v199 import encode as encode_subset
                        values=encode_subset(values,p,response,i,cmd['subsets'],cmd['subset'])
                    if cache:cache.save(i,values)
                    native.save_projection((native.PROJECTION_ROOT or root/'intrinsic-latent')/('%06d.npy'%i),values)
        if cache:cache.report(root)
        from miphys_directional_projector_v149 import report as projection_report
        projection_report(op,root)
        with native.COUNTS.get_lock():native.COUNTS[group]=completed
    return out

@arrays.transaction
def reconstruct(root,s,op,workers):
    from contextlib import ExitStack
    with ExitStack() as resources:
        return _reconstruct(root,s,op,workers,resources)

def _reconstruct(root,s,op,workers,resources):
    import run_cached_web as native
    from cached_corrections import model,has_blur,blur,transpose,expand,reduce
    from miphys_gaussian_noncollinearity_v82 import resolve
    from miphys_intrinsic_checkpoint_v131 import Checkpoint,Timings,identity as checkpoint_identity,save_image
    preparation=bool(s.get('sensitivityPreparationV274'))
    if preparation:
        from miphys_sensitivity_preparation_v274 import validate
        validate(s)
    root=Path(root);parent=Path(s['acquisition']);d=detector_model(s);response=psf.Response.load(op.root,d)
    timings=Timings(root)
    m=model(s,op);use_blur=has_blur(m);work_op=resolve(s,selection={'start_native':0}) if use_blur else op
    if use_blur and getattr(op,'_cpu257',None) is not None:
        from miphys_directional_cpu_v257 import attach
        attach(work_op,root)  # Include the shared kernel in native-grid sensitivity identity.
    if not preparation:
        with timings.stage('Readout verification and checksums'):
            psf.inventory(parent/'detector-readout',d)
            for a,b,y in psf.iter_blocks(parent/'detector-readout',verify=True):
                if a>=len(response.groups) or b>=len(response.groups) or y.shape!=(len(response.groups[a]),len(response.groups[b])):raise ValueError('Saved readout detector topology mismatch')
    empirical=None
    if source(s).get('empiricalDetectorModel'):
        from miphys_empirical_detector_v109 import Response as EmpiricalResponse,validate as validate_empirical,SubsetWeights
        validate_empirical(s)
        if not preparation and psf.inventory(parent/'detector-readout').get('empiricalDetector')!=validate_empirical(s):raise ValueError('Saved MC readout model mismatch')
        if s.get('corrections',{}).get('empiricalDetector') and not op.manifest.get('directionalDetectorOperator'):
            empirical=EmpiricalResponse.load(op,s)
            SubsetWeights.from_response(empirical).save(root/'mc-endpoint-weights.npz')
    correction_parent=parent;random_factor=1.
    if s.get('mcAbsolute'):
        from miphys_mc_absolute_v346 import correction_reference
        correction_parent,random_factor=correction_reference(parent)
    additive=None;scatter_audit=None
    if s.get('corrections',{}).get('scatter'):
        from miphys_scatter_pipeline_v94 import background
        additive,scatter_audit=background(correction_parent,d)
        if s.get('mcAbsolute'):scatter_audit=dict(scatter_audit,correction='Independent frozen native scatter expectation (not MC truth)')
    random_additive=None;random_audit=None
    if s.get('corrections',{}).get('randoms'):
        from miphys_randoms_v104 import background as random_background
        random_additive,random_audit=random_background(correction_parent,d)
        if s.get('mcAbsolute'):
            base_random=random_additive
            random_additive=lambda a,b:base_random(a,b)*random_factor
            random_audit=dict(random_audit,stationaryFactor=random_factor,correction='Independent frozen native random expectation; stationary adjustment only without rate effects (not MC truth)')
    corrected=bool(s.get('corrections',{}).get('detectorPsf'))
    rate_multiplier=None;rate_audit=None
    if s.get('corrections',{}).get('rateEffects'):
        from miphys_rate_effects_v105 import load as load_rate
        rate_multiplier,_,rate_audit=load_rate(correction_parent,d)
        if s.get('mcAbsolute'):rate_audit=dict(rate_audit,correction='Independent frozen native rate expectation, not reapplied to measured MC data')
    crystal_audit=None
    if s.get('corrections',{}).get('crystalNormalization'):
        from miphys_crystals_v107 import normalization,mask
        factors=normalization(op,s);previous=rate_multiplier
        if source(s).get('empiricalDetectorModel'):
            from miphys_crystals_v107 import state
            factors=factors*state(op,s)[2]
            def rate_multiplier(a,b):
                diagonal=np.outer(factors[response.groups[a]],factors[response.groups[b]])
                return diagonal*previous(a,b) if previous else diagonal
        else:
            rate_multiplier=lambda a,b:mask(op,s,response,a,b)*(previous(a,b) if previous else 1.)
        crystal_audit=s['crystalNormalization']
    if rate_multiplier and empirical is None:
        folder=root/'rate-sensitivity-back';folder.mkdir(exist_ok=True)
        for a,b,y in psf.iter_blocks(parent/'detector-readout'):
            f=rate_multiplier(a,b)
            arrays.save(folder/psf.block_name(a,b),response.apply(a,b,f,transpose=True) if corrected else f)
    timing=None;timing_data=None;timing_audit=None
    if s.get('corrections',{}).get('tof'):
        from miphys_tof_v106 import load as load_tof,random_weights,bounded_workers
        if s.get('mcAbsolute'):
            from miphys_mc_absolute_v346 import load_measured_tof
            timing_data,timing_audit=load_measured_tof(parent,s['tofModel'])
        else:timing_data,timing_audit=load_tof(parent,d)
        timing=timing_audit['model']
        if s.get('tofModel')!=timing:raise ValueError('Reconstruction TOF model differs from acquisition')
        workers=bounded_workers(s,work_op,workers,timing)
        nbin=timing['settings']['binCount']+2
        pair_bytes=sum(int(np.prod(v['shape']))*8 for v in psf.inventory(parent/'detector-readout')['blocks'])
        latent_bytes=sum(int(v['pairs']) for v in work_op.chunks)*nbin*8
        needed=2*nbin*pair_bytes+latent_bytes
        if empirical:
            # Measured ratios stay readable until every mirrored latent adjoint plane is complete.
            needed+=(nbin+2)*empirical.pair_plane_bytes()
        if shutil.disk_usage(root).free<needed*1.05:raise ValueError('TOF reconstruction needs approximately %.1f GiB temporary disk space'%(needed/2**30))
    audit_requested=s.get('reportUnsupportedMcBins',False)
    if type(audit_requested) is not bool or (audit_requested and ((source(s).get('kind')!='acquisition' and not source(s).get('mcAbsolute')) or not source(s).get('empiricalDetectorModel') or s['corrections'].get('empiricalDetector'))):
        raise ValueError('Measured-bin exclusion requires an acquisition with #12 and its reconstruction correction off')
    bins=range(timing['settings']['binCount']+2) if timing else [None]
    timing_random=random_weights(timing) if timing else None
    subsets=s.get('subsets',1);iterations=s['iterations']
    from miphys_subset_storage_v211 import policy as storage_policy,receipt as storage_receipt,record_forward,REPORT as STORAGE_REPORT
    storage=storage_policy(s,source(s),work_op,use_blur=use_blur,timing=timing,empirical=empirical)
    storage_report=storage_receipt(root,storage)
    atomic(root/STORAGE_REPORT,storage_report)
    print('SUBSET STORAGE: '+json.dumps(storage),flush=True)
    psf.validate_subset_geometry(response,subsets)
    covered=set(range(subsets)) if preparation else {psf.subset(*item['faces'],subsets) for item in psf.inventory(parent/'detector-readout')['blocks']}
    # Preparation verifies actual subset support below using the computed maps.
    if covered!=set(range(subsets)):raise ValueError('This detector topology has empty face-pair OSEM subsets. Choose fewer subsets; opposed dual heads use 1 (MLEM).')
    groups=[list(range(k,len(op.chunks),workers)) for k in range(workers)]
    budget=int(s.get('memoryGbPerNode',128)*2**30*.4);(root/'intrinsic-latent').mkdir(exist_ok=True)
    context={};pool_state={}
    def report(p):atomic(root/'progress.json',{**context,**p,**timings.fields(),'updatedAt':time.time()})
    def phase(mode,sub,back='intrinsic-back',all_subsets=False):
        context.update(subset=sub+1,subsets=subsets)
        names={'intrinsic_sensitivity':'Subset sensitivity projection','intrinsic_forward':'Forward projection','intrinsic_back':'Backprojection'}
        with timings.stage(names[mode],**context):
            report(dict(stage=names[mode],chunksDone=0,chunksTotal=len(work_op.chunks)))
            return run_phase(mode,sub,back,all_subsets)
    def run_phase(mode,sub,back='intrinsic-back',all_subsets=False):
        arrays.commit()
        atomic(root/'intrinsic-command.json',dict(subsetLatentStorageVersion=storage['effectiveVersion'] if mode=='intrinsic_forward' else 0,native=use_blur,subsets=1 if all_subsets else subsets,subset=sub,backFolder=back,progress={**context,**timings.fields()},tofModel=timing if mode!='intrinsic_sensitivity' else None,empiricalSubset=empirical is not None,weightedEmpirical=empirical is not None and rate_multiplier is not None))
        if s.get('hm12',{}).get('mode')=='ultrafast':
            if 'team' not in pool_state:
                from miphys_hm12 import Team
                import miphys_readout_cluster_v152 as readout
                team=Team(root,s,work_op,workers)
                resources.callback(team.close)
                resources.callback(setattr,readout,'resident_team',None)
                readout.resident_team=pool_state['team']=team
            return pool_state['team'].phase(mode,report)
        if s.get('nodes',1)>1:
            from miphys_acquisition_cluster_v1 import forward
            return forward(root,s,work_op,workers,mode=mode)
        import concurrent.futures as cf,multiprocessing as mp
        if not pool_state:
            ctx=mp.get_context('spawn');gate=ctx.BoundedSemaphore(min(8,workers));counts=ctx.Array('q',workers)
            collector=resources.enter_context(arrays.Collector(ctx))
            pool=resources.enter_context(cf.ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=native.init,initargs=(str(root),gate,counts,collector.queue,collector.failed)))
            pool_state.update(pool=pool,counts=counts,collector=collector)
        native.OP=work_op;native.COUNTS=pool_state['counts'];native.ROOT=root;native.COLLECTOR=pool_state['collector']
        with native.COUNTS.get_lock():native.COUNTS[:]=[0]*workers
        return native.phase(pool_state['pool'],mode,groups)
    def physical_identity(value):
        if isinstance(value,dict):return {k:physical_identity(v) for k,v in value.items() if k not in ('path','assetCache','detectorPsf')}
        if isinstance(value,list):return [physical_identity(v) for v in value]
        return value
    identity=dict(contract=psf.CONTRACT,photon=hashlib.sha256((op.root/'manifest.json').read_bytes()).hexdigest(),
        selection=s['selection'],subsets=subsets,partition=psf.subset_partition(subsets),corrections=physical_identity(m),
        implementation=hashlib.sha256(Path(__file__).read_bytes()+Path(psf.__file__).read_bytes()+Path(__file__).with_name('miphys_energy_efficiency_v95.py').read_bytes()+Path(__file__).with_name('miphys_empirical_detector_v109.py').read_bytes()).hexdigest())
    if empirical:identity['empiricalDetector']=source(s)['empiricalDetectorModel']
    # Rate-dependent sensitivity MUST be tied to the frozen acquisition load.
    if rate_audit:identity['rateEffectsIdentity']=rate_audit['identity']
    if timing:identity['tofModel']=timing
    if crystal_audit:identity['crystalNormalization']=crystal_audit;identity['crystalMaskModel']=source(s)['crystalModel']
    # Keep old key recipes only for explicitly reviewed compatible runtimes.
    from miphys_subset_store_v1 import (sensitivity_runtime,sensitivity_selection,
        sensitivity_corrections,physical_sensitivity,compatible_sensitivity_runtime,
        LEGACY_INTRINSIC_IMPLEMENTATIONS,load_sensitivity_array,
        sensitivity_coarsening_candidates,load_coarsened_sensitivity,subset_coverage)
    legacy_identity=identity
    runtime=sensitivity_runtime('intrinsic',m,op,subsets=subsets)
    identity={**physical_sensitivity(legacy_identity),
        'selection':sensitivity_selection(op),'response':op.response,
        'coefficientScale':op.coefficient_scale,'corrections':sensitivity_corrections(m),
        'implementation':runtime}
    # The intrinsic sensitivity worker always applies scalar H.T(1): all TOF
    # bins including tails sum to one. Timing settings do not change this map.
    prior_identity=identity
    identity={**identity,'corrections':{**identity['corrections'],'selected':{k:v for k,v in identity['corrections']['selected'].items() if k!='tof'}}}
    identity.pop('tofModel',None)
    legacy=[]
    previous_cache=op.root/'intrinsic-subset-sensitivity-v93'/hashlib.sha256(json.dumps(prior_identity,sort_keys=True).encode()).hexdigest()
    if previous_cache.is_dir():legacy.append(previous_cache)
    # Old keys omitted response units and image-domain PSF. Only migrate when
    # geometric response was mandatory for this operator and PSF is absent.
    legacy_safe=(op.response=='geometric-density-v1' and not m.get('detectorPsf') and
        any(op.manifest.get(k) for k in ('directionalDetectorOperator','attenuationOperator','nonCollinearityOperator')))
    if legacy_safe and compatible_sensitivity_runtime(runtime):
        for implementation in LEGACY_INTRINSIC_IMPLEMENTATIONS:
            old={**legacy_identity,'implementation':implementation}
            token=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
            folder=op.root/'intrinsic-subset-sensitivity-v93'/token
            if folder.is_dir():legacy.append(folder)
    # Without rate correction this retains the reusable activity-independent cache.
    from miphys_prepared_cache_v274 import sensitivity_location
    cache_parent,identity=sensitivity_location(s,op,identity)
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    cache=cache_parent/key;cache.mkdir(parents=True,exist_ok=True)
    coarsening=sensitivity_coarsening_candidates(cache.parent,identity,m,op)
    checkpoint=Checkpoint(root,checkpoint_identity(s,identity),op.shape,iterations,subsets)
    with timings.stage('Checkpoint verification'):
        resumed=checkpoint.load()
    completed=len(resumed[1]) if resumed else 0
    context.update(iterations=iterations,completedSubsets=completed,totalSubsets=iterations*subsets)
    if resumed:
        print(f'Resuming after {completed}/{iterations*subsets} committed subset updates',flush=True)
        save_image(root/'reconstruction.npy',resumed[0])
    sens=[];built=0;reused=0;adopted=0;derived=0
    cache_report=dict(status='checking',key=key,path=str(cache),subsets=subsets,
        subsetsReused=0,subsetsBuilt=0,subsetsDerived=0,partition=identity['partition'],reason='Check saved subset arrays and checksums')
    from miphys_prepared_cache_v274 import publish,provenance
    def inventory(status):
        publish(s,'sensitivity',key,status=status,subsets=subsets,readySubsets=len(sens),
            settings=dict(corrections={k:v for k,v in identity['corrections']['selected'].items() if v},selection=identity['selection']),
            provenance=provenance(s),detail=cache_report['reason'],cachePath=str(cache),origin='Scanners' if preparation else 'reconstruction')
        atomic(root/'sensitivity-cache-v274.json',cache_report)
    context['sensitivityCache']=cache_report
    report(dict(stage='Checking reusable intrinsic subset sensitivity'))
    with (cache/'build.lock').open('a+b') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            cache_report.update(status='waiting',reason='A matching job is building this sensitivity. Completed subsets will be reused.')
            report(dict(stage='Waiting for matching sensitivity builder',subset=1,subsets=subsets))
            inventory('waiting')
            fcntl.flock(lock,fcntl.LOCK_EX)
        for sub in range(subsets):
            path=cache/('%02d.npy'%sub)
            receipt=path.with_suffix('.json')
            a=load_sensitivity_array(path,receipt,op.shape)
            reused_from=None
            if a is not None:
                reused+=1;reused_from='matching saved subset'
            else:
                for older in legacy:
                    # The old immutable key proves the exact inputs and reviewed runtime.
                    # Honour a still-running old builder; never race or duplicate its work.
                    cache_report.update(status='waiting',reason='Waiting for compatible saved sensitivity',source=str(older))
                    report(dict(stage='Checking reusable intrinsic subset sensitivity',subset=sub+1,subsets=subsets))
                    with (older/'build.lock').open('a+b') as old_lock:
                        fcntl.flock(old_lock,fcntl.LOCK_EX)
                        a=load_sensitivity_array(older/path.name,older/receipt.name,op.shape)
                    if a is not None:
                        reused_from='verified compatible runtime';adopted+=1;reused+=1;break
                derivation=None
                if a is None:
                    a,derivation=load_coarsened_sensitivity(coarsening,sub,op.shape)
                    if a is not None:
                        reused_from='Summed verified %d-subset maps; no sensitivity projection'%derivation['sourceSubsets']
                        derived+=1;adopted+=1;reused+=1
                if a is None and compatible_sensitivity_runtime(runtime) and subsets==1 and empirical is None and rate_multiplier is None and not m.get('energyEfficiency') and op.response=='geometric-density-v1':
                    full_cache=op.root/'full-sensitivity-v66'
                    if (full_cache/'complete.json').is_file():
                        with (full_cache/'build.lock').open('a+b') as full_lock:
                            fcntl.flock(full_lock,fcntl.LOCK_EX)
                            native_full=load_sensitivity_array(full_cache/'sensitivity.npy',full_cache/'complete.json',(op.nz,op.ny,op.nx))
                        if native_full is not None:
                            a=reduce(transpose(native_full,op,m),op)
                            reused_from='matching full sensitivity';adopted+=1;reused+=1
                if a is not None:
                    temp=path.with_suffix('.pending.npy');arrays.save(temp,a);arrays.replace(temp,path)
                    atomic(receipt,dict(sha256=psf.digest(path),reusedFrom=reused_from,derivation=derivation))
            if a is None:
                cache_report.update(status='building',reason='No complete compatible sensitivity for this operator, selection and subset partition',subset=sub+1)
                inventory('building')
                report(dict(stage='Preparing reusable intrinsic subset sensitivity',subset=sub+1,subsets=subsets))
                if empirical is not None and rate_multiplier is not None:
                    from miphys_empirical_detector_v109 import write_adjoint
                    directory=root/'mc-rate-sensitivity'
                    if arrays.exists(directory):arrays.remove_tree(directory)
                    # Apply the measured-channel survival inside B.T, separately for each measured subset.
                    try:
                        with timings.stage('Detector sensitivity transpose and files',**context):
                            report(dict(stage='Detector sensitivity transpose and files',subset=sub+1,subsets=subsets))
                            write_adjoint(work_op,empirical,directory,rate_multiplier,budget,subsets,sub)
                        a=phase('intrinsic_sensitivity',sub)
                    finally:
                        if arrays.exists(directory):arrays.remove_tree(directory)
                else:a=phase('intrinsic_sensitivity',sub)
                if use_blur:a=reduce(transpose(a,op,m),op)
                temp=path.with_suffix('.pending.npy');arrays.save(temp,a);arrays.replace(temp,path);atomic(receipt,dict(sha256=psf.digest(path)));built+=1
            if a.shape!=op.shape or not np.isfinite(a).all() or np.any(a<0) or not a.any():raise ValueError('Empty/invalid face-pair OSEM subset: use fewer subsets')
            sens.append(a)
            cache_report.update(status='built' if reused_from is None else 'reused',
                reason='Calculated missing subset' if reused_from is None else reused_from,
                subset=sub+1,subsetsReused=reused,subsetsBuilt=built,subsetsDerived=derived)
            inventory('building' if len(sens)<subsets else 'complete')
            report(dict(stage='Prepared intrinsic subset sensitivity',subset=sub+1,subsets=subsets))
        atomic(cache/'manifest.json',identity)
    cache_report.update(status='built' if built else 'reused',subsetsAdopted=adopted,
        reason='Only missing subsets were calculated' if built else 'All subset maps reused; no sensitivity projection')
    inventory('complete')
    print('SENSITIVITY CACHE: '+json.dumps(cache_report),flush=True)
    context.pop('sensitivityCache',None)
    full=np.sum(sens,axis=0);arrays.save(root/'sensitivity.npy',full)
    coverage=subset_coverage(sens,full);coverage['partition']=identity['partition']
    atomic(root/'subset-coverage.json',coverage)
    print('OSEM SUBSET COVERAGE: '+json.dumps(coverage),flush=True)
    if subsets>1 and coverage['hasCoverageGaps']:
        cache_report.update(reason='Maps saved, but this subset partition has spatial coverage gaps. Choose fewer subsets.')
        inventory('needs-review')
        raise ValueError('OSEM subset sensitivity has spatial coverage gaps. Choose fewer subsets; 1 subset (MLEM) can sum these cached maps without sensitivity projection. No image updates performed.')
    if preparation:
        report(dict(stage='Scanner subset sensitivity complete',subset=subsets,subsets=subsets,sensitivityCache=cache_report))
        return cache_report
    if s.get('mcAbsolute') and json.loads((root/'mc-calibration-v346.json').read_text())['retained']==0:
        atomic(root/'mc-zero-result-v346.json',dict(contract='miphys-mc-absolute-v346',reason='Zero retained observations: zero activity is a maximum-likelihood solution for the nonnegative activity model with fixed nonnegative backgrounds',iterationsExecuted=0))
        atomic(root/'reconstruction-corrections.json',dict(label='zero-count absolute MC',selected=s.get('corrections',{}),model='Nonnegative activity with fixed nonnegative background',scatterEstimate=scatter_audit,randomsEstimate=random_audit,iterationsExecuted=0))
        return np.zeros_like(full)
    image,records=resumed if resumed else (np.where(full>0,1.,0.),[])
    if subsets>1 and np.any((full>0)&(image==0)):
        raise ValueError('OSEM checkpoint contains zero-locked supported voxels; start a new reconstruction from the saved acquisition')
    report_model=dict(contract=psf.CONTRACT,selected=s.get('corrections',{}),label='matched detector response' if corrected or s.get('corrections',{}).get('energyEfficiency') else 'detector response uncorrected',
        model='H = selected detector-readout * selected energy efficiency * selected photon projector * selected source operators',detectorPsf=d,
        fullSensitivity=True,zeroCountPairsIncluded=True,subsetPartition=identity['partition'],subsetCoverage=coverage,sensitivityCache=str(cache),subsetsBuilt=built,subsetSensitivityCache=cache_report)
    report_model['subsetLatentStorage']=storage
    report_model['imageUpdate']=dict(contract='miphys-osem-boundary-update-v160',
        zeroBoundaryPolicy='half previous positive voxel' if subsets>1 else 'ordinary single-subset EM',
        positiveUpdates='unchanged unless intermediate ratio needs exponent scaling',
        predictionFloor=False,additionalMeasurementsExcluded=False)
    report_model.update(scatter=bool(additive),scatterEstimate=({'identity':scatter_audit['identity'],'source':scatter_audit['correction']} if additive else None),model='y = H x + saved SSS + saved DSS' if additive else report_model['model'])
    if random_additive:report_model.update(randoms=True,randomsEstimate={'identity':random_audit['identity'],'source':random_audit['correction']},model='y = H x + selected saved scatter + selected saved randoms; backgrounds excluded from sensitivity')
    if rate_audit:report_model.update(rateEffects=True,rateEffectsIdentity=rate_audit['identity'],model='y = D_saved H x + selected post-loss backgrounds; sensitivity = H.T D_saved 1')
    if timing:report_model.update(tof=True,tofModel=timing,tofIdentity=timing_audit['identity'],model='timing-bin Gaussian CDF forward operator, actual transpose and full timing-bin sensitivity; selected pair survival and additive backgrounds')
    if crystal_audit:report_model.update(crystalNormalization=crystal_audit['id'],crystalNormalizationMethod=crystal_audit['provenance']['method'],model='measured crystal endpoint factors in forward, actual transpose and full sensitivity; known disabled-channel mask after readout')
    if empirical:report_model.update(empiricalDetector=source(s)['empiricalDetectorModel'],label='matched stationary MC detector response',model='H_s = M_s B A; measured-pair subset M_s; sensitivity_s = A.T B.T M_s 1; no renormalization',approximation=empirical.model['approximation'])
    if empirical and rate_audit:
        report_model.update(model='Measured subset of D B A; D is saved measured-pair survival. Sensitivity uses the transpose of the complete subset model.')
    if crystal_audit and source(s).get('empiricalDetectorModel'):
        report_model['crystalPlacement']='independently measured factors at assigned channels in forward, transpose and each subset sensitivity'
        report_model['model']='Measured-pair subset of W B A with selected additive backgrounds. W contains measured crystal factor products and selected rate survival. B is stationary migration when selected and identity otherwise. Sensitivity uses the transpose of the complete subset operator.'
    if empirical and timing:
        report_model['timingConvention']='Latent crystal-centre arrival difference; migration reverses bin sign on measured endpoint exchange; no detector transit delay.'
    if getattr(op,'merged_v286',False):
        report_model.update(label='matched merged-geometry #12 response' if op.corrected else 'merged entrance geometry (#12 correction off)',model=op.description()['formula'],sensitivity='same operator transpose applied to measured-subset ones',approximation=op.description()['approximation'],frozen=s['mergedProjectorV286'])
    elif op.manifest.get('directionalDetectorOperator'):
        report_model.update(empiricalDetector=source(s)['empiricalDetectorModel']['sha256'],label='matched directional MC response' if s.get('corrections',{}).get('empiricalDetector') else 'directional MC response uncorrected (entrance geometry)',model='H = sum of entrance-quadrature ray coefficients times two conditional endpoint probabilities; exact stored transpose and full H.T 1',directionalOperator=str(op.root))
        if crystal_audit or rate_audit:
            report_model['model']='Entrance-ray projector with selected angular law and MC assignment, followed by selected measured crystal-normalization products and rate survival. OSEM uses the transposed subset operator.'
        if timing:report_model['timingConvention']='Signed path-specific entrance flight difference in canonical measured endpoint order, with timing tails.'
    if s.get('mergedProjectorV286') and s.get('sourceEffectsVersion') in (287,288,289,290):
        from miphys_source_effects_v287 import description as source_description
        chain=source_description(s);report_model.update(model=chain['formula'],transpose=chain['transpose'],sensitivity=chain['sensitivity'],sourceEffects=chain)
        atomic(root/'source-effects-v287.json',chain)
    if audit_requested and completed==iterations*subsets:
        report_model['uncorrectedMcSupport']=json.loads((root/'uncorrected-mc-support.json').read_text())
    atomic(root/'reconstruction-corrections.json',report_model)
    def measurement_and_prediction(folder,a,b,t,marginal):
        y=timing_data(a,b,t) if timing else marginal
        path=folder/psf.block_name(a,b)
        pred=arrays.load(path,allow_pickle=False) if arrays.exists(path) else np.zeros_like(y)
        if rate_multiplier:pred*=rate_multiplier(a,b)
        if additive:pred+=additive(a,b,t) if timing else additive(a,b)
        if random_additive:pred+=random_additive(a,b)*(timing_random[t] if timing else 1.)
        return y,pred

    audit_dir=root/'uncorrected-mc-support'
    def mask_file(a,b,t):
        return audit_dir/('%03d-'%(0 if t is None else t)+psf.block_name(a,b))
    def build_support():
        # Full selected volume, all subsets: mathematical support is unchanged.
        unit=np.ones(op.shape)
        arrays.save(root/'intrinsic-current.npy',blur(expand(unit,op),op,m) if use_blur else unit)
        del unit
        context.update(stage='Checking uncorrected MC measurement support')
        report(context)
        phase('intrinsic_forward',0,all_subsets=True)
        total=included_weight=excluded_weight=0.;excluded_bins=0;examples=[]
        counts_model=source(s).get('countStatisticsModel')
        if s.get('mcAbsolute'):scale=json.loads((root/'mc-calibration-v346.json').read_text())['calibration']['exposureSeconds']
        elif counts_model:
            from miphys_count_statistics_v96 import validate as exposure
            scale=exposure(counts_model)
        else:scale=1.
        for t in bins:
            folder=audit_dir/'prediction';folder.mkdir()
            psf.pack(work_op,response,root/'intrinsic-latent',folder,report,budget=budget,timing_bin=t)
            for a,b,marginal in psf.iter_blocks(parent/'detector-readout'):
                y,pred=measurement_and_prediction(folder,a,b,t,marginal)
                if not np.isfinite(pred).all() or np.any(pred<0) or not np.isfinite(y).all() or np.any(y<0):
                    raise ValueError('Invalid counts or prediction in uncorrected MC support check')
                total+=float(np.sum(y,dtype=float))*scale
                outside=(y>0)&(pred==0)
                included_weight+=float(np.sum(y,where=~outside,dtype=float))*scale
                if not np.any(outside):continue
                arrays.save(mask_file(a,b,t),np.packbits(outside))
                excluded_bins+=int(np.count_nonzero(outside))
                excluded_weight+=float(np.sum(y,where=outside,dtype=float))*scale
                if len(examples)<8:
                    i,j=np.unravel_index(np.argmax(outside),outside.shape)
                    examples.append(dict(first=response.ids[response.groups[a][i]],second=response.ids[response.groups[b][j]],
                                         timingBin=t,weight=float(y[i,j])*scale))
            arrays.remove_tree(folder)
        audit=dict(contract='miphys-uncorrected-mc-support-v128',policy='exclude-structural-zeros',
                   units='counts' if counts_model or s.get('mcAbsolute') else 'projection weight',measured=total,included=included_weight,
                   excluded=excluded_weight,excludedFraction=excluded_weight/total if total else 0.,positiveBinsExcluded=excluded_bins,
                   examples=examples,definition='Positive measured bins with zero prediction across the selected volume including selected backgrounds')
        atomic(root/'uncorrected-mc-support.json',audit)
        return audit
    if audit_requested and completed<iterations*subsets:
        from miphys_subset_store_v1 import (support_inputs,support_key,reuse_support,
            publish_support,SUPPORT_RECEIPT)
        inputs=support_inputs(s,op,work_op,m,d,
            dict(scatter=scatter_audit,randoms=random_audit,rate=rate_audit,
                 tof=timing_audit,crystals=crystal_audit))
        expected={mask_file(*item['faces'],t).name:int(np.prod(item['shape']))
            for item in psf.inventory(parent/'detector-readout')['blocks'] for t in bins}
        support_status=dict(status='checking',key=support_key(inputs))
        context['supportCheck']=support_status
        # Same acquisition/model jobs serialize only this check. A killed builder
        # releases flock automatically; incomplete outputs never count as a hit.
        lockpath=root.parent/('uncorrected-support-'+support_status['key']+'.lock')
        with lockpath.open('a+b') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                support_status.update(status='waiting',reason='Waiting for a matching support check')
                report(dict(stage='Waiting for verified uncorrected MC measurement support'))
                fcntl.flock(lock,fcntl.LOCK_EX)
            with timings.stage('Support result verification',**context):
                found=reuse_support(root,inputs,expected)
            if found:
                audit,origin=found
                support_status.update(status='reused',source=origin,reason='Verified saved masks and report; no support projection')
            else:
                (root/SUPPORT_RECEIPT).unlink(missing_ok=True)
                if arrays.exists(audit_dir):arrays.remove_tree(audit_dir)
                audit_dir.mkdir()
                support_status.update(status='building',reason='No complete compatible verified support results')
                audit=build_support()
                arrays.commit()
                publish_support(root,inputs,expected)
                support_status.update(status='built',source=str(root),reason='Support masks and report committed for reuse')
        report_model['uncorrectedMcSupport']=audit
        report_model['supportCheck']=support_status
        atomic(root/'reconstruction-corrections.json',report_model)
        context.pop('stage',None)
        report(dict(stage='Reused verified uncorrected MC measurement support' if found else 'Completed uncorrected MC measurement support'))
        print('SUPPORT CHECK: '+json.dumps(support_status),flush=True)
        context.pop('supportCheck',None)
        if audit['positiveBinsExcluded'] and audit['included']<=0:raise ValueError('All positive measured bins fall outside the selected reconstruction model')
    for iteration in range(iterations):
        for sub in range(subsets):
            if iteration*subsets+sub<completed:continue
            context.update(iteration=iteration+1,subset=sub+1,subsets=subsets)
            started=time.monotonic()
            with timings.stage('Source response and image write',**context):
                arrays.save(root/'intrinsic-current.npy',blur(expand(image,op),op,m) if use_blur else image)
            report(dict(stage='Detector response: forward projection',iteration=iteration+1,subset=sub+1,subsets=subsets))
            phase('intrinsic_forward',sub)
            if storage['requestedVersion']==199:
                atomic(root/STORAGE_REPORT,record_forward(storage_report,root,work_op,iteration+1,sub+1))
            predicted=root/'intrinsic-predicted';back=root/'intrinsic-back'
            for folder in (predicted,back):
                if arrays.exists(folder):arrays.remove_tree(folder)
                folder.mkdir()
            # For an uncorrected comparison, use delta readout but retain ALL data.
            predictor=response if corrected else psf.Response(response.ids,response.centres,psf.freeze(dict(tangentialFwhmMm=0,axialFwhmMm=0)))
            for t in bins:
                pred_folder=predicted/('%03d'%t) if timing else predicted
                back_folder=back/('%03d'%t) if timing else back
                pred_folder.mkdir(exist_ok=True);back_folder.mkdir(exist_ok=True)
                with timings.stage('Detector response and readout files',**context):
                    if empirical:
                        from miphys_empirical_detector_v109 import pack as empirical_pack
                        empirical_pack(work_op,empirical,root/'intrinsic-latent',pred_folder,report,budget,subsets,sub,t,nbin if timing else None)
                    else:psf.pack(work_op,predictor,root/'intrinsic-latent',pred_folder,report,subsets,sub,budget,timing_bin=t)
                with timings.stage('Measured ratios and readout files',**context):
                    report(dict(stage='Measured ratios and readout files'))
                    for a,b,marginal in psf.iter_blocks(parent/'detector-readout',subsets=subsets,selected=sub):
                        y,pred=measurement_and_prediction(pred_folder,a,b,t,marginal)
                        if audit_requested:
                            path=mask_file(a,b,t)
                            if arrays.exists(path):
                                excluded=np.unpackbits(arrays.load(path,allow_pickle=False),count=y.size).astype(bool).reshape(y.shape)
                                if np.any(pred[excluded]>0):raise ValueError('Measured-bin support changed during reconstruction')
                                y=np.where(excluded,0.,y)
                        if audit_requested and (not np.isfinite(pred).all() or np.any(pred<0) or np.any((y>0)&(pred==0))):
                            raise ValueError('Invalid or zero iterative prediction in a supported measured bin; reconstruction stopped')
                        if np.any((y>0)&(pred<=0)):raise ValueError('Positive readout counts outside selected reconstruction model. For an uncorrected #12 comparison, explicitly enable exclude-and-report unsupported bins. Otherwise select the matching saved corrections or full source support. No counts discarded.')
                        ratio=np.divide(y,pred,out=np.zeros_like(pred),where=pred>0)
                        if rate_multiplier:ratio*=rate_multiplier(a,b)
                        values=response.apply(a,b,ratio,transpose=True) if corrected else ratio
                        arrays.save(back_folder/psf.block_name(a,b),values)
            if empirical:
                from miphys_empirical_detector_v109 import transpose_blocks
                with timings.stage('Detector transpose and readout files',**context):
                    report(dict(stage='Detector response: transpose'))
                    transpose_blocks(work_op,empirical,back,budget,subsets,sub,nbin if timing else None)
            numerator=phase('intrinsic_back',sub)
            with timings.stage('Image update and write',**context):
                if use_blur:numerator=reduce(transpose(numerator,op,m),op)
                image,update=subset_image_update(image,numerator,sens[sub],preserve_positive=subsets>1)
                if update['guardedVoxels'] or update['rescaledProducts']:
                    print('OSEM UPDATE: '+json.dumps(dict(iteration=iteration+1,subset=sub+1,**update)),flush=True)
                save_image(root/'reconstruction.npy',image)
            records.append(dict(iteration=iteration+1,subset=sub+1,elapsedSeconds=time.monotonic()-started,imageUpdate=update))
            with timings.stage('Subset checkpoint commit',**context):
                checkpoint.save(image,records)
            context['completedSubsets']=len(records)
            atomic(root/'reconstruction-io.json',dict(mode='detector-domain-intrinsic-v93',nodes=s.get('nodes',1),subsets=subsets,iterations=records,resumedAfterSubsets=completed))
            report(dict(stage='Subset committed'))
    # Also publish when every subset was committed before interrupted finalization.
    atomic(root/'reconstruction-io.json',dict(mode='detector-domain-intrinsic-v93',nodes=s.get('nodes',1),subsets=subsets,iterations=records,resumedAfterSubsets=completed))
    return image
