"""MIPHYS image reconstruction. Persistent ranks with fixed LOR ownership."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import socket
import sys
from time import perf_counter as clock
import traceback
import numpy as np
from exchange import Wire,Routes
from execution import rank_assignment
from group_store import RankStore
from inputs import state,readjson,segments_for_range,read_tables
from nifti import export
from operator3 import Kernel
from plan import atomic,digest
from site_math import subset_image_update, subset_schedule
from matched_readout import OPERATOR, observations, read_manifest

def write_predictions(path, planes):
    """Keep the trace NPZ layout without duplicating a whole grouped prediction."""
    import zipfile
    keys = [(index, *key, len(block))
            for index, plane in enumerate(planes)
            for key, block in sorted(plane.trace_prediction.items())]
    with zipfile.ZipFile(path, 'w') as archive:
        with archive.open('keys.npy', 'w') as member:
            np.lib.format.write_array(member, np.asarray(keys, dtype='<i8'), allow_pickle=False)
        with archive.open('values.npy', 'w', force_zip64=True) as member:
            np.lib.format.write_array_header_2_0(member, dict(
                descr='<f8', fortran_order=False, shape=(sum(key[-1] for key in keys),)))
            for plane in planes:
                for key in sorted(plane.trace_prediction):
                    block = plane.trace_prediction.pop(key)
                    member.write(memoryview(np.asarray(block, dtype='<f8')).cast('B'))
                plane.trace_prediction = None


def group_audits(routes, sub, count):
    """Report exclusions per image update, independent of the native bin count."""
    if count == 1:
        return
    if routes.unsupported_psf:
        rows = routes.unsupported_psf[-count:]
        routes.unsupported_psf[-count:] = [(sub, sum(n for _,n,_ in rows), sum(v for _,_,v in rows))]
    for history in (routes.zero_primary, routes.zero_scatter):
        if history:
            rows = history[-count:]
            totals = {key: sum(row[key] for row in rows) for key in rows[0] if key != 'subset'}
            history[-count:] = [dict(subset=sub+1, **totals)]


def physical_reads():
    try:
        fields=dict(line.split() for line in Path('/proc/self/io').read_text().splitlines())
        return int(fields['read_bytes:'])
    except (OSError,KeyError,ValueError):
        return None

def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('--execution-plan', type=Path, required=True)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('conventional', 'ultrafast', 'onfly'))
    p.add_argument('--readout', type=Path, help='Matched AB6 detector readout directory')
    p.add_argument('--fixture', type=Path, help='Use the dense numerical test fixture')
    p.add_argument("--trace",action="store_true")
    return p

def solve(args,w):
    start=clock();rank=w.rank;out=args.out
    args.rank=rank
    settings=rank_assignment(args.execution_plan,w,args.mode)
    mode=settings['mode']
    args.ultrafast=mode=='ultrafast'
    args.threads=settings['threadsPerRank']
    args.ranks_per_node=settings['ranksPerNode']
    args.run=Path(settings['scannerRun'])
    args.plan=Path(settings['scannerPlan'])
    args.cache=settings.get('coefficientCache')
    args.coefs='reuse' if args.cache else 'compute'
    readout = args.readout or settings.get('matchedReadout')
    if not args.fixture and readout is None:
        raise ValueError('Specify the matched acquisition with --readout')
    if readout is not None:
        readout = Path(readout)
    args.keep_last_group=settings.get('keepLastGroup',False)
    if not rank:
        if (out/'progress.json').exists() or (out/'summary.json').exists():
            raise ValueError('Select a fresh output directory for this reconstruction')
        out.mkdir(parents=True,exist_ok=True)
    if args.fixture:
        from validation import fixture_state
        data,st=fixture_state(args.fixture)
        plan=data['plan'];tables=data['tables'];cfg=data['cfg'];shape=data['shape'];sel=data['sel']
    else:
        plan=readjson(args.plan);st=state(args.run,plan,wire=w)
        session = getattr(args, 'session', None)
        tables = session.tables(plan, st) if session is not None else read_tables(plan, st['cm'])
        cfg=st['m']['configuration'];shape=st['shape']
        sel=dict(slices=shape[0],slice_mm=cfg['nativeSliceMm']*st['factor'],start_native=st['start'])
    iterations, subsets = (3, 8) if args.fixture else (st['r']['iterations'], st['subsets'])
    schedule = subset_schedule(iterations, subsets)
    args.updates = iterations * subsets
    if not rank:
        print(f'Running {mode}, {iterations} iterations x {subsets} subsets, {w.size} persistent ranks.',flush=True)
    if plan['incidentPairs']!=settings['incidentPairs']:
        raise ValueError('Execution plan and scanner have different numbers of LORs')
    manifest = read_manifest(readout,st,plan) if not rank and not args.fixture else None
    flags = {} if args.fixture else st['r']['corrections']
    cache = getattr(args, 'observation_cache', None)
    timed = bool(st.get('timed'))
    unblurred = bool(timed and st.get('direct') and st['q']['acquisitionPhysics'].get('detectorPsf')
                     and not flags.get('detectorPsf'))
    if cache is not None:
        # A TOF view has different storage and support needs. Drop it before
        # setup if the next stage needs a different representation.
        identity = (readout, args.readout_sha, timed, unblurred)
        if cache.get('identity') != identity:
            cache.clear()
    if mode=='onfly' and (args.fixture or args.cache or args.threads!=1):
        raise ValueError('On-the-fly needs a native AB6 request, one thread and no coefficient cache')
    apply_range = flags.get('positronRange', False)
    apply_angular = flags.get('nonCollinearity', False) and not st.get('applyAngularRows')
    corrected = apply_range or apply_angular
    image_model = None
    if corrected:
        if rank == 0:
            from range_image import SelectedImageModel
            image_model = SelectedImageModel(st, st.get('rangeReceipt') if apply_range else None, apply_angular)
        # Both source models can move activity across a selected slice boundary.
        st = dict(st, shape=tuple(cfg['grid'][::-1]), start=0, factor=1)
    if not args.fixture and st['q'].get('crystalModel'):
        from crystal_channels import reconstruction_channels
        channels = np.empty(st['n'],dtype='<f8') if rank else reconstruction_channels(st)
        w.image(channels)
        st['crystalChannels'] = channels
    comparison = bool(st.get('directionalComparison'))
    if comparison:
        # Keep the measured #12 identity for readout and calibration above.
        # Only H and H-transpose now use the existing geometric kernels.
        st = dict(st, direct=True)
    assignment=settings['assignment']
    cuts=assignment['cuts'];lo,hi=cuts[0],cuts[-1]
    segs=segments_for_range(plan,lo,hi)
    bounds=[(lo,hi)] if args.ultrafast else list(zip(cuts,cuts[1:]))
    layout=dict(groups=bounds,retainEndpoints=assignment['retainEndpoints'])
    store=RankStore(args,Kernel(args.build/'miphys_osem.so'),plan,st,tables,(lo,hi),segs,layout,mode)
    rate=None
    use_rates=bool(flags.get('rateEffects'))
    if manifest and 'rateEffects' in manifest['identity']:
        from rate_survival import Tables
        rate=Tables(st,readout,manifest['rateEffects'],primary=use_rates or 'scatter' in manifest['identity'],random='randoms' in manifest['identity'])
    setup_tables=None
    if use_rates:
        from rate_survival import sensitivity_tables
        setup_tables=sensitivity_tables(w,st,readout,rate)
    if (st.get('direct') and flags.get('detectorPsf')
            and (st.get('crystalChannels') is not None or setup_tables is not None)):
        from detector_support import shared_psf
        st['detectorFacePsf']=shared_psf(w,st)
    local_sens=store.prepare(None,rank,setup_tables)
    del setup_tables
    obs=None
    if not rank:
        resident = bool(cache)
        if resident:
            obs, saved = cache['observations'], cache['timing']
        else:
            saved=None
            if timed:
                from tof import SavedPlanes
                saved=SavedPlanes(readout,manifest,unblurred)
            obs=data['observed'] if args.fixture else observations(readout,manifest,saved)
            if saved and saved.positive!=manifest['timing']['positiveTimingBins']:
                raise ValueError('TOF inventory differs')
            if cache is not None:
                for array in obs.values():
                    array.flags.writeable=False
                cache.update(identity=identity, observations=obs, timing=saved)
    measured_sha=None
    if not rank:
        h=hashlib.sha256()
        for fa,fb in sorted(obs):
            h.update(np.array([fa,fb],dtype='<u4').tobytes())
            h.update(memoryview(obs[fa,fb]).cast('B'))
        measured_sha=h.hexdigest()
    randoms = None
    background = None
    use_randoms = flags.get('randoms',False)
    if manifest and 'randoms' in manifest['identity']:
        from random_background import SavedRandoms
        randoms = SavedRandoms(st,plan)
        if randoms.entries.keys() != obs.keys():
            raise ValueError('Measured counts and random background cover different face pairs')
        background={}
        for key,values in randoms.blocks():
            if rate is not None:
                values=values*rate.random_block(key)
            background[key]=values if use_randoms else values>0
        if rate is not None:rate.random=None
    scatter=None
    if manifest and 'scatter' in manifest['identity']:
        from scatter_background import SavedScatter
        scatter=SavedScatter(st,plan,bool(flags.get('scatter')))
        if not scatter.bins.keys()<=obs.keys():raise ValueError('Scatter faces missing from the matched readout')
        scatter.apply_survival(rate)
        if not np.isclose(scatter.after,manifest['scatter']['after'],rtol=2e-12,atol=0):
            raise ValueError('Scatter expectation differs from the matched readout')
        if rate is not None and not use_rates:rate.primary=None
    psf=None
    ideal_support=None
    if manifest and 'detectorPsf' in manifest['identity'].get('detectorModels',{}):
        from geometric_detector import face_response
        from detector_support import original_support
        if flags.get('detectorPsf'):psf=st.get('detectorFacePsf') or face_response(st)
        else:ideal_support=original_support(readout,manifest)
    from combined_detector import measured_mask
    options=dict(measured_mask=measured_mask(st) if manifest else None,psf=psf,ideal_support=ideal_support,background=background,use_randoms=use_randoms,rate=rate if use_rates else None,scatter=scatter)
    timed_acq='timing' in plan
    if timed_acq:
        from subset_memory import SubsetMemory
        memory=SubsetMemory(rank % args.ranks_per_node==0)
        if not rank and timed:
            planes,measured_error=saved.planes,saved.peak
    if timed:
        from tof import TimingRoutes, TimedBackground
        from miphys_tof_v106 import random_weights
        rw=random_weights(plan['timing']['model'])
        if rank:planes=[None]*len(rw)
        def plane_options(t):
            kw=dict(options)
            if not rank and saved.support is not None:kw['ideal_support']=saved.support[t]
            if background is not None:
                kw['background']=TimedBackground(background,rw[t],use_randoms)
            if scatter is not None:kw['scatter']=scatter.timed(t)
            return kw
        routes=TimingRoutes(w,store,planes,(plane_options(t) for t in range(len(rw))))
        prediction_bytes=routes.bytes(rank)
    else:
        routes=Routes(w,store,obs,**options)
        links=routes.local if rank else [l for peer,group in routes.peers.items() if peer for l in group]
        prediction_bytes=[int(sum(l.count for l in links if l.sub==s))*8 for s in range(8)]
    image_bytes=int(store.nv)*8*(1 if rank else w.size-1)
    incoming=[] if rank else [np.empty(store.nv) for r in range(1,w.size)]
    sens=[]
    for bins in schedule:
        # Each native bin belongs to exactly one subset. Reuse its first buffer.
        partial = local_sens[bins[0]]
        for native in bins[1:]:
            partial += local_sens[native]
        pending=w.post(incoming) if not rank else []
        total=w.sum_image(partial,incoming,pending)
        if not rank:sens.append(image_model.transpose(total) if corrected else total)
    if not rank and getattr(args, 'trace', False):
        np.save(out/'sensitivities.npy',np.asarray(sens),allow_pickle=False)
    del partial, local_sens
    image=np.empty(int(np.prod(shape)) if not rank else store.nv)
    if not rank:
        supported=np.zeros(image.size,bool)
        for a in sens:supported|=(a>0)
        # Eight-face angular test scanners can have vacant subsets. Use
        # the existing neutral update where that subset has zero sensitivity.
        sparse_angular = st.get('q', {}).get('savedAngularVersion')==313 and store.nf==8
        sparse_support = timed_acq or sparse_angular or st.get('direct') or corrected or use_rates or st.get('crystalChannels') is not None
        if not supported.any() or any(np.any(~np.isfinite(a)) or np.any(a<0) or (not sparse_support and np.any(a[supported]<=0)) for a in sens):raise ValueError('Invalid subset sensitivities')
        image[:]=supported
        if manifest and manifest.get('physicalCounts', {}).get('measuredCounts') == 0:
            image.fill(0.)
        if args.fixture:np.testing.assert_allclose(sens,data['sensitivity'],rtol=5e-12,atol=1e-12)
    if comparison:
        # Freeze unsupported bins once against the initial unit image.
        # Use each subset's actual attenuation, TOF, normalization and backgrounds.
        if not rank:
            from exchange import InitialSupport
            support = []
            for plane in (routes.planes if timed else [routes]):
                plane.comparison = InitialSupport()
                support.append(plane.comparison)
        for sub in range(8):
            routes.start(sub)
            projected = image_model.forward(image) if image_model is not None else image
            w.image(projected)
            store.apply(sub,routes,projected,False)
            routes.exchange(sub)
        if not rank:
            for item in support:
                item.recording = False
            exposure = manifest.get('physicalCounts',{}).get('exposureSeconds',1.)
            total = sum(x.total for x in support)*exposure
            excluded = sum(x.omitted for x in support)*exposure
            if total > 0 and excluded >= total:
                raise ValueError('No measured signal falls within the uncorrected #12 model')
            audit = dict(contract='miphys-uncorrected-mc-support-v128',policy='exclude-structural-zeros',
                units='counts' if 'physicalCounts' in manifest else 'projection weight',
                measured=total, included=total-excluded, excluded=excluded,
                excludedFraction=excluded/total if total else 0.,positiveBinsExcluded=sum(x.bins for x in support),
                definition='Initial positive observations with zero model support including selected backgrounds',
                measuredSha=measured_sha,examples=[])
            atomic(out/'uncorrected-mc-support.json',audit)
            # Initial support testing is not a reconstruction update.
            routes.unsupported_psf.clear()
            routes.zero_primary.clear()
            routes.zero_scatter.clear()
    setup=clock()-start;setup_io=store.io.copy();physical_start=physical_reads()
    print('Rank {} ready: {}, {} LORs, {} group(s), {:.1f}s setup'.format(rank,mode,hi-lo,len(bounds),setup),flush=True)
    records=[];images=[];iteration_times=[]
    if not rank:atomic(out/'progress.json',dict(mode=mode,completedUpdates=0,setupSeconds=setup))
    for step in range(args.updates):
        sub=step%subsets;it=step//subsets+1
        bins=schedule[sub]
        if timed_acq:memory.begin()
        t=clock();prior=w.bytes;before=store.io.copy()
        if not rank and getattr(args,'trace',False):
            planes=routes.planes if timed else [routes]
            for plane in planes:plane.trace_prediction={}
        post=forward=exchange=backward=ready=0.
        forward_geometry=forward_response=backward_geometry=backward_response=0.
        phases={}
        # Reuse the eight angular routes, including their bounded transfer
        # buffers. Hold the estimate fixed across the whole logical subset.
        for native in bins:
            first, last = native == bins[0], native == bins[-1]
            tick=clock()
            routes.start(native)
            post+=clock()-tick
            if first:
                projected = image_model.forward(image) if image_model is not None else image
                tick=clock()
                w.image(projected)
                image_send=clock()-tick
            t1=clock()
            store.apply(native,routes,projected,False);t2=clock()
            forward+=t2-t1
            forward_geometry+=store.geometrySeconds
            forward_response+=store.responseSeconds
            pending=w.post(incoming) if last and not rank and not timed else []
            routes.exchange(native);t3=clock()
            exchange+=t3-t2
            if last and timed and not rank:pending=w.post(incoming)
            store.apply(native,routes,projected,True,first=first,last=last);t4=clock()
            backward+=t4-t3
            backward_geometry+=store.geometrySeconds
            backward_response+=store.responseSeconds
            if rank:ready+=routes.workerSendStart-t1
            for key,seconds in routes.phaseTimes.items():
                phases[key]=phases.get(key,0.)+seconds
        numerator=w.sum_image(store.accum,incoming,pending);t5=clock()
        if image_model is not None:
            numerator = image_model.transpose(numerator)
        image_model_back_done=clock()
        if not rank:
            group_audits(routes, sub, len(bins))
            image,_=subset_image_update(image,numerator,sens[sub],preserve_positive=subsets>1)
            if getattr(args, 'trace', False):
                np.save(out/('update-%02d.npy'%(step+1)),image,allow_pickle=False)
                np.save(out/('numerator-%02d.npy'%(step+1)),numerator,allow_pickle=False)
                write_predictions(out/('prediction-%02d.npz'%(step+1)), planes)
            if args.fixture:np.testing.assert_allclose(image,data['trace'][step],rtol=2e-11,atol=1e-12)
        elapsed=clock()-t
        payload=sum(prediction_bytes[native] for native in bins)
        row=dict(iteration=it,subset=sub+1,subsetWallSeconds=elapsed,postAndClearSeconds=post,imageSendSeconds=image_send,
                 forwardSeconds=forward,exchangeRatioSeconds=exchange,backwardSeconds=backward,
                 correctionReturnSeconds=t5-t4,updateSeconds=elapsed-(image_model_back_done-t),applicationMessageBytes=w.bytes-prior)
        if row['applicationMessageBytes']!=2*(image_bytes+payload):
            raise RuntimeError('Unexpected per-subset MPI payload')
        row.update(forwardGeometryKernelSeconds=forward_geometry,forwardResponseKernelSeconds=forward_response,
                   backwardGeometryKernelSeconds=backward_geometry,backwardResponseKernelSeconds=backward_response)
        if corrected:
            for enabled, prefix in ((apply_range,'range'), (apply_angular,'angular')):
                if enabled:
                    for phase in ('ForwardSeconds','TransposeSeconds'):
                        key = prefix+phase
                        row[key] = image_model.seconds[key] if not rank else 0.
        row.update(phases)
        if rank:
            row.update(predictionReadyAfterImageSeconds=ready,
                       correctionReadyAfterRatiosSeconds=t4-t3,correctionSendSeconds=t5-t4)
        else:
            row.update(predictionReadyAfterImageSeconds=None,correctionReadyAfterRatiosSeconds=None,correctionSendSeconds=0.)
        row.update(imageOutBytes=image_bytes,predictionInBytes=payload,
                   ratioOutBytes=payload,correctionInBytes=image_bytes)
        row.update({k:v-before[k] for k,v in store.io.items()})
        if timed_acq:row.update(memory.end())
        records.append(row)
        if not rank:
            print('Iteration {} subset {}/{}: {:.2f}s'.format(it,sub+1,subsets,elapsed),flush=True)
            if sub==subsets-1:
                name='iteration-{:02d}.nii'.format(it)
                export(out/name,image.reshape(shape),cfg,sel);images.append(name)
                iteration_times.append(sum(r['subsetWallSeconds'] for r in records if r['iteration']==it))
            atomic(out/'progress.json',dict(mode=mode,completedUpdates=step+1,subsets=records,images=images))
    warm={k:v-setup_io[k] for k,v in store.io.items()}
    expected=0 if args.ultrafast or store.fly else 2*sum(bool(group[step%8]) for group in store.active for step in range(8*iterations))
    if store.keep_last:
        saved=sum(any(group[step%8] for group in store.active) for step in range(8*iterations))
        if saved!=store.reusedGroups:raise RuntimeError('Group reuse count differs from plan')
        expected-=saved
    if warm['geometryLoads']!=expected or ((args.ultrafast or store.fly) and any(warm.values())):
        raise RuntimeError('Unexpected warm LOR loads: '+str(warm))
    physical_stop=physical_reads()
    physical_delta=None if physical_start is None or physical_stop is None else physical_stop-physical_start
    if store.imageClears!=args.updates or store.imageSums!=args.updates*int(args.threads>1):
        raise RuntimeError('Unexpected number of backprojection clears or reductions')
    rec=dict(geometryReloadsAvoided=store.reusedGroups,warmImageClears=store.imageClears,warmThreadReductions=store.imageSums,warmProcessPhysicalReadBytes=physical_delta,rank=rank,pid=os.getpid(),host=socket.gethostname(),lo=lo,hi=hi,groups=bounds,
             retainedEndpointWeights=store.keep_endpoints,setupSeconds=setup,setupIO=setup_io,warmIO=warm,
             subsets=records,peakProcessGiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    if store.fly:
        if store.io['geometryLoads'] or store.io['geometryPayloadBytes']:
            raise RuntimeError('Unexpected CSR load in on-the-fly reconstruction')
        rec['fly']=store.fly.receipt()
    if timed_acq:rec['peakProcessGiB']=max(rec['peakProcessGiB'],memory.max_rank/2**30)
    if rank:w.tell(json.dumps(rec,allow_nan=False).encode(),0);return
    ranks=[rec]+[json.loads(w.hear(p).tobytes()) for p in range(1,w.size)]
    os.link(out/images[-1],out/'reconstruction.nii')
    with (out/'timings.tsv').open('w') as f:
        print('rank',*records[0],sep='\t',file=f)
        for r in ranks:
            for row in r['subsets']:print(r['rank'],*row.values(),sep='\t',file=f)
    job=dict(complete=True,iterations=iterations,subsets=subsets,
        measurementAccess='resident' if resident else 'loaded',mode=mode,completedUpdates=args.updates,nodes=len(set(r['host'] for r in ranks)),
        totalRanks=w.size,ranksPerNode=args.ranks_per_node,threads=args.threads,
        operator=manifest['identity']['operator'] if manifest else OPERATOR,keepLastGroupRequested=args.keep_last_group,auditPolicy='strict',
        excludedSignalTotals=None, matchedReadout=str(readout.resolve()) if readout else None,
        selectedLORs=plan['incidentPairs'],shapeZYX=shape,request=str(args.run.resolve()) if not args.fixture else 'fixture',
        requestSha=digest(args.run/'request.json') if not args.fixture else digest(args.fixture/'fixture.npz'),
        geometrySha=plan['geometryManifestSha256'],responseSha=plan['responseManifestSha256'],
        exclusionSha=None,
        executionPlanSha=settings['executionPlanSha'],comparisonPlanSha=settings['comparisonPlanSha'],
        measuredSha=measured_sha,sourceManifestSha=digest(Path(__file__).with_name('SHA256SUMS')),
        wireSha=digest(args.build/'wire.so'),kernelSha=digest(args.build/'miphys_osem.so'),coefficientPolicy=args.coefs,
        initialSetupSeconds=setup,iterationComputeSeconds=iteration_times,totalWallSeconds=clock()-start,
        images=images,workerReports=ranks)
    if comparison:
        job.update(auditPolicy='exclude-structural-zeros',excludedSignalTotals=audit,
                   reconstructionOperator='geometric',exclusionSha=digest(out/'uncorrected-mc-support.json'))
    if timed_acq:
        job['timing']=dict(manifest['timing'],applied=timed,model=plan['timing']['model'],
            pairCheck='acquisition',subsets=[])
        if timed:job['timing'].update(pairCheck='acquisition and saved planes',maxSavedPairError=measured_error)
        for i,row in enumerate(records):
            reports=[r['subsets'][i] for r in ranks]
            nodes=[v['sampledNodeStepPeakBytes'] for v in reports if v['sampledNodeStepPeakBytes'] is not None]
            job['timing']['subsets'].append(dict(iteration=row['iteration'],subset=row['subset'],
                mpiBytes=row['applicationMessageBytes'],imageOutBytes=row['imageOutBytes'],
                predictionInBytes=row['predictionInBytes'],ratioOutBytes=row['ratioOutBytes'],correctionInBytes=row['correctionInBytes'],
                maxRankRssBytes=max(v['rankRssHighWaterBytes'] for v in reports),
                rssScope='subset' if all(v['rssScope']=='subset' for v in reports) else 'includes lifetime high-water marks',
                sampledNodeStepPeakBytes=max(nodes) if len(nodes)==job['nodes'] else None))
    if manifest and manifest['identity'].get('positronRange'):
        job['positronRange'] = dict(manifest['identity']['positronRange'], correction=bool(apply_range),
            materials=st['rangeReceipt']['model']['materials'],
            forwardSeconds=sum(r.get('rangeForwardSeconds', 0.) for r in records),
            transposeSeconds=sum(r.get('rangeTransposeSeconds', 0.) for r in records))
    if manifest and manifest['identity'].get('nonCollinearity'):
        job['nonCollinearity'] = dict(manifest['identity']['nonCollinearity'], correction=bool(flags.get('nonCollinearity')),
            forwardSeconds=sum(r.get('angularForwardSeconds', 0.) for r in records),
            transposeSeconds=sum(r.get('angularTransposeSeconds', 0.) for r in records))
    if manifest and ('timing' in manifest['identity'] or 'detectorModels' in manifest['identity'] or 'crystalVariation' in manifest['identity'] or randoms is not None or rate is not None or scatter is not None):
        raw_counts = hashlib.sha256()
        for block in sorted(manifest['blocks'], key=lambda b:b['faces']):
            raw_counts.update(np.asarray(block['faces'],dtype='<u4').tobytes())
            raw_counts.update(bytes.fromhex(block['dataSha256']))
        counts_sha = raw_counts.hexdigest()
        if timed_acq:job['timing']['countsSha256']=counts_sha
    if manifest and 'detectorModels' in manifest['identity']:
        exposure=manifest.get('physicalCounts',{}).get('exposureSeconds',1.)
        job['geometricDetector']=dict(countsSha256=counts_sha,
            energyEfficiency=bool(flags.get('energyEfficiency')),detectorPsf=bool(flags.get('detectorPsf')),
            acquisitionEffects=list(manifest['identity']['detectorModels']),
            omittedBySubset=[dict(iteration=i//subsets+1,subset=s+1,bins=n,signal=v*exposure)
                             for i,(s,n,v) in enumerate(routes.unsupported_psf)])
    if manifest and 'crystalVariation' in manifest['identity']:
        profile = st['r'].get('crystalNormalization') if flags.get('crystalNormalization') else None
        job['crystalNormalization'] = dict(countsSha256=counts_sha, applied=bool(profile), profileId=profile['id'] if profile else None,
            acquiredAt=profile['createdAt'] if profile else None, knownMaskApplied=True, drift=False)
    if rate is not None:
        record=manifest['rateEffects']
        job['rateEffects']=dict(applied=use_rates,countsSha256=counts_sha,
            **manifest['identity']['rateEffects'], **{k:record[k] for k in (
            'minimumCoincidenceLive','primaryBeforeCounts','primaryAfterCounts','randomBeforeCounts','randomAfterCounts')},
            **{k:st['electronics'][k] for k in ('groupsPerFace','maximumGroupInputCps','acceptedExpectedSingles','inputExpectedSingles')})
    if scatter is not None:
        exposure=manifest.get('physicalCounts',{}).get('exposureSeconds',1.)
        job['scatter']=dict(applied=scatter.corrected,countsSha256=counts_sha,**scatter.identity,
            estimator=scatter.audit['contract'],**{k:scatter.audit[k] for k in ('histories','acceptedSamplePairs','positiveScatterBins') if k in scatter.audit},
            expectedScatter=scatter.after*exposure,units='counts' if 'physicalCounts' in manifest else 'projection units',
            maxOmitted=max((x['omitted']*exposure for x in routes.zero_scatter),default=0.))
    if randoms is not None:
        skipped_updates = [dict(iteration=i//subsets+1,subset=row['subset'],bins=row['bins'],
            observedCounts=row['observationsOverExposure']*manifest['physicalCounts']['exposureSeconds'])
            for i,row in enumerate(routes.zero_primary)]
        job['randoms'] = dict(applied=bool(use_randoms),countsSha256=counts_sha,**randoms.identity,
            expectedRandomCounts=manifest['rateEffects']['randomAfterCounts'] if rate is not None else randoms.audit['randomExpectedCounts'],singlesStartCps=randoms.audit['singlesStartCps'],
            fullWindowNs=randoms.audit['fullWindowNs'], zeroPrimaryUpdates=skipped_updates,
            maxOmittedCounts=max((row['observedCounts'] for row in skipped_updates),default=0.))
    if manifest and 'physicalCounts' in manifest:
        job['physicalCounts'] = manifest['physicalCounts']
    job['attenuationCorrection'] = bool(st['attenuation'])
    job['empiricalDetectorCorrection'] = bool(flags.get('empiricalDetector'))
    job['readoutSha'] = digest(readout/'blocks.json') if readout else None
    atomic(out/'summary.json',job)
    print('Complete: {}'.format(out/'summary.json'),flush=True)

if __name__=='__main__':
    args=arguments().parse_args()
    w=Wire(args.build/'wire.so')
    try:solve(args,w)
    except BaseException:
        traceback.print_exc();sys.stderr.flush()
        if w.lib:w.lib.die()
        raise
    if w.lib and w.lib.done():raise RuntimeError('MPI finalization failed')
