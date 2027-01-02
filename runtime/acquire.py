"""Generate one matched 9x9 detector readout from the original simulated activity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback
from types import SimpleNamespace

import numpy as np
from exchange import Wire
from execution import rank_assignment
from forward import read_tables
from group_store import RankStore
from inputs import readjson, segments_for_range, state
from matched_readout import block_name, identity
from operator3 import Kernel
from plan import atomic, digest

SPARSE = np.dtype([('index','<u4'), ('value','<f8')])


def load_truth(st):
    import miphys_array_store_v150 as arrays
    q = st['q']
    effects = q['acquisitionPhysics']
    extra = [key for key, enabled in effects.items()
             if enabled and key not in ('empiricalDetector', 'attenuation', 'countStatistics', 'positronRange', 'nonCollinearity','crystalVariation','randoms','rateEffects','scatter','tof')]
    other_models = [key for key in ('detectorPsfModel',
                    'energyEfficiencyModel',) if q.get(key)]
    if st.get('direct'):
        extra=[key for key in extra if key not in ('energyEfficiency','detectorPsf')]
        other_models=[key for key in other_models if key not in ('energyEfficiencyModel','detectorPsfModel')]
    if q.get('kind') != 'acquisition' or extra or other_models:
        raise ValueError(f'Unsupported physics for the AB6 matched acquisition. '
                         f'Check the acquisition physics and model fields: {extra + other_models}')
    path = st['acq']/'truth.npy'
    if q.get('nativeActivitySha256'):
        from ram_scanner import activity
        truth = activity(q)
    else:
        truth = np.ascontiguousarray(arrays.load(path, allow_pickle=False), dtype='<f8')
    if truth.shape != tuple(st['shape']) or not np.isfinite(truth).all() or (truth < 0).any() or not truth.any():
        raise ValueError(f'Invalid native-grid acquisition activity at {path}; expected {st["shape"]}')
    return truth.reshape(-1)


def tile_pointers(op,tiles):
    rect = op.rect.copy()
    ptrs = np.zeros(len(rect), dtype=np.uintp)
    for tile, bounds in enumerate(op.rect):
        r,h,c,k = map(int,bounds)
        if r < 0:
            continue
        if tile in tiles:
            rr,cc,old = tiles[tile]
            top,left = min(r,rr),min(c,cc)
            bottom,right = max(h,rr+old.shape[0]),max(k,cc+old.shape[1])
            if (top,left,bottom-top,right-left) == (rr,cc,*old.shape):
                block = old
            else:
                block = np.zeros((bottom-top,right-left), dtype='<f8')
                block[rr-top:rr-top+old.shape[0],cc-left:cc-left+old.shape[1]] = old
            r,h,c,k = top,bottom,left,right
        else:
            block = np.zeros((h-r,k-c), dtype='<f8')
        tiles[tile] = r,c,block
        rect[tile] = r,r+block.shape[0],c,c+block.shape[1]
        ptrs[tile] = block.ctypes.data
    return ptrs,rect


def forward_group(op,truth,tiles,timing_tiles=None):
    op.geometry(truth,8,False)
    ptrs,rect=tile_pointers(op,tiles)
    for sub in range(8):op.response(sub,False,ptrs,rect)
    if timing_tiles is None:return
    lines=np.zeros((op.timing.width,len(op.pairs)))
    op.timing.apply(op,8,truth,False,lines)
    pointers=[tile_pointers(op,plane)[0] for plane in timing_tiles]
    ids=np.arange(len(rect))
    flip=ids//op.nf>ids%op.nf
    original=op.line
    for t,line in enumerate(lines):
        op.line=line
        ptrs=np.where(flip,pointers[-1-t],pointers[t])
        for sub in range(8):op.response(sub,False,ptrs,rect)
    op.line=original


def packets(tiles):
    header, views = [], []
    for tile,(r,c,arr) in tiles.items():
        rows = np.flatnonzero(arr.any(axis=1))
        if not len(rows):
            continue
        cols = np.flatnonzero(arr.any(axis=0))
        view = arr[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
        nnz = int(np.count_nonzero(view))
        sparse = view.size < 2**32 and nnz * SPARSE.itemsize < view.nbytes
        header.append([tile, r+int(rows[0]), c+int(cols[0]), *view.shape, nnz if sparse else 0])
        views.append(view)
    return header, views


def gather(wire, tiles, nf, pos, ordered=False):
    header, views = packets(tiles)
    if wire.rank:
        wire.tell(json.dumps(header).encode(), 0)
        for row,view in zip(header,views):
            if row[-1]:
                payload = np.empty(row[-1], dtype=SPARSE)
                indices = np.flatnonzero(view)
                payload['index'] = indices
                payload['value'] = view.flat[indices]
            else:
                payload = np.ascontiguousarray(view)
            wire.transfer(payload, 0, True)
        return None

    blocks = {}
    def destination(tile, r, c, height, width):
        a,b = divmod(tile,nf)
        x,y = r-a*pos,c-b*pos
        if (not 0 <= a < nf or not 0 <= b < nf or a == b
                or not 0 <= x < x+height <= pos or not 0 <= y < y+width <= pos):
            raise ValueError('Invalid oriented detector rectangle')
        key = (min(a,b),max(a,b))
        if key not in blocks:
            blocks[key] = np.zeros((pos,pos), dtype='<f8')
        block = blocks[key] if a<b else blocks[key].T
        return block[x:x+height,y:y+width]

    for (tile,r,c,h,k,_),view in zip(header,views):
        target = destination(tile,r,c,h,k)
        target += view
    views.clear()
    tiles.clear()
    for sender in range(1,wire.size):
        peer = sender if ordered else wire.lib.ready_worker()
        if not 0 < peer < wire.size:
            raise RuntimeError('MPI could not identify a completed acquisition worker')
        for tile,r,c,h,k,count in json.loads(wire.hear(peer).tobytes()):
            target = destination(tile,r,c,h,k)
            if count:
                payload = np.empty(count, dtype=SPARSE)
                wire.transfer(payload, peer, False)
                ix = payload['index']
                target.flat[ix] = target.flat[ix] + payload['value']
            else:
                payload = np.empty((h,k), dtype='<f8')
                wire.transfer(payload, peer, False)
                target += payload
    return blocks


def count_block(rates, faces, model):
    from miphys_count_statistics_v96 import BATCH, rng

    # Root has finished summing every worker's predictions for these bins.
    # Reuse the block's storage; only one batch of means/draws is temporary.
    means = rates.reshape(-1)
    means *= model['exposureSeconds']
    if not np.isfinite(means).all() or means.max() > 1e15:
        raise ValueError('Invalid physical count mean or mean above 1e15 per bin')
    expected = float(means.sum())
    if not model['settings']['poisson']:
        return rates, expected
    draws = rates.view('<i8')
    stream = rng(model['settings']['seed'], 'faces:' + str(list(faces)))
    for start in range(0, means.size, BATCH):
        sl = slice(start, start + BATCH)
        draws.reshape(-1)[sl] = stream.poisson(means[sl])
    return draws, expected


def acquire(args, wire):
    start = perf_counter()
    settings = rank_assignment(args.execution_plan, wire, None if getattr(args,'inline',False) else 'acquisition')
    plan = readjson(settings['scannerPlan'])
    st = state(settings['scannerRun'], plan, acquiring=True, wire=wire)
    if plan['incidentPairs'] != settings['incidentPairs']:
        raise ValueError('The execution plan and scanner have different LOR counts')
    hm = getattr(args, 'hm', None)
    if bool(st['q'].get('monteCarlo')) != bool(hm):
        raise ValueError('The measurement method differs from the frozen acquisition')
    if hm:
        from miphys import monte_carlo
        measured = monte_carlo.collect(wire, hm, st)
        # Only a global coincidence processor needs an estimate of the primary
        # load. Its reference projection must never generate the observations.
        rate = st['q'].get('rateEffectsModel', {}).get('settings', {})
        if not rate.get('coincidenceDeadTimeNs'):
            if not wire.rank:
                args.out.mkdir(parents=True, exist_ok=False)
                monte_carlo.publish(args, st, plan, identity(st,plan), measured, {}, start)
            return
    if wire.rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        truth = load_truth(st)
        receipt = identity(st,plan)
        model = receipt.get('countStatisticsModel')
        if model is not None:
            activity = float(truth.sum()) * st['scale']
            if not np.isclose(activity, model['source']['rasterActivityBq'], rtol=2e-6, atol=1e-5):
                raise ValueError('Physical source activity differs from the frozen raster activity')
        truth_sha = hashlib.sha256(truth).hexdigest()
        projected_source = 'truth.npy'
        if receipt.get('nonCollinearity') and not st.get('applyAngularRows'):
            from angular_image import photon_source
            input_sum = st['rangeReceipt']['annihilationSum'] if receipt.get('positronRange') else truth.sum()
            truth = photon_source(st, input_sum)
            projected_source = 'photon-source.npy'
        elif receipt.get('positronRange'):
            from range_image import annihilation_source
            truth = annihilation_source(st, truth, st['rangeReceipt'])
            projected_source = 'annihilation-source.npy'
        projected_sha = truth_sha if projected_source == 'truth.npy' else hashlib.sha256(truth).hexdigest()
        description = 'in-memory source' if st['q'].get('nativeActivitySha256') else projected_source
        print(f'Projecting the {description} on the {tuple(st["shape"])} activity image '
              f'on {wire.size} persistent acquisition ranks.', flush=True)
    else:
        truth = np.empty(int(np.prod(st['shape'])), dtype='<f8')
    wire.image(truth)
    cuts = settings['assignment']['cuts']
    groups = list(zip(cuts,cuts[1:]))
    resident = getattr(args, 'inline', False) and settings['mode']=='ultrafast'
    if resident and len(groups)!=1:
        raise ValueError('Resident acquisition needs one complete span per rank')
    cache = settings.get('coefficientCache')
    options = SimpleNamespace(rank=wire.rank,threads=settings['threadsPerRank'], cache=cache,
                              operator_cache=getattr(args,'operator_cache',None),
                              coefs='reuse' if cache else 'compute', build=args.build, keep_last_group=False)
    session = getattr(args, 'session', None)
    if session is not None:
        options.session = session
    tables = session.tables(plan, st) if session is not None else read_tables(plan,st['cm'])
    store = RankStore(options, Kernel(args.build/'miphys_osem.so'), plan, st, tables,
                      (cuts[0],cuts[-1]), segments_for_range(plan,cuts[0],cuts[-1]),
                      dict(groups=groups, retainEndpoints=resident or settings['mode']=='onfly'),
                      'onfly' if settings['mode']=='onfly' else ('ultrafast' if resident else 'conventional'))
    if (settings['mode']=='onfly') != (store.fly is not None):
        raise RuntimeError('Acquisition mode mismatch')
    if store.fly and wire.lib.stage_barrier():raise RuntimeError('Missing rank in acquisition')
    tiles = {}
    timing_tiles=[{} for _ in range(store.timing.width)] if store.timing and not hm else None
    for i in range(len(groups)):
        if wire.rank == 0:
            print(f'Rank 0 projecting LOR group {i+1}/{len(groups)}', flush=True)
        op = store.load(i)
        op.mass = None
        forward_group(op,truth,tiles,timing_tiles)
        del op
    if store.fly:
        if any(store.io[k] for k in ('geometryLoads','geometryPayloadBytes','coefficientReadBytes')):
            raise RuntimeError('Stored geometry in on-the-fly acquisition')
        row = dict(rank=wire.rank,io=store.io,visits=store.fly.receipt())
        from ram_scanner import gather as gather_rows
        rows = gather_rows(wire, [row])
        if not wire.rank:
            atomic(args.out/'onfly-ranks.json', rows)
    store.operators.clear()
    # Preserve the summation order across scheduler and transport jitter.
    # This also keeps the rates entering seeded count generation repeatable.
    blocks = gather(wire,tiles,store.nf,store.pos,ordered=bool(timing_tiles) or store.fly is not None)
    if timing_tiles:
        from tof import AcquisitionPlanes
        stream=AcquisitionPlanes(wire,timing_tiles,store.nf,store.pos)
        del timing_tiles
    if wire.rank:
        return

    entries = []
    signal = 0
    expected_counts = 0.0
    positive = 0
    channels = None
    if receipt.get('crystalVariation') and not st.get('direct'):
        from crystal_channels import acquisition_channels, apply_block
        channels = acquisition_channels(st)
    psf=None
    if st.get('direct') and st['q']['acquisitionPhysics'].get('detectorPsf'):
        from geometric_detector import face_response
        psf=face_response(st)
    if channels is not None:
        for key,value in blocks.items():
            apply_block(value,key,channels)
    from combined_detector import measured_mask
    mask=measured_mask(st)
    def apply_detector(key,primary):
        if psf is not None:primary=np.ascontiguousarray(psf.apply(*key,primary))
        if mask is not None:
            from crystal_channels import apply_block
            apply_block(primary,key,mask)
        return primary
    support_hash={}
    if psf is not None and not hm:
        from detector_support import SupportWriter
        support_writer=SupportWriter(args.out, st['q'].get('fileContract') == 'miphys-hd-measurements-v1')
    if mask is not None or psf is not None:
        for key,value in blocks.items():
            if psf is not None and not hm:
                support_hash[key]=support_writer.save('ideal-support-'+block_name(*key),np.packbits(value>0))
            blocks[key]=apply_detector(key,value)
    if hm:
        monte_carlo.publish(args, st, plan, receipt, measured, blocks, start)
        return
    scatter=None
    if 'scatter' in receipt:
        from scatter_background import SavedScatter
        scatter=SavedScatter(st,plan)
    rates=None
    rate_record=None
    if 'rateEffects' in receipt:
        from rate_survival import Tables,prepare
        rate_record=prepare(st,args.out,blocks,scatter)
        rates=Tables(st,args.out,rate_record,primary=True,random='randoms' in receipt,acquiring=True)
        rate_record.update(primaryBeforeCounts=0.,primaryAfterCounts=0.,randomBeforeCounts=0.,randomAfterCounts=0.)
    if scatter is not None:scatter.apply_survival(rates)
    background = None
    if 'randoms' in receipt:
        from random_background import SavedRandoms
        background = SavedRandoms(st,plan)
    handoff=getattr(args,'handoff',None)
    if handoff is not None:
        # Consume the gathered blocks in place. The ordinary durable readout
        # is still written and sealed for independent reconstructions.
        handoff['counts']={}
        if background:handoff.update(background={},use_randoms=True)
        if scatter is not None:handoff['scatter']=scatter
    face_blocks = background.blocks() if background else ((key,None) for key in sorted(set(blocks) | (scatter.bins.keys() if scatter else set())))
    max_expected_error=max_count_error=0.
    positive_timing_bins=0
    if store.timing:
        from tof import publish_planes
        from miphys_tof_v106 import random_weights
        rw=random_weights(st['q']['tofModel'])
    # One bounded, indexed stream per public acquisition. Leave the original
    # per-block layout in place for legacy readers and prepared stages.
    writer = timing_writer = None
    if st['q'].get('fileContract') == 'miphys-hd-measurements-v1':
        from miphys_array_store_v150 import Writer, INDEX
        writer = Writer(args.out, pack_bytes=32*2**20)
        if store.timing:
            timing_writer = Writer(args.out/'timing', pack_bytes=32*2**20)
    for (a,b), random_rate in face_blocks:
        y = blocks.pop((a,b),None)
        if y is None:
            y = np.zeros_like(random_rate) if random_rate is not None else np.zeros((store.pos,store.pos))
        support={}
        if psf is not None:
            if (a,b) not in support_hash:
                support_hash[(a,b)]=support_writer.save('ideal-support-'+block_name(a,b),np.zeros((y.size+7)//8,np.uint8))
            support['idealSupportSha256']=support_hash[(a,b)]
        if rates is not None:
            exposure=model['exposureSeconds']
            rate_record['primaryBeforeCounts']+=float(y.sum())*exposure
            y*=rates.primary_block((a,b))
            rate_record['primaryAfterCounts']+=float(y.sum())*exposure
            if random_rate is not None:
                rate_record['randomBeforeCounts']+=float(random_rate.sum())*exposure
                random_rate=random_rate*rates.random_block((a,b))
                rate_record['randomAfterCounts']+=float(random_rate.sum())*exposure
        if scatter is not None:scatter.add((a,b),y)
        if not np.isfinite(y).all() or np.any(y < 0):
            raise ValueError(f'Invalid acquisition signal on faces {(a,b)}')
        if model is not None:
            if random_rate is not None:
                y += random_rate  # saved in the same counts / exposure units as primary
            if store.timing:
                key=(a,b)
                expected_pair=y*model['exposureSeconds']
                ideal=np.empty((store.timing.width,(y.size+7)//8),np.uint8) if psf is not None else None
                def timing_mean(t):
                    mu=stream.plane(key,t)
                    if channels is not None:apply_block(mu,key,channels)
                    if psf is not None:
                        ideal[t]=np.packbits(mu>0)
                    mu=apply_detector(key,mu)
                    if rates is not None:mu*=rates.primary_block(key)
                    if scatter is not None:scatter.add_timed(key,t,mu)
                    if random_rate is not None:mu+=rw[t]*random_rate
                    mu*=model['exposureSeconds']
                    return mu
            y, expected = count_block(y, (a,b), model)
            expected_counts += expected
            if expected_counts > 1e18:
                raise ValueError('Expected dataset exceeds 1e18 counts')
        name = block_name(a,b)
        if writer is None:
            # The WEBWORLD viewer reads individual .npy blocks. Verify the
            # extent on the open descriptor without reopening each block.
            with (args.out/name).open('wb') as target:
                np.save(target, y, allow_pickle=False)
                target.flush()
                if os.fstat(target.fileno()).st_size != target.tell():
                    raise ValueError('Truncated generated detector block: '+name)
        else:
            writer.save(name, y)
        if store.timing:
            sha,count,err,raw_err=publish_planes(args.out,(a,b),y,expected_pair,model,store.timing.width,timing_mean,timing_writer)
            support['tofSha256']=sha
            positive_timing_bins+=count
            if ideal is not None:
                support_writer.save('tof-ideal-support-%04d-%04d.npy'%key,ideal)
                support['tofIdealSupportSha256']=hashlib.sha256(ideal).hexdigest()
            max_expected_error=max(max_expected_error,err)
            max_count_error=max(max_count_error,raw_err)
        entries.append(dict(faces=[a,b], file=name, dataSha256=hashlib.sha256(y).hexdigest(),**support))
        if handoff is not None:
            handoff['counts'][a,b]=y
            if random_rate is not None:
                random_rate.flags.writeable=False
                handoff['background'][a,b]=random_rate
        signal += int(y.sum(dtype=np.int64)) if y.dtype.kind == 'i' else float(y.sum())
        positive += int(np.count_nonzero(y))
    if writer is not None:
        writer.close()
    if store.timing and stream.routes:raise ValueError('Timing stream contains a face pair absent from the scalar acquisition')
    if blocks:
        raise ValueError('Primary blocks missing from the saved randoms inventory')
    source_signal = expected_counts if model is not None else signal
    if source_signal <= 0 or not np.isfinite(signal):
        raise ValueError('Source produced no finite positive acquisition signal')
    stats = {'rateEffects':rate_record} if rates is not None else {}
    if psf is not None:
        support_writer.close()
        if support_writer.writer is not None:
            stats['psfSupportIndexSha256']=digest(args.out/'psf-support'/INDEX)
    if writer is not None:
        stats['arrayIndexSha256'] = digest(args.out / INDEX)
    if timing_writer is not None:
        timing_writer.close()
        stats['timingIndexSha256'] = digest(args.out/'timing'/INDEX)
    if store.timing:
        stats['timing']=dict(bins=store.timing.width,positiveTimingBins=positive_timing_bins,detectorPairsChecked=len(entries)*store.pos**2,
                             maxExpectedPairError=max_expected_error,maxMeasuredPairError=max_count_error)
    if scatter is not None:stats['scatter']=dict(before=scatter.before,after=scatter.after)
    if model is not None:
        settings = model['settings']
        stats['physicalCounts'] = dict(expectedCounts=expected_counts, measuredCounts=signal,
            poisson=settings['poisson'], seed=settings['seed'], durationSeconds=settings['durationSeconds'],
            exposureSeconds=model['exposureSeconds'], isotope=model['isotope'], units='coincidence counts',
            numpyVersion=np.__version__, sampler='Philox' if settings['poisson'] else None)
    atomic(args.out/'blocks.json',dict(contract=receipt['contract'], **stats, complete=True, identity=receipt, blocks=entries,
           truthSha256=truth_sha, kernelSha256=digest(args.build/'miphys_osem.so'), sourceGridZYX=list(st['shape']), sourceFile=None if st['q'].get('nativeActivitySha256') else str(st['acq']/projected_source), projectedSourceSha256=projected_sha,
           attenuation=bool(st['attenuation']), attenuationFolder=str(st['attenuation'][0]) if st['attenuation'] else None,
           positiveBins=positive, measuredSignal=signal, seconds=perf_counter()-start))
    if handoff is not None:handoff['generated_sha']=digest(args.out/'blocks.json')
    print(f'Complete matched readout: {positive:,} positive bins, signal {signal:.12g}, '
          f'{perf_counter()-start:.1f}s. {args.out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution-plan', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--inline',action='store_true')
    args = parser.parse_args()
    wire = Wire(args.build/'wire.so')
    try:
        acquire(args,wire)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        wire.lib.die()
        raise
    if wire.lib.done():
        raise RuntimeError('MPI finalization failed')
