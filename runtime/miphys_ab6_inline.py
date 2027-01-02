"""Stage the acquisition source and seal one matched readout for all dependent jobs."""
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def read(path):
    return Path(path).read_bytes()


def load(path):
    return json.loads(read(path))


def digest(path):
    return hashlib.sha256(read(path)).hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix('.inline-tmp')
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def stage(root, name):
    save(root/'progress.json', dict(stage=name, updatedAt=time.time()))


def prepare(root, *, defer_backgrounds=False):
    """Prepare native source and optional backgrounds. Forward work belongs to acquire.py."""
    import numpy as np
    import miphys_array_store_v150 as arrays
    q = load(root/'request.json')
    flags = q['acquisitionPhysics']
    if q['kind'] != 'acquisition' or q.get('inlineAb6Version') != 'experiment-ab6-inline-v2':
        raise ValueError('Expected an inline AB6 acquisition')
    base = Path(q['cache'])
    if digest(base/'manifest.json') != q['mergedProjectorV286']['geometryManifestSha256']:
        raise ValueError('Scanner changed before acquisition')
    geometry = load(base/'manifest.json')
    pair_plan = geometry.get('contract') == 'miphys-otf-pair-plan-v1'
    if pair_plan and (geometry.get('status') != 'complete' or
                      geometry.get('pairVerification', {}).get('passed') is not True):
        raise ValueError('Missing verified on-the-fly detector pair inventory')
    if not (defer_backgrounds and q.get('fileContract')) and (
            flags.get('rateEffects') or flags.get('scatter') or (flags.get('randoms') and not pair_plan)):
        raise ValueError('Missing prerequisite background or angular setup')
    cfg = geometry['configuration']
    stage(root, 'Preparing the native AB6 source')
    if q.get('nativeActivitySha256'):
        from ram_scanner import activity
        truth = activity(q)
        if list(truth.shape) != cfg['grid'][::-1]:
            raise ValueError('Native activity shape differs from the scanner grid')
    else:
        raw = gzip.decompress(base64.b64decode(q['sourceGzip'], validate=True))
        truth = np.frombuffer(raw, dtype='<f4').reshape(cfg['grid'][::-1]).astype(float)
    if not np.isfinite(truth).all() or (truth < 0).any() or not truth.any():
        raise ValueError('Expected finite nonnegative source activity')
    if not q.get('nativeActivitySha256'):
        arrays.save(root/'truth.npy', truth)
        # The viewer needs truth.npy. Keep the decoded native image on
        # rank zero for projection, scatter and singles within this MPI job.
        if defer_backgrounds and q.get('ramPlan'):
            from ram_scanner import supply_activity
            q['nativeActivitySha256'] = supply_activity(truth)
            save(root/'request.json', q)
    if flags.get('crystalVariation'):
        from types import SimpleNamespace
        from miphys_crystals_v107 import state, topology
        op = SimpleNamespace(root=base)
        eff,gain,enabled=state(op,q)
        ids,key=topology(op)
        np.savez(root/'crystal-state-v107.npz',ids=np.asarray(ids),efficiency=eff,gain=gain,enabled=enabled)
        save(root/'crystal-report.json',dict(contract=q['crystalModel']['contract'],model=q['crystalModel'],
             topologySha256=key,detectors=len(ids),disabled=int((~enabled).sum()),truthFile='crystal-state-v107.npz'))
    before = truth
    if flags.get('positronRange'):
        from miphys_positron_range_v69 import descriptor, operator, freeze, summary
        stage(root, 'Preparing the isotope range kernels')
        q['positronRangeModel'] = freeze(descriptor(q))
        save(root/'request.json', q)
        model = descriptor(q)
        op = operator(cfg, model)
        if np.any(truth[op.labels == 65535] > 0):
            raise ValueError('Source activity in undefined medium')
        before = op.forward(truth)
        arrays.save(root/'annihilation-source.npy', before)
        terms = {k: {name:v for name,v in r.items() if name!='descriptor'} for k,r in op.reports.items()}
        save(root/'positron-range.json', dict(model=summary(model), kernels=terms, sourceSum=float(truth.sum()),
             annihilationSum=float(before.sum()), outsideProjectorFraction=float(1-before.sum()/truth.sum()),
             boundary='Zero exterior, no renormalization. Out-of-projector annihilations are excluded.'))
        del op
    if q.get('savedAngularVersion') == 313:
        from miphys_angular_weights import cache_identity
        path,identity=cache_identity(q,base)
        receipt=load(root/'ab6/scanner-plan.json')['angularWeights']
        if (str(path)!=receipt['root'] or path.name!=receipt['cacheKey'] or
                digest(path/'manifest.json')!=receipt['manifestSha256'] or load(path/'manifest.json')['identity']!=identity):
            raise ValueError('Reviewed angular inventory no longer matches')
        save(root/'angular-weights.json',receipt)
    elif flags.get('nonCollinearity'):
        from miphys_gaussian_noncollinearity_v82 import descriptor, operator, summary
        gd = descriptor(q)
        if gd is None:
            raise ValueError('Expected the selected Gaussian operator')
        op = operator(cfg, gd)
        after = op.forward(before)
        arrays.save(root/'photon-source.npy', after)
        save(root/'noncollinearity-operator.json', dict(enabled=True, **summary(gd),
             sourceSum=float(before.sum()), photonSourceSum=float(after.sum()),
             undefinedMaterialSum=float(before[op.labels==65535].sum()),
             outsideOrUndefinedFraction=float(1-after.sum()/before.sum()) if before.sum()>0 else 0.,
             discretization=op.reports))
    if flags.get('attenuation') and q.get('ramPlan'):
        from otf_attenuation import read_factors, FOLDER
        read_factors(q, geometry, root/FOLDER)
    elif flags.get('attenuation') and pair_plan:
        from otf_attenuation import prepare as prepare_factors
        from miphys_otf_pairs import ensure
        source = base.parent/'scene.json'
        ensure(base, q['mergedProjectorV286']['geometryManifestSha256'],
               source if source.is_file() else q['experiment'], workers=1)
        stage(root, 'Preparing on-the-fly attenuation from the frozen mu-map')
        q['onFlyAttenuationSha256'] = prepare_factors(root, q)
        save(root/'request.json', q)
    elif flags.get('attenuation') and not q.get('fileContract'):
        from miphys_pair_attenuation_v309 import SavedAttenuationProjector
        stage(root, 'Preparing pair attenuation from the saved geometry')
        projector = SavedAttenuationProjector(q)
        if not projector.use_attenuation or not projector.attenuation_root:
            raise ValueError('No verified attenuation factors')
        target = root/'merged-application-v286'/'compact301-ab6'
        target.mkdir(parents=True,exist_ok=True)
        save(target/'manifest.json',dict(postResponseV290=dict(identity=dict(descriptor=q['mergedProjectorV286'])),
             savedAttenuationOperator=dict(enabled=True,identity=projector.attenuation_identity,
                                           factorRoot=str(projector.attenuation_root))))
    if flags.get('randoms') and not defer_backgrounds:
        prepare_randoms(root, q)
    stage(root, 'Projecting the AB6 measurement')


def prepare_randoms(root, q, world=None):
    """Freeze matched #8 rates without projecting an intermediate primary image."""
    from types import SimpleNamespace
    import miphys_array_store_v150 as arrays
    from miphys_progress_v150 import atomic
    from miphys_randoms_v104 import acquisition
    root = Path(root)
    ready = root/'ab6-background-ready'
    ready.unlink(missing_ok=True)
    base = Path(q['cache'])
    manifest = load(base/'manifest.json')
    if (digest(base/'manifest.json') != q['mergedProjectorV286']['geometryManifestSha256']
            or manifest.get('status') != 'complete'
            or not ((manifest.get('contract') == 'miphys-otf-pair-plan-v1'
                     and manifest.get('pairVerification', {}).get('passed') is True)
                    or (manifest.get('contract') == 'miphys-merged-angular-projector-v2'
                        and manifest.get('step1Verification', {}).get('passed') is True
                        and manifest['step1Verification'].get('complete') is True))
            or (not q.get('fileContract') and any(q['acquisitionPhysics'].get(k) for k in ('scatter', 'rateEffects')))):
        raise ValueError('Invalid #8 request or unverified projector')
    op = SimpleNamespace(root=base, manifest=manifest)
    if q['acquisitionPhysics'].get('empiricalDetector'):
        from miphys_empirical_detector_v109 import validate
        validate(q)
        if q['empiricalDetectorModel']['sha256'] != q['mergedProjectorV286']['modelSha256']:
            raise ValueError('Singles detector response and compact #12 table differ')
    with arrays.session():
        receipt = acquisition(root, q, op, lambda p: atomic(root/'progress.json', p),
                              background_only=True, world=world)
    if digest(root/'randoms-v104/background/blocks.json') != receipt['backgroundManifestSha256']:
        raise ValueError('Matched randoms inventory changed before publication')
    if q['acquisitionPhysics'].get('rateEffects'):
        from miphys_rate_effects_v105 import prepare_matched
        prepare_matched(root, q, op)
    ready.write_text('ready\n')
    return receipt


def finish_backgrounds(w, config):
    """Only the original acquisition owns the source, backgrounds and rate curves."""
    from ram_scanner import share
    root = Path(config['stages'][0]['folder']).parent
    q = load(root/'request.json') if not w.rank else None
    scatter = share(w, bool(q and q['acquisitionPhysics'].get('scatter')))
    if scatter:
        from ab6_scatter import prepare as scatter_prepare
        scatter_prepare(w, root, q)
    flags = q['acquisitionPhysics'] if not w.rank else {}
    distributed = share(w, bool(w.size > 1 and flags.get('empiricalDetector')
                               and flags.get('attenuation') and q.get('attenuationMap')
                               and (flags.get('randoms') or flags.get('rateEffects'))))
    if distributed and w.rank:
        from miphys_randoms_v104 import mpi_singles
        mpi_singles(w, root)
    if not w.rank:
        if any(q['acquisitionPhysics'].get(k) for k in ('randoms', 'rateEffects')):
            stage(root, 'Preparing matched singles and electronics')
            prepare_randoms(root, q, world=w if distributed else None)
        else:
            (root/'ab6-background-ready').write_text('ready\n')
        stage(root, 'Projecting the AB6 measurement')


def bind(folder):
    """Attach only verified acquisition-dependent identities. AB6 checks the actual arrays."""
    r = load(folder/'request.json')
    acq = Path(r['acquisition'])
    q = load(acq/'request.json')
    if q['mergedProjectorV286'] != r['mergedProjectorV286'] or q['pipelineRunId'] != r['pipelineRunId']:
        raise ValueError('Mismatched background acquisition')
    if not (acq/'ab6-background-ready').is_file():
        raise ValueError('Acquisition prerequisites are incomplete')
    if r.get('matchedRandomsVersion') == 1:
        audit = load(acq/'randoms-report.json')
        if audit.get('matchedRandomsVersion') != 1 or audit['model'] != q['randomsModel']:
            raise ValueError('Randoms setup changed')
        r['randomsBackgroundSha256'] = audit['backgroundManifestSha256']
    if r.get('matchedRateVersion') == 1:
        r['rateReceiptSha256'] = digest(acq/'rate-effects-v105/matched/receipt.json')
    if r.get('matchedScatterVersion') == 1:
        audit = load(acq/'scatter-report.json')
        if audit['settings'] != q['scatterModel']['settings'] or audit.get('matchedScatterVersion') != 1:
            raise ValueError('Scatter settings differ from acquisition')
        if 'acceptedSamplePairs' in audit and sum(audit['acceptedSamplePairs']) > audit['settings']['coupledHistories']:
            raise ValueError('Scatter inventory exceeds plan')
        r['scatterInventorySha256'] = audit['inventorySha256']
    save(folder/'request.json',r)


def check(folder, publish=False):
    r = load(folder/'request.json')
    acq = Path(r['acquisition']).resolve()
    q = load(acq/'request.json')
    receipt = load(folder/'reqon-readout.json')
    plan = load(folder/'execution.json')
    if (r.get('inlineParentRun',r.get('pipelineRunId')) != q['pipelineRunId'] or
            q['mergedProjectorV286'] != r['mergedProjectorV286']):
        raise ValueError('Mismatched inline acquisition')
    path = Path(plan['matchedReadout'])
    if path.parent.resolve()!=acq or receipt['readout']!=str(path) or receipt['executionPlanSha']!=digest(folder/'execution.json'):
        raise ValueError('Mismatched readout path or execution plan')
    manifest = path/'blocks.json'
    if receipt['readoutSha256']!=digest(manifest):
        raise ValueError('Readout changed during verification')
    state = dict(contract='miphys-inline-ab6-readout-v2', pipelineRunId=q['pipelineRunId'],
                 acquisitionRequestSha=digest(acq/'request.json'),readoutSha256=receipt['readoutSha256'],
                 readout=str(path))
    if q.get('ramPlan'):state['mpiScanner']=q['mergedProjectorV286']
    marker = acq/'ab6-measurement.json'
    if publish:
        if folder.resolve()!=acq/'ab6':
            raise ValueError('Only the acquisition job may publish a readout')
        doc = load(manifest)
        if not doc.get('complete') or not doc.get('blocks') or doc['identity']['acquisitionRequestSha']!=state['acquisitionRequestSha']:
            raise ValueError('Incomplete AB6 measurement')
        if not q.get('monteCarlo') and q.get('fileContract') and q.get('matchedScatterVersion') == 1:
            report = load(acq/'scatter-report.json')
            if report['inventorySha256'] != r.get('scatterInventorySha256'):
                raise ValueError('Scatter inventory changed before AB6 publication')
            exposure = doc['physicalCounts']['exposureSeconds']
            total = doc['physicalCounts']['expectedCounts']
            scatter = doc['scatter']
            random = (load(acq/'randoms-report.json')['randomExpectedCounts']
                      if q.get('matchedRandomsVersion') == 1 else 0.)
            primary = (doc['rateEffects']['primaryBeforeCounts']/exposure if 'rateEffects' in doc
                       else max(0., (total-random)/exposure-scatter['before']))
            report.update(primarySum=primary, scatterFraction=scatter['before']/(primary+scatter['before']),
                          scatterExpectedCounts=scatter['after']*exposure)
            save(acq/'scatter-report.json', report)
        if not q.get('monteCarlo') and q.get('fileContract') and q.get('matchedRateVersion') == 1:
            rates = doc['rateEffects']
            electronics = load(acq/'rate-effects-v105/matched/receipt.json')
            save(acq/'rate-effects-report.json', dict(contract=q['rateEffectsModel']['contract'],
                 receiptSha256=r['rateReceiptSha256'], counts=rates, **electronics))
            report = load(acq/'randoms-report.json')
            report.update(primaryBeforeRateCounts=rates['primaryBeforeCounts'],
                          primaryExpectedCounts=rates['primaryAfterCounts'],
                          randomExpectedCounts=rates['randomAfterCounts'],
                          randomEquivalentRateSum=rates['randomAfterCounts']/doc['physicalCounts']['exposureSeconds'],
                          randomFraction=rates['randomAfterCounts']/doc['physicalCounts']['expectedCounts'])
            save(acq/'randoms-report.json', report)
        if q.get('matchedRandomsVersion') == 1:
            report = load(acq/'randoms-report.json')
            if not q.get('monteCarlo') and report.get('primaryFromAb6'):
                if report['backgroundManifestSha256'] != r.get('randomsBackgroundSha256'):
                    raise ValueError('Randoms inventory changed before AB6 publication')
                total = doc['physicalCounts']['expectedCounts']
                random = report['randomExpectedCounts']
                if not (0 <= random <= total * (1 + 2e-12) and total > 0):
                    raise ValueError('Invalid AB6 randoms count accounting')
                primary = total-random-doc.get('scatter', {}).get('after', 0.)*doc['physicalCounts']['exposureSeconds']
                report.update(primaryExpectedCounts=max(0.,primary),
                              randomFraction=min(1.,random/total))
                save(acq/'randoms-report.json',report)
        save(marker,state)
        save(acq/'ab6-acquisition.json', dict(**state, seconds=doc['seconds'],mode=plan['mode'],
             positiveBins=doc['positiveBins'], measuredSignal=doc['measuredSignal'],
             physicalCounts=doc.get('physicalCounts'),nodes=plan['nodes'],ranksPerNode=plan['ranksPerNode']))
        stage(acq,'AB6 measurement verified')
        (acq/'complete').write_text('complete\n')
    elif not (acq/'complete').is_file() or load(marker)!=state:
        raise ValueError('AB6 acquisition identity or measurement hash changed')


if __name__=='__main__':
    action=sys.argv[1]
    if action=='prepare':
        prepare(Path.cwd())
    elif action=='bind':
        bind(Path.cwd())
    elif action in ('publish','verify'):
        check(Path.cwd(),action=='publish')
    else:
        raise ValueError('Unknown AB6 step')
