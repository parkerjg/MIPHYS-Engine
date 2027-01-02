"""Plan a file-driven HD or HM acquisition or a fresh ReQon session on the coordinator."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import uuid

from . import _local_modules

_local_modules()

from build import RUNTIME, RECEIPT, check_build, driver_hashes, verify
from plan import atomic, digest
from . import inputs, layout, stored, effects, backgrounds, source_models, detector_models

from .measurement import FILE_CONTRACT as DATASET, SEAL, open_measurement


def read(path):
    return json.loads(path.read_bytes())


def geometry(path, expected):
    raw = (path / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Geometry manifest differs from the selected scanner')
    return json.loads(raw)


def _native_config(src, settings):
    cfg = {key: src[key] for key in ('grid', 'fovMm', 'centerMm', 'nativeSliceMm')}
    return dict(cfg, maxObliquityDeg=settings['maxObliquityDeg'],
                maxRingDifference=settings['maxRingDifference'])


def _new(args, acq, device):
    from ram_scanner import supply_activity
    spec = inputs.acquisition(args.settings)
    if getattr(args, 'method', None) == 'geant4':
        # This switch belongs to HD generation. Keep the user's selection in
        # provenance while binding a model with no second count draw.
        args.hd_poisson = spec['poisson']
        spec = dict(spec, poisson=False)
    src = inputs.source(args.source, scene_path=args.scene)
    cfg = _native_config(src, spec)
    model = device['model'] if spec['empiricalDetector'] else None
    if spec['empiricalDetector'] and not model:
        raise ValueError('Acquisition #12 requires a scanner calibration')
    if spec['attenuation'] and src['attenuation'] is None:
        raise ValueError('Acquisition #3 requires an attenuation map')
    background = getattr(args, 'support_background_cm_inv', None)
    if background is not None:
        if not spec['attenuation'] or 'attenuationSupport' not in src:
            raise ValueError('Support contact requires #3, an explicit voxel map and a hardware support')
        src['supportBackgroundCmInv'] = background
    if spec.get('scatter') and 'attenuationGeometry' in src:
        # Check the same full-envelope condition as runtime before allocating MPI.
        from miphys_scatter_pipeline_v94 import validate_domain
        validate_domain(dict(attenuationMap=src['attenuationGeometry']), cfg)
    scene = device['scene']
    ram = manifest = None
    if args.strategy == 'onfly':
        if args.projector is not None:
            raise ValueError('Omit --projector for onfly acquisition')
        ram, descriptor, scanner = layout.onfly(scene, cfg, model)
        scanner['geometry'] = str(acq / 'ram-scanner/weights')
    else:
        if args.projector is None:
            raise ValueError('Saved strategies require --projector pointing to V2 weights')
        scanner = stored.inspect(args.projector, scene, cfg)
        descriptor = dict(geometryManifestSha256=scanner['geometryManifestSha256'])
        manifest = geometry(Path(scanner['geometry']), descriptor['geometryManifestSha256'])
        if model:
            scanner.update(detectorOperator='directional', dimensions=device['dimensions'])
    physics = dict(countStatistics=True, empiricalDetector=bool(model),
                   randoms=bool(spec['randoms']), attenuation=spec['attenuation'])
    q = dict(kind='acquisition', fileContract=DATASET, scannerSha256=device['sha256'],
             sourceSha256=src['sourceSha256'],
             nativeGrid=cfg, pipelineRunId=uuid.uuid4().hex, cache=scanner['geometry'],
             mergedProjectorV286=descriptor, experiment=scene, acquisitionPhysics=physics,
             countStatisticsModel=inputs.counts(src, spec), response='geometric-density-v1',
             nativeActivitySha256=supply_activity(src['activity']),
             inlineAb6Version='experiment-ab6-inline-v2', compactPipelineVersion=301,
             nodes=args.nodes, workers=args.ranks_per_node, memoryGbPerNode=args.memory_gib)
    if 'sceneSha256' in src:
        q['sceneSha256'] = src['sceneSha256']
    if spec['attenuation'] and 'attenuationSupport' in src:
        # Support placement belongs to this acquisition, never to the scanner
        # plan or the detector-pair identity.
        q['experiment'] = dict(scene, scene=dict(objects=[src['attenuationSupport']]))
        frozen = inputs.attenuation_descriptor(src, acq)
        if 'supportContact' in frozen:
            print('Support contact | preserved foreground, table replaces declared background |',
                  frozen['supportContact'], flush=True)
        print('Support included in #3 primary and singles attenuation.'
              + (' Object scatter uses the labelled volume only.' if spec.get('scatter') else ''), flush=True)
    if ram:
        q['ramPlan'] = ram
    if spec['randoms']:
        q.update(randomsModel=spec['randoms'], matchedRandomsVersion=1)
    if model:
        q['empiricalDetectorModel'] = model
    q['sourceEffectsVersion'] = 289
    for op in effects.operators():
        op.configure(q, scanner, spec, src, device, args)
    for key in effects.OPTIONAL:
        if bool(physics.get(key)) != (spec.get(key, False) is not False):
            raise ValueError(f'No operator configured for {key}')
    return q, scanner, manifest, src


def _existing(args, data, device):
    """Recover a standalone Engine forward model from the sealed measurement."""
    acq, q, sealed = data.root, data.request, data.seal
    recorded = q['experiment']
    shapes = (q.get('attenuationMap') or {}).get('additionalShapes')
    if shapes:
        if inputs.support_shapes(recorded) != shapes:
            raise ValueError('Support geometry differs from the acquisition attenuation map')
        recorded = {k: v for k, v in recorded.items() if k != 'scene'}
    if q['scannerSha256'] != device['sha256'] or recorded != device['scene']:
        raise ValueError('Scanner or calibration differs from the acquisition')
    desc = q['mergedProjectorV286']
    root = Path(q['cache'])
    m = geometry(root, desc['geometryManifestSha256'])
    if q.get('ramPlan'):
        if args.strategy != 'onfly' or args.projector is not None:
            raise ValueError('Use onfly without --projector for this matrix-free acquisition')
        if (sealed.get('mpiScanner') != desc or root != acq / 'ram-scanner/weights'
                or m.get('pairVerification', {}).get('passed') is not True
                or m['configuration'] != q['ramPlan']['estimate']['configuration']):
            raise ValueError('Detector inventory changed')
        from geometric_detector import dimensions
        segments = [dict(chunk=i, offset=0, rows=c['pairs'], path=str(root / c['folder'] / 'pairs.bin'),
                         sha256=c['files']['pairs.bin']['sha256'])
                    for i, c in enumerate(m['chunks']) if c['pairs']]
        scanner = dict(geometry=str(root), geometryManifestSha256=desc['geometryManifestSha256'],
                       compact=None, responseManifestSha256=None, detectorOperator='geometric',
                       detectorModels={}, dimensions=dimensions(q), incidentPairs=m['pairs'],
                       parts=[dict(rank=0, lo=0, hi=m['pairs'], segments=segments)])
    else:
        if args.strategy == 'onfly':
            raise ValueError('For this stored acquisition use ultrafast or conventional')
        if args.projector is not None and args.projector.resolve() != root:
            raise ValueError('Projector path differs from the acquisition')
        scanner = stored.inspect(root, device['scene'], q['nativeGrid'])
        if scanner['geometryManifestSha256'] != desc['geometryManifestSha256']:
            raise ValueError('Stored geometry changed')
    if q['acquisitionPhysics']['empiricalDetector']:
        folder = Path(desc['responseRoot']) / 'compact-response'
        cm = geometry(folder, desc['responseManifestSha256'])
        if device['model']['sha256'] != desc['modelSha256'] or cm['key'] != desc['responseKey']:
            raise ValueError('Calibration identity changed')
        scanner.update(compact=str(folder), responseManifestSha256=desc['responseManifestSha256'],
                       detectorOperator='directional', dimensions=cm['dimensions'])
    if q['acquisitionPhysics']['attenuation']:
        path = acq / 'attenuation.f32'
        if q['attenuationMap']['path'] != str(path) or digest(path) != q['attenuationMap']['sha256']:
            raise ValueError('Saved attenuation map changed')
    return q, scanner, m


def _stage_request(acq, q, recipe):
    flags = recipe['corrections']
    cfg = q['nativeGrid']
    common = {k: q[k] for k in ('pipelineRunId', 'cache', 'mergedProjectorV286', 'response',
                                'compactPipelineVersion', 'countStatisticsModel',
                                'matchedRandomsVersion', 'randomsModel') if k in q}
    comparison = q['acquisitionPhysics']['empiricalDetector'] and not flags['empiricalDetector']
    r = dict(common, **recipe, kind='reconstruction', acquisition=str(acq),
                selection=dict(start_native=0, slices=cfg['grid'][2], slice_mm=cfg['nativeSliceMm']),
                reportUnsupportedMcBins=comparison)
    for op in effects.operators():
        op.stage(q, r)
    return r


def prepare(args, scanning, plan, release):
    """Call once. Caller owns the MPI launch and the acquisition activity lifetime."""
    from miphys_ab6_inline import bind
    out = args.output.resolve()
    if out.exists() or args.output.is_symlink():
        raise FileExistsError(f'Choose a new output directory. Already exists at {out}')
    data = replay = hm = None
    paths = args.recon if scanning else args.settings
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    if not scanning and not paths:
        raise ValueError('Provide at least one reconstruction recipe')
    recipes = [inputs.reconstruction(p) for p in paths]
    if scanning:
        acq = out
        readout = acq/'readout'
        q, scanner, manifest, src = _new(args, acq, inputs.scanner(args.scanner))
        if getattr(args, "method", None) == "geant4":
            from . import monte_carlo
            hm = monte_carlo.plan(args, q)
    else:
        data = open_measurement(args.input)
        acq, readout = data.root, data.readout
        if acq in out.parents:
            raise ValueError('Select a new reconstruction directory outside the measurement dataset')
        if data.web:
            from . import webworld
            if args.scanner is not None:
                raise ValueError('Omit --scanner to use the original sealed WEBWORLD scanner')
            q, scanner, manifest, replay = webworld.existing(data, args)
        else:
            if args.scanner is None:
                raise ValueError('Provide --scanner for a standalone Engine measurement')
            q, scanner, manifest = _existing(args, data, inputs.scanner(args.scanner))
    physics = q['acquisitionPhysics']
    if not scanning:
        for op in effects.operators():
            op.enrich(q, scanner, acq, args)
    selection = effects.selection(physics, recipes)
    detector_models.check(q, recipes)
    background = any(physics.get(k) for k in ('scatter', 'randoms', 'rateEffects'))
    histories = 0
    if physics.get('scatter'):
        from miphys_scatter_histories_v123 import coupled
        if coupled(q):
            histories = q['scatterModel']['settings']['coupledHistories']
    options = dict(acquire=scanning, histories=histories, stages=int(scanning)+len(recipes), manifest=manifest,
                   mode=args.strategy, physics=physics, monte_carlo=bool(q.get('monteCarlo')), randoms=physics['randoms'],
                   corrections=[r['corrections'] for r in recipes])
    def execution():
        return layout.execution(scanner, args.nodes, args.ranks_per_node, args.memory_gib, **options)
    ex = execution()
    if args.strategy != 'onfly':
        stored.verify_splits(scanner, ex, check=args.check or scanning)
    if not scanning:
        from matched_readout import read_manifest
        r = _stage_request(acq, q, recipes[0])
        backgrounds.receipts(q, r, acq)
        state = dict(acq=acq, q=q, r=r)
        if q.get('savedAngularVersion') == 313:
            state['angularInventory'] = scanner['angularWeights']
        verified = read_manifest(readout, state, scanner)
        if verified != data.manifest:
            raise ValueError('Readout changed during planning')
        print(f"{data.provenance()['origin']} | sealed {verified['contract']} | {readout}", flush=True)
        print(f"Readout SHA-256 {data.seal['readoutSha256']} | {len(verified['blocks'])} detector blocks | "
              f"{scanner['incidentPairs']} incident pairs | grid {q['nativeGrid']['grid']}", flush=True)
        print('Acquisition physics', {k: v for k, v in physics.items() if v}, flush=True)
    mem = ex['memory']
    pathway = "HM" if q.get("monteCarlo") else "HD"
    print(f"{pathway} {args.strategy} | {args.nodes} x {args.ranks_per_node} ranks | "
          f"{mem['peakGiB']:.2f} GiB/node estimated, {mem['usableGiB']:.2f} usable | "
          f"{len(recipes)} reconstruction(s)", flush=True)
    if mem['planningOnly']:
        print('Pair inventory and exact route memory will be checked in MPI.', flush=True)
    for index, recipe in enumerate(recipes, 1):
        print(f"Reconstruction {index} | OSEM {recipe['iterations']} x {recipe['subsets']} | {recipe['corrections']}", flush=True)
    if args.check:
        print('Input and layout checks passed. No output created.', flush=True)
        return
    out.mkdir(parents=True, exist_ok=False)
    if scanning:
        source_models.publish(q, src, acq)
        detector_models.freeze(q, acq)
        if physics['attenuation']:
            q.update(attenuationMap=inputs.freeze_attenuation(src, acq), savedAttenuationVersion=309)
        if args.strategy == 'onfly':
            atomic(acq / 'request.json', q)
        else:
            stored.prepare(acq, q, scanner)
            ex = execution()  # Confirm the actual compact-response footprint.
            stored.verify_splits(scanner, ex)
        # AB6's forward stage uses the acquisition operator, independently of
        # the ordered correction choices for the following stages.
        forward = effects.forward(physics)
        folders = [acq / 'ab6'] + [out / f'recon-{i+1:02d}' for i in range(len(recipes))]
        recipes.insert(0, dict(iterations=3, subsets=8, corrections=forward))
    else:
        folders = [out] if len(recipes) == 1 else [out / f'recon-{i+1:02d}' for i in range(len(recipes))]
    for folder, recipe in zip(folders, recipes):
        if folder != out:
            folder.mkdir()
        atomic(folder / 'request.json', _stage_request(acq, q, recipe))
        atomic(folder / 'scanner-plan.json', scanner)
        atomic(folder / 'execution.json', dict(ex, scannerRun=str(folder),
               scannerPlan=str(folder / 'scanner-plan.json'), matchedReadout=str(readout)))
        if background and not scanning:
            bind(folder)
    config, _, _ = plan(folders, scanning, None if scanning else readout, release)
    config['effectSelection'] = selection
    if hm:
        config['hm'] = hm
    if q.get('monteCarlo'):
        config['measurementMethod'] = 'geant4'
    if replay:
        config['replayScene'] = replay
    drivers = driver_hashes()
    receipt = read(RECEIPT)
    if receipt.get('drivers') == drivers and receipt.get('runtime') == release:
        config['engineCommit'] = receipt.get('engineCommit')
    atomic((folders[0] if scanning else out) / 'file-inputs.json', dict(
        contract=SEAL if data and data.web else DATASET,
        **{key: q[key] for key in ('sceneSha256', 'sourceSha256', 'scannerSha256', 'nativeActivitySha256') if key in q},
        **({'monteCarlo': q['monteCarlo']} if q.get('monteCarlo') else {}),
        **({'measurement': data.provenance()} if data else {}),
        geometryManifestSha256=scanner['geometryManifestSha256'],
        responseManifestSha256=scanner['responseManifestSha256'], runtimeSha256=release,
        engineCommit=config.get('engineCommit'), drivers=drivers, effectSelection=selection,
        grid=q['nativeGrid'], memory=ex['memory'], mode=ex['mode'],
        acquisition=bool(scanning), reconstructions=recipes[int(scanning):]))
    config['dataset'] = str(acq)
    return config


def launch(args, scanning, plan):
    """Start a single MPI lifetime. Only rank zero reads external scientific inputs."""
    worker = args.mpi or any(k in os.environ for k in ('OMPI_COMM_WORLD_RANK', 'PMI_RANK', 'SLURM_PROCID'))
    if args.check and not worker:
        return prepare(args, scanning, plan, verify())
    ranks = args.nodes * args.ranks_per_node
    if ranks > 131072:
        raise ValueError('Too many MPI ranks')
    if not worker:
        if args.nodes != 1:
            raise ValueError('Use the site launcher with --mpi for multi-node runs')
        check_build()
        cmd = ['mpiexec', '-n', str(ranks), sys.executable, '-u', str(Path(sys.argv[0]).resolve()),
               '--mpi', *sys.argv[1:]]
        raise SystemExit(subprocess.call(cmd))
    from exchange import Wire
    from ram_scanner import gather, share
    from engine_v02 import execute
    w = Wire(RUNTIME / 'wire.so')
    config = None
    try:
        if w.size != ranks:
            raise ValueError(f'Launcher supplied {w.size} ranks, expected {ranks}')
        hosts = gather(w, [socket.gethostname()])
        if not w.rank:
            per = args.ranks_per_node
            if len(set(hosts)) != args.nodes or any(
                    len(set(hosts[i:i+per])) != 1 for i in range(0, ranks, per)):
                raise ValueError('MPI hosts must match --nodes with consecutive --ranks-per-node slots')
            release = verify()
            if not args.check:
                check_build()
            config = prepare(args, scanning, plan, release)
        hm_meta = (config or {}).get('hm', {}).pop('_coordinator', None)
        config = share(w, config)
    except BaseException as exc:
        print(f'Engine input preparation failed on rank {w.rank}: {exc}', file=sys.stderr, flush=True)
        w.lib.die()
        raise
    if args.check:
        if w.lib.done():
            raise RuntimeError('MPI finalization failed')
        return
    if args.strategy != 'onfly':
        from ram_scanner import share_saved
        try:
            share_saved(w, config, Path(config['dataset']))
            from otf_attenuation import stored_factors
            stored_factors(w, config, Path(config['dataset']))
        except BaseException as exc:
            print(f'Failed to distribute the saved scanner: {exc}', file=sys.stderr, flush=True)
            w.lib.die()
            raise
    workspace = Path(config['stages'][0]['folder']) if scanning else args.output.resolve()
    if config.get('hm'):
        config['hm']['_coordinator'] = hm_meta
        del hm_meta
    execute(config, workspace, trace=args.trace, wire=w)
