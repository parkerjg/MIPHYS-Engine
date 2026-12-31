"""Adapt frozen WEBWORLD HD metadata to a new ReQon plan, without running site code."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

from . import _local_modules, stored
_local_modules()
from geometric_detector import dimensions
import miphys_otf_pairs as pairs
from plan import digest


def _checked(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f'Frozen scanner file changed: {path}')
    return json.loads(raw)


def _pair_plan(root, m, scene, estimate, d, dim):
    """Validate a fixed number of scanner files. Each MPI owner verifies its pair hashes."""
    if (m.get('contract') != pairs.CONTRACT or m.get('status') != 'complete' or m.get('entries') != 0
            or m['pairVerification'].get('passed') is not True or m['pairVerification'].get('complete') is not True):
        raise ValueError('Expected a verified on-the-fly detector inventory')
    for field, name in [('detectors', 'detectors.npz'), ('angularDistribution', 'angular-distribution-v2.npz')]:
        if m[field]['file'] != name or digest(root/name) != m[field]['sha256']:
            raise ValueError(f'Frozen detector input differs: {name}')
    identity = _checked(root/'identity.json', m['identity']['sha256'])
    key = identity.pop('key')
    c = pairs.siddon.scanner(scene)
    cfg = pairs._configuration(c, estimate)
    serialized = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in c.items()}
    if (identity['scannerSha256'] != pairs._digest(serialized) or m['scannerAcceptance'] != c['rule']
            or key != m['key'] or pairs._digest(identity) != key or m['configuration'] != cfg
            or identity['configuration'] != cfg or len(c['ids']) != m['detectorCount']):
        raise ValueError('Frozen scanner, acceptance or grid differs from the pair inventory')
    segments = []
    start = count = 0
    for i, ch in enumerate(m['chunks']):
        n = ch['pairs']
        stop = min(start + cfg['detectorsPerChunk'], m['detectorCount']-1)
        record = ch['files']['pairs.bin']
        if (ch['start'] != start or ch['end'] != stop or stop <= start
                or ch['folder'] != f'chunks/{start:06d}-{stop:06d}' or n < 0 or record['bytes'] != n*8):
            raise ValueError(f'Invalid detector pair inventory at chunk {i}')
        if n:
            segments.append(dict(chunk=i, offset=0, rows=n, path=str(root/ch['folder']/'pairs.bin'),
                                 sha256=record['sha256']))
        count += n
        start = stop
    if count <= 0 or count != m['pairs'] or start != m['detectorCount']-1:
        raise ValueError('Incomplete pair inventory')
    return dict(geometry=str(root), geometryManifestSha256=d['geometryManifestSha256'],
                compact=None, responseManifestSha256=None, detectorOperator='geometric',
                detectorModels={}, dimensions=dim, incidentPairs=count,
                parts=[dict(rank=0, lo=0, hi=count, segments=segments)])


def _calibration(scanner, d, out):
    root = Path(d['responseRoot']).resolve(strict=True)/'compact-response'
    if root == out or root in out.parents:
        raise ValueError('Use a separate output directory outside the calibration')
    cm = _checked(root/'manifest.json', d['responseManifestSha256'])
    marker = json.loads((root/'complete.json').read_bytes())
    verification = _checked(root/'verification.json', marker['reportSha256'])
    if (cm['key'] != d['responseKey'] or any(cm['dimensions'].get(k) != v for k, v in scanner['dimensions'].items())
            or cm['identity']['modelSha256'] != d['modelSha256']
            or cm['identity']['geometryManifestSha256'] != d['geometryManifestSha256']
            or marker['manifestSha256'] != d['responseManifestSha256']
            or verification.get('allSamplesBitwiseEqual') is not True):
        raise ValueError('Compact #12 calibration differs from the measured detector response')
    scanner.update(compact=str(root), dimensions=cm['dimensions'], responseManifestSha256=d['responseManifestSha256'],
                   detectorOperator='directional')


def existing(data, args):
    """Bind a completed HD measurement to the original scanner and selected strategy."""
    q = data.request
    d = q['mergedProjectorV286']
    flags = q['acquisitionPhysics']
    if q.get('crystalCalibration'):
        raise ValueError('A crystal calibration run cannot be used as an HD experiment')
    unsupported = [k for k, v in flags.items() if v and k not in
                   ('attenuation', 'countStatistics', 'randoms', 'empiricalDetector')]
    if unsupported:
        raise ValueError('WEBWORLD acquisition uses unsupported effects: '+', '.join(unsupported))
    if (q.get('compactPipelineVersion') != 301 or q.get('response') != 'geometric-density-v1'
            or bool(q.get('ramPlan')) != bool(d.get('mpiRecipe'))):
        raise ValueError('Incompatible HD acquisition or unresolved scanner')
    root = Path(q['cache']).resolve(strict=True)
    out = args.output.resolve()
    if root == out or root in out.parents or (root.parent/'compact-response') in out.parents:
        raise ValueError('Use a separate output directory outside the original scanner')
    if args.projector is not None and (d.get('onFlyPairs') or args.projector.resolve() != root):
        raise ValueError('Use the original acquisition geometry without an alternate projector')
    m = _checked(root/'manifest.json', d['geometryManifestSha256'])
    cfg = m['configuration']
    sel = q['selection']
    if (sel['start_native'] != 0 or sel['slices'] != cfg['grid'][2] or sel['slice_mm'] != cfg['nativeSliceMm']):
        raise ValueError('Expected full native axial coverage')
    dim = dimensions(q)
    if math.prod(dim.values()) != m['detectorCount']:
        raise ValueError('Detector dimensions do not match the acquisition')
    ram = q.get('ramPlan')
    if ram:
        if not d.get('onFlyPairs') or root != data.root/'ram-scanner'/'weights':
            raise ValueError('Inconsistent MPI scanner location')
        scene = ram['scene']
    else:
        scene_path = root.parent/'scene.json'
        scene = json.loads(scene_path.read_bytes()) if scene_path.is_file() else q['experiment']
    # Preserve the frozen detector acceptance (including the projector-specific override).
    minimal = dict(scanner=dict(geometry=scene['scanner']['geometry']),
                   acquisition=dict(coincidence=scene.get('acquisition', {}).get('coincidence', {})))
    if d.get('onFlyPairs'):
        if args.strategy != 'onfly':
            raise ValueError('A pair-only acquisition requires --strategy onfly')
        scanner = _pair_plan(root, m, minimal, ram['estimate']['configuration'] if ram else cfg, d, dim)
    else:
        scanner = stored.inspect(root, minimal, cfg)
        if scanner['geometryManifestSha256'] != d['geometryManifestSha256']:
            raise ValueError('Saved geometry changed')
    if flags.get('empiricalDetector'):
        _calibration(scanner, d, out)
    if flags.get('randoms') and (q.get('matchedRandomsVersion') != 1 or
                                 not (data.root/'ab6-background-ready').is_file()):
        raise ValueError('Missing matched #8 background')
    if flags.get('attenuation') and ram:
        mu = q['attenuationMap']
        path = data.root/'attenuation-mu.f32'
        if mu['path'] != str(path) or digest(path) != mu['sha256']:
            raise ValueError('Missing or changed frozen attenuation map')
    # Planner-only values. The runtime reads the sealed original request, unmodified.
    physics = dict(attenuation=False, empiricalDetector=False, randoms=False, countStatistics=False)
    physics.update(flags)
    normalized = dict(q, nativeGrid=cfg, acquisitionPhysics=physics)
    scene_for_mpi = minimal if args.strategy == 'onfly' and not ram else None
    return normalized, scanner, m, scene_for_mpi
