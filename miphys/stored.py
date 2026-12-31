"""Read-only use of V2 projectors in the public file interface.

Only the coordinator performs planning, split checks and optional response
preparation. All derived data belongs to the new acquisition.
"""
from bisect import bisect_right
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from . import _local_modules

_local_modules()

from geometric_detector import dimensions
from miphys_projector_v2 import CONTRACT
from miphys_siddon_part1 import scanner as parse_geometry
from plan import atomic, digest


def _read(path):
    return json.loads(path.read_bytes())


def _manifest(root, sha):
    raw = (root / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('The saved V2 projector changed after planning')
    return json.loads(raw)


def _sizes(chunk):
    n, k = chunk['pairs'], chunk['entries']
    return {'pairs.bin': 8*n, 'indptr.bin': 8*(n+1), 'voxel.bin': 4*k,
            'geometric_probability.bin': 8*k}


def _segments(root, manifest):
    """Check in-memory inventory and canonical chunk identity without a tree walk."""
    result = []
    end = rows = entries = 0
    for i, ch in enumerate(manifest['chunks']):
        start, stop, n, k = ch['start'], ch['end'], ch['pairs'], ch['entries']
        step = ch['step1Verification']
        if (start != end or stop <= start or ch['folder'] != f'chunks/{start:06d}-{stop:06d}'
                or type(n) is not int or n < 0 or type(k) is not int or k < n
                or step['passed'] is not True or step['rows'] != n or step['entries'] != k):
            raise ValueError(f'Invalid V2 chunk coverage or verification at chunk {i}')
        for name, size in _sizes(ch).items():
            record = ch['files'][name]
            if record['bytes'] != size or not re.fullmatch('[0-9a-f]{64}', record['sha256']):
                raise ValueError(f'Invalid V2 inventory for chunk {i} file {name}')
        if n:
            result.append(dict(chunk=i, offset=0, rows=n,
                               path=str(root / ch['folder'] / 'pairs.bin'),
                               sha256=ch['files']['pairs.bin']['sha256']))
        end, rows, entries = stop, rows+n, entries+k
    if (end != manifest['detectorCount']-1 or rows != manifest['pairs'] or rows <= 0
            or entries != manifest['entries']):
        raise ValueError('Incomplete V2 detector coverage or coefficient inventory')
    return result


def inspect(projector, scene, cfg):
    """Validate native geometry, acceptance, inventory and Step 1 receipts."""
    root = Path(projector).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Supply the saved V2 weights directory as the projector')
    raw = (root / 'manifest.json').read_bytes()
    m = json.loads(raw)
    if (m.get('contract') != CONTRACT or m.get('status') != 'complete'
            or m.get('step1Verification', {}).get('passed') is not True
            or m['step1Verification'].get('complete') is not True):
        raise ValueError('A complete, Step 1 verified V2 projector is required')
    built = m['configuration']
    if (built.get('projectorVersion') != 2 or built.get('detectorGeometry') != 'finite-face-gauss2'
            or built.get('samplingSurface') != 'entrance' or built.get('endpointPsf')):
        raise ValueError('Expected V2 finite-face entrance quadrature without embedded PSF')
    requested = dict(centerMm=[0, 0, 0], maxRingDifference=None)
    requested.update(cfg)
    for name in ('grid', 'fovMm', 'centerMm', 'nativeSliceMm', 'maxObliquityDeg', 'maxRingDifference'):
        if built.get(name) != requested[name]:
            raise ValueError(f'V2 projector differs from the requested {name}')
    c = parse_geometry(scene)
    serialized = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in c.items()}
    expected = hashlib.sha256(json.dumps(serialized, sort_keys=True, separators=(',', ':')).encode())
    identity = _read(root / 'identity.json')
    key = identity.pop('key')
    if (identity['scannerSha256'] != expected.hexdigest() or identity['configuration'] != built
            or key != m['key'] or hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != key
            or m['scannerAcceptance'] != c['rule'] or m['detectorCount'] != len(c['ids'])):
        raise ValueError('Saved V2 identity differs from this scanner, acceptance or configuration')
    for field, name in [('angularDistribution', 'angular-distribution-v2.npz'),
                        ('step1Verification', 'step1-verification.json')]:
        if m[field]['file'] != name or digest(root / name) != m[field]['sha256']:
            raise ValueError(f'Invalid V2 receipt or checksum for {name}')
    report = _read(root / 'step1-verification.json')
    if (report['cacheKey'] != key or report['passed'] is not True or report['complete'] is not True
            or report['chunks'] != len(m['chunks']) or report['angularDistribution'] != m['angularDistribution']
            or report['pairs'] != m['pairs'] or report['entries'] != m['entries']):
        raise ValueError('V2 verification report differs from projector')
    return dict(geometry=str(root), geometryManifestSha256=hashlib.sha256(raw).hexdigest(),
                responseManifestSha256=None, compact=None, detectorOperator='geometric',
                detectorModels={}, dimensions=dimensions({'experiment': scene}),
                incidentPairs=m['pairs'],
                parts=[dict(rank=0, lo=0, hi=m['pairs'], segments=_segments(root, m))])


def verify_splits(scanner, execution, *, check=False):
    """Whole chunks are hashed on load. Verify any cut chunks once up front."""
    from execution import assignment_end, local_assignment
    root = Path(scanner['geometry'])
    m = _manifest(root, scanner['geometryManifestSha256'])
    if (len(scanner['parts']) != 1 or scanner['parts'][0]['segments'] != _segments(root, m)
            or execution['incidentPairs'] != m['pairs']):
        raise ValueError('Saved V2 pair inventory changed')
    cuts = []
    end = 0
    for rank in execution['ranks']:
        end = assignment_end(rank, end, m['pairs'])
        cuts.extend(local_assignment(dict(assignment=rank.copy()))['assignment']['cuts'][1:])
    if end != m['pairs']:
        raise ValueError('Incomplete saved V2 execution intervals')
    split = []
    lo = 0
    for ch in m['chunks']:
        hi = lo + ch['pairs']
        if hi > lo and cuts[bisect_right(cuts, lo)] < hi:
            split.append(ch)
        lo = hi
    size = sum(sum(_sizes(ch).values()) for ch in split)
    if len(split) > 128 or size > 8*2**30:
        raise ValueError('Split V2 chunks exceed the coordinator verification budget '
                         '(128 chunks or 8 GiB). Use fewer ranks, align groups with chunks '
                         'or acquire with onfly.')
    if check:
        return
    for ch in split:
        for name, expected in _sizes(ch).items():
            path = root / ch['folder'] / name
            if path.stat().st_size != expected or digest(path) != ch['files'][name]['sha256']:
                raise ValueError(f'V2 split chunk checksum mismatch for {path}')


def _response(acq, q, scanner):
    """Use the existing FP64 compact compiler and sample at most 32 rows."""
    from miphys_compact_response_v299 import BUDGET, MIN_FREE, verify
    from miphys_response_v285 import load_inputs
    from otf_response import _compile
    folder = acq / 'response'
    folder.mkdir()
    scene = folder / 'scene.json'
    atomic(scene, q['experiment'])
    model = q['empiricalDetectorModel']
    request = dict(compactResponseV299=True, geometryScene=str(scene), cache=scanner['geometry'],
                   geometryManifestSha256=scanner['geometryManifestSha256'], empiricalDetectorModel=model)
    inputs = load_inputs(request)
    # The original acquisition already retains the calibration envelope.
    request['empiricalDetectorModel'] = {'sha256': model['sha256']}
    shm = Path('/dev/shm')
    ram = (shm.is_dir() and os.access(shm, os.W_OK) and
           shutil.disk_usage(shm).free > MIN_FREE + BUDGET)
    with tempfile.TemporaryDirectory(dir=shm if ram else None) as tmp:
        local = Path(tmp)
        atomic(local / 'request.json', request)
        _compile(local, inputs, native=folder / 'native-cache')
        report = verify(local)['report']
        if (report['identity'] != inputs['identity'] or not report['sampledPairs']
                or report['allSamplesBitwiseEqual'] is not True):
            raise ValueError('V2 compact detector response verification failed')
        shutil.copytree(local / 'compact-response', folder / 'compact-response')
        atomic(folder / 'request.json', request)
    compact = folder / 'compact-response'
    manifest = compact / 'manifest.json'
    if verify(folder)['report'] != report:
        raise ValueError('Published V2 compact detector response changed')
    sha = digest(manifest)
    scanner.update(detectorOperator='directional', compact=str(compact),
                   responseManifestSha256=sha, dimensions=_read(manifest)['dimensions'])
    q['mergedProjectorV286'].update(version=286, responseStorage='compact-v299',
                                   responseRoot=str(folder), responseKey=report['key'],
                                   responseManifestSha256=sha, modelSha256=model['sha256'])


def prepare(acq, q, scanner):
    """Finalize request and plan in place. A standalone ReQon reuses both."""
    from miphys_ab6_inline import prepare_randoms
    acq = Path(acq).resolve()
    flags = q['acquisitionPhysics']
    if flags.get('attenuation'):
        raise ValueError('Use onfly for file-based acquisition with an attenuation map')
    if (q['cache'] != scanner['geometry']
            or q['mergedProjectorV286']['geometryManifestSha256'] != scanner['geometryManifestSha256']):
        raise ValueError('V2 acquisition and scanner have different projector identities')
    if flags.get('empiricalDetector'):
        _response(acq, q, scanner)
    atomic(acq / 'request.json', q)
    if flags.get('randoms'):
        prepare_randoms(acq, q)
