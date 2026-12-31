"""Generate only incident detector pairs for AB6 on-the-fly projection.

Ordering and clipping follow the V2 builder. The four transverse quadrature
combinations and the four axial combinations factor exactly on a regular
crystal grid. A pair is kept if ANY of the 16 rays crosses the selected volume
and the scanner bore. No coefficient, CSR offset or voxel file is constructed.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import fcntl
import hashlib
import json
import math
import os
import numpy as np

import miphys_siddon_part1 as siddon
import miphys_projector_v2 as v2

CONTRACT = 'miphys-otf-pair-plan-v1'


def _scanner(scene):
    if not isinstance(scene, dict):
        return siddon.scanner(scene)
    if 'centers' in scene:
        return scene
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'scene.json'
        path.write_text(json.dumps(scene, allow_nan=False))
        return siddon.scanner(path)


def _configuration(c, raw):
    if raw.get('projectorVersion', 2) != 2 or raw.get('detectorGeometry', 'finite-face-gauss2') != 'finite-face-gauss2':
        raise ValueError('On-the-fly requires the V2 finite entrance-face geometry')
    if raw.get('endpointPsf') is not None:
        raise ValueError('A detector PSF cannot replace entrance-face quadrature')
    grid = list(raw['grid'])
    fov = list(map(float, raw['fovMm']))
    center = list(map(float, raw.get('centerMm', [0, 0, 0])))
    if len(grid) != 3 or any(type(n) is not int or n < 1 for n in grid) or math.prod(grid) >= 2**32:
        raise ValueError('Invalid pair-plan volume dimensions')
    if len(fov) != 3 or len(center) != 3 or min(fov) <= 0 or not all(map(math.isfinite, fov + center)):
        raise ValueError('Invalid pair-plan FOV')
    native = float(raw.get('nativeSliceMm', fov[2] / grid[2]))
    if not math.isclose(native * grid[2], fov[2], abs_tol=1e-9) or native <= 0:
        raise ValueError('Axial FOV and native grid disagree')
    angle = float(raw.get('maxObliquityDeg', 20))
    ring = raw.get('maxRingDifference')
    chunk = raw.get('detectorsPerChunk', 16)
    if not 0 <= angle <= 90 or (ring is not None and (type(ring) is not int or ring < 0)):
        raise ValueError('Invalid pair acceptance')
    if type(chunk) is not int or chunk < 1:
        raise ValueError('Invalid detector chunk size')
    return dict(grid=grid, fovMm=fov, centerMm=center, nativeSliceMm=native,
                maxObliquityDeg=angle, maxRingDifference=ring, detectorsPerChunk=chunk,
                projectorVersion=2, detectorGeometry='finite-face-gauss2',
                samplingSurface='entrance', angularDistribution='shared-endpoint-quadrature-v2',
                cachePolicy='full-axial-native-v2', scannerAxialExtentMm=c['axialExtentMm'],
                axialOriginMm=center[2] - fov[2] / 2)


def _xy(c, cfg, nodes, nz, owned=None):
    """Clip once per pair of transverse crystal positions, independent of ring."""
    n = len(nodes) // nz
    normals = c['boreNormals']
    xy = nodes[::nz, ::2].copy()
    xy[:, :, 2] = 0
    low = np.array(cfg['centerMm']) - np.array(cfg['fovMm']) / 2
    high = low + cfg['fovMm']
    low[2], high[2] = -1., 1.
    blocks = c['blocks'][::nz]
    centers = c['centers'][::nz]
    angle = cfg['maxObliquityDeg']
    if c['rule']['mode'] != 'ring-difference':
        angle = min(angle, c['rule']['maxAngleDeg'])
    slope = np.tan(np.deg2rad(angle))
    # Bound temporary arrays even for large crystal counts. The accepted table
    # is indexed by the first transverse crystal and ordered by the second.
    table = []
    batch = max(1, 16384 // n)
    for first in range(0, n, batch):
        stop = min(first + batch, n)
        if owned is not None and not any(t in owned for t in range(first,stop)):
            table.extend([None]*(stop-first))
            continue
        i, j = np.nonzero(blocks[first:stop, None] < blocks[None, :])
        i += first
        a = xy[i][:, [0, 0, 1, 1]].reshape(-1, 3)
        b = xy[j][:, [0, 1, 0, 1]].reshape(-1, 3)
        enter, leave, ok = siddon.clip_rays(a, b, low, high, normals, c['boreRadius'])
        enter, leave, ok = (x.reshape(-1, 4) for x in (enter, leave, ok))
        d = centers[j] - centers[i]
        dist = np.hypot(d[:, 0], d[:, 1])
        keep = (dist > 0) & ok.any(axis=1)
        cuts = np.searchsorted(i, np.arange(first, stop+1))
        for l, h in zip(cuts[:-1], cuts[1:]):
            idx = l + np.flatnonzero(keep[l:h])
            bound = dist[idx] * slope + 1e-10 if angle < 90 else np.full(len(idx), np.inf)
            table.append((j[idx], bound, enter[idx], leave[idx], ok[idx]))
    return table


def _z(c, cfg, nodes, nz):
    """Axial positions are identical across transaxial crystal columns."""
    ring = cfg['maxRingDifference']
    if c['rule']['mode'] != 'pair-angle':
        r = c['rule']['maxRingDifference']
        ring = r if ring is None else min(r, ring)
    z = c['centers'][:nz, 2]
    dz = np.abs(z[:, None] - z[None, :])
    if ring is not None:
        rings = np.arange(nz)
        dz[np.abs(rings[:, None] - rings[None, :]) > ring] = -1
    lo = cfg['centerMm'][2] - cfg['fovMm'][2] / 2
    hi = lo + cfg['fovMm'][2]
    zs = nodes[:nz, :2, 2]
    if np.min(zs) >= lo and np.max(zs) < hi:
        return dz, None
    # For a truncated axial volume, combine the four z clipping intervals
    # with the four xy intervals. A touching boundary has zero path length.
    a = np.zeros((nz, nz, 4, 3))
    b = np.zeros_like(a)
    a[:, :, :, 2] = zs[:, None, [0, 0, 1, 1]]
    b[:, :, :, 2] = zs[None, :, [0, 1, 0, 1]]
    spans = siddon.clip_rays(a.reshape(-1, 3), b.reshape(-1, 3),
                             [-1, -1, lo], [1, 1, hi], [], 1.)
    return dz, tuple(x.reshape(nz, nz, 4) for x in spans)


def _enumerate(c, cfg, nodes, root, workers, repairs=None, owned=None):
    n = len(nodes)
    nz = int(np.max(c['rings'])) + 1
    # V2 order is block, tangential crystal, axial crystal. Each block's
    # normal is transverse. Enforce the factorization instead of assuming it.
    layout = nodes.reshape(-1, nz, 2, 2, 3)
    if (not np.array_equal(c['rings'], np.arange(n) % nz) or
            np.any(np.diff(c['blocks']) < 0) or np.any(c['boreNormals'][:, 2] != 0) or
            not (layout[..., :2] == layout[:, :1, :, :1, :2]).all() or
            not (layout[..., 2] == layout[:1, :, :1, :, 2]).all()):
        raise ValueError('Unsupported ordering or non-separable detector geometry')
    xy = _xy(c, cfg, nodes, nz, owned)
    dz, zspans = _z(c, cfg, nodes, nz)
    excluded = {}
    for i, j in c['excluded']:
        excluded.setdefault(i, []).append(j)
    step = cfg['detectorsPerChunk']
    # A full axial FOV often admits every ring at every candidate partner.
    # Reuse the destination lists across source rings in that case.
    whole = {}
    if zspans is None and np.min(dz) >= 0:
        widest = np.max(dz)
        for t, row in enumerate(xy):
            if row is None:continue
            dest, bound, *_ = row
            if (widest <= bound).all():
                whole[t] = (dest[:, None] * nz + np.arange(nz)).astype('<u4').ravel()

    def generate(first):
        stop = min(first + step, n - 1)
        rows = []
        count = 0
        for i in range(first, stop):
            t, z = divmod(i, nz)
            if t in whole and i not in excluded:
                rows.append(whole[t])
                count += len(whole[t])
                continue
            dest, bound, enter, leave, ok = xy[t]
            valid = dz[z] <= bound[:, None]
            valid &= dz[z] >= 0
            if zspans is not None:
                ze, zl, zv = (x[z] for x in zspans)
                hits = np.zeros_like(valid)
                for qt in range(4):
                    for qz in range(4):
                        hits |= (ok[:, qt, None] & zv[None, :, qz] &
                                 (enter[:, qt, None] < zl[None, :, qz]) &
                                 (leave[:, qt, None] > ze[None, :, qz]))
                valid &= hits
            if i in excluded:
                for j in excluded[i]:
                    valid[dest == j // nz, j % nz] = False
            # No sorting or deduplication required. np.nonzero maintains
            # ascending destination crystal index, then ascending ring.
            a, b = np.nonzero(valid)
            js = dest[a] * nz + b
            rows.append(js)
            count += len(js)
        data = np.empty((count, 2), dtype='<u4')
        pos = 0
        for i, js in enumerate(rows, first):
            data[pos:pos+len(js), 0] = i
            data[pos:pos+len(js), 1] = js
            pos += len(js)
        folder = f'chunks/{first:06d}-{stop:06d}'
        path = root / folder / 'pairs.bin' if root is not None else None
        info = dict(bytes=data.nbytes, sha256=hashlib.sha256(data).hexdigest())
        chunk = dict(start=first, end=stop, pairs=count, entries=0,
                     folder=folder, files={'pairs.bin': info})
        if root is None:return chunk,data
        if repairs is None:
            path.parent.mkdir()
            data.tofile(path)
        else:
            if chunk != repairs[first]:
                raise ValueError('Regenerated pairs differ from the acquisition in ' + folder)
            path.parent.mkdir(exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                try:
                    data.tofile(f)
                    f.flush()
                    os.fsync(f.fileno())
                    if siddon.sha(tmp) != info['sha256']:
                        raise ValueError('Pair repair failed verification in ' + folder)
                    os.replace(tmp, path)
                finally:
                    if tmp.exists():
                        tmp.unlink()
        return chunk

    if root is None:return generate
    (root / 'chunks').mkdir(exist_ok=repairs is not None)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(generate, range(0, n-1, step) if repairs is None else repairs))


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _file(path):
    return dict(file=path.name, bytes=path.stat().st_size, sha256=siddon.sha(path))


def _inspect(out, expected_sha):
    root = Path(out)
    if root.is_symlink() or (root / 'chunks').is_symlink():
        raise ValueError('Use a dedicated pair-plan directory')
    raw = (root / 'manifest.json').read_bytes()
    if expected_sha is not None and hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError('Pair-plan manifest checksum mismatch')
    m = json.loads(raw)
    if (m.get('contract') != CONTRACT or m.get('status') != 'complete' or
            m.get('entries') != 0 or m.get('pairVerification', {}).get('passed') is not True):
        raise ValueError('Expected a complete AB6 on-the-fly pair plan')
    for field, name in [('angularDistribution', 'angular-distribution-v2.npz'),
                        ('detectors', 'detectors.npz'), ('identity', 'identity.json')]:
        actual = _file(root / name)
        if any(m[field].get(k) != v for k, v in actual.items()):
            raise ValueError('Invalid pair-plan input ' + name)
    identity = json.loads((root / 'identity.json').read_bytes())
    key = identity.pop('key')
    if key != m['key'] or key != _digest(identity) or identity['configuration'] != m['configuration']:
        raise ValueError('Pair-plan identity mismatch')
    pos = rows = 0
    damaged = {}
    for chunk in m['chunks']:
        end = chunk['end']
        folder = f'chunks/{pos:06d}-{end:06d}'
        expected_end = min(pos + m['configuration']['detectorsPerChunk'], m['detectorCount'] - 1)
        if chunk['start'] != pos or end != expected_end or end <= pos or chunk['folder'] != folder or chunk['entries'] != 0:
            raise ValueError('Pair-plan interval mismatch')
        path = root / folder / 'pairs.bin'
        info = chunk['files']['pairs.bin']
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError('Unexpected link in ' + folder)
        if chunk['pairs'] < 0 or 8 * chunk['pairs'] != info['bytes']:
            raise ValueError('Invalid on-the-fly pair inventory in ' + folder)
        if not path.is_file() or path.stat().st_size != info['bytes'] or siddon.sha(path) != info['sha256']:
            damaged[pos] = chunk
        pos = end
        rows += chunk['pairs']
    if pos != m['detectorCount'] - 1 or rows != m['pairs'] or rows <= 0:
        raise ValueError('Incomplete incident-pair coverage')
    return m, identity, damaged


def verify(out, expected_sha=None):
    """Verify a complete pair-only plan once before scheduling its consumers."""
    m, _, damaged = _inspect(out, expected_sha)
    if damaged:
        raise ValueError('Invalid on-the-fly pair data in ' + next(iter(damaged.values()))['folder'])
    return m


def ensure(out, expected_sha, scene, workers=1):
    """Check the acquisition plan once, on the coordinator, before workers run.

    Only missing or damaged pairs.bin payloads can be repaired. The caller
    supplies the acquisition's frozen manifest digest. A regenerated chunk
    must have exactly the same bytes as the original before publication.
    """
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError('Expected the acquisition pair-plan SHA256')
    if type(workers) is not int or workers < 1:
        raise ValueError('Invalid pair generator worker count')
    out = Path(out).absolute()
    with (out.parent / ('.' + out.name + '.otf.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        m, identity, damaged = _inspect(out, expected_sha)
        if damaged:
            c = _scanner(scene)
            serialized = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in c.items()}
            if _digest(serialized) != identity['scannerSha256']:
                raise ValueError('Pair recovery requires the original scanner and acceptance')
            normals = c['boreNormals'][c['blocks']]
            nodes = v2.endpoint_nodes(c['centers'], normals, c['crystalSizeMm'])
            _enumerate(c, m['configuration'], nodes, out, workers, repairs=damaged)
        return m


def _write(root, c, cfg, identity, workers, chunks=None):
    n = len(c['centers'])
    if not 2 <= n <= 2**32:
        raise ValueError('Invalid physical-crystal count')
    key = _digest(identity)
    siddon.atomic(root / 'identity.json', dict(key=key, **identity))
    np.savez(root / 'detectors.npz', centers_mm=c['centers'], ids=c['ids'],
             blocks=c['blocks'], rings=c['rings'])
    normal = np.asarray(c['boreNormals'][c['blocks']], dtype='<f8')
    nodes = v2.endpoint_nodes(c['centers'], normal, c['crystalSizeMm']).astype('<f8')
    angular = root / 'angular-distribution-v2.npz'
    np.savez(angular, nodes_mm=nodes, outward_normals=normal,
             quadrature_weights=np.full(16, 1 / 16, dtype='<f8'))
    desc = dict(_file(angular), contract=v2.ANGULAR, dtype='float64-le',
                crystalSizeMm=list(c['crystalSizeMm']), detectorCount=n,
                nodesPerDetector=4, samplesPerPair=16, samplingSurface='entrance',
                sampleOrder='A-major B-minor', storedSubrayVoxelData=False)
    if chunks is None:chunks = _enumerate(c, cfg, nodes, root, workers)
    total = sum(x['pairs'] for x in chunks)
    if total == 0:
        raise ValueError('No incident detector pair intersects the requested grid')
    response = v2.v2_response()
    response.update(file=None, computedOnDemand=True)
    manifest = dict(contract=CONTRACT, status='complete', key=key,
                    configuration=cfg, detectorCount=n, scannerAcceptance=c['rule'],
                    identity=_file(root / 'identity.json'), detectors=_file(root / 'detectors.npz'),
                    angularDistribution=desc, imageShapeZYX=cfg['grid'][::-1],
                    units='dimensionless', solidAngleIncluded=True,
                    efficienciesIncluded=False, reconstructionSensitivityIncluded=False,
                    geometricResponse=response, chunks=chunks, pairs=total, entries=0,
                    pairVerification=dict(passed=True, complete=True, cacheKey=key,
                                          pairs=total, bytes=total*8, chunks=len(chunks),
                                          storedCoefficients=False, order='ascending i then j, i < j'))
    siddon.atomic(root / 'manifest.json', manifest)
    return manifest


def build(scene, configuration, out, workers=1, *, ram_chunks=None):
    """Publish a fresh plan atomically. Never overwrite an unrelated directory.

    scene may be a JSON path, an experiment dict or siddon.scanner() output.
    out is the plan root itself. Only one process needs to call build.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError('Invalid pair generator worker count')
    c = _scanner(scene)
    cfg = _configuration(c, configuration)
    serialized = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in c.items()}
    identity = dict(contract=CONTRACT, configuration=cfg, scannerSha256=_digest(serialized),
                    sources={Path(p).name: siddon.sha(p)
                             for p in (__file__, siddon.__file__, v2.__file__)})
    out = Path(out).absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / ('.' + out.name + '.otf.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.is_symlink():
            raise ValueError('Use a dedicated pair-plan directory')
        if ram_chunks is not None and out.exists():raise FileExistsError(out)
        if out.exists() and any(out.iterdir()):
            old = json.loads((out / 'manifest.json').read_bytes())
            if old.get('key') != _digest(identity):
                raise ValueError('Pair plan belongs to another scanner, grid, acceptance or engine')
            return verify(out)
        with TemporaryDirectory(dir=out.parent, prefix='.' + out.name + '.pairs-') as tmp:
            m = _write(Path(tmp), c, cfg, identity, workers, ram_chunks)
            os.replace(tmp, out)
        return m
