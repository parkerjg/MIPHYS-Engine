"""Generate one v309-compatible FP64 transmission per incident pair.

The acquisition owns the map-specific scalars. No system matrix, ray crossing
orders, path lengths or exception tables are persisted or needed for ReQon.
"""
import ctypes as ct
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from miphys_attenuation_geometry_v309 import (atomic, digest, grid_for, heartbeat,
                                              load, mm, ptr)
from miphys_otf_pairs import CONTRACT as PAIRS

CONTRACT = 'miphys-otf-pair-attenuation-v1'
FOLDER = 'otf-attenuation-v309'
SOURCE = Path(__file__).with_suffix('.cpp')


def _validate(q, m):
    flags = q['acquisitionPhysics']
    pairs = (q['mergedProjectorV286'].get('onFlyPairs') is True
             and m.get('contract') == PAIRS and m.get('pairVerification', {}).get('passed') is True)
    saved = (q.get('fileContract') and m.get('contract') == 'miphys-merged-angular-projector-v2'
             and m.get('step1Verification', {}).get('passed') is True)
    if (q['kind'] != 'acquisition' or not flags.get('attenuation')
            or not (pairs or saved) or m.get('status') != 'complete'
            or q.get('savedAngularVersion') == 313
            or (q.get('nonCollinearityModel') or {}).get('contract') == 'miphys-material-acollinearity-v75'):
        raise ValueError('Expected straight-ray #3 attenuation with a verified detector inventory')


def _tasks(m):
    return [dict(chunk=i, begin=0, count=c['pairs']) for i, c in enumerate(m['chunks']) if c['pairs']]


def read_factors(q, m, folder):
    """Read the pinned inventory on a rank without rehashing unowned scalars."""
    _validate(q, m)
    folder = Path(folder)
    from ram_scanner import read
    raw = read(folder / 'manifest.json')
    am = json.loads(raw)
    if (hashlib.sha256(raw).hexdigest() != q.get('onFlyAttenuationSha256')
            or am.get('contract') != CONTRACT or am.get('status') != 'complete'
            or am['pairs'] != m['pairs']
            or am['identity']['geometrySha256'] != q['mergedProjectorV286']['geometryManifestSha256']
            or am['scaleTasks'] != _tasks(m)):
        raise ValueError('On-the-fly attenuation does not match the acquisition')
    return folder, am, am['scaleTasks']


def verify_factors(q, m, folder):
    """Coordinator-side check, including chunks that straddle rank boundaries."""
    folder, am, table = read_factors(q, m, folder)
    for i, task in enumerate(table):
        name = f'factors/{i:06d}.f64'
        path = folder / name
        if path.stat().st_size != task['count'] * 8 or digest(path) != am['files'][name]['sha256']:
            raise ValueError('Invalid on-the-fly attenuation factors in ' + name)


def _scales(nodes, norm, pairs):
    # Same vectorized operations and node order as v309 scale_task.
    a = np.repeat(nodes[pairs[:, 0]], 4, axis=1)
    b = np.tile(nodes[pairs[:, 1]], (1, 4, 1))
    d = b - a
    lengths = np.linalg.norm(d, axis=2)
    u = d / lengths[..., None]
    ca = np.maximum(0, -np.sum(u * norm[pairs[:, 0], None, :], axis=2))
    cb = np.maximum(0, np.sum(u * norm[pairs[:, 1], None, :], axis=2))
    weights = ca * cb / (lengths * lengths)
    denom = weights.sum(axis=1)[:, None]
    weights = np.divide(weights, denom, out=np.full_like(weights, 1 / 16), where=denom > 0)
    return np.ascontiguousarray(np.column_stack((lengths, weights)), dtype='<f8')


def _kernel(path):
    lib = ct.CDLL(str(path))
    lib.otf_factors.argtypes = [ct.c_uint32] * 3 + [ct.c_void_p] * 9
    lib.otf_factors.restype = ct.c_int
    return lib.otf_factors


def _axis_arrays(grid):
    dims = np.asarray(grid['dims'], dtype='<i4')
    low = np.asarray(grid['lowMm'], dtype='<f8')
    step = np.asarray(grid['spacingMm'], dtype='<f8')
    # Match v309 family() plane positions including floating-point endpoints.
    edges = np.concatenate([np.linspace(l, l + s*n, int(n)+1)[1:-1]
                            for l, s, n in zip(low, step, dims)])
    return dims, low, step, edges


_worker = None


def factor_task(state, index):
    """One job-local FP64 output per nonempty chunk. All geometry is transient."""
    global _worker
    folder, base = Path(state['folder']), Path(state['base'])
    if _worker is None or _worker[0] != folder:
        if digest(state['library']) != state['librarySha256']:
            raise ValueError('On-the-fly attenuation library changed before launch')
        with np.load(base/'angular-distribution-v2.npz', allow_pickle=False) as data:
            nodes = np.ascontiguousarray(data['nodes_mm'], dtype='<f8')
            norm = data['outward_normals']
        m = load(base/'manifest.json')
        mu = mm(folder/'mu.f64', '<f8')
        grid = _axis_arrays(state['grid'])
        if len(mu) != int(np.prod(grid[0])) or nodes.shape != (m['detectorCount'], 4, 3):
            raise ValueError('Invalid attenuation grid or detector dimensions')
        _worker = folder, _kernel(state['library']), m, _tasks(m), nodes, norm, mu, grid
    _, kernel, m, tasks, nodes, norm, mu, grid = _worker
    task = tasks[index]
    chunk = m['chunks'][task['chunk']]
    pairs = mm(base/chunk['folder']/'pairs.bin', '<u4').reshape(-1, 2)
    if len(pairs) != task['count'] or hashlib.sha256(pairs).hexdigest() != chunk['files']['pairs.bin']['sha256']:
        raise ValueError('Pair inventory changed in ' + chunk['folder'])
    path = folder/'factors'/f'{index:06d}.f64'
    last = time.monotonic()
    h = hashlib.sha256()
    with path.open('xb') as f:
        for start in range(0, len(pairs), 2048):
            batch = pairs[start:start+2048]
            result = np.empty(len(batch), dtype='<f8')
            scales = _scales(nodes, norm, batch)
            code = kernel(len(batch), len(nodes), state['nz'],
                          *map(ptr, (batch, nodes, scales, *grid, mu, result)))
            if code:
                raise ValueError('On-the-fly attenuation kernel error ' + str(code))
            h.update(result)
            result.tofile(f)
            if time.monotonic() - last > 5:
                heartbeat(state, (start + len(batch))*16, str(index))
                last = time.monotonic()
        f.flush()
        os.fsync(f.fileno())
    heartbeat(state, len(pairs)*16, str(index))
    atomic(path.with_suffix('.json'), dict(bytes=path.stat().st_size, sha256=h.hexdigest()))


def prepare(acq, q):
    """Prepare once before the projection MPI step and return the manifest SHA."""
    from miphys_native_runtime_v212 import prepare as compile_lib, FLAGS
    from miphys_pair_attenuation_v309 import rasterize
    from miphys_saved_jobs_v309 import dispatch

    acq = Path(acq).resolve()
    base = Path(q['cache']).resolve()
    m = load(base/'manifest.json')
    _validate(q, m)
    geo_sha = q['mergedProjectorV286']['geometryManifestSha256']
    angular = base/'angular-distribution-v2.npz'
    if (digest(base/'manifest.json') != geo_sha or digest(angular) != m['angularDistribution']['sha256']
            or digest(base/'detectors.npz') != m['detectors']['sha256']):
        raise ValueError('Changed scanner inputs for attenuation')
    with np.load(angular, allow_pickle=False) as data:
        nodes = data['nodes_mm']
        grid = grid_for(nodes, m['configuration'])
    with np.load(base/'detectors.npz', allow_pickle=False) as data:
        nz = int(np.max(data['rings'])) + 1
    final = acq / FOLDER
    tasks = _tasks(m)

    def progress(stage, done, total, extra=None):
        atomic(acq/'progress.json', dict(stage=stage, done=done, total=total,
               updatedAt=time.time(), **(extra or {})))

    with (acq/'.otf-attenuation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if final.exists():
            verify_factors(q, m, final)
            return q['onFlyAttenuationSha256']
        library = compile_lib(acq/'native-otf', SOURCE, FLAGS, ['otf_factors'])
        with TemporaryDirectory(dir=acq, prefix='.otf-ac-') as tmp:
            folder = Path(tmp)
            (folder/'factors').mkdir()
            desc = rasterize(base, q, dict(grid=grid), folder/'mu.f64', progress)
            identity = dict(geometrySha256=geo_sha, attenuation=desc, grid=grid,
                            rasterSha256=digest(folder/'mu.f64'),
                            averaging='v309, normalized cosA*cosB/distance^2, 16 entrance rays',
                            sources={name: digest(SOURCE.with_name(name)) for name in (
                                SOURCE.name, 'otf_attenuation.py', 'miphys_pair_attenuation_v309.py',
                                'miphys_attenuation_geometry_v309.py')})
            state = dict(base=str(base), folder=str(folder), grid=grid, nz=nz,
                         library=library, librarySha256=digest(library))

            def update(done, total, extra):
                progress('Computing pair transmission from the frozen mu-map', done, total, extra)

            dispatch('otf_attenuation', 'factor_task', state, len(tasks), folder/'work',
                     q.get('workers', 1), q.get('nodes', 1), update)
            files = {}
            for i, task in enumerate(tasks):
                name = f'factors/{i:06d}.f64'
                receipt = (folder/name).with_suffix('.json')
                files[name] = load(receipt)
                if files[name]['bytes'] != task['count'] * 8:
                    raise ValueError('Incomplete attenuation factor task')
                receipt.unlink()
            if digest(folder/'mu.f64') != identity['rasterSha256']:
                raise ValueError('Raster changed during attenuation preparation')
            (folder/'mu.f64').unlink()
            atomic(folder/'manifest.json', dict(contract=CONTRACT, status='complete',
                   identity=identity, files=files, pairs=m['pairs'], scaleTasks=tasks))
            sha = digest(folder/'manifest.json')
            os.replace(folder, final)
            return sha


def mpi_factors(w, acq, q, m, scanning, workspace=None, *, stored_base=None):
    """Recreate FP64 transmission only for chunks intersecting this rank."""
    from ram_scanner import fan, share, gather, vectors, immutable
    from miphys_native_runtime_v212 import prepare as compile_lib, FLAGS
    from miphys_pair_attenuation_v309 import rasterize
    import io
    folder = acq/FOLDER
    base = stored_base or acq/'ram-scanner'/'weights'
    angular = base/'angular-distribution-v2.npz'
    raw = fan(w,None if w.rank else angular.read_bytes())
    if hashlib.sha256(raw).hexdigest()!=m['angularDistribution']['sha256']:
        raise ValueError('MPI angular geometry changed')
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        nodes = np.ascontiguousarray(data['nodes_mm'],dtype='<f8')
        norm = data['outward_normals']
    grid = grid_for(nodes,m['configuration'])
    meta = mu = None
    if not w.rank:
        _validate(q,m)
        with np.load(base/'detectors.npz',allow_pickle=False) as data:
            nz = int(np.max(data['rings']))+1
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'mu.f64'
            # v68 writes a lock and stages a native map under its base. Keep
            # both local, even on replay of a read-only acquisition/projector.
            from ram_scanner import read
            (Path(tmp)/'manifest.json').write_bytes(read(base/'manifest.json'))
            desc = rasterize(Path(tmp),q,dict(grid=grid),path,lambda *args:None)
            mu = path.read_bytes()
        # Build in the current allocation, including standalone ReQon.
        library = compile_lib((workspace or Path.cwd())/'native-otf',SOURCE,FLAGS,['otf_factors'])
        meta = [nz,str(library),hashlib.sha256(mu).hexdigest()]
        print('MPI distributed #3 transmission',flush=True)
    nz,library,sha = share(w,meta)
    kernel = _kernel(library)
    mu = np.frombuffer(fan(w,mu),dtype='<f8')
    axes = _axis_arrays(grid)
    if len(mu)!=int(np.prod(axes[0])) or hashlib.sha256(mu).hexdigest()!=sha:
        raise ValueError('Invalid MPI attenuation map')
    tasks = _tasks(m)
    rows = []
    for i,task in enumerate(tasks):
        chunk = m['chunks'][task['chunk']]
        pairs = vectors.get(str(base/chunk['folder']/'pairs.bin'))
        if pairs is None:continue
        values = np.empty(len(pairs),dtype='<f8')
        for start in range(0,len(pairs),2048):
            batch = pairs[start:start+2048]
            scales = _scales(nodes,norm,batch)
            if kernel(len(batch),len(nodes),nz,*map(ptr,(batch,nodes,scales,*axes,mu,values[start:]))):
                raise ValueError('MPI transmission kernel failed')
        name = f'factors/{i:06d}.f64'
        rows.append((name,dict(bytes=values.nbytes,sha256=hashlib.sha256(values).hexdigest())))
        vectors[str(folder/name)] = values
    all_rows = gather(w,rows)
    path = folder/'manifest.json'
    if not w.rank:
        files = dict(all_rows)
        if len(files)!=len(tasks) or any(files[k]!=v for k,v in all_rows):
            raise ValueError('Missing or inconsistent MPI transmission')
        if scanning:
            folder.mkdir()
            atomic(path,dict(contract=CONTRACT,status='complete',pairs=m['pairs'],scaleTasks=tasks,
                             files=files,identity=dict(geometrySha256=digest(base/'manifest.json'),
                             rasterSha256=sha,grid=grid,attenuation=desc,storage='rank-memory')))
            q['onFlyAttenuationSha256'] = digest(path)
        _,saved,_ = read_factors(q,m,folder)
        if saved['files']!=files or saved['identity']['rasterSha256']!=sha:
            raise ValueError('Recomputed transmission differs from measurement')
    immutable[path] = fan(w,None if w.rank else path.read_bytes())

def stored_factors(w, config, acq):
    """Stage rank-owned transmissions for a file-driven saved V2 acquisition."""
    from ram_scanner import fan, share, read, immutable, vectors
    from execution import assignment_end, load_plan

    request = acq/'request.json'
    q = json.loads(read(request))
    if not q.get('fileContract') or not q['acquisitionPhysics'].get('attenuation'):
        return  # Historical WEBWORLD runs retain their original saved v309 factors.
    first = Path(config['stages'][0]['folder'])
    scanning = config['acquire']
    if not scanning and not share(w, None if w.rank else any(
            load(Path(s['folder'])/'request.json')['corrections'].get('attenuation')
            for s in config['stages'])):
        return
    base = Path(q['cache'])
    manifest = read(base/'manifest.json')
    if hashlib.sha256(manifest).hexdigest() != q['mergedProjectorV286']['geometryManifestSha256']:
        raise ValueError('Saved geometry changed before #3 transmission')
    m = json.loads(manifest)
    _validate(q, m)
    cuts = [0]
    if not w.rank:
        ex, sha = load_plan(first/'execution.json')
        if (ex['incidentPairs'] != m['pairs'] or len(ex['ranks']) != w.size
                or sha != config['stages'][0]['execution']):
            raise ValueError('Invalid saved #3 rank layout')
        for assignment in ex['ranks']:
            cuts.append(assignment_end(assignment, cuts[-1], m['pairs']))
    cuts = share(w, cuts)
    lo, hi = cuts[w.rank:w.rank+2]
    start = 0
    for ch in m['chunks']:
        end = start + ch['pairs']
        if max(start, lo) < min(end, hi):
            path = base/ch['folder']/'pairs.bin'
            pairs = np.fromfile(path, dtype='<u4')
            if (pairs.nbytes != 8*ch['pairs'] or
                    hashlib.sha256(pairs).hexdigest() != ch['files']['pairs.bin']['sha256']):
                raise ValueError('Changed saved detector pairs in ' + ch['folder'])
            vectors[str(path)] = pairs.reshape(-1, 2)
        start = end
    mpi_factors(w, acq, q, m, scanning, workspace=first, stored_base=base)
    if scanning:
        if not w.rank:
            atomic(request, q)
        immutable[request] = fan(w, None if w.rank else request.read_bytes())
