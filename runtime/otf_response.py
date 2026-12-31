"""Compile the job's compact #12 interpolation tables from its frozen detector model.

The native Step 2 compiler and its independent table reader are reused. No
expanded detector-pair response or voxel coefficients are generated here.
"""
import fcntl
import json
from pathlib import Path

import numpy as np

from miphys_projector_v2 import digest, save_json
from miphys_response_v285 import load_inputs, ResponseBuilder
from miphys_compact_response_v299 import (CONTRACT, CompactResponse, export_tables,
                                         verify, write_json)


def _samples(inputs):
    if inputs.get('mpi_samples') is not None:
        yield from inputs['mpi_samples']
        return
    chunks = inputs['manifest']['chunks']
    indices = [i for i, c in enumerate(chunks) if c['pairs']]
    if not indices:
        raise ValueError('Cannot prepare #12 for an empty detector-pair plan')
    for j in np.linspace(0, len(indices)-1, min(8, len(indices)), dtype=int):
        index = indices[j]
        c = chunks[index]
        count = c['pairs']
        path = inputs['cache'] / c['folder'] / 'pairs.bin'
        if (path.stat().st_size != count*8 or
                digest(path) != c['files']['pairs.bin']['sha256']):
            raise ValueError('Incident pair list changed during #12 preparation')
        with path.open('rb') as stream:
            for row in np.linspace(0, count-1, min(4, count), dtype=int):
                stream.seek(int(row)*8)
                yield index, int(row), np.fromfile(stream, '<u4', 2).reshape(1, 2)


def _compile(root, inputs, native=None):
    folder = root / 'compact-response'
    native = native or root/'native-cache'
    ref = ResponseBuilder(inputs, native)
    m = export_tables(inputs, ref, folder)
    table = CompactResponse(folder, native)
    rows = []
    rng = np.random.default_rng(299)
    for index, row, pair in _samples(inputs):
        direct = ref.fold(pair)
        compact = table.fold(pair)
        if any(not np.array_equal(direct[k], compact[k]) for k in direct):
            raise ValueError('On-the-fly #12 table differs from native FP64 response')
        p = compact['probability.bin']
        accepted = float(compact['accepted.bin'][0])
        accounted = float(p.sum() + compact['same_face_loss.bin'][0])
        if (not np.all(np.isfinite(p)) or np.any(p <= 0)
                or not np.isclose(accounted, accepted, rtol=2e-12, atol=2e-13)):
            raise ValueError('On-the-fly #12 probability check failed')
        keys = compact['measured_pair_keys.bin']
        x, y = rng.normal(size=1), rng.normal(size=len(keys))
        fwd = float(table.apply(pair, x, keys) @ y)
        back = float(x @ table.apply(pair, y, keys, True))
        if not np.isclose(fwd, back, rtol=5e-12, atol=2e-13):
            raise ValueError('On-the-fly #12 adjoint check failed')
        rows.append(dict(chunk=index, row=row, pair=pair[0].tolist(),
                         bitwiseEqual=True, massResidual=abs(accounted-accepted),
                         adjointResidual=abs(fwd-back)))
    if digest(inputs['cache'] / 'manifest.json') != m['identity']['geometryManifestSha256']:
        raise ValueError('Detector pair plan changed while compiling #12')
    write_json(folder / 'verification.json',
               dict(contract=CONTRACT, key=m['key'], identity=m['identity'],
                    prepared=True, productionReady=False, inputPairs=m['pairCount'],
                    sampledPairs=len(rows), samples=rows, allSamplesBitwiseEqual=True,
                    tablePayloadBytes=sum(f['bytes'] for f in m['files'].values()),
                    detectorCount=len(ref.blocks), expandedPayloadBytesWritten=0))
    write_json(folder / 'complete.json',
               dict(contract=CONTRACT, manifestSha256=digest(folder / 'manifest.json'),
                    reportSha256=digest(folder / 'verification.json')))


def prepare_response(cache, scene, model, root, mpi_samples=None):
    """Return the frozen AB6 response descriptor. One coordinator per scanner."""
    root, cache = Path(root).resolve(), Path(cache).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'run.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        req = dict(compactResponseV299=True, geometryScene=str(Path(scene).resolve()),
                   geometryManifestSha256=digest(cache / 'manifest.json'),
                   cache=str(cache), empiricalDetectorModel=model)
        inputs = load_inputs(req, pair_plan=True)
        inputs["mpi_samples"] = mpi_samples
        q = root / 'request.json'
        if q.exists():
            if json.loads(q.read_bytes()) != (req if mpi_samples is None else dict(req,empiricalDetectorModel={'sha256':model['sha256']})):
                raise ValueError('Use a fresh #12 directory for a different scanner or model')
        else:
            # The parent acquisition already preserves the complete payload.
            save_json(q, req if mpi_samples is None else dict(req,empiricalDetectorModel={'sha256':model['sha256']}))
        folder = root / 'compact-response'
        if not (folder / 'complete.json').exists():
            if mpi_samples is None:
                _compile(root, inputs)
            else:
                # Compile, fsync and sample on local memory where available.
                # Keep the executable cache off noexec shared memory mounts.
                import shutil, tempfile, os
                from miphys_compact_response_v299 import BUDGET, MIN_FREE
                ram = Path('/dev/shm')
                use_ram = (ram.is_dir() and os.access(ram,os.W_OK) and
                           shutil.disk_usage(ram).free > MIN_FREE+BUDGET)
                with tempfile.TemporaryDirectory(dir=ram if use_ram else None) as tmp:
                    local = Path(tmp)
                    _compile(local, inputs, native=root/'native-cache')
                    shutil.copytree(local/'compact-response',folder)
        report = verify(root)['report']
        if (report['identity'] != inputs['identity'] or not report['sampledPairs']
                or report['allSamplesBitwiseEqual'] is not True):
            raise ValueError('Frozen #12 verification differs from the selected response')
        return dict(version=286, geometryManifestSha256=req['geometryManifestSha256'],
                    responseStorage='compact-v299', responseRoot=str(root),
                    responseKey=report['key'], responseManifestSha256=digest(folder / 'manifest.json'),
                    modelSha256=model['sha256'])
