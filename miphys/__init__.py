"""File-based HD acquisition and reconstruction. Launch one isolated MPI job per call."""
from pathlib import Path
import os
import subprocess
import sys

__version__ = '0.6'
ROOT = Path(__file__).resolve().parents[1]


def _local_modules():
    # The original AB6 modules share a flat namespace. Make them available
    # only when loading the low-level input or planner modules.
    path = str(ROOT / 'runtime')
    if path not in sys.path:
        sys.path.append(path)


def _run(command, scanner, settings, output, strategy, projector, ranks, memory_gib,
         check, trace, extra):
    out = Path(output).resolve()
    args = [sys.executable, str(ROOT / command), '--scanner', os.fspath(scanner),
            '--settings', os.fspath(settings), '--output', str(out),
            '--strategy', strategy, '--ranks-per-node', str(ranks),
            '--memory-gib', str(memory_gib), *extra]
    if projector is not None:
        args.extend(['--projector', os.fspath(projector)])
    if check:
        args.append('--check')
    if trace:
        args.append('--trace')
    # A process boundary lets Python callers run MPI repeatedly without
    # re-initializing a finalized communicator or changing their working directory.
    if any(key in os.environ for key in ('OMPI_COMM_WORLD_RANK', 'PMI_RANK', 'SLURM_PROCID')):
        raise RuntimeError('Call the Python API once outside MPI. Use the CLI with --mpi inside a launcher.')
    subprocess.run(args, check=True)
    return None if check else out


def acquire(*, scanner, source, settings, output, scene=None, recon=(), strategy='onfly',
            projector=None, ranks=1, memory_gib=8, check=False, trace=False):
    """Acquire into a new directory. Supply an ordered sequence of inline recipes."""
    if isinstance(recon, (str, os.PathLike)):
        recon = [recon]
    extra = ['--source', os.fspath(source)]
    if scene is not None:
        extra.extend(['--scene', os.fspath(scene)])
    for path in recon:
        extra.extend(['--recon', os.fspath(path)])
    return _run('acquisition.py', scanner, settings, output, strategy, projector,
                ranks, memory_gib, check, trace, extra)


def reconstruct(*, scanner, input, settings, output, strategy='onfly', projector=None,
                ranks=1, memory_gib=8, check=False, trace=False):
    """Reconstruct an existing measurement directory without access to source activity."""
    return _run('reqon.py', scanner, settings, output, strategy, projector,
                ranks, memory_gib, check, trace, ['--input', os.fspath(input)])


def iter_counts(directory):
    """Yield ((face_a, face_b), ndarray) in acquisition units, one block at a time.

    Reads the public file format with NumPy alone. Coordinates are zero-based.
    Keep the complete run directory available while iterating.
    """
    import hashlib
    import io
    import json
    import numpy as np
    root = Path(directory)
    folder = root / 'readout'
    seal = json.loads((root / 'ab6-measurement.json').read_bytes())

    def checked(path, expected):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch for {path.name}')
        return json.loads(raw)

    meta = checked(folder / 'blocks.json', seal['readoutSha256'])
    index = checked(folder / 'arrays-v150.json', meta['arrayIndexSha256'])
    if (not (root / 'complete').is_file() or meta['complete'] is not True
            or index.get('contract') != 'miphys-array-store-v150' or not meta['blocks']):
        raise ValueError('Expected a completed file-mode HD measurement')
    dim = meta['identity']['dimensions']
    width = dim['tangential'] * dim['axial']
    dtype = np.dtype('<i8' if meta['physicalCounts']['poisson'] else '<f8')
    names = {v['pack'] for v in index['arrays'].values()}
    if len(names) != 1:
        raise ValueError('Expected a single measurement stream')
    name = names.pop()
    if name != Path(name).name or not name.endswith('.npybin'):
        raise ValueError('Invalid stream name')
    with (folder / name).open('rb') as stream:
        seen = set()
        for entry in meta['blocks']:
            a, b = entry['faces']
            if not 0 <= a < b < dim['faces'] or (a, b) in seen or entry['file'] != f'{a:04d}-{b:04d}.npy':
                raise ValueError('Invalid face block')
            seen.add((a, b))
            row = index['arrays'][entry['file']]
            if row['offset'] != stream.tell() or not 0 < row['bytes'] <= 8*width*width + 4096:
                raise ValueError('Invalid packed record')
            data = stream.read(row['bytes'])
            if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError(f'Damaged measurement on faces {a}, {b}')
            arr = np.load(io.BytesIO(data), allow_pickle=False)
            if (arr.shape != (width, width) or arr.dtype != dtype or not arr.flags.c_contiguous
                    or hashlib.sha256(arr).hexdigest() != entry['dataSha256']):
                raise ValueError('Measurement array failed validation')
            yield (a, b), arr
        if stream.read(1) or len(seen) != len(index['arrays']):
            raise ValueError('Unexpected measurement payload')
