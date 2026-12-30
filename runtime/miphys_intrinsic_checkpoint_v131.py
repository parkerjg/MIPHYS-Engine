"""Transactional detector-domain OSEM checkpoints and wall-clock stage accounting.

Checkpoints commit only after a complete measured subset update. Resource changes
are allowed; acquisition, operator, corrections, iteration order and code are not.
No partial pre-v131 image is accepted as a checkpoint.
"""
import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
import numpy as np

CONTRACT = 'miphys-intrinsic-checkpoint-v131'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        with temp.open('w') as f:
            json.dump(value, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
        sync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def save_image(path, image):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        with temp.open('wb') as f:
            np.save(f, image, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
        sync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def identity(request, operator_identity):
    science = {k: v for k, v in request.items()
               if k not in ('nodes', 'workers', 'memoryGbPerNode', 'wallTimeHours')}
    parent = Path(request['acquisition'])
    inputs = {name: digest(parent / name) for name in
              ('request.json', 'detector-readout/blocks.json', 'tof-report.json',
               'count-statistics.json', 'import-report.json', 'scatter-report.json', 'randoms-report.json',
               'rate-effects-report.json') if (parent / name).is_file()}
    code = Path(__file__).parent
    # Runtime files only; no generated per-run files or timestamps.
    runtime = {p.name: digest(p) for p in sorted(code.glob('*.py'))
               if p.name.startswith(('miphys_', 'cached_', 'run_cached_web'))}
    value = dict(contract=CONTRACT, request=science, operator=operator_identity,
                 acquisition=inputs, runtime=runtime)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class Checkpoint:
    def __init__(self, root, token, shape, iterations, subsets):
        self.root = Path(root)
        self.folder = self.root / 'intrinsic-checkpoints-v131'
        self.folder.mkdir(exist_ok=True)
        self.pointer = self.root / 'reconstruction-checkpoint.json'
        self.token, self.shape = token, tuple(shape)
        self.iterations, self.subsets = iterations, subsets
        self.total = iterations * subsets

    def load(self):
        if not self.pointer.exists():
            return None
        state = json.loads(self.pointer.read_text())
        if state.get('contract') != CONTRACT or state.get('token') != self.token:
            raise ValueError('Checkpoint scientific settings or runtime mismatch; refusing resume')
        completed = state.get('completedSubsets')
        records_name=state.get('records','')
        if not isinstance(records_name,str) or Path(records_name).name!=records_name or not records_name.endswith('.json'):
            raise ValueError('Invalid checkpoint records path')
        records_path=self.folder/records_name
        if records_path.is_symlink() or digest(records_path)!=state.get('recordsSha256'):
            raise ValueError('Checkpoint records checksum mismatch')
        records=json.loads(records_path.read_text())
        if type(completed) is not int or not 1 <= completed <= self.total or not isinstance(records, list) or len(records) != completed:
            raise ValueError('Invalid checkpoint subset count')
        for i, record in enumerate(records):
            if (record.get('iteration'), record.get('subset')) != (i // self.subsets + 1, i % self.subsets + 1):
                raise ValueError('Checkpoint subset order mismatch')
        name = state.get('image', '')
        if not isinstance(name, str) or Path(name).name != name or not name.endswith('.npy'):
            raise ValueError('Invalid checkpoint image path')
        path = self.folder / name
        if path.is_symlink() or digest(path) != state.get('sha256'):
            raise ValueError('Checkpoint image checksum mismatch')
        image = np.load(path, allow_pickle=False)
        if image.shape != self.shape or not np.isfinite(image).all() or np.any(image < 0):
            raise ValueError('Invalid checkpoint image values or shape')
        return image, records

    def save(self, image, records):
        if not records or len(records) > self.total:
            raise ValueError('Invalid checkpoint update')
        old = json.loads(self.pointer.read_text()) if self.pointer.exists() else None
        path = self.folder / (uuid.uuid4().hex + '.npy')
        save_image(path, image)
        record_path=self.folder/(path.stem+'-records.json')
        atomic(record_path, records)
        state=dict(contract=CONTRACT, token=self.token, completedSubsets=len(records),
                   totalSubsets=self.total, iteration=records[-1]['iteration'],
                   subset=records[-1]['subset'], subsets=self.subsets, iterations=self.iterations,
                   image=path.name, sha256=digest(path), records=record_path.name,
                   recordsSha256=digest(record_path), committedAt=time.time())
        # This small receipt is both the restart pointer and the UI receipt.
        atomic(self.pointer, state)
        if old:
            for key in ('image','records'):
                name=old.get(key,'')
                if name and Path(name).name==name:
                    (self.folder/name).unlink(missing_ok=True)



class Timings:
    """Nonoverlapping coordinator wall times, including I/O and worker waits."""
    def __init__(self, root, new_attempt=True):
        self.path = Path(root) / 'reconstruction-timings.json'
        self.data = json.loads(self.path.read_text()) if self.path.exists() else dict(
            contract='miphys-reconstruction-timings-v131', stages={}, attempts=[], active=None)
        prior = self.data.get('active')
        if prior:
            self.data.setdefault('interruptedStages', []).append(prior)
        self.data['active'] = None
        if new_attempt:
            self.data['attempts'].append(dict(startedAt=time.time(), slurmJob=os.environ.get('SLURM_JOB_ID')))
        self.flush()

    def flush(self):
        self.data['updatedAt'] = time.time()
        atomic(self.path, self.data)

    @contextmanager
    def stage(self, key, **context):
        if self.data.get('active'):
            raise RuntimeError('Stage timing scopes must not overlap')
        started = time.monotonic()
        self.data['active'] = dict(name=key, startedAt=time.time(), **context)
        self.flush()
        try:
            yield
        except BaseException:
            self.data.setdefault('interruptedStages', []).append({**self.data['active'], 'observedSeconds':time.monotonic()-started})
            raise
        else:
            seconds = time.monotonic() - started
            entry = self.data['stages'].setdefault(key, dict(seconds=0., calls=0))
            entry.update(seconds=entry['seconds']+seconds, calls=entry['calls']+1, lastSeconds=seconds)
        finally:
            self.data['active'] = None
            self.flush()

    def fields(self):
        active = self.data.get('active')
        return dict(phase=active['name'], phaseStartedAt=active['startedAt']) if active else {}
