"""Lossless indexed NPY streams. Logical chunk identities are independent of files.

No writable mmap on scratch. Writers assemble bounded buffers in RAM and append them to one stream per
dataset. Readers verify immutable records and retain data in RAM.
Legacy NPY files remain readable. Only numeric chunk/face arrays are packed by
transaction(); image volumes and geometry files keep their existing format.
"""
import collections
import contextlib
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import re
import threading
import uuid
import numpy as np

CONTRACT = 'miphys-array-store-v150'
INDEX = 'arrays-v150.json'
PACK_BYTES = 256 * 2**20
_CACHE_LIMIT = 256 * 2**20
_cache = collections.OrderedDict()
_cache_bytes = 0
_indexes = {}
_totals = {}
_handles = collections.OrderedDict()
_local = threading.local()
_NUMERIC = re.compile(r'^\d+(?:-\d+)?(?:\.pending)?\.npy$')


def configure_cache(byte_limit):
    global _CACHE_LIMIT
    _CACHE_LIMIT = max(0, int(byte_limit))
    _trim()


def _trim():
    global _cache_bytes
    while _cache_bytes > _CACHE_LIMIT and _cache:
        _, data = _cache.popitem(last=False)
        _cache_bytes -= len(data)


def invalidate(folder=None):
    """Call at phase boundaries when another process publishes a replacement."""
    global _cache_bytes
    prefix = str(Path(folder).absolute()) if folder is not None else None
    for key in list(_indexes):
        if prefix is None or key == prefix or key.startswith(prefix + os.sep):
            del _indexes[key]
            _totals.pop(key,None)
    for key in list(_handles):
        if prefix is None or key == prefix or key.startswith(prefix + os.sep):
            os.close(_handles.pop(key))
    for key in list(_cache):
        if prefix is None or key.startswith(prefix + os.sep):
            _cache_bytes -= len(_cache.pop(key))


def _writers():
    return getattr(_local, 'writers', None) or {}


def _index(folder):
    folder = Path(folder).absolute(); key = str(folder)
    writer = _writers().get(key)
    if writer is not None:
        return writer.entries
    if key not in _indexes:
        try:
            doc = json.loads((folder / INDEX).read_text())
        except FileNotFoundError:
            _indexes[key] = {};_totals[key]=0
        else:
            if doc.get('contract') != CONTRACT:
                raise ValueError('Unknown packed array contract')
            entries = doc['arrays']
            for name, entry in entries.items():
                if Path(name).name != name or Path(entry['pack']).name != entry['pack']:
                    raise ValueError('Invalid packed array path')
                if entry['offset'] < 0 or entry['bytes'] < 0:
                    raise ValueError('Invalid packed array extent')
            _indexes[key] = entries;_totals[key]=sum(v['bytes'] for v in entries.values())
    return _indexes[key]


def _entry(path):
    if not isinstance(path, (str, os.PathLike)):
        return None
    path = Path(path).absolute()
    if path.suffix not in ('.npy', '.tmp', '.count-tmp'):
        return None
    return _index(path.parent).get(path.name)


def _read_extent(path, offset, count):
    key=str(path)
    fd=_handles.get(key)
    if fd is None:
        fd=os.open(path,os.O_RDONLY);_handles[key]=fd
        while len(_handles)>64:os.close(_handles.popitem(last=False)[1])
    else:_handles.move_to_end(key)
    chunks=[];remaining=count
    while remaining:
        part=os.pread(fd,remaining,offset)
        if not part:break
        chunks.append(part);offset+=len(part);remaining-=len(part)
    return b''.join(chunks)


def _remember(key, data):
    global _cache_bytes
    if len(data)<=_CACHE_LIMIT:
        prior=_cache.pop(key,None)
        if prior is not None:_cache_bytes-=len(prior)
        _cache[key]=data;_cache_bytes+=len(data);_trim()


def _record(path, entry):
    path=Path(path).absolute();writer=_writers().get(str(path.parent))
    offset,count=entry['offset'],entry['bytes']
    if writer is not None and entry['pack']==writer.pack_name and offset>=writer.base_offset:
        start=offset-writer.base_offset
        raw=writer.buffer.getbuffer()[start:start+count].tobytes()
    else:
        pack=path.parent/entry['pack']
        if writer is not None and entry['pack']==writer.pack_name:pack=writer.pending
        # Whole datasets that fit are retained. For larger datasets, cache only
        # requested records and reuse the open stream: no giant read amplification.
        whole=writer is None and _totals.get(str(path.parent),_CACHE_LIMIT+1)<=_CACHE_LIMIT
        key=str(pack) if whole else str(pack)+':'+str(offset)+':'+str(count)
        data=_cache.get(key)
        if data is None:
            data=pack.read_bytes() if whole else _read_extent(pack,offset,count)
            _remember(key,data)
        else:_cache.move_to_end(key)
        raw=data[offset:offset+count] if whole else data
    if len(raw)!=count or hashlib.sha256(raw).hexdigest()!=entry['sha256']:
        raise ValueError('Packed array checksum mismatch: '+str(path))
    return raw


def load(file, mmap_mode=None, allow_pickle=False, **kwargs):
    entry = _entry(file)
    if entry is None:
        value=np.load(file, mmap_mode=mmap_mode, allow_pickle=allow_pickle, **kwargs)
        from miphys_compact_values_v301 import decode
        return decode(value)
    if mmap_mode in ('r+', 'w+'):
        raise ValueError('Packed arrays require explicit RAM updates and save()')
    from miphys_compact_values_v301 import decode
    return decode(np.load(io.BytesIO(_record(file, entry)), allow_pickle=allow_pickle, **kwargs))


def exists(path):
    return _entry(path) is not None or Path(path).exists()


def size(path):
    entry = _entry(path)
    return entry['bytes'] if entry is not None else Path(path).stat().st_size


def digest(path):
    entry = _entry(path)
    if entry is not None:
        # Validate actual bytes, including when callers only request a receipt.
        return hashlib.sha256(_record(path, entry)).hexdigest()
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def _atomic(path, data):
    path = Path(path); tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w') as stream:
        json.dump(data, stream, allow_nan=False, separators=(',', ':'))
        stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


class Writer:
    def __init__(self, folder, shard=None, pack_bytes=PACK_BYTES):
        self.folder = Path(folder).absolute(); self.folder.mkdir(parents=True, exist_ok=True)
        self.shard = shard
        self.entries = dict(_index(self.folder)) if shard is None else {}
        self.changed = False
        self.owned_packs={e['pack'] for e in self.entries.values()}
        self.pack_bytes = int(pack_bytes)
        self.pack_name = None; self.buffer = io.BytesIO();self.base_offset=0;self.stream=None;self.pending=None
        self.physical_bytes = 0; self.pack_count = 0

    def save(self, name, array, allow_pickle=False, **kwargs):
        if Path(name).name != name:
            raise ValueError('Array name must be a basename')
        if allow_pickle or np.asarray(array).dtype.hasobject:
            raise ValueError('Object arrays are not scientific packed data')
        stream = io.BytesIO(); np.save(stream, array, allow_pickle=False, **kwargs)
        raw = stream.getvalue()
        if self.buffer.tell() and self.buffer.tell() + len(raw) > self.pack_bytes:
            self.flush_pack()
        if self.pack_name is None:
            self.pack_name = 'values-' + uuid.uuid4().hex + '.npybin'
        offset = self.base_offset+self.buffer.tell(); self.buffer.write(raw)
        self.entries[name] = dict(pack=self.pack_name, offset=offset, bytes=len(raw),
                                  sha256=hashlib.sha256(raw).hexdigest())
        self.changed = True
        return self.entries[name]

    def flush_pack(self):
        if not self.buffer.tell():return
        if self.stream is None:
            self.pending=(self.folder/self.pack_name).with_suffix('.pending')
            self.stream=self.pending.open('wb',buffering=2**20)
        self.stream.write(self.buffer.getbuffer());self.stream.flush()
        self.base_offset+=self.buffer.tell()
        self.buffer.close();self.buffer=io.BytesIO()

    def finish_stream(self):
        if self.pack_name is None:return
        self.flush_pack()
        self.stream.flush();os.fsync(self.stream.fileno());self.stream.close();self.stream=None
        self.pending.replace(self.folder/self.pack_name)
        self.owned_packs.add(self.pack_name)
        self.physical_bytes+=self.base_offset;self.pack_count+=1
        self.base_offset=0;self.pack_name=None;self.pending=None

    def abort(self):
        if self.stream is not None:self.stream.close();self.stream=None
        self.buffer.close()

    def commit(self):
        if not self.changed:
            return
        self.finish_stream()
        name = INDEX if self.shard is None else 'arrays-' + str(self.shard) + '.json'
        _atomic(self.folder / name, dict(contract=CONTRACT, arrays=self.entries))
        self.changed = False
        used={e['pack'] for e in self.entries.values()}
        for name in self.owned_packs-used:(self.folder/name).unlink(missing_ok=True)
        self.owned_packs=used
        invalidate(self.folder)

    def close(self):
        self.commit(); self.abort()


def merge_shards(folder, shards, expected):
    folder = Path(folder); entries = {}
    for shard in shards:
        doc = json.loads((folder / ('arrays-' + str(shard) + '.json')).read_text())
        if doc.get('contract') != CONTRACT or entries.keys() & doc['arrays'].keys():
            raise ValueError('Invalid/overlapping projection shard')
        entries.update(doc['arrays'])
    if set(entries) != set(expected):
        raise ValueError('Packed projection coverage mismatch')
    _atomic(folder / INDEX, dict(contract=CONTRACT, arrays=entries))
    invalidate(folder)


def save(file, arr, allow_pickle=False, **kwargs):
    if not isinstance(file, (str, os.PathLike)):
        return np.save(file, arr, allow_pickle=allow_pickle, **kwargs)
    path = Path(file).absolute()
    writers = getattr(_local, 'writers', None)
    if writers is None or np.asarray(arr).ndim>=3 or not _NUMERIC.fullmatch(path.name):
        return np.save(file, arr, allow_pickle=allow_pickle, **kwargs)
    key = str(path.parent)
    if key not in writers:
        writers[key] = Writer(path.parent)
    return writers[key].save(path.name, arr, allow_pickle=allow_pickle, **kwargs)


def replace(source, target):
    source, target = Path(source).absolute(), Path(target).absolute()
    writer = _writers().get(str(source.parent))
    if writer is not None and source.name in writer.entries:
        if target.parent != source.parent:
            raise ValueError('Packed rename must stay in its folder')
        writer.entries[target.name] = writer.entries.pop(source.name); writer.changed = True
        return target
    result = source.replace(target); invalidate(source); invalidate(target)
    return result


def commit():
    for writer in list(_writers().values()):
        writer.commit()


@contextlib.contextmanager
def session():
    if getattr(_local, 'writers', None) is not None:
        yield
        return
    _local.writers = {}
    try:
        yield
        commit()
    finally:
        for writer in _local.writers.values():
            writer.abort()
        _local.writers = None


def transaction(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        with session():
            return function(*args, **kwargs)
    return wrapped


class Accumulator:
    """Bounded RAM face-block accumulation, with lossless spill when necessary."""
    def __init__(self, folder, budget):
        self.folder = Path(folder); self.budget = int(budget)
        self.data = collections.OrderedDict(); self.bytes = 0; self.seen = set()

    def add(self, name, values):
        if name in self.data:
            out = self.data.pop(name)
        elif name in self.seen:
            out = load(self.folder / name)
            self.bytes += out.nbytes
        else:
            out = np.zeros(values.shape, dtype='<f8'); self.bytes += out.nbytes
        out += values
        self.data[name] = out; self.seen.add(name)
        while self.bytes > self.budget and self.data:
            key, value = self.data.popitem(last=False)
            save(self.folder / key, value); self.bytes -= value.nbytes

    def finish(self):
        for name, value in self.data.items():
            save(self.folder / name, value)
        self.data.clear(); self.bytes = 0


class Collector:
    """One sequential output writer per node, fed by bounded worker messages."""
    def __init__(self, ctx, shard=None):
        self.queue = ctx.Queue(maxsize=8)
        self.failed = ctx.Event()
        self.acks = queue.Queue(); self.error = None; self.shard = shard
        self.condition=threading.Condition();self.done=0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self.thread.start(); return self

    def _run(self):
        writers = {}
        try:
            while True:
                item = self.queue.get()
                if item[0]=='worker_done':
                    with self.condition:
                        self.done+=1;self.condition.notify_all()
                    continue
                if item[0] in ('commit', 'stop'):
                    for writer in writers.values():
                        writer.commit()
                    with self.condition:self.done=0
                    self.acks.put(True)
                    if item[0] == 'stop': break
                else:
                    _, filename, value = item
                    path = Path(filename).absolute(); key = str(path.parent)
                    if key not in writers: writers[key] = Writer(path.parent, shard=self.shard)
                    writers[key].save(path.name, value)
        except BaseException as exc:
            self.error = exc; self.failed.set(); self.acks.put(False)
        finally:
            for writer in writers.values(): writer.abort()

    def check(self):
        if self.failed.is_set():
            raise RuntimeError('Packed output writer failed') from self.error

    def commit(self, command='commit', expected_workers=0):
        # Multiprocessing queues preserve order per producer, not across producers.
        # Wait for each worker's trailing sentinel before sending our barrier.
        while True:
            self.check()
            with self.condition:
                if self.done>=expected_workers:break
                self.condition.wait(timeout=1)
        enqueue(self.queue, self.failed, (command,))
        while True:
            self.check()
            try: self.acks.get(timeout=1); break
            except queue.Empty: pass
        self.check(); invalidate()

    def __exit__(self, kind, value, tb):
        if kind is None:
            self.commit('stop'); self.thread.join()
        # On a worker failure do not publish incomplete output as a committed stage.
        else:
            self.failed.set()
        self.queue.cancel_join_thread(); self.queue.close()


def enqueue(channel, failed, item):
    while True:
        if failed.is_set(): raise RuntimeError('Packed output writer failed')
        try: channel.put(item, timeout=1); return
        except queue.Full: pass


def remove_tree(folder, **kwargs):
    import shutil
    folder = Path(folder).absolute(); prefix = str(folder)
    writers = _writers()
    for key in list(writers):
        if key == prefix or key.startswith(prefix + os.sep):
            writers.pop(key).abort()
    invalidate(folder)
    return shutil.rmtree(folder, **kwargs)


def rename(source, target):
    source, target = Path(source).absolute(), Path(target).absolute()
    prefix = str(source)
    for key in list(_writers()):
        if key == prefix or key.startswith(prefix + os.sep):
            writer = _writers().pop(key); writer.close()
    result = source.rename(target)
    invalidate(source); invalidate(target)
    return result
