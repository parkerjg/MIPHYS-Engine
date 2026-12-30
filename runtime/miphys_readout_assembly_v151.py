"""Single-pass, order-preserving detector readout assembly.

Each input chunk is decoded once. Independent detector-face regions are updated
by persistent threads; each pair receives additions in manifest/row order.
Float64 bins, response matrices and logical block identities are unchanged.
Large scanners use ordered packed spill streams, never writable scratch mmap.
"""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import uuid
import numpy as np
import miphys_array_store_v150 as arrays

CONTRACT = 'miphys-readout-assembly-v151'
COMPACT = ('directional-regenerated-f64-v142', 'directional-regenerated-angular-f64-v143')
RECORD = np.dtype([('index', '<u8'), ('value', '<f8')])
_RESIDENT_READER = None


class PairReader:
    """Retain small immutable partition packets; reuse descriptors for large ones."""
    def __init__(self, root, cache_bytes=512*2**20):
        self.root = Path(root); self.limit = int(cache_bytes)
        self.cache = collections.OrderedDict(); self.handles = collections.OrderedDict()
        self.bytes = 0; self.opens = 0; self.bytes_read = 0

    def extent(self, path, offset, length, total):
        if min(offset, length, total) < 0 or offset+length > total:
            raise ValueError('Readout pair extent outside packet')
        if path in self.cache:
            data = self.cache[path]; self.cache.move_to_end(path)
            return data[offset:offset+length]
        if path not in self.handles:
            fd = os.open(path, os.O_RDONLY); self.opens += 1
            if os.fstat(fd).st_size != total:
                os.close(fd); raise ValueError('Readout pair packet size mismatch')
            self.handles[path] = fd
            if len(self.handles) > 32: os.close(self.handles.popitem(last=False)[1])
        else: self.handles.move_to_end(path)
        fd = self.handles[path]
        whole = total <= self.limit
        start, count = (0, total) if whole else (offset, length)
        blocks = []; left = count
        while left:
            part = os.pread(fd, left, start)
            if not part: raise ValueError('Short readout pair packet')
            blocks.append(part); start += len(part); left -= len(part)
        data = b''.join(blocks); self.bytes_read += count
        if whole:
            while self.cache and self.bytes+len(data) > self.limit:
                self.bytes -= len(self.cache.popitem(last=False)[1])
            self.cache[path] = data; self.bytes += len(data)
            return data[offset:offset+length]
        return data

    def pairs(self, chunk):
        if chunk.get('compactRoutingV301'):
            from miphys_compact_pipeline_v301 import decode_coordinates
            r=chunk['compactRoutingV301'];p=self.root/chunk['folder']/'coordinates.npz'
            return decode_coordinates(self.extent(p,0,r['bytes'],r['bytes']),chunk),True
        spec = chunk.get('factorized')
        if spec:
            compact = spec['format'] in COMPACT
            filename = 'pairs.bin' if compact else 'rays.bin'
            count = int(spec['pairCount']); length = int(spec['pairBytes'])
            maximum = 2*2_000_000+(4*256)**2 if compact else max(1,int(chunk['pairs']))
            if not 0 < count <= maximum or not 0 < length <= maximum*8+65536:
                raise ValueError('Invalid readout pair packet count/length')
            raw = self.extent(self.root/chunk['folder']/filename,
                              int(spec['pairOffset']), length, int(chunk['files'][filename]['bytes']))
            from miphys_directional_packed_v140 import inflate
            raw = inflate(raw, count*8)
            if compact:
                delta = np.frombuffer(raw, dtype='u1').reshape(8, -1).T.copy().view('<u8').ravel()
                keys = np.cumsum(delta, dtype=np.uint64)
            else: keys = np.frombuffer(raw, dtype='<u8')
            n = int(spec['detectors'])
            if (hashlib.sha256(keys.tobytes()).hexdigest() != spec['pairSha256'] or
                    np.any(keys[1:] <= keys[:-1]) or np.any(keys >= np.uint64(n)**2)):
                raise ValueError('Readout pair checksum/order mismatch')
            pairs = np.column_stack((keys//n, keys%n)).astype('<u4')
            if len(pairs) != int(chunk['pairs']): raise ValueError('Readout pair count mismatch')
            return pairs, True
        count = int(chunk['pairs']); path = self.root/chunk['folder']/'pairs.bin'
        raw = self.extent(path, 0, count*8, count*8)
        return np.frombuffer(raw, dtype='<u4').reshape(-1, 2), False

    def close_handles(self):
        for fd in self.handles.values(): os.close(fd)
        self.handles.clear()

    def close(self):
        self.close_handles(); self.cache.clear(); self.bytes = 0


def resident_reader(root, limit):
    global _RESIDENT_READER
    root = Path(root).absolute()
    if _RESIDENT_READER is None or _RESIDENT_READER.root != root:
        if _RESIDENT_READER is not None: _RESIDENT_READER.close()
        _RESIDENT_READER = PairReader(root,limit)
    reader = _RESIDENT_READER; reader.limit = limit
    while reader.cache and reader.bytes > limit:
        reader.bytes -= len(reader.cache.popitem(last=False)[1])
    return reader


class OrderedAccumulator:
    """Disjoint face owners, FIFO updates. No unordered floating-point reduction."""
    def __init__(self, output, first_offset, workers, pending_bytes):
        self.output = output; self.first = first_offset; self.workers = workers
        self.limit = max(1, pending_bytes); self.pending = 0
        self.condition = threading.Condition(); self.error = None; self.stopping = False
        self.queues = [queue.Queue() for _ in range(workers)]
        self.times = [0.]*workers
        self.threads = [threading.Thread(target=self.run, args=(i,), daemon=True) for i in range(workers)]
        for thread in self.threads: thread.start()

    def run(self, owner):
        try:
            while True:
                item = self.queues[owner].get()
                if item is None: return
                index, value, unique, size = item
                started = time.perf_counter()
                if not self.stopping:
                    if unique: self.output[index] += value
                    else: np.add.at(self.output, index, value)
                self.times[owner] += time.perf_counter()-started
                with self.condition:
                    self.pending -= size; self.condition.notify_all()
        except BaseException as exc:
            with self.condition:
                self.error = exc; self.condition.notify_all()

    def check(self):
        if self.error is not None: raise self.error

    def submit(self, index, values, owners, unique):
        for owner in np.flatnonzero(np.bincount(owners,minlength=self.workers)):
            mask = owners == owner
            ix = np.asarray(index[mask]-self.first, dtype=np.int64)
            value = np.asarray(values[mask], dtype=np.float64)
            size = ix.nbytes+value.nbytes
            with self.condition:
                while self.pending and self.pending+size > self.limit:
                    self.check(); self.condition.wait(.1)
                self.check(); self.pending += size
            self.queues[int(owner)].put((ix, value, unique, size))

    def finish(self):
        for q in self.queues: q.put(None)
        for t in self.threads: t.join()
        self.check()

    def abort(self):
        self.stopping = True
        for q in self.queues: q.put(None)
        for t in self.threads: t.join()


def _workers():
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    return max(1, min(8, available, int(os.environ.get('SLURM_CPUS_PER_TASK', available))))


def _layout(response, subsets, selected, face_filter):
    import miphys_intrinsic_psf_v93 as psf
    n = len(response.groups); sizes = np.asarray([len(g) for g in response.groups], dtype=np.int64)
    offsets = np.full((n,n), -1, dtype=np.int64); boundaries = [0]
    for a in range(n):
        cursor = boundaries[-1]
        for b in range(a+1, n):
            if selected is not None and psf.subset(a,b,subsets) != selected: continue
            if face_filter is not None and not face_filter(a,b): continue
            offsets[a,b] = cursor; cursor += int(sizes[a])*int(sizes[b])
        boundaries.append(cursor)
    return sizes, offsets, boundaries


def _cohorts(boundaries, capacity):
    result = []; first = 0
    for a in range(len(boundaries)-1):
        if boundaries[a+1]-boundaries[a] > capacity:
            raise MemoryError('One detector face exceeds the readout RAM budget; increase Run memory')
        if a > first and boundaries[a+1]-boundaries[first] > capacity:
            result.append((first,a)); first = a
    result.append((first,len(boundaries)-1))
    return result


@arrays.transaction
def pack(op, response, source, destination, progress=lambda x:None, subsets=1,
         selected=None, budget=2**30, timing_bin=None, face_filter=None, *, workers=None):
    """Compatible replacement for psf.pack, including subsets, TOF and sparse support."""
    import miphys_intrinsic_psf_v93 as psf
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    source = Path(source); started = time.perf_counter(); cpu = time.process_time()
    workers = _workers() if workers is None else max(1,int(workers))
    sizes, offsets, boundaries = _layout(response, subsets, selected, face_filter)
    n = len(sizes); max_rows = max((int(c['pairs']) for c in op.chunks), default=0)
    largest = max((int(sizes[a])*int(sizes[b])*8 for a in range(n) for b in range(a+1,n) if offsets[a,b]>=0), default=0)
    budget = int(budget)
    # Include transient pair/route arrays, producer queues, write buffers and PSF work.
    pending_limit = min(512*2**20, max(1,budget//16))
    pair_cache = min(2*2**30, max(0,budget//16))
    read_cache = min(512*2**20, max(0,budget//16))
    reserve = max_rows*128 + 5*largest + pending_limit + pair_cache + read_cache + 3*min(arrays.PACK_BYTES,budget//8)
    if reserve >= budget: raise MemoryError('Readout input and response buffers exceed the RAM budget')
    cohorts = _cohorts(boundaries, (budget-reserve)//8)
    owner_count = min(workers,max(1,n))
    order = [dict() for _ in range(n)]; items = []; before = after = 0.
    times = collections.defaultdict(float)
    stats = dict(contract=CONTRACT,mode='resident' if len(cohorts)==1 else 'ordered packed spill',
                 chunksTotal=len(op.chunks),chunksRead=0,pairsRead=0,workers=owner_count,
                 facesTotal=n,residentArrayBytes=max(boundaries[b]-boundaries[a] for a,b in cohorts)*8,
                 plannedBufferBytes=reserve,memoryBudgetBytes=budget,cohorts=len(cohorts),
                 additionOrder='manifest chunks, then original rows within each detector pair',
                 precision='float64; no changed response, pruning or quantization')
    previous_cache = arrays._CACHE_LIMIT
    arrays.configure_cache(read_cache)
    phase = 'input'
    operation = 'starting'; accumulator = None; spool = None; writers = []; input_reader = resident_reader(op.root,pair_cache)
    initial_opens, initial_bytes = input_reader.opens, input_reader.bytes_read
    def event(**fields):
        labels = dict(input='assembling pair values',output='saving face blocks',commit='finalizing')
        done = stats['chunksRead'] if phase=='input' else fields.get('facesDone',n)
        total = len(op.chunks) if phase=='input' else n
        progress(dict(stage='Detector readout · '+labels[phase],operation=operation,elapsedSec=time.perf_counter()-started,
                      chunksRead=stats['chunksRead'],inputChunksTotal=len(op.chunks),chunksDone=done,chunksTotal=total,
                      progressUnit='input chunks' if phase=='input' else 'detector faces',workers=owner_count,**fields))
    def allocate(first,last):
        return np.zeros(boundaries[last]-boundaries[first],dtype=np.float64)
    def emit(output, first, last):
        nonlocal before, after, operation, phase
        phase = 'output'
        base = boundaries[first]
        for a in range(first,last):
            for b in order[a]:
                start = offsets[a,b]-base; shape = (int(sizes[a]),int(sizes[b]))
                x = output[start:start+shape[0]*shape[1]].reshape(shape)
                operation = 'apply response'; event(facesDone=a,facesTotal=n)
                tick = time.perf_counter()
                # Identity sparse multiplication copies dense arrays unnecessarily.
                # All rows have already been validated and added into +0 float64 bins.
                s = response.model['settings']
                if s['tangentialFwhmMm']==0 and s['axialFwhmMm']==0:
                    if not np.isfinite(x).all() or np.any(x<0): raise ValueError('Invalid detector-pair count block')
                    y = np.asfortranarray(x)
                else: y = response.apply(a,b,x)
                before += float(x.sum()); after += float(y.sum())
                times['responseSeconds'] += time.perf_counter()-tick
                operation = 'write packed readout'; tick = time.perf_counter()
                file = psf.block_name(a,b)
                writer = arrays._writers().get(str(destination.absolute()))
                if writer is None:
                    writer = arrays.Writer(destination,pack_bytes=min(arrays.PACK_BYTES,max(1024,budget//8)))
                    arrays._local.writers[str(destination.absolute())] = writer
                entry = writer.save(file,y)
                # Writer hashes serialized bytes in RAM. No readback of just-written data.
                items.append(dict(faces=[a,b],file=file,shape=list(shape),bytes=entry['bytes'],sha256=entry['sha256']))
                times['outputSeconds'] += time.perf_counter()-tick
            event(facesDone=a+1,facesTotal=n)
    try:
        event(facesDone=0,facesTotal=n)
        if len(cohorts)==1:
            output = allocate(0,n)
            accumulator = OrderedAccumulator(output,0,owner_count,pending_limit)
        else:
            spool = destination/('assembly-spill-'+uuid.uuid4().hex); spool.mkdir()
            writers = [arrays.Writer(spool/str(k),pack_bytes=min(8*2**20,max(1024,budget//(16*len(cohorts))))) for k in range(len(cohorts))]
            face_cohort = np.empty(n,dtype=int)
            for k,(first,last) in enumerate(cohorts): face_cohort[first:last] = k
        for i,c in enumerate(op.chunks):
            operation = 'read pair index'; event()
            tick = time.perf_counter(); pairs, unique = input_reader.pairs(c)
            times['pairReadDecodeSeconds'] += time.perf_counter()-tick
            stats['pairsRead'] += len(pairs)
            tick = time.perf_counter(); a,b,ii,jj = response.split(pairs)
            keep = offsets[a,b]>=0
            if not keep.any():
                stats['chunksRead'] += 1; times['routingSeconds'] += time.perf_counter()-tick; continue
            all_rows = bool(keep.all())
            if not all_rows: a,b,ii,jj = a[keep],b[keep],ii[keep],jj[keep]
            for pair in np.flatnonzero(np.bincount(a*n+b,minlength=n*n)):
                aa,bb = divmod(int(pair),n); order[aa].setdefault(bb,None)
            index = offsets[a,b]+ii*sizes[b]+jj
            times['routingSeconds'] += time.perf_counter()-tick
            operation = 'read projection'; event()
            tick = time.perf_counter()
            values = arrays.load(source/('%06d.npy'%i),allow_pickle=False)
            from miphys_subset_latent_v199 import decode as decode_subset
            values = decode_subset(values,pairs,response,i,subsets,selected)
            if timing_bin is not None: values = values[:,timing_bin]
            if values.shape!=(len(pairs),) or not np.isfinite(values).all() or np.any(values<0):
                raise ValueError('Invalid latent projection')
            if not all_rows: values = values[keep]
            times['projectionReadSeconds'] += time.perf_counter()-tick
            operation = 'accumulate pairs' if len(cohorts)==1 else 'write ordered spill'
            tick = time.perf_counter()
            if accumulator is not None: accumulator.submit(index,values,a%owner_count,unique)
            else:
                for k in np.unique(face_cohort[a]):
                    mask = face_cohort[a]==k; packet = np.empty(int(mask.sum()),dtype=RECORD)
                    packet['index'] = index[mask]; packet['value'] = values[mask]
                    writers[int(k)].save('%06d.npy'%i,packet)
            times['dispatchSeconds'] += time.perf_counter()-tick
            stats['chunksRead'] += 1
        operation = 'finish accumulation'; event()
        if accumulator is not None:
            tick = time.perf_counter(); accumulator.finish()
            times['drainSeconds'] += time.perf_counter()-tick
            times['accumulationThreadSeconds'] += sum(accumulator.times); accumulator = None
            emit(output,0,n); del output
        else:
            operation = 'commit ordered spill'; event(); tick = time.perf_counter()
            for writer in writers: writer.commit(); writer.abort()
            times['spillCommitSeconds'] += time.perf_counter()-tick
            for k,(first,last) in enumerate(cohorts):
                output = allocate(first,last)
                accumulator = OrderedAccumulator(output,boundaries[first],owner_count,pending_limit)
                for name in sorted(writers[k].entries):
                    packet = arrays.load(spool/str(k)/name,allow_pickle=False)
                    # Global offsets are ordered by anchor face; this also handles empty faces.
                    a = np.searchsorted(boundaries[1:],packet['index'],side='right')
                    accumulator.submit(packet['index'],packet['value'],a%owner_count,False)
                accumulator.finish(); times['accumulationThreadSeconds'] += sum(accumulator.times); accumulator = None
                emit(output,first,last); del output
        if not math.isclose(before,after,rel_tol=2e-12,abs_tol=1e-10):
            raise ValueError('Intrinsic PSF count conservation failed')
        phase = 'commit'
        operation = 'commit packed readout'; event(facesDone=n,facesTotal=n)
        tick = time.perf_counter(); arrays.commit(); times['commitSeconds'] += time.perf_counter()-tick
        meta = dict(contract=psf.CONTRACT,model=response.model,blocks=items,inputSum=before,outputSum=after,subset=selected,subsets=subsets)
        (destination/'blocks.json').write_text(json.dumps(meta))
        stats.update(status='complete',pairFileOpens=input_reader.opens-initial_opens,pairBytesRead=input_reader.bytes_read-initial_bytes,pairCacheResidentBytes=input_reader.bytes,
                     wallSeconds=time.perf_counter()-started,cpuSeconds=time.process_time()-cpu,timings=dict(times))
        (destination/'assembly-v151.json').write_text(json.dumps(stats,indent=2))
        operation = 'complete'; event(facesDone=n,facesTotal=n)
        return meta
    except BaseException as exc:
        stats.update(status='failed',operation=operation,error=str(exc),wallSeconds=time.perf_counter()-started,timings=dict(times))
        (destination/'assembly-v151.json').write_text(json.dumps(stats,indent=2))
        raise
    finally:
        if accumulator is not None: accumulator.abort()
        input_reader.close_handles()
        arrays.configure_cache(previous_cache)
        for writer in writers: writer.abort()
        if spool is not None: arrays.remove_tree(spool)
