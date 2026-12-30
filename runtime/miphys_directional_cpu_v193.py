"""Production CPU path validated by the v192 complete-subset benchmark.

Only integer routing and batch directories are retained. Geometry and all
response probabilities remain computational float64, without fast-math.
The frozen scanner/attenuation model files remain unchanged for cache reuse.
"""
import ctypes as C
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

VERSION = 'directional-cpu-v193'
DIRECTORY_BYTES = 64 * 1024**2
ROUTING_BYTES = 256 * 1024**2
TOPOLOGY_BYTES = 256 * 1024**2
ENDPOINT_BYTES = 1024**2
PLAN_ENTRY_BYTES = 1024**2
AUXILIARY_BYTES = DIRECTORY_BYTES + ROUTING_BYTES + TOPOLOGY_BYTES + ENDPOINT_BYTES
COORDINATOR_BYTES = 2 * 1024**3
SOURCE_SHA = 'b1d71898596f0e7bba20d51ec2ad57478500fb06153b10c37766087bf473250d'
PREPARED = {}
LIBRARIES = {}


def prepare(folder, stem):
    from miphys_native_runtime_v212 import prepare_spec
    names={'miphys_directional_response_v193':'cpu-response','miphys_directional_clip_v193':'clip'}
    if stem not in names:raise ValueError('Unknown directional CPU native helper')
    return prepare_spec(folder,names[stem])

def configure(lib):
    # Geometry retention was disabled in the full-subset benchmark. Keep it off.
    lib.probe_configure.argtypes = [C.c_uint64, C.c_uint64]
    lib.probe_configure.restype = C.c_int
    if lib.probe_configure(0, 0):
        raise MemoryError('Could not initialize directional CPU geometry policy')
    lib.routing_configure.argtypes = [C.c_uint64]
    lib.routing_configure.restype = None
    lib.topology_configure.argtypes = [C.c_uint64, C.c_uint64]
    lib.topology_configure.restype = None
    lib.routing_configure(ROUTING_BYTES)
    lib.topology_configure(TOPOLOGY_BYTES, PLAN_ENTRY_BYTES)
    for name in ('probe_begin_pass', 'routing_begin_pass', 'topology_begin_pass'):
        getattr(lib, name).argtypes = []
        getattr(lib, name).restype = None


def begin_pass(lib):
    lib.probe_begin_pass()
    lib.routing_begin_pass()
    lib.topology_begin_pass()


def batches(op, state, spec, original):
    context = getattr(op, '_cpu193_context', None)
    if context is None or context['ownerId'] != id(op) or context['state'] is not state:
        from miphys_directional_compact_v142 import groups
        import miphys_directional_detector_v111 as detector
        # Unknown/custom batching retains its own exact implementation.
        try:
            supported = (hashlib.sha256(inspect.getsource(groups).encode()).hexdigest() == '61884a8d17ddfeea7ac33f7148233786b3c0c75925a3a6257f7f59dfcc69e406'
                         and hashlib.sha256(inspect.getsource(original).encode()).hexdigest() == 'fb2173a14f33a4e56395680994000fab4b4c6b07bd1987e355bf926656f29393')
        except (TypeError, OSError):
            supported = False
        indexed = IndexedBatches(original, DIRECTORY_BYTES) if supported else original
        if state['use']:
            path = prepare(state['base'], 'miphys_directional_response_v193')
            if path not in LIBRARIES:
                response = C.CDLL(path)
                response.directional_lookup.argtypes = [C.c_int]*8 + [C.c_void_p]*14 + [C.c_int]
                response.directional_lookup.restype = C.c_int
                response.response_probe_configure.argtypes = [C.c_uint64]
                response.response_probe_configure.restype = None
                response.response_probe_configure(ENDPOINT_BYTES)
                LIBRARIES[path] = response
            state['table'].fn = LIBRARIES[path].directional_lookup
        if not isinstance(detector.clip_rays, NativeClip):
            # A custom clipper remains responsible for its own geometry.
            try:
                supported_clip = hashlib.sha256(inspect.getsource(detector.clip_rays).encode()).hexdigest() == SOURCE_SHA
            except (TypeError, OSError):
                supported_clip = False
            if supported_clip:
                path = prepare(state['base'], 'miphys_directional_clip_v193')
                detector.clip_rays = NativeClip(detector.clip_rays, path)
        context = dict(ownerId=id(op), state=state, indexed=indexed)
        op._cpu193_context = context
    return context['indexed'](state, spec)


RECORD = struct.Struct('<II32s32s')
ZERO = bytes(32)


def signature(np, indices, directions, entries):
    h = hashlib.sha256()
    for a, dtype in ((indices, '<u4'), (directions, '<f8'), (entries, '<f8')):
        h.update(memoryview(np.ascontiguousarray(a, dtype=dtype)).cast('B'))
    return h.digest()


def skip_known(cache, expected):
    """Same input signature and bounds checks as frozen skip_response."""
    cache.calls += 1
    if cache.reader is None or cache.calls > cache.saved['calls']:
        return False
    header = cache.reader.read(40)
    if len(header) != 40 or header[:32] != expected:
        raise ValueError('Directional response cache input checksum mismatch')
    size = struct.unpack('<Q', header[32:])[0]
    offset = cache.reader.tell()
    if size > 64*1024**2 or offset + size > cache.saved['bytes']:
        raise ValueError('Invalid directional response cache frame')
    cache.reader.seek(offset + size)
    return True


class Directory:
    def __init__(self, count, admitted_sha):
        self.data = bytearray(count * RECORD.size)
        self.valid = 0
        self.admitted_sha = admitted_sha

    def get(self, position):
        return RECORD.unpack_from(self.data, position * RECORD.size)

    def append(self, position, record):
        if position != self.valid:
            raise ValueError('Noncontiguous geometry directory')
        RECORD.pack_into(self.data, position * RECORD.size, *record)
        self.valid += 1


class IndexedBatches:
    def __init__(self, original, limit):
        self.original = original
        self.limit = max(0, int(limit))
        self.bytes = 0
        self.directories = {}
        self.state = None
        self.identity = None
        self.stats = {}
        self.source_checked = False

    def __call__(self, state, spec):
        import numpy as np
        from miphys_directional_detector_v111 import admitted, entrance_batch
        from miphys_directional_response_cache_v146 import session
        from miphys_directional_projector_v149 import skip_response

        if not self.source_checked:
            from miphys_directional_compact_v142 import groups
            expected = ((groups, '61884a8d17ddfeea7ac33f7148233786b3c0c75925a3a6257f7f59dfcc69e406'),
                        (self.original, 'fb2173a14f33a4e56395680994000fab4b4c6b07bd1987e355bf926656f29393'))
            for function, checksum in expected:
                if hashlib.sha256(inspect.getsource(function).encode()).hexdigest() != checksum:
                    raise ValueError('Unsupported frozen geometry batching implementation')
            self.source_checked = True

        self.stats = dict(generatedGroups=0, skippedGroups=0, skippedRays=0,
                          builtRecords=0, signatureChecks=0, geometrySeconds=0.,
                          prefixSeconds=0., fallbackCalls=0, retainedBytes=self.bytes)
        # This helper belongs to the immutable operator opened by this probe.
        # A different loaded state or recipe identity cannot reuse its directory.
        identity = state.get('identity')
        if state is not self.state or identity != self.identity:
            self.directories.clear()
            self.bytes = 0
            self.state, self.identity = state, identity
        if state.get('_building') or not self.limit:
            self.stats['fallbackCalls'] += 1
            yield from self.original(state, spec)
            return

        incident = int(spec['incident'])
        c, cfg = state['scanner'], state['cfg']
        js = admitted(c, cfg, incident)
        admitted_sha = hashlib.sha256(memoryview(np.ascontiguousarray(js)).cast('B')).digest()
        count = (len(js) + 31) // 32
        directory = self.directories.get(incident)
        if directory is None:
            # Fixed arrays do not overallocate. Allow 1 KiB/incident for the
            # Python entry, dictionary/key, identity and object headers.
            cost = count * RECORD.size + 1024
            if self.bytes + cost > self.limit:
                self.stats['fallbackCalls'] += 1
                yield from self.original(state, spec)
                self.stats['retainedBytes'] = self.bytes
                return
            directory = Directory(count, admitted_sha)
            if sys.getsizeof(directory.data) + 768 > cost:
                raise MemoryError('Geometry directory accounting is insufficient')
            self.directories[incident] = directory
            self.bytes += cost
        elif directory.admitted_sha != admitted_sha:
            raise ValueError('Admitted rays changed within an immutable operator')
        self.stats['retainedBytes'] = self.bytes
        self.stats['incidents'] = len(self.directories)

        ordinal = 0
        with session(state, incident):
            cache = state['table'].session if state['use'] else None
            for position, offset in enumerate(range(0, len(js), 32)):
                known = directory.get(position) if position < directory.valid else None
                if known is not None:
                    n, flags, sig_left, sig_right = known
                    if ordinal + n <= spec['rayStart']:
                        # Check that every cached prefix packet has a recorded
                        # signature before moving either reader/call position.
                        need = 0
                        if n and cache is not None and cache.reader is not None:
                            need = sum(bit for step, bit in ((1, 1), (2, 2))
                                       if cache.calls + step <= cache.saved['calls'])
                        if flags & need == need:
                            t = time.perf_counter()
                            if n and cache is not None:
                                self.stats['signatureChecks'] += int(skip_known(cache, sig_left))
                                self.stats['signatureChecks'] += int(skip_known(cache, sig_right))
                            self.stats['prefixSeconds'] += time.perf_counter() - t
                            self.stats['skippedGroups'] += 1
                            self.stats['skippedRays'] += n
                            ordinal += n
                            continue

                t = time.perf_counter()
                batches = list(entrance_batch(c, cfg, incident, js[offset:offset+32]))
                self.stats['geometrySeconds'] += time.perf_counter() - t
                self.stats['generatedGroups'] += 1
                if len(batches) > 1:
                    raise ValueError('Unsupported frozen entrance_batch contract')
                n = len(batches[0][6]) if batches else 0
                if known is not None and n != known[0]:
                    raise ValueError('Geometry batch changed within an immutable operator')
                flags, sig_left, sig_right = 0, ZERO, ZERO
                if batches:
                    a, b, d, weights, ea, eb, jj, en, ex = batch = batches[0]
                    if cache is not None and cache.reader is not None:
                        if cache.calls + 1 <= cache.saved['calls']:
                            sig_left = signature(np, np.full(n, incident, dtype='<u4'), -d, ea)
                            flags |= 1
                        if cache.calls + 2 <= cache.saved['calls']:
                            sig_right = signature(np, jj, d, eb)
                            flags |= 2
                if known is None:
                    directory.append(position, (n, flags, sig_left, sig_right))
                    self.stats['builtRecords'] += 1
                elif (known[1] & flags & 1 and known[2] != sig_left or
                      known[1] & flags & 2 and known[3] != sig_right):
                    raise ValueError('Geometry signature changed within an immutable operator')
                if not batches:
                    continue
                begin = max(0, spec['rayStart'] - ordinal)
                end = min(n, spec['rayStop'] - ordinal)
                ordinal += n
                if begin >= end:
                    if ordinal >= spec['rayStop']:
                        break
                    if state['use']:
                        skip_response(cache, np.full(n, incident, dtype='<u4'), -d, ea)
                        skip_response(cache, jj, d, eb)
                    continue
                if state['use']:
                    left = state['table'].many(np.full(n, incident, dtype='<u4'), -d, ea)
                    right = state['table'].many(jj, d, eb)
                else:
                    ptr = np.arange(n+1, dtype='<u8')
                    left = ptr, np.full(n, incident, dtype='<u4'), np.ones(n)
                    right = ptr, jj.astype('<u4'), np.ones(n)
                yield batch, left, right, begin, end
                if ordinal >= spec['rayStop']:
                    break


class NativeClip:
    def __init__(self,original,library,verify_calls=8):
        if hashlib.sha256(inspect.getsource(original).encode()).hexdigest()!=SOURCE_SHA:
            raise ValueError('Unsupported frozen clip_rays implementation')
        import numpy as np
        self.np=np;self.original=original;self.lib=C.CDLL(str(library))
        self.fn=self.lib.clip_rays_f64
        self.fn.argtypes=[C.c_int64,C.c_int64]+[C.c_void_p]*5+[C.c_double]+[C.c_void_p]*3
        self.fn.restype=None
        self.verify_remaining=verify_calls;self.reset_stats()

    def reset_stats(self):
        self.stats=dict(calls=0,nativeCalls=0,fallbackCalls=0,rays=0,planeTests=0,
            nativeSeconds=0.,wrapperSeconds=0.,verificationSeconds=0.,verifiedCalls=0,
            peakArrayBytes=0,retainedRayGeometryBytes=0)

    def __call__(self,a,b,low,high,normals,radius):
        np=self.np;t=time.perf_counter();self.stats['calls']+=1
        arrays=(a,b,low,high,normals)
        supported=(all(isinstance(x,np.ndarray) and x.dtype==np.float64 for x in arrays)
            and a.ndim==2 and a.shape[1]==3 and b.shape==a.shape and len(a)<=512
            and low.shape==(3,) and high.shape==(3,) and normals.ndim==2 and normals.shape[1]==3
            and len(normals)<=4096 and
            ((isinstance(radius,(float,np.floating)) and np.asarray(radius).dtype.itemsize<=8)
             or (isinstance(radius,(int,np.integer)) and abs(int(radius))<=2**53))
            and math.isfinite(float(radius)) and abs(float(radius))<=1e100)
        if supported:supported=all(mode in ('ignore','warn') for mode in np.geterr().values())
        # The bound prevents overflow in intermediate differences/products.
        # Divisions may still reach +/-infinity exactly as in the NumPy path.
        if supported:supported=all(bool(np.all(np.abs(x)<=1e100)) for x in arrays)
        if not supported:
            self.stats['fallbackCalls']+=1
            result=self.original(a,b,low,high,normals,radius)
            self.stats['wrapperSeconds']+=time.perf_counter()-t
            return result
        aa,bb,lo,hi,nn=(np.ascontiguousarray(x) for x in arrays)
        en=np.empty(len(a),dtype=np.float64);ex=np.empty(len(a),dtype=np.float64)
        valid=np.empty(len(a),dtype=np.bool_)
        n=time.perf_counter()
        self.fn(len(a),len(normals),aa.ctypes.data,bb.ctypes.data,lo.ctypes.data,hi.ctypes.data,
            nn.ctypes.data,float(radius),en.ctypes.data,ex.ctypes.data,valid.ctypes.data)
        self.stats['nativeSeconds']+=time.perf_counter()-n
        self.stats['nativeCalls']+=1;self.stats['rays']+=len(a)
        self.stats['planeTests']+=len(a)*(3+len(normals))
        self.stats['peakArrayBytes']=max(self.stats['peakArrayBytes'],sum(x.nbytes for x in (aa,bb,lo,hi,nn,en,ex,valid)))
        if self.verify_remaining:
            v=time.perf_counter();expected=self.original(a,b,low,high,normals,radius)
            if any(x.dtype!=y.dtype or x.shape!=y.shape or x.tobytes()!=y.tobytes() for x,y in zip((en,ex,valid),expected)):
                raise AssertionError('Native clip_rays differs from frozen NumPy outputs')
            self.stats['verificationSeconds']+=time.perf_counter()-v
            self.stats['verifiedCalls']+=1;self.verify_remaining-=1
        self.stats['wrapperSeconds']+=time.perf_counter()-t
        return en,ex,valid

