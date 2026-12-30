"""Read-only recovery for missing/wrong-length optional endpoint caches.

The frozen v146 numerical code and recipe identities stay unchanged. Only
runtime cache opening is adapted; index builders retain the original policy.
Regeneration uses Session.call's existing exact table._many path. Identity,
input signatures, frame checksums and scientific inputs still fail closed.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import time

CONTRACT = 'miphys-response-cache-runtime-v254'
SOURCE_SHA256 = '27d747c1899df7dfc5046ebff15dc642129b66a99dca7cdef73ca6208915ee00'
_installed = False


def install():
    global _installed
    if _installed:
        return
    import miphys_directional_response_cache_v146 as original
    if hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('Unsupported frozen response-cache implementation for v254')
    base = original.Session

    class RuntimeSession(base):
        def __init__(self, state, incident):
            if state.get('_building'):
                super().__init__(state, incident)
                return
            # Same reader state as v146; never create, repair or replace a cache.
            self.state = state
            self.incident = incident
            self.written_rays = self.disk_bytes = self.calls = 0
            self.hit_rays = self.miss_rays = self.stored_calls = 0
            self.stream = self.reader = self.saved = None
            self.start = time.perf_counter()
            self.native_seconds = self.cache_seconds = 0.
            self.limit = max(0, int(state.get('responseCacheBytes', 0)) //
                             max(1, len(state['scanner']['ids']) - 1) - 2048)
            self.directory = Path(state['folder']) / 'response-cache-v146'
            self.path = self.directory / ('crystal-%06d.bin' % incident)
            self.meta = self.path.with_suffix('.json')
            self.temp = self.path.with_suffix('.partial')
            try:
                raw = self.meta.read_bytes()
            except FileNotFoundError:
                return  # Original no-cache path, including exhausted budgets.
            if len(raw) > 65536:
                raise ValueError('Oversized directional response cache metadata: ' + str(self.meta))
            saved = json.loads(raw)
            if not isinstance(saved, dict) or saved.get('identity') != state['identity'] or saved.get('incident') != incident:
                raise ValueError('Directional response cache identity mismatch: ' + str(self.meta))
            if saved.get('contract') != 'miphys-directional-response-cache-v146' or any(
                    type(saved.get(k)) is not int or saved[k] <= 0 for k in ('bytes', 'calls')):
                raise ValueError('Invalid directional response cache metadata: ' + str(self.meta))
            try:
                reader = self.path.open('rb')
            except FileNotFoundError:
                self.bypass(saved['bytes'], None)
                return
            try:
                observed = os.fstat(reader.fileno())
                if not stat.S_ISREG(observed.st_mode):
                    raise ValueError('Directional response cache is not a regular file: ' + str(self.path))
                if observed.st_size != saved['bytes']:
                    reader.close()
                    self.bypass(saved['bytes'], observed.st_size)
                    return
            except BaseException:
                reader.close()
                raise
            # Check the opened inode, not a path that could change before open.
            self.saved = saved
            self.reader = reader
            self.disk_bytes = saved['bytes']

        def bypass(self, expected, actual):
            metrics = self.state.setdefault('_responseMetrics', {})
            metrics['unavailableCacheSessions'] = metrics.get('unavailableCacheSessions', 0) + 1
            # Bounded log volume per operator per process; detailed audit is
            # available separately without touching any scientific payload.
            seen = self.state.setdefault('_responseCacheWarnings254', set())
            if self.incident not in seen and len(seen) < 8:
                seen.add(self.incident)
                print('RESPONSE CACHE v254: regenerating exact endpoint distributions; ' +
                      json.dumps(dict(path=str(self.path), incident=self.incident,
                                      expectedBytes=expected, actualBytes=actual,
                                      pid=os.getpid()), sort_keys=True), file=sys.stderr, flush=True)
                if len(seen) == 8:
                    print('RESPONSE CACHE v254: further cache-availability messages suppressed in this worker.',
                          file=sys.stderr, flush=True)

    original.Session = RuntimeSession
    _installed = True
