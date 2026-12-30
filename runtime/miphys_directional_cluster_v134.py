"""Partition the directional cache build across Slurm nodes without changing H.

The caller owns build.lock. Ranks never resolve an operator or publish its
manifest. Complete, checksummed detector partitions survive interrupted builds.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import concurrent.futures as cf
from collections import deque
import fcntl
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid
import miphys_native_bootstrap_v215 as native_runtime
native_runtime.restore()
import numpy as np

FIELDS = ('rays', 'entries', 'bytes', 'detectors', 'reused', 'responseBytes', 'responseHits', 'responseMisses', 'responseStored',
          'transportPhase', 'transportWritten', 'transportMergeRead', 'transportLive', 'transportFinal', 'transportCpuNs')
TRANSPORT_PHASES = {1: 'calculating', 2: 'merging', 3: 'saving', 4: 'verifying', 5: 'complete'}
PROGRESS307 = {}
LEASE = None
COUNTERS = None
INDICES = None


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        with temp.open('w') as f:
            json.dump(value, f, allow_nan=False, separators=(',', ':'))
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def failure_status(path, value):
    try:atomic(path,value)
    except OSError as error:
        print('Directional failure: '+value['error']+'; status write failed: '+str(error),file=sys.stderr,flush=True)


def encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError('Object arrays are not valid directional build inputs')
        return {'array_v134': True, 'dtype': value.dtype.str,
                'shape': list(value.shape), 'values': value.tolist()}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError('Unsupported directional state value: ' + type(value).__name__)


def decode(value):
    if value.get('array_v134') is True:
        dtype = np.dtype(value['dtype'])
        if dtype.hasobject:
            raise ValueError('Object arrays are not valid directional build inputs')
        return np.asarray(value['values'], dtype=dtype).reshape(value['shape'])
    return value


def assignment(tasks, nodes, rank):
    return tasks[rank::nodes]


def workers_per_node(request, count):
    if not count:return 0
    allocated=max(1,int(request['workers']))
    memory=int(request.get('memoryGbPerNode',128))*2**30
    per_worker=int(request.get('directionalWorkerBytes',2*2**30))
    capacity=int(memory*.70)//max(1,per_worker)
    if capacity<1:raise ValueError('Insufficient node memory for one directional response worker; increase memory per node')
    return min(allocated,count,capacity)


def progress_part(number, **values):
    if COUNTERS is None:
        return
    offset = INDICES[number] * len(FIELDS)
    with COUNTERS.get_lock():
        for i, name in enumerate(FIELDS):
            if name in values:
                COUNTERS[offset + i] = int(values[name])


def snapshot(counters):
    with counters.get_lock():
        values = list(counters[:])
    result = {name: sum(values[i::len(FIELDS)]) for i, name in enumerate(FIELDS)}
    phases = values[FIELDS.index('transportPhase')::len(FIELDS)]
    result['transportPhases'] = {name: phases.count(code) for code, name in TRANSPORT_PHASES.items()}
    return result


def acquire_context(attempt):
    global LEASE
    attempt = Path(attempt)
    context = read(attempt / 'context.json')
    cache = Path(context['folder'])
    LEASE = (cache / 'writers.lock').open('a+b')
    fcntl.flock(LEASE, fcntl.LOCK_SH | fcntl.LOCK_NB)
    if read(cache / 'build-active.json').get('attempt') != attempt.name:
        raise RuntimeError('Stale directional build attempt')
    if context.get('requestPath') and digest(context['requestPath']) != context['requestSha256']:
        raise RuntimeError('Directional request changed during preparation')
    if digest(attempt / 'state.json') != context['stateSha256']:
        raise RuntimeError('Directional build inputs changed')
    code = Path(__file__).resolve().parent
    if any(digest(code / name) != checksum for name, checksum in context['runtime'].items()):
        raise RuntimeError('Directional build runtime changed')
    return context


def initialize_worker(attempt, counters, indices, node_storage=None):
    global COUNTERS, INDICES
    context = acquire_context(attempt)
    COUNTERS, INDICES = counters, {int(n): i for i, n in enumerate(indices)}
    state = json.loads((Path(attempt) / 'state.json').read_text(), object_hook=decode)
    directional = builder_module(state.get('buildPhase'))
    directional.init_build(state)
    directional.STATE['_progress'] = progress_part
    if state.get('buildPhase') == 'transport-v288' and node_storage is not None:
        directional.STATE['_nodeStorage307'] = node_storage
        directional.STATE['_storageGrant307'] = context['storageGrant307']


def builder_module(phase):
    if phase == 'transport-v288':
        import miphys_transport_v288 as module
    elif phase == 'compact-index':
        import miphys_directional_compact_v142 as module
    elif phase == 'patient-attenuation':
        import miphys_directional_attenuation_v141 as module
    else:
        import miphys_directional_detector_v111 as module
    return module


def rank_main(attempt, local=False):
    attempt = Path(attempt).resolve()
    context = acquire_context(attempt)
    nodes = context['nodes']
    rank = 0 if local else int(os.environ['SLURM_PROCID'])
    if not 0 <= rank < nodes or (not local and int(os.environ['SLURM_NTASKS']) != nodes):
        raise RuntimeError('Directional Slurm rank allocation mismatch')
    status = attempt / f'rank-{rank}.json'
    with (attempt / f'rank-{rank}.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = assignment(context['tasks'], nodes, rank)
        workers = workers_per_node(context['request'], len(tasks))
        report = dict(attempt=attempt.name, rank=rank, host=socket.gethostname(),
                      state='running', workers=workers, assigned=len(tasks), done=0)
        atomic(status, {**report, 'updatedAt': time.time()})
        ctx = mp.get_context('spawn')
        counters = ctx.Array('q', len(tasks) * len(FIELDS))
        node_storage = ctx.Array('q', 5)
        def observe():
            result = snapshot(counters)
            if context.get('buildPhase') == 'transport-v288':
                # Never wait on the allowance lock just to publish a heartbeat.
                credit, granted, charged, refills, wait_ns = node_storage.get_obj()[:]
                result['storage307'] = dict(grantedBytes=granted, chargedBytes=charged,
                    refills=refills, globalLockWaitSeconds=wait_ns / 1e9)
            return result
        results = []
        try:
            if workers:
                directional = builder_module(context.get('buildPhase'))
                with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                        initializer=initialize_worker,
                        initargs=(str(attempt), counters, [t[0] for t in tasks], node_storage)) as pool:
                    pending = {pool.submit(directional.build_chunk, task): task for task in tasks}
                    try:
                        while pending:
                            ready, _ = cf.wait(pending, timeout=2, return_when=cf.FIRST_COMPLETED)
                            for future in ready:
                                task = pending.pop(future)
                                result = future.result()
                                if result.get('partition') != list(task):
                                    raise RuntimeError('Directional partition receipt mismatch')
                                results.append((task[0], result))
                            report.update(done=len(results), **observe(), updatedAt=time.time())
                            atomic(status, report)
                            if local:
                                publish_progress(attempt, [report])
                    except BaseException as exc:
                        # Publish before pool shutdown can wait for other workers.
                        failure_status(status, {**report, 'state': 'failed', 'error': str(exc),
                                        'updatedAt': time.time()})
                        raise
            results.sort(key=lambda x: x[0])
            atomic(attempt / f'result-{rank}.json', results)
            report.update(state='complete', done=len(results), **observe(),
                          resultSha256=digest(attempt / f'result-{rank}.json'), updatedAt=time.time())
            atomic(status, report)
            if local:
                publish_progress(attempt, [report])
        except BaseException as exc:
            failure_status(status, {**report, 'state': 'failed', 'error': str(exc), 'updatedAt': time.time()})
            raise
        finally:
            global LEASE
            if LEASE:
                LEASE.close()
                LEASE = None


def publish_progress(attempt, reports):
    context = read(Path(attempt) / 'context.json')
    done = sum(r.get('done', 0) for r in reports)
    p = dict(stage=context.get('stage','Preparing directional entrance-ray projector'), storageFormat=context.get('storageFormat','directional-factorized-f64-v140'),
             partsDone=done, partsTotal=len(context['tasks']), chunksDone=done,
             chunksTotal=len(context['tasks']), nodes=context['nodes'],
             nodesReported=len(reports), nodesDone=sum(r['state'] == 'complete' for r in reports),
             actualWorkers=sum(r.get('workers', 0) for r in reports),
             workerPlan=dict(workersPerNode=workers_per_node(context['request'],max(1,len(context['tasks'])//context['nodes'])),estimatedBytesPerWorker=context['request'].get('directionalWorkerBytes'),limitReason='allocated CPUs, task count and 70% node-memory budget'),
             responseCacheBudgetBytes=context.get('responseCacheBudgetBytes',0),
             workersRequestedPerNode=context['request']['workers'],
             partsReused=sum(r.get('reused', 0) for r in reports),
             raysDone=sum(r.get('rays', 0) for r in reports),
             responseCacheBytes=sum(r.get('responseBytes',0) for r in reports),
             responseCacheHits=sum(r.get('responseHits',0) for r in reports),responseCacheMisses=sum(r.get('responseMisses',0) for r in reports),responseCacheStored=sum(r.get('responseStored',0) for r in reports),
             coefficientEntries=sum(r.get('entries', 0) for r in reports),
             coefficientBytes=sum(r.get('bytes', 0) for r in reports),
             detectorsDone=sum(r.get('detectors', 0) for r in reports),
             detectorsTotal=sum(t[2] - t[1] for t in context['tasks']),
             materialAngular=context['materialAngular'], pathTiming=context['pathTiming'],
             elapsedSec=max(0, time.time() - context['startedAt']),
             ranks=reports, updatedAt=time.time())
    if context.get('buildPhase') == 'patient-attenuation':
        p.update(raysTotal=context['raysTotal'],scannerCacheReused=True,cacheScope='patient attenuation only')
    elif context.get('buildPhase') == 'compact-index' and context.get('materialAngular'):
        p.update(cacheScope='scanner, grid and material angular law; independent of attenuation',progressUnit='angular quadrature samples')
    elif context.get('scannerReusable'):
        p.update(cacheScope='scanner and image grid; independent of patient attenuation')
    if context.get('buildPhase') == 'transport-v288':
        transport_progress307(attempt, context, reports, p)
    atomic(Path(context['folder']) / 'build-progress.json', p)
    if context.get('progressRoot'):
        public = {k: v for k, v in p.items() if k != 'ranks'} if context.get('buildPhase') == 'transport-v288' else p
        target = Path(context['progressRoot']) / 'progress.json'
        atomic(target, public)
        if context.get('buildPhase') == 'transport-v288':
            # The website prefers this journal when present; don't let a stale
            # earlier stage hide the live transport progress.json.
            from miphys_progress_v150 import publish
            publish(target, public)
    return p


def transport_progress307(attempt, context, reports, p):
    now = time.time()
    sums = lambda key: sum(r.get(key, 0) for r in reports)
    phases = {phase: sum(r.get('transportPhases', {}).get(phase, 0) for r in reports)
              for phase in TRANSPORT_PHASES.values()}
    current = (p['raysDone'], sums('transportWritten'), sums('transportMergeRead'), p['partsDone'])
    state = PROGRESS307.setdefault(str(attempt), dict(history=deque(), mark=current,
        changedAt=context['startedAt'], lastLog=0))
    if current != state['mark']:
        state.update(mark=current, changedAt=now)
    history = state['history']
    history.append((now, *current[:3], sums('transportCpuNs') / 1e9))
    while len(history) > 2 and history[1][0] < now - 30:
        history.popleft()
    span = now - history[0][0]
    rates = [max(0., (history[-1][i] - history[0][i]) / span) if span >= 1 else None for i in range(1, 5)]
    storage = lambda key: sum(r.get('storage307', {}).get(key, 0) for r in reports)
    missing = context['nodes'] - len(reports)
    ages = [max(0., now - r.get('updatedAt', context['startedAt'])) for r in reports if r.get('state') != 'complete']
    p['unit'] = 'completed partitions'
    p['progressUnit'] = 'completed partitions'
    p['transport307'] = dict(contract='miphys-transport-progress-v307', phases=phases,
        contributions=p['raysDone'], writtenBytes=current[1], mergeReadBytes=current[2],
        liveDataBytes=sums('transportLive'), completedDataBytes=sums('transportFinal'),
        contributionsPerSecond=rates[0], writeBytesPerSecond=rates[1], mergeReadBytesPerSecond=rates[2],
        workerCpuCores=rates[3], rateWindowSeconds=span, workerCpuSeconds=sums('transportCpuNs') / 1e9,
        lastWorkAt=state['changedAt'], noWorkChangeSeconds=max(0., now-state['changedAt']),
        staleRanks=sum(age > 30 for age in ages), missingRanks=missing, oldestRankAgeSeconds=max(ages, default=0),
        storageReservedBytes=storage('grantedBytes'), storageChargedBytes=storage('chargedBytes'),
        storageRefills=storage('refills'), storageLockWaitSeconds=storage('globalLockWaitSeconds'),
        storageBudgetBytes=context.get('storageBudget307'), storageGrantBytes=context.get('storageGrant307'),
        storagePolicy='Cumulative write reservations; includes merge scratch and unused node allowances. Not live disk usage.',
        cpuScope='Sampled worker process CPU seconds per wall second; excludes coordinator and worker initialization.',
        effects=context.get('transportEffects307', {}))
    # One useful local OR distributed log update per five seconds, plus completion.
    if now - state['lastLog'] >= 5 or p['partsDone'] == p['partsTotal']:
        state['lastLog'] = now
        cpu = 'warming up' if rates[3] is None else f'{rates[3]:.1f} cores'
        print(f"Transport: {p['partsDone']}/{p['partsTotal']} partitions; "
              f"{phases['calculating']} calculating, {phases['merging']} merging, "
              f"{phases['saving']} saving, {phases['verifying']} verifying; "
              f"{current[0]:,} voxel contributions; {current[1]/2**30:.3f} GiB written; "
              f"{current[2]/2**30:.3f} GiB merge input; worker CPU {cpu}; "
              f"no work change {max(0.,now-state['changedAt']):.0f}s; "
              f"{p['nodesReported']}/{context['nodes']} nodes", flush=True)


def terminate(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def build(state, tasks, request):
    """Return ordered partition receipts only after every assigned rank succeeds."""
    folder = Path(state['folder'])
    nodes = int(request.get('nodes', 1))
    if nodes < 1 or int(request['workers']) < 1:
        raise ValueError('Invalid directional builder resources')
    if nodes > 1:
        if not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_JOB_NUM_NODES', '0')) != nodes:
            raise RuntimeError('Distributed directional preparation requires the requested Slurm allocation')
        if int(os.environ.get('SLURM_CPUS_PER_TASK', '0')) < int(request['workers']):
            raise RuntimeError('Insufficient CPUs allocated per directional node')
    # Exclude old ranks that outlived their coordinator before changing attempts.
    with (folder / 'writers.lock').open('a+b') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from miphys_directional_storage_v140 import preflight
        patient = state.get('buildPhase') == 'patient-attenuation'
        compact = state.get('buildPhase') == 'compact-index'
        detectors = state['detectorCount'] if patient else len(state['scanner']['ids'])
        storage = preflight(folder, tasks, detectors, request,
                            extra_entries=(4*len(tasks) if state.get('scannerReusable') and not compact else 0)+(3*detectors if state.get('responseCacheBytes') else 0))
        storage['format'] = ('directional-regenerated-angular-f64-v143' if state.get('angular') else 'directional-regenerated-f64-v142') if compact else ('patient-transmission-f64-v141' if patient else ('directional-scanner-f64-v141' if state.get('scannerReusable') else 'directional-factorized-f64-v140'))
        response_bytes=int(state.get('responseCacheBytes',0))
        if response_bytes>storage['cacheByteBudget']*.80:raise OSError('Configured directional response cache exceeds storage headroom; lower Directional response cache GiB or free scratch space')
        storage.update(responseCacheBudgetBytes=response_bytes,coefficientCacheBudgetBytes=storage['cacheByteBudget']-response_bytes)
        if state.get('buildPhase') == 'transport-v288':
            from miphys_directional_storage_v140 import NODE_GRANT_BYTES
            storage.update(format='miphys-incident-transport-v290' if state.get('incidentOnlyV290') else 'miphys-conditional-transport-v288',
                accountingVersion=307, budgetSemantics='Conservative cumulative write reservations; includes merge scratch, reused outputs and unused node allowances; not current disk occupancy.',
                nodeGrantBytes=min(NODE_GRANT_BYTES, max(1, storage['coefficientCacheBudgetBytes'] // (nodes * 4))))
        state = dict(state, _storageBudget=storage['cacheByteBudget']-response_bytes)
        (folder/'storage-budget.bin').write_bytes(bytes(8))
        atomic(folder/'storage-plan.json', storage)
        attempt = folder / ('build-attempt-' + uuid.uuid4().hex)
        attempt.mkdir()
        (attempt / 'state.json').write_text(json.dumps(state, default=encode, allow_nan=False,
                                                      separators=(',', ':')))
        request_path = Path.cwd() / 'request.json'
        code = Path(__file__).resolve().parent
        # Progress polling reads this small file frequently. Keep the large frozen
        # response/source payload out of it; workers load scientific state once.
        # Spawned workers load the model independently. Reserve 30% node memory;
        # allow generous JSON/Python expansion plus bounded response buffers.
        worker_bytes=max(1024**3,(attempt/'state.json').stat().st_size*12+384*1024**2)
        resources = dict(workers=int(request['workers']),
                         memoryGbPerNode=request.get('memoryGbPerNode',128),directionalWorkerBytes=worker_bytes)
        context = dict(folder=str(folder), nodes=nodes, tasks=tasks, request=resources,
                       buildPhase=state.get('buildPhase','scanner'),scannerReusable=state.get('scannerReusable',False),
                       stage=('Preparing material-angular index and bounded response cache' if state.get('angular') else 'Preparing directional pair index and bounded response cache') if compact else ('Preparing directional patient attenuation' if patient else ('Preparing directional scanner cache' if state.get('scannerReusable') else 'Preparing directional entrance-ray projector')),
                       storageFormat=storage['format'],raysTotal=state.get('raysTotal'),responseCacheBudgetBytes=response_bytes,
                       materialAngular=bool(state['angular']), pathTiming=bool(state['timing']),
                       startedAt=time.time(), stateSha256=digest(attempt / 'state.json'),
                       requestPath=str(request_path) if request_path.exists() else None,
                       requestSha256=digest(request_path) if request_path.exists() else None,
                       progressRoot=str(Path.cwd()) if request_path.exists() else None,
                       runtime={name: digest(code / name) for name in
                                ('miphys_directional_cluster_v134.py', 'miphys_directional_detector_v111.py',
                                 'miphys_directional_packed_v140.py', 'miphys_directional_storage_v140.py',
                                 'miphys_directional_attenuation_v141.py','miphys_directional_compact_v142.py','miphys_directional_angular_v143.py',
                                 'miphys_directional_native_v146.py','miphys_directional_native_v146.cpp','miphys_directional_response_cache_v146.py')})
        if state.get('buildPhase')=='transport-v288':
            # Keep small budgets usable across nodes instead of granting the
            # entire budget to whichever rank happens to write first.
            context.update(storageBudget307=state['_storageBudget'], storageGrant307=storage['nodeGrantBytes'],
                transportEffects307=dict(attenuation=bool(state.get('attenuation')),
                    angular=bool(state.get('angular')), tof=bool(state.get('timing'))))
            context['stage']='Preparing merged conditional transport (attenuation/angular/TOF)'
            context['storageFormat']='miphys-conditional-transport-v288'
            context['runtime']['miphys_transport_v288.py']=digest(code/'miphys_transport_v288.py')
            if state.get('incidentOnlyV290'):
                effects = '/'.join(k for k, v in context['transportEffects307'].items() if v)
                context['stage']='Preparing incident transport ('+effects+'; #12 applied after projection)'
                context['storageFormat']='miphys-incident-transport-v290'
        atomic(attempt / 'context.json', context)
        atomic(folder / 'build-active.json', {'attempt': attempt.name})
    publish_progress(attempt, [])
    print(f"{context['stage']} ({context['storageFormat']}): {nodes} node(s), "
          f'up to {workers_per_node(resources, len(tasks))} workers/node, {len(tasks)} parts', flush=True)
    if nodes == 1:
        rank_main(attempt, local=True)
    else:
        command = native_runtime.rank_command(Path(__file__).resolve(), ['--rank', str(attempt)], nodes, request['workers'])
        process = subprocess.Popen(command, start_new_session=True, env=native_runtime.child_environment())
        try:
            while True:
                reports = []
                for rank in range(nodes):
                    path = attempt / f'rank-{rank}.json'
                    if not path.exists():
                        continue
                    r = read(path)
                    if (r.get('attempt'), r.get('rank')) != (attempt.name, rank):
                        raise RuntimeError('Invalid directional rank receipt')
                    if r.get('state') == 'failed':
                        raise RuntimeError(f"Directional node {rank} failed: {r.get('error')}")
                    reports.append(r)
                p = publish_progress(attempt, reports)
                if context.get('buildPhase') != 'transport-v288':
                    print(f"Directional cache: {p['partsDone']}/{p['partsTotal']} parts; "
                          f"{p['nodesReported']}/{nodes} nodes; {p['raysDone']} rays; response cache {p['responseCacheBytes']/2**30:.3f} GiB / {p['responseCacheBudgetBytes']/2**30:.0f} GiB; "
                          f"{p['coefficientBytes']/2**30:.3f} GiB packed data", flush=True)
                rc = process.poll()
                if rc is not None:
                    if rc:
                        raise RuntimeError(f'Distributed directional preparation exited with status {rc}')
                    break
                time.sleep(2)
        finally:
            terminate(process)
    # A successful Slurm exit is necessary but not sufficient to publish a cache.
    results, reports = [], []
    for rank in range(nodes):
        r = read(attempt / f'rank-{rank}.json')
        expected = assignment(tasks, nodes, rank)
        if (r.get('attempt'), r.get('rank'), r.get('state'), r.get('done'), r.get('assigned')) != (
                attempt.name, rank, 'complete', len(expected), len(expected)):
            raise RuntimeError('Incomplete directional rank receipt')
        path = attempt / f'result-{rank}.json'
        if digest(path) != r.get('resultSha256'):
            raise RuntimeError('Directional rank result checksum mismatch')
        received = read(path)
        if [int(n) for n, _ in received] != sorted(int(t[0]) for t in expected):
            raise RuntimeError('Directional rank partition coverage mismatch')
        by_number = {int(t[0]): list(t) for t in expected}
        for n, receipt in received:
            if receipt.get('partition') != by_number[n] or read(folder / f'part-{n:06d}' / 'complete.json') != receipt:
                raise RuntimeError('Directional partition receipt changed before publication')
        results.extend(received)
        reports.append(r)
    results.sort(key=lambda x: x[0])
    if [int(n) for n, _ in results] != [int(t[0]) for t in tasks]:
        raise RuntimeError('Incomplete directional partition coverage')
    p = publish_progress(attempt, reports)
    atomic(folder / 'build-distribution.json', dict(nodes=nodes, ranks=reports,
           partsTotal=len(tasks), partsReused=p['partsReused'], elapsedSec=p['elapsedSec'],
           attempt=attempt.name, coefficientsUnchanged=True))
    return [receipt for _, receipt in results]


if __name__ == '__main__':
    if native_runtime.launch_check(): raise SystemExit(0)
    if len(sys.argv) != 3 or sys.argv[1] != '--rank':
        raise SystemExit('Expected --rank ATTEMPT_DIRECTORY')
    rank_main(sys.argv[2])
