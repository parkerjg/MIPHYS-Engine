#!/usr/bin/env python3
"""Distribute the existing cached forward operator, one Slurm rank per node.

Ranks own disjoint chunks. Only image-sized sensitivity partials are reduced.
Projection files are private to an attempt until every rank has succeeded.
No MPI dependency, no changes to coefficients or count scaling.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import concurrent.futures as cf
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
import miphys_array_store_v150 as arrays
import run_cached_web as native

LEASE = None


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assignment(total, nodes, rank):
    return list(range(rank, total, nodes))


def initialize(root, gate, counts, attempt, output_queue=None, output_failed=None):
    global LEASE
    root, attempt = Path(root), Path(attempt)
    LEASE = (root/'acquisition-workers.lock').open('a+')
    fcntl.flock(LEASE, fcntl.LOCK_SH | fcntl.LOCK_NB)
    context = read(attempt/'context.json')
    if read(root/'acquisition-active.json')['attempt'] != attempt.name:
        raise RuntimeError('Stale acquisition attempt')
    if digest(root/'request.json') != context['requestSha256']:
        raise RuntimeError('Acquisition request changed during execution')
    native.init(root, gate, counts, output_queue, output_failed)
    native.PROJECTION_ROOT = attempt/'projection'
    if context.get('mode') in ('attenuation_sensitivity','operator_sensitivity'):
        native.OP = native.CachedProjector(context['cache'],response=context['response'])


def rank_main(attempt):
    attempt = Path(attempt).resolve()
    context = read(attempt/'context.json')
    root = Path(context['root'])
    rank = int(os.environ['SLURM_PROCID'])
    nodes = context['nodes']
    if not 0 <= rank < nodes or int(os.environ['SLURM_NTASKS']) != nodes:
        raise RuntimeError('Slurm rank allocation mismatch')
    status = attempt/f'rank-{rank}.json'
    lock = (attempt/f'rank-{rank}.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        initialize(root, None, None, attempt)
        op = native.OP
        indices = assignment(len(op.chunks), nodes, rank)
        workers = min(context['workersPerNode'], len(indices))
        report = dict(attempt=attempt.name, rank=rank, host=socket.gethostname(),
                      workers=workers, assigned=len(indices), done=0, state='running')
        native.atomic(status, report)
        result = np.zeros(op.shape)
        if workers:
            ctx = mp.get_context('spawn')
            gate = ctx.BoundedSemaphore(min(8, workers))
            counts = ctx.Array('q', workers)
            groups = [indices[k::workers] for k in range(workers)]
            with arrays.Collector(ctx,shard=f'rank-{rank}') as collector, cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                    initializer=initialize, initargs=(str(root), gate, counts, str(attempt),collector.queue,collector.failed)) as pool:
                # Fixed reduction order gives reproducible results for a fixed allocation.
                pending = [pool.submit(native.worker, (context.get('mode','forward'), k, group))
                           for k, group in enumerate(groups)]
                for future_index in range(len(pending)):
                    future=pending[future_index]
                    while True:
                        try:
                            collector.check()
                            result += future.result(timeout=5)
                            pending[future_index]=None
                            del future
                            break
                        except cf.TimeoutError:
                            if future.done():
                                native.atomic(status, {**report, 'state': 'failed',
                                                       'error': 'Chunk worker timed out'})
                                raise
                            with counts.get_lock(): report['done'] = sum(counts[:])
                            native.atomic(status, {**report, 'updatedAt': time.time()})
                        except BaseException as exc:
                            # Report before executor shutdown can wait on other workers.
                            # The coordinator then terminates the entire Slurm step.
                            native.atomic(status, {**report, 'state': 'failed', 'error': str(exc)})
                            raise
                with counts.get_lock(): report['done'] = sum(counts[:])
                collector.commit(expected_workers=workers)
        if context.get('mode','forward') in ('forward','effects_forward','intrinsic_forward'):
            index=attempt/'projection'/f'arrays-rank-{rank}.json'
            if not workers:
                arrays._atomic(index,dict(contract=arrays.CONTRACT,arrays={}))
            report['projectionIndexSha256']=digest(index)
        if report['done'] != len(indices):
            raise RuntimeError('Incomplete chunk coverage on node')
        if not np.all(np.isfinite(result)) or np.any(result < 0):
            raise RuntimeError('Invalid sensitivity partial')
        import resource
        usage=resource.getrusage(resource.RUSAGE_CHILDREN)
        report.update(workerCpuSeconds=usage.ru_utime+usage.ru_stime,largestWorkerPeakRssKiB=usage.ru_maxrss)
        partial = attempt/f'sensitivity-{rank}.npy'
        np.save(partial, result)
        native.atomic(status, {**report, 'state': 'complete',
                              'partialSha256': digest(partial), 'updatedAt': time.time()})
    except BaseException as exc:
        native.atomic(status, dict(attempt=attempt.name, rank=rank, state='failed', error=str(exc)))
        raise


def forward(root, request, op, workers, mode='forward'):
    root = Path(root).resolve()
    nodes = request['nodes']
    if not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_JOB_NUM_NODES', '0')) != nodes:
        raise RuntimeError('Multi-node acquisition requires the requested Slurm allocation')
    if int(os.environ.get('SLURM_CPUS_PER_TASK', '0')) < workers:
        raise RuntimeError('Insufficient CPUs allocated per node')
    lease = (root/'acquisition-workers.lock').open('a+')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempt = root/('acquisition-attempt-'+uuid.uuid4().hex)
    attempt.mkdir()
    (attempt/'projection').mkdir()
    native.atomic(attempt/'context.json', dict(root=str(root), nodes=nodes,
        workersPerNode=workers, mode=mode,cache=str(op.root),response=op.response,requestSha256=digest(root/'request.json')))
    native.atomic(root/'acquisition-active.json', {'attempt': attempt.name})
    fcntl.flock(lease, fcntl.LOCK_UN)
    lease.close()
    command = native_runtime.rank_command(Path(__file__).resolve(), ['--rank', str(attempt)], nodes, request['workers'])
    intrinsic_progress=read(root/'intrinsic-command.json').get('progress',{}) if mode.startswith('intrinsic_') else {}
    started = time.monotonic()
    process = subprocess.Popen(command, start_new_session=True, env=native_runtime.child_environment())
    reports = []
    try:
        while True:
            reports = []
            for rank in range(nodes):
                path = attempt/f'rank-{rank}.json'
                if not path.exists(): continue
                report = read(path)
                if report.get('attempt') != attempt.name or report.get('rank') != rank:
                    raise RuntimeError('Invalid acquisition rank receipt')
                if report.get('state') == 'failed':
                    raise RuntimeError(f"Acquisition node {rank} failed: {report.get('error')}")
                reports.append(report)
            progress = dict(stage='preparing reusable rays and TOF timing weights' if mode=='recipe_prebuild' else mode.replace('_',' ') if mode.startswith('intrinsic_') else 'building full operator sensitivity' if mode=='operator_sensitivity' else 'distributed attenuation sensitivity' if mode=='attenuation_sensitivity' else 'preparing/reusing per-ray attenuation and projecting' if getattr(op,'attenuation_v66',None) else 'distributed forward projection and sensitivity', iteration=0,
                nodes=nodes, nodesReported=len(reports),
                workerPlan=read(root/'execution-resources.json') if (root/'execution-resources.json').exists() else None,
                nodesDone=sum(r['state']=='complete' for r in reports),
                workersRequestedPerNode=request['workers'],
                actualWorkers=sum(r.get('workers', 0) for r in reports),
                chunksDone=sum(r.get('done', 0) for r in reports), chunksTotal=len(op.chunks),
                elapsedSec=time.monotonic()-started, updatedAt=time.time())
            progress.update(intrinsic_progress)
            native.atomic(root/'progress.json', progress)
            print(f"Acquisition: {progress['chunksDone']}/{len(op.chunks)} chunks; "
                  f"{len(reports)}/{nodes} nodes reported; {progress['actualWorkers']} workers", flush=True)
            code = process.poll()
            if code is not None:
                if code != 0: raise RuntimeError(f'Distributed acquisition exited with status {code}')
                break
            time.sleep(5)
        # Re-read final receipts after srun exits; the last poll may precede writes.
        native.atomic(root/'progress.json', {**progress, 'stage':'reducing '+mode.replace('intrinsic_','').replace('_',' ') if mode.startswith('intrinsic_') else 'reducing sensitivity'})
        result = np.zeros(op.shape)
        allocation = []
        for rank in range(nodes):
            report = read(attempt/f'rank-{rank}.json')
            expected = len(assignment(len(op.chunks), nodes, rank))
            if (report.get('attempt'), report.get('rank'), report.get('state'),
                report.get('done'), report.get('assigned')) != (attempt.name, rank, 'complete', expected, expected):
                raise RuntimeError('Missing or incomplete acquisition rank receipt')
            partial = attempt/f'sensitivity-{rank}.npy'
            if digest(partial) != report.get('partialSha256'):
                raise RuntimeError('Sensitivity partial checksum mismatch')
            a = np.load(partial, allow_pickle=False)
            if a.shape != op.shape or not np.all(np.isfinite(a)) or np.any(a < 0):
                raise RuntimeError('Invalid sensitivity partial shape or values')
            result += a
            allocation.append(report)
        # Publish only after all workers exit and all receipts verify.
        if mode in ('forward','effects_forward','intrinsic_forward'):
            for rank,report in enumerate(allocation):
                if digest(attempt/'projection'/f'arrays-rank-{rank}.json')!=report['projectionIndexSha256']:
                    raise ValueError('Packed projection index checksum mismatch')
            arrays.merge_shards(attempt/'projection',[f'rank-{r}' for r in range(nodes)],
                                [f'{i:06d}.npy' for i in range(len(op.chunks))])
            target=root/('intrinsic-latent' if mode=='intrinsic_forward' else 'primary' if mode=='effects_forward' else 'projection')
            if target.exists():target.rename(attempt/'previous-projection')
            (attempt/'projection').rename(target)
            arrays.invalidate(target)
            if mode=='intrinsic_forward' and (attempt/'previous-projection').exists():
                import shutil
                arrays.remove_tree(attempt/'previous-projection')
        native.atomic(root/('acquisition-distribution.json' if mode=='forward' else 'intrinsic-distribution.json' if mode.startswith('intrinsic_') else 'attenuation-distribution.json'), dict(nodes=nodes,
            workersRequestedPerNode=request['workers'], ranks=allocation,
            chunksTotal=len(op.chunks), elapsedSec=time.monotonic()-started))
        return result
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == '__main__':
    if native_runtime.launch_check(): raise SystemExit(0)
    if len(sys.argv) != 3 or sys.argv[1] != '--rank':
        raise SystemExit('Expected --rank ATTEMPT_DIRECTORY')
    rank_main(sys.argv[2])
