#!/usr/bin/env python3
"""Distributed matched MLEM. Persistent native workers; one rank per node.

Disjoint detector-pair chunks, full saved sensitivity, one global image update
per iteration. Files exchanged between nodes contain images, never geometry.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import json
import multiprocessing as mp
from multiprocessing.connection import wait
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
import run_cached_web as native
from miphys_acquisition_cluster_v1 import read, digest, assignment
from cached_corrections import model, has_blur, blur, transpose, expand, reduce


def save_array(path, array):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.save(stream, array, allow_pickle=False)
    temp.replace(path)


def rank_main(attempt):
    attempt = Path(attempt).resolve()
    context = read(attempt/'context.json')
    root = Path(context['root'])
    rank = int(os.environ['SLURM_PROCID'])
    nodes = context['nodes']
    if not 0 <= rank < nodes or int(os.environ['SLURM_NTASKS']) != nodes:
        raise RuntimeError('Slurm reconstruction rank allocation mismatch')
    import fcntl
    lock = (attempt/f'rank-{rank}.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = attempt/f'rank-{rank}.json'
    processes, connections = [], []
    try:
        if digest(root/'request.json') != context['requestSha256']:
            raise RuntimeError('Reconstruction request changed')
        native.init(root)
        indices = assignment(len(native.OP.chunks), nodes, rank)
        workers = min(context['workersPerNode'], len(indices))
        shape = tuple(context['workShape'])
        ctx = mp.get_context('spawn')
        buffer = ctx.RawArray('d', int(np.prod(shape)))
        image = np.frombuffer(buffer, dtype=np.float64).reshape(shape)
        gate = ctx.BoundedSemaphore(min(8, max(1, workers)))
        counts = ctx.Array('q', workers)
        groups = [indices[k::workers] for k in range(workers)]
        budget = context['retainedBytesPerNode']//max(1, workers)
        report = dict(attempt=attempt.name, rank=rank, host=socket.gethostname(),
                      workers=workers, assigned=len(indices), done=0, iteration=0, state='ready')
        native.atomic(status, {**report, 'updatedAt': time.time()})
        for k, group in enumerate(groups):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=native.positive_worker,
                args=(str(root), k, group, buffer, shape, gate, counts, child, budget))
            process.start()
            child.close()
            processes.append(process)
            connections.append(parent)
        for step, task in enumerate(context['steps'],1):
            iteration = step
            is_sensitivity = task.get('sensitivity',False)
            output_shape = (context['subsets'],)+shape if is_sensitivity else shape
            command = attempt/f'iteration-{iteration}.json'
            while not command.exists():
                if (attempt/'abort.json').exists():
                    raise RuntimeError('Coordinator aborted reconstruction')
                time.sleep(0.2)
            msg = read(command)
            path = attempt/f'image-{iteration}.npy'
            if msg.get('iteration') != iteration or (not is_sensitivity and digest(path) != msg['imageSha256']):
                raise RuntimeError('Invalid iteration image')
            if not is_sensitivity:
                incoming = np.load(path, allow_pickle=False)
                if incoming.shape != shape or not np.all(np.isfinite(incoming)) or np.any(incoming < 0):
                    raise RuntimeError('Invalid global reconstruction image')
                image[:] = incoming
                del incoming
            with counts.get_lock():
                for k in range(workers): counts[k] = 0
            pending = set(connections)
            partials, totals = {}, {}
            report.update(iteration=iteration, done=0, state='running')
            native.atomic(status, {**report, 'updatedAt': time.time()})
            for conn in connections: conn.send(task)
            while pending:
                for conn in wait(pending, timeout=2):
                    message = conn.recv()
                    if message[0] != 'done': raise RuntimeError(message[1])
                    partials[connections.index(conn)] = message[1]
                    for key, value in message[2].items(): totals[key] = totals.get(key, 0)+value
                    pending.remove(conn)
                for conn, process in zip(connections, processes):
                    if conn in pending and process.exitcode is not None and not conn.poll():
                        raise RuntimeError('Reconstruction worker exited without a result')
                with counts.get_lock(): report['done'] = sum(counts[:])
                native.atomic(status, {**report, 'updatedAt': time.time()})
                if (attempt/'abort.json').exists(): raise RuntimeError('Coordinator aborted reconstruction')
            result = np.zeros(output_shape)
            for k in range(workers): result += partials.pop(k)
            if report['done'] != len(indices) or not np.all(np.isfinite(result)) or np.any(result < 0):
                raise RuntimeError('Invalid or incomplete reconstruction partial')
            path = attempt/f'correction-{iteration}-{rank}.npy'
            save_array(path, result)
            native.atomic(status, {**report, 'state':'complete', 'partialSha256':digest(path),
                                   'stats':totals, 'updatedAt':time.time()})
        for conn in connections: conn.send(None)
    except BaseException as exc:
        native.atomic(status, dict(attempt=attempt.name, rank=rank, state='failed', error=str(exc)))
        raise
    finally:
        for process in processes:
            process.join(timeout=1)
            if process.is_alive(): process.terminate(); process.join(timeout=2)
        for conn in connections: conn.close()


class SharedSubsetSensitivity:
    """Immutable H_subset.T(1), owned by the projector, never by a result.

    Object/counts/iterations/resources are deliberately absent from the key.
    Resolved multiplicative physics is included; additive background is not H.
    """
    def __init__(self, op, request, correction, full):
        import hashlib
        import fcntl
        self.full=full
        self.lock=None
        self.report={'contract':'projector-subset-sensitivity-v65','status':'not-required'}
        self.value=None
        if request.get('subsets',1)==1:return
        from miphys_subset_store_v1 import (sensitivity_runtime,physical_sensitivity,
            compatible_sensitivity_runtime,LEGACY_SUBSET_RUNTIMES,load_sensitivity_array)
        runtime=sensitivity_runtime('standard',correction,op)
        legacy_names=['miphys_reconstruction_cluster_v1.py','run_cached_web.py',
            'miphys_cached_projector.py','miphys_streaming_v61.py',
            'miphys_positron_range_v69.py','miphys_range_library_v1.py','cached_corrections.py','cached_effects.py','cached_attenuation.py']
        from miphys_positron_range_v69 import identity as range_identity
        from miphys_gaussian_noncollinearity_v82 import identity as gaussian_identity
        if correction.get('gaussian') or correction.get('detectorPsf'):legacy_names.append('miphys_gaussian_noncollinearity_v82.py')
        if correction.get('detectorPsf'):legacy_names.append('miphys_detector_psf_v90.py')
        descriptor=dict(contract=self.report['contract'],manifestSha256=digest(op.root/'manifest.json'),
            assignment='interleaved-global-pair-rows-v1',subsets=request['subsets'],
            response=op.response,coefficientScale=op.coefficient_scale,
            selection=dict(start=op.start,stop=op.stop,factor=op.factor,shape=list(op.shape)),
            operator=dict(detectorPsf=correction.get('detectorPsf'),gain=correction['gain'],shapes=correction['shapes'],blur=correction['blur'],positronRange=range_identity(correction.get('range')),nonCollinearityGaussian=gaussian_identity(correction.get('gaussian'))),
            detectorsSha256=digest(op.root/'detectors.npz') if correction['shapes'] else None,
            runtime=runtime)
        legacy_descriptor=descriptor
        descriptor={**descriptor,'operator':physical_sensitivity(descriptor['operator'])}
        token=hashlib.sha256(json.dumps(descriptor,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        base=op.root/'subset-sensitivity-v65';base.mkdir(exist_ok=True)
        self.folder=base/token;self.folder.mkdir(exist_ok=True)
        self.descriptor=descriptor
        self.report.update(key=token,path=str(self.folder),status='building',reason='No complete compatible sensitivity for this operator, selection and subset partition')
        self.lock=open(base/(token+'.lock'),'a+b')
        try:
            fcntl.flock(self.lock,fcntl.LOCK_EX)
            meta=self.folder/'complete.json'
            if meta.exists():
                m=read(meta)
                if m.get('descriptor')!=descriptor:raise ValueError('Shared subset sensitivity identity mismatch')
                path=self.folder/'sensitivity.npy'
                self.value=load_sensitivity_array(path,meta,(descriptor['subsets'],)+tuple(full.shape))
                if self.value is None:raise ValueError('Committed subset sensitivity array is missing')
                self.validate(self.value)
                self.report.update(status='reused',reason='Matching saved OSEM subset maps')
                self.close()
            elif compatible_sensitivity_runtime(runtime):
                for version in LEGACY_SUBSET_RUNTIMES:
                    old={**legacy_descriptor,'runtime':{name:version[name] for name in legacy_names}}
                    old_token=hashlib.sha256(json.dumps(old,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
                    older=base/old_token
                    if not older.is_dir():continue
                    with (base/(old_token+'.lock')).open('a+b') as old_lock:
                        fcntl.flock(old_lock,fcntl.LOCK_EX)
                        old_meta=older/'complete.json'
                        if not old_meta.is_file():continue
                        if read(old_meta).get('descriptor')!=old:raise ValueError('Legacy subset sensitivity identity mismatch')
                        value=load_sensitivity_array(older/'sensitivity.npy',old_meta,(descriptor['subsets'],)+tuple(full.shape))
                        if value is None:raise ValueError('Committed legacy subset sensitivity array is missing')
                    self.validate(value);self.value=value;self.publish(value)
                    self.report.update(status='reused',reason='Verified compatible runtime',source=str(older))
                    break
        except BaseException:
            self.close();raise

    def validate(self, value):
        shape=(self.descriptor['subsets'],)+tuple(self.full.shape)
        if value.shape!=shape or not np.all(np.isfinite(value)) or np.any(value<0):
            raise ValueError('Invalid shared subset sensitivity array')
        if any(not np.any(a>0) for a in value):raise ValueError('Empty shared sensitivity subset')
        if not np.allclose(value.sum(axis=0),self.full,rtol=1e-10,atol=1e-12):
            raise ValueError('Shared subset sensitivities do not match full sensitivity')

    def publish(self,value):
        if self.lock is None:return
        self.validate(value)
        # Completion is atomic and last; readers never accept partial arrays.
        path=self.folder/'sensitivity.npy'
        save_array(path,value)
        native.atomic(self.folder/'complete.json',dict(descriptor=self.descriptor,sha256=digest(path)))
        self.report.update(status='built',reason='Calculated missing OSEM subset maps')
        self.close()

    def close(self):
        if self.lock is not None:
            import fcntl
            fcntl.flock(self.lock,fcntl.LOCK_UN);self.lock.close();self.lock=None


def reconstruct(root, request, op, sensitivity, workers):
    # Publish independent preparation before any reconstructed image is updated.
    root=Path(root)
    native.atomic(root/'progress.json',dict(stage='checking reusable subset sensitivity (waiting if another job is preparing it)',updatedAt=time.time()))
    cache=SharedSubsetSensitivity(op,request,model(request,op),sensitivity)
    try:
        native.atomic(root/'subset-sensitivity-cache.json',cache.report)
        return _reconstruct(root,request,op,sensitivity,workers,cache)
    finally:
        cache.close()


def _reconstruct(root, request, op, sensitivity, workers, cache):
    root = Path(root).resolve()
    nodes = request['nodes']
    if nodes>1 and (not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_JOB_NUM_NODES','0')) != nodes):
        raise RuntimeError('Multi-node reconstruction requires the requested Slurm allocation')
    if nodes>1 and int(os.environ.get('SLURM_CPUS_PER_TASK','0')) < workers:
        raise RuntimeError('Insufficient CPUs allocated per node')
    correction_model = model(request, op)
    use_blur = has_blur(correction_model)
    shape = (op.nz, op.ny, op.nx) if use_blur else op.shape
    subsets=request.get('subsets',1)
    steps=([{'sensitivity':True}] if subsets>1 else [])+[dict(cycle=cycle,subset=subset) for cycle in range(1,request['iterations']+1) for subset in range(subsets)]
    from miphys_subset_store_v1 import identity,load_checkpoint,save_checkpoint
    token=identity(request)
    checkpoint=load_checkpoint(root,token)
    completed=checkpoint['completed'] if checkpoint else 0
    if not 0<=completed<=len(steps):raise ValueError('Invalid checkpoint step')
    result=checkpoint['image'] if checkpoint else np.where(sensitivity>0,1.,0.)
    subset_sensitivities=checkpoint.get('sensitivity') if checkpoint else None
    if result.shape!=sensitivity.shape:raise ValueError('Checkpoint image grid mismatch')
    if completed and subsets>1 and (subset_sensitivities is None or subset_sensitivities.shape!=(subsets,)+sensitivity.shape):raise ValueError('Checkpoint subset sensitivity mismatch')
    records=checkpoint['records'] if checkpoint else []
    if subsets>1:
        if completed and subset_sensitivities is not None:
            cache.publish(subset_sensitivities)
        elif cache.value is not None:
            subset_sensitivities=cache.value
            completed=1  # Preparation step only; image remains its initial value.
            records=[dict(iteration=0,subset=1,stage='sensitivity-cache-hit',elapsedSeconds=0)]
            save_checkpoint(root,token,completed,result,subset_sensitivities,records)
            print('Reusing verified projector-owned OSEM subset sensitivity; no sensitivity projection pass',flush=True)
        native.atomic(root/'subset-sensitivity-cache.json',cache.report)
        if subset_sensitivities is not None:
            cache.validate(subset_sensitivities)
            native.atomic(root/'osem-subsets.json',dict(contract='interleaved-global-pair-rows-v1',subsets=subsets,
                assignment='(cumulative pair count of earlier chunks + pair row) modulo subsets',
                zeroCountPairsIncluded=True,fullSensitivitySumChecked=True))
    steps=steps[completed:]
    if checkpoint:
        if subsets>1 and not np.allclose(subset_sensitivities.sum(axis=0),sensitivity,rtol=1e-10,atol=1e-12):raise ValueError('Checkpoint sensitivity no longer matches full sensitivity')
        native.atomic(root/'reconstruction-io.json',dict(mode='distributed-exact-positive-rows-v1',geometryLayout='projector-subset-layout-v62',fullSensitivity=True,subsetSensitivityCache=cache.report,nodes=nodes,subsets=subsets,iterations=records))
        save_array(root/'reconstruction.npy',result)
        print(f'Resuming after {completed} committed preparation/update steps; {len(steps)} remaining',flush=True)
    if not steps:return result
    attempt = root/('reconstruction-attempt-'+uuid.uuid4().hex)
    attempt.mkdir()
    native.atomic(attempt/'context.json', dict(root=str(root), nodes=nodes,
        workersPerNode=workers, workShape=list(shape), iterations=request['iterations'],subsets=subsets,steps=steps,
        retainedBytesPerNode=0,
        requestSha256=digest(root/'request.json')))
    env=native_runtime.child_environment()
    if nodes==1:env.update(SLURM_PROCID='0',SLURM_NTASKS='1')
    command = native_runtime.rank_command(Path(__file__).resolve(), ['--rank', str(attempt)], nodes, request['workers'], distributed=nodes>1, env=env)
    process = subprocess.Popen(command, start_new_session=True,env=env)
    try:
        for iteration,task in enumerate(steps,1):
            is_sensitivity=task.get('sensitivity',False)
            output_shape=(subsets,)+tuple(shape) if is_sensitivity else shape
            started = time.monotonic()
            path = attempt/f'image-{iteration}.npy'
            if not is_sensitivity:save_array(path, blur(expand(result,op),op,correction_model) if use_blur else result)
            native.atomic(attempt/f'iteration-{iteration}.json',dict(iteration=iteration,imageSha256=None if is_sensitivity else digest(path)))
            while True:
                reports = []
                for rank in range(nodes):
                    path = attempt/f'rank-{rank}.json'
                    if not path.exists(): continue
                    r = read(path)
                    if r.get('attempt') != attempt.name or r.get('rank') != rank:
                        raise RuntimeError('Invalid reconstruction rank receipt')
                    if r['state']=='failed': raise RuntimeError(f"Reconstruction node {rank}: {r.get('error')}")
                    reports.append(r)
                current = [r for r in reports if r['iteration']==iteration]
                done = sum(r['done'] for r in current)
                progress = dict(stage='building OSEM subset sensitivity' if is_sensitivity else 'preparing/reusing projector layout and first update' if task.get('cycle')==1 and task.get('subset')==0 else 'distributed OSEM' if subsets>1 else 'distributed MLEM (nonzero pairs)',iteration=task.get('cycle',0),subset=0 if is_sensitivity else task['subset']+1,subsets=subsets,
                    iterations=request['iterations'],nodes=nodes,nodesReported=len(reports),
                    nodesDone=sum(r['state']=='complete' for r in current),
                    workerPlan=read(root/'execution-resources.json') if (root/'execution-resources.json').exists() else None,
                    workersRequestedPerNode=request['workers'],actualWorkers=sum(r['workers'] for r in reports),
                    chunksDone=done,chunksTotal=len(op.chunks),elapsedIterationSec=time.monotonic()-started,updatedAt=time.time())
                native.atomic(root/'progress.json',{**progress,'sensitivityCache':cache.report})
                print(f"{progress['stage']} cycle {task.get('cycle',0)} subset {task.get('subset',0)+1}/{subsets}: {done}/{len(op.chunks)} chunks; {progress['nodesDone']}/{nodes} nodes complete",flush=True)
                if len(current)==nodes and all(r['state']=='complete' for r in current): break
                if process.poll() is not None:
                    # Read once more after a clean final exit to avoid a receipt-write race.
                    if process.returncode != 0: raise RuntimeError(f'Reconstruction Slurm step failed: {process.returncode}')
                    final = [read(attempt/f'rank-{rank}.json') for rank in range(nodes)]
                    if not all(r.get('iteration')==iteration and r.get('state')=='complete' for r in final):
                        raise RuntimeError('Reconstruction ranks exited before completing the iteration')
                    continue
                time.sleep(2)
            native.atomic(root/'progress.json',{**progress,'stage':'reducing subset sensitivity' if is_sensitivity else 'reducing reconstruction update','updatedAt':time.time()})
            correction = np.zeros(output_shape)
            totals = {}
            for rank, r in enumerate(sorted(current,key=lambda r:r['rank'])):
                if r['done'] != len(assignment(len(op.chunks),nodes,rank)) or r['assigned'] != r['done']:
                    raise RuntimeError('Incomplete reconstruction chunk coverage')
                path = attempt/f'correction-{iteration}-{rank}.npy'
                if digest(path) != r['partialSha256']: raise RuntimeError('Reconstruction partial checksum mismatch')
                a = np.load(path,allow_pickle=False)
                if a.shape != output_shape or not np.all(np.isfinite(a)) or np.any(a<0):
                    raise RuntimeError('Invalid reconstruction correction')
                correction += a
                for key,value in r['stats'].items(): totals[key]=totals.get(key,0)+value
            if is_sensitivity:
                subset_sensitivities=np.stack([reduce(transpose(a,op,correction_model),op) if use_blur else a for a in correction])
                if not np.allclose(subset_sensitivities.sum(axis=0),sensitivity,rtol=1e-10,atol=1e-12):
                    raise RuntimeError('Subset sensitivities do not sum to full sensitivity')
                if any(not np.any(a>0) for a in subset_sensitivities):raise RuntimeError('An OSEM subset has no sensitivity; reduce subset count')
                cache.publish(subset_sensitivities)
                native.atomic(root/'subset-sensitivity-cache.json',cache.report)
                native.atomic(root/'osem-subsets.json',dict(contract='interleaved-global-pair-rows-v1',subsets=subsets,
                    assignment='(cumulative pair count of earlier chunks + pair row) modulo subsets',
                    zeroCountPairsIncluded=True,fullSensitivitySumChecked=True))
            else:
                if use_blur: correction=reduce(transpose(correction,op,correction_model),op)
                denominator=subset_sensitivities[task['subset']] if subsets>1 else sensitivity
                # A subset with no sensitivity leaves that voxel unchanged.
                result *= np.divide(correction,denominator,out=np.ones_like(denominator),where=denominator>0)
                if not np.all(np.isfinite(result)): raise RuntimeError('Nonfinite reconstruction image')
                save_array(root/'reconstruction.npy',result)
            records.append(dict(iteration=task.get('cycle',0),subset=task.get('subset',0)+1,
                stage='sensitivity' if is_sensitivity else 'update',elapsedSeconds=time.monotonic()-started,**totals))
            save_checkpoint(root,token,completed+iteration,result,subset_sensitivities,records)
            native.atomic(root/'reconstruction-io.json',dict(mode='distributed-exact-positive-rows-v1',
                fullSensitivity=True,subsetSensitivityCache=cache.report,nodes=nodes,subsets=subsets,iterations=records))
            # The receipt barrier guarantees that no rank still needs these images.
            if not is_sensitivity:(attempt/f'image-{iteration}.npy').unlink()
            for rank in range(nodes): (attempt/f'correction-{iteration}-{rank}.npy').unlink()
        if process.wait(timeout=60) != 0: raise RuntimeError('Reconstruction rank shutdown failed')
        native.atomic(root/'reconstruction-distribution.json',dict(nodes=nodes,
            workersRequestedPerNode=request['workers'],ranks=current,iterations=request['iterations'],subsets=subsets))
        return result
    except BaseException:
        native.atomic(attempt/'abort.json',{'abort':True})
        raise
    finally:
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(process.pid,signal.SIGKILL);process.wait()


if __name__=='__main__':
    if native_runtime.launch_check(): raise SystemExit(0)
    if len(sys.argv)!=3 or sys.argv[1]!='--rank': raise SystemExit('Expected --rank ATTEMPT_DIRECTORY')
    rank_main(sys.argv[2])
