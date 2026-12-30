#!/usr/bin/env python3
"""Multi-node orchestration for the unchanged Siddon chunk calculation.

One Slurm rank per node, one local process pool per rank, disjoint interleaved
chunk ranges. Only the coordinator publishes a manifest. No MPI dependency.
Completed chunks are checksum-verified on resume, in parallel on their owners.
Only small per-rank status files are polled; never scan the chunk tree to monitor.
"""
import concurrent.futures as futures
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
import numpy as np
import miphys_siddon_part1 as siddon

FILES = {'pairs.bin', 'indptr.bin', 'voxel.bin', 'length_mm.bin',
         'geometric_probability.bin', 'preview.npz'}
LEASE = None
CONTEXT = None


def read(path):
    return json.loads(Path(path).read_text())


def ranges(count, size):
    return [(i, min(i + size, count - 1)) for i in range(0, count - 1, size)]


def assignment(context, rank):
    # Interleave axial/detector positions rather than giving the expensive first
    # quarter of the triangular pair enumeration to just one node.
    return [tuple(r) for r in context['ranges'][rank::context['nodes']]]


def validate_metadata(part, expected):
    start, end = expected
    if (part.get('start'), part.get('end')) != (start, end):
        raise ValueError('Chunk range mismatch')
    pairs, entries = part.get('pairs'), part.get('entries')
    if any(type(v) is not int or v < 0 for v in (pairs, entries)):
        raise ValueError('Invalid chunk counts')
    files = part.get('files', {})
    expected_files=FILES-{'length_mm.bin'} if part.get('step1Verification',{}).get('contract')=='miphys-step1-chunk-v2' else FILES
    if set(files) != expected_files:
        raise ValueError('Incomplete chunk file inventory')
    expected_bytes = {'pairs.bin': pairs * 8, 'indptr.bin': (pairs + 1) * 8,
                      'voxel.bin': entries * 4, 'length_mm.bin': entries * 8,
                      'geometric_probability.bin': entries * 8}
    for name, meta in files.items():
        if type(meta.get('bytes')) is not int or meta['bytes'] < 0:
            raise ValueError('Invalid chunk file size')
        if name in expected_bytes and meta['bytes'] != expected_bytes[name]:
            raise ValueError('Chunk dimensions do not match file sizes')
        if not re.fullmatch('[a-f0-9]{64}', meta.get('sha256', '')):
            raise ValueError('Invalid chunk checksum')


def take_lease(context):
    """Each rank AND each writing child holds this lease until it exits.

    A new coordinator cannot reset the build while old remote writers survive.
    Delayed ranks from an earlier attempt reject the new active attempt token.
    """
    lease = (Path(context['out']) / 'cluster-workers.lock').open('a+')
    fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
    if read(Path(context['out']) / 'cluster-active.json')['run'] != context['run']:
        lease.close()
        raise RuntimeError('Stale distributed build attempt')
    return lease


def init_child(context):
    global LEASE, CONTEXT
    LEASE = take_lease(context)
    CONTEXT = context
    if siddon.sha(siddon.__file__) != context['identity']['codeSha256']:
        raise RuntimeError('Projector runtime changed during build')
    if siddon.is_v2(context['configuration']) and siddon.sha(Path(siddon.__file__).with_name('miphys_projector_v2.py')) != context['identity'].get('projectorV2CodeSha256'):
        raise RuntimeError('Projector v2 runtime changed during build')
    if context['configuration'].get('endpointPsf') is not None and siddon.sha(Path(siddon.__file__).with_name('miphys_endpoint_psf_v92.py')) != context['identity'].get('endpointCodeSha256'):
        raise RuntimeError('Detector-local response runtime changed during build')
    if siddon.sha(context['scene']) != context['sceneSha256']:
        raise RuntimeError('Scanner snapshot changed during build')
    siddon.init_worker(dict(scanner=siddon.scanner(context['scene']),
                            cfg=context['configuration'], batch=context['batch']))


def finish_chunk(bounds):
    start, end = bounds
    folder = Path(CONTEXT['out']) / 'chunks' / f'{start:06d}-{end:06d}'
    reused = (folder / 'done.json').is_file()
    if reused:
        part = read(folder / 'done.json')
        validate_metadata(part, bounds)
        for name, meta in part['files'].items():
            path = folder / name
            if path.stat().st_size != meta['bytes'] or siddon.sha(path) != meta['sha256']:
                raise ValueError(f'Corrupt completed chunk: {path}')
    else:
        if folder.exists():
            raise ValueError(f'Uncommitted final chunk directory: {folder}')
        temp = Path(str(folder) + '.partial')
        part = siddon.build_chunk((start, end, str(temp)))
        validate_metadata(part, bounds)
        # build_chunk has already fsynced and hashed every payload file.
        os.replace(temp, folder)
    return dict(part, folder=f'chunks/{folder.name}'), reused


def stop_pool(pool):
    for proc in list((getattr(pool, '_processes', None) or {}).values()):
        if proc.is_alive():
            proc.terminate()
    pool.shutdown(wait=True, cancel_futures=True)


def worker(context_path):
    context = read(context_path)
    rank = int(os.environ['SLURM_PROCID'])
    if not 0 <= rank < context['nodes']:
        raise ValueError('Invalid Slurm rank')
    if int(os.environ['SLURM_NTASKS']) != context['nodes']:
        raise ValueError('Slurm rank count does not match requested nodes')
    if int(os.environ.get('SLURM_LOCALID', '0')) != 0:
        raise ValueError('Expected exactly one Slurm rank per node')
    if hasattr(os, 'sched_getaffinity') and len(os.sched_getaffinity(0)) < context['workers']:
        raise RuntimeError('Slurm CPU binding exposes fewer cores than requested workers')
    base = Path(context_path).parent
    status_path = base / f'node-{rank}.json'
    parts = []
    reused = 0
    tasks = assignment(context, rank)
    def status(state, error=None):
        siddon.atomic(status_path, dict(run=context['run'], key=context['key'],
            rank=rank, host=socket.gethostname(), state=state, updated=time.time(),
            done=len(parts), total=len(tasks), reused=reused,
            pairs=sum(p['pairs'] for p in parts), entries=sum(p['entries'] for p in parts),
            **({'error': str(error)[:1200]} if error else {})))
    with take_lease(context), (base / f'node-{rank}.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pool = None
        try:
            def interrupted(signum, frame):
                raise KeyboardInterrupt()
            signal.signal(signal.SIGTERM, interrupted)
            status('building-or-verifying')
            pool = futures.ProcessPoolExecutor(max_workers=context['workers'],
                mp_context=mp.get_context('spawn'), initializer=init_child, initargs=(context,))
            pending = set()
            todo = iter(tasks)
            def fill():
                while len(pending) < context['workers'] * 2:
                    bounds = next(todo, None)
                    if bounds is None:
                        break
                    pending.add(pool.submit(finish_chunk, bounds))
            fill()
            while pending:
                done, pending = futures.wait(pending, timeout=5,
                    return_when=futures.FIRST_COMPLETED)
                for task in done:
                    part, was_reused = task.result()
                    parts.append(part)
                    reused += int(was_reused)
                status('building-or-verifying')
                fill()
            pool.shutdown()
            pool = None
            parts.sort(key=lambda p: p['start'])
            siddon.atomic(base / f'receipt-{rank}.json', dict(run=context['run'],
                key=context['key'], rank=rank, nodes=context['nodes'], parts=parts))
            status('complete')
        except BaseException as error:
            status('failed', error or 'Interrupted')
            raise
        finally:
            if pool is not None:
                stop_pool(pool)


def collect(context, base):
    """Require exact coverage from this attempt's successfully verified ranks.

    Receipts contain hashes computed/checked by the chunk owners. Do not reread
    terabytes serially or repeat tens of thousands of remote stats here.
    """
    parts = []
    for rank in range(context['nodes']):
        receipt = read(base / f'receipt-{rank}.json')
        if any(receipt.get(k) != value for k, value in
               [('run', context['run']), ('key', context['key']),
                ('rank', rank), ('nodes', context['nodes'])]):
            raise ValueError('Mismatched or stale node receipt')
        expected = assignment(context, rank)
        found = receipt.get('parts', [])
        if [(p.get('start'), p.get('end')) for p in found] != expected:
            raise ValueError('Missing, duplicate, or misassigned chunks')
        for part, bounds in zip(found, expected):
            validate_metadata(part, bounds)
            if part.get('folder') != f'chunks/{bounds[0]:06d}-{bounds[1]:06d}':
                raise ValueError('Invalid chunk folder')
        parts.extend(found)
    return sorted(parts, key=lambda p: p['start'])


def build(a, scanner, cfg, identity, key):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Multi-node builds require a Slurm allocation; no local fallback')
    if int(os.environ.get('SLURM_JOB_NUM_NODES', '0')) != a.nodes:
        raise RuntimeError('Allocated node count does not match requested nodes')
    if int(os.environ.get('SLURM_CPUS_PER_TASK', '0')) < a.workers:
        raise RuntimeError('Allocated CPUs per node are less than requested workers')
    import matplotlib  # fail before allocating work if preview dependency is absent
    out = a.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    fd = os.open(out / 'build.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    launcher = None
    base = None
    old_handler = signal.getsignal(signal.SIGTERM)
    try:
        with (out / 'cluster-workers.lock').open('a+') as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker = out / 'identity.json'
            if marker.exists():
                if read(marker)['key'] != key:
                    raise ValueError('Different configuration/code: use a new output folder')
            else:
                if any(p.name not in ('build.lock', 'cluster-workers.lock') for p in out.iterdir()):
                    raise ValueError('Output must be empty or a matching Siddon build')
                siddon.atomic(marker, dict(key=key, **identity))
            if not (out / 'detectors.npz').exists():
                np.savez(out / 'detectors.npz', centers_mm=scanner['centers'],
                    ids=scanner['ids'], blocks=scanner['blocks'], rings=scanner['rings'])
            (out / 'chunks').mkdir(exist_ok=True)
            all_ranges = ranges(len(scanner['centers']), a.detectors_per_chunk)
            selected = all_ranges[:a.limit_chunks] if a.limit_chunks else all_ranges
            run = uuid.uuid4().hex
            base = out / 'distributed' / run
            base.mkdir(parents=True)
            scene = base / 'scene.json'
            scene.write_bytes(a.scene.read_bytes())
            context = dict(run=run, key=key, identity=identity, configuration=cfg,
                out=str(out), scene=str(scene), sceneSha256=siddon.sha(scene),
                nodes=a.nodes, workers=a.workers, batch=a.batch_pairs, ranges=selected)
            siddon.atomic(base / 'context.json', context)
            siddon.atomic(out / 'cluster-active.json', dict(run=run, key=key))
        manifest = dict(contract='miphys-siddon-lengths-v1', status='incomplete',
            key=key, configuration=cfg, detectorCount=len(scanner['centers']),
            scannerAcceptance=scanner['rule'], units='mm', imageShapeZYX=list(reversed(a.grid)),
            matrix='L[p,v]=quadrature mean intersection length in voxel v',
            solidAngleIncluded=False, efficienciesIncluded=False, reconstructionSensitivityIncluded=False,
            geometricResponse=siddon.geometric_response_metadata(a.detector_geometry,cfg.get('endpointPsf')))
        if siddon.is_v2(cfg):manifest.update(contract='miphys-merged-angular-projector-v2',units='dimensionless',matrix='G[p,v]=sum of 16 entrance-face quadrature contributions',solidAngleIncluded=True,geometricResponse=siddon.v2_response())
        siddon.atomic(out / 'manifest.json', manifest)
        print(f'Multi-node build: {a.nodes} nodes x {a.workers} workers = '
              f'{a.nodes*a.workers} workers; disjoint interleaved chunks.', flush=True)
        command = ['srun', '--nodes='+str(a.nodes), '--ntasks='+str(a.nodes),
            '--ntasks-per-node=1', '--cpus-per-task='+str(a.workers),
            '--kill-on-bad-exit=1', '--quit-on-interrupt', '--cpu-bind=cores',
            sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(base / 'context.json')]
        def interrupted(signum, frame):
            raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM, interrupted)
        launcher = subprocess.Popen(command)
        started = time.monotonic()
        def progress(phase):
            states = []
            for rank in range(a.nodes):
                try:
                    node = read(base / f'node-{rank}.json')
                    if node['run'] == run and node['key'] == key:
                        states.append(node)
                except FileNotFoundError:
                    pass
            done, pairs, entries = (sum(s[k] for s in states) for k in ('done', 'pairs', 'entries'))
            ready = sum(s['state'] == 'complete' for s in states)
            print(f'{done}/{len(selected)} chunks saved | {pairs:,} pairs | {entries:,} {"coefficients" if siddon.is_v2(cfg) else "lengths"} | '
                  f'{time.monotonic()-started:.1f} s | {phase}; {len(states)}/{a.nodes} nodes reported; '
                  f'{ready} finished', flush=True)
        while launcher.poll() is None:
            progress('building/checking chunks')
            try:
                launcher.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        progress('workers stopped')
        if launcher.returncode:
            errors = []
            for rank in range(a.nodes):
                try:
                    item = read(base / f'node-{rank}.json')
                    if item.get('error'):
                        errors.append(f'node {rank}: {item["error"]}')
                except FileNotFoundError:
                    pass
            raise RuntimeError(f'Distributed build failed (srun {launcher.returncode}); '
                               'completed chunks retained. ' + '; '.join(errors))
        parts = collect(context, base)
        complete = len(selected) == len(all_ranges)
        progress('assembling preview and manifest')
        siddon.preview(out, cfg, parts, complete)
        manifest.update(status='complete' if complete else 'partial-benchmark', chunks=parts,
            pairs=sum(p['pairs'] for p in parts), entries=sum(p['entries'] for p in parts))
        if siddon.is_v2(cfg):siddon.finish_v2(out,scanner,cfg,manifest,a.workers,a.nodes)
        siddon.atomic(out / 'manifest.json', manifest)
        progress('complete' if complete else 'partial benchmark')
    finally:
        if launcher is not None and launcher.poll() is None:
            launcher.send_signal(signal.SIGINT)
            try:
                launcher.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # Kill the step as well as its local launcher. Never leave remote
                # writers alive merely because the coordinator was interrupted.
                subprocess.run(['scancel', '--signal=KILL', os.environ['SLURM_JOB_ID']], check=False)
                launcher.kill()
                launcher.wait()
        signal.signal(signal.SIGTERM, old_handler)
        (out / 'build.lock').unlink(missing_ok=True)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Use miphys_siddon_part1.py --nodes N inside a Slurm allocation')
    worker(sys.argv[2])
