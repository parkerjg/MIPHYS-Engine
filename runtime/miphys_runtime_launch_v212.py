#!/usr/bin/env python3
"""Fresh-process native runtime selection and allocation-wide load preflight.

The same CLI supports website jobs and small diagnostics on future providers.
Only --diagnose writes its own private diagnostic cache. No remote submission.
"""
import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid
import miphys_native_runtime_v212 as R


def changed_fields(expected, observed, prefix=''):
    if isinstance(expected, dict) and isinstance(observed, dict):
        return [field for key in sorted(set(expected) | set(observed))
                for field in changed_fields(expected.get(key), observed.get(key), (prefix+'.' if prefix else '')+key)]
    return [] if expected == observed else [prefix]


def spawn_check_worker(connection, libraries):
    try:
        connection.send(dict(status='PASS', context=R.new_context(), loadCheck=R.load_check(libraries)))
    except Exception as error:
        connection.send(dict(status='FAILED', error=str(error)))
    finally:
        connection.close()


def spawn_check(document):
    # Match the scientific worker start method, including that worker's fresh
    # scientific-Python probe. A passing coordinator alone is insufficient.
    ctx = mp.get_context('spawn'); reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=spawn_check_worker, args=(writer, document['libraries']))
    process.start(); writer.close()
    try:
        if not reader.poll(60): raise RuntimeError('Spawned native runtime preflight timed out')
        try: result = reader.recv()
        except EOFError:
            process.join(10)
            raise RuntimeError('Spawned native runtime worker exited before reporting (exit status '
                               + str(process.exitcode) + '). See the captured worker traceback.') from None
        process.join(10)
        if process.exitcode != 0 or result.get('status') != 'PASS':
            raise RuntimeError('Spawned native runtime preflight failed: ' + result.get('error', str(process.exitcode)))
        fields = changed_fields(document['context'], result['context'], 'context')
        fields += changed_fields(document['loadCheck'], result['loadCheck'], 'loadCheck')
        if fields: raise RuntimeError('Spawned native runtime differs: ' + ', '.join(fields))
        return dict(status='PASS', fingerprint=result['context']['fingerprint'], loadCheck=result['loadCheck'])
    finally:
        reader.close()
        if process.is_alive(): process.kill(); process.join(10)


def required(request):
    if request.get('mergedProjectorV286'):return []
    if request.get('responsePreparationV285'):return ['response','pair-response285']
    if request.get('kind') not in ('acquisition', 'reconstruction'):
        return []
    # Match the scientific resolver without importing NumPy before exec.
    # Angular descriptors live in the saved acquisition, not every recon request.
    source = request
    if request.get('kind') == 'reconstruction' and request.get('acquisition'):
        source = json.loads((Path(request['acquisition']) / 'request.json').read_text())
    names = []
    # Saved directional acquisitions retain their model even for #12-off controls.
    if request.get('empiricalDetectorModel') or source.get('empiricalDetectorModel'):
        names.extend(('response', 'projector', 'cpu-response', 'clip'))
    if request.get('cpuProjectorVersion') in (253,257):
        names.extend(('recipe257' if request['cpuProjectorVersion']==257 else 'recipe253', 'recipe-encode253'))
    model = source.get('nonCollinearityModel') or {}
    if model.get('contract') == 'miphys-material-acollinearity-v75':
        names.append('angular')
    return names


def rank_check(manifest, output, nodes, attempt):
    rank = int(os.environ.get('SLURM_PROCID', '0'))
    report = dict(contract=R.CONTRACT, attempt=attempt, rank=rank, host=socket.gethostname(), status='FAILED',
                  entryPoint=str(Path(sys.argv[0]).resolve()), afterImports=R.bootstrap.environment_observation())
    try:
        if not 0 <= rank < nodes or (nodes > 1 and int(os.environ.get('SLURM_NTASKS', '0')) != nodes):
            raise RuntimeError('Native preflight Slurm rank allocation mismatch')
        doc = json.loads(Path(manifest).read_text())
        actual = R.new_context()
        if doc.get('contract') != R.CONTRACT or actual != doc['context']:
            fields = changed_fields(doc['context'], actual, 'context')
            report['differingFields'] = fields
            raise RuntimeError('Compute-node compiler/Python/runtime differs from the coordinator: ' + ', '.join(fields) + '. Use a consistent module profile and node type.')
        check = R.load_check(doc['libraries'])
        if check != doc['loadCheck']:
            raise RuntimeError('Compute-node loaded libraries differ from the frozen native runtime.')
        report['beforeSpawn'] = R.bootstrap.environment_observation()
        report['spawnLauncher'] = os.environ.get(R.bootstrap.SPAWN_KEY, 'default-python')
        spawned = spawn_check(doc)
        report.update(status='PASS', fingerprint=actual['fingerprint'], loadCheck=check, spawnedWorker=spawned)
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        R.atomic(Path(output) / ('rank-%d.json' % rank), report)
    return report


def select_environment(cache, names, original):
    failures = []
    compiler = R.compiler_info(original)
    for env in R.candidate_environments(original, compiler):
        try:
            env = R.bootstrap.configure_spawn(env, cache)
            document = R.preflight(cache, names, env=env)
            preload = env.get('LD_PRELOAD', '') != original.get('LD_PRELOAD', '')
            path = env.get('LD_LIBRARY_PATH', '') != original.get('LD_LIBRARY_PATH', '')
            if preload:
                R.verify_compiler_runtimes(document['context']['identity']['compiler'], document['loadCheck'])
            strategy = 'compiler-runtime-preload' if preload else 'compiler-library-path' if path else 'current-environment'
            return env, document, dict(strategy=strategy, compilerRuntimePathAdjusted=path,
                                       compilerRuntimePreloaded=preload, priorFailures=failures,
                                       spawnLauncher=env.get(R.bootstrap.SPAWN_KEY, 'default-python'))
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            failures.append(str(error))
    raise RuntimeError('No compatible native environment found. Set a matching compiler/Python module profile.\n' + '\n'.join(failures))


def launch(root, cache, nodes, names, *, diagnose=False):
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    attempt = uuid.uuid4().hex
    status = dict(contract=R.CONTRACT, runtimeRevision=R.REVISION, status='CHECKING', attempt=attempt,
                  profile=os.environ.get('MIPHYS_RUNTIME_PROFILE', 'current-environment'),
                  nodes=nodes, startedAt=time.time(), diagnostic=diagnose)
    report_path = root / 'native-runtime-v212.json'
    manifest_path = root / 'native-runtime-manifest-v212.json'
    with (root / 'native-runtime-v212.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Refuse any diagnostic/relaunch that overlaps active scientific workers.
        run_lock = (root / 'run.lock').open('a+b')
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            R.atomic(report_path, status)
            env, document, selection = select_environment(cache, names, dict(os.environ))
            status['environmentSelection'] = selection
            print('NATIVE RUNTIME: strategy=' + selection['strategy'], flush=True)
            if manifest_path.exists():
                if json.loads(manifest_path.read_text()) != document:
                    raise RuntimeError('Frozen native runtime changed; do not resume this run with another environment. Submit a new reconstruction.')
            else: R.atomic(manifest_path, document)
            env['MIPHYS_NATIVE_MANIFEST_V212'] = str(manifest_path)
            # This path is deliberately absent from ENV_KEYS: it is provenance,
            # not an ABI property, and differs between otherwise compatible runs.
            folder = root / 'native-preflight-v212' / attempt; folder.mkdir(parents=True)
            env = R.bootstrap.child_environment(env)
            entry = ('miphys_directional_cluster_v134.py' if 'response' in names else
                     'miphys_noncollinearity_v75.py' if 'angular' in names else 'run_cached_web.py')
            command = R.bootstrap.rank_command(Path(__file__).with_name(entry),
                       ['--native-launch-check-v217', str(manifest_path), str(folder), str(nodes), attempt],
                       nodes, 1, distributed=nodes>1, exclusive=False, cpu_bind=False, env=env)
            if nodes > 1:
                if not env.get('SLURM_JOB_ID') or int(env.get('SLURM_JOB_NUM_NODES', '0')) != nodes:
                    raise RuntimeError('Native preflight requires the requested Slurm allocation')
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
            ranks = []
            for rank in range(nodes):
                path = folder / ('rank-%d.json' % rank)
                if path.exists(): ranks.append(json.loads(path.read_text()))
            status['ranks'] = ranks
            if result.returncode or len(ranks) != nodes or any(r.get('status') != 'PASS' or r.get('attempt') != attempt for r in ranks):
                errors = '\n'.join(r.get('error', '') for r in ranks if r.get('status') != 'PASS')
                raise RuntimeError('Allocation native preflight failed before scientific workers started.\n' + errors + '\n' + (result.stderr + result.stdout)[-4000:])
            status.update(status='PASS', fingerprint=document['context']['fingerprint'],
                          libraries=document['libraries'], loadCheck=document['loadCheck'],
                          environmentSelection=selection, completedAt=time.time())
            R.atomic(report_path, status)
            print('NATIVE RUNTIME: PASS; %d/%d nodes; %s' % (len(ranks), nodes, status['fingerprint']), flush=True)
        except Exception as error:
            status.update(status='FAILED', error=str(error), completedAt=time.time())
            R.atomic(report_path, status)
            if not diagnose: R.atomic(root / 'progress.json', dict(stage='Native runtime compatibility failed', error=str(error)))
            raise
        finally:
            run_lock.close()
    if not diagnose:
        os.chdir(root)
        command = R.bootstrap.python_command(['-u', str(Path(__file__).with_name('run_cached_web.py'))], env)
        os.execve(command[0], command, R.bootstrap.child_environment(env))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--check-rank', type=Path)
    parser.add_argument('--attempt')
    args = parser.parse_args()
    if not 1 <= args.nodes <= 64: parser.error('nodes must be 1 through 64')
    if args.check_rank:
        if not args.out or not args.attempt: parser.error('rank check needs output and attempt')
        rank_check(args.check_rank, args.out, args.nodes, args.attempt); return
    if args.diagnose:
        if not args.out or args.run: parser.error('diagnose needs --out and cannot use --run')
        launch(args.out, args.cache or args.out / 'native-cache', args.nodes, list(R.SPECS), diagnose=True); return
    if not args.run: parser.error('choose --run or --diagnose')
    request = json.loads((args.run / 'request.json').read_text())
    names = required(request)
    if not names:
        os.chdir(args.run)
        os.execv(sys.executable, [sys.executable, '-u', str(Path(__file__).with_name('run_cached_web.py'))])
    launch(args.run, Path(request.get('nativeCache',request['cache'])), int(request.get('nodes', 1)), names)


if __name__ == '__main__':
    try: main()
    except Exception as error:
        print('NATIVE RUNTIME FAILED: ' + str(error), file=sys.stderr); raise SystemExit(1)
