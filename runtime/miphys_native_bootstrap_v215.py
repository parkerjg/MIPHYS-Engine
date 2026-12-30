"""Preserve a verified compiler preload across Python process generations.

Some startup environments clear LD_PRELOAD after the loader has used it. The
handoff records our intended value separately. Restore it for descendants only
after checking that this process already loaded exactly the selected runtimes.
No re-exec, scientific imports, site-hook changes, or compatibility bypasses.
"""
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile

KEY = 'MIPHYS_NATIVE_HANDOFF_V215'
CONTRACT = 'miphys-native-handoff-v215'
SPAWN_KEY = 'MIPHYS_NATIVE_SPAWN_V216'
NAMES = ('libstdc++.so.6', 'libgcc_s.so.1')
_VERIFIED = set()


def environment_observation():
    """Only the preload setting: never collect the whole process environment."""
    import ctypes
    libc = ctypes.CDLL(None); getenv = libc.getenv
    getenv.argtypes = [ctypes.c_char_p]; getenv.restype = ctypes.c_char_p
    value = getenv(b'LD_PRELOAD')
    return dict(pythonPreload=os.environ.get('LD_PRELOAD', ''),
                nativePreload=os.fsdecode(value) if value else '')


def wrapper_body(path, raw):
    doc = json.loads(raw)
    if doc.get('contract') != CONTRACT: raise ValueError('Unknown preload handoff contract')
    return ('#!/bin/sh\nset -eu\n'
            'export LD_PRELOAD=' + shlex.quote(doc['preload']) + '\n'
            'export ' + KEY + '=' + shlex.quote(raw) + '\n'
            'export ' + SPAWN_KEY + '=' + shlex.quote(str(path)) + '\n'
            'exec ' + shlex.quote(str(Path(sys.executable).resolve())) + ' "$@"\n')


def configure_spawn(env, folder):
    """Publish a private launcher before any spawned worker is created.

    multiprocessing has no env= argument. Its documented set_executable API
    runs this launcher, which exports the verified preload just before exec.
    The actual Python executable and scientific identity remain unchanged.
    """
    env = dict(env); raw = env.get(KEY)
    if not raw: return env
    key = hashlib.sha256((raw + '\n' + str(Path(sys.executable).resolve())).encode()).hexdigest()
    folder = Path(folder).resolve() / 'native-spawn-v216'; folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / ('python-' + key + '.sh')
    body = wrapper_body(path, raw)
    # Atomic publication prevents concurrent readers seeing a partial script.
    if path.exists():
        if path.is_symlink() or path.read_text() != body or path.stat().st_mode & 0o022:
            raise RuntimeError('Native spawn launcher integrity mismatch: ' + str(path))
    else:
        fd, temporary = tempfile.mkstemp(prefix='pending-', dir=folder)
        try:
            os.fchmod(fd, 0o700)
            with os.fdopen(fd, 'w') as stream:
                stream.write(body); stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    env[SPAWN_KEY] = str(path)
    return env


def install_spawn(raw):
    launcher = os.environ.get(SPAWN_KEY)
    if not launcher: return
    path = Path(launcher)
    if (not path.is_absolute() or path.is_symlink() or path.read_text() != wrapper_body(path, raw)
            or path.stat().st_mode & 0o022 or not os.access(path, os.X_OK)):
        raise RuntimeError('Native spawn launcher integrity mismatch: ' + str(path))
    import multiprocessing
    multiprocessing.set_executable(str(path))


def child_environment(env=None):
    """Rebuild the selected preload from the durable handoff at every launch.

    Import-time restoration is insufficient: later scientific imports can
    clear BOTH os.environ and the native environment. Never copy that absence
    into a new scientific process when a verified handoff is present.
    """
    env = dict(os.environ if env is None else env)
    raw = env.get(KEY)
    if raw:
        doc = json.loads(raw)
        if doc.get('contract') != CONTRACT or not isinstance(doc.get('preload'), str) or not doc['preload']:
            raise RuntimeError('Invalid native runtime handoff at child launch')
        if env.get('LD_PRELOAD') and env['LD_PRELOAD'] != doc['preload']:
            raise RuntimeError('LD_PRELOAD conflicts with the selected handoff at child launch')
        env['LD_PRELOAD'] = doc['preload']
    return env


def python_command(arguments, env=None, *, allow_unwrapped=False):
    """Use the same verified executable for Slurm ranks and spawned workers."""
    env = child_environment(env)
    if not env.get(KEY): return [sys.executable, *map(str, arguments)]
    launcher = env.get(SPAWN_KEY)
    if not launcher:
        # Environment-selection probes run before a launcher is published.
        # They always receive the explicit environment, never bare inheritance.
        if allow_unwrapped: return [sys.executable, *map(str, arguments)]
        raise RuntimeError('Native runtime handoff has no published Python launcher')
    path = Path(launcher)
    if (not path.is_absolute() or path.is_symlink() or path.read_text() != wrapper_body(path, env[KEY])
            or path.stat().st_mode & 0o022 or not os.access(path, os.X_OK)):
        raise RuntimeError('Native launch wrapper integrity mismatch: ' + str(path))
    return [str(path), *map(str, arguments)]


def rank_command(script, arguments, nodes, workers, *, distributed=True,
                 exclusive=True, cpu_bind=True, unbuffered=True, env=None):
    command = python_command([*(['-u'] if unbuffered else []), str(script), *arguments], env)
    if not distributed: return command
    return ['srun', *(['--exclusive'] if exclusive else []), '--kill-on-bad-exit=1',
            '--nodes='+str(nodes), '--ntasks='+str(nodes), '--ntasks-per-node=1',
            '--cpus-per-task='+str(workers), *(['--cpu-bind=cores'] if cpu_bind else []), *command]


def launch_check():
    """Explicit diagnostic mode after real rank-module imports, before work."""
    if len(sys.argv) < 2 or sys.argv[1] != '--native-launch-check-v217': return False
    if len(sys.argv) != 6:
        raise ValueError('Native launch check requires manifest, output, nodes and attempt')
    from miphys_runtime_launch_v212 import rank_check
    rank_check(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    return True


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''): h.update(data)
    return h.hexdigest()


def handoff(preload, compiler):
    libraries = [item for name in NAMES for item in compiler['libraries'] if item.get('name') == name]
    return json.dumps(dict(contract=CONTRACT, preload=preload, libraries=libraries), sort_keys=True, separators=(',', ':'))


def restore():
    raw = os.environ.get(KEY)
    if not raw: return False
    try:
        doc = json.loads(raw)
        if doc.get('contract') != CONTRACT: raise ValueError('unknown handoff contract')
        preload, libraries = doc['preload'], doc['libraries']
        if not isinstance(preload, str) or not preload or '\x00' in preload:
            raise ValueError('invalid preload value')
        if len(libraries) != 2 or {item['name'] for item in libraries} != set(NAMES):
            raise ValueError('both compiler runtimes are required')
        expected = {}
        for item in libraries:
            path, sha = item['path'], item['sha256']
            if (not Path(path).is_absolute() or any(c.isspace() or c in ':$' for c in path)
                    or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)):
                raise ValueError('invalid runtime path or checksum')
            expected[str(Path(path).resolve())] = sha
        if preload.split(':')[:2] != [item['path'] for item in libraries]:
            raise ValueError('preload does not begin with the selected runtimes')
        current = os.environ.get('LD_PRELOAD', '')
        if current and current != preload:
            raise ValueError('LD_PRELOAD conflicts with the selected handoff')
        key = (os.getpid(), raw)
        if key not in _VERIFIED:
            paths = set()
            for line in Path('/proc/self/maps').read_text().splitlines():
                part = line.split(maxsplit=5)
                if len(part) == 6 and part[5].startswith('/'):
                    path = Path(part[5])
                    if 'libstdc++' in path.name or 'libgcc_s' in path.name:
                        paths.add(str(path.resolve()))
            if paths != set(expected):
                raise ValueError('loaded compiler runtimes do not match the handoff; '
                                 'expected=' + json.dumps(sorted(expected)) + '; loaded=' + json.dumps(sorted(paths))
                                 + '; environment=' + json.dumps(environment_observation()))
            if any(digest(path) != sha for path, sha in expected.items()):
                raise ValueError('loaded compiler runtime checksum differs from the handoff')
            _VERIFIED.add(key)
        os.environ['LD_PRELOAD'] = preload
        install_spawn(raw)
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise RuntimeError('Native runtime handoff failed before scientific imports: ' + str(error)) from error
