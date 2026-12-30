"""Native build/cache contract shared by providers. Standard-library imports only.

Scientific inputs and C++ arithmetic are not modified. Binaries are immutable,
environment-scoped artifacts; a checksum is never a substitute for a load test.
"""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import miphys_native_bootstrap_v215 as bootstrap
bootstrap.restore()

CONTRACT = 'miphys-native-runtime-v212'
REVISION = 217
FLAGS = ['-std=c++17', '-O3', '-fno-fast-math', '-ffp-contract=off', '-shared', '-fPIC']
ANGULAR_FLAGS = ['-O3', '-std=c++17', '-fPIC', '-shared', '-fno-fast-math', '-ffp-contract=off']
# The compiler and dynamic loader can be influenced by these variables. Do not
# include credentials, the whole environment, hostnames, or transient job IDs.
ENV_KEYS = ('PATH', 'LD_LIBRARY_PATH', 'LD_PRELOAD', 'LIBRARY_PATH', 'CPATH',
            'CPLUS_INCLUDE_PATH', 'GCC_EXEC_PREFIX', 'COMPILER_PATH', 'LOADEDMODULES',
            'MIPHYS_NATIVE_SITE', 'MIPHYS_RUNTIME_PROFILE', 'CXX')
SPECS = {
    'angular313': ('native-factorized-angular-v313', 'miphys_angular_redistribution_v313.cpp', FLAGS, ['support313','angular313']),
    'timing311': ('native-saved-timing-v311', 'miphys_saved_timing_v311.cpp', FLAGS, ['timing311']),
    'attenuation309': ('native-attenuation-v309', 'miphys_attenuation_geometry_v309.cpp', FLAGS, ['order309','pair309']),
    'pair-response285': ('native-pair-response-v285', 'miphys_pair_response_v285.cpp', FLAGS, ['fold285']),
    'recipe253': ('native-recipe-v253', 'miphys_cpu_recipe_v253.cpp', FLAGS, ['native_error234', 'native_config_size234', 'native_table_size234', 'native_recipe_size234', 'native_context234', 'native_context_free234', 'native_context_stats234', 'native_plan234', 'native_plan_free234', 'native_apply234', 'native_stats234', 'native_apply_into234', 'native_trace_mode234', 'native_trace_stats234', 'native_plan_mode234', 'native_routing_stats234']),
    'recipe257': ('native-recipe-v257', 'miphys_cpu_recipe_v257.cpp', FLAGS+['-fopenmp'], ['native_error234','native_config_size234','native_table_size234','native_recipe_size234','native_context234','native_context_free234','native_context_stats234','native_plan_mode234','native_plan_free234','native_trace_mode234','native_stats234','native_trace_stats234','native_routing_stats234','native_project257','native_threads272','native_tof_count273','native_tof_build273','native_tof_attach273','native_tof_stats273']),
    'recipe-encode253': ('native-recipe-v253', 'miphys_cpu_recipe_encode_v253.cpp', FLAGS, ['encode230']),
    'response': ('native-directional-v146', 'miphys_directional_native_v146.cpp', FLAGS,
                 ['directional_lookup', 'directional_topology']),
    'projector': ('native-projector-v193', 'miphys_directional_projector_v193.cpp', FLAGS,
                  ['projector_frame_size', 'projector_batch', 'projector_active', 'probe_configure']),
    'cpu-response': ('native-cpu-v193', 'miphys_directional_response_v193.cpp', FLAGS,
                     ['directional_lookup', 'response_probe_configure']),
    'clip': ('native-cpu-v193', 'miphys_directional_clip_v193.cpp', FLAGS, ['clip_rays_f64']),
    'angular': ('noncollinearity-v75/native', 'miphys_noncollinearity_native_v75.cpp', ANGULAR_FLAGS,
                ['angular_samples', 'angular_samples_attenuated', 'angular_voxel_transmission']),
}
_CONTEXTS = {}
_VERIFIED = set()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''): h.update(data)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(canonical(value) + '\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def run(argv, *, env=None, timeout=30):
    p = subprocess.run(argv, env=bootstrap.child_environment(env), capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError('Native runtime command failed: ' + str(argv[0]) + '\n' + (p.stderr + p.stdout)[-5000:])
    return p.stdout.strip()


def system_identity():
    release = {}
    try:
        for line in Path('/etc/os-release').read_text().splitlines():
            key, sep, value = line.partition('=')
            if sep and key in ('ID', 'VERSION_ID'): release[key] = value.strip('"')
    except FileNotFoundError: pass
    return dict(system=platform.system(), machine=platform.machine(),
                pointerBits=struct.calcsize('P') * 8, byteorder=sys.byteorder,
                libc=list(platform.libc_ver()), distribution=release)


def environment_identity(env=None):
    env = os.environ if env is None else env
    return hashlib.sha256(canonical({k: env.get(k, '') for k in ENV_KEYS}).encode()).hexdigest()


def compiler_info(env=None):
    env = dict(os.environ if env is None else env)
    explicit = env.get('CXX')
    compiler = shutil.which(explicit or 'c++', path=env.get('PATH'))
    if not compiler and not explicit: compiler = shutil.which('g++', path=env.get('PATH'))
    if not compiler:
        raise RuntimeError('No C++17 compiler found. Set the resource runtime profile compiler/module; an explicit CXX is never silently ignored.')
    compiler = str(Path(compiler).resolve())
    libraries = []
    for name in ('libstdc++.so.6', 'libgcc_s.so.1'):
        value = run([compiler, '-print-file-name=' + name], env=env)
        path = Path(value)
        if path.is_absolute() and path.is_file():
            path = path.resolve(); libraries.append(dict(name=name, path=str(path), sha256=digest(path)))
    return dict(path=compiler, sha256=digest(compiler),
                version=run([compiler, '--version'], env=env),
                target=run([compiler, '-dumpmachine'], env=env),
                sysroot=run([compiler, '-print-sysroot'], env=env), libraries=libraries)


def new_context(env=None):
    env = bootstrap.child_environment(env)
    identity = dict(contract=CONTRACT, bootstrapSha256=digest(bootstrap.__file__),
                    system=system_identity(), compiler=compiler_info(env),
                    environmentSha256=environment_identity(env), python=str(Path(sys.executable).resolve()),
                    pythonVersion=platform.python_version(), scientificPython=probe([], env=env))
    return dict(identity=identity, fingerprint=hashlib.sha256(canonical(identity).encode()).hexdigest())


def context():
    bootstrap.restore()
    signature = environment_identity()
    pinned = os.environ.get('MIPHYS_NATIVE_MANIFEST_V212')
    key = (signature, pinned)
    if key not in _CONTEXTS:
        if pinned:
            document = json.loads(Path(pinned).read_text())
            result = document['context']; identity = result['identity']
            if (document.get('contract') != CONTRACT or identity.get('system') != system_identity()
                    or identity.get('environmentSha256') != signature
                    or identity.get('python') != str(Path(sys.executable).resolve())
                    or hashlib.sha256(canonical(identity).encode()).hexdigest() != result['fingerprint']):
                raise RuntimeError('Native runtime differs from the frozen allocation preflight; start a new run with a consistent provider profile.')
        else: result = new_context()
        _CONTEXTS[key] = result
    return _CONTEXTS[key]


def candidate_environments(env, compiler):
    """Try unchanged, compiler library path, then explicit compiler preload.

    Never overwrite system libraries or guess a site module version. Changes
    apply only to freshly executed MIPHYS processes, before NumPy is imported.
    """
    first = dict(env); yield first
    dirs = list(dict.fromkeys(str(Path(item['path']).parent) for item in compiler['libraries']))
    second = dict(first)
    if dirs:
        second = dict(first)
        second['LD_LIBRARY_PATH'] = os.pathsep.join(dirs + ([first['LD_LIBRARY_PATH']] if first.get('LD_LIBRARY_PATH') else []))
        if second != first: yield second
    # DT_RPATH in Python/libpython can override LD_LIBRARY_PATH. Absolute
    # preloads select the compiler's own runtimes before Python/scientific
    # imports. Preserve unrelated site preloads, and verify the actual mappings
    # before accepting this candidate. Do not change the caller's process.
    selected = {item.get('name'): item['path'] for item in compiler['libraries']}
    names = ('libstdc++.so.6', 'libgcc_s.so.1')
    if all(name in selected for name in names):
        paths = [selected[name] for name in names]
        # The loader has no escaping for preload separators/dynamic tokens.
        if all(Path(p).is_absolute() and Path(p).is_file()
               and not any(c.isspace() or c in ':$' for c in p) for p in paths):
            third = dict(second)
            third['LD_PRELOAD'] = ':'.join(paths + ([first['LD_PRELOAD']] if first.get('LD_PRELOAD') else []))
            third[bootstrap.KEY] = bootstrap.handoff(third['LD_PRELOAD'], compiler)
            if third != first and third != second: yield third


def verify_compiler_runtimes(compiler, check):
    """A successful import alone does not prove the preload was honored."""
    names = {'libstdc++.so.6', 'libgcc_s.so.1'}
    expected = {str(Path(item['path']).resolve()): item['sha256']
                for item in compiler['libraries'] if item.get('name') in names}
    actual = {str(Path(item['path']).resolve()): item['sha256']
              for item in check['loadedLibraries']
              if any(name in Path(item['path']).name for name in ('libstdc++', 'libgcc_s'))}
    if len(expected) != 2 or actual != expected:
        raise RuntimeError('Compiler runtime preload was not honored, or conflicting C++ runtimes were loaded. Select a consistent Python/compiler profile.')


def loaded_libraries():
    paths = set()
    try:
        for line in Path('/proc/self/maps').read_text().splitlines():
            part = line.split(maxsplit=5)
            if len(part) == 6 and part[5].startswith('/'):
                path = part[5]
                if any(name in Path(path).name for name in ('libstdc++', 'libgcc_s', 'libc.so')):
                    paths.add(path)
    except FileNotFoundError: pass
    return [dict(path=p, sha256=digest(p)) for p in sorted(paths)]


def load_check(libraries, *, dependencies=True):
    # Match import order: Python scientific packages can load libstdc++ before
    # our helpers. A standalone `ldd` or an empty ctypes process is insufficient.
    versions = {}
    if dependencies:
        import numpy, scipy, scipy.sparse
        versions = dict(numpy=numpy.__version__, scipy=scipy.__version__)
    handles = []
    for item in libraries:
        if digest(item['path']) != item['sha256']:
            raise ValueError('Native library checksum mismatch: ' + item['path'])
        lib = ctypes.CDLL(item['path']); handles.append(lib)
        for name in item['symbols']: getattr(lib, name)
    return dict(status='PASS', packages=versions, loadedLibraries=loaded_libraries())


def probe(libraries, *, env=None, dependencies=True):
    payload = dict(libraries=libraries, dependencies=dependencies)
    env = bootstrap.child_environment(env)
    command = bootstrap.python_command([str(Path(__file__).resolve()), '--probe'], env, allow_unwrapped=True)
    p = subprocess.run(command,
                       input=canonical(payload), capture_output=True, text=True,
                       env=env, timeout=60)
    if p.returncode:
        raise RuntimeError('Native library load check failed before worker launch. Align the Python/compiler modules in the resource runtime profile.\n' + (p.stderr + p.stdout)[-5000:])
    return json.loads(p.stdout)


def prepare(folder, source, flags, symbols, *, runtime=None, env=None):
    env = bootstrap.child_environment(env)
    runtime = context() if runtime is None else runtime
    source = Path(source).resolve()
    identity = dict(contract=CONTRACT, environment=runtime['fingerprint'],
                    sourceSha256=digest(source), builderSha256=digest(__file__), flags=list(flags), symbols=list(symbols))
    key = hashlib.sha256(canonical(identity).encode()).hexdigest()
    folder = Path(folder).resolve() / 'environment-v212' / runtime['fingerprint']
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (source.stem + '-' + key + '.so'); receipt = target.with_suffix('.json')
    verified = (str(target), environment_identity(env))
    with (folder / 'build.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if record.get('identity') != identity or not target.exists() or digest(target) != record.get('sha256'):
                raise ValueError('Native library checksum/identity mismatch: ' + str(target))
            # Bootstrap/rank preflight already checked every named binary in a
            # fresh scientific Python process. Workers avoid spawning a probe.
            pinned = os.environ.get('MIPHYS_NATIVE_MANIFEST_V212')
            covered = False
            if pinned:
                doc = json.loads(Path(pinned).read_text())
                covered = any(v['path'] == str(target) and v['sha256'] == record['sha256'] and v['symbols'] == list(symbols) for v in doc['libraries'])
            if verified not in _VERIFIED and not covered:
                probe([dict(path=str(target), sha256=record['sha256'], symbols=list(symbols))], env=env)
        else:
            temp = target.with_suffix('.pending-' + str(os.getpid()) + '.so')
            try:
                run([runtime['identity']['compiler']['path'], *flags, str(source), '-o', str(temp)], env=env, timeout=180)
                check = probe([dict(path=str(temp), sha256=digest(temp), symbols=list(symbols))], env=env)
                temp.replace(target)
                atomic(receipt, dict(identity=identity, sha256=digest(target), loadCheck=check))
            finally: temp.unlink(missing_ok=True)
        _VERIFIED.add(verified)
    return str(target)


def prepare_spec(base, name, *, runtime=None, env=None):
    namespace, source, flags, symbols = SPECS[name]
    return prepare(Path(base) / namespace, Path(__file__).with_name(source), flags, symbols, runtime=runtime, env=env)


def preflight(base, names, *, env=None):
    runtime = new_context(env)
    libraries = []
    for name in names:
        path = prepare_spec(base, name, runtime=runtime, env=env)
        libraries.append(dict(name=name, path=path, sha256=digest(path), symbols=SPECS[name][3]))
    check = probe(libraries, env=env)
    return dict(contract=CONTRACT, context=runtime, libraries=libraries, loadCheck=check)


if __name__ == '__main__':
    if sys.argv[1:] != ['--probe']: raise SystemExit('Use miphys_runtime_launch_v212.py for resource diagnostics.')
    try:
        request = json.load(sys.stdin)
        print(canonical(load_check(request['libraries'], dependencies=request['dependencies'])))
    except Exception as error:
        print(type(error).__name__ + ': ' + str(error), file=sys.stderr); raise SystemExit(1)
