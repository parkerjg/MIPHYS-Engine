"""HM orchestration for a trusted experiment-specific miphys_g4 executable.

Geant4, developed by the Geant4 Collaboration, simulates particle transport.
MIPHYS supplies the scene, readout, source clocks and reconstruction. Build a
trusted exported project separately with Geant4's CMake package on the path:

    cmake -S "$pkg" -B "$build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$build" --target miphys_g4 --parallel 8

Pass the unpacked project and "$build/miphys_g4" to acquisition.py. No scripts
from the package are run. MPI ranks own deterministic ranges in this allocation.
Only the coordinator reads the input package or writes shared scientific data.
"""
from contextlib import ExitStack, closing
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile

from . import _local_modules
from .g4_readout import digitize, readout_definition
from .g4_merge import merge

_local_modules()
from plan import digest, atomic
from ram_scanner import fan, share

_CHUNK = 8 << 20
_MANIFEST = 'manifest/export-manifest.json'
_EXPERIMENT = 'experiment.miphys.json'
_GEOMETRY = 'geometry/detector.gdml'
_TIMED = 'miphys-ac3-timed-v1'


def _regular(root, name):
    if (not isinstance(name, str) or '\\' in name or ':' in name
            or set(name.split('/')) & {'', '.', '..'}):
        raise ValueError('Invalid path in Geant4 inventory')
    path = root / name
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f'Expected a regular package file without symlinks at {name}')
    return path


def _inventory(root, export, raw):
    """Check the exporter fingerprint, then bind all entries with SHA-256."""
    fingerprints = {_MANIFEST: hashlib.sha256(raw).hexdigest()}
    for row in export['packageFiles']:
        name = row['path']
        if name in fingerprints or row['experimentFingerprint'] != export['experimentFingerprint']:
            raise ValueError(f'Repeated or unrelated Geant4 package file {name}')
        path = _regular(root, name)
        if path.stat().st_size != row['byteLength']:
            raise ValueError(f'Wrong byte length for {name}')
        h = hashlib.sha256()
        fnv = 0x811c9dc5
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(_CHUNK), b''):
                h.update(block)
                for byte in block:
                    fnv = ((fnv ^ byte) * 16777619) & 0xffffffff
        if f'fnv1a32:{fnv:08x}' != row['contentFingerprint']:
            raise ValueError(f'Geant4 package fingerprint mismatch for {name}')
        fingerprints[name] = h.hexdigest()
    required = {_EXPERIMENT, _GEOMETRY, 'include/MiphysConfig.hh', 'config/acquisition.json',
                'config/geant4-effects.json', 'config/geant4-readout.json', 'config/detector.json',
                'src/main.cc', 'scene/scene.json'}
    if not required.issubset(fingerprints):
        raise ValueError(f'Incomplete Geant4 inventory. Missing {sorted(required - fingerprints.keys())}')
    return fingerprints


def _read(root, fingerprints, name):
    data = _regular(root, name).read_bytes()
    if hashlib.sha256(data).hexdigest() != fingerprints[name]:
        raise ValueError(f'Geant4 input changed after inspection at {name}')
    return data


def _positive(n):
    return type(n) is int and n > 0


def _plan(exp, man, ranks):
    setup = man['acquisition']
    hpc = man.get('hpc') or {}
    events = setup['executionEvents']
    jobs = hpc['jobCount'] if hpc.get('enabled') else 1
    if (not all(_positive(v) for v in (events, jobs, ranks))
            or jobs > min(events, 10000) or events > jobs * 2_000_000_000
            or hpc.get('totalEvents', events) != events):
        raise ValueError('Re-export Geant4 with 1 through 2,000,000,000 histories per shard.')
    if (not _positive(setup['seed']) or setup['seed'] != exp['acquisition']['randomSeed']
            or setup['coincidence'] != exp['acquisition']['coincidence']):
        raise ValueError('Geant4 acquisition seed or coincidence policy mismatch')
    clock = man.get('sourceClockV346b') or {}
    if (clock.get('contract') not in ('miphys-stationary-source-clock-v346b', _TIMED)
            or clock.get('historyUnit') != man['geant4Effects']['historyUnit']
            or not 0 < float(clock['historyRateHz']) < math.inf):
        raise ValueError('Expected a matched, physical Geant4 source clock')
    if clock['contract'] == _TIMED:
        if (clock['partitionJobs'] != jobs or clock['histories'] != events
                or not 0 < float(clock['durationSeconds']) < math.inf
                or not 0 < float(clock['halfLifeSeconds']) < math.inf):
            raise ValueError('Geant4 timed source clock differs from the frozen partition')
    return dict(events=events, shards=jobs, ranks=ranks, transportRanks=min(jobs, ranks))


def inspect(package: Path, executable: Path, ranks: int):
    """Validate exported inputs without running a binary or creating outputs."""
    try:
        return _inspect(package, executable, ranks)
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Invalid Geant4 project metadata ({exc})') from exc


def _inspect(package, executable, ranks):
    root = Path(package).resolve()
    exe = Path(executable).resolve()
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError('Supply the trusted, executable miphys_g4 built from this experiment')
    raw = _regular(root, _MANIFEST).read_bytes()
    man = json.loads(raw)
    if (man.get('kind'), man.get('version')) != ('miphys-geant4-package', '1.1.0'):
        raise ValueError('Expected a MIPHYS Geant4 project v1.1.0')
    fingerprints = _inventory(root, man, raw)
    def read(name):
        return _read(root, fingerprints, name)
    exp = json.loads(read(_EXPERIMENT))
    effects = man.get('geant4Effects') or {}
    if (man['outputs']['mode'] != 'full-raw' or man['geometry']['type'] != 'ring'
            or exp['scanner']['geometry']['segmentation']['mode'] != 'physical-crystals'
            or effects.get('contract') != 'miphys-geant4-effects-v145'
            or man.get('referenceBenchmark') or man.get('phaseSpaceReplayV347')
            or (man.get('digitizerV347') or {}).get('genericThroughput')
            or any((man.get(k) or {}).get('enabled') for k in ('pssource', 'optical', 'intrinsicBackground'))
            or man.get('historyRng') != 'philox-history64-v1'):
        raise ValueError('HM needs ordinary physical-crystal PET, full raw hits, v145 effects and history RNG')
    header = read('include/MiphysConfig.hh').decode()
    if (man['experimentId'] != exp['id'] or not man['scannerFingerprint']
            or not man['targets']['geant4']
            or f'kExperimentId="{exp["id"]}"' not in header
            or f'kExperimentFingerprint="{man["experimentFingerprint"]}"' not in header
            or json.loads(read('scene/scene.json'))['objects'] != exp['scene']['objects']
            or json.loads(read('config/detector.json'))['geometry'] != man['geometry']
            or json.loads(read('config/geant4-effects.json')) != effects
            or json.loads(read('config/geant4-readout.json')) != man['detectorReadout']
            or readout_definition(exp) != man['detectorReadout']):
        raise ValueError('Geant4 package and frozen experiment disagree')
    acq = json.loads(read('config/acquisition.json'))
    if any(acq[k] != man['acquisition'][k] for k in ('executionEvents','seed','coincidence')):
        raise ValueError('Geant4 acquisition settings mismatch')
    gdml = read(_GEOMETRY).upper()
    if any(tag in gdml for tag in (b'<!DOCTYPE', b'<!ENTITY', b'<FILE ')):
        raise ValueError('External GDML references are not supported')
    stamp = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    keys = ('experimentFingerprint', 'experimentId', 'scannerFingerprint', 'targets', 'geometry',
            'geant4Effects', 'sourceClockV346b', 'acquisition', 'historyRng')
    return dict(_plan(exp, man, ranks), experiment=exp, export=man, files=fingerprints,
                packageSha256=stamp, executableSha256=digest(exe), **{k: man[k] for k in keys})


def _ticket(meta, index):
    """Preserve the original G4 shard partition independently of MPI layout."""
    base, extra = divmod(meta['events'], meta['shards'])
    seed = meta['acquisition']['seed']
    if (meta['export'].get('hpc') or {}).get('enabled'):
        seed = ((seed + (index + 1) * 1000003) % 2147483562) + 1
    return dict(event_id_offset=index * base + min(index, extra),
                events_requested=base + int(index < extra), rng_seed=seed)


def _receipt(meta, index, run):
    expected = dict(_ticket(meta, index), experiment_id=meta['experimentId'],
                    experiment_fingerprint=meta['experimentFingerprint'],
                    geant4_target_version=meta['targets']['geant4'], primary_mode='source',
                    reference_contract=meta['geant4Effects']['contract'],
                    reference_history_unit=meta['geant4Effects']['historyUnit'])
    for key, value in expected.items():
        if run.get(key) != value:
            raise ValueError(f'Geant4 shard {index} receipt mismatch for {key}')
    if (run.get('pssource_target_version') or run.get('optical_detected_rows')
            or type(run.get('detector_hit_rows')) is not int or run['detector_hit_rows'] < 0
            or not 0 <= run['elapsed_seconds'] < math.inf):
        raise ValueError(f'Invalid Geant4 receipt for shard {index}')


def _stage(w, root, meta, scratch):
    """Fan out frozen geometry and voxel payloads once, in bounded MPI messages."""
    for name, sha in meta['files'].items():
        if not (name == _GEOMETRY or name.startswith('data/') or
                (name.startswith('config/') and not name.endswith('.json'))):
            continue
        active = w.rank < meta['transportRanks']
        path = scratch / name
        if active:
            path.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with ExitStack() as stack:
            if not w.rank:
                src = stack.enter_context(_regular(root, name).open('rb'))
            if active:
                dest = stack.enter_context(path.open('xb'))
            while True:
                block = fan(w, src.read(_CHUNK) if not w.rank else None)
                if not block:
                    break
                if active:
                    h.update(block)
                    dest.write(block)
            if active and h.hexdigest() != sha:
                raise ValueError(f'Changed Geant4 input {name}')


def _simulate(scratch, executable, meta, i, part):
    ticket = _ticket(meta, i)
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        dest = Path(folder)
        argv = [str(executable), str(ticket['events_requested']), str(dest),
                str(ticket['rng_seed']), str(ticket['event_id_offset'])]
        with tempfile.TemporaryFile(dir=scratch) as log:
            child = subprocess.run(argv, cwd=scratch, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, check=False)
            if child.returncode or not (dest / 'run_summary.json').is_file():
                log.seek(max(0, log.tell() - 4096))
                raise RuntimeError(f'Geant4 shard {i} failed (exit {child.returncode})\n'
                                   + log.read().decode(errors='replace'))
        run = json.loads((dest / 'run_summary.json').read_bytes())
        _receipt(meta, i, run)
        progress = dest / 'progress.json'
        if progress.exists():
            final = json.loads(progress.read_bytes())
            if (final['state'] != 'complete' or final['experiment_id'] != meta['experimentId']
                    or final['event_id_offset'] != ticket['event_id_offset']
                    or final['events_completed'] != ticket['events_requested']):
                raise ValueError(f'Geant4 shard {i} did not finish its assigned histories')
        digitize(dest, part, meta['experiment'], meta['export'], run)


def _parts(w, executable, meta, scratch):
    """Transfer one compressed shard at a time. No raw hits cross the network."""
    part = scratch / 'part.zip'
    for i in range(w.rank, meta['shards'], 1 if not w.rank else w.size):
        owner = i % w.size
        if owner == w.rank:
            _simulate(scratch, executable, meta, i, part)
        if w.rank:
            with part.open('rb') as stream:
                for data in iter(lambda: stream.read(_CHUNK), b''):
                    w.tell(data, 0)
                w.tell(b'', 0)
        else:
            if owner:
                with part.open('xb') as stream:
                    while True:
                        block = w.hear(owner)
                        if not block.size:
                            break
                        stream.write(block)
            with zipfile.ZipFile(part) as z:
                shard = json.loads(z.read('shard.json'))
                _receipt(meta, i, shard['run'])
                yield i, shard, z
            if i == 0 or (i + 1) % max(1, meta['shards'] // 20) == 0:
                print(f"HM transport and readout {i+1}/{meta['shards']} shards", flush=True)
        part.unlink()


def run(w, package: Path, executable: Path, output: Path, metadata: dict):
    """Collectively run G4 and publish one measured listmode ZIP, on rank zero."""
    start = time.monotonic()
    args = None
    if not w.rank:
        root = Path(package).resolve()
        target = Path(output).resolve()
        target.mkdir(exist_ok=True, parents=True)
        if (target / 'listmode.zip').exists() or (target / 'transport.json').exists():
            raise FileExistsError('HM output already contains transport data')
        # Workers do not need scene descriptions, validation files or UI
        # provenance. Send only the definitions consumed by the reducer.
        shared_meta = dict(metadata)
        shared_meta['experiment'] = {k: v for k, v in metadata['experiment'].items() if k in
            ('id', 'scanner', 'source', 'attenuation', 'acquisition', 'provenance', 'execution')}
        shared_meta['export'] = {k: v for k, v in metadata['export'].items() if k in
            ('hpc', 'experimentFingerprint', 'geometry', 'historyRng', 'sourceClockV346b',
             'geant4Effects', 'digitizerV347', 'targets', 'hm2')}
        args = dict(meta=shared_meta, exe=str(Path(executable).resolve()))
    shared = share(w, args)
    meta = shared['meta'] if w.rank else metadata
    exe = Path(shared['exe'])
    if meta['ranks'] != w.size:
        raise ValueError('MPI size differs from inspected HM plan')
    if w.rank < meta['transportRanks'] and digest(exe) != meta['executableSha256']:
        raise ValueError('The Geant4 executable changed after inspection')
    temp = os.getenv('MIPHYS_G4_TMPDIR') or os.getenv('SLURM_TMPDIR') or None
    with tempfile.TemporaryDirectory(prefix='miphys-g4-', dir=temp) as folder:
        scratch = Path(folder).resolve()
        _stage(w, root if not w.rank else None, meta, scratch)
        with closing(_parts(w, exe, meta, scratch)) as parts:
            if w.rank:
                for _ in parts:
                    raise RuntimeError('Only the coordinator collects Geant4 parts')
            else:
                print(f"HM Geant4 {meta['targets']['geant4']} | {meta['events']} histories | "
                      f"{meta['shards']} shards on {meta['transportRanks']} ranks", flush=True)
                path = target / 'listmode.zip'
                with tempfile.TemporaryDirectory(dir=target, prefix='.hm-') as pending:
                    temporary = Path(pending) / path.name
                    def source(name):
                        return _read(root, meta['files'], name)
                    summary = merge(temporary, scratch, source, meta, parts)
                    os.link(temporary, path)
                receipt = {k: v for k, v in meta.items() if k not in ('files', 'export', 'experiment', 'geometry')}
                receipt.update(summary, contract='miphys-geant4-transport-v1',
                               elapsedSeconds=time.monotonic() - start)
                atomic(target / 'transport.json', receipt)
                # Capture the final inode after unlinking the private name.
                # Pass this only in memory to the immediate consumer.
                from .hm_events import _stamp
                metadata['published'] = dict(sha256=summary['listmodeSha256'], stat=_stamp(path))
    share(w, True)
    return path if not w.rank else None
