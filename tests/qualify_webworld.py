"""In-place replay regression. Generates only tiny, private test data. Requires two MPI slots."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from qualify_files import ROOT, acquire, reconstruct, iter_counts, read, write, compare


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root):
    """Write the WEBWORLD directory layout inside this test's own temporary directory."""
    f = ROOT / 'examples/files'
    recipes = [f/'recon-off.json', f/'recon-on.json']
    acq = acquire(scanner=f/'scanner.json', source=f/'source.json', settings=f/'acquisition.json',
                  output=root/'experiment', ranks=2, recon=recipes, trace=True)
    for i in (1, 2):
        (acq/f'recon-{i:02d}').rename(root/f'original-{i}')
    shutil.rmtree(acq/'ab6')
    # Model WEBWORLD's separate NPY records and web request. Exercise the
    # reader without depending on PHP, the site database or any user data.
    folder = acq/'detector-readout-9x9'
    folder.mkdir()
    for (a, b), array in iter_counts(acq):
        np.save(folder/f'{a:04d}-{b:04d}.npy', array, allow_pickle=False)
    doc = read(acq/'readout/blocks.json')
    del doc['arrayIndexSha256']
    shutil.rmtree(acq/'readout')
    q = read(acq/'request.json')
    grid = q.pop('nativeGrid')
    q['selection'] = dict(start_native=0, slices=grid['grid'][2], slice_mm=grid['nativeSliceMm'])
    for key in ('fileContract', 'sourceSha256', 'scannerSha256', 'nativeActivitySha256'):
        del q[key]
    sha = digest(write(acq/'request.json', q))
    doc['identity']['acquisitionRequestSha'] = sha
    seal = read(acq/'ab6-measurement.json')
    seal.update(readout=str(folder), readoutSha256=digest(write(folder/'blocks.json', doc)),
                acquisitionRequestSha=sha)
    write(acq/'ab6-measurement.json', seal)
    return acq, folder, recipes, seal


def snapshot(path):
    return {p: (p.stat().st_mtime_ns, digest(p) if p.is_file() else None) for p in path.rglob('*')}


def run(root):
    acq, folder, recipes, seal = fixture(root)
    frozen = snapshot(acq)
    for i, path in enumerate([acq, folder], 1):
        target = root/f'fresh-{i}'
        options = dict(input=path, settings=recipes[i-1], output=target, ranks=2)
        reconstruct(**options, check=True)
        assert not target.exists()
        reconstruct(**options, trace=True)
        rc = read(target/'reqon-readout.json')
        assert rc['action'] == 'reused' and rc['acquisitionSeconds'] == 0
        assert rc['readout'] == str(folder) and rc['readoutSha256'] == seal['readoutSha256']
        assert read(target/'file-inputs.json')['measurement']['origin'] == 'WEBWORLD'
        assert read(target/'summary.json')['measuredSha'] == read(root/f'original-{i}/summary.json')['measuredSha']
        compare(root/f'original-{i}', target, exact=True)
        assert snapshot(acq) == frozen
    combined = reconstruct(input=acq, settings=recipes, output=root/'both', ranks=2, trace=True)
    for i in (1, 2):
        ref = combined/f'recon-{i:02d}'
        compare(root/f'original-{i}', ref, exact=True)
        assert read(ref/'reqon-readout.json')['readoutSha256'] == seal['readoutSha256']
    assert read(combined/'recon-02/summary.json')['measurementAccess'] == 'resident'
    assert snapshot(acq) == frozen
    assert len(list(iter_counts(folder))) == 120
    print('PASS two inline references, source unchanged and no acquisition')

    def reject(reason, *extra, out=root/'bad', check=True):
        cmd = [sys.executable, str(ROOT/'reqon.py'), '--input', str(acq), '--settings', str(recipes[1]),
               '--output', str(out), '--ranks-per-node', '2', *extra]
        result = subprocess.run(cmd + (['--check'] if check else []), capture_output=True, text=True, timeout=90)
        if result.returncode == 0 or reason not in result.stderr or (out/'complete').exists():
            raise ValueError(f'Expected {reason}, got {result.stderr[-500:]}')

    reject('outside the measurement', out=acq/'result')
    reject('Omit --scanner', '--scanner', str(ROOT/'examples/files/scanner.json'))
    reject('requires --strategy onfly', '--strategy', 'ultrafast')
    assert snapshot(acq) == frozen
    # Only the test owns this disposable dataset.
    (acq/'complete').rename(acq/'pending')
    reject('completed acquisition')
    (acq/'pending').rename(acq/'complete')
    write(acq/'ab6-measurement.json', dict(seal, readout=str(root/'other')))
    reject('relocated acquisition')
    write(acq/'ab6-measurement.json', seal)
    payload = folder/read(folder/'blocks.json')['blocks'][0]['file']
    with payload.open('r+b') as stream:
        stream.seek(-1, 2)
        value = stream.read(1)[0]
        stream.seek(-1, 2)
        stream.write(bytes([value ^ 1]))
    reject('Invalid matched detector block', check=False)
    print('PASS invalid output, scanner override, strategy, incomplete acquisition, wrong seal and corrupt block rejected')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        run(Path(work).resolve())
