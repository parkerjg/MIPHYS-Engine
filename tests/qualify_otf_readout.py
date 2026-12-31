"""Separate HD readouts after removal of one pair chunk or all legacy coefficients."""
from pathlib import Path
import hashlib
import json
import tempfile

from qualify import read, run


def exercise(case, legacy):
    run('examples/make_fixture.py', case, '--mode', 'conventional' if legacy else 'onfly')
    stage = case/'acquisition'/'ab6'
    recon = case/'recon'
    data = case/'acquisition'/'readout'
    run('acquisition.py', stage)
    original = hashlib.sha256((data/'blocks.json').read_bytes()).digest()
    weights = case/'weights'
    pairs, = weights.rglob('pairs.bin')
    checksum = hashlib.sha256(pairs.read_bytes()).digest()
    if legacy:
        # Model the separate ReQon strategy selection on an existing acquisition.
        spec = read(recon/'execution.json')
        spec['mode'] = 'onfly'
        for rank in spec['ranks']:
            rank['retainEndpoints'] = True
        (recon/'execution.json').write_text(json.dumps(spec))
        assert list(weights.rglob('voxel.bin'))
        for path in pairs.parent.glob('*.bin'):
            if path != pairs:
                path.unlink()
    else:
        assert not list(weights.rglob('voxel.bin'))
        pairs.unlink()
    run('reqon.py', recon, '--input', data, '--trace')
    assert hashlib.sha256(pairs.read_bytes()).digest() == checksum
    assert hashlib.sha256((data/'blocks.json').read_bytes()).digest() == original
    assert not list(weights.rglob('voxel.bin'))
    reports = list(recon.rglob('*-io.json'))
    assert len(reports) == 1
    rows = read(reports[0])
    assert sorted(row['rank'] for row in rows) == [0, 1]
    assert all(row['storedCoefficientOpens'] == 0 for row in rows)
    if not legacy:
        run('examples/check_fixture.py', case)
    print('PASS separate ReQon', 'historical HD without saved coefficients' if legacy else 'pair recovery')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder:
        for legacy in (False, True):
            exercise(Path(folder)/str(legacy), legacy)
