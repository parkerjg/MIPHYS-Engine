"""Two-rank HD qualification of angular grouping and ordered ReQon replay."""
from pathlib import Path
import tempfile

import numpy as np

from qualify_files import ROOT, acquire, iter_counts, read, reconstruct, write
from qualify_webworld import snapshot


def array(folder, name):
    values = np.load(folder / (name + '.npy'), allow_pickle=False)
    assert np.isfinite(values).all() and (values >= 0).all()
    return values


def run(root):
    f = ROOT / 'examples/files'
    # With matched expected data and no additive background, each subset's
    # sensitivity dotted with truth must give that subset's measured rate.
    cfg = write(root/'expected.json', dict(read(f/'acquisition.json'), randoms=False))
    recipe = read(f/'recon-on.json')
    recipe['corrections']['randoms'] = False
    schedules = [(3, 8), (1, 1), (2, 4), (4, 2)]
    recipes = [write(root/f's{s}.json', dict(recipe, iterations=n, subsets=s))
               for n, s in schedules]
    opts = dict(scanner=f/'scanner.json', ranks=2, trace=True)
    acq = acquire(**opts, source=f/'source.json', settings=cfg, recon=recipes, output=root/'acq')
    status = read(acq/'ab6/batch-status.json')
    assert status['stage'] == 'complete' and status['done'] == 1 + len(recipes)
    exposure = read(acq/'readout/blocks.json')['physicalCounts']['exposureSeconds']
    rates = np.zeros(8)
    for (a, b), block in iter_counts(acq):
        rates[((a+b)//2) % 8] += block.sum() / exposure
    assert (rates > 0).all()
    truth = np.asarray(read(f/'source.json')['activity']).ravel()
    native = array(acq/'recon-01', 'sensitivities')
    assert native.shape == (8, truth.size)

    # Reverse recipe order to catch accidental reuse of the first stage or
    # dependence on the previous reconstruction's final image.
    frozen = snapshot(acq)
    replay = reconstruct(**opts, input=acq, settings=recipes[::-1], output=root/'replay')
    assert snapshot(acq) == frozen
    batch = read(replay/'batch-status.json')
    assert batch['stage'] == 'complete' and batch['done'] == len(recipes)
    assert batch['readoutSha256'] == status['readoutSha256']
    for i, (n, s) in enumerate(schedules, 1):
        x, y = acq/f'recon-{i:02d}', replay/f'recon-{len(recipes)+1-i:02d}'
        receipt = read(y/'reqon-readout.json')
        assert receipt['action'] == 'reused' and receipt['acquisitionSeconds'] == 0
        for folder in (x, y):
            summary = read(folder/'summary.json')
            first = folder.name == 'recon-01'
            assert summary['measurementAccess'] == ('loaded' if first else 'resident')
            assert summary['complete'] and summary['completedUpdates'] == n*s
            assert summary['readoutSha'] == status['readoutSha256']
            assert summary['measuredSha'] == status['measuredSha']
            assert len(summary['iterationComputeSeconds']) == n
            assert (folder/'reconstruction.nii').read_bytes() == (folder/f'iteration-{n:02d}.nii').read_bytes()
        sensitivity = array(x, 'sensitivities')
        expected = np.stack([native[j::s].sum(axis=0) for j in range(s)])
        np.testing.assert_allclose(sensitivity, expected, rtol=2e-11, atol=2e-12)
        grouped = np.array([rates[j::s].sum() for j in range(s)])
        np.testing.assert_allclose(sensitivity @ truth, grouped, rtol=2e-11)
        # From a unit start, sum(H.T @ (y / H1)) = sum(y).
        num = array(x, 'numerator-01')
        np.testing.assert_allclose(num.sum(), grouped[0], rtol=2e-11)
        with np.load(x/'prediction-01.npz', allow_pickle=False) as trace:
            assert sum(key[-1] for key in trace['keys']) == trace['values'].size
            assert np.isfinite(trace['values']).all()
            assert all(((a+b)//2) % s == 0 for _,a,b,_ in trace['keys'])
        if s == 1:
            image = np.divide(num, sensitivity[0], out=np.zeros_like(num), where=sensitivity[0] > 0)
            np.testing.assert_allclose(array(x, 'update-01'), image, rtol=2e-11, atol=2e-12)
        np.testing.assert_array_equal(sensitivity, array(y, 'sensitivities'))
        for k in range(1, n*s+1):
            np.testing.assert_array_equal(array(x, f'update-{k:02d}'), array(y, f'update-{k:02d}'))
        print(f'PASS {n} x {s} angular grouping, measured rates and exact replay', flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp).resolve())
