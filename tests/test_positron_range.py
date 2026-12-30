"""Verify the range wrapper against an explicit material-dependent displacement matrix."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'runtime'), str(ROOT/'tests')]
from range_fixture_v69r import range_model
from miphys_positron_range_v69 import operator, summary
from range_image import SelectedRange, annihilation_source, range_receipt


def dense_displacement(op):
    """Index each matrix column using its source material. Keep the native boundaries."""
    shape = op.labels.shape
    ijk = list(np.ndindex(shape))
    matrix = np.zeros((len(ijk), len(ijk)))
    for column, src in enumerate(ijk):
        label = int(op.labels[src])
        if label == 65535:
            continue
        kernel = op.components[label].kernel
        for row, dst in enumerate(ijk):
            index = np.array(dst) - src + np.array(kernel.shape)//2
            if ((index >= 0) & (index < kernel.shape)).all():
                matrix[row, column] = kernel[tuple(index)]
    return matrix


class MatchedRange(unittest.TestCase):
    def test_material_isotope_selection_native_grid_and_adjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            acq = Path(tmp)
            cfg = dict(grid=[4, 3, 4], fovMm=[12, 6, 16], centerMm=[0, 0, 0])
            (acq/'manifest.json').write_text(json.dumps(dict(configuration=cfg)))
            rng = np.random.default_rng(42)
            by_isotope = []
            for isotope in ('f18', 'o15'):
                model = range_model(acq, acq, isotope, mixed=True)
                cfg_shape = tuple(cfg['grid'][::-1])
                # Explicit vacuum is a zero column, including across a material interface.
                labels = np.fromfile(model['materialMap']['path'], dtype='<u2')
                labels[0] = 65535
                labels.tofile(model['materialMap']['path'])
                model['materialMap']['sha256'] = hashlib.sha256(labels.tobytes()).hexdigest()
                op = operator(cfg, model)
                P = dense_displacement(op)
                by_isotope.append(P)
                self.assertFalse(np.allclose(P, P.T))
                self.assertTrue(np.all(P[:, 0] == 0))
                self.assertTrue(np.all(P.sum(axis=0) <= 1 + 2e-6))
                truth = rng.uniform(0, 1, P.shape[1]); truth[0] = 0
                expected = P @ truth
                np.save(acq/'annihilation-source.npy', expected.reshape(cfg_shape))
                receipt = dict(model=summary(model), kernels=op.reports,
                               sourceSum=float(truth.sum()), annihilationSum=float(expected.sum()))
                (acq/'positron-range.json').write_text(json.dumps(receipt))
                st = dict(acq=acq, m=dict(configuration=cfg), q=dict(positronRangeModel=model),
                          shape=cfg_shape, start=0, factor=1)
                np.testing.assert_allclose(annihilation_source(st, truth, range_receipt(st)), expected)
                for start, factor, slices in ((0, 1, 4), (1, 2, 1), (0, 2, 2)):
                    shape=(slices, *cfg_shape[1:])
                    selected = SelectedRange(dict(st, shape=shape, start=start, factor=factor), receipt)
                    E = np.zeros((P.shape[1], np.prod(shape, dtype=int)))
                    for i, (z,y,x) in enumerate(np.ndindex(cfg_shape)):
                        if start <= z < start+slices*factor:
                            E[i, np.ravel_multi_index(((z-start)//factor,y,x),shape)] = 1
                    x=rng.uniform(0, 1, E.shape[1]); u=rng.uniform(0, 1, E.shape[0])
                    np.testing.assert_allclose(selected.forward(x), P@E@x, rtol=2e-13, atol=1e-14)
                    np.testing.assert_allclose(selected.transpose(u), E.T@P.T@u, rtol=2e-13, atol=1e-14)
                    self.assertAlmostEqual(selected.forward(x)@u, x@selected.transpose(u), places=11)
                bad = json.loads(json.dumps(receipt))
                bad['kernels'][next(iter(bad['kernels']))]['sha256']='0'*64
                with self.assertRaisesRegex(ValueError,'stencil'):
                    SelectedRange(st, bad)
                bad['model']['materialMapSha256']='unsigned'
                (acq/'positron-range.json').write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,'frozen'):
                    range_receipt(st)
            self.assertGreater(np.max(np.abs(by_isotope[0]-by_isotope[1])), .01)


if __name__ == '__main__':
    unittest.main()
