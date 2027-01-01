"""Standalone material-field, kernel identity and validation tests."""
from pathlib import Path
import hashlib
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from miphys import source_models as sm


class SourceInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(output=self.root/'out', scene=self.root/'scene.json', source=None)
        self.field = dict(labels=1, materials=[dict(label=1, catalogMaterial='water')])
        self.grid = dict(grid=[4, 3, 2], fovMm=[12., 9., 6.], centerMm=[0., 0., 0.])
        self.src = dict(self.grid, materialField=self.field, isotope='f18', activity=np.ones((2, 3, 4)))
        self.q = dict(nativeGrid=self.grid, acquisitionPhysics={}, experiment=dict(scanner=dict(
            geometry=dict(faceToFaceCm=80., detectorDepthCm=2.))))

    def configure(self, **spec):
        sm.configure(self.q, {}, spec, self.src, {}, self.args)
        self.assertFalse(self.args.output.exists())

    def test_catalog_and_grid_checks(self):
        labels = np.ones((2, 3, 4), dtype='<u2')
        labels[:, :, :2] = 2
        np.save(self.root/'region.npy', labels)
        self.field['materials'].append(dict(label=2, catalogMaterial='pmma'))
        self.field.update(labels='region.npy', sha256=hashlib.sha256(labels).hexdigest())
        self.configure(positronRange=True, nonCollinearity=True)
        self.assertEqual(self.q['positronRangeModel']['kernels'].keys(), {'1', '2'})
        self.assertEqual(self.q['nonCollinearityModel']['kernels']['2']['libraryMaterial'], 'pmma')
        self.args.output.mkdir()
        sm.publish(self.q, self.src, self.args.output)
        sm.enrich(self.q, {}, self.args.output, self.args)
        data = self.args.output/'materials.u16'
        self.assertEqual(data.read_bytes(), labels.tobytes())
        labels[:, :, :2] = 1
        labels.tofile(data)
        with self.assertRaisesRegex(ValueError, 'checksum'):
            sm.enrich(self.q, {}, self.args.output, self.args)

    def test_water_reference_and_custom(self):
        del self.src['materialField']
        self.configure(nonCollinearity=dict(mode='water-reference'))
        model = self.q['nonCollinearityModel']
        self.assertEqual(model['kernels']['0']['components'][0]['angularFwhmDeg'], .5)
        self.assertEqual(model['effectiveDiameterMm'], 820.)
        self.assertNotIn('materialsModel', self.src)
        self.src['materialField'] = self.field
        self.configure(nonCollinearity=dict(mode='custom-widths', materialFwhmDeg={'label:1': .61}))
        kernel = self.q['nonCollinearityModel']['kernels']['1']
        self.assertAlmostEqual(kernel['spatialFwhmMm'], 205.*np.deg2rad(.61))
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            self.configure(nonCollinearity=dict(materialFwhmDeg={'label:1': .61, 'water': .4}))
        with self.assertRaisesRegex(ValueError, 'did not match'):
            self.configure(nonCollinearity=dict(materialFwhmDeg={'label:4': .61}))

    def test_unsupported_materials_and_vacuum(self):
        self.field['labels'] = 65535
        with self.assertRaisesRegex(ValueError, 'vacuum'):
            self.configure(positronRange=True)
        self.field['labels'] = 14
        with self.assertRaisesRegex(ValueError, 'Missing material'):
            self.configure(nonCollinearity=True)
        self.field['labels'] = 1
        self.field['materials'] = [dict(label=1, densityGcm3=1., massFractions={'C': .2, 'O': .3})]
        with self.assertRaisesRegex(ValueError, 'sum to one'):
            self.configure(positronRange=True)
        self.field['materials'][0]['massFractions']['O'] = .8
        self.configure(positronRange=True)
        with self.assertRaisesRegex(ValueError, 'No accepted Gaussian fit'):
            self.configure(nonCollinearity=True)

    def test_inconsistent_catalog_and_trailing_data(self):
        self.field['materials'][0].update(densityGcm3=4.)
        with self.assertRaisesRegex(ValueError, 'density disagree'):
            self.configure(positronRange=True)
        del self.field['materials'][0]['densityGcm3']
        self.field['labels'] = 'region.npy'
        with (self.root/'region.npy').open('wb') as stream:
            np.save(stream, np.ones((2, 3, 4), dtype='<u2'))
            stream.write(b'garbage')
        with self.assertRaisesRegex(ValueError, 'trailing data'):
            self.configure(positronRange=True)

    def test_adjoint_material_library(self):
        labels = np.ones((2, 3, 4), dtype='<u2')
        labels[0, :, :] = 2
        labels.tofile(self.root/'regions.u16')
        self.field['labels'] = 'regions.u16'
        self.field['materials'].append(dict(label=2, catalogMaterial='pmma'))
        self.configure(nonCollinearity=True)
        self.args.output.mkdir()
        sm.publish(self.q, self.src, self.args.output)
        model = sm.nc.operator(self.grid, self.q['nonCollinearityModel'])
        rng = np.random.default_rng(29)
        x, y = rng.random(labels.shape), rng.random(labels.shape)
        self.assertAlmostEqual(np.vdot(model.forward(x), y), np.vdot(x, model.transpose(y)), places=13)
        self.assertLess(model.forward(x).sum(), x.sum())


if __name__ == '__main__':
    unittest.main()
