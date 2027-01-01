"""A frozen attenuation image has its own voxel centres in scanner coordinates."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from miphys import inputs
from miphys_pair_attenuation_v309 import rasterize
from miphys_voxel_attenuation_v68 import VoxelTransmission


class AttenuationGrid(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mu = np.array([[[.01, .02, .03], [.04, .05, .06]]], dtype='<f4')
        path = self.root / 'attenuation.npy'
        np.save(path, self.mu)
        # X centres 1, 2 and 3 mm. Y decreases from +1 to -1 mm.
        self.map = dict(units='cm^-1', values=path.name, dims=[3, 2, 1],
                        affineMm=[1, 0, 0, 1, 0, -2, 0, 1, 0, 0, 3, 0],
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def scene(self, spec):
        path = self.root / 'scene.json'
        path.write_text(json.dumps(dict(schema='miphys-scene-v1', attenuation=spec,
                                        grid=[2, 2, 1], fovMm=[2, 4, 3], centerMm=[1.5, 0, 0])))
        return inputs.scene(path)

    def test_independent_affine_and_detector_coverage(self):
        scene = self.scene(self.map)
        self.assertEqual(scene['grid'], [2, 2, 1])
        np.testing.assert_array_equal(scene['attenuation'], self.mu)
        frozen = inputs.freeze_attenuation(scene, self.root)
        self.assertEqual(frozen['dims'], self.map['dims'])
        self.assertEqual(frozen['affineMm'], self.map['affineMm'])
        self.assertEqual(Path(frozen['path']).read_bytes(), self.mu.tobytes())
        self.assertEqual(frozen['sha256'], hashlib.sha256(self.mu.tobytes()).hexdigest())

        # The primary projector samples the padded detector domain. Column x=3
        # is outside the emission volume and must still attenuate the rays.
        (self.root / 'manifest.json').write_text('{}')
        request = dict(response='geometric-density-v1', experiment={}, attenuationMap=frozen)
        grid = dict(dims=[5, 4, 1], lowMm=[-.5, -4, -1.5], spacingMm=[1, 2, 3])
        out = self.root / 'mu.f64'
        rasterize(self.root, request, dict(grid=grid), out, lambda *args: None)
        expected = np.zeros((4, 5))
        expected[1:3, 1:4] = self.mu[0, ::-1].astype(float) / 10
        np.testing.assert_array_equal(np.fromfile(out, '<f8').reshape(4, 5), expected)

        # Singles integrate the original map along the full detector segment.
        transmission = VoxelTransmission(frozen['path'], frozen, in_memory=True)
        start = np.array([[-1., -1, 0], [-1., 1, 0], [-1., 3, 0]])
        actual = transmission(start, start + [6, 0, 0])
        np.testing.assert_allclose(actual, np.exp(-expected[1:].sum(axis=1)), rtol=1e-13)

    def test_legacy_scene_uses_emission_grid(self):
        scene = self.scene(dict(units='cm^-1', values=self.mu[:, :, :2].tolist()))
        frozen = inputs.freeze_attenuation(scene, self.root)
        self.assertEqual(frozen['dims'], scene['grid'])
        self.assertEqual(frozen['affineMm'], [1, 0, 0, 1, 0, 2, 0, -1, 0, 0, 3, 0])

    def test_matching_shape_does_not_override_explicit_placement(self):
        spec = dict(units='cm^-1', values=self.mu[:, :, :2].tolist(), dims=[2, 2, 1],
                    affineMm=self.map['affineMm'])
        for field in ('dims', 'affineMm'):
            with self.subTest(missing=field), self.assertRaises(ValueError):
                self.scene({k: v for k, v in spec.items() if k != field})
        scene = self.scene(spec)
        path = self.root / 'source.json'
        path.write_text(json.dumps(dict(schema='miphys-source-v1', isotope='f18', units='Bq/mm3',
                                        referenceTime='scan-start', activity=[[[1, 0], [0, 0]]],
                                        grid=scene['grid'], fovMm=scene['fovMm'], centerMm=scene['centerMm'])))
        source = inputs.source(path, scene_path=self.root / 'scene.json')
        frozen = inputs.freeze_attenuation(source, self.root)
        self.assertEqual(frozen['affineMm'], spec['affineMm'])

    def test_invalid_map_geometry_and_payload(self):
        affine = self.map['affineMm']
        for fields in (dict(dims=[3, 2]), dict(dims=[3, 2, 0]), dict(dims=[3, 2, True]),
                       dict(dims=[2, 3, 1]), dict(dims=[67108865, 1, 1]),
                       dict(affineMm=affine[:-1]), dict(affineMm=[0] * 12),
                       dict(affineMm=[float('inf'), *affine[1:]]),
                       dict(units='mm^-1'), dict(sha256='0' * 64)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.scene(dict(self.map, **fields))

    def test_curved_support_in_primary_and_singles(self):
        support = dict(type='curved-slab', sizeCm=[49, 1, 381], centerCm=[0, -20.5, 0],
                       mu511CmInv=.0969, sagittaCm=4, segmentCount=49)
        scene = self.scene(dict(self.map, support=support))
        obj = scene['attenuationSupport']
        self.assertIn('attenuator', obj['roles'])
        frozen = inputs.freeze_attenuation(scene, self.root)
        shapes = sorted(frozen['additionalShapes'], key=lambda s: s['center'][0])
        self.assertEqual(len(shapes), 49)
        np.testing.assert_allclose(shapes[24]['center'], [0, -205, 0])
        np.testing.assert_allclose(shapes[24]['half'], [5, 5, 1905])
        self.assertGreater(shapes[0]['center'][1], shapes[24]['center'][1])

        # The central slab is present in the primary operator, with no
        # contribution from the curved edge at the same height.
        (self.root / 'manifest.json').write_text('{}')
        request = dict(response='geometric-density-v1', experiment=dict(scene=dict(objects=[obj])),
                       attenuationMap=frozen)
        grid = dict(dims=[2, 1, 1], lowMm=[-110, -210, -1.5], spacingMm=[220, 10, 3])
        out = self.root / 'mu.f64'
        rasterize(self.root, request, dict(grid=grid), out, lambda *args: None)
        np.testing.assert_allclose(np.fromfile(out, '<f8'), [.0969 / 10, 0])

        # Three vertical rays cross both media, only the table at a seam,
        # and neither. A seam must contribute exactly one slab.
        start = np.array([[2., -240, 0], [5., -240, 0], [300., -240, 0]])
        transmission = VoxelTransmission(frozen['path'], frozen, in_memory=True)
        tau = .2 * self.mu[0, :, 1].sum(dtype=float)
        np.testing.assert_allclose(transmission(start, start + [0, 244, 0]),
                                   np.exp([-tau - .0969, -.0969, 0]), rtol=1e-13)

    def test_box_support_and_separation(self):
        box = dict(type='box', sizeCm=[12, 1, 30], centerCm=[1, -3, 0], mu511CmInv=.1)
        overlap = dict(box, centerCm=[1, 0, 0])
        with self.assertRaises(ValueError):
            inputs.freeze_attenuation(self.scene(dict(self.map, support=overlap)), self.root)
        self.assertFalse((self.root / 'attenuation.f32').exists())
        frozen = inputs.freeze_attenuation(self.scene(dict(self.map, support=box)), self.root)
        shape, = frozen['additionalShapes']
        np.testing.assert_allclose(shape['center'], [10, -30, 0])
        np.testing.assert_allclose(shape['half'], [60, 5, 150])
        self.assertAlmostEqual(shape['mu'], .01)

    def test_invalid_support(self):
        box = dict(type='box', sizeCm=[12, 1, 30], centerCm=[1, -3, 0], mu511CmInv=.1)
        for change in (dict(type='unknown'), dict(sizeCm=[12, 0, 30]), dict(centerCm=[0, 1]),
                       dict(mu511CmInv=-1), dict(type='curved-slab', sagittaCm=6, segmentCount=49),
                       dict(type='curved-slab', sagittaCm=1, segmentCount=2)):
            with self.subTest(fields=change), self.assertRaises(ValueError):
                self.scene(dict(self.map, support=dict(box, **change)))
        with self.assertRaises(ValueError):
            self.scene(dict(units='cm^-1', values=self.mu[:, :, :2].tolist(), support=box))

    def contact_scene(self, top=-1.75, exterior=.0001):
        # A flat 1 mm support enters the bottom of the 2 mm cells by
        # 0.25 mm. One column is exterior gas, the next contains material.
        box = dict(type='box', sizeCm=[.3, .1, .3], centerCm=[.2, (top-.5)/10, 0], mu511CmInv=.12)
        return dict(attenuationSupport=inputs._support(box),
                    attenuationGeometry=dict(dims=[3, 2, 1], affineMm=self.map['affineMm']),
                    attenuation=np.array([[[.02]*3, [exterior, .11, .11]]], dtype='<f4'))

    def test_contact_is_explicit_and_checks_solid_depth(self):
        scene = self.contact_scene()
        with self.assertRaisesRegex(ValueError, 'intersects'):
            inputs.attenuation_descriptor(scene, self.root)
        for bg in (0., .11, float('nan'), -1., .00010001):
            with self.subTest(bg=bg), self.assertRaises(ValueError):
                inputs.attenuation_descriptor(dict(scene, supportBackgroundCmInv=bg), self.root)
        for top in (-1., -.9, 0., 1.5):
            with self.subTest(top=top), self.assertRaisesRegex(ValueError, 'foreground'):
                inputs.attenuation_descriptor(dict(self.contact_scene(top), supportBackgroundCmInv=.0001), self.root)
        rotated = self.contact_scene()
        rotated['attenuationGeometry']['affineMm'] = [1,.1,0,1,0,-2,0,1,0,0,3,0]
        with self.assertRaisesRegex(ValueError, 'axis-aligned'):
            inputs.attenuation_descriptor(dict(rotated, supportBackgroundCmInv=.0001), self.root)
        self.assertFalse((self.root/'attenuation.f32').exists())

    def test_contact_keeps_material_and_replaces_exterior_once(self):
        scene = dict(self.contact_scene(), supportBackgroundCmInv=.0001)
        m = inputs.freeze_attenuation(scene, self.root)
        self.assertEqual(m['supportContact']['maxContactMm'], .25)
        self.assertEqual(m['supportContact']['retainedMaterialMm3'], 1.5)
        self.assertEqual(m['supportContact']['displacedBackgroundMm3'], .75)
        self.assertEqual(Path(m['path']).read_bytes(), scene['attenuation'].tobytes())
        (self.root/'manifest.json').write_text('{}')
        req = dict(response='geometric-density-v1', attenuationMap=m,
                   experiment=dict(scene=dict(objects=[scene['attenuationSupport']])))
        out = self.root/'mu.bin'
        grid = dict(dims=[3,1,1], lowMm=[.5,-2.,-.5], spacingMm=[1.,.25,1.])
        desc = rasterize(self.root, req, dict(grid=grid), out, lambda *a: None)
        air, wall = scene['attenuation'][0,1,:2].astype(float)
        upper = float(scene['attenuation'][0,0,0])
        np.testing.assert_array_equal(np.fromfile(out,'<f8'), np.array([.12,wall,wall])/10.)
        # The table completely displaces overlapping exterior gas. The
        # foreground cell keeps its full thickness, leaving 0.75 mm of table.
        a = np.array([[1.,-3.,0.],[2.,-3.,0.],[5.,-3.,0.]])
        b = a+[0.,6.,0.]
        expected = np.exp(-np.array([.12+1.75*air+2*upper, .75*.12+2*wall+2*upper, 0])/10.)
        for src in (m, desc['voxelMap']):
            op = VoxelTransmission(m['path'], src, in_memory=True)
            np.testing.assert_allclose(op(a,b), expected, rtol=1e-14)
            np.testing.assert_allclose(op(b,a), expected, rtol=1e-14)


if __name__ == '__main__':
    unittest.main()
