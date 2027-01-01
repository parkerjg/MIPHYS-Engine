"""Exercise independent file interfaces without MPI, website access or saved projectors."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runtime')]
from miphys import inputs


class FileInputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'documents'
        shutil.copytree(ROOT / 'examples/files', self.root)

    def read(self, name):
        return json.loads((self.root / name).read_text())

    def write(self, name, value):
        p = self.root / name
        p.write_text(json.dumps(value))
        return p

    def test_scanner_calibration(self):
        doc = self.read('scanner.json')
        scan = inputs.scanner(self.root / 'scanner.json')
        self.assertEqual(scan['dimensions'], dict(faces=16, axial=2, tangential=3, entryGrid=1))
        doc['calibration'] = 'frozen.json'
        self.write('frozen.json', scan['model'])
        p = self.write('scanner.json', doc)
        self.assertEqual(inputs.scanner(p)['sha256'], scan['sha256'])
        self.write('frozen.json', dict(scan['model'], sha256='0'*64))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            inputs.scanner(p)
        doc.pop('calibration')
        doc['geometry']['ring']['blocks'] = 20
        doc['acceptance'] = dict(mode='angle-and-ring', maxAngleDeg=45, maxRingDifference=1,
                                 excludedPairs=[['01:1:1', '12:1:2']])
        edited = inputs.scanner(self.write('scanner.json', doc))
        self.assertIsNone(edited['model'])
        self.assertEqual(edited['dimensions']['faces'], 20)
        self.assertNotEqual(edited['sha256'], scan['sha256'])

    def test_calibration_coverage_and_probability(self):
        original = self.read('directional.json')
        changed = self.read('directional.json')
        changed['geometry']['faceToFaceCm'] += .25
        bad = self.read('directional.json')
        bad['cells'][0]['kernel'][0]['probability'] = 0.7
        for model in (changed, bad, dict(original, cells=original['cells'][:-1])):
            self.write('directional.json', model)
            with self.assertRaises(ValueError):
                inputs.scanner(self.root / 'scanner.json')

    def test_volume_zyx_native_precision_and_mu(self):
        s = self.read('source.json')
        array = np.arange(24).reshape(2, 3, 4) + 0.123456789123
        np.save(self.root / 'activity.npy', np.asfortranarray(array))
        np.save(self.root / 'mu.npy', np.full_like(array, 0.096))
        s.update(activity='activity.npy', grid=[4, 3, 2], fovMm=[4, 6, 8],
                 centerMm=[2, 4, 6], attenuation=dict(units='cm^-1', values='mu.npy'))
        loaded = inputs.source(self.write('volume.json', s))
        np.testing.assert_array_equal(loaded['activity'], array)
        self.assertTrue(loaded['activity'].flags.c_contiguous)
        frozen = inputs.freeze_attenuation(loaded, self.root)
        data = Path(frozen['path']).read_bytes()
        self.assertEqual(frozen['sha256'], hashlib.sha256(data).hexdigest())
        self.assertEqual(data, np.full_like(array, 0.096, dtype='<f4').tobytes())
        self.assertEqual(frozen['affineMm'], [1, 0, 0, .5, 0, 2, 0, 2, 0, 0, 4, 4])
        with self.assertRaises(FileExistsError):
            inputs.freeze_attenuation(loaded, self.root)

    def test_invalid_activity(self):
        s = self.read('source.json')
        for values in ([True], [math.inf], [-1], [0], [1+2j], ['invalid'], [None]):
            np.save(self.root / 'bad.npy', np.array(values).reshape(1, 1, 1))
            with self.assertRaises(ValueError):
                inputs.source(self.write('bad.json', dict(s, grid=[1, 1, 1], activity='bad.npy')))
        for invalid in (dict(grid=[2, 12, 12]), dict(centerMm=[0, 1]),
                        dict(isotope='example'), dict(units='Bq/voxel'),
                        dict(referenceTime='end'), dict(activity=[[[False]]], grid=[1, 1, 1])):
            with self.assertRaises(ValueError):
                inputs.source(self.write('bad.json', dict(s, **invalid)))

    def test_physical_counts_and_randoms(self):
        q = inputs.acquisition(self.root / 'acquisition.json')
        self.assertEqual(q['randoms']['windowNs'], 2.5)
        s = inputs.source(self.root / 'source.json')
        m = inputs.counts(s, q)
        self.assertEqual(m['source']['rasterActivityBq'], 22440.)
        self.assertAlmostEqual(m['exposureSeconds'], 57.956822053521286)
        self.assertFalse(m['settings']['poisson'])
        basic = inputs.acquisition(self.root / 'acquisition-basic.json')
        self.assertIsNone(basic['randoms'])
        changed = inputs.counts(dict(s, isotope='c11'), dict(basic, durationSeconds=120, poisson=True))
        self.assertNotEqual(m['exposureSeconds'], changed['exposureSeconds'])
        self.assertTrue(changed['settings']['poisson'])

    def test_settings_validation(self):
        doc = self.read('acquisition.json')
        for invalid in (dict(seed=-1), dict(durationSeconds=0), dict(poisson=1),
                        dict(empiricalDetector='true'), dict(randoms=True), dict(attenuation=None),
                        dict(randoms=dict(windowNs=0)), dict(maxRingDifference=True),
                        dict(maxObliquityDeg=91), dict(nonsense=3)):
            with self.assertRaises(ValueError):
                inputs.acquisition(self.write('bad.json', dict(doc, **invalid)))
        bad = self.root / 'bad.json'
        bad.write_text('{"schema":"miphys-source-v1","schema":"miphys-source-v1"}')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            inputs.source(bad)

    def test_recipe_validation(self):
        self.assertTrue(inputs.reconstruction(self.root / 'recon-on.json')['corrections']['empiricalDetector'])
        self.assertFalse(inputs.reconstruction(self.root / 'recon-off.json')['corrections']['empiricalDetector'])
        doc = self.read('recon-on.json')
        for s in (1, 2, 4, 8):
            recipe = dict(doc, iterations=2, subsets=s)
            self.assertEqual(inputs.reconstruction(self.write('valid.json', recipe))['subsets'], s)
        for invalid in (dict(iterations=0), dict(iterations=True), dict(iterations=1.5),
                        dict(subsets=3), dict(subsets=0), dict(subsets=True), dict(algorithm='other'),
                        dict(corrections={}), dict(corrections=dict(doc['corrections'], scatter='yes'))):
            with self.assertRaises(ValueError):
                inputs.reconstruction(self.write('bad.json', dict(doc, **invalid)))


if __name__ == '__main__':
    unittest.main()
