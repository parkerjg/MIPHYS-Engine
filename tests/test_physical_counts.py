"""Expected counts, Poisson streams, detector storage and exposure normalization."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / 'runtime'
sys.path[:0] = [str(TOOLS)]
from acquire import count_block
from matched_readout import block_name, count_model, identity, observations, read_manifest


def source(poisson, seed=9601):
    catalog = (TOOLS / 'miphys_count_isotopes_v96.json').read_bytes()
    isotope = json.loads(catalog)['isotopes']['f18']
    decay = math.log(2) / isotope['halfLifeSeconds']
    duration = 101
    return dict(acquisitionPhysics=dict(countStatistics=True), countStatisticsModel=dict(
        contract='miphys-physical-counts-v96', settings=dict(durationSeconds=duration, poisson=poisson, seed=seed),
        isotope='f18', nuclearData=isotope, catalogSha256=hashlib.sha256(catalog).hexdigest(),
        exposureSeconds=isotope['positronYield'] * -math.expm1(-decay * duration) / decay,
        source=dict(contract='miphys-count-source-v96', inputUnits='Bq/mm3', referenceTime='scan-start')))


class CountReadout(unittest.TestCase):
    def test_per_face_sampling_and_batch_boundaries(self):
        rates = np.random.default_rng(91).uniform(0, 2, (258, 258))
        rates[0] = 0
        for poisson in (False, True):
            model = count_model(source(poisson))
            result, expected = count_block(rates.copy(), (2, 7), model)
            means = rates * model['exposureSeconds']
            self.assertEqual(expected, means.sum())
            if poisson:
                key = int.from_bytes(hashlib.sha256(b'miphys-v96|9601|faces:[2, 7]').digest()[:16], 'little')
                target = np.random.Generator(np.random.Philox(key=key)).poisson(means)
                self.assertEqual(result.dtype, np.dtype('<i8'))
                different, _ = count_block(rates.copy(), (2, 7), count_model(source(True, seed=1)))
                self.assertTrue(np.any(result != different))
            else:
                target = means
            np.testing.assert_array_equal(result, target)

    def test_values_read_once_in_rate_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for poisson in (False, True):
                q = source(poisson)
                model = count_model(q)
                st = dict(acq=folder, q=q)
                (folder/'request.json').write_text(json.dumps(q))
                plan = dict(geometryManifestSha256='g', responseManifestSha256='r', incidentPairs=1,
                            dimensions=dict(faces=2, axial=1, tangential=2))
                receipt = identity(st, plan)
                rates = np.array([[0., 1.], [4., .1]])
                measured, expected = count_block(rates.copy(), (0, 1), model)
                filename = block_name(0, 1)
                np.save(folder/filename, measured)
                value = measured.sum().item()
                stats = dict(expectedCounts=expected, measuredCounts=value, poisson=poisson, seed=9601,
                             durationSeconds=101, exposureSeconds=model['exposureSeconds'], isotope='f18',
                             units='coincidence counts')
                manifest = dict(contract=receipt['contract'], identity=receipt, complete=True,
                                positiveBins=int(np.count_nonzero(measured)), measuredSignal=value, physicalCounts=stats,
                                blocks=[dict(faces=[0,1], file=filename, dataSha256=hashlib.sha256(measured).hexdigest())])
                (folder/'blocks.json').write_text(json.dumps(manifest))
                actual = observations(folder, read_manifest(folder, st, plan))[(0,1)]
                np.testing.assert_array_equal(actual, measured / model['exposureSeconds'])
                np.testing.assert_array_equal(np.load(folder/filename), measured)
                # Old rate-only readouts, different seeds and altered count receipts cannot bind here.
                for key, replacement in [('contract', 'miphys-br200-matched-9x9-readout-v1'),
                                         ('physicalCounts', dict(stats, exposureSeconds=1))]:
                    (folder/'blocks.json').write_text(json.dumps(dict(manifest, **{key:replacement})))
                    with self.assertRaises(ValueError):
                        read_manifest(folder, st, plan)
                (folder/'blocks.json').write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    read_manifest(folder, dict(st, q=source(poisson, seed=75)), plan)
                np.save(folder/filename, measured + 1)
                with self.assertRaises(ValueError):
                    observations(folder, manifest)

    def test_acquisition_flag_and_calibration(self):
        self.assertIsNone(count_model(dict(acquisitionPhysics={})))
        q = source(True)
        for wrong in [dict(q, acquisitionPhysics={}), dict(q, countStatisticsModel=None),
                      dict(q, countStatisticsModel=dict(q['countStatisticsModel'], exposureSeconds=2))]:
            with self.assertRaises(ValueError):
                count_model(wrong)


if __name__ == '__main__':
    unittest.main()
