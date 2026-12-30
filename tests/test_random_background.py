"""Verify that a changed acquisition background cannot be reused."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / 'runtime'
sys.path[:0] = [str(TOOLS)]
from random_background import SavedRandoms


class SavedRandomBackgroundTest(unittest.TestCase):
    def test_mismatched_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            folder = parent / 'randoms-v104/background'
            folder.mkdir(parents=True)
            name = '0000-0001.npy'
            values = np.full((2, 2), 4.0)
            entry = dict(faces=[0, 1], file=name, shape=[2, 2], dataSha256=hashlib.sha256(values).hexdigest())
            manifest = dict(identity='run', units='expected random counts / exposureSeconds', blocks=[entry])
            raw = json.dumps(manifest).encode()
            audit = dict(contract='miphys-uncollided-singles-randoms-v104', enabled=True, model={'windowNs':4},
                         matchedRandomsVersion=1, geometrySha256='g', responseSha256='r', identity='run',
                         backgroundManifestSha256=hashlib.sha256(raw).hexdigest(), randomEquivalentRateSum=16.)
            (parent/'randoms-report.json').write_text(json.dumps(audit))
            (folder/'blocks.json').write_bytes(raw)
            request = dict(randomsModel=audit['model'], randomsBackgroundSha256=audit['backgroundManifestSha256'])
            plan = dict(dimensions=dict(faces=2, tangential=2, axial=1), geometryManifestSha256='g', responseManifestSha256='r')
            state = dict(acq=parent, r=request)
            np.save(folder/name, values)
            np.testing.assert_array_equal(dict(SavedRandoms(state,plan).blocks())[0,1], values)
            np.save(folder/name, values + 1)
            with self.assertRaisesRegex(ValueError, 'expectation'):
                list(SavedRandoms(state,plan).blocks())
            with self.assertRaisesRegex(ValueError, 'background'):
                SavedRandoms(state, dict(plan, responseManifestSha256='other'))
            (folder/'blocks.json').write_bytes(raw + b' ')
            with self.assertRaisesRegex(ValueError, 'manifest'):
                SavedRandoms(state,plan)
