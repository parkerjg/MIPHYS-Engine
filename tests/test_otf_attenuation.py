"""Compare detector-pair transmission against a fresh, independent saved V309 build."""
import base64
import gzip
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

RT = Path(__file__).resolve().parents[1] / 'runtime'
sys.path.insert(0, str(RT))
import miphys_ab6_inline as inline
import miphys_otf_pairs as pairs
from miphys_pair_attenuation_v309 import SavedAttenuationProjector
import otf_attenuation as ac
from miphys_projector_v2 import digest, save_json


class AttenuationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.saved = cls.root / 'reference'
        cls.plan = cls.root / 'pair-only'
        cls.scene = dict(scanner=dict(geometry=dict(type='ring', faceToFaceCm=3,
                detectorDepthCm=.4, ring=dict(blocks=8), segmentation=dict(
                mode='physical-crystals', axialBlockRings=1, miniBlocksTangential=1,
                miniBlocksAxial=1, crystalsPerMiniTangential=2, crystalsPerMiniAxial=2,
                crystalSizeTangentialMm=1, crystalSizeAxialMm=1))))
        path = cls.root / 'scene.json'
        save_json(path, cls.scene)
        subprocess.run([sys.executable, '-B', str(RT/'miphys_siddon_part1.py'),
            '--scene', str(path), '--matrix', '128', '128', '--transverse-fov-mm', '32', '32',
            '--native-slice-mm', '.25', '--projector-version', '2', '--saved-attenuation-version', '309',
            '--workers', '2', '--out', str(cls.saved)], check=True, timeout=180,
            env=dict(os.environ, MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1'))
        cfg = ac.load(cls.saved/'manifest.json')['configuration']
        cls.m = pairs.build(path, cfg, cls.plan)
        if cls.m['pairs'] != 448:
            raise AssertionError('Unexpected reference ring pair count')

    def compare(self, scene, voxel=None):
        folder = self.root / self._testMethodName
        folder.mkdir()
        q = dict(kind='acquisition', cache=str(self.saved), experiment=scene,
                 acquisitionPhysics=dict(attenuation=True), workers=2, nodes=1,
                 inlineAb6Version='experiment-ab6-inline-v2', savedAttenuationVersion=309,
                 selection=dict(slice_mm=.25, start_native=0, slices=8),
                 response='geometric-density-v1', _applicationRootV286=str(folder/'application'))
        if voxel:
            q['attenuationMap'] = voxel
        saved = SavedAttenuationProjector(q)
        expected = np.concatenate([saved.factors(ch) for ch in saved.chunks])
        self.assertLess(expected.min(), 1.)
        q.update(cache=str(self.plan), mergedProjectorV286=dict(onFlyPairs=True,
                 geometryManifestSha256=digest(self.plan/'manifest.json')),
                 sourceGzip=base64.b64encode(gzip.compress(
                     np.ones(self.m['imageShapeZYX'], '<f4').tobytes())).decode())
        save_json(folder/'request.json', q)
        inline.prepare(folder)
        q = ac.load(folder/'request.json')
        root = folder / ac.FOLDER
        ac.verify_factors(q, self.m, root)
        _, _, tasks = ac.read_factors(q, self.m, root)
        actual = np.concatenate([np.fromfile(root/f'factors/{i:06d}.f64', '<f8')
                                 for i in range(len(tasks))])
        np.testing.assert_array_equal(actual, expected)
        self.assertFalse((self.plan/'attenuation-geometry-v309').exists())
        self.assertFalse((root/'mu.f64').exists())
        self.assertFalse(any(self.plan.rglob('voxel.bin')))
        self.assertFalse(any(self.plan.rglob('geometric_probability.bin')))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            ac.read_factors(dict(q, onFlyAttenuationSha256='0'*64), self.m, root)
        payload = root / 'factors/000000.f64'
        x = payload.read_bytes()
        payload.write_bytes(bytes([x[0] ^ 1]) + x[1:])
        with self.assertRaisesRegex(ValueError, 'Invalid on-the-fly attenuation'):
            ac.verify_factors(q, self.m, root)

    def test_analytic(self):
        obj = dict(id='water', visible=True, roles=['attenuator'],
                   geometry=dict(type='box', sizeCm=dict(x=1.2, y=.8, z=.4)),
                   material=dict(mu511CmInv=.096), transform={})
        self.compare(dict(self.scene, scene=dict(objects=[obj])))

    def test_voxel(self):
        path = self.root / 'map.f32'
        np.random.default_rng(309).uniform(0., .18, size=(4, 17, 21)).astype('<f4').tofile(path)
        self.compare(self.scene, dict(contract='miphys-voxel-mu-v68', units='cm^-1',
                     dtype='float32-le', dims=[21,17,4], sha256=digest(path), path=str(path),
                     affineMm=[1,0,0,-10, 0,1,0,-8, 0,0,.5,-.75]))


if __name__ == '__main__':
    unittest.main()
