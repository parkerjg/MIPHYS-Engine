"""Compare on-the-fly incident pairs with the original V2 Siddon builder."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime'))
import miphys_otf_pairs as otf
import miphys_siddon_part1 as siddon


def scanner():
    return dict(geometry='ring', faceToFaceCm=3, depthCm=.4, ringBlocks=8,
                segmentation=dict(mode='physical-crystals', axialBlockRings=1,
                                  miniBlocksTangential=1, miniBlocksAxial=1,
                                  crystalsPerMiniTangential=2, crystalsPerMiniAxial=3,
                                  crystalSizeTangentialMm=1., crystalSizeAxialMm=1.,
                                  crystalGapMm=.1))


def volume():
    return dict(grid=[12, 12, 8], fovMm=[26., 26., 4.], detectorsPerChunk=5)


def read_pairs(root, manifest):
    return np.concatenate([np.fromfile(root / p['folder'] / 'pairs.bin', dtype='<u4').reshape(-1, 2)
                           for p in manifest['chunks']])


def reference(c, cfg):
    """Use the existing V2 builder including its angular and exclusion rules."""
    with TemporaryDirectory() as tmp:
        config = dict(cfg, cylinderRadiusMm=2., cylinderLengthMm=1., views=8,
                      radialBins=12, displayRadiusMm=20.)
        previous = siddon.STATE
        try:
            siddon.init_worker(dict(scanner=c, cfg=config, batch=1024))
            start = 0
            stop = len(c['centers']) - 1
            path = Path(tmp) / 'original'
            siddon.build_chunk((start, stop, str(path)))
            return np.fromfile(path / 'pairs.bin', dtype='<u4').reshape(-1, 2)
        finally:
            siddon.STATE = previous


class PairPlanTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'weights'

    def compare(self, scene, cfg):
        m = otf.build(scene, cfg, self.root, workers=2)
        self.assertEqual(m['contract'], otf.CONTRACT)
        self.assertNotIn('step1Verification', m)
        self.assertEqual(m['entries'], 0)
        self.assertGreater(m['pairs'], 0)
        self.assertEqual({p.name for p in self.root.rglob('*.bin')}, {'pairs.bin'})
        self.assertEqual(otf.verify(self.root), m)
        actual = read_pairs(self.root, m)
        expected = reference(otf._scanner(scene), m['configuration'])
        np.testing.assert_array_equal(actual, expected)
        return m

    def test_full_order_and_determinism(self):
        m = self.compare(scanner(), volume())
        twin = self.root.parent / 'again'
        self.assertEqual(otf.build(scanner(), volume(), twin, workers=1), m)
        self.assertEqual((self.root / 'manifest.json').read_bytes(), (twin / 'manifest.json').read_bytes())
        self.assertEqual(otf.build(scanner(), volume(), twin), m)
        with self.assertRaisesRegex(ValueError, 'another scanner'):
            otf.build(scanner(), dict(volume(), centerMm=[.1, 0., 0.]), twin)

    def test_scanner_exclusions_ring_angle_and_offset_grid(self):
        acceptance = dict(mode='angle-and-ring', maxAngleDeg=6, maxRingDifference=1,
                          excludedPairs=[['05:1:1', '01:1:1']])
        scene = dict(scanner(), coincidence=dict(acceptance=acceptance))
        self.compare(scene, dict(volume(), fovMm=[8, 10, 1.8], centerMm=[4, 1, .8],
                                 maxObliquityDeg=14, maxRingDifference=2))

    def test_boundary_clipping_and_empty_chunks(self):
        cfg = dict(volume(), fovMm=[4., 7., .8], centerMm=[4., 2., -.6],
                   maxRingDifference=0, maxObliquityDeg=0, detectorsPerChunk=2)
        m = self.compare(scanner(), cfg)
        self.assertTrue(any(p['pairs'] == 0 for p in m['chunks']))

    def test_repair_only_damaged_files(self):
        scene = scanner()
        m = otf.build(scene, volume(), self.root)
        sha = siddon.sha(self.root / 'manifest.json')
        paths = [self.root / p['folder'] / 'pairs.bin' for p in m['chunks'] if p['pairs']]
        good = paths[2].stat()
        paths[0].unlink()
        paths[0].parent.rmdir()
        bad = paths[1].read_bytes()
        paths[1].write_bytes(bytes([bad[0] ^ 1]) + bad[1:])
        with self.assertRaisesRegex(ValueError, 'pair data'):
            otf.verify(self.root, sha)
        with self.assertRaisesRegex(ValueError, 'original scanner'):
            otf.ensure(self.root, sha, dict(scene, faceToFaceCm=4))
        self.assertFalse(paths[0].exists())
        self.assertEqual(otf.ensure(self.root, sha, scene, workers=2), m)
        self.assertEqual(otf.verify(self.root, sha), m)
        self.assertEqual(paths[1].read_bytes(), bad)
        self.assertEqual(good.st_mtime_ns, paths[2].stat().st_mtime_ns)
        self.assertEqual(good.st_ino, paths[2].stat().st_ino)

    def test_refuse_corrupt_metadata(self):
        otf.build(scanner(), volume(), self.root)
        path = self.root / 'manifest.json'
        sha = siddon.sha(path)
        original = path.read_bytes()
        path.write_bytes(original + b' ')
        with self.assertRaisesRegex(ValueError, 'manifest checksum'):
            otf.ensure(self.root, sha, scanner())
        path.write_bytes(original)
        angular = self.root / 'angular-distribution-v2.npz'
        angular.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'Invalid pair-plan input'):
            otf.ensure(self.root, sha, scanner())

    def test_refuse_mismatched_regeneration(self):
        m = otf.build(scanner(), volume(), self.root)
        path = self.root / 'manifest.json'
        bad = m['chunks'][0]
        damaged = self.root / bad['folder'] / 'pairs.bin'
        damaged.unlink()
        bad['files']['pairs.bin']['sha256'] = '0' * 64
        path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, 'Regenerated pairs differ'):
            otf.ensure(self.root, siddon.sha(path), scanner())
        self.assertFalse(damaged.exists())


if __name__ == '__main__':
    unittest.main()
