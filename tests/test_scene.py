"""Verify independent, resolved HD scene files without a scheduler or MPI."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'runtime')]
from miphys import acquire, inputs, runner
from cli import plan
from build import verify

EXAMPLES = ROOT/'examples/files'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SceneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root/'run'
        self.sp = self.root/'source.json'
        self.gp = self.root/'scene'/'scene.json'
        self.gp.parent.mkdir()
        self.src = json.loads((EXAMPLES/'source.json').read_bytes())
        self.scene = {k: self.src[k] for k in ('grid', 'fovMm', 'centerMm')}
        self.scene.update(schema='miphys-scene-v1', attenuation=None,
                          provenance=dict(objects=[dict(positionCm=[1.2, 2.3, 3.4])]))
        self.raster = self.root/'activity.npy'
        self.mu = self.gp.parent/'mu.npy'
        self.array = np.array(self.src['activity'], dtype='<f4')
        np.save(self.raster, self.array)
        np.save(self.mu, np.full_like(self.array, 0.096))
        self.src.update(activity='activity.npy', activitySha256=sha(self.raster),
                        fullSourceActivityBq=22440., rasterActivityBq=22440.,
                        normalization='voxel-activity')
        self.attenuation = {'values': 'mu.npy', 'units': 'cm^-1', 'sha256': sha(self.mu)}
        self.settings = EXAMPLES/'acquisition.json'
        self.recipes = [EXAMPLES/'recon-off.json', EXAMPLES/'recon-on.json']
        self.scanner = EXAMPLES/'scanner.json'

    def write(self):
        self.sp.write_text(json.dumps(self.src))
        self.gp.write_text(json.dumps(self.scene))

    def load(self):
        self.write()
        return inputs.source(self.sp, scene_path=self.gp)

    def test_independent_paths_and_resolved_placement(self):
        self.scene['attenuation'] = self.attenuation
        self.scene['centerMm'] = self.src['centerMm'] = [5, 4.5, -1]
        loaded = self.load()
        np.testing.assert_array_equal(loaded['activity'], self.array.astype('<f8'))
        np.testing.assert_array_equal(loaded['attenuation'], np.load(self.mu))
        self.assertEqual(loaded['centerMm'], [5, 4.5, -1])
        self.assertEqual(loaded['sceneSha256'], sha(self.gp))
        self.assertEqual(loaded['sourceSha256'], sha(self.sp))
        original = loaded['sceneSha256']
        self.scene.pop('provenance')
        self.assertNotEqual(self.load()['sceneSha256'], original)
        self.src['attenuation'] = self.scene['attenuation']
        with self.assertRaisesRegex(ValueError, 'only in the scene'):
            self.load()

    def test_invalid_placement_or_medium(self):
        original = self.scene
        for bad in (dict(grid=[12, 2, 12]), dict(centerMm=[0, 1, 0]),
                    dict(fovMm=[24, 24, 5.99]), dict(attenuation=False),
                    dict(provenance=[]), dict(unknown=False),
                    dict(attenuation=dict(self.attenuation, units='mm^-1'))):
            self.scene = dict(original, **bad)
            with self.assertRaises(ValueError):
                self.load()

    def test_payload_integrity(self):
        np.save(self.raster, np.asfortranarray(self.array))
        with self.assertRaisesRegex(ValueError, 'activity file checksum'):
            self.load()
        self.src['activitySha256'] = sha(self.raster)
        self.assertTrue(self.load()['activity'].flags.c_contiguous)
        self.scene['attenuation'] = dict(self.attenuation, sha256='a'*64)
        with self.assertRaisesRegex(ValueError, 'attenuation file checksum'):
            self.load()
        self.scene['attenuation'] = None
        self.src['activity'] = self.array.tolist()
        with self.assertRaisesRegex(ValueError, 'external'):
            self.load()
        self.src['activitySha256'] = None
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.load()

    def test_conservation_and_randoms(self):
        self.src['fullSourceActivityBq'] = 30000.
        loaded = self.load()
        counts = inputs.counts(loaded, inputs.acquisition(EXAMPLES/'acquisition-basic.json'))
        self.assertEqual(counts['source']['fullSourceActivityBq'], 30000.)
        self.assertEqual(counts['source']['rasterActivityBq'], 22440.)
        self.assertEqual(counts['source']['normalization'], 'voxel-activity')
        with self.assertRaisesRegex(ValueError, 'complete emitting source'):
            inputs.counts(loaded, inputs.acquisition(self.settings))
        original = self.src
        for bad in (dict(fullSourceActivityBq=100.), dict(rasterActivityBq=22330.),
                    dict(normalization='wrong'), dict(rasterActivityBq=False),
                    dict(fullSourceActivityBq=None)):
            self.src = dict(original, **bad)
            with self.assertRaises(ValueError):
                self.load()

    def test_file_plan_binds_both_inputs_without_truth(self):
        self.write()
        args = SimpleNamespace(output=self.out, scene=self.gp, source=self.sp, scanner=self.scanner,
                               settings=self.settings, recon=self.recipes, strategy='onfly', projector=None,
                               memory_gib=8, ranks_per_node=2, nodes=1, check=False)
        config = runner.prepare(args, True, plan, verify())
        self.assertEqual(len(config['stages']), 3)
        for name in ('request.json', 'ab6/file-inputs.json'):
            record = json.loads((self.out/name).read_bytes())
            self.assertEqual(record['sceneSha256'], sha(self.gp))
            self.assertEqual(record['sourceSha256'], sha(self.sp))
            self.assertEqual(record['nativeActivitySha256'],
                             hashlib.sha256(self.array.astype('<f8')).hexdigest())
            self.assertNotIn('sourceGzip', record)
        self.assertFalse((self.out/'truth.npy').exists())

    def test_api_and_cli_preflight(self):
        self.write()
        self.assertIsNone(acquire(scene=self.gp, source=self.sp, scanner=self.scanner,
                                  settings=self.settings, recon=self.recipes,
                                  output=self.out, ranks=2, check=True))
        self.scene['centerMm'] = [0, 0, 2]
        self.write()
        result = subprocess.run([sys.executable, ROOT/'acquisition.py', '--scene', self.gp,
                                 '--source', self.sp, '--scanner', self.scanner,
                                 '--settings', self.settings, '--check', '--output', self.out],
                                text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('disagree on centerMm', result.stderr)
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
