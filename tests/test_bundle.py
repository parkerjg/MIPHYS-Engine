"""Exercise portable HD archive boundaries with synthetic, public input data."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from miphys import inputs
from miphys.bundle import unpack


def encode(obj):
    return json.dumps(obj, sort_keys=True).encode()


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'inputs'
        f = ROOT / 'examples/files'
        model = inputs.counts(inputs.source(f/'source.json'), inputs.acquisition(f/'acquisition.json'))
        src = json.loads((f/'source.json').read_bytes())
        array = io.BytesIO()
        np.save(array, np.asarray(src.pop('activity'), dtype='<f4'), allow_pickle=False)
        src.update(activity='activity.npy', activitySha256=digest(array.getvalue()),
                   rasterActivityBq=model['source']['rasterActivityBq'])
        self.src = src
        scene = {k: src[k] for k in ('grid', 'fovMm', 'centerMm')}
        scene.update(schema='miphys-scene-v1', attenuation=None)
        self.contents = {'activity.npy': array.getvalue(), 'source.json': encode(src),
                         'scene.json': encode(scene), 'scanner.json': (f/'scanner.json').read_bytes(),
                         'directional.json': (f/'directional.json').read_bytes(),
                         'acquisition.json': (f/'acquisition.json').read_bytes(),
                         'recon-01.json': (f/'recon-off.json').read_bytes(),
                         'recon-02.json': (f/'recon-on.json').read_bytes()}
        self.doc = dict(schema='miphys-hd-experiment-v1', strategy='onfly', engineVersion='0.6',
                        scanner='scanner.json', source='source.json', scene='scene.json',
                        acquisition='acquisition.json', reconstructions=['recon-01.json','recon-02.json'],
                        isotopeCatalogSha256=model['catalogSha256'], exposureSeconds=model['exposureSeconds'])

    def open(self, changed=None):
        items = self.contents.copy()
        items['experiment.json'] = encode(dict(self.doc, files={k:digest(v) for k,v in items.items()}))
        items['SHA256SUMS'] = ''.join(f'{digest(v)}  {k}\n' for k,v in items.items()).encode()
        items.update(changed or {})
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
            for name, data in items.items():
                z.writestr(name, data)
        with redirect_stdout(io.StringIO()):
            return unpack(buf, self.out)

    def test_valid_no_overwrite(self):
        self.assertEqual(self.open()['reconstructions'], ['recon-01.json', 'recon-02.json'])
        with self.assertRaises(FileExistsError):
            self.open()
        self.assertEqual((self.out/'activity.npy').read_bytes(), self.contents['activity.npy'])

    def test_integrity(self):
        for name in ('activity.npy', 'recon-02.json', 'directional.json', 'SHA256SUMS'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.open({name: b'x'})
            self.assertFalse(self.out.exists())

    def test_traversal_and_reference(self):
        with self.assertRaises(ValueError):
            self.open({'../other': b'x'})
        self.assertFalse((self.root/'other').exists())
        self.contents['source.json'] = encode(dict(self.src, activity='../other.npy'))
        with self.assertRaises(ValueError):
            self.open()

    def test_recipe_order_and_exposure(self):
        self.doc['reconstructions'].reverse()
        with self.assertRaises(ValueError):
            self.open()
        self.doc['reconstructions'].reverse()
        self.doc['exposureSeconds'] += 1
        with self.assertRaises(ValueError):
            self.open()

    def test_acquisition_only(self):
        del self.contents['recon-01.json'], self.contents['recon-02.json']
        self.doc['reconstructions'] = []
        self.assertEqual(self.open()['reconstructions'], [])
