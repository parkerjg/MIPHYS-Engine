"""Job-local #12 verification and #8 equivalence with the matched singles estimator."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'runtime'))
sys.path.insert(0, str(REPO / 'examples'))
import make_fixture
import miphys_ab6_inline as inline
import miphys_array_store_v150 as arrays
import miphys_intrinsic_psf_v93 as psf
import miphys_otf_pairs as pairs
import miphys_randoms_v104 as randoms
from miphys_projector_v2 import digest, save_json
from miphys_scatter_pipeline_v94 import response_model
from otf_response import prepare_response
from types import SimpleNamespace


def directional(geometry):
    axes = dict(polarDeg=[0, 75], azimuthDeg=[0, 90, 180, 270], entryGrid=1)
    cells = []
    for t in range(3):
        for z in range(2):
            for polar, az in [(0, 0)] + [(75, a) for a in axes['azimuthDeg']]:
                cells.append(dict(position=[t, z], entry=[0, 0], polarDeg=polar, azimuthDeg=az,
                                  acceptance=.8, kernel=[
                                      dict(offset=[0, 0, 0], probability=.6),
                                      dict(offset=[0, 0, 1 - 2*z], probability=.2)]))
    model = dict(contract='miphys-empirical-detector-response-v109', mode='directional-v111',
                 referenceSurface='entrance', illuminationOrigin='entrance-v111', geometry=geometry,
                 axes=axes, cells=cells, windowKeV=[425, 650], resolutionPercent=12,
                 faces=16, axial=2, tangential=3)
    payload = json.dumps(model)
    return dict(contract=model['contract'], payload=payload,
                sha256=hashlib.sha256(payload.encode()).hexdigest())


def case(root, empirical):
    segmentation = dict(mode='physical-crystals', crystalSizeTangentialMm=3.,
                        crystalSizeAxialMm=3., miniBlocksTangential=1, crystalsPerMiniTangential=3,
                        axialBlockRings=1, miniBlocksAxial=1, crystalsPerMiniAxial=2)
    geometry = dict(type='ring', faceToFaceCm=5, detectorDepthCm=1, axialLengthCm=.6,
                    ring=dict(blocks=16), segmentation=segmentation)
    scene = dict(scanner=dict(geometry=geometry))
    scene_path = root / 'scene.json'
    save_json(scene_path, scene)
    cache = root / 'pairs'
    manifest = pairs.build(scene_path, dict(grid=[12,12,2], fovMm=[24.,24.,6.],
                                            maxObliquityDeg=90), cache)
    d = dict(version=286, geometryManifestSha256=digest(cache / 'manifest.json'))
    truth = np.zeros((2,12,12), dtype='<f4')
    truth[0, 3:9, 4:8] = 100
    q = dict(kind='acquisition', inlineAb6Version='experiment-ab6-inline-v2', cache=str(cache),
             sourceGzip=base64.b64encode(gzip.compress(truth.tobytes())).decode(),
             acquisitionPhysics=dict(empiricalDetector=empirical, countStatistics=True, randoms=True),
             response='geometric-density-v1', compactPipelineVersion=301, experiment=scene,
             matchedRandomsVersion=1, randomsModel=randoms.freeze(dict(sourceGrid=2), 2.5),
             countStatisticsModel=make_fixture.count_model(float(truth.sum())*12, True))
    if empirical:
        q['empiricalDetectorModel'] = directional(geometry)
        d = prepare_response(cache, scene_path, q['empiricalDetectorModel'], root / 'response')
    d['onFlyPairs'] = True
    q['mergedProjectorV286'] = d
    save_json(root / 'request.json', q)
    inline.prepare(root)
    return q, SimpleNamespace(root=cache, manifest=manifest)


class TestOtfBackground(unittest.TestCase):
    def parity(self, empirical):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q, op = case(root, empirical)
            self.assertTrue((root / 'ab6-background-ready').is_file())
            self.assertFalse((root / 'detector-readout').exists())
            self.assertFalse(any((root / 'pairs').rglob('voxel.bin')))
            # The old path has a primary readout. The same additive expectation
            # must be generated regardless of its presence or its values.
            reference = root / 'reference'
            readout = reference / 'detector-readout'
            readout.mkdir(parents=True)
            from miphys_scatter_pipeline_v94 import receipt
            np.save(readout / psf.block_name(0, 1), np.full((6,6), .25))
            save_json(readout / 'blocks.json', dict(contract=psf.CONTRACT, model=response_model(q),
                                                    blocks=[receipt(readout,0,1)]))
            np.save(reference / 'truth.npy', np.load(root / 'truth.npy'))
            legacy = randoms.acquisition(reference, q, op)
            current = inline.load(root / 'randoms-report.json')
            self.assertGreater(current['randomExpectedCounts'], 0)
            self.assertEqual(legacy['randomExpectedCounts'], current['randomExpectedCounts'])
            self.assertEqual(legacy['singlesStartCps'], current['singlesStartCps'])
            self.assertEqual(legacy['backgroundManifestSha256'], current['backgroundManifestSha256'])
            folder = Path('randoms-v104/background')
            block_list = inline.load(root / folder / 'blocks.json')['blocks']
            self.assertEqual(len(block_list), 120)
            for b in block_list:
                x = arrays.load(root / folder / b['file'])
                y = arrays.load(reference / folder / b['file'])
                self.assertEqual(x.tobytes(), y.tobytes())
            if empirical:
                model = q['empiricalDetectorModel']
                d = prepare_response(op.root, root / 'scene.json', model, root / 'response')
                self.assertEqual(q['mergedProjectorV286'], dict(d, onFlyPairs=True))
                with self.assertRaises(ValueError):
                    prepare_response(op.root, root / 'scene.json', dict(model, sha256='0'*64),
                                     root / 'response')
            arrays.invalidate()

    def test_geometric(self):
        self.parity(False)

    def test_directional(self):
        self.parity(True)


if __name__ == '__main__':
    unittest.main()
