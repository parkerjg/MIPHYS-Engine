"""Check a completed make_fixture.py run against dense NumPy projection and OSEM.

Uses the fixture's V2 weights and the production seeded counting stream. The
dense calculation is deliberately limited to this small geometric scanner.
Checks three saved iterations, plus all 24 subset results when traces exist.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime'))
from miphys_count_statistics_v96 import rng
from plan import digest


def load(path):
    return json.loads(path.read_bytes())


def check(root):
    weights = root / 'weights'
    acquisition = root / 'acquisition'
    readout = acquisition / 'readout'
    recon = root / 'recon'
    geometry = load(weights / 'manifest.json')
    blocks = load(readout / 'blocks.json')
    summary = load(recon / 'summary.json')
    if (not summary['complete'] or summary['completedUpdates'] != 24
            or summary['readoutSha'] != digest(readout / 'blocks.json')
            or summary['geometrySha'] != digest(weights / 'manifest.json')
            or summary['empiricalDetectorCorrection'] or not blocks['complete']):
        raise ValueError('Expected a completed geometric reconstruction of this fixture')

    config = geometry['configuration']
    if (config['grid'] != [12, 12, 2] or geometry['detectorCount'] != 96
            or geometry['pairs'] != 2000 or len(geometry['chunks']) != 1):
        raise ValueError('This dense check only supports the 96-crystal test fixture')
    chunk = weights / geometry['chunks'][0]['folder']
    pairs = np.fromfile(chunk / 'pairs.bin', '<u4').reshape(-1, 2)
    truth = np.load(acquisition / 'truth.npy', allow_pickle=False).ravel()
    voxel_volume = math.prod(config['fovMm']) / math.prod(config['grid'])
    matrix = np.zeros((len(pairs), truth.size))
    if geometry.get('contract') == 'miphys-otf-pair-plan-v1':
        # Independent scalar V2 implementation for the tiny test only.
        import miphys_siddon_part1 as siddon
        from miphys_projector_v2 import reference_row
        scanner = siddon.scanner(root/'scene.json')
        for row, (i, j) in enumerate(pairs):
            for voxel, weight in reference_row(scanner, config, int(i), int(j)).items():
                matrix[row, voxel] = weight * voxel_volume
    else:
        starts = np.fromfile(chunk / 'indptr.bin', '<u8').astype(np.int64)
        voxels = np.fromfile(chunk / 'voxel.bin', '<u4')
        probability = np.fromfile(chunk / 'geometric_probability.bin', '<f8')
        matrix[np.repeat(np.arange(len(pairs)), np.diff(starts)), voxels] = probability * voxel_volume


    model = load(acquisition / 'request.json')['countStatisticsModel']
    decay = math.log(2.) / model['nuclearData']['halfLifeSeconds']
    settings = model['settings']
    exposure = -math.expm1(-decay * settings['durationSeconds']) / decay * model['nuclearData']['positronYield']
    np.testing.assert_allclose(exposure, blocks['physicalCounts']['exposureSeconds'], rtol=2e-14)
    expected = np.zeros((96, 96))
    expected[pairs[:, 0], pairs[:, 1]] = (matrix @ truth) * exposure
    np.testing.assert_allclose(expected.sum(), blocks['physicalCounts']['expectedCounts'], rtol=2e-12)
    measured = np.zeros_like(expected)
    seen = set()
    for record in blocks['blocks']:
        a, b = record['faces']
        if not 0 <= a < b < 16 or (a, b) in seen:
            raise ValueError('Invalid detector face pair')
        seen.add((a, b))
        tile = np.s_[a*6:a*6+6, b*6:b*6+6]
        values = np.load(readout / record['file'], allow_pickle=False)
        if settings['poisson']:
            stream = rng(settings['seed'], 'faces:' + str([a, b]))
            np.testing.assert_array_equal(values, stream.poisson(expected[tile]))
        else:
            np.testing.assert_allclose(values, expected[tile], rtol=2e-12, atol=1e-12)
        measured[tile] = values
    if {(a // 6, b // 6) for a, b in zip(*np.nonzero(expected))} - seen:
        raise ValueError('Missing detector face blocks')
    np.testing.assert_allclose(measured.sum(), blocks['physicalCounts']['measuredCounts'], rtol=2e-12)

    # The reference uses raw counts and an exposure-scaled operator. The engine
    # instead divides the observed counts by exposure before projection.
    observed = measured[pairs[:, 0], pairs[:, 1]]
    matrix *= exposure
    subset = ((pairs // 6).sum(axis=1) // 2) % 8
    image = (matrix.sum(axis=0) > 0).astype(float)
    traces = (recon / 'sensitivities.npy').exists()
    if traces:
        saved_sens = np.load(recon / 'sensitivities.npy', allow_pickle=False)
        max_error = 0.
    for iteration in range(1, 4):
        for s in range(8):
            selected = subset == s
            h = matrix[selected]
            prediction = h @ image
            ratio = np.divide(observed[selected], prediction, out=np.zeros_like(prediction), where=prediction > 0)
            numerator = h.T @ ratio
            sensitivity = h.sum(axis=0)
            update = np.divide(numerator, sensitivity, out=np.ones_like(image), where=sensitivity > 0)
            image *= np.where(update == 0, 0.5, update)
            if traces:
                step = (iteration - 1) * 8 + s + 1
                actual = np.load(recon / f'update-{step:02d}.npy', allow_pickle=False)
                saved_num = np.load(recon / f'numerator-{step:02d}.npy', allow_pickle=False)
                # The runtime transfers predictions only for positive observations.
                rates = np.zeros_like(measured)
                rows = pairs[selected]
                rates[rows[:, 0], rows[:, 1]] = prediction / exposure
                rates[measured == 0] = 0
                reference = np.zeros_like(measured)
                with np.load(recon / f'prediction-{step:02d}.npz', allow_pickle=False) as record:
                    offset = 0
                    values = record['values']
                    for plane, a, b, n in record['keys']:
                        if plane != 0 or n != 36 or (a+b)//2 % 8 != s:
                            raise ValueError('Incorrect prediction tile or subset')
                        reference[a*6:a*6+6, b*6:b*6+6] = values[offset:offset+n].reshape(6, 6)
                        offset += n
                    if offset != values.size:
                        raise ValueError('Invalid prediction payload size')
                for saved, target in ((reference, rates), (saved_sens[s], sensitivity / exposure),
                                      (saved_num, numerator / exposure), (actual, image)):
                    np.testing.assert_allclose(saved, target, rtol=2e-11, atol=2e-12, equal_nan=False)
                max_error = max(max_error, np.max(np.abs(actual - image)))
        path = recon / f'iteration-{iteration:02d}.nii'
        actual = np.fromfile(path, dtype='<f8', offset=352)
        np.testing.assert_allclose(actual, image, rtol=2e-11, atol=2e-12, equal_nan=False)
        print(f'Iteration {iteration} maximum absolute error {np.max(np.abs(actual - image)):.4g}')
    if digest(path) != digest(recon / 'reconstruction.nii'):
        raise ValueError('Final reconstruction differs from iteration 3')
    if traces:
        print(f'24 updates checked including predictions, sensitivities and numerators. Maximum image error {max_error:.4g}')
    print(f"PASS {summary['mode']}, {observed.sum():.12g} coincidences, three OSEM image comparisons")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    check(parser.parse_args().fixture.resolve())
