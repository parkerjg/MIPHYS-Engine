"""Optional two-rank #3/#8/#12 comparison with a fresh saved V309 reference.

Run python3 tests/qualify_otf_combined.py after building the Engine. Allow at
least 1 GiB of temporary disk. This 576-crystal synthetic ring tests expected
counts with #8 corrected in both reconstructions, #3 and #12 together OFF/ON.
The saved geometry builder enforces its usual 20% compact-storage budget.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

from qualify_otf_background import (digest, inline, make_fixture, np, run, save_json)
import miphys_otf_pairs as pairs
import miphys_projector_v2 as v2


def directional(geometry):
    axes = dict(polarDeg=[0, 75], azimuthDeg=[0, 90, 180, 270], entryGrid=1)
    cells = []
    for t in range(3):
        for z in range(12):
            for polar, az in [(0, 0)] + [(75, a) for a in axes['azimuthDeg']]:
                cells.append(dict(position=[t, z], entry=[0, 0], polarDeg=polar, azimuthDeg=az,
                                  acceptance=.8, kernel=[
                                      dict(offset=[0, 0, 0], probability=.6),
                                      dict(offset=[0, 0, 1 - 2*(z % 2)], probability=.2)]))
    model = dict(contract='miphys-empirical-detector-response-v109', mode='directional-v111',
                 referenceSurface='entrance', illuminationOrigin='entrance-v111', geometry=geometry,
                 axes=axes, cells=cells, windowKeV=[425, 650], resolutionPercent=12,
                 faces=16, axial=12, tangential=3)
    payload = json.dumps(model)
    return dict(contract=model['contract'], payload=payload,
                sha256=hashlib.sha256(payload.encode()).hexdigest())


def fixture(root, mode, expected):
    acq = root / 'acquisition'
    first = acq / 'ab6'
    first.mkdir(parents=True)
    seg = dict(mode='physical-crystals', crystalSizeTangentialMm=3.0, crystalSizeAxialMm=3.0,
               miniBlocksTangential=1, crystalsPerMiniTangential=3, axialBlockRings=1,
               miniBlocksAxial=1, crystalsPerMiniAxial=12)
    geometry = dict(type='ring', faceToFaceCm=5, detectorDepthCm=1,
                    axialLengthCm=3.6, ring=dict(blocks=16), segmentation=seg)
    scene = dict(scanner=dict(geometry=geometry))
    source, weights = root / 'scene.json', root / 'weights'
    make_fixture.atomic(source, scene)
    if mode == 'onfly':
        pairs.build(source, dict(grid=[48, 48, 24], fovMm=[24, 24, 36], nativeSliceMm=1.5,
                                maxObliquityDeg=90, detectorsPerChunk=576), weights)
        pairs.verify(weights)
    else:
        subprocess.run([
            sys.executable, make_fixture.RUNTIME / 'miphys_siddon_part1.py', '--scene', source,
            '--matrix', '48', '48', '--transverse-fov-mm', '24', '24',
            '--native-slice-mm', '1.5', '--projector-version', '2',
            '--saved-attenuation-version', '309', '--max-obliquity-deg', '90',
            '--detectors-per-chunk', '576', '--workers', '2', '--out', weights
        ], check=True, env=dict(os.environ, MPLBACKEND='Agg'))
        v2.verify_projector(weights, source)

    manifest = weights / 'manifest.json'
    inventory = inline.load(manifest)
    chunk, = inventory['chunks']
    total = inventory['pairs']
    config = inventory['configuration']
    if total != 72000 or config['grid'] != [48, 48, 24]:
        raise ValueError('Unexpected combined qualification geometry')
    segment = dict(chunk=0, offset=0, path=str(weights / chunk['folder'] / 'pairs.bin'),
                   rows=total, sha256=chunk['files']['pairs.bin']['sha256'])
    descriptor = dict(geometryManifestSha256=digest(manifest))
    if mode == 'onfly':
        descriptor.update(onFlyPairs=True)
    save_json(first / 'scanner-plan.json', dict(
        geometry=str(weights), geometryManifestSha256=digest(manifest),
        responseManifestSha256=None, compact=None, detectorOperator='geometric',
        detectorModels={}, dimensions=dict(faces=16, tangential=3, axial=12),
        incidentPairs=total, parts=[dict(lo=0, hi=total, segments=[segment])]))

    z, y, x = np.indices(config['grid'][::-1])
    truth = np.where((x - 23.5)**2 + (y - 23.5)**2 <= 289, 10., 0.)
    truth[(z == 1) & ((x - 28)**2 + (y - 18)**2 <= 30)] = 40.
    np.save(acq / 'truth.npy', truth, allow_pickle=False)
    volume = math.prod(config['fovMm']) / math.prod(config['grid'])
    count = make_fixture.count_model(float(truth.sum()) * volume, expected)
    common = dict(pipelineRunId=uuid.uuid4().hex, cache=str(weights), compactPipelineVersion=301,
                  response='geometric-density-v1', countStatisticsModel=count,
                  mergedProjectorV286=descriptor,
                  selection=dict(start_native=0, slices=24, slice_mm=1.5))
    body = dict(id='body', roles=['attenuator'], visible=True, transform={},
                geometry=dict(type='box', sizeCm=dict(x=1.3, y=1.0, z=.4)),
                material=dict(mu511CmInv=.096))
    save_json(acq / 'request.json', dict(common, kind='acquisition', workers=2, nodes=1,
              experiment=dict(scene, scene=dict(objects=[body])), savedAttenuationVersion=309,
              empiricalDetectorModel=directional(geometry),
              acquisitionPhysics=dict(countStatistics=True, empiricalDetector=False, attenuation=True)))
    save_json(first / 'request.json', dict(common, kind='reconstruction', acquisition=str(acq),
              iterations=3, subsets=8, corrections=dict(empiricalDetector=False)))
    ranks = [dict(cuts=[a, a+18000, a+36000], retainEndpoints=mode != 'conventional')
             for a in (0, 36000)]
    save_json(first / 'execution.json', dict(mode=mode, nodes=1, ranksPerNode=2, threadsPerRank=1,
              incidentPairs=total, ranks=ranks, scannerRun=str(first),
              scannerPlan=str(first / 'scanner-plan.json'), matchedReadout=str(acq / 'readout')))


def check_combined(root):
    a, b = root / 'onfly', root / 'conventional'
    if (a / 'weights/attenuation-geometry-v309').exists():
        raise ValueError('Unexpected stored attenuation geometry')
    saved, = (b / 'weights/pair-attenuation-v309').glob('*/factors')
    direct = a / 'acquisition/otf-attenuation-v309/factors'
    def read(folder):
        return np.concatenate([np.fromfile(p, '<f8') for p in sorted(folder.glob('*.f64'))])
    u, v = read(direct), read(saved)
    if u.size != 72000 or not np.all(np.isfinite(u)) or not np.any(u < 1):
        raise ValueError('Expected 72,000 nontrivial finite transmissions')
    np.testing.assert_array_equal(u, v)
    print('PASS all 72,000 transmissions equal the saved V309 reference')
    for stage in ('recon-off', 'recon'):
        u, v = [np.load(p / stage / 'sensitivities.npy') for p in (a, b)]
        if u.shape != (8, 48*48*24):
            raise ValueError('Unexpected sensitivity dimensions')
        np.testing.assert_allclose(u, v, rtol=2e-11, atol=2e-12, equal_nan=False)
        print(f'PASS {stage}, eight sensitivity images, max absolute difference {np.max(abs(u-v)):.6g}')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        run(root, expected=True, fixture=fixture)
        check_combined(root)
