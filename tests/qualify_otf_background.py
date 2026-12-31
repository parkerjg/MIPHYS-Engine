"""Exercise #8 and #12 with two MPI ranks, two reconstructions and a stored reference."""
import argparse
import base64
import gzip
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np

from test_otf_background import (REPO, digest, directional, inline, make_fixture, psf, randoms,
                                response_model, save_json)
from miphys_response_v285 import load_inputs
import otf_prepare
from otf_response import _compile


def prepare(root, mode, expected, fixture=None):
    if fixture is None:
        make_fixture.prepare(root, 2, mode, expected)
    else:
        fixture(root, mode, expected)
    weights = root / 'weights'
    acq = root / 'acquisition'
    q = inline.load(acq / 'request.json')
    if 'empiricalDetectorModel' not in q:
        q['empiricalDetectorModel'] = directional(q['experiment']['scanner']['geometry'])
    model = q['empiricalDetectorModel']
    attenuation = q['acquisitionPhysics'].get('attenuation', False)
    q['acquisitionPhysics'].update(empiricalDetector=True, randoms=True)
    q.update(matchedRandomsVersion=1, randomsModel=randoms.freeze(dict(sourceGrid=2), 2.5),
             inlineAb6Version='experiment-ab6-inline-v2')
    response = root / 'response'
    scene = root / 'scene.json'
    d = q['mergedProjectorV286']
    if mode == 'onfly':
        # Exercise the same pair-preparation receipt as WEBWORLD. Reuse the
        # fixture's pair plan and freeze its directional detector response.
        response = root
        cfg = inline.load(weights / 'manifest.json')['configuration']
        plan_id = digest(scene)[:32]
        save_json(root / 'detector-input.json', dict(empiricalDetectorModel=model))
        save_json(root / 'pair-request.json',
                  dict(contract=otf_prepare.CONTRACT, configuration=cfg, planId=plan_id,
                       workers=1, sceneSha256=digest(scene), modelSha256=model['sha256']))
        otf_prepare.prepare(root)
        receipt = inline.load(root / 'pair-ready.json')
        if (receipt['geometryManifestSha256'] != d['geometryManifestSha256']
                or not d.get('onFlyPairs') or receipt['entries'] != 0
                or receipt['planId'] != plan_id or not receipt['complete']):
            raise ValueError('Invalid pair-only preparation receipt')
        d.update(receipt['response'], baseProjectorId=plan_id, responseJobId=plan_id)
        q['sourceGzip'] = base64.b64encode(gzip.compress(
            np.load(acq / 'truth.npy').astype('<f4').tobytes())).decode()
        save_json(acq / 'request.json', q)
        inline.prepare(acq)
    else:
        # Use the stored V2 manifest and normal Step 1 checks for the reference.
        response.mkdir()
        req = dict(compactResponseV299=True, geometryScene=str(scene), cache=str(weights),
                   geometryManifestSha256=d['geometryManifestSha256'], empiricalDetectorModel=model)
        save_json(response / 'request.json', req)
        _compile(response, load_inputs(req))
        table = response / 'compact-response' / 'manifest.json'
        d.update(version=286, responseStorage='compact-v299', responseRoot=str(response),
                 responseKey=inline.load(table)['key'], responseManifestSha256=digest(table),
                 modelSha256=model['sha256'])
        save_json(acq / 'request.json', q)
        if attenuation:
            from miphys_pair_attenuation_v309 import SavedAttenuationProjector
            projector = SavedAttenuationProjector(q)
            path = acq / 'merged-application-v286/compact301-ab6'
            path.mkdir(parents=True)
            save_json(path / 'manifest.json', dict(
                postResponseV290=dict(identity=dict(descriptor=d)),
                savedAttenuationOperator=dict(enabled=True, identity=projector.attenuation_identity,
                                              factorRoot=str(projector.attenuation_root))))
        # Only the additive expectation from the legacy estimator enters AB6.
        # Its auxiliary readout is initialized empty. AB6 projects its own primary.
        (acq / 'detector-readout').mkdir()
        save_json(acq / 'detector-readout/blocks.json',
                  dict(contract=psf.CONTRACT, model=response_model(q), blocks=[]))
        op = SimpleNamespace(root=weights, manifest=inline.load(weights / 'manifest.json'))
        randoms.acquisition(acq, q, op)
        (acq / 'ab6-background-ready').write_text('ready\n')
    first = acq / 'ab6'
    scanner = inline.load(first / 'scanner-plan.json')
    scanner.update(detectorOperator='directional', compact=str(response / 'compact-response'),
                   responseManifestSha256=d['responseManifestSha256'])
    scanner['dimensions']['entryGrid'] = 1
    common = inline.load(first / 'request.json')
    common.update(matchedRandomsVersion=1, randomsModel=q['randomsModel'], mergedProjectorV286=d)
    for stage in [first, root / 'recon-off', root / 'recon']:
        stage.mkdir(exist_ok=True)
        corrected = stage.name != 'recon-off'
        corrections = dict(randoms=True, empiricalDetector=corrected)
        if attenuation:
            corrections['attenuation'] = corrected
        save_json(stage / 'request.json', dict(common, reportUnsupportedMcBins=not corrected,
                  corrections=corrections))
        save_json(stage / 'scanner-plan.json', scanner)
        execution = inline.load(first / 'execution.json')
        save_json(stage / 'execution.json', dict(execution, scannerRun=str(stage),
                  scannerPlan=str(stage / 'scanner-plan.json')))
        inline.bind(stage)


def run(root, expected, fixture=None):
    # Run matrix-free first, before any reference projector exists.
    for mode in ('onfly', 'conventional'):
        folder = root / mode
        prepare(folder, mode, expected, fixture)
        first = folder / 'acquisition/ab6'
        subprocess.run([sys.executable, '-B', str(REPO / 'acquisition.py'), str(first),
                        '--then', str(folder / 'recon-off'), '--then', str(folder / 'recon'),
                        '--trace'], check=True, timeout=180)
        if mode == 'onfly':
            stats = inline.load(folder / 'acquisition/readout/blocks.json')['physicalCounts']
            audit = inline.load(folder / 'acquisition/randoms-report.json')
            np.testing.assert_allclose(audit['randomExpectedCounts'] + audit['primaryExpectedCounts'],
                                       stats['expectedCounts'], rtol=1e-12)
            if any(p.name in {'indptr.bin', 'voxel.bin', 'geometric_probability.bin'}
                   for p in folder.rglob('*.bin')):
                raise ValueError('Unexpected saved projector')
            for name in ('acquire', 'recon-01', 'recon-02'):
                logs = inline.load(first / (name + '-io.json'))
                if len(logs) != 2 or any(r['storedCoefficientOpens'] for r in logs):
                    raise ValueError('Unexpected coefficient read')
    readouts = [root / mode / 'acquisition/readout' for mode in ('onfly', 'conventional')]
    groups = [[b['file'] for b in inline.load(p / 'blocks.json')['blocks']] for p in readouts]
    if groups[0] != groups[1] or not groups[0]:
        raise ValueError('Measurement inventory differs')
    for filename in groups[0]:
        u, v = (np.load(p / filename) for p in readouts)
        if expected:
            np.testing.assert_allclose(u, v, rtol=2e-11, atol=2e-12, equal_nan=False)
        else:
            np.testing.assert_array_equal(u, v)
    print(f'PASS {len(groups[0])} detector face blocks')
    for stage in ('recon-off', 'recon'):
        x, y = (root / mode / stage for mode in ('onfly', 'conventional'))
        a, b = (inline.load(s / 'summary.json') for s in (x,y))
        if not expected and a['measuredSha'] != b['measuredSha']:
            raise ValueError('Seeded #8/#12 measurements differ')
        worst = 0.
        for i in range(1, 25):
            u, v = (np.load(s / f'update-{i:02d}.npy') for s in (x, y))
            np.testing.assert_allclose(u, v, rtol=2e-11, atol=2e-12, equal_nan=False)
            worst = max(worst, np.max(abs(u - v)))
        print(f'PASS {stage}, 24 updates, max absolute difference {worst:.6g}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), args.expected)
