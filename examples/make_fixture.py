"""Generate a small physical-crystal ring, activity image and two AB6 stage plans.

The scanner uses the shipped V2 Siddon builder and its independent geometry
checks. This exercise covers geometric response only, with optional Poisson
noise. It is a software test, not a scanner model for quantitative studies.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid

import numpy as np

RUNTIME = Path(__file__).resolve().parents[1] / 'runtime'
sys.path.insert(0, str(RUNTIME))
import miphys_projector_v2 as v2
from miphys_count_statistics_v96 import CATALOG, validate
from plan import atomic, digest


def scanner(root, pair_only=False):
    segmentation = dict(mode='physical-crystals', crystalSizeTangentialMm=3.0,
                        crystalSizeAxialMm=3.0, miniBlocksTangential=1,
                        crystalsPerMiniTangential=3, axialBlockRings=1,
                        miniBlocksAxial=1, crystalsPerMiniAxial=2)
    geometry = dict(type='ring', faceToFaceCm=5, detectorDepthCm=1,
                    axialLengthCm=0.6, ring=dict(blocks=16), segmentation=segmentation)
    scene = dict(scanner=dict(geometry=geometry))
    scene_file, weights = root / 'scene.json', root / 'weights'
    atomic(scene_file, scene)
    if pair_only:
        from miphys_otf_pairs import build, verify
        build(scene_file, dict(grid=[12,12,2], fovMm=[24,24,6], nativeSliceMm=3,
                               maxObliquityDeg=90, detectorsPerChunk=96), weights)
        verify(weights)
    else:
        subprocess.run([
            sys.executable, RUNTIME / 'miphys_siddon_part1.py', '--scene', scene_file,
            '--matrix', '12', '12', '--transverse-fov-mm', '24', '24',
            '--native-slice-mm', '3', '--projector-version', '2',
            '--saved-attenuation-version', '0', '--max-obliquity-deg', '90',
            '--detectors-per-chunk', '96', '--workers', '1', '--out', weights
        ], check=True, env=dict(os.environ, MPLBACKEND='Agg'))
        v2.verify_projector(weights, scene_file)
    manifest = weights / 'manifest.json'
    inventory = json.loads(manifest.read_bytes())
    chunk, = inventory['chunks']
    total = inventory['pairs']
    pairs = weights / chunk['folder'] / 'pairs.bin'
    segment = dict(chunk=0, offset=0, path=str(pairs), rows=total,
                   sha256=chunk['files']['pairs.bin']['sha256'])
    plan = dict(geometry=str(weights), geometryManifestSha256=digest(manifest),
                responseManifestSha256=None, compact=None, detectorOperator='geometric',
                detectorModels={}, dimensions=dict(faces=16, tangential=3, axial=2),
                incidentPairs=total, parts=[dict(lo=0, hi=total, segments=[segment])])
    return scene, inventory['configuration'], plan


def count_model(activity, expected):
    isotope = 'f18'
    data = json.loads(CATALOG.read_bytes())['isotopes'][isotope]
    decay = math.log(2) / data['halfLifeSeconds']
    seconds = 60.0
    exposure = -math.expm1(-decay * seconds) * data['positronYield'] / decay
    model = dict(contract='miphys-physical-counts-v96', isotope=isotope,
                 catalogSha256=digest(CATALOG), nuclearData=data,
                 settings=dict(durationSeconds=seconds, seed=781, poisson=not expected),
                 exposureSeconds=exposure, source=dict(contract='miphys-count-source-v96',
                     inputUnits='Bq/mm3', referenceTime='scan-start',
                     fullSourceActivityBq=activity, rasterActivityBq=activity))
    validate(model)
    return model


def prepare(root, ranks, mode, expected, *, saved=False):
    root.mkdir(parents=True, exist_ok=False)
    pairs = mode == 'onfly' and not saved
    scene, config, plan = scanner(root, pairs)
    acquisition = root / 'acquisition'
    acquisition.mkdir()
    z, y, x = np.indices(config['grid'][::-1])
    # Bq/mm³ at scan start. A small off-axis hot region is present in slice 1.
    truth = np.where((x - 5.5)**2 + (y - 5.5)**2 <= 25, 10., 0.)
    truth[(z == 1) & ((x - 7)**2 + (y - 4)**2 <= 2)] = 40.
    np.save(acquisition / 'truth.npy', truth, allow_pickle=False)
    volume = math.prod(config['fovMm']) / math.prod(config['grid'])
    model = count_model(float(truth.sum()) * volume, expected)
    common = dict(pipelineRunId=uuid.uuid4().hex, cache=plan['geometry'], compactPipelineVersion=301,
                  response='geometric-density-v1', countStatisticsModel=model,
                  mergedProjectorV286=dict(geometryManifestSha256=plan['geometryManifestSha256']))
    if pairs:
        common['mergedProjectorV286']['onFlyPairs'] = True
    atomic(acquisition / 'request.json', dict(common, kind='acquisition', experiment=scene,
           acquisitionPhysics=dict(countStatistics=True, empiricalDetector=False)))
    request = dict(common, kind='reconstruction', acquisition=str(acquisition),
                   iterations=3, subsets=8, corrections=dict(empiricalDetector=False),
                   selection=dict(start_native=0, slices=config['grid'][2], slice_mm=config['nativeSliceMm']))
    total = plan['incidentPairs']
    boundaries = [i * total // ranks for i in range(ranks + 1)]
    assignments = [dict(cuts=[a, b], retainEndpoints=mode != 'conventional')
                   for a, b in zip(boundaries, boundaries[1:])]
    # AB6 also reads a reconstruction-shaped stage request when acquiring.
    # The actual acquisition request and the activity grid live together.
    for stage in (acquisition / 'ab6', root / 'recon'):
        stage.mkdir()
        atomic(stage / 'request.json', request)
        atomic(stage / 'scanner-plan.json', plan)
        atomic(stage / 'execution.json', dict(mode=mode, nodes=1, ranksPerNode=ranks,
               threadsPerRank=1, incidentPairs=total, ranks=assignments, scannerRun=str(stage),
               scannerPlan=str(stage / 'scanner-plan.json'), matchedReadout=str(acquisition / 'readout')))
    print(f'Prepared {total} LORs for {mode} with {ranks} MPI rank(s) in {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New directory for the fixture. Plans use absolute paths.')
    parser.add_argument('--ranks', type=int, default=2, choices=range(1, 9))
    parser.add_argument('--mode', default='ultrafast', choices=['ultrafast', 'conventional', 'onfly'])
    parser.add_argument('--expected', action='store_true', help='Save expected coincidences without Poisson noise.')
    parser.add_argument('--saved', action='store_true', help='Use the original stored fixture for comparison')
    args = parser.parse_args()
    if args.destination.exists():
        parser.error('Specify a new destination directory')
    prepare(args.destination.resolve(), args.ranks, args.mode, args.expected, saved=args.saved)
