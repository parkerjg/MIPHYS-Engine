"""Reproduce stored HD timing and existing full-angular replay with two MPI ranks."""
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

import numpy as np

from qualify_files import ROOT, acquire, reconstruct, compare, read, write
from qualify_webworld import snapshot
sys.path[:0] = [str(ROOT/'runtime'), str(ROOT/'examples')]
from make_fixture import count_model
from miphys import stored
from miphys.inputs import scanner
import miphys_angular_weights as weights
from miphys_noncollinearity_physics_v75 import CONTRACT
from plan import digest

FILES = ROOT/'examples/files'


def geometry(root):
    # Enough entries to satisfy the 20% saved-geometry budget.
    scene = scanner(FILES/'scanner.json')['scene']
    path = write(root/'scene.json', scene)
    projector = root/'weights'
    subprocess.run([sys.executable, str(ROOT/'runtime/miphys_siddon_part1.py'),
                    '--scene', str(path), '--matrix', '128', '128', '--transverse-fov-mm', '56', '56',
                    '--native-slice-mm', '.75', '--projector-version', '2', '--saved-attenuation-version', '309',
                    '--max-obliquity-deg', '90', '--detectors-per-chunk', '96', '--workers', '1',
                    '--out', str(projector)], check=True)
    m = read(projector/'manifest.json')
    assert m['configuration']['grid'] == [128, 128, 8] and m['pairs'] == 4320
    return projector, scene, m


def timed(root, projector, cfg, radius2):
    """Gaussian #2 on a native activity field, with #1, #3 and v311 timing."""
    src = read(FILES/'source.json')
    src.update({k: cfg[k] for k in ('grid', 'centerMm', 'fovMm')})
    np.save(root/'activity.npy', np.asarray((radius2 < 900)*10., dtype='<f4'))
    np.save(root/'mu.npy', np.asarray((radius2 < 1600)*.096, dtype='<f4'))
    src.update(activity='activity.npy', attenuation=dict(units='cm^-1', values='mu.npy'),
               materialField=dict(labels=0, materials=[dict(label=0, catalogMaterial='water')]))
    settings = read(FILES/'acquisition-basic.json')
    settings.update(attenuation=True, positronRange=True, nonCollinearity=True,
                    tof=dict(binCount=3, binWidthPs=90))
    recipe = read(FILES/'recon-basic.json')
    recipe['corrections'].update(attenuation=True, positronRange=True, nonCollinearity=True, tof=True)
    recon = write(root/'timed-recon.json', recipe)
    opts = dict(scanner=FILES/'scanner.json', ranks=2, trace=True, strategy='ultrafast', projector=projector)
    out = acquire(**opts, settings=write(root/'scan.json', settings), source=write(root/'source.json', src),
                  output=root/'timed', recon=[recon])
    grouped = write(root/'grouped.json', dict(recipe, iterations=1, subsets=2))
    untimed = write(root/'untimed.json', dict(recipe, iterations=1, subsets=1,
                    corrections=dict(recipe['corrections'], tof=False)))
    # Reuse identical timing planes, drop them for a scalar stage, then
    # revalidate and reload when timing returns. Each stage starts afresh.
    rep = reconstruct(**opts, settings=[recon, grouped, untimed, recon], input=out, output=root/'timed-replay')
    for index, access in enumerate(('loaded', 'resident', 'loaded', 'loaded'), 1):
        job = read(rep/f'recon-{index:02d}'/'summary.json')
        assert job['measurementAccess'] == access and job['timing']['applied'] == (index != 3)
    for stage in ('recon-01', 'recon-04'):
        compare(out/'recon-01', rep/stage, exact=True)
    native = np.load(out/'recon-01/sensitivities.npy')
    for stage, count in [('recon-02', 2), ('recon-03', 1)]:
        sensitivity = np.load(rep/stage/'sensitivities.npy')
        expected = np.stack([native[i::count].sum(axis=0) for i in range(count)])
        np.testing.assert_allclose(sensitivity, expected, rtol=2e-11, atol=2e-12)


def angular(root, cache, scene, m, radius2):
    """Build a separate, real v313 AB6 acquisition using the original low-level stages."""
    cfg = m['configuration']
    plan = stored.inspect(cache, scene, cfg)
    acq = root/'experiment'
    acq.mkdir()
    field = {k: cfg[k] for k in ('grid', 'centerMm', 'fovMm')}
    region = radius2 < 20**2
    mat = acq/'materials.u16'
    np.where(region, 1, 65535).astype('<u2').tofile(mat)
    library = ROOT/'runtime/miphys_noncollinearity_library_v75.json'
    model = dict(contract=CONTRACT, librarySha256=digest(library), integration=dict(radial=4, azimuth=8),
                 materials=[dict(label=1, catalogMaterial='water')],
                 materialMap=dict(grid=field, dims=cfg['grid'], sha256=digest(mat), path=str(mat), dtype='uint16-le'))
    selection = dict(start_native=0, slices=cfg['grid'][2], slice_mm=cfg['nativeSliceMm'])
    truth = np.where(region, 10., 0.)
    np.save(acq/'truth.npy', truth, allow_pickle=False)
    volume = math.prod(cfg['fovMm'])/math.prod(cfg['grid'])
    common = dict(pipelineRunId=uuid.uuid4().hex, cache=str(cache), compactPipelineVersion=301,
                  response='geometric-density-v1', countStatisticsModel=count_model(float(truth.sum())*volume, True),
                  mergedProjectorV286=dict(geometryManifestSha256=plan['geometryManifestSha256']),
                  selection=selection, savedAngularVersion=313)
    q = dict(common, kind='acquisition', inlineAb6Version='experiment-ab6-inline-v2', experiment=scene,
             acquisitionPhysics=dict(countStatistics=True, empiricalDetector=False, nonCollinearity=True),
             nonCollinearityModel=model, _applicationRootV286=str(root/'application'))
    base, identity = weights.cache_identity(q, cache)
    core = weights.builder(q)
    fn = weights.native(core)
    for ci in range(len(m['chunks'])):
        weights.shard(base, identity, core, ci, fn, verify=True)
    weights.publish(base, identity, core)
    receipt = dict(cacheKey=base.name, manifestSha256=digest(base/'manifest.json'), contract=identity['contract'],
                   materialMapSha256=model['materialMap']['sha256'], root=str(base))
    write(acq/'angular-weights.json', receipt)
    plan['angularWeights'] = receipt
    write(acq/'request.json', q)
    recipe = read(FILES/'recon-basic.json')
    recipe['corrections']['nonCollinearity'] = True
    recon = write(root/'angular-recon.json', recipe)
    request = dict(common, kind='reconstruction', acquisition=str(acq), iterations=3, subsets=8,
                   corrections=recipe['corrections'])
    total = m['pairs']
    assignments = [dict(cuts=[a, b], retainEndpoints=True) for a, b in [(0, total//2), (total//2, total)]]
    for stage in (acq/'ab6', root/'reference'):
        stage.mkdir()
        write(stage/'request.json', request)
        write(stage/'scanner-plan.json', plan)
        write(stage/'execution.json', dict(mode='ultrafast', nodes=1, ranksPerNode=2, threadsPerRank=1,
              incidentPairs=total, ranks=assignments, scannerRun=str(stage), scannerPlan=str(stage/'scanner-plan.json'),
              matchedReadout=str(acq/'detector-readout-ab6-geometric')))
    subprocess.run([sys.executable, str(ROOT/'acquisition.py'), str(acq/'ab6'), '--then', str(root/'reference'),
                    '--trace'], check=True)
    frozen = snapshot(acq), snapshot(cache)
    for strategy in ('ultrafast', 'streaming'):
        rep = reconstruct(input=acq, strategy=strategy, ranks=2, settings=recon,
                          output=root/strategy, trace=True)
        compare(root/'reference', rep, exact=True)
        assert read(rep/'reqon-readout.json')['action'] == 'reused'
        assert frozen == (snapshot(acq), snapshot(cache))


def run(root):
    projector, scene, m = geometry(root)
    _, y, x = np.indices(m['configuration']['grid'][::-1])
    radius2 = (x-63.5)**2+(y-63.5)**2
    timed(root, projector, m['configuration'], radius2)
    angular(root, projector, scene, m, radius2)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
