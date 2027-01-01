"""Small two-rank HD test. Calibration values below are synthetic test data only."""
import base64
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from qualify_files import ROOT, acquire, compare, iter_counts, read, reconstruct, write
from miphys import detector_models, inputs
import energy_fixture
from miphys_crystals_v107 import NORM
from miphys_siddon_part1 import scanner


def calibration(scene, response, mc):
    geometry = scanner(scene)
    ids = geometry['ids']
    top = hashlib.sha256('\n'.join(ids).encode() + geometry['centers'].astype('<f8').tobytes()).hexdigest()
    definition = dict(id='synthetic', version=1, configurationFingerprint='3'*64)
    # Stand-in for a *separate* uniform scan. Never use the forward state's
    # generating efficiency or the experiment's measured data to normalize.
    measured = np.full(len(ids), 935 / 1000, dtype='<f4').tobytes()
    sha = hashlib.sha256(b'synthetic calibration request').hexdigest()
    profile = dict(contract=NORM, calibrationRequestSha256=sha, topologySha256=top,
                   detectors=len(ids), factorsF32=base64.b64encode(measured).decode(),
                   id='crystalnorm_'+hashlib.sha256(measured + sha.encode()).hexdigest()[:32],
                   scannerId=definition['id'], scannerVersion=1, configurationFingerprint='3'*64,
                   response=response, createdAt=datetime(2020, 1, 1, tzinfo=timezone.utc).isoformat(),
                   provenance=dict(method='independent uniform-source singles / unit-crystal reference',
                                   readout='AB6-9x9' if mc else 'AB6-geometric'),
                   qc=dict(synthetic=True))
    definition['normalization'] = dict(id=profile['id'], profile=profile)
    return definition


def fixture(f, mc=False):
    shutil.copytree(ROOT/'examples/files', f)
    device = inputs.scanner(f/'scanner.json')
    description = read(f/'scanner.json')
    q = read(f/'acquisition-basic.json')
    r = read(f/'recon-basic.json')
    common = dict(energyWindowKeV=[425, 650], energyResolutionFwhmPercentAt511=12)
    corrections = r['corrections']
    if mc:
        model = read(f/'directional.json')
        common.update(energyWindowKeV=model['windowKeV'], energyResolutionFwhmPercentAt511=model['resolutionPercent'])
        response = dict(common, energyEfficiencySha256=None, empiricalDetectorSha256=device['model']['sha256'],
                        mcGainMethod='unity')
        q['empiricalDetector'] = corrections['empiricalDetector'] = True
    else:
        table = energy_fixture.model()
        table['geometry']['crystalSizeMm'] = [3, 3, 10]
        path = write(f/'spectrum.json', table)
        response = dict(common, energyEfficiencySha256=hashlib.sha256(path.read_bytes()).hexdigest())
        q.update(energyEfficiency=dict(common, path=path.name, sha256=response['energyEfficiencySha256']),
                 detectorPsf=dict(tangentialFwhmMm=2.5, axialFwhmMm=1.5))
        corrections.update(energyEfficiency=True, detectorPsf=True)
    q.update(crystalVariation=dict(common, settings=dict(efficiencyMean=.95, gainSdPercent=0)))
    corrections['crystalNormalization'] = True
    description['definition'] = calibration(device['scene'], response, mc)
    write(f/'scanner.json', description)
    write(f/'detector.json', q)
    write(f/'corrected.json', r)
    return dict(scanner=f/'scanner.json', source=f/'source.json', settings=f/'detector.json',
                recon=[f/'recon-basic.json', f/'corrected.json'], ranks=2, trace=True)


def run(root, mc=False):
    f = root/'files'
    options = fixture(f, mc)
    out = acquire(**options, output=root/'measurement')
    assert len(list(iter_counts(out))) > 0
    if not mc:
        (f/'spectrum.json').unlink()  # Replay must use the acquisition's frozen spectrum.
        assert len(list((out/'readout/psf-support').glob('*.npybin'))) == 1
        assert not list((out/'readout').glob('*ideal-support-*.npy'))
    for i in (1, 2):
        summary = read(out/f'recon-{i:02d}/summary.json')
        assert summary['crystalNormalization']['applied'] == (i == 2)
        if not mc:
            detector = summary['geometricDetector']
            assert detector['energyEfficiency'] == detector['detectorPsf'] == (i == 2)
    replay = reconstruct(scanner=options['scanner'], input=out, settings=f/'corrected.json',
                         output=root/'replay', ranks=2, trace=True)
    compare(out/'recon-02', replay, exact=True)
    assert read(replay/'reqon-readout.json')['action'] == 'reused'
    request = read(out/'request.json')
    request['experiment']['scanner']['definition']['normalization']['profile']['topologySha256'] = '0'*64
    try:
        detector_models.check(request, [read(f/'corrected.json')])
    except ValueError as exc:
        assert 'measured crystal profile' in str(exc)
    else:
        raise AssertionError('Accepted the wrong normalization topology')


def alternative_models(root):
    f = root/'files'
    options = fixture(f)
    q = read(options['settings'])
    r = read(f/'corrected.json')
    # No profile is required for acquisition when measured normalization is off.
    scanner_doc = read(f/'scanner.json')
    scanner_doc.pop('definition')
    write(f/'scanner.json', scanner_doc)
    r['corrections'].update(crystalNormalization=False)
    write(f/'corrected.json', r)
    options['recon'] = [f/'corrected.json']
    for model in ('energyEfficiency', 'crystalVariation'):
        acquisition = dict(q)
        acquisition.pop(model)
        recipe = read(f/'corrected.json')
        recipe['corrections']['energyEfficiency'] = model != 'energyEfficiency'
        write(options['settings'], acquisition)
        write(f/'corrected.json', recipe)
        out = acquire(**options, output=root/('without-'+model))
        summary = read(out/'recon-01/summary.json')
        assert summary['geometricDetector']['energyEfficiency'] == recipe['corrections']['energyEfficiency']
    print('PASS #5 without #11 and #11 without #5, both without a profile')


def compare_modes(root):
    options = fixture(root/'files')
    geometry = root/'geometry'
    subprocess.run([sys.executable, str(ROOT/'examples/make_fixture.py'), str(geometry)], check=True)
    target = acquire(**options, output=root/'onfly')
    ref = dict(iter_counts(target))
    for mode in ('streaming', 'ultrafast'):
        output = acquire(**options, output=root/mode, strategy=mode, projector=geometry/'weights')
        measured = dict(iter_counts(output))
        assert measured.keys() == ref.keys()
        for key in ref:
            np.testing.assert_allclose(measured[key], ref[key], rtol=2e-11, atol=2e-12)
        for i in (1, 2):
            compare(target/f'recon-{i:02d}', output/f'recon-{i:02d}')
        print('PASS #5/#6/#11 onfly vs', mode)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        for mc in (False, True):
            run(Path(directory)/('directional' if mc else 'geometric'), mc)
        if '--extended' in sys.argv:
            alternative_models(Path(directory)/'separate')
            compare_modes(Path(directory)/'strategies')
    print('PASS calibrated geometric #5/#6/#11 and directional #11/#12')
