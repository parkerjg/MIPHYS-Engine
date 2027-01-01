"""Exercise matched #4, #8, and #9 with and without timing on two MPI ranks."""
from pathlib import Path
import tempfile

import numpy as np

from qualify_detectors import fixture
from qualify_files import acquire, compare, read, reconstruct, write
from qualify_webworld import snapshot


def inputs(root, case):
    f = root/'files'
    mc = case == 'directional'
    options = fixture(f, mc)
    s = read(f/'source.json')
    q = read(f/'detector.json')
    r = read(f/'corrected.json')
    c = r['corrections']
    if case in ('scalar', 'rates'):
        q, r = read(f/'acquisition-basic.json'), read(f/'recon-basic.json')
        c = r['corrections']
        options['recon'] = [f/'corrected.json']
    if case != 'rates':
        s.update(materialField=dict(labels=0, materials=[dict(label=0, catalogMaterial='water')]),
                 attenuation=dict(units='cm^-1', values=np.full(s['grid'][::-1], .096).tolist()))
        q.update(attenuation=True, scatter=dict(
            settings=dict(scatterGrid=2, pairMultiplicity=2, detectorTangential=2, detectorAxial=2,
                          coupledHistories=32768, mcEnergyApproximation=int(mc)),
            energyWindowKeV=[425, 650], energyResolutionFwhmPercentAt511=12))
        c.update(attenuation=True, scatter=True)
    if case != 'scalar':
        q['rateEffects'] = dict(deadTimeNs=40000, pileupWindowNs=100,
                                coincidenceDeadTimeNs=0 if case == 'rates' else 2000)
        c['rateEffects'] = True
        singles = read(f/'acquisition.json')['randoms']
        if case == 'rates':
            q['rateEffects']['singles'] = singles
        else:
            q.update(randoms=singles, tof=dict(binCount=3), positronRange=True,
                     nonCollinearity=dict(mode='material-library'), poisson=True)
            c.update(randoms=True, tof=True, positronRange=True, nonCollinearity=True)
    write(options['source'], s)
    write(options['settings'], q)
    write(f/'corrected.json', r)
    return options


def run(root, case):
    opts = inputs(root, case)
    out = acquire(**opts, output=root/'measurement')
    meta = read(out/'readout/blocks.json')
    counts = meta['physicalCounts']
    if case != 'rates':
        scatter = read(out/'scatter-report.json')
        np.testing.assert_allclose(scatter['singleSum']+scatter['doubleSum'], meta['scatter']['before'])
        assert scatter['singleSum'] > 0 and 0 < meta['scatter']['after'] <= meta['scatter']['before']
        if case == 'scalar':
            assert scatter['positiveScatterBins'] > 0
            assert len(list((out/'scatter-v94').rglob('*.npybin'))) == 2
        else:
            assert sum(scatter['acceptedSamplePairs']) <= scatter['histories'] == 32768
            assert len(list((out/'scatter-v123/pairs').glob('*.npybin'))) == 1
    if case != 'scalar':
        rate = meta['rateEffects']
        assert 0 < rate['primaryAfterCounts'] < rate['primaryBeforeCounts']
        expected = (rate['primaryAfterCounts'] + rate['randomAfterCounts']
                    + meta.get('scatter', {}).get('after', 0.) * counts['exposureSeconds'])
        np.testing.assert_allclose(counts['expectedCounts'], expected, rtol=2e-12)
        if case == 'rates':
            assert 'randoms' not in meta['identity'] and rate['randomBeforeCounts'] == 0
        else:
            assert 0 < rate['randomAfterCounts'] < rate['randomBeforeCounts']
            assert 0 < rate['minimumCoincidenceLive'] < 1
            assert read(out/'randoms-report.json')['scatteredSinglesStartCps'] > 0
            assert read(out/'ab6/batch-status.json')['done'] == 3
    opts['source'].unlink()
    frozen = snapshot(out)
    replay = reconstruct(scanner=opts['scanner'], settings=opts['recon'][-1], input=out,
                         output=root/'replay', trace=True, ranks=2)
    compare(out/f"recon-{len(opts['recon']):02d}", replay, exact=True)
    assert read(replay/'reqon-readout.json')['action'] == 'reused'
    assert snapshot(out) == frozen


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        for case in ('geometric', 'directional', 'scalar', 'rates'):
            run(Path(tmp)/case, case)
            print('PASS', case, flush=True)
