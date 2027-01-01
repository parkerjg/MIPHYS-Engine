"""End-to-end #1/#2/#3 test. Uses two ranks and a temporary 12 × 12 × 2 scanner."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from qualify_files import ROOT, acquire, reconstruct, iter_counts, read, write, compare
from qualify_webworld import snapshot


def fixture(root):
    files = ROOT/'examples/files'
    src = read(files/'source.json')
    shape = src['grid'][::-1]
    labels = np.zeros(shape, dtype='<u2')
    labels[:, :, :6] = 1
    labels.tofile(root/'labels.u16')
    field = dict(labels='labels.u16', sha256=hashlib.sha256(labels).hexdigest(),
                 materials=[dict(label=0, catalogMaterial='water'), dict(label=1, catalogMaterial='pmma')])
    mu = np.where(labels, .11, .096).astype('<f4')
    np.save(root/'mu.npy', mu)
    scene = {key: src[key] for key in ('grid', 'fovMm', 'centerMm')}
    scene.update(schema='miphys-scene-v1', materialField=field,
                 attenuation=dict(units='cm^-1', values='mu.npy'))
    acq = read(files/'acquisition.json')
    acq.update(positronRange=True, nonCollinearity=dict(mode='material-library'), attenuation=True)
    corr = read(files/'recon-on.json')
    corr['corrections'].update(positronRange=True, nonCollinearity=True, attenuation=True)
    return dict(scanner=files/'scanner.json', source=files/'source.json', settings=write(root/'scan.json', acq),
                scene=write(root/'scene.json', scene), trace=True, ranks=2,
                recon=[files/'recon-on.json', write(root/'corrected.json', corr)])


def run(root):
    opts = fixture(root)
    stored = root/'geometry'
    subprocess.run([sys.executable, str(ROOT/'examples/make_fixture.py'), str(stored)], check=True)
    original = snapshot(stored)
    for strategy in ('onfly', 'streaming', 'ultrafast'):
        new = dict(strategy=strategy, output=root/strategy,
                   projector=None if strategy == 'onfly' else stored/'weights')
        acquire(**opts, **new, check=True)
        assert not new['output'].exists()
        out = acquire(**opts, **new)
        assert read(out/'ab6/batch-status.json')['done'] == 3
        assert read(out/'positron-range.json')['kernels'].keys() == {'0', '1'}
        assert read(out/'noncollinearity-operator.json')['enabled']
        assert read(out/'otf-attenuation-v309/manifest.json')['identity']['storage'] == 'rank-memory'
        assert not (out/'otf-attenuation-v309/factors').exists()
        plain, corrected = out/'recon-01', out/'recon-02'
        assert not np.allclose(np.load(plain/'sensitivities.npy'), np.load(corrected/'sensitivities.npy'))
        if strategy == 'onfly':
            expected = dict(iter_counts(out))
        else:
            for faces, block in iter_counts(out):
                np.testing.assert_allclose(block, expected[faces], rtol=2e-11, atol=2e-12)
            compare(root/'onfly/recon-02', corrected)
        frozen = snapshot(out)
        replay = reconstruct(scanner=opts['scanner'], input=out, settings=opts['recon'],
                             strategy=strategy, output=root/(strategy+'-replay'), ranks=2, trace=True)
        # A later stage needs #3 even when the first stage omits it.
        for ref in (plain, corrected):
            compare(ref, replay/ref.name, exact=True)
            assert read(replay/ref.name/'reqon-readout.json')['action'] == 'reused'
        assert read(replay/'recon-02/summary.json')['measurementAccess'] == 'resident'
        assert frozen == snapshot(out)
        assert original == snapshot(stored)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
