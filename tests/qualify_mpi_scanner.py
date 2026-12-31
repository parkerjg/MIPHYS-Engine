"""Exercise in-allocation setup with no pre-existing scanner files."""
import shutil
import tempfile
from pathlib import Path
import qualify_otf_background as reference
from qualify_otf_combined import fixture

original = reference.prepare


def stage(root, mode, expected, factory):
    original(root,mode,expected,factory)
    if mode != 'onfly':
        return
    # Retain the fixture's requests only. Drop the reference geometry,
    # response, transmission and background before invoking the MPI program.
    load = reference.inline.load
    save = reference.save_json
    acq = root/'acquisition'
    q = load(acq/'request.json')
    cfg = load(root/'weights/manifest.json')['configuration']
    cfg.update(detectorsPerChunk=16)
    q['ramPlan'] = dict(scene=load(root/'scene.json'),estimate=dict(configuration=cfg))
    q.pop('onFlyAttenuationSha256',None)
    d = q['mergedProjectorV286']
    d.update(mpiRecipe=d['geometryManifestSha256'])
    for p in list(root.iterdir()):
        if p.name in ('acquisition','recon','recon-off'):continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    for p in list(acq.iterdir()):
        if p.name in ('ab6','request.json') or p.name.startswith('attenuation'):continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    save(acq/'request.json',q)
    for path in (acq/'ab6',root/'recon-off',root/'recon'):
        r = load(path/'request.json')
        r.update(mergedProjectorV286=d)
        r.pop('randomsBackgroundSha256',None)
        save(path/'request.json',r)
        ex = load(path/'execution.json')
        ex['mpiPairLimit'] = 74000
        save(path/'execution.json',ex)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reference.prepare = stage
        reference.run(root,True,fixture)
        assert not list((root/'onfly').rglob('pairs.bin'))
        assert not list((root/'onfly').rglob('*.f64'))
        for stage_name in ('recon-off','recon'):
            a,b = [reference.np.load(root/m/stage_name/'sensitivities.npy') for m in ('onfly','conventional')]
            reference.np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-12)
            print('PASS',stage_name,len(a),'sensitivity images')
