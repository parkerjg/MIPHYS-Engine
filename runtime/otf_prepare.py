"""Build a scanner-only pair plan before an HD run, without a system matrix."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from miphys_otf_pairs import build, verify, CONTRACT
from plan import atomic, digest


def prepare(root):
    root = Path(root).resolve()
    scene = root / 'scene.json'
    job = json.loads((root / 'pair-request.json').read_bytes())
    if digest(scene) != job['sceneSha256'] or job['contract'] != CONTRACT:
        raise ValueError('Scanner identity changed')
    weights = root / 'weights'
    start = time.monotonic()
    print('Generating accepted detector pairs on the native grid', flush=True)
    m = build(scene, job['configuration'], weights, workers=job['workers'])
    sha = digest(weights / 'manifest.json')
    verify(weights, sha)
    result = dict(contract=CONTRACT, planId=job['planId'], runtime=digest(Path(__file__).resolve().parent/'SHA256SUMS'),
                  geometryManifestSha256=sha, pairs=m['pairs'], chunks=len(m['chunks']),
                  entries=0, pairBytes=m['pairs']*8, response=None)
    if job.get('modelSha256'):
        from otf_response import prepare_response
        model = json.loads((root/'detector-input.json').read_bytes())['empiricalDetectorModel']
        if (model['sha256'] != job['modelSha256'] or
                hashlib.sha256(model['payload'].encode()).hexdigest() != job['modelSha256']):
            raise ValueError('Detector calibration changed')
        print('Preparing compact detector response from scanner calibration', flush=True)
        result['response'] = prepare_response(weights, scene, model, root)
    result.update(elapsedSeconds=time.monotonic()-start, complete=True)
    atomic(root/'pair-ready.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)


def check_inputs(scanner, mode, q, acq):
    """Validate once on the coordinator before assigning pairs to ranks."""
    desc = q['mergedProjectorV286']
    if not desc.get('onFlyPairs'):
        # Historical V2 acquisitions keep the incident-row identity of the
        # measured readout. Check only those indices and scanner metadata.
        if mode == 'onfly' and not q.get('mcAbsolute') and not q.get('mcExperiment'):
            root = Path(q['cache']).resolve()
            raw = (root/'manifest.json').read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if (root != Path(scanner['geometry']).resolve() or
                    sha != scanner['geometryManifestSha256'] or sha != desc['geometryManifestSha256']):
                raise ValueError('Historical acquisition scanner identity changed')
            manifest = json.loads(raw)
            if (manifest.get('contract') != 'miphys-merged-angular-projector-v2'
                    or not manifest.get('step1Verification', {}).get('passed')):
                raise ValueError('Expected the original V2 scanner manifest')
            check_segments(scanner, root, manifest)
            for item in manifest['chunks']:
                if item['pairs']:
                    pairs = root/item['folder']/'pairs.bin'
                    if (not pairs.resolve().is_relative_to(root) or
                            pairs.stat().st_size != 8*item['pairs'] or
                            digest(pairs) != item['files']['pairs.bin']['sha256']):
                        raise ValueError('Original incident-pair indices changed')
        return
    from miphys_otf_pairs import ensure
    if mode != 'onfly' or q.get('mcAbsolute') or q.get('mcExperiment'):
        raise ValueError('Pair-only plans require HD On-the-fly')
    if Path(scanner['geometry']).resolve() != Path(q['cache']).resolve() or (
            scanner['geometryManifestSha256'] != desc['geometryManifestSha256']):
        raise ValueError('Scanner and acquisition are bound to different plans')
    root = Path(scanner['geometry'])
    source = root.parent/'scene.json'
    manifest = ensure(root, scanner['geometryManifestSha256'], source if source.is_file() else q['experiment'], workers=1)
    if q['acquisitionPhysics'].get('attenuation'):
        from otf_attenuation import verify_factors
        verify_factors(q, manifest, acq/'otf-attenuation-v309')
    check_segments(scanner, root, manifest)


def check_segments(scanner, root, manifest):
    segments = [s for part in scanner['parts'] for s in part['segments']]
    expected = [(i,str(root/c['folder']/'pairs.bin'),c['pairs'],c['files']['pairs.bin']['sha256'])
                for i,c in enumerate(manifest['chunks']) if c['pairs']]
    actual = [(s['chunk'],s['path'],s['rows'],s['sha256']) for s in segments]
    if (manifest['pairs'] != scanner['incidentPairs'] or expected != actual or
            any(s['offset'] != 0 for s in segments)):
        raise ValueError('Detector-pair plan differs from the reviewed scanner')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path.cwd())
    prepare(parser.parse_args().folder)
