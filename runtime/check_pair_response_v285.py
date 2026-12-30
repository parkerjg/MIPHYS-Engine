#!/usr/bin/env python3
"""Read-only completion/metadata verification; full payload hashes checked on resume."""
import hashlib
import json
from pathlib import Path
import sys

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check(root):
    root=Path(root);marker=json.loads((root/'complete').read_text());request=json.loads((root/'request.json').read_text())
    manifest_path=root/'response/manifest.json';report_path=root/'step2-verification.json'
    if sha(manifest_path)!=marker['manifestSha256'] or sha(report_path)!=marker['reportSha256']:raise ValueError('Step 2 completion checksum mismatch')
    m=json.loads(manifest_path.read_text());report=json.loads(report_path.read_text());identity=m['identity']
    if m.get('contract')!='miphys-pair-response-v285' or m.get('status')!='complete' or marker.get('key')!=m['key'] or report.get('key')!=m['key'] or report.get('passed') is not True or report.get('complete') is not True:raise ValueError('Step 2 completion identity mismatch')
    if identity['geometryManifestSha256']!=request['geometryManifestSha256'] or identity['modelSha256']!=request['empiricalDetectorModel']['sha256'] or report['identity']!=identity:raise ValueError('Step 2 frozen source mismatch')
    if sha(Path(request['cache'])/'manifest.json')!=identity['geometryManifestSha256']:raise ValueError('Source geometry manifest changed')
    verification=m.get('verification',{})
    if verification.get('file')!='verification.json' or sha(root/'response/verification.json')!=verification.get('sha256'):raise ValueError('Response verification checksum mismatch')
    n=entries=0
    for index,ch in enumerate(m['chunks']):
        if ch['chunk']!=index or ch['key']!=m['key']:raise ValueError('Response chunk ordering/identity mismatch')
        folder=root/'response/chunks'/f'{index:06d}'
        if json.loads((folder/'receipt.json').read_text())!=ch:raise ValueError('Response chunk receipt mismatch')
        expected={'indptr.bin':(ch['inputPairs']+1)*8,'measured_pair_keys.bin':ch['entries']*8,'probability.bin':ch['entries']*8,'accepted.bin':ch['inputPairs']*8,'same_face_loss.bin':ch['inputPairs']*8}
        if set(ch['files'])!=set(expected):raise ValueError('Unexpected response payload')
        for name,size in expected.items():
            if ch['files'][name]['bytes']!=size or (folder/name).stat().st_size!=size:raise ValueError('Response payload missing/truncated')
        n+=ch['inputPairs'];entries+=ch['entries']
    if n!=report['inputPairs'] or entries!=report['entries'] or len(m['chunks'])!=report['chunks']:raise ValueError('Response totals mismatch')
    return dict(ready=True,report=report,verification='Completion hashes, frozen identity, all chunk receipts and file sizes; full payload hashes verified during build/resume')

if __name__=='__main__':
    try:print(json.dumps(check(sys.argv[1]),allow_nan=False))
    except Exception as e:print(json.dumps(dict(ready=False,reason=str(e))))
