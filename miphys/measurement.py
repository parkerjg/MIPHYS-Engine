"""Read an existing AB6 measurement at its original location, without preparing it."""
from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path

FILE_CONTRACT = 'miphys-hd-measurements-v1'
SEAL = 'miphys-inline-ab6-readout-v2'
WEB = ('detector-readout-ab6-geometric', 'detector-readout-9x9')


@dataclass(frozen=True)
class Measurement:
    root: Path
    readout: Path
    request: dict
    seal: dict
    manifest: dict
    web: bool

    def provenance(self):
        doc = self.manifest
        return dict(origin='WEBWORLD' if self.web else 'MIPHYS-Engine',
                    acquisition=str(self.root), readout=str(self.readout),
                    acquisitionRequestSha=self.seal['acquisitionRequestSha'],
                    readoutSha256=self.seal['readoutSha256'], measurementContract=doc['contract'],
                    storage='indexed-npy' if 'arrayIndexSha256' in doc else 'face-blocks',
                    blocks=len(doc['blocks']))


def open_measurement(directory):
    """Verify the complete marker, request, original absolute path and manifest seal."""
    chosen = Path(directory).resolve(strict=True)
    root = chosen.parent if chosen.name in (*WEB, 'readout') and not (
        chosen/'ab6-measurement.json').is_file() else chosen
    if not (root/'complete').is_file() or not (root/'ab6-measurement.json').is_file():
        raise ValueError('Expected a completed acquisition with ab6-measurement.json. '
                         'Use the original acquisition folder, not a reconstruction or a pending job.')
    raw = (root/'request.json').read_bytes()
    q = json.loads(raw)
    # WEBWORLD writes the AB6 seal contract for matched scatter and rate
    # backgrounds. Older WEBWORLD requests leave fileContract absent.
    contract = q.get('fileContract', SEAL)
    web = contract == SEAL
    if (q.get('kind') != 'acquisition' or q.get('inlineAb6Version') != 'experiment-ab6-inline-v2'
            or q.get('mcExperiment') or q.get('mcAbsolute') or contract not in (SEAL, FILE_CONTRACT)):
        raise ValueError('ReQon requires a sealed Engine or WEBWORLD AB6 acquisition')
    readout = root / (WEB[bool(q['acquisitionPhysics'].get('empiricalDetector'))] if web else 'readout')
    if chosen not in (root, readout) or readout.resolve() != readout:
        raise ValueError('Select the original, matching acquisition or its detector readout')
    seal = json.loads((root/'ab6-measurement.json').read_bytes())
    expected = dict(contract=SEAL, pipelineRunId=q.get('pipelineRunId'),
                    acquisitionRequestSha=hashlib.sha256(raw).hexdigest(),
                    readout=str(readout), readoutSha256=seal.get('readoutSha256'))
    if q.get('ramPlan'):
        expected['mpiScanner'] = q['mergedProjectorV286']
    if not expected['pipelineRunId'] or expected != seal:
        raise ValueError('Incomplete, changed or relocated acquisition')
    raw = (readout/'blocks.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != seal['readoutSha256']:
        raise ValueError('Readout checksum differs from completed acquisition')
    doc = json.loads(raw)
    identity = doc['identity']
    if (doc.get('complete') is not True or not doc.get('blocks') or identity['acquisition'] != str(root)
            or identity['acquisitionRequestSha'] != seal['acquisitionRequestSha']
            or doc['contract'] != identity['contract']
            or (doc.get('physicalCounts') is None and q['acquisitionPhysics'].get('countStatistics'))):
        raise ValueError('Incomplete or mismatched detector data')
    # Check the inventory in memory. Do not stat every block during planning.
    seen = set()
    for entry in doc['blocks']:
        a, b = entry['faces']
        if (type(a) is not int or type(b) is not int or not 0 <= a < b < identity['dimensions']['faces']
                or (a, b) in seen or entry['file'] != f'{a:04d}-{b:04d}.npy'
                or not re.fullmatch('[0-9a-f]{64}', entry['dataSha256'])):
            raise ValueError('Invalid face block in the measurement inventory')
        seen.add((a, b))
    return Measurement(root, readout, q, seal, doc, web)
