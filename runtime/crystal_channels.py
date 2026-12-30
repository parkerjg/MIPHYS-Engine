"""Static #11 factors in assigned (measured) channel order."""
from datetime import datetime, timezone
from types import SimpleNamespace
import json
import numpy as np


def acquisition_channels(st):
    from miphys_crystals_v107 import mc_weights
    from miphys_empirical_detector_v109 import descriptor
    return mc_weights(SimpleNamespace(root=st['base']), st['q'], descriptor(st['q']))


def reconstruction_channels(st):
    from miphys_crystals_v107 import norm_factors, signature, topology
    q, request = st['q'], st['r']
    report = json.loads((st['acq']/'crystal-report.json').read_bytes())
    ids, digest = topology(SimpleNamespace(root=st['base']))
    with np.load(st['acq']/'crystal-state-v107.npz', allow_pickle=False) as hardware:
        enabled = hardware['enabled']
        if (enabled.dtype != np.bool_ or enabled.shape != (st['n'],)
                or list(map(str,hardware['ids'])) != ids or report['topologySha256'] != digest
                or report['model'] != q['crystalModel']):
            raise ValueError('Crystal inventory differs from the saved acquisition')
    if not request['corrections'].get('crystalNormalization'):
        return enabled.astype('<f8')
    p = request['crystalNormalization']
    ref = q['experiment']['scanner']['definition']
    snapshot = (ref.get('normalization') or {}).get('profile')
    created = datetime.fromisoformat(p['createdAt'].replace('Z','+00:00'))
    if (snapshot != p or created.tzinfo is None
            or created >= datetime.fromtimestamp(request['crystalAcquisitionEpoch'],timezone.utc)
            or p.get('scannerId') != ref['id'] or p.get('scannerVersion') != ref['version']
            or p.get('configurationFingerprint') != ref['configurationFingerprint']
            or p.get('response') != signature(q) or p.get('topologySha256') != digest
            or p.get('provenance',{}).get('readout') != ('AB6-geometric' if st.get('direct') else 'AB6-9x9')):
        raise ValueError('Expected the compatible measured profile frozen before this acquisition')
    measured = norm_factors(p,len(ids))
    if np.any(enabled != (measured > 0)):
        raise ValueError('Measured profile and acquisition disagree on disabled crystals')
    return measured


def apply_block(block, faces, factors):
    a,b = faces
    pos = block.shape[0]
    block *= factors[a*pos:(a+1)*pos,None]
    block *= factors[None,b*pos:(b+1)*pos]
