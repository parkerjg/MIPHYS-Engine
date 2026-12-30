"""Root-owned, immutable random coincidence expectations saved by the acquisition."""
import hashlib
import json

import numpy as np
from matched_readout import block_name


def read_receipt(st, plan):
    parent = st['acq']
    audit = json.loads((parent / 'randoms-report.json').read_bytes())
    model = (st.get('q') or st['r'])['randomsModel']
    if (audit.get('contract') != 'miphys-uncollided-singles-randoms-v104'
            or audit.get('enabled') is not True or audit.get('model') != model
            or audit.get('matchedRandomsVersion') != 1
            or audit.get('geometrySha256') != plan['geometryManifestSha256']
            or audit.get('responseSha256') != plan['responseManifestSha256']):
        raise ValueError('Use the saved 9x9 randoms background from this acquisition')
    if st['r'].get('matchedRateVersion')==1:
        # The packed source blocks are the pre-loss randoms. The matched readout
        # freezes their separate two-decay survival after coincidence processing.
        audit=dict(audit,randomExpectedCounts=audit['randomBeforeRateCounts'],
                   randomEquivalentRateSum=audit['preLossRandomEquivalentRateSum'])
    raw = (parent / 'randoms-v104/background/blocks.json').read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != audit['backgroundManifestSha256'] or sha != st['r']['randomsBackgroundSha256']:
        raise ValueError('Saved random background manifest differs from the acquisition plan')
    return dict(version=1, identity=audit['identity'], backgroundManifestSha256=sha), audit, json.loads(raw)


class SavedRandoms:
    def __init__(self, st, plan):
        self.identity, self.audit, meta = st.get('randomsReceipt') or read_receipt(st, plan)
        self.folder = st['acq'] / 'randoms-v104/background'
        dim = plan['dimensions']
        self.pos = dim['tangential'] * dim['axial']
        if meta.get('identity') != self.identity['identity'] or meta.get('units') != 'expected random counts / exposureSeconds':
            raise ValueError('Invalid saved random background identity or units')
        expected = {(a,b) for b in range(dim['faces']) for a in range(b)}
        self.entries = {}
        for entry in meta['blocks']:
            key = tuple(entry['faces'])
            if (key not in expected or key in self.entries or entry['file'] != block_name(*key)
                    or entry['shape'] != [self.pos,self.pos]):
                raise ValueError('Invalid saved random background face inventory')
            self.entries[key] = entry
        if self.entries.keys() != expected:
            raise ValueError('Incomplete saved random background')

    def blocks(self):
        import miphys_array_store_v150 as arrays
        total = 0.
        try:
            for key,entry in sorted(self.entries.items()):
                data = arrays.load(self.folder/entry['file'],allow_pickle=False)
                if (data.dtype != np.dtype('<f8') or data.shape != (self.pos,self.pos)
                        or not data.flags.c_contiguous or hashlib.sha256(data).hexdigest() != entry['dataSha256']
                        or not np.isfinite(data).all() or np.any(data < 0)):
                    raise ValueError(f'Invalid saved random expectation on faces {key}')
                total += float(data.sum())
                yield key, data
            if not np.isclose(total,self.audit['randomEquivalentRateSum'],rtol=2e-12,atol=0):
                raise ValueError('Saved random background sum differs from its acquisition')
        finally:
            arrays.invalidate(self.folder)
