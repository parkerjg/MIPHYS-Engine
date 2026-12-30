"""Reuse the frozen material Gaussian non-collinearity model from Experiments."""
import hashlib
import json

import numpy as np


def angular_receipt(st):
    from miphys_gaussian_noncollinearity_v82 import descriptor, summary

    raw = (st['acq'] / 'noncollinearity-operator.json').read_bytes()
    report = json.loads(raw)
    if report.get('enabled') is not True:
        raise ValueError('The saved acquisition lacks an enabled non-collinearity model')
    if 'q' in st:
        model = descriptor(st['q'])
        if model is None or any(report.get(k) != v for k, v in summary(model).items()):
            raise ValueError('Gaussian non-collinearity receipt differs from the frozen acquisition')
    key = dict(contract=report['contract'], materialMapSha256=report['materialMapSha256'],
               receiptSha256=hashlib.sha256(raw).hexdigest(), effectiveDiameterMm=report['effectiveDiameterMm'])
    return report, key


def photon_source(st, input_sum):
    from miphys_array_store_v150 import load

    report = st['angularReceipt']
    image = np.ascontiguousarray(load(st['acq']/'photon-source.npy', allow_pickle=False), dtype='<f8')
    if (image.shape != tuple(st['shape']) or not np.isfinite(image).all() or (image < 0).any()
            or not np.isclose(input_sum, report['sourceSum'], rtol=2e-12, atol=0.)
            or not np.isclose(image.sum(), report['photonSourceSum'], rtol=2e-12, atol=0.)):
        raise ValueError('Saved photon source differs from the frozen angular acquisition')
    return image.reshape(-1)
