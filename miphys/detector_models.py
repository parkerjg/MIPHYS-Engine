"""Prepare calibrated detector effects for the existing HD/AB6 operators."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import time

import numpy as np

from .inputs import _keys, _number, _parse


_WINDOW = 'energyWindowKeV'
_RES = 'energyResolutionFwhmPercentAt511'
_SHA = r'[a-f0-9]{64}'
_SPECTRUM = 'detector-efficiency.json'


def _spectrum(path):
    with path.open('rb') as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError('Efficiency calibration exceeds 8 MiB')
    return raw, hashlib.sha256(raw).hexdigest()


def _energy(q, spec, directory, frozen=False):
    import miphys_energy_efficiency_v95 as energy

    _keys(spec, 'energyEfficiency', ['path', _WINDOW, _RES],
          ['contract', 'geometry', 'settings', 'name', 'sha256', 'modelId',
           'primaryAngles', 'scatterAngles', 'units'])
    window, resolution = spec[_WINDOW], spec[_RES]
    if (not isinstance(window, list) or len(window) != 2 or not all(map(_number, window))
            or not 0 <= window[0] < 511 < window[1] <= 2000
            or not _number(resolution) or not 0 <= resolution <= 100):
        raise ValueError('Invalid #5 energy window or resolution')
    if not isinstance(spec['path'], str) or not spec['path'].strip():
        raise ValueError('Specify a #5 efficiency calibration file')
    path = (directory / spec['path']).resolve()
    if frozen and (path != directory / _SPECTRUM or spec['path'] != str(path)):
        raise ValueError('Expected a frozen #5 efficiency spectrum inside the acquisition')
    raw, digest = _spectrum(path)
    if spec.get('sha256', digest) != digest or spec.get('modelId', digest) != digest:
        raise ValueError('Energy-efficiency checksum mismatch')
    calibration = _parse(raw)
    energy.validate(calibration)
    g = q['experiment']['scanner']['geometry']
    seg = g['segmentation']
    sizes = [seg['crystalSizeTangentialMm'], seg['crystalSizeAxialMm'], 10 * g['detectorDepthCm']]
    if not np.allclose(calibration['geometry']['crystalSizeMm'], sizes, rtol=0, atol=1e-8):
        raise ValueError('#5 spectrum does not match the detector crystal dimensions')
    d = dict(contract=energy.CONTRACT, path=str(path), modelId=digest, sha256=digest,
             geometry=calibration['geometry'], settings=calibration['settings'],
             energyWindowKeV=window, energyResolutionFwhmPercentAt511=resolution,
             name=spec.get('name', path.name), primaryAngles='nominal detector-center LOR',
             scatterAngles='last scatter site to detector center',
             units='existing native source scale with detection losses; no exposure scaling')
    if (not isinstance(d['name'], str) or any(v != d[k] for k, v in spec.items() if k != 'path')
            or (frozen and d != spec)):
        raise ValueError('Energy-efficiency descriptor mismatch')
    return d


def _psf(spec):
    from miphys_intrinsic_psf_v93 import freeze
    if not isinstance(spec, dict):
        raise ValueError('detectorPsf requires an object or false')
    if 'contract' not in spec:
        return freeze(spec)
    if spec != freeze(spec.get('settings')):
        raise ValueError('Intrinsic detector PSF descriptor mismatch')
    return spec


def _crystals(q, raw):
    from miphys_crystals_v107 import freeze

    if not isinstance(raw, dict):
        raise ValueError('crystalVariation requires an object or false')
    if 'contract' not in raw:
        _keys(raw, 'crystalVariation', ['settings', _WINDOW, _RES], ['mcGainMethod'])
    mc = q.get('empiricalDetectorModel')
    method = raw.get('mcGainMethod', 'unity' if mc else None)
    if not isinstance(raw.get('settings'), dict) or bool(mc) != (method is not None):
        raise ValueError('Invalid #11 settings or MC gain method')
    model = freeze(raw['settings'], raw.get(_WINDOW), raw.get(_RES), method)
    if not model[_WINDOW][0] < 511 < model[_WINDOW][1]:
        raise ValueError('Crystal energy window must span 511 keV')
    if 'contract' in raw and raw != model:
        raise ValueError('Crystal variation descriptor mismatch')
    energy = q.get('energyEfficiencyModel')
    if mc:
        payload = _parse(mc['payload'])
        energy = {_WINDOW: payload['windowKeV'], _RES: payload['resolutionPercent']}
    if energy and (model[_WINDOW] != energy[_WINDOW] or abs(model[_RES] - energy[_RES]) > 1e-8):
        raise ValueError('#11 and detector response must share the energy window and resolution')
    return model


def _inventory(q):
    from miphys_siddon_part1 import scanner
    parsed = scanner(q['experiment'])
    ids = list(map(str, parsed['ids']))
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate crystal identifiers')
    settings = q['crystalModel']['settings']
    overrides = settings['overrides']
    disabled = set(settings['disabledIds'])
    unknown = (disabled | {r['id'] for r in overrides}) - set(ids)
    if unknown:
        raise ValueError('Unknown crystal identifier ' + min(unknown))
    disabled.update(row['id'] for row in overrides if row.get('efficiency') == 0)
    if len(disabled) == len(ids):
        raise ValueError('Every crystal is disabled')
    key = hashlib.sha256('\n'.join(ids).encode() + parsed['centers'].astype('<f8').tobytes())
    return ids, disabled, key.hexdigest()


def _profile(q):
    from miphys_crystals_v107 import norm_factors, signature

    ids, disabled, topology = _inventory(q)
    ref = q['experiment']['scanner'].get('definition') or {}
    p = (ref.get('normalization') or {}).get('profile')
    if not isinstance(p, dict) or not isinstance(p.get('createdAt'), str):
        raise ValueError('Crystal normalization requires a measured profile in scanner.definition.normalization.profile')
    created = datetime.fromisoformat(p['createdAt'].replace('Z', '+00:00'))
    expected = 'AB6-9x9' if q.get('empiricalDetectorModel') else 'AB6-geometric'
    provenance = p.get('provenance', {})
    if (not isinstance(provenance, dict)
            or created.tzinfo is None or created >= datetime.fromtimestamp(q['crystalAcquisitionEpoch'], timezone.utc)
            or not ref.get('id') or p.get('scannerId') != ref['id']
            or type(ref.get('version')) is not int or p.get('scannerVersion') != ref['version']
            or not ref.get('configurationFingerprint')
            or p.get('configurationFingerprint') != ref['configurationFingerprint']
            or p.get('response') != signature(q) or p.get('topologySha256') != topology
            or not isinstance(p.get('calibrationRequestSha256'), str)
            or not re.fullmatch(_SHA, p['calibrationRequestSha256'])
            or not isinstance(p.get('qc'), (dict, list))
            or provenance.get('method') != 'independent uniform-source singles / unit-crystal reference'
            or provenance.get('readout') != expected):
        raise ValueError('Expected a compatible measured crystal profile frozen before acquisition')
    measured = norm_factors(p, len(ids))
    if any(measured[i] != 0 for i, name in enumerate(ids) if name in disabled):
        raise ValueError('Measured profile disagrees on disabled crystals')
    return p


def _plan(q, scanner):
    physics = q['acquisitionPhysics']
    for key, descriptor in [('energyEfficiency', 'energyEfficiencyModel'), ('detectorPsf', 'detectorPsfModel'),
                            ('crystalVariation', 'crystalModel')]:
        if bool(physics.get(key)) != bool(q.get(descriptor)):
            raise ValueError('Missing or inconsistent detector model for ' + key)
    if physics.get('empiricalDetector'):
        if physics.get('energyEfficiency') or physics.get('detectorPsf'):
            raise ValueError('#12 already models detector efficiency and positioning. Disable #5 and #6.')
    else:
        from geometric_detector import models
        scanner['detectorModels'] = models(q)
    if q.get('crystalModel'):
        _inventory(q)


def configure(q, scanner, spec, src, device, args):
    for key in ('energyEfficiency', 'detectorPsf', 'crystalVariation'):
        q['acquisitionPhysics'][key] = spec.get(key, False) is not False
    if q['acquisitionPhysics']['energyEfficiency']:
        q['energyEfficiencyModel'] = _energy(q, spec['energyEfficiency'], Path(args.settings).resolve().parent)
    if q['acquisitionPhysics']['detectorPsf']:
        q['detectorPsfModel'] = _psf(spec['detectorPsf'])
    if q['acquisitionPhysics']['crystalVariation']:
        q['crystalModel'] = _crystals(q, spec['crystalVariation'])
        q['crystalAcquisitionEpoch'] = time.time()
    _plan(q, scanner)


def freeze(q, acq):
    """Seal one spectrum with the measurement. ReQon uses this file directly."""
    model = q.get('energyEfficiencyModel')
    if model:
        data, digest = _spectrum(Path(model['path']))
        if digest != model['sha256']:
            raise ValueError('Energy-efficiency spectrum changed after review')
        dest = acq / _SPECTRUM
        with dest.open('xb') as stream:
            stream.write(data)
        model['path'] = str(dest)


def enrich(q, scanner, acq, args):
    """Validate frozen AB6 detector settings in place, including WEBWORLD acquisitions."""
    if q.get('energyEfficiencyModel'):
        _energy(q, q['energyEfficiencyModel'], acq, frozen=True)
    if q.get('detectorPsfModel'):
        _psf(q['detectorPsfModel'])
    if q.get('crystalModel'):
        _crystals(q, q['crystalModel'])
        if 'crystalAcquisitionEpoch' not in q:
            q['crystalAcquisitionEpoch'] = (acq / 'request.json').stat().st_mtime
    _plan(q, scanner)


def check(q, recipes):
    corrections = {k for r in recipes for k, v in r['corrections'].items() if v}
    for key in corrections & {'energyEfficiency', 'detectorPsf', 'crystalNormalization'}:
        effect = 'crystalVariation' if key == 'crystalNormalization' else key
        if not q['acquisitionPhysics'].get(effect):
            raise ValueError('Unavailable acquisition correction ' + key)
    if 'crystalNormalization' in corrections:
        _profile(q)


def stage(q, r):
    if q.get('crystalModel'):
        r.update(crystalModel=q['crystalModel'], acquisitionCrystalVariation=True,
                 crystalAcquisitionEpoch=q['crystalAcquisitionEpoch'])
        if r['corrections'].get('crystalNormalization'):
            r['crystalNormalization'] = q['experiment']['scanner']['definition']['normalization']['profile']
    return r
