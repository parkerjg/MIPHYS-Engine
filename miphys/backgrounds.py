"""Freeze object scatter and electronics models separately from the measured data.

The same AB6 receipt fields bind the inline and independent ReQon stages.
"""
import hashlib
import math
from pathlib import Path


def _energy(settings):
    window = settings.get('energyWindowKeV')
    resolution = settings.get('energyResolutionFwhmPercentAt511')

    def number(x):
        return type(x) in (int, float) and math.isfinite(x)

    if (not isinstance(window, list) or len(window) != 2 or not all(map(number, window))
            or not 0 <= window[0] < window[1] <= 2000 or not number(resolution)
            or not 0 <= resolution <= 100):
        raise ValueError('Scatter requires an increasing energyWindowKeV and finite 511-keV resolution')
    return dict(energyWindowKeV=window, energyResolutionFwhmPercentAt511=resolution)


def _validate(q):
    flags = q['acquisitionPhysics']
    if flags.get('scatter'):
        import miphys_scatter_v94 as physics
        model = q.get('scatterModel', {})
        if (q.get('matchedScatterVersion') != 1 or not flags.get('attenuation')
                or model.get('contract') != physics.CONTRACT
                or model.get('settings') != physics.settings(model.get('settings'))):
            raise ValueError('Object scatter needs attenuation and a matched SSS+DSS model')
        # Replay must use the same energy acceptance as the measured detector,
        # even when a recipe omits the detector correction.
        acceptance = _energy(model)
        if physics.energy_acceptance(511., *acceptance.values()) <= 0:
            raise ValueError('Scatter requires finite acceptance at 511 keV')
        for name in ('energyEfficiencyModel', 'crystalModel'):
            if q.get(name) and _energy(q[name]) != acceptance:
                raise ValueError('Scatter and ' + name + ' energy windows and resolutions differ')
        if flags.get('empiricalDetector'):
            from miphys_empirical_detector_v109 import descriptor
            if model['settings']['mcEnergyApproximation'] != 1:
                raise ValueError('Scatter with #12 requires explicit settings.mcEnergyApproximation = 1')
            response = descriptor(q)
            if (not response or acceptance['energyWindowKeV'] != response.get('windowKeV')
                    or acceptance['energyResolutionFwhmPercentAt511'] != response.get('resolutionPercent')):
                raise ValueError('Scatter and #12 energy windows and resolutions differ')
    if flags.get('rateEffects'):
        import miphys_rate_effects_v105 as rates
        if q.get('matchedRateVersion') != 1:
            raise ValueError('Missing matched electronics model')
        rates.validate(q)
        rates.grouping([], q['experiment'], q['rateEffectsModel']['settings'])
    if flags.get('randoms'):
        import miphys_randoms_v104 as singles
        if q.get('matchedRandomsVersion') != 1:
            raise ValueError('Missing matched randoms model')
        singles.validate(q)


def configure(q, scanner, spec, src, device, args):
    flags = q['acquisitionPhysics']
    scatter = spec.get('scatter', False)
    rates = spec.get('rateEffects', False)
    if scatter is not False:
        import miphys_scatter_v94 as physics
        keys = {'settings', 'energyWindowKeV', 'energyResolutionFwhmPercentAt511'}
        if not isinstance(scatter, dict) or set(scatter) - keys:
            raise ValueError('Expected scatter object with energy window, resolution and optional settings')
        if not flags.get('attenuation') or 'materialsModel' not in src:
            raise ValueError('Object scatter requires attenuation and a complete source materialField')
        material = src['materialsModel']
        if len(material['materials']) > 128:
            raise ValueError('Scatter supports up to 128 distinct material compositions')
        physics.materials(material['materials'])
        data = Path(physics.__file__).with_name('miphys_scatter_xsections_v94.json')
        model = dict(contract=physics.CONTRACT, settings=physics.settings(scatter.get('settings')),
                     crossSectionsSha256=physics.digest(data), **_energy(scatter),
                     materialMap=material['materialMap'], materials=material['materials'])
        q.update(matchedScatterVersion=1, scatterModel=model)
        flags['scatter'] = True
    if rates is not False:
        import miphys_rate_effects_v105 as electronics
        import miphys_randoms_v104 as singles
        if not isinstance(rates, dict):
            raise ValueError('Expected rateEffects settings object or false')
        settings = dict(rates)
        if flags.get('randoms'):
            if 'singles' in settings:
                raise ValueError('With randoms enabled, specify the singles model only under randoms')
        else:
            sampling = settings.pop('singles', None)
            if not isinstance(sampling, dict) or 'windowNs' not in sampling:
                raise ValueError('Without randoms, specify rateEffects.singles including windowNs')
            q['randomsModel'] = singles.freeze({k: v for k, v in sampling.items() if k != 'windowNs'},
                                               sampling['windowNs'])
        q.update(matchedRateVersion=1, rateEffectsModel=electronics.freeze(settings))
        flags['rateEffects'] = True
    _validate(q)


def enrich(q, scanner, acq, args):
    """Verify frozen models without rerunning singles, scatter or survival on replay."""
    _validate(q)
    if any(q['acquisitionPhysics'].get(k) for k in ('scatter', 'randoms', 'rateEffects')):
        if not (acq/'ab6-background-ready').is_file():
            raise ValueError('Acquisition prerequisites are incomplete')


def stage(q, r):
    for key in ('matchedScatterVersion', 'matchedRateVersion', 'rateEffectsModel',
                'matchedRandomsVersion', 'randomsModel'):
        if key in q:
            r[key] = q[key]


def receipts(q, r, acq):
    for flag, name, key in (
            ('randoms', 'randoms-v104/background/blocks.json', 'randomsBackgroundSha256'),
            ('rateEffects', 'rate-effects-v105/matched/receipt.json', 'rateReceiptSha256'),
            ('scatter', 'scatter-v123/inventory.json', 'scatterInventorySha256')):
        if q['acquisitionPhysics'].get(flag):
            if flag == 'scatter':
                import json
                audit = json.loads((acq / 'scatter-report.json').read_bytes())
                if audit.get('settings') != q['scatterModel']['settings']:
                    raise ValueError('Saved scatter settings differ from the request')
                if audit.get('contract') == 'miphys-object-sss-dss-v94':
                    name = 'scatter-v94/matched-inventory.json'
            r[key] = hashlib.sha256((acq / name).read_bytes()).hexdigest()
