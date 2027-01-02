"""Bind ordinary Geant4 histories to the shared MIPHYS quantitative operators.

The Engine source defines the scan-start reference and correction models. The
event sample has its own measured exposure. No detector response, electronic
gate, Poisson sampler or timing jitter is applied here to measured counts.
"""
import math

from . import _local_modules

_local_modules()

from miphys_empirical_detector_v109 import descriptor
from miphys_mc_absolute_v346 import (history_exposure, selected_classes,
                                     verify_digitizer_v347, positive)


def _same_number(value, target):
    return type(value) in (float, int) and math.isclose(value, target, rel_tol=0, abs_tol=1e-8)


def _geometry(g, expected, exported=False):
    """Compare physical crystal indices and spacing, ignoring UI-only fields."""
    blocks = g.get('blocks') if exported else (g.get('ring') or {}).get('blocks')
    if g.get('type') != 'ring' or type(blocks) is not int or blocks != expected['ring']['blocks']:
        raise ValueError('HM scanner ring differs from the Engine scanner')
    for key in ('faceToFaceCm', 'detectorDepthCm', 'axialLengthCm'):
        if key in expected and not _same_number(g.get(key), expected[key]):
            raise ValueError('HM scanner geometry differs in ' + key)
    seg, ref = g.get('segmentation') or {}, expected['segmentation']
    if seg.get('mode') != 'physical-crystals':
        raise ValueError('HM requires physical crystal indexing')
    for key in ('miniBlocksTangential', 'miniBlocksAxial', 'axialBlockRings',
                'crystalsPerMiniTangential', 'crystalsPerMiniAxial'):
        if type(seg.get(key)) is not int or seg[key] != ref[key]:
            raise ValueError('HM crystal indexing differs in ' + key)
    for key in ('crystalSizeTangentialMm', 'crystalSizeAxialMm', 'crystalGapMm',
                'miniBlockGapMm', 'axialBlockGapMm'):
        if not _same_number(seg.get(key, 0), ref.get(key, 0)):
            raise ValueError('HM crystal dimensions differ in ' + key)


def _readout(q, experiment, export):
    effects = export['geant4Effects']
    detector = experiment['scanner'].get('detector') or {}
    coincidence = experiment['acquisition']['coincidence']
    window = coincidence.get('windowNs', 4)
    if q.get('randomsModel') and not _same_number(window, q['randomsModel']['windowNs']):
        raise ValueError('HM coincidence window differs from the singles model')
    if q.get('tofModel') and not _same_number(window, q['tofModel']['randomHalfWindowPs']/1000):
        raise ValueError('HM coincidence window differs from the TOF model')

    def check_energy(label, band, resolution):
        threshold = effects.get('energyLowKeV', 0)
        if (coincidence.get('energyWindowKeV') != band
                or not _same_number(effects.get('energyBlurPercent'), resolution)
                or type(threshold) not in (float, int) or not 0 <= threshold <= band[0]):
            raise ValueError('HM energy window, threshold or resolution differs from ' + label)

    for key in ('scatterModel', 'energyEfficiencyModel', 'crystalModel'):
        model = q.get(key)
        if model:
            check_energy(key, model['energyWindowKeV'], model['energyResolutionFwhmPercentAt511'])
    readout = effects.get('readout', 'crystal')
    if (readout not in ('crystal', 'block-winner')
            or (export.get('detectorReadout') or {}).get('aggregation', readout) != readout):
        raise ValueError('Unknown or inconsistent HM detector readout')
    if q.get('empiricalDetectorModel'):
        model = descriptor(q)
        check_energy('#12', model['windowKeV'], model['resolutionPercent'])
        if model.get('readout', 'crystal') != readout:
            raise ValueError('HM detector aggregation differs from #12 characterization')
        if model.get('material') and model['material'] != detector.get('material'):
            raise ValueError('HM crystal material differs from #12 characterization')
    if effects.get('detectorPsf', False) is not bool(q.get('detectorPsfModel')):
        raise ValueError('HM spatial localization switch differs from #6')
    if effects.get('detectorPsf'):
        psf = detector.get('intrinsicPsf') or {}
        expected = (q.get('detectorPsfModel') or {}).get('settings')
        if not expected or any(psf.get(k) != v for k, v in expected.items()):
            raise ValueError('HM additional spatial blur differs from the #6 model')


def validate_definition(q, experiment, export):
    """Cheap, coordinator-only checks before allocating or starting transport."""
    effects = export.get('geant4Effects') or {}
    physics = q['acquisitionPhysics']
    if (effects.get('contract') != 'miphys-geant4-effects-v145'
            or export.get('referenceBenchmark') or export.get('phaseSpaceReplayV347')
            or any((export.get(key) or {}).get('enabled')
                   for key in ('pssource', 'optical', 'intrinsicBackground'))):
        raise ValueError('HM requires ordinary Geant4 PET transport with a v145 effect receipt')
    stamp = export.get('experimentFingerprint')
    if (not isinstance(stamp, str) or not stamp or not experiment.get('id')
            or export.get('experimentId', experiment['id']) != experiment['id']
            or (experiment.get('fingerprints') or {}).get('scientific', stamp) != stamp):
        raise ValueError('HM experiment and export identities differ')
    geometry = q['experiment']['scanner']['geometry']
    _geometry(experiment['scanner']['geometry'], geometry)
    if 'geometry' in export:
        _geometry(export['geometry'], geometry, exported=True)
    setup = export['acquisition']
    for key in ('coincidence', 'throughput'):
        if key in setup and setup[key] != experiment['acquisition'].get(key):
            raise ValueError('HM exported acquisition differs in ' + key)
    if 'seed' in setup and setup['seed'] != experiment['acquisition'].get('randomSeed'):
        raise ValueError('HM Geant4 seed differs from the export')
    digitizer = export.get('digitizerV347') or {}
    if (experiment['acquisition'].get('throughput') or {}).get('enabled') or digitizer.get('genericThroughput'):
        raise ValueError('Use matched #9 electronics for quantitative HM instead of generic throughput')
    for native, mc in (('positronRange', 'positronRange'), ('nonCollinearity', 'nonCollinearity'),
                       ('attenuation', 'attenuation'), ('scatter', 'objectScatter')):
        if effects.get(mc) is not bool(physics.get(native)):
            raise ValueError('HM acquisition physics differs in ' + native)
    # WEBWORLD localizes #6 during digitization, independently of whether
    # Geant4 scored incident photons or transported them inside the crystal.
    transport = bool(physics.get('energyEfficiency') or physics.get('empiricalDetector'))
    if effects.get('detectorTransport') is not transport:
        raise ValueError('HM physical detector transport differs from the selected detector model')
    unit = 'parent radioactive decay' if effects['positronRange'] else 'emitted photon pair'
    if effects.get('historyUnit') != unit:
        raise ValueError('HM history unit differs from the Geant4 positron transport setting')
    if effects['positronRange'] and not (effects['attenuation'] and effects['nonCollinearity']
                                         and effects.get('nonCollinearityModel') == 'native'):
        raise ValueError('Geant4 positron transport requires materials and native annihilation')
    for key, name, model in (('rateEffects', 'rate', 'rateEffectsModel'),
                             ('crystalVariation', 'crystal', 'crystalModel')):
        if (effects.get(key, False) is not bool(physics.get(key))
                or digitizer.get(name) != (q.get(model) or {}).get('settings')):
            raise ValueError('HM Geant4 digitizer differs in ' + key)
    counts = q['countStatisticsModel']
    activity = counts['source']['fullSourceActivityBq']
    clock = export.get('sourceClockV346b')
    if (physics.get('randoms') or physics.get('rateEffects')) and not clock:
        raise ValueError('HM #8 or #9 requires a yield-aware Geant4 source clock')
    if clock:
        if (clock.get('historyUnit') != unit or clock.get('isotope') != counts['isotope']
                or clock.get('positronYield') != counts['nuclearData']['positronYield']):
            raise ValueError('HM clock isotope, positron yield or history unit differs from the source')
        if (clock.get('contract') == 'miphys-ac3-timed-v1'
                and clock.get('durationSeconds') != counts['settings']['durationSeconds']):
            raise ValueError('HM AC3 acquisition duration differs from the Engine duration')
    sources = export.get('sources') or []
    if (experiment['source']['radionuclide']['id'] != counts['isotope'] or not sources
            or any(s['radionuclide']['id'] != counts['isotope'] or type(s.get('weightBq')) not in (float, int)
                   or not 0 <= s['weightBq'] < math.inf for s in sources)
            or not all(math.isclose(value, activity, rel_tol=2e-6, abs_tol=1e-5)
                       for value in (math.fsum(s['weightBq'] for s in sources), counts['source']['rasterActivityBq']))):
        raise ValueError('HM requires one matching isotope and complete scan-start activity in the Engine grid')
    _readout(q, experiment, export)


def calibration(q, metadata, prepared):
    """Verify executed history and digitizer receipts before admitting coincidences."""
    experiment, export = metadata['experiment'], metadata['export']
    summary = metadata['summary']
    validate_definition(q, experiment, export)
    if (prepared.get('contract') != 'miphys-prepared-coincidences-v1'
            or prepared.get('experimentFingerprint') != export['experimentFingerprint']
            or type(summary.get('measuredSingles')) is not int or summary['measuredSingles'] < 0
            or type(prepared.get('measuredSingles')) is not int
            or prepared.get('measuredSingles') != summary['measuredSingles']):
        raise ValueError('HM sorted coincidence receipt differs from the Geant4 measurement')
    cal = history_exposure(q['countStatisticsModel'], export, metadata['run'], summary, experiment)
    physics = q['acquisitionPhysics']
    cal['includedClasses'] = selected_classes('matched', physics)
    cal['nativeRandoms'] = bool(physics.get('randoms'))
    if (cal['nativeRandoms'] or physics.get('rateEffects')) and not cal['sourceClockVerified']:
        raise ValueError('HM #8 or #9 requires a verified source clock')
    cal['digitizerV347'] = verify_digitizer_v347(q, export, summary, prepared, q['cache'])
    if physics.get('rateEffects'):
        # Rate losses break the simple no-dead-time stationary i1/i2 adjustment.
        cal['nativeIntegratedToStationaryRandomFactor'] = 1.0
        cal['rateComparison'] = ('AC3 timed exposure' if cal['timedClockVerified'] else
                                 'Stationary electronics compared to a decay-integrated correction model')
    if q.get('tofModel'):
        effects = export['geant4Effects']
        width = effects.get('timingFwhmPs', 0)
        if width:
            width = positive(width, 'HM timing FWHM') * (1 if effects.get('timingMode') == 'ctr' else math.sqrt(2))
        target = q['tofModel']['settings']['timingFwhmPs']
        cal['timingComparison'] = dict(nativeCtrFwhmPs=target, geant4AddedCtrFwhmPs=width,
                                       matchedAddedWidth=math.isclose(width, target, rel_tol=1e-8),
                                       note='Measured deposition times retained without added jitter')
    return cal
