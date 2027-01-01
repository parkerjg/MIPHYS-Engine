"""Resolve one signed timing model for acquisition and ReQon."""
from pathlib import Path
import json
from miphys_tof_v106 import freeze


def configure(q, scanner, spec, src, device, args):
    model = spec.get('tof', False)
    if model is False:
        return
    if not isinstance(model, dict):
        raise ValueError('Expected tof settings or false')
    settings = dict(model)
    window = q.get('randomsModel', {}).get('windowNs')
    value = settings.pop('windowNs', window if window is not None else 4.)
    if window is not None and value != window:
        raise ValueError('Timing and singles coincidence windows differ')
    q.update(tofModel=freeze(settings, value, True), savedTimingVersion=311)
    q['acquisitionPhysics']['tof'] = True
    enrich(q, scanner, None, args)


def enrich(q, scanner, acq, args):
    if not q['acquisitionPhysics'].get('tof'):
        return
    model = q.get('tofModel') or {}
    if (q.get('savedTimingVersion') != 311 or not q.get('countStatisticsModel')
            or model != freeze(model.get('settings'), model.get('randomHalfWindowPs', 0)/1000, True)):
        raise ValueError('Invalid frozen TOF model')
    d = q['mergedProjectorV286']
    if d.get('onFlyPairs'):
        key = d.get('mpiRecipe') or d['geometryManifestSha256']
    else:
        m = json.loads((Path(scanner['geometry']) / 'manifest.json').read_bytes())
        geo = m.get('attenuationGeometryV309') or {}
        if not (geo.get('timingGeometryV311') or {}).get('passed'):
            raise ValueError('Use onfly or a V2 projector with verified v311 timing geometry')
        key = geo['sha256']
    scanner['timing'] = dict(geometrySha256=key, model=model)


def stage(q, r):
    if q['acquisitionPhysics'].get('tof'):
        r.update(tofModel=q['tofModel'], savedTimingVersion=q['savedTimingVersion'])
