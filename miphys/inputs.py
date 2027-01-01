"""Readers for independent HD scanner, scene, source, acquisition and OSEM documents.

All filenames inside a document are relative to the document. Runtime objects
are derived from values and calibration bytes, never from a preset name.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

from . import _local_modules, effects

_local_modules()

import numpy as np


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key {key!r}')
        result[key] = value
    return result


def _float(text):
    n = float(text)
    if not math.isfinite(n):
        raise ValueError('JSON numbers must be finite')
    return n


def _parse(text):
    obj = json.loads(text, object_pairs_hook=_unique, parse_float=_float, parse_constant=_float)
    if not isinstance(obj, dict):
        raise ValueError('Expected a JSON object')
    return obj


def _keys(obj, label, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError(f'{label} must be an object')
    missing = set(required) - obj.keys()
    unexpected = obj.keys() - set(required) - set(optional)
    if missing:
        raise ValueError(f'{label} missing {sorted(missing)}')
    if unexpected:
        raise ValueError(f'{label} has unsupported fields {sorted(unexpected)}')


def _read(path, kind, required, optional=(), *, digest_key=None):
    raw = Path(path).read_bytes()
    obj = _parse(raw.decode('utf-8-sig'))
    schema = f'miphys-{kind}-v1'
    if obj.pop('schema', None) != schema:
        raise ValueError(f'{path} requires schema {schema}')
    _keys(obj, kind, required, optional)
    if digest_key:
        obj[digest_key] = hashlib.sha256(raw).hexdigest()
    return obj


def _number(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _booleans(obj, fields):
    for field in fields:
        if type(obj[field]) is not bool:
            raise ValueError(f'Expected true or false for {field}')


def _vector(value, length, label):
    if not isinstance(value, list) or len(value) != length or not all(map(_number, value)):
        raise ValueError(f'{label} requires {length} finite numbers')
    return value


def _acceptance(rule):
    _keys(rule, 'acceptance', ['mode'], ['excludedPairs', 'maxAngleDeg', 'maxRingDifference'])
    mode = rule['mode']
    if mode not in ('pair-angle', 'ring-difference', 'angle-and-ring'):
        raise ValueError('Unsupported pair acceptance mode')
    if mode != 'ring-difference':
        angle = rule.get('maxAngleDeg')
        if not _number(angle) or not 0 <= angle <= 90:
            raise ValueError('Expected maxAngleDeg in [0, 90]')
    elif 'maxAngleDeg' in rule:
        raise ValueError('Use angle-and-ring to include an angle limit')
    if mode != 'pair-angle':
        limit = rule.get('maxRingDifference')
        if type(limit) is not int or limit < 0:
            raise ValueError('Expected a nonnegative integer maxRingDifference')
    elif 'maxRingDifference' in rule:
        raise ValueError('Use angle-and-ring to include a ring limit')
    excluded = rule.get('excludedPairs', [])
    if not isinstance(excluded, list) or any(
            not isinstance(p, list) or len(p) != 2 or p[0] == p[1] or
            not all(isinstance(x, str) for x in p) for p in excluded):
        raise ValueError('Expected a list of excluded detector ID pairs')


def _calibration(path, geometry, dimensions):
    from miphys_directional_detector_v111 import Table
    from miphys_empirical_detector_v109 import CONTRACT
    from miphys_siddon_part1 import scanner as parse_geometry

    raw = path.read_bytes().decode('utf-8-sig')
    data = _parse(raw)
    if 'payload' in data:
        _keys(data, 'calibration envelope', ['payload', 'contract', 'sha256'])
        if data['contract'] != CONTRACT or not isinstance(data['payload'], str):
            raise ValueError('Invalid detector calibration envelope')
        raw = data['payload']
        if hashlib.sha256(raw.encode()).hexdigest() != data['sha256']:
            raise ValueError('Detector calibration checksum mismatch')
        data = _parse(raw)
    if (data.get('contract') != CONTRACT or data.get('mode') != 'directional-v111'
            or data.get('referenceSurface') != 'entrance'
            or data.get('illuminationOrigin') != 'entrance-v111'):
        raise ValueError('Calibration requires a directional-v111 entrance response')
    if any(type(data.get(k)) is not int or data[k] != v for k, v in dimensions.items()):
        raise ValueError('Calibration dimensions differ from the supplied scanner')
    try:
        g = data['geometry']
        seg = g['segmentation']
        if (g['type'] != 'ring' or g['ring']['blocks'] != dimensions['faces']
                or any(type(seg[k]) is not int or seg[k] < 1
                       for k in ('miniBlocksTangential', 'miniBlocksAxial', 'axialBlockRings',
                                 'crystalsPerMiniTangential', 'crystalsPerMiniAxial'))
                or seg['miniBlocksTangential'] * seg['crystalsPerMiniTangential'] != dimensions['tangential']
                or seg['axialBlockRings'] * seg['miniBlocksAxial'] * seg['crystalsPerMiniAxial'] != dimensions['axial']):
            raise ValueError('Calibration geometry and dimensions disagree')
        calibrated = parse_geometry({'scanner': {'geometry': g}})
        for key in ('ids', 'centers', 'blocks', 'crystalSizeMm', 'boreNormals'):
            if not np.array_equal(geometry[key], calibrated[key]):
                raise ValueError(f'Calibration geometry mismatch for {key}')
        window = _vector(data['windowKeV'], 2, 'windowKeV')
        if not 0 <= window[0] < window[1]:
            raise ValueError('Invalid calibration energy window')
        if not _number(data['resolutionPercent']) or data['resolutionPercent'] < 0:
            raise ValueError('Invalid calibration energy resolution')
        axes = data['axes']
        for field in ('windowKeV', 'resolutionPercent', 'readout'):
            if field in axes and axes[field] != data.get(field):
                raise ValueError(f'Calibration {field} differs from axes')
        if type(axes['entryGrid']) is not int:
            raise ValueError('Calibration entryGrid must be an integer')
        for axis in ('polarDeg', 'azimuthDeg'):
            _vector(axes[axis], len(axes[axis]), axis)
        for cell in data['cells']:
            if (any(type(x) is not int for x in (*cell['position'], *cell['entry']))
                    or not all(_number(cell[k]) for k in ('acceptance', 'polarDeg', 'azimuthDeg'))
                    or not all(_number(e['probability']) for e in cell['kernel'])):
                raise ValueError('Invalid directional cell')
        # Same coverage, per-cell probability and endpoint checks as FastTable.
        Table(data, geometry)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as e:
        raise ValueError(f'Malformed detector calibration in {path}: {e}') from e
    dimensions['entryGrid'] = axes['entryGrid']
    return dict(contract=CONTRACT, payload=raw, sha256=hashlib.sha256(raw.encode()).hexdigest())


def scanner(path):
    """Load ring geometry, optional acceptance limits and optional #12 calibration."""
    from miphys_siddon_part1 import scanner as parse_geometry

    doc = _read(path, 'scanner', ['geometry'], ['calibration', 'acceptance', 'definition'])
    g = doc['geometry']
    _keys(g, 'geometry', ['type', 'ring', 'segmentation', 'faceToFaceCm', 'detectorDepthCm'],
          ['axialLengthCm'])
    if g['type'] != 'ring':
        raise ValueError('File input requires a physical-crystal ring')
    _keys(g['ring'], 'ring', ['blocks'])
    seg = g['segmentation']
    counts = ('miniBlocksTangential', 'miniBlocksAxial', 'axialBlockRings',
              'crystalsPerMiniTangential', 'crystalsPerMiniAxial')
    sizes = ('crystalSizeTangentialMm', 'crystalSizeAxialMm')
    gaps = ('crystalGapMm', 'miniBlockGapMm', 'axialBlockGapMm')
    _keys(seg, 'segmentation', ['mode', *counts, *sizes], gaps)
    if seg['mode'] != 'physical-crystals':
        raise ValueError('Expected physical-crystals segmentation')
    n = g['ring']['blocks']
    if type(n) is not int or n < 8 or any(type(seg[k]) is not int or seg[k] < 1 for k in counts):
        raise ValueError('Expected at least 8 faces and positive integer crystal counts')
    if not all(_number(g[k]) and g[k] > 0 for k in ('faceToFaceCm', 'detectorDepthCm', 'axialLengthCm')
               if k in g) or not all(_number(seg[k]) for k in sizes + gaps if k in seg):
        raise ValueError('Expected finite numeric detector dimensions')
    dimensions = dict(faces=n,
                      tangential=seg['miniBlocksTangential'] * seg['crystalsPerMiniTangential'],
                      axial=seg['axialBlockRings'] * seg['miniBlocksAxial'] * seg['crystalsPerMiniAxial'])
    if math.prod(dimensions.values()) >= 2**32:
        raise ValueError('Detector identifiers exceed the uint32 range')
    scene = dict(scanner=dict(geometry=g))
    if 'definition' in doc:
        if not isinstance(doc['definition'], dict):
            raise ValueError('Expected scanner definition object')
        scene['scanner']['definition'] = doc['definition']
    if 'acceptance' in doc:
        _acceptance(doc['acceptance'])
        scene['acquisition'] = dict(coincidence=dict(acceptance=doc['acceptance']))
    parsed = parse_geometry(scene)
    if 'axialLengthCm' in g and 10 * g['axialLengthCm'] + 1e-9 < parsed['axialExtentMm']:
        raise ValueError('Axial detector length is shorter than the segmented crystal stack')
    model = None
    if 'calibration' in doc:
        if not isinstance(doc['calibration'], str) or not doc['calibration'].strip():
            raise ValueError('calibration must be a JSON filename')
        model = _calibration(Path(path).parent / doc['calibration'], parsed, dimensions)
    identity = dict(scene=scene, calibration=model['sha256'] if model else None)
    raw = json.dumps(identity, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return dict(scene=scene, dimensions=dimensions, model=model,
                sha256=hashlib.sha256(raw.encode()).hexdigest())


class _HashedStream:
    """Hash the complete NPY file while NumPy reads it, including header bytes."""
    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()

    def read(self, n):
        buf = self.stream.read(n)
        self.sha.update(buf)
        return buf


def _checksum(doc, key):
    if key not in doc:
        return None
    value = doc[key]
    if (not isinstance(value, str) or len(value) != 64 or
            any(c not in '0123456789abcdef' for c in value)):
        raise ValueError(f'{key} must be a lowercase SHA-256 hex digest')
    return value


def _volume(value, path, grid, label, checksum=None):
    if isinstance(value, str) and value.lower().endswith('.npy'):
        with (Path(path).parent / value).open('rb') as stream:
            reader = _HashedStream(stream) if checksum else stream
            a = np.lib.format.read_array(reader, allow_pickle=False)
            if checksum and reader.sha.hexdigest() != checksum:
                raise ValueError(f'{label} file checksum mismatch')
            if stream.read(1):
                raise ValueError(f'{label} has trailing data')
    elif isinstance(value, list):
        if checksum:
            raise ValueError(f'{label} file checksum requires an external .npy array')
        if any(not isinstance(plane, list) or any(
                not isinstance(row, list) or not all(map(_number, row)) for row in plane
                ) for plane in value):
            raise ValueError(f'Expected a numeric ZYX array for {label}')
        a = np.asarray(value)
    else:
        raise ValueError(f'{label} must be a .npy filename or ZYX array')
    if a.dtype.kind not in 'iuf' or a.shape != tuple(reversed(grid)):
        raise ValueError(f'{label} must be a real array with ZYX shape {grid[::-1]}')
    dtype = np.dtype('<f8' if label == 'activity' else '<f4')
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > np.finfo(dtype).max:
        raise ValueError(f'{label} values must be finite, nonnegative and fit {dtype.name}')
    return np.ascontiguousarray(a, dtype=dtype)


def _placement(doc):
    grid = _vector(doc['grid'], 3, 'grid')
    if any(type(n) is not int or not 1 <= n <= 32767 for n in grid) or math.prod(grid) >= 2**32:
        raise ValueError('Expected grid dimensions from 1 to 32767 with fewer than 2^32 voxels')
    fov = _vector(doc['fovMm'], 3, 'fovMm')
    center = _vector(doc.get('centerMm', [0, 0, 0]), 3, 'centerMm')
    if any(d / n <= 0 or c - d/2 >= c + d/2 or abs(c) + d/2 > float(np.finfo('f4').max)
           for d, n, c in zip(fov, grid, center)):
        raise ValueError('Expected positive FOV dimensions and finite NIfTI coordinates')
    return dict(grid=grid, fovMm=fov, nativeSliceMm=fov[2]/grid[2], centerMm=center)


def _support(spec):
    """Resolve a portable support into the existing analytic geometry contract."""
    _keys(spec, 'support', ['type', 'sizeCm', 'centerCm', 'mu511CmInv'], ['sagittaCm', 'segmentCount'])
    kind, mu = spec['type'], spec['mu511CmInv']
    size = _vector(spec['sizeCm'], 3, 'support sizeCm')
    center = _vector(spec['centerCm'], 3, 'support centerCm')
    if kind not in ('box', 'curved-slab') or min(size) <= 0 or not _number(mu) or mu < 0:
        raise ValueError('Invalid support geometry or 511 keV coefficient')
    g = dict(type=kind, sizeCm=dict(zip('xyz', size)))
    if kind == 'curved-slab':
        sag, n = spec.get('sagittaCm'), spec.get('segmentCount')
        if not _number(sag) or not 0 <= sag < size[0]/2 or type(n) is not int or not 8 <= n <= 256:
            raise ValueError('Invalid curved support sagitta or segment count')
        g.update(sagittaCm=sag, segmentCount=n)
    elif 'sagittaCm' in spec or 'segmentCount' in spec:
        raise ValueError('Only curved supports have a sagitta or segment count')
    return dict(roles=['support', 'attenuator'], geometry=g,
                transform=dict(translationCm=dict(zip('xyz', center))),
                material=dict(kind='effective-hardware', mu511CmInv=mu))


def _attenuation(spec, path, grid):
    """Keep the original attenuation samples and their own scanner-space transform."""
    _keys(spec, 'attenuation', ['units', 'values'], ['sha256', 'dims', 'affineMm', 'support'])
    if ('dims' in spec) != ('affineMm' in spec):
        raise ValueError('Specify attenuation dims and affineMm together')
    dims = _vector(spec.get('dims', grid), 3, 'attenuation dims')
    if (spec['units'] != 'cm^-1' or any(type(n) is not int or n < 1 for n in dims)
            or math.prod(dims) > 67108864):
        raise ValueError('Expected a cm^-1 attenuation map of at most 67108864 voxels')
    result = {}
    if 'affineMm' in spec:
        affine = _vector(spec['affineMm'], 12, 'attenuation affineMm')
        matrix = np.asarray(affine, dtype=float).reshape(3, 4)[:, :3]
        with np.errstate(over='ignore', invalid='ignore'):
            det = np.linalg.det(matrix)
        if not math.isfinite(det) or abs(det) < 1e-12:
            raise ValueError('Singular or invalid attenuation affine')
        result['attenuationGeometry'] = dict(dims=dims, affineMm=affine)
    if 'support' in spec:
        if 'affineMm' not in spec:
            raise ValueError('An attenuation support requires explicit map dimensions and affineMm')
        result['attenuationSupport'] = _support(spec['support'])
    result['attenuation'] = _volume(spec['values'], path, dims, 'attenuation', _checksum(spec, 'sha256'))
    return result


def scene(path):
    """Read a resolved HD scene in scanner coordinates, with optional 511 keV attenuation."""
    doc = _read(path, 'scene', ['grid', 'fovMm', 'centerMm', 'attenuation'],
                ['provenance', 'materialField'], digest_key='sceneSha256')
    # Placement is already resolved in the grid. Never apply a provenance
    # transform a second time or use it to recreate source/material objects.
    if 'provenance' in doc and not isinstance(doc['provenance'], dict):
        raise ValueError('Expected a scene provenance object')
    placement = _placement(doc)
    spec = doc['attenuation']
    mu = _attenuation(spec, path, placement['grid']) if spec is not None else dict(attenuation=None)
    return dict(**placement, materialField=doc.get("materialField"), **mu, sceneSha256=doc['sceneSha256'])


def source(path, *, scene_path=None):
    """Read scan-start activity and require exact alignment to an optional scene."""
    from miphys_count_statistics_v96 import CATALOG

    doc = _read(path, 'source', ['grid', 'fovMm', 'isotope', 'units', 'referenceTime', 'activity'],
                ['centerMm', 'attenuation', 'materialField', 'activitySha256', 'normalization',
                 'fullSourceActivityBq', 'rasterActivityBq'], digest_key='sourceSha256')
    if doc['referenceTime'] != 'scan-start' or doc['units'] != 'Bq/mm3':
        raise ValueError('Expected scan-start activity concentration in Bq/mm3')
    placement = _placement(doc)
    out = dict(**placement, attenuation=None, sourceSha256=doc['sourceSha256'])
    if 'materialField' in doc:
        if scene_path is not None:
            raise ValueError('When using a scene specify materialField only there')
        out['materialField'] = doc['materialField']
    if scene_path is not None:
        if 'attenuation' in doc:
            raise ValueError('When using a scene, specify attenuation only in the scene')
        resolved = scene(scene_path)
        for key in ('grid', 'fovMm', 'centerMm'):
            if resolved[key] != placement[key]:
                raise ValueError(f'Scene and source disagree on {key}')
        out.update(resolved)
    elif 'attenuation' in doc:
        out.update(_attenuation(doc['attenuation'], path, placement['grid']))
    iso = doc['isotope']
    if not isinstance(iso, str) or iso not in _parse(CATALOG.read_bytes())['isotopes']:
        raise ValueError('Unknown count isotope')
    activity = _volume(doc['activity'], path, placement['grid'], 'activity',
                       _checksum(doc, 'activitySha256'))
    if not activity.any():
        raise ValueError('The source must include nonzero activity')
    # Exported concentration has already been normalized. Retain the original
    # full and rasterized totals for calibration checks, without rescaling.
    if 'normalization' in doc:
        if doc['normalization'] not in ('total-activity', 'voxel-activity'):
            raise ValueError('Unknown activity normalization')
        out['normalization'] = doc['normalization']
    if 'fullSourceActivityBq' in doc or 'rasterActivityBq' in doc:
        full, raster = doc.get('fullSourceActivityBq'), doc.get('rasterActivityBq')
        if not all(_number(a) and a > 0 for a in (full, raster)):
            raise ValueError('Expected positive fullSourceActivityBq and rasterActivityBq')
        volume = math.prod(placement['fovMm']) / math.prod(placement['grid'])
        actual = float(activity.sum(dtype=np.float64)) * volume
        if (not math.isfinite(actual) or actual > full * (1 + 2e-6)
                or abs(actual - raster) > max(1e-5, actual * 2e-6)):
            raise ValueError('Source raster activity mismatch')
        out.update(fullSourceActivityBq=full, rasterActivityBq=raster)
    return dict(out, activity=activity, isotope=iso)


def support_shapes(experiment):
    """Use the same box decomposition for singles and the primary projector."""
    from cached_effects import attenuation_shapes
    return [{k: v for k, v in s.items() if k != 'id'}
            for s in attenuation_shapes(experiment, skip_voxel=True)]


def attenuation_descriptor(source, folder):
    """Validate #3 without writing files. Legacy inputs inherit the emission grid."""
    from miphys_voxel_attenuation_v68 import metadata, validate_additional_shapes

    path = Path(folder).resolve() / 'attenuation.f32'
    mu = source['attenuation']
    if mu is None:
        raise ValueError('Missing source attenuation map')
    placement = source.get('attenuationGeometry')
    if placement is None:
        step = np.asarray(source['fovMm']) / source['grid']
        first = np.asarray(source['centerMm']) - (np.asarray(source['grid']) - 1)*step/2
        placement = dict(dims=source['grid'], affineMm=np.column_stack((np.diag(step), first)).ravel().tolist())
    if mu.shape != tuple(reversed(placement['dims'])):
        raise ValueError('Attenuation dimensions differ from the payload')
    frozen = dict(contract='miphys-voxel-mu-v68', units='cm^-1', dtype='float32-le',
                  path=str(path), **placement, sha256=hashlib.sha256(mu).hexdigest())
    metadata(frozen)
    if 'attenuationSupport' in source:
        shapes = support_shapes(dict(scene=dict(objects=[source['attenuationSupport']])))
        frozen.update(additionalShapes=shapes, composition='disjoint-map-and-analytic-v292')
        if 'supportBackgroundCmInv' in source:
            frozen.update(composition='support-contact-v1', supportBackgroundCmInv=source['supportBackgroundCmInv'])
            frozen['supportContact'] = validate_additional_shapes(frozen, mu)
        else:
            validate_additional_shapes(frozen)
    return frozen


def freeze_attenuation(source, folder):
    """Store the original X-fastest samples once for acquisition and replay."""
    frozen = attenuation_descriptor(source, folder)
    with Path(frozen['path']).open('xb') as stream:
        stream.write(memoryview(source['attenuation']).cast('B'))
    return frozen


def acquisition(path):
    """Validate physical-count settings, optional randoms model and pair limits."""
    doc = _read(path, 'acquisition', ['durationSeconds', 'seed', 'poisson', 'empiricalDetector',
                'randoms', 'attenuation', 'maxObliquityDeg'], ['maxRingDifference', *effects.OPTIONAL])
    _booleans(doc, ('poisson', 'empiricalDetector', 'attenuation'))
    if not _number(doc['durationSeconds']) or not 0 < doc['durationSeconds'] <= 31557600:
        raise ValueError('Expected 0 < durationSeconds <= 31557600')
    if type(doc['seed']) is not int or not 0 <= doc['seed'] < 2**32:
        raise ValueError('Expected a uint32 count seed')
    angle = doc['maxObliquityDeg']
    if not _number(angle) or not 0 <= angle <= 90:
        raise ValueError('maxObliquityDeg must be between 0 and 90')
    limit = doc.setdefault('maxRingDifference', None)
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError('Expected a nonnegative integer maxRingDifference or null')
    randoms = doc['randoms']
    if randoms is False:
        doc['randoms'] = None
    else:
        from miphys_randoms_v104 import freeze
        _keys(randoms, 'randoms', ['windowNs'], ['sourceGrid', 'detectorTangential', 'detectorAxial'])
        doc['randoms'] = freeze({k: v for k, v in randoms.items() if k != 'windowNs'},
                                randoms['windowNs'])
    return doc


def counts(source, acquisition):
    """Build the existing runtime's immutable exposure and activity record."""
    from miphys_count_statistics_v96 import CATALOG, CONTRACT, digest, validate

    isotope = source['isotope']
    nuclear = _parse(CATALOG.read_bytes())['isotopes'][isotope]
    decay = math.log(2) / nuclear['halfLifeSeconds']
    seconds = acquisition['durationSeconds']
    exposure = -math.expm1(-decay * seconds) * nuclear['positronYield'] / decay
    volume = math.prod(map(float, source['fovMm'])) / math.prod(source['grid'])
    activity = float(source['activity'].sum(dtype=np.float64)) * volume
    if not 0 < activity < math.inf:
        raise ValueError('Total scan-start activity must be finite and positive')
    model = dict(contract=CONTRACT, isotope=isotope, catalogSha256=digest(CATALOG),
                 nuclearData=nuclear, exposureSeconds=exposure,
                 settings={key: acquisition[key] for key in ('durationSeconds', 'seed', 'poisson')},
                 source=dict(contract='miphys-count-source-v96', inputUnits='Bq/mm3',
                             referenceTime='scan-start', fullSourceActivityBq=activity,
                             rasterActivityBq=activity))
    origin = model['source']
    for key in ('normalization', 'fullSourceActivityBq', 'rasterActivityBq'):
        if key in source:
            origin[key] = source[key]
    if (acquisition['randoms'] or acquisition.get('rateEffects', False) is not False) and origin['fullSourceActivityBq'] > origin['rasterActivityBq'] * (1 + 2e-6):
        raise ValueError('Singles/randoms requires the complete emitting source inside the native grid')
    validate(model)
    return model


def reconstruction(path):
    """Read a single OSEM recipe without modifying the acquisition configuration."""
    doc = _read(path, 'reconstruction', ['algorithm', 'iterations', 'subsets', 'corrections'])
    if (doc.pop('algorithm') != 'osem' or type(doc['iterations']) is not int
            or type(doc['subsets']) is not int or (doc['iterations'], doc['subsets']) != (3, 8)):
        raise ValueError('HD currently supports osem with 3 iterations and 8 subsets')
    flags = ('empiricalDetector', 'randoms', 'attenuation')
    _keys(doc['corrections'], 'corrections', flags, effects.CORRECTION)
    _booleans(doc['corrections'], doc['corrections'])
    return doc
