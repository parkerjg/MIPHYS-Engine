"""Freeze native material fields and the source operators used by HD and ReQon."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import _local_modules

_local_modules()
import miphys_positron_range_v69 as pr
import miphys_gaussian_noncollinearity_v82 as nc

PLACEMENT = ('grid', 'fovMm', 'centerMm')
VACUUM = 65535


@lru_cache(maxsize=1)
def _library():
    raw = Path(nc.__file__).with_name('miphys_nc_material_library_v84.json').read_bytes().strip()
    data = json.loads(raw)
    key = data['libraryId']
    body = raw.replace(f'"libraryId":"{key}",'.encode(), b'', 1)
    if data['contract'] != 'miphys-nc-mixture-library-v84' or hashlib.sha256(body).hexdigest() != key:
        raise ValueError('Invalid non-collinearity material library')
    return data


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _same(a, b):
    return a.keys() == b.keys() and all(abs(a[k]-b[k]) <= 1e-8 for k in a)


def _materials(items):
    if not isinstance(items, list) or not 1 <= len(items) <= 512:
        raise ValueError('Expected 1–512 material definitions')
    catalog = pr.KernelLibrary().catalog
    library = _library()['materials']
    result, ids = [], set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Each material must be an object')
        m = dict(item)
        label = m.get('label')
        if type(label) is not int or not 0 <= label < VACUUM or label in ids:
            raise ValueError('Invalid or duplicate material label')
        ids.add(label)
        if 'name' in m and not isinstance(m['name'], str):
            raise ValueError('Material name must be a string')
        if 'catalogMaterial' in m:
            key = m['catalogMaterial']
            if not isinstance(key, str) or key not in catalog['materials'] and key not in library:
                raise ValueError(f'Unknown reference material {key}')
            if key in catalog['materials']:
                ref = catalog['materials'][key]
                density, composition = ref['density_g_cm3'], ref['mass_fractions']
            else:
                density, composition = library[key]['densityGcm3'], library[key]['composition']
            if 'densityGcm3' in m:
                rho = m['densityGcm3']
                if not _number(rho) or abs(rho-density) > 1e-8:
                    raise ValueError('Catalog material and supplied density disagree')
            if 'massFractions' in m:
                extra = m['massFractions']
                if (not isinstance(extra, dict) or any(not _number(x) for x in extra.values())
                        or not _same(extra, composition)):
                    raise ValueError('Catalog material and supplied composition disagree')
            if key in catalog['materials']:
                result.append(m)
                continue
            m.setdefault('name', m.pop('catalogMaterial'))
            m.update(massFractions=library[key]['composition'], densityGcm3=library[key]['densityGcm3'])
        rho, fractions = m.get('densityGcm3'), m.get('massFractions')
        if not _number(rho) or rho <= 0 or not isinstance(fractions, dict) or not fractions:
            raise ValueError('A custom material needs densityGcm3 and massFractions')
        if any(k not in catalog['elements'] or not _number(v) or v < 0 for k, v in fractions.items()):
            raise ValueError('Invalid elemental composition')
        total = sum(fractions.values())
        if abs(total-1) > 1e-3:
            raise ValueError('Material mass fractions must sum to one within table rounding')
        m.setdefault('inputMassFractionSum', total)
        m['massFractions'] = {k: v / total for k, v in fractions.items() if v > 0}
        result.append(m)
    return result


def _field(src, args, field, name, allow_vacuum=False):
    if not isinstance(field, dict) or set(field) - {'labels', 'sha256', 'materials'}:
        raise ValueError('Expected materialField with labels, materials and optional sha256')
    materials = _materials(field.get('materials'))
    grid = {k: src[k] for k in PLACEMENT}
    shape = tuple(grid['grid'][::-1])
    labels = field.get('labels')
    if type(labels) is int and 0 <= labels <= VACUUM:
        data = np.full(shape, labels, dtype='<u2')
    elif isinstance(labels, str) and labels:
        path = Path(args.scene or args.source).resolve().parent / labels
        size = 2 * math.prod(shape)
        if path.suffix.lower() == '.npy':
            if not size < path.stat().st_size <= size+65536:
                raise ValueError('Material label file size differs from the native grid')
            with path.open('rb') as stream:
                data = np.lib.format.read_array(stream, allow_pickle=False)
                if stream.read(1):
                    raise ValueError('Material labels have trailing data')
            if data.dtype != '<u2' or data.shape != shape:
                raise ValueError('Expected native ZYX uint16-le material labels')
            data = np.ascontiguousarray(data)
        else:
            if path.stat().st_size != size:
                raise ValueError('Expected raw native uint16-le material labels')
            data = np.fromfile(path, dtype='<u2').reshape(shape)
    else:
        raise ValueError('materialField.labels must be a uint16 label or filename')
    digest = hashlib.sha256(data).hexdigest()
    if 'sha256' in field and digest != field['sha256']:
        raise ValueError('Material map checksum mismatch')
    missing = set(np.unique(data)) - {m['label'] for m in materials} - {VACUUM}
    if missing:
        raise ValueError(f'Missing material definition for label {min(missing)}')
    if not allow_vacuum and np.any((data == VACUUM) & (src['activity'] > 0)):
        raise ValueError('Positive activity lies in vacuum or undefined material')
    meta = dict(contract='miphys-native-materials-v69r', dims=grid['grid'], grid=grid,
                dtype='uint16-le', sampling='nearest-native-voxel-center', vacuumLabel=VACUUM,
                sha256=digest, path=str(Path(args.output).resolve() / name))
    return dict(materials=materials, materialMap=meta), data


def _mixture(m, library):
    key = m.get('catalogMaterial')
    if key is None:
        key = next((k for k, v in library['materials'].items()
                    if _same(m['massFractions'], v['composition'])), None)
    entry = library['materials'].get(key)
    if not entry or entry['fit']['passed'] is not True:
        raise ValueError(f"No accepted Gaussian fit for material {m['label']}")
    return dict(libraryMaterial=key, libraryId=library['libraryId'],
                **{k: entry[k] for k in ('responseId', 'components', 'fit', 'provenance')})


def _width(value):
    if not _number(value) or not 0 < value <= 5:
        raise ValueError('Gaussian angular FWHM must be in (0, 5] degrees')
    return float(value)


def _angular(settings, field, geometry):
    gap, depth = geometry.get('faceToFaceCm'), geometry.get('detectorDepthCm')
    if any(not _number(x) or x <= 0 for x in (gap, depth)):
        raise ValueError('Gaussian #2 requires scanner face-to-face distance and detector depth')
    diameter = 10 * (gap + depth)
    mode = settings['mode']
    if mode not in ('material-library', 'water-reference', 'custom-widths'):
        raise ValueError('Unknown Gaussian mode')
    custom = mode == 'custom-widths'
    if set(settings) - {'mode'} - ({'angularFwhmDeg', 'materialFwhmDeg'} if custom else set()):
        raise ValueError('Unexpected Gaussian #2 settings for selected mode')
    if custom:
        default = _width(settings.get('angularFwhmDeg', .5))
        overrides = settings.get('materialFwhmDeg', {})
        if (not isinstance(overrides, dict) or len(overrides) > 512
                or any(not isinstance(k, str) or not 1 <= len(k) <= 160 for k in overrides)):
            raise ValueError('Expected materialFwhmDeg keyed by name or label:N')
        overrides = {k: _width(v) for k, v in overrides.items()}
        settings = dict(settings, angularFwhmDeg=default, materialFwhmDeg=overrides)
    library = _library() if mode == 'material-library' else None
    kernels, used = {}, set()
    for m in field['materials']:
        key = f"label:{m['label']}"
        name = m.get('catalogMaterial') or m.get('name') or key
        if custom:
            matches = {key, m.get('name'), m.get('catalogMaterial')} & overrides.keys()
            used.update(matches)
            widths = {overrides[k] for k in matches}
            if len(widths) > 1:
                raise ValueError(f'Conflicting Gaussian widths for {key}')
            width = next(iter(widths), default)
            provenance = ('user-material-override' if matches else
                          'user-default-assumed-for-material' if width != .5 else
                          'published-water-reference' if name.lower() == 'water' else
                          'water-reference-assumed-for-material')
            kernel = dict(angularFwhmDeg=width, spatialFwhmMm=.25*diameter*math.radians(width),
                          provenance=provenance)
        else:
            kernel = _mixture(m, library) if library else dict(
                components=[dict(weight=1., angularFwhmDeg=.5)],
                provenance='explicit-water-reference-approximate')
            kernel['components'] = [
                dict(c, spatialFwhmMm=.25*diameter*math.radians(_width(c['angularFwhmDeg'])))
                for c in kernel['components']]
        kernels[str(m['label'])] = dict(kernel, material=name)
    if custom and overrides.keys() - used:
        raise ValueError('Gaussian override did not match any native material')
    return dict(field, contract=nc.CONTRACT if custom else nc.MIXTURE_CONTRACT, method=nc.METHOD,
                effectiveDiameterMm=diameter, settings=settings, kernels=kernels, basis=nc.BASIS,
                boundary=nc.BOUNDARY, tailSigma=nc.TAIL_SIGMA, location='annihilation-material',
                diameterBasis='opposed-crystal-center-separation: faceToFaceCm + detectorDepthCm',
                model='central-FOV-isotropic-Gaussian-approximation',
                reference='https://pubmed.ncbi.nlm.nih.gov/39159667/')


def configure(q, scanner, spec, src, device, args):
    """Coordinator only. Resolve descriptors and validate before creating output."""
    flags = q['acquisitionPhysics']
    enabled = spec.get('positronRange', False)
    if type(enabled) is not bool:
        raise ValueError('positronRange must be boolean')
    angular = spec.get('nonCollinearity', False)
    if angular is True:
        angular = dict(mode='material-library')
    if angular is not False and not isinstance(angular, dict):
        raise ValueError('nonCollinearity must be boolean or a Gaussian settings object')
    if isinstance(angular, dict):
        angular = dict(angular)
        angular.setdefault('mode', 'custom-widths' if angular else 'material-library')
    water = angular and angular['mode'] == 'water-reference'
    if enabled or (angular and not water) or spec.get('scatter'):
        src['materialsModel'], src['materialLabels'] = _field(
            src, args, src.get('materialField'), 'materials.u16', not enabled and not (angular and not water))
    if enabled:
        flags['positronRange'] = True
        q['positronRangeModel'] = pr.freeze(dict(
            src['materialsModel'], contract=pr.CONTRACT, isotope=src['isotope'],
            boundary=pr.BOUNDARY, basis=pr.BASIS, interfaceModel='source-material-local-kernel',
            catalogSha256=pr.KernelLibrary().catalog_sha256,
            assetCache=str(Path(args.output).resolve() / 'range-kernels-v69r')))
    if angular:
        flags['nonCollinearity'] = True
        if water:
            reference = dict(labels=0, materials=[dict(label=0, catalogMaterial='water',
                                                       name='Explicit water reference')])
            field, src['waterLabels'] = _field(src, args, reference, 'nc-water.u16')
        else:
            field = src['materialsModel']
        q['nonCollinearityModel'] = _angular(angular, field, q['experiment']['scanner']['geometry'])
        nc.descriptor(q)


def publish(q, src, acq):
    """Write one native label volume per distinct field, after successful planning."""
    for key, name in (('materialLabels', 'materials.u16'), ('waterLabels', 'nc-water.u16')):
        if key in src:
            with (Path(acq) / name).open('xb') as stream:
                src[key].tofile(stream)


def enrich(q, scanner, acq, args):
    """Refuse to silently drop a frozen source effect during a replay."""
    grid = {k: q['nativeGrid'][k] for k in PLACEMENT}
    checked = set()
    for key, descriptor in (('positronRange', pr.descriptor), ('nonCollinearity', nc.descriptor)):
        if not q['acquisitionPhysics'].get(key):
            continue
        if key == 'nonCollinearity' and q.get('savedAngularVersion') == 313:
            _saved_angular(q, scanner, acq, args)
            continue
        d = descriptor(q)
        if not d or not d.get('kernels'):
            raise ValueError(f'Missing or unsupported frozen {key} model')
        m = d['materialMap']
        path = Path(m['path'])
        if m['grid'] != grid or m['dims'] != grid['grid'] or path.stat().st_size != 2*math.prod(grid['grid']):
            raise ValueError(f'Frozen {key} material grid mismatch')
        if (path, m['sha256']) not in checked and pr.file_hash(path) != m['sha256']:
            raise ValueError(f'Frozen {key} material checksum mismatch')
        checked.add((path, m['sha256']))


def stage(q, r):
    flags = q['acquisitionPhysics']
    if flags.get('positronRange'):
        r['acquisitionPositronRange'] = True
    if flags.get('nonCollinearity'):
        if q.get('savedAngularVersion') == 313:
            r['savedAngularVersion'] = 313
        else:
            r['acquisitionGaussianNonCollinearity'] = True
    if q.get('savedAttenuationVersion') == 309:
        r['savedAttenuationVersion'] = 309


def _saved_angular(q, scanner, acq, args):
    """Rebind WEBWORLD v313 rows to their original V2 geometry and receipt."""
    from miphys_angular_weights import cache_identity
    from miphys_noncollinearity_physics_v75 import CONTRACT

    if args.strategy == 'onfly' or q['mergedProjectorV286'].get('onFlyPairs'):
        raise ValueError('Saved v313 angular replay requires streaming or ultrafast with the original V2 geometry')
    model = q.get('nonCollinearityModel') or {}
    library = Path(nc.__file__).with_name('miphys_noncollinearity_library_v75.json')
    if model.get('contract') != CONTRACT or model.get('librarySha256') != pr.file_hash(library):
        raise ValueError('Unsupported or changed v313 angular physics library')
    root, identity = cache_identity(q, Path(scanner['geometry']))
    receipt = json.loads((acq/'angular-weights.json').read_bytes())
    raw = (root/'manifest.json').read_bytes()
    inv = json.loads(raw)
    expected = dict(cacheKey=root.name, manifestSha256=hashlib.sha256(raw).hexdigest(),
                    contract=identity['contract'], root=str(root),
                    materialMapSha256=identity['model']['materialMap']['sha256'])
    if receipt != expected or inv.get('key') != root.name or inv.get('identity') != identity:
        raise ValueError('Saved angular weights differ from the original WEBWORLD model or geometry')
    scanner['angularWeights'] = receipt


def angular_overhead(scanner, manifest, ranks_per_node, bounds):
    """Budget the complete owned angular span per rank even in streaming mode."""
    from bisect import bisect_right
    from .layout import _Inventory, _routes

    receipt = scanner['angularWeights']
    raw = (Path(receipt['root'])/'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt['manifestSha256']:
        raise ValueError('Saved angular inventory changed during planning')
    doc = json.loads(raw)
    ends, entries, destinations = [], [0], [0]
    total = max_entries = max_dest = 0
    dim = scanner['dimensions']
    faces, nz = dim['faces'], dim['axial']
    pos = dim['tangential']*nz
    chunks = manifest['chunks']
    if len(chunks) != len(doc['chunks']):
        raise ValueError('Angular inventory does not cover the scanner')
    expanded = []
    for i, (ch, wt) in enumerate(zip(chunks, doc['chunks'])):
        n = ch['pairs']
        if wt['chunk'] != i or wt['nominalPairs'] != n:
            raise ValueError('Angular nominal LORs differ from V2 geometry')
        if not n:
            continue
        first = min(ch['start'], wt['firstDetector'])
        stop = max(ch['end'], wt['stopDetector'])
        expanded.append(dict(ch, start=first, end=stop))
        max_entries = max(max_entries, wt['maxRowEntries'])
        max_dest = max(max_dest, wt['maxRowDestinations'])
        last = prev = 0
        for end, nnz, count in wt['planning']:
            if not last < end <= n or nnz < prev or count < 0:
                raise ValueError('Invalid saved angular planning interval')
            ends.append(total+end)
            entries.append(entries[-1]+nnz-prev)
            destinations.append(destinations[-1]+count)
            last, prev = end, nnz
        if last != n or prev != wt['entries']:
            raise ValueError('Incomplete saved angular planning inventory')
        total += n
    if total != manifest['pairs'] or entries[-1] != doc['entries']:
        raise ValueError('Incomplete saved angular geometry')
    width = scanner['timing']['model']['settings']['binCount']+2 if scanner.get('timing') else 0
    direct = scanner['detectorOperator'] == 'geometric'
    costs = [0]*((len(bounds)-1)//ranks_per_node)
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        lo, hi = bisect_right(ends, a), bisect_right(ends, b-1)+1
        count = min(entries[hi]-entries[lo], (b-a)*max_entries)
        dest = min(destinations[hi]-destinations[lo], (b-a)*max_dest)
        costs[i//ranks_per_node] += count*(192+64*width) + dest*(128 if direct else 1504)
    # Extra communication buffers where angular redistribution broadens a tile.
    def routes(parts):
        inv = _Inventory(parts, faces*pos, total, 0, True)
        return list(_routes(inv, bounds, faces, pos, 0 if direct else 4*nz+4))
    for i, (old, new) in enumerate(zip(routes(chunks), routes(expanded))):
        delta = max(0, new[0]-old[0])
        peak = max(0, new[1]-old[1])
        costs[i//ranks_per_node] += delta*(1+8*width) + peak*24
        costs[0] += peak*16
    return max(costs)
