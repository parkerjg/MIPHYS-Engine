"""Prepare the matched #4 component without an intermediate primary projection.

The original quadrature and Philox samplers own all numerical physics. MPI
distributes independent face pairs or histories. Rank zero consumes results in
canonical order and saves an indexed stream instead of a file per work unit.
"""
import hashlib
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np

import miphys_array_store_v150 as arrays
import miphys_intrinsic_psf_v93 as psf
from miphys_progress_v150 import atomic
import miphys_scatter_histories_v123 as histories
import miphys_scatter_pipeline_v94 as pipeline
import miphys_scatter_v94 as physics
from ram_scanner import activity, fan, share


def _field(w, model):
    raw = fan(w, None if w.rank else Path(model['path']).read_bytes())
    if hashlib.sha256(raw).hexdigest() != model['sha256']:
        raise ValueError('Scatter material checksum mismatch')
    return np.frombuffer(raw, '<u2')


def _team(w, tasks):
    """Spread work across the allocation. Only active ranks need sampler inputs."""
    size = min(w.size, tasks)
    if size < 1:
        raise ValueError('Scatter requires a nonempty task list')
    if size == w.size:
        return w
    members = [i*w.size//size for i in range(size)]
    if w.rank not in members:
        return None
    return SimpleNamespace(rank=members.index(w.rank), size=size,
                           tell=lambda data, peer: w.tell(data, members[peer]),
                           hear=lambda peer: w.hear(members[peer]))


def _ordered(w, n, produce):
    """Bound in-flight results to one task per rank, retaining serial sum order."""
    if w.rank:
        for i in range(w.rank, n, w.size):
            w.tell(produce(i), 0)
    else:
        for i in range(n):
            peer = i % w.size
            yield i, w.hear(peer) if peer else produce(i)


def _sample(w, root, q, manifest, density, labels):
    model = q['scatterModel']
    opening = None
    if q['acquisitionPhysics'].get('nonCollinearity'):
        field = q['nonCollinearityModel']['materialMap']
        opening = labels if field['sha256'] == model['materialMap']['sha256'] else _field(w, field)
    prepared = dict(manifest=manifest, activity=density, labels=labels, opening=opening)
    sampler = histories.Sampler(root, q, q['cache'], prepared=prepared)
    count = sampler.opt['coupledHistories']
    batches = math.ceil(count/histories.BATCH)
    response = sampler.detector.response
    nf = len(response.groups)
    header = struct.Struct('<Qd')

    def sample(i):
        singles, pairs, both, weight = sampler.sample(i)
        return header.pack(both, weight)+singles.astype('<f8', copy=False).tobytes()+pairs.tobytes()

    singles = np.zeros(len(response.ids))
    blocks = {}
    both_weight = 0.
    both_hits = 0
    for i, raw in _ordered(w, batches, sample):
        both, weight = header.unpack_from(raw)
        both_weight += weight
        both_hits += both
        singles += np.frombuffer(raw, '<f8', len(singles), header.size)
        events = np.frombuffer(raw, histories.EVENT, offset=header.size+singles.nbytes)
        key = response.group[events['first']]*nf + response.group[events['second']]
        if len(key):
            indices = np.argsort(key, kind='stable')
            for group in np.split(indices, np.flatnonzero(np.diff(key[indices]))+1):
                face = divmod(int(key[group[0]]), nf)
                blocks.setdefault(face, []).append(events[group])
        if i % 128 == 0 or i+1 == batches:
            print(f'Object scatter batch {i+1}/{batches}', flush=True)
    if w.rank:
        return
    folder = root/'scatter-v123'
    (folder/'pairs').mkdir(parents=True)
    singles_sha = None
    if not q.get('empiricalDetectorModel') or q.get('randomsModel'):
        pipeline.save_array(folder/'singles.npy', singles)
        singles_sha = psf.digest(folder/'singles.npy')
    sums = np.zeros(2)
    square = np.zeros(2)
    accepted = np.zeros(2, dtype=int)
    entries = []
    for a, b in sorted(blocks):
        events = np.concatenate(blocks.pop((a, b)))
        for field in ('first', 'second'):
            events[field] = response.local[events[field]]
        path = folder/'pairs'/psf.block_name(a, b)
        pipeline.save_array(path, events)
        entries.append(dict(faces=[a, b], file=path.name,
                            shape=[len(response.groups[a]), len(response.groups[b])],
                            sha256=psf.digest(path), dataSha256=hashlib.sha256(events).hexdigest()))
        for index in (0, 1):
            weights = events['weight'][events['order'] == index+1]
            sums[index] += weights.sum()
            square[index] += weights @ weights
            accepted[index] += len(weights)
    errors = [math.sqrt(max(0., (count*square[i]-sums[i]**2)/(count-1))) if accepted[i] else None
              for i in range(2)]
    audit = dict(contract=histories.CONTRACT, histories=count, acceptedSamplePairs=accepted.tolist(),
                 singleSum=float(sums[0]), doubleSum=float(sums[1]),
                 bothPhotonsScatteredSamples=both_hits, doubleBothPhotonsSum=float(both_weight),
                 doubleSamePhotonSum=float(sums[1]-both_weight), integrationStandardErrorByOrder=errors,
                 mcEnergyApproximation=bool(q.get('empiricalDetectorModel')),
                 limitations=['Sampled first and second Compton orders. No Rayleigh scatter or DOI timing.',
                              'Independent seeds and higher history counts are needed to assess sampling error.'])
    if singles_sha:
        audit['singlesRatePerUnitPositronYield'] = float(singles.sum())
    if q.get('empiricalDetectorModel'):
        audit['limitations'].append('Gaussian acceptance ratio for scattered energies with 511-keV migration.')
    if opening is not None:
        audit['emissionOpening'] = dict(method=q['nonCollinearityModel'].get('method'),
                                         materialMapSha256=q['nonCollinearityModel']['materialMap']['sha256'], location='annihilation voxel')
    _publish(root, q, folder/'inventory.json', audit, dict(entries=entries, singlesSha256=singles_sha))


def _scalar(w, root, q, manifest, density, labels):
    from miphys_energy_efficiency_v95 import operator
    from miphys_siddon_part1 import scanner
    model = q['scatterModel']
    opt = model['settings']
    cfg = manifest['configuration']
    c = scanner(q['experiment'])
    pipeline.set_acceptance(c, manifest['scannerAcceptance'])
    response = psf.Response.load(q['cache'], pipeline.response_model(q))
    if c['ids'] != response.ids or not np.allclose(c['centers'], response.centres, rtol=0, atol=1e-8):
        raise ValueError('Scatter scanner differs from the saved detector geometry')
    selected, faces = pipeline.detector_grid(response, opt)
    pairs = [(a, b) for b in range(len(faces)) for a in range(b)]
    job = dict(faces=faces, configuration=cfg, window=model['energyWindowKeV'],
               resolution=model['energyResolutionFwhmPercentAt511'])
    efficiency = operator(q)
    data = {}
    if not w.rank:
        medium = physics.Medium(cfg, labels, model['materials'], density)
        n = len(medium.points(opt['scatterGrid'], opt['seed'])[0])
        estimated = (len(selected)*n+n*opt['pairMultiplicity']*4)*len(medium.energy)*8*3
        if estimated*math.ceil(w.size/q['nodes']) > q['memoryGbPerNode']*2**30*.4:
            raise MemoryError('Reduce scatter sampling or ranks per node, or increase RAM for object paths')
        data = physics.prepare(medium, c['centers'][selected], c['boreNormals'][c['blocks'][selected]],
                               np.full(len(selected), np.prod(c['crystalSizeMm'][:2])), opt)
    metadata = share(w, [(k, v.dtype.str, v.shape) for k, v in data.items()])
    for key, dtype, shape in metadata:
        raw = fan(w, None if w.rank else np.ascontiguousarray(data[key]))
        data[key] = np.frombuffer(raw, dtype).reshape(shape)

    def calculate(i):
        a, b = pairs[i]
        v = pipeline.face_values(a, b, job, data, c, efficiency, response)
        one = response.apply(a, b, v[:, :, 0])
        two = response.apply(a, b, v[:, :, 1]+v[:, :, 2])
        return v.sum(axis=(0, 1)).tobytes()+one.tobytes()+two.tobytes()

    folder = root/'scatter-v94'
    if not w.rank:
        for component in ('single', 'double'):
            (folder/component).mkdir(parents=True)
    sums = np.zeros(2)
    totals = np.zeros(3)
    entries = []
    for i, raw in _ordered(w, len(pairs), calculate):
        a, b = pairs[i]
        name = psf.block_name(a, b)
        totals += np.frombuffer(raw, '<f8', 3)
        parts = np.frombuffer(raw, '<f8', offset=24).reshape(2, len(response.groups[a]), len(response.groups[b]))
        entry = dict(faces=[a, b], file=name, bins=int(np.count_nonzero((parts[0]>0) | (parts[1]>0))))
        for j, component in enumerate(('single', 'double')):
            pipeline.save_array(folder/component/name, parts[j])
            entry[component] = hashlib.sha256(parts[j]).hexdigest()
            sums[j] += parts[j].sum()
        entries.append(entry)
        if i % 32 == 0 or i+1 == len(pairs):
            print(f'Object scatter face pair {i+1}/{len(pairs)}', flush=True)
    if not w.rank:
        audit = dict(contract=physics.CONTRACT, singleSum=float(sums[0]), doubleSum=float(sums[1]),
                     doubleSamePhotonSum=float(totals[1]), doubleBothPhotonsSum=float(totals[2]),
                     detectorSamples=len(selected), scatterPoints=len(data['points']),
                     scatterPairs=len(data['pairI']), positiveScatterBins=sum(r['bins'] for r in entries),
                     limitations=['Non-TOF single and double Compton scatter with coarse detector interpolation.',
                                  'Finite-volume self-pair approximation. No Rayleigh, third or higher orders.'])
        _publish(root, q, folder/'matched-inventory.json', audit, dict(entries=entries))


def _publish(root, q, path, audit, inventory):
    arrays.commit()
    descriptor = q['mergedProjectorV286']
    signature = dict(contract=audit['contract'], request=psf.digest(root/'request.json'), **inventory)
    identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    atomic(path, dict(identity=identity, **inventory))
    settings = q['scatterModel']
    audit.update(matchedScatterVersion=1, geometrySha256=descriptor['geometryManifestSha256'],
                 responseSha256=descriptor.get('responseManifestSha256'), identity=identity,
                 inventorySha256=psf.digest(path), settings=settings['settings'],
                 energyWindowKeV=settings['energyWindowKeV'],
                 energyResolutionFwhmPercentAt511=settings['energyResolutionFwhmPercentAt511'],
                 correction='Fixed saved simulator estimate from the known source and materials')
    atomic(root/'scatter-report.json', audit)


def prepare(w, root, q):
    manifest = density = labels = tasks = None
    if not w.rank:
        if histories.coupled(q):
            tasks = math.ceil(q['scatterModel']['settings']['coupledHistories']/histories.BATCH)
        else:
            faces = json.loads((root/'ab6/scanner-plan.json').read_bytes())['dimensions']['faces']
            tasks = faces*(faces-1)//2
        print(f'Preparing matched object scatter on {min(tasks, w.size)}/{w.size} ranks', flush=True)
    w = _team(w, share(w, tasks))
    if w is None:
        return
    if not w.rank:
        manifest = json.loads((Path(q['cache'])/'manifest.json').read_bytes())
        manifest = {k: manifest[k] for k in ('configuration', 'scannerAcceptance')}
        pipeline.validate_domain(q, manifest['configuration'])
        density = (arrays.load(root/'annihilation-source.npy', allow_pickle=False)
                   if q.get('positronRangeModel') else activity(q))
    q = share(w, q)
    manifest = share(w, manifest)
    coupled = histories.coupled(q)
    if not w.rank or coupled:
        if q['scatterModel']['crossSectionsSha256'] != physics.digest(
                Path(physics.__file__).with_name('miphys_scatter_xsections_v94.json')):
            raise ValueError('Frozen scatter cross sections differ')
        if coupled:
            raw = fan(w, None if w.rank else np.ascontiguousarray(density, '<f8'))
            density = np.frombuffer(raw, '<f8').reshape(tuple(manifest['configuration']['grid'][::-1]))
            labels = _field(w, q['scatterModel']['materialMap'])
        else:
            d = q['scatterModel']['materialMap']
            labels = np.fromfile(d['path'], '<u2')
            if hashlib.sha256(labels).hexdigest() != d['sha256']:
                raise ValueError('Scatter material checksum mismatch')
    with arrays.session():
        (_sample if coupled else _scalar)(w, root, q, manifest, density, labels)
