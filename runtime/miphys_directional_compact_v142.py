"""Compact exact directional operator: persist topology, regenerate coefficients.

No ray/voxel coefficients, coordinates or patient transmissions are written.
V146 optionally retains a bounded lossless prefix of endpoint distributions. The frozen float64 recipe and compressed measured-pair
indices suffice to reproduce H and H.T in bounded batches. This is a disk-space
tradeoff, not a promise of faster iterations. V143 also regenerates the full
material-angular operator, retaining both photon legs and exact material masks.
"""
import copy
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import zlib
import numpy as np
from miphys_attenuation_v66 import digest
from miphys_directional_cluster_v134 import atomic, encode, decode

FORMAT = 'directional-regenerated-f64-v142'
ANGULAR_FORMAT = 'directional-regenerated-angular-f64-v143'
PATIENT = 'miphys-directional-runtime-attenuation-v142'
PAIR_LIMIT = 2_000_000
MAX_PAIR_COUNT = 2*PAIR_LIMIT + (4*256)**2
RESPONSE_BATCH_BYTES = 8 * 1024**2
STATE = None
CODE = ('miphys_directional_compact_v142.py', 'miphys_directional_detector_v111.py',
        'miphys_directional_packed_v140.py', 'miphys_siddon_part1.py',
        'miphys_voxel_attenuation_v68.py', 'cached_effects.py',
        'miphys_directional_native_v146.py','miphys_directional_native_v146.cpp','miphys_directional_response_cache_v146.py')


def init_build(state):
    global STATE
    from miphys_directional_native_v146 import FastTable as Table
    STATE = dict(state)
    if state.get('attenuation'):
        raise ValueError('Compact index must be independent of attenuation')
    if state.get('responseNativeSha256') and digest(state['responseNativeLibrary'])!=state['responseNativeSha256']:raise ValueError('Directional native library checksum mismatch')
    STATE['table'] = Table(state['model'], state['scanner'],state.get('responseNativeLibrary'))
    STATE['_building']=True
    if state.get('angular'):
        from miphys_directional_angular_v143 import initialize
        initialize(STATE)


def endpoints(state, i, j, direction, ea, eb):
    """Identical endpoint interpolation/order/filtering to the v141 writer."""
    c = state['scanner']; table = state['table']
    left = table.lookup(i, -direction, ea) if state['use'] else {i: 1.}
    right = table.lookup(int(j), direction, eb) if state['use'] else {int(j): 1.}
    def side(items):
        ids = np.asarray(list(items), dtype='<u4')
        p = np.asarray(list(items.values()), dtype='<f8')
        if state['channelWeights'] is not None: p = p * state['channelWeights'][ids]
        return ids[p > 0], p[p > 0]
    li, lp = side(left); ri, rp = side(right)
    mask = c['blocks'][li, None] != c['blocks'][ri][None, :]
    keys = (np.minimum(li[:, None], ri) * np.uint64(len(c['ids'])) + np.maximum(li[:, None], ri))[mask]
    probability = (lp[:, None] * rp)[mask]
    reverse = np.broadcast_to(li[:, None] > ri, mask.shape)[mask]
    if not np.isfinite(probability).all() or np.any(probability < 0):
        raise ValueError('Invalid compact directional probability')
    return keys, probability, reverse


def groups(state, i):
    from miphys_directional_detector_v111 import admitted, entrance_batch
    c, cfg = state['scanner'], state['cfg']
    js = admitted(c, cfg, i)
    # Keep the original 32-pair/512-subray batch and arithmetic.
    for offset in range(0, len(js), 32):
        yield from entrance_batch(c, cfg, i, js[offset:offset+32])


def response_groups(state,i):
    from miphys_directional_response_cache_v146 import session
    with session(state,i):
        for batch in groups(state,i):
            a,b,d,weights,ea,eb,jj,en,ex=batch
            if state['use']:
                left=state['table'].many(np.full(len(jj),i,dtype='<u4'),-d,ea)
                right=state['table'].many(jj,d,eb)
            else:
                ptr=np.arange(len(jj)+1,dtype='<u8')
                left=(ptr,np.full(len(jj),i,dtype='<u4'),np.ones(len(jj)))
                right=(ptr,jj.astype('<u4'),np.ones(len(jj)))
            yield batch,left,right

def paired(state,left,right,k):
    c=state['scanner'];n=len(c['ids'])
    def side(data):
        ptr,ids,p=data;sl=slice(ptr[k],ptr[k+1]);ids=ids[sl];p=p[sl]
        if state['channelWeights'] is not None:p=p*state['channelWeights'][ids]
        return ids[p>0],p[p>0]
    li,lp=side(left);ri,rp=side(right);mask=c['blocks'][li,None]!=c['blocks'][ri][None,:]
    keys=(np.minimum(li[:,None],ri)*np.uint64(n)+np.maximum(li[:,None],ri))[mask]
    probability=(lp[:,None]*rp)[mask];reverse=np.broadcast_to(li[:,None]>ri,mask.shape)[mask]
    if not np.isfinite(probability).all() or np.any(probability<0):raise ValueError('Invalid batched directional probability')
    return keys,probability,reverse


def pair_keys(root, chunk):
    spec = chunk['factorized']; info = chunk['files']['pairs.bin']
    if not 0 < spec['pairCount'] <= MAX_PAIR_COUNT:
        raise ValueError('Invalid compact pair count')
    path = Path(root) / chunk['folder'] / 'pairs.bin'
    with path.open('rb') as stream:
        if os.fstat(stream.fileno()).st_size != info['bytes']:
            raise ValueError('Compact pair index size mismatch')
        if spec['pairOffset'] < 0 or not 0 < spec['pairBytes'] <= MAX_PAIR_COUNT*8+65536 or spec['pairOffset']+spec['pairBytes'] > info['bytes']:
            raise ValueError('Invalid compact pair index bounds')
        stream.seek(spec['pairOffset']); packed = stream.read(spec['pairBytes'])
    from miphys_directional_packed_v140 import inflate
    raw = inflate(packed, spec['pairCount']*8)
    delta = np.frombuffer(raw, dtype='u1').reshape(8, -1).T.copy().view('<u8').ravel()
    keys = np.cumsum(delta, dtype=np.uint64)
    if hashlib.sha256(keys.tobytes()).hexdigest() != spec['pairSha256']:
        raise ValueError('Compact pair index checksum mismatch')
    if np.any(keys[1:] <= keys[:-1]) or np.any(keys >= np.uint64(spec['detectors'])**2):
        raise ValueError('Invalid compact detector pairs')
    return keys


def build_chunk(task):
    """Enumerate exact supported rows; never trace/store voxel paths here."""
    STATE['_responseMetrics']={}
    if STATE.get('angular'):
        from miphys_directional_angular_v143 import build_chunk as angular_build
        return angular_build(STATE,task)
    from miphys_directional_storage_v140 import reserve
    number, start, end = task; s = STATE; n = len(s['scanner']['ids'])
    folder = Path(s['folder']) / ('part-%06d' % number); folder.mkdir(exist_ok=True)
    receipt = folder/'complete.json'; path = folder/'pairs.bin'
    from miphys_directional_response_cache_v146 import progress_values
    def progress(number,**values):s.get('_progress',lambda *a,**k:None)(number,**values,**progress_values(s))
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved.get('partition') != list(task) or saved.get('identity') != s['identity']:
            raise ValueError('Compact partition identity mismatch')
        info = saved['file']
        if not path.exists() or path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
            raise ValueError('Compact cache checksum mismatch')
        reserve(s, info['bytes'])
        s['_responseMetrics']=dict(saved.get('responseMetrics',{}))
        progress(number, rays=saved['rays'], bytes=info['bytes'], detectors=end-start, reused=1)
        return saved
    chunks = []; rays = stored = 0; last = 0.
    with path.open('wb') as stream:
        for i in range(start, end):
            keys = set(); ordinal = first = count = 0
            def finish():
                nonlocal keys, first, count, stored
                if not count:
                    first = ordinal
                    return
                values = np.array(sorted(keys), dtype='<u8')
                delta = np.diff(values, prepend=np.uint64(0)).astype('<u8')
                raw = delta.view('u1').reshape(-1, 8).T.copy().tobytes()
                packed = zlib.compress(raw, 9); reserve(s, len(packed))
                offset = stream.tell(); stream.write(packed)
                spec = dict(format=FORMAT, offset=0, bytes=0, pairOffset=offset, pairBytes=len(packed),
                    pairCount=len(values), pairSha256=hashlib.sha256(values.tobytes()).hexdigest(),
                    detectors=n, rays=count, incident=i, rayStart=first, rayStop=ordinal,
                    anchorFaces=np.unique(s['scanner']['blocks'][(values//n).astype(np.int64)]).astype(int).tolist())
                chunks.append(dict(folder=folder.name, pairs=len(values), entries=0, factorized=spec, files={}))
                stored += count; keys = set(); first = ordinal; count = 0
            for batch,left,right in response_groups(s,i):
                a,b,d,weights,ea,eb,jj,en,ex=batch
                topology=s['table'].topology(left,right,weights,s['channelWeights'],PAIR_LIMIT) if PAIR_LIMIT>=65536 else None
                if topology is not None:
                    kk,active=topology;ordinal+=len(jj);rays+=len(jj);count+=active;keys.update(kk.tolist())
                    if len(keys)>=PAIR_LIMIT:finish()
                else:
                    # An unusually broad response is processed in the original bounded order.
                    for k, j in enumerate(jj):
                        ordinal += 1; rays += 1
                        if weights[k] <= 0: continue
                        kk, _, _ = paired(s,left,right,k)
                        if len(kk): keys.update(kk.tolist()); count += 1
                        if len(keys) >= PAIR_LIMIT: finish()
                if time.monotonic()-last >= 2:
                    progress(number, rays=rays, bytes=stream.tell(), detectors=i-start); last=time.monotonic()
            finish()
            progress(number, rays=rays, bytes=stream.tell(), detectors=i+1-start)
        stream.flush(); os.fsync(stream.fileno())
    info = dict(bytes=path.stat().st_size, sha256=digest(path))
    for chunk in chunks: chunk['files'] = {'pairs.bin': info}
    result = dict(partition=list(task), identity=s['identity'], chunks=chunks, rays=rays,
                  storedRays=stored, storedBytes=info['bytes'], file=info, storage=FORMAT, responseMetrics=s.get('_responseMetrics',{}))
    atomic(receipt, result)
    progress(number, rays=rays, bytes=info['bytes'], detectors=end-start)
    return result


def load_state(op):
    if hasattr(op, '_compact_state'): return op._compact_state
    metadata = op.manifest['compactDirectional']; path = op.root / metadata['recipe']
    if digest(path) != metadata['sha256']: raise ValueError('Compact scanner recipe checksum mismatch')
    with gzip.open(path, 'rt') as stream: s = json.load(stream, object_hook=decode)
    code = Path(__file__).parent
    if any(digest(code/name) != sha for name, sha in s['implementation'].items()):
        raise ValueError('Compact operator runtime changed; resolve with the current frozen runtime')
    if s['identity'] != op.manifest['directionalDetectorOperator']['recipeKey']:
        raise ValueError('Compact operator recipe identity mismatch')
    from miphys_directional_native_v146 import FastTable as Table
    if s.get('responseNativeSha256') and digest(s['responseNativeLibrary'])!=s['responseNativeSha256']:raise ValueError('Directional native library checksum mismatch')
    s['table'] = Table(s['model'], s['scanner'],s.get('responseNativeLibrary'))
    if s.get('angular'):
        from miphys_directional_angular_v143 import initialize
        initialize(s)
    patient = op.manifest.get('directionalPatientAttenuation')
    if patient:
        if patient.get('contract') != PATIENT: raise ValueError('Invalid compact patient operator')
        desc = patient['identity']['attenuation']
        if desc.get('voxelMap'):
            from miphys_voxel_attenuation_v68 import VoxelTransmission, location
            path = location(Path(s['base']), desc['voxelMap'])
            if digest(path) != desc['voxelMap']['sha256']: raise ValueError('Compact patient mu-map checksum mismatch')
            s['transmission'] = VoxelTransmission(path, desc['voxelMap'])
        else:
            from cached_effects import transmission
            s['transmission'] = lambda a, b: transmission(a, b, desc['shapes'])
    op._compact_state = s
    return s


def records(op, chunk):
    """Generate only this chunk's selected measured rows, with the exact adjoint."""
    s = load_state(op)
    if s.get('angular'):
        from miphys_directional_angular_v143 import records as angular_records
        yield from angular_records(op,chunk,s)
        return
    cfg = s['cfg']; spec = chunk['factorized']; keys = pair_keys(op.root, chunk)
    if not (0 <= spec['incident'] < len(s['scanner']['ids'])-1 and 0 <= spec['rayStart'] < spec['rayStop']):
        raise ValueError('Invalid compact ray interval')
    selected = chunk.get('_selectedRows'); ordinal = 0; plane = op.nx*op.ny
    if selected is not None and not len(selected): return
    low = np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2; high=low+cfg['fovMm']
    from miphys_siddon_part1 import chords
    for batch,left,right in response_groups(s,spec['incident']):
        a,b,d,weights,ea,eb,jj,en,ex=batch
        begin = max(0, spec['rayStart']-ordinal); stop = min(len(a), spec['rayStop']-ordinal)
        ordinal += len(a)
        if begin >= stop:
            if ordinal >= spec['rayStop']: break
            continue
        def produce(indices,outcomes):
            ix = np.asarray(indices, dtype=np.int64)
            row, vox, length, mid = chords(a[ix], b[ix], np.asarray(cfg['grid']), low, high, en[ix], ex[ix], return_midpoint=True)
            ptr = np.r_[0, np.cumsum(np.bincount(row, minlength=len(ix)))]
            trans = s['transmission'](a[ix], b[ix]) if 'transmission' in s else np.ones(len(ix))
            if not np.isfinite(trans).all() or np.any(trans<0) or np.any(trans>1):
                raise ValueError('Invalid regenerated patient transmission')
            distance = np.linalg.norm(b[ix]-a[ix], axis=1) if s['timing'] else None
            for r, k in enumerate(ix):
                sl=slice(ptr[r], ptr[r+1]); v=vox[sl].astype(np.int64); z=v//plane
                active=(z>=op.start)&(z<op.stop)
                if not active.any(): continue
                # Match v141: geometry * voxel volume, then per-ray transmission.
                geometric=length[sl]*weights[k]
                if not np.isfinite(geometric).all() or np.any(geometric<0) or np.any(geometric>1+1e-10):
                    raise ValueError('Invalid regenerated ray probability; refine detector quadrature')
                weight=geometric[active]*op.coefficient_scale
                if 'transmission' in s: weight=weight*trans[r]
                col=((z[active]-op.start)//op.factor)*plane+v[active]%plane
                delay=((2*mid[sl]-1)*distance[r]/.299792458)[active] if s['timing'] else None
                rows, p, reverse=outcomes[r]
                yield rows, p, reverse, col, weight, delay
        indices = []; outcomes = []; outcome_bytes = 0
        for k in range(begin, stop):
            if weights[k] <= 0: continue
            kk, p, reverse = paired(s,left,right,k)
            rows = np.searchsorted(keys, kk)
            if np.any(rows >= len(keys)) or np.any(keys[rows] != kk):
                raise ValueError('Regenerated measured pair missing from compact index')
            if selected is not None:
                ix=np.searchsorted(selected, rows); keep=ix<len(selected)
                keep[keep] &= selected[ix[keep]]==rows[keep]
                rows=ix[keep]; p=p[keep]; reverse=reverse[keep]
            if len(rows):
                size=rows.nbytes+p.nbytes+reverse.nbytes
                if indices and outcome_bytes+size > RESPONSE_BATCH_BYTES:
                    yield from produce(indices,outcomes)
                    indices=[];outcomes=[];outcome_bytes=0
                indices.append(k);outcomes.append((rows,p,reverse));outcome_bytes+=size
        if indices: yield from produce(indices,outcomes)


def attach(geometry, attenuation):
    """Patient view references one frozen mu-map; no per-ray factors on disk."""
    if attenuation is None: return geometry
    original=json.loads((geometry/'manifest.json').read_text())
    identity=dict(contract=PATIENT, scannerManifestSha256=digest(geometry/'manifest.json'), attenuation=attenuation)
    key=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder=geometry/'patient-v142'/key; folder.mkdir(parents=True, exist_ok=True)
    with (folder/'build.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path=folder/'manifest.json'
        if path.exists():
            if json.loads(path.read_text()).get('directionalPatientAttenuation',{}).get('identity') != identity:
                raise ValueError('Compact patient identity mismatch')
            return folder
        out=copy.deepcopy(original); out['key']=key
        for c in out['chunks']: c['folder']=os.path.relpath(geometry/c['folder'], folder)
        out['compactDirectional']['recipe']=os.path.relpath(geometry/original['compactDirectional']['recipe'], folder)
        out['directionalPatientAttenuation']=dict(contract=PATIENT, identity=identity, scannerCache=str(geometry),
            storage='frozen-mu-map; transmission evaluated in bounded batches', fullDetectorSegment=True)
        out['directionalDetectorOperator']['attenuation']=attenuation
        out['geometricResponse']['attenuationIncluded']=True
        det=folder/'detectors.npz'
        if not det.exists(): det.symlink_to(geometry/'detectors.npz')
        atomic(path, out)
    return folder


def resolve(request, selection, base, manifest, model, scanner, source, use, timing, channel_weights, attenuation, angular=None):
    from miphys_directional_detector_v111 import CONTRACT, digest_weights
    from miphys_cached_projector import CachedProjector
    code=Path(__file__).parent
    from miphys_directional_native_v146 import prepare as prepare_response
    from miphys_directional_response_cache_v146 import DEFAULT_GIB
    response_budget=request.get('directionalResponseCacheGiB',source.get('directionalResponseCacheGiB',DEFAULT_GIB))
    if type(response_budget) is not int or not 0<=response_budget<=1024:raise ValueError('Directional response cache budget must be 0–1024 whole GiB')
    response_library=prepare_response(base)
    extra={};angular_identity=None;storage=ANGULAR_FORMAT if angular else FORMAT;implementation=list(CODE)
    if angular:
        from miphys_noncollinearity_native_v75 import prepare
        native=prepare(base)
        angular_identity=copy.deepcopy(angular['identity']);angular_identity.pop('attenuation',None)
        extra=dict(angular=[(p['label'],p['definition']['quadrature']) for p in angular['parts']],
            labels=angular['labels'],labelSha=angular['identity']['materialMap']['sha256'],
            pathOrder=angular['identity']['integration']['path'],nativeLibrary=native,nativeLibrarySha256=digest(native))
        implementation+=['miphys_directional_angular_v143.py','miphys_noncollinearity_geometry_v75.py',
            'miphys_noncollinearity_native_v75.py','miphys_noncollinearity_native_v75.cpp']
    identity=dict(contract=CONTRACT, storage=storage, base=digest(base/'manifest.json'),
        model=source['empiricalDetectorModel']['sha256'], useResponse=use, timing=bool(timing),
        responseCacheBytes=response_budget*2**30,responseNativeSha256=digest(response_library),
        channelWeightsSha256=digest_weights(channel_weights), admission=scanner['rule'], excluded=scanner['excluded'],
        implementation={n:digest(code/n) for n in implementation})
    if angular:identity.update(angular=angular_identity,nativeLibrarySha256=extra['nativeLibrarySha256'])
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    folder=base/('directional-angular-compact-v143' if angular else 'directional-compact-v142')/key; folder.mkdir(parents=True,exist_ok=True)
    with (folder/'build.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX); target=folder/'manifest.json';reused=target.exists()
        if not target.exists():
            state=dict(base=str(base), folder=str(folder), identity=key, implementation=identity['implementation'],
                model=model, scanner=scanner, cfg=manifest['configuration'], use=use, timing=bool(timing),
                responseCacheBytes=response_budget*2**30,responseNativeLibrary=response_library,responseNativeSha256=digest(response_library),
                channelWeights=channel_weights, angular=[], buildPhase='compact-index', scannerReusable=not bool(angular))
            state.update(extra)
            tasks=[(i,int(c['start']),int(c['end'])) for i,c in enumerate(manifest['chunks'])]
            if not tasks or tasks[0][1]!=0 or tasks[-1][2]!=len(scanner['ids'])-1 or any(a[2]!=b[1] for a,b in zip(tasks,tasks[1:])):
                raise ValueError('Compact index requires complete detector partitions')
            recipe=folder/'operator.json.gz'
            serialized=json.dumps(state, default=encode, allow_nan=False,separators=(',',':')).encode()
            raw=gzip.compress(serialized, compresslevel=9,mtime=0)
            temp=recipe.with_suffix('.tmp'); temp.write_bytes(raw); temp.replace(recipe)
            from miphys_directional_cluster_v134 import build
            results=build(state,tasks,request); chunks=[c for r in results for c in r['chunks']]
            if not chunks: raise ValueError('Directional response has no detectable pairs in this volume')
            out=copy.deepcopy(manifest); out.update(key=key,chunks=chunks,pairs=sum(c['pairs'] for c in chunks),entries=0)
            out.pop('attenuationOperator',None)
            out['directionalDetectorOperator']=dict(identity,recipeKey=key,attenuation=None)
            out['compactDirectional']=dict(recipe=recipe.name,sha256=digest(recipe),coefficientStorage='none; float64 regeneration',workerStateBytes=len(serialized))
            out['directionalPartitions']=[list(t) for t in tasks]
            out['directionalResponseCache']=dict(contract='miphys-directional-response-cache-v146',budgetBytes=response_budget*2**30,precision='float64 lossless',scope='scanner/grid and angular material law when enabled; independent of attenuation',overflow='regenerate exact uncached batches')
            out['cacheScope']=('scanner, image grid and material angular map; attenuation-independent pair indices' if angular else 'scanner and image grid; compressed measured-pair indices and bounded endpoint response cache')
            out['geometricResponse']=dict(contract=CONTRACT,file='geometric_probability.bin',referenceSurface='entrance',
                raysPerPair=16 if state['cfg']['detectorGeometry']=='finite-face-gauss2' else 1,
                detectorEfficiencyIncluded=use,attenuationIncluded=False,unorderedPairs=True)
            det=folder/'detectors.npz'
            if not det.exists(): det.symlink_to(base/'detectors.npz')
            atomic(folder/'build-report.json',dict(contract=storage,parts=len(results),chunks=len(chunks),
                rays=sum(r['rays'] for r in results),storedBytes=sum(r['storedBytes'] for r in results)+len(raw),
                storedCoefficientBytes=0,patientRayFactorBytes=0,responseCache={k:sum(r.get('responseMetrics',{}).get(k,0) for r in results) for k in ('responseBytes','storedRays','cachedRays','regeneratedRays','nativeSeconds','cacheReadSeconds')},responseCacheBudgetBytes=response_budget*2**30,execution=json.loads((folder/'build-distribution.json').read_text()),
                physicalValidation='not established by software checks'))
            atomic(target,out)
        elif json.loads(target.read_text()).get('directionalDetectorOperator') != dict(identity,recipeKey=key,attenuation=None):
            raise ValueError('Compact scanner identity mismatch')
    op=CachedProjector(attach(folder,attenuation),**(selection or request['selection']),response='geometric-density-v1')
    op._directional_scanner_reused=reused;op._directional_scanner_folder=folder
    return op
