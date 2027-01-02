"""Allocation-local, ordered HD incident pairs. No per-chunk files or polling."""
import hashlib
import io
import json
from pathlib import Path
import time
import numpy as np
from plan import digest, atomic

# A file-driven run retains the input only on the MPI coordinator. Its
# measurement seals bind the byte digest, never a source filename or raster.
_activity = None


def supply_activity(values):
    global _activity
    _activity = np.ascontiguousarray(values, dtype='<f8')
    _activity.setflags(write=False)
    return hashlib.sha256(_activity).hexdigest()


def activity(request):
    if _activity is None or hashlib.sha256(_activity).hexdigest() != request['nativeActivitySha256']:
        raise ValueError('Native activity missing or changed on the coordinator')
    return _activity


vectors = {}
table_cache = {}
angular_bytes = {}
immutable = {}


def read(path):
    path = Path(path)
    return immutable[path] if path in immutable else path.read_bytes()


def fan(w, data=None):
    """Binary tree, one incoming copy per nonroot rank."""
    if w.rank:
        data = w.hear((w.rank-1)//2).tobytes()
    for child in (2*w.rank+1, 2*w.rank+2):
        if child < w.size:
            w.tell(data, child)
    return data


def share(w, obj):
    return json.loads(fan(w, None if w.rank else json.dumps(obj, allow_nan=False).encode()))


def gather(w, rows):
    if w.rank:
        w.tell(json.dumps(rows, allow_nan=False).encode(), 0)
        return None
    for rank in range(1,w.size):
        rows.extend(json.loads(w.hear(rank).tobytes()))
    return rows


def ranges(w, n):
    return n*w.rank//w.size, n*(w.rank+1)//w.size


def groups(n, ranks):
    for i in range(ranks):
        lo, hi = n*i//ranks, n*(i+1)//ranks
        full, tail = divmod(hi-lo,32768)
        cuts = [lo]
        if full: cuts.extend([32768,full])
        if tail: cuts.extend([tail,1])
        yield dict(cutRuns=cuts,retainEndpoints=True)


def generate(w, spec, base, scanning, limit, *, replay=None):
    import miphys_otf_pairs as pairs
    c = pairs.siddon.scanner(spec['scene'])
    cfg = pairs._configuration(c,spec['estimate']['configuration'])
    normal = c['boreNormals'][c['blocks']]
    nodes = pairs.v2.endpoint_nodes(c['centers'],normal,c['crystalSizeMm']).astype('<f8')
    nz = int(np.max(c['rings']))+1
    step = cfg['detectorsPerChunk']
    starts = range(0,len(nodes)-1,step)

    def batch(indices):
        needed = {t for i in indices for t in range(starts[i]//nz,(starts[i]+step-1)//nz+1)}
        build = pairs._enumerate(c,cfg,nodes,None,1,owned=needed)
        for i in indices:
            yield i, *build(starts[i])

    if scanning:
        # Bound the first pass even if acceptance is skewed. Keep only hashes,
        # counts and four candidate validation rows per logical chunk.
        local = []
        for i,ch,data in batch(range(*ranges(w,len(starts)))):
            rows = np.linspace(0,len(data)-1,min(4,len(data)),dtype=int)
            local.append((i,ch,[(int(j),data[j].tolist()) for j in rows]))
        inventory = gather(w,local)
        if not w.rank:
            if [row[0] for row in inventory]!=list(range(len(starts))):
                raise ValueError('Pair ownership mismatch')
            chunks = [row[1] for row in inventory]
            n = sum(ch['pairs'] for ch in chunks)
            if not w.size<=n<=limit:
                raise ValueError(f'{n} incident pairs outside allocation capacity [{w.size},{limit}]. Review MPI layout.')
            pairs.build(c,cfg,base,ram_chunks=chunks)
            eligible = [row for row in inventory if row[1]['pairs']]
            samples = [(i,j,np.asarray([pair],'<u4'))
                       for k in np.linspace(0,len(eligible)-1,min(8,len(eligible)),dtype=int)
                       for i,_,rows in [eligible[k]] for j,pair in rows]
            print(f'MPI inventory verified: {n} pairs, {len(chunks)} logical chunks, zero pair files',flush=True)
    path = base/'manifest.json'
    if replay is None:
        immutable[path] = fan(w,None if w.rank else path.read_bytes())
        m = json.loads(immutable[path])
        configured = m['configuration'] == cfg
    else:
        # V2 adds projector-only configuration and coefficient inventory. The
        # pairs must still match every original, ordered uint32 record.
        m = replay
        configured = (m['detectorCount']==len(nodes) and m['scannerAcceptance']==c['rule']
                      and all(m['configuration'].get(k)==v for k,v in cfg.items()))
    if not configured or len(starts)!=len(m['chunks']) or m['pairs']<w.size:
        raise ValueError('Saved MPI dimensions differ')
    lo,hi = ranges(w,m['pairs'])
    pos,owned = 0,[]
    for i,ch in enumerate(m['chunks']):
        end = pos+ch['pairs']
        if ch['pairs'] and pos<hi and end>lo: owned.append(i)
        elif replay is not None and not ch['pairs'] and i%w.size==w.rank:
            owned.append(i)
        pos = end
    if pos!=m['pairs']:raise ValueError('Invalid pair prefix')
    for i,ch,data in batch(owned):
        expected = m['chunks'][i]
        if replay is not None and m['contract']==pairs.v2.CONTRACT:
            expected = dict(start=expected['start'], end=expected['end'], pairs=expected['pairs'],
                            entries=0, folder=expected['folder'], files={'pairs.bin':expected['files']['pairs.bin']})
        if ch!=expected:raise ValueError(f'Pair order or checksum changed at chunk {i}')
        vectors[str(base/ch['folder']/'pairs.bin')] = data
    return m, samples if scanning and not w.rank else None


def check_memory(m, scanner, execution):
    """Re-evaluate ResidentReconPlanner with the exact source spans before projection."""
    from bisect import bisect_right
    costs = execution.get('mpiCosts')
    if not costs:return
    dim = scanner['dimensions']
    faces, nz = dim['faces'], dim['axial']
    pos = nz*dim['tangential']
    nd = faces*pos
    direct = scanner.get('detectorOperator')=='geometric'
    delta = 0 if direct else 4*nz+4
    nv = int(np.prod(m['configuration']['grid']))
    per = execution['ranksPerNode']
    ranks = execution['nodes']*per
    chunks = [ch for ch in m['chunks'] if ch['pairs']]
    ends = np.cumsum([ch['pairs'] for ch in chunks]).tolist()
    def widths(first,stop):
        result = {}
        for face in range(faces):
            begin,end = face*pos,(face+1)*pos
            lo,hi = end,begin
            for wrap in (-nd,0,nd):
                a,b = max(begin,first-delta+wrap),min(end,stop+delta+wrap)
                if a<b:lo,hi = min(lo,a),max(hi,b)
            if hi>lo:result[face]=hi-lo
        return result
    sizes,rx = [],[]
    for i in range(ranks):
        a,b = m['pairs']*i//ranks,m['pairs']*(i+1)//ranks
        first = chunks[bisect_right(ends,a)]['start']
        stop = chunks[bisect_right(ends,b-1)]['end']
        cells = [0]*8
        cols = widths(first+1,nd)
        for f,x in widths(first,stop).items():
            for g,y in cols.items():
                if f!=g:cells[((f+g)//2)%8]+=x*y
        sizes.append((sum(cells),max(cells),b-a))
        rx.append(8*max(cells))
    for cost in costs:
        usage = [0]*execution['nodes']
        usage[0] = cost['extra']+sum(rx[1:])+max(rx)
        for i,(total,largest,n) in enumerate(sizes):
            fixed = (0 if direct else nd*324)+8*nv*(13 if i else 23)+largest*24+total+n
            if cost['generate']:fixed=max(fixed,24*nv+16*total+32*pos*pos+(0 if direct else nd*324))
            fixed+=cost.get('timed',0)*((8*total if cost['generate'] else total+8*largest)+8*n)
            usage[i//per]+=fixed+576*1048576+cost['lookup']+1400*n
        print('Exact route estimate, peak GiB/node',round(max(usage)/2**30,2),flush=True)
        if max(usage)>cost['limit']:
            raise MemoryError('Actual detector routing exceeds reviewed memory. Increase GiB per node or reduce ranks per node.')


def materialize(config, acq, q, m, samples, w):
    from otf_response import prepare_response
    root = acq/'ram-scanner'
    base = root/'weights'
    d = q['mergedProjectorV286'].copy()
    d['geometryManifestSha256'] = digest(base/'manifest.json')
    model = q.get('empiricalDetectorModel')
    if bool(model)!=bool(q['acquisitionPhysics'].get('empiricalDetector')):
        raise ValueError('Detector model mismatch')
    if model:
        if model['sha256']!=d['modelSha256']:raise ValueError('Calibration changed')
        print('MPI coordinator preparing and validating compact #12',flush=True)
        atomic(root/'scene.json',q['ramPlan']['scene'])
        d.update(prepare_response(base,root/'scene.json',model,root,samples))
    q.update(cache=str(base), mergedProjectorV286=d)
    n = m['pairs']
    segments = [dict(chunk=i,offset=0,rows=c['pairs'],path=str(base/c['folder']/'pairs.bin'),
                     sha256=c['files']['pairs.bin']['sha256']) for i,c in enumerate(m['chunks']) if c['pairs']]
    for item in config['stages']:
        folder = Path(item['folder'])
        r,ex,s = [json.loads((folder/name).read_bytes()) for name in FILES]
        if (r['mergedProjectorV286']['mpiRecipe']!=d['mpiRecipe'] or ex['mode']!='onfly'
                or s['geometryManifestSha256']!=d['mpiRecipe'] or Path(r['acquisition'])!=acq):
            raise ValueError('Inconsistent scanner recipe')
        r.update(cache=str(base),mergedProjectorV286=d)
        ex.update(incidentPairs=n,ranks=list(groups(n,w.size)))
        s.update(geometry=str(base),geometryManifestSha256=d['geometryManifestSha256'],incidentPairs=n,
                 parts=[dict(rank=0,lo=0,hi=n,segments=segments)])
        if model:
            compact = root/'compact-response'
            cm = json.loads((compact/'manifest.json').read_bytes())
            if sum(x['bytes'] for x in cm['files'].values())>32*1024**2:
                raise MemoryError('Compact lookup exceeds the reviewed 32 MiB per-rank allowance')
            s.update(compact=str(compact),responseManifestSha256=d['responseManifestSha256'],dimensions=cm['dimensions'])
        for name,obj in zip(FILES,(r,ex,s)):
            atomic(folder/name,obj)
            item[FILES[name]]=digest(folder/name)


FILES = {'request.json':'request','execution.json':'execution','scanner-plan.json':'scanner'}


def _share_response(w, scanner):
    """Send a single verified compact response through the existing tree."""
    if scanner['compact']:
        from forward import read_tables
        folder = Path(scanner['compact'])
        for name in ('manifest.json','verification.json','complete.json'):
            path = folder/name
            immutable[path] = fan(w,None if w.rank else path.read_bytes())
        tables = read_tables(scanner) if not w.rank else None
        if not w.rank:
            buf = io.BytesIO()
            np.savez(buf,**tables)
        expected = fan(w,None if w.rank else hashlib.sha256(buf.getbuffer()).digest())
        payload = fan(w,None if w.rank else buf.getvalue())
        if hashlib.sha256(payload).digest()!=expected:raise ValueError('MPI detector broadcast mismatch')
        if w.rank:
            with np.load(io.BytesIO(payload),allow_pickle=False) as packed:
                tables = {name:packed[name] for name in packed.files}
        table_cache[scanner['responseManifestSha256']] = tables


def share_saved(w, config, acq):
    """Distribute the large common manifests once for file-driven V2 jobs."""
    first = Path(config['stages'][0]['folder'])
    path = first / 'scanner-plan.json'
    immutable[path] = fan(w, None if w.rank else path.read_bytes())
    scanner = json.loads(immutable[path])
    for item in config['stages']:
        if item['scanner'] != hashlib.sha256(immutable[path]).hexdigest():
            raise ValueError('File stages have different scanner identities')
        immutable[Path(item['folder']) / 'scanner-plan.json'] = immutable[path]
    for item in (acq / 'request.json', Path(scanner['geometry']) / 'manifest.json'):
        immutable[item] = fan(w, None if w.rank else item.read_bytes())
    _share_response(w, scanner)


def _saved_factors(w, first, scanner):
    """Retain only original scalar #3 factors for chunks intersecting this rank."""
    from inputs import state
    st = state(first, scanner, metadata_only=True)
    if not st['attenuation']:
        raise ValueError('Missing attenuation factors for this reconstruction')
    root, manifest, tasks = st['attenuation']
    for i, task in enumerate(tasks):
        ch = st['m']['chunks'][task['chunk']]
        if str(st['base']/ch['folder']/'pairs.bin') not in vectors:
            continue
        name = f'factors/{i:06d}.f64'
        path = root/name
        data = np.fromfile(path, dtype='<f8')
        if (data.size != task['count'] or path.stat().st_size != 8*task['count']
                or hashlib.sha256(data).hexdigest()!=manifest['files'][name]['sha256']):
            raise ValueError('Invalid frozen #3 factors at '+name)
        vectors[str(path)] = data


def _replay_pairs(w, config, workspace, start):
    """Rebuild incident indices in RAM, never lock, repair or write the old scanner."""
    from otf_prepare import check_segments
    if config['acquire'] or config['generate'] or config['background'] or not config['stages']:
        raise ValueError('Expected a read-only reconstruction')
    first = Path(config['stages'][0]['folder'])
    request = share(w, None if w.rank else json.loads((first/'request.json').read_bytes()))
    acq = Path(request['acquisition']).resolve()
    share_saved(w, config, acq)
    scanner = json.loads(read(first/'scanner-plan.json'))
    base = Path(scanner['geometry'])
    raw = read(base/'manifest.json')
    m = json.loads(raw)
    q = json.loads(read(acq/'request.json'))
    d = q['mergedProjectorV286']
    if (q.get('ramPlan') or d.get('mpiRecipe') or base.resolve()!=Path(q['cache']).resolve()
            or d!=request['mergedProjectorV286'] or d['geometryManifestSha256']!=scanner['geometryManifestSha256']
            or hashlib.sha256(raw).hexdigest()!=scanner['geometryManifestSha256']
            or m['contract'] not in ('miphys-otf-pair-plan-v1','miphys-merged-angular-projector-v2')):
        raise ValueError('Unexpected acquisition or scanner identity for pair regeneration')
    check_segments(scanner,base,m)
    if not w.rank:
        ex = json.loads((first/'execution.json').read_bytes())
        if ex['ranks'] != list(groups(m['pairs'],w.size)):
            raise ValueError('Unexpected pair ownership layout')
        check_memory(m,scanner,ex)
        print('Recreating frozen detector pairs in RAM on',w.size,'ranks',flush=True)
    spec = dict(scene=config['replayScene'],estimate=m)
    generate(w,spec,base,False,None,replay=m)
    if not scanner['compact']:
        path = base/m['angularDistribution']['file']
        angular_bytes[str(path)] = fan(w,None if w.rank else path.read_bytes())
    ac_stage = share(w, None if w.rank else next((s['folder'] for s in config['stages']
                     if json.loads(read(Path(s['folder'])/'request.json'))['corrections'].get('attenuation')), None))
    if ac_stage is not None:
        _saved_factors(w, Path(ac_stage), scanner)
    if not w.rank:
        result = dict(ranks=w.size,pairs=m['pairs'],pairFiles=0,scanner=scanner['geometryManifestSha256'],
                      response=scanner['responseManifestSha256'],seconds=time.monotonic()-start,
                      regeneration=m['contract'])
        atomic(workspace/'mpi-setup.json',result)
        print('Read-only MPI scanner ready', result, flush=True)


def setup(w,config,workspace):
    if config['strategy']!='onfly': return
    start = time.monotonic()
    if config.get('replayScene'):
        return _replay_pairs(w, config, workspace, start)
    first = Path(config['stages'][0]['folder'])
    scanning = config['acquire']
    info = None
    if not w.rank:
        r = json.loads((first/'request.json').read_bytes())
        if r['mergedProjectorV286'].get('mpiRecipe'):
            for item in config['stages']:
                for name,key in FILES.items():
                    if digest(Path(item['folder'])/name)!=item[key]:
                        raise ValueError('Staged MPI input changed: '+name)
            acq = Path(r['acquisition']).resolve()
            raw = (acq/'request.json').read_bytes()
            if scanning and 'acquisitionRequestSha256' in config and (
                    config.get('dataset') != str(acq) or
                    hashlib.sha256(raw).hexdigest() != config['acquisitionRequestSha256']):
                raise ValueError('Staged acquisition inputs changed')
            q = json.loads(raw)
            del raw
            ex = json.loads((first/'execution.json').read_bytes())
            if (ex['nodes']*ex['ranksPerNode']!=w.size or (scanning and first!=acq/'ab6')
                    or q['mergedProjectorV286']!=r['mergedProjectorV286']):
                raise ValueError('MPI acquisition identity or placement mismatch')
            info = [str(acq),q['ramPlan'],ex.get('mpiPairLimit'),bool(q['acquisitionPhysics'].get('attenuation'))]
            print(f'MPI detector setup on {w.size} ranks',flush=True)
    info = share(w,info)
    if info is None:return
    acq,spec,limit,ac = info
    acq = Path(acq)
    base = acq/'ram-scanner'/'weights'
    m,samples = generate(w,spec,base,scanning,limit)
    if not w.rank:
        check_memory(m,json.loads((first/'scanner-plan.json').read_bytes()),ex)
        if scanning:
            materialize(config,acq,q,m,samples,w)
    if ac:
        from otf_attenuation import mpi_factors
        mpi_factors(w,acq,q if not w.rank else None,m,scanning,workspace)
    if not w.rank and scanning:
        import miphys_ab6_inline as inline
        atomic(acq/'request.json',q)
        print('MPI coordinator preparing source and requested backgrounds',flush=True)
        inline.prepare(acq, defer_backgrounds=bool(config.get('dataset')))
        atomic(workspace/'mpi-resolved.json',config)
    config.update(share(w,config))
    for path in [acq/'request.json',first/'scanner-plan.json']:
        immutable[path] = fan(w,None if w.rank else path.read_bytes())
    for item in config['stages'][1:]:
        path = Path(item['folder'])/'scanner-plan.json'
        if item['scanner']==config['stages'][0]['scanner']:
            immutable[path] = read(first/'scanner-plan.json')
    scanner = json.loads(read(first/'scanner-plan.json'))
    from otf_prepare import check_segments
    check_segments(scanner,base,m)
    if hashlib.sha256(read(base/'manifest.json')).hexdigest()!=scanner['geometryManifestSha256']:
        raise ValueError('MPI geometry digest mismatch')
    _share_response(w, scanner)
    if not scanner['compact']:
        path = base/m['angularDistribution']['file']
        angular_bytes[str(path)] = fan(w,None if w.rank else path.read_bytes())
    if not w.rank:
        result = dict(ranks=w.size,pairs=m['pairs'],pairFiles=0,scanner=scanner['geometryManifestSha256'],
                      response=scanner['responseManifestSha256'],seconds=time.monotonic()-start)
        atomic(workspace/'mpi-setup.json',result)
        print('MPI scanner ready',result,flush=True)
