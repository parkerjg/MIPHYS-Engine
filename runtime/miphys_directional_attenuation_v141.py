"""Patient-only transmission factors for an immutable directional scanner cache.

One float64 transmission per stored entrance ray, with bounded checksummed
frames in one file per partition. Geometry, voxel paths and directional endpoint
distributions are referenced, never copied. Both H and H.T use the same factors.
The full detector-to-detector segment is integrated, including material outside
the emission grid. Material-angular (non-straight) operators use their legacy
coupled path instead; they must never enter this cache.
"""
import contextlib
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace
import time
import miphys_native_bootstrap_v215 as native_runtime
native_runtime.restore()
import numpy as np
from miphys_attenuation_v66 import digest
from miphys_directional_cluster_v134 import atomic

CONTRACT = 'miphys-directional-patient-attenuation-v141'
STATE = None
PREFIX = struct.Struct('<Q32s')


def weighted_frames(op, chunk):
    """Read only the current bounded frame; rows/subsets retain original ray order."""
    from miphys_directional_packed_v140 import frames, SCANNER_FORMAT
    descriptor = chunk.get('patientTransmission')
    if descriptor is None:
        if getattr(op,'manifest',{}).get('directionalPatientAttenuation'):
            raise ValueError('Patient attenuation missing from directional chunk')
        yield from frames(op, chunk)
        return
    if chunk['factorized']['format'] != SCANNER_FORMAT or descriptor.get('contract') != CONTRACT:
        raise ValueError('Invalid directional patient attenuation format')
    path = op.root / descriptor['file']
    with path.open('rb') as stream:
        if os.fstat(stream.fileno()).st_size != descriptor['fileBytes']:
            raise ValueError('Patient attenuation file size mismatch')
        stream.seek(descriptor['offset'])
        end = descriptor['offset'] + descriptor['bytes']; total = 0; sha = hashlib.sha256()
        for frame in frames(op, chunk):
            count = len(frame['ptr'])-1
            with getattr(op,'_directional_gate',None) or contextlib.nullcontext():
                header = stream.read(PREFIX.size)
                if len(header) != PREFIX.size: raise ValueError('Short patient attenuation frame')
                saved_count, checksum = PREFIX.unpack(header)
                if saved_count != count or stream.tell()+count*8 > end:
                    raise ValueError('Patient attenuation ray alignment mismatch')
                raw = stream.read(count*8)
            if len(raw) != count*8 or hashlib.sha256(raw).digest() != checksum:
                raise ValueError('Patient attenuation checksum mismatch')
            values = np.frombuffer(raw, dtype='<f8')
            if not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):
                raise ValueError('Invalid patient transmission probability')
            sha.update(header); sha.update(raw); total += count
            yield dict(frame, transmission=values)
        if stream.tell() != end or total != descriptor['rays'] or sha.hexdigest() != descriptor['sha256']:
            raise ValueError('Patient attenuation chunk checksum/alignment mismatch')


def init_build(state):
    global STATE
    STATE = dict(state)
    geometry = Path(state['geometryFolder'])
    if digest(geometry/'manifest.json') != state['geometryManifestSha256']:
        raise ValueError('Scanner cache changed before attenuation preparation')
    manifest = json.loads((geometry/'manifest.json').read_text())
    from miphys_directional_packed_v140 import SCANNER_FORMAT
    if manifest['directionalDetectorOperator']['storage'] != SCANNER_FORMAT:
        raise ValueError('Patient attenuation requires a reusable scanner cache')
    STATE['geometryOp'] = SimpleNamespace(root=geometry, manifest=manifest)
    groups = {}
    for chunk in manifest['chunks']:
        groups.setdefault(chunk['folder'], []).append(chunk)
    STATE['groups'] = groups
    d = state['attenuation']
    if d.get('voxelMap'):
        from miphys_voxel_attenuation_v68 import VoxelTransmission, location
        STATE['transmission'] = VoxelTransmission(location(Path(state['base']),d['voxelMap']),d['voxelMap'])
    else:
        from cached_effects import transmission
        STATE['transmission'] = lambda a,b: transmission(a,b,d['shapes'])


def build_chunk(task):
    from miphys_directional_packed_v140 import endpoint_frames
    from miphys_directional_storage_v140 import reserve
    number,start,end = task; state = STATE
    folder = Path(state['folder']) / ('part-%06d'%number); folder.mkdir(exist_ok=True)
    receipt = folder/'complete.json'; path = folder/'transmission.bin'
    progress = state.get('_progress',lambda *a,**kw:None)
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved.get('partition') != list(task) or saved.get('identity') != state['identity']:
            raise ValueError('Patient attenuation partition identity mismatch')
        info = saved['file']
        if not path.exists() or path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
            raise ValueError('Patient attenuation cache checksum mismatch')
        reserve(state,info['bytes'])
        progress(number,rays=saved['rays'],bytes=info['bytes'],detectors=end-start,reused=1)
        return saved
    op = state['geometryOp']; chunks = []; rays = 0; last = 0.
    with path.open('wb') as stream:
        for original in state['groups'].get(folder.name,[]):
            offset = stream.tell(); chunk_sha = hashlib.sha256(); chunk_rays = 0
            for frame in endpoint_frames(op,original):
                a,b = frame['entrance_a'],frame['entrance_b']
                values = np.asarray(state['transmission'](a,b),dtype='<f8')
                if values.shape != (len(a),) or not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):
                    raise ValueError('Invalid patient attenuation factors')
                raw = values.tobytes(); header = PREFIX.pack(len(values),hashlib.sha256(raw).digest())
                reserve(state,len(header)+len(raw))
                stream.write(header); stream.write(raw); chunk_sha.update(header); chunk_sha.update(raw)
                rays += len(values); chunk_rays += len(values)
                if time.monotonic()-last >= 2:
                    progress(number,rays=rays,bytes=stream.tell()); last = time.monotonic()
            if chunk_rays != original['factorized']['rays']:
                raise ValueError('Scanner ray count changed during attenuation preparation')
            chunk = copy.deepcopy(original)
            chunk['folder'] = os.path.relpath(op.root/original['folder'],Path(state['folder']))
            chunk['patientTransmission'] = dict(contract=CONTRACT,file=folder.name+'/transmission.bin',
                offset=offset,bytes=stream.tell()-offset,rays=chunk_rays,sha256=chunk_sha.hexdigest())
            chunks.append(chunk)
        stream.flush(); os.fsync(stream.fileno())
    info = dict(bytes=path.stat().st_size,sha256=digest(path))
    for chunk in chunks: chunk['patientTransmission']['fileBytes'] = info['bytes']
    result = dict(partition=list(task),identity=state['identity'],chunks=chunks,rays=rays,
                  file=info,storedBytes=info['bytes'])
    atomic(receipt,result)
    progress(number,rays=rays,bytes=info['bytes'],detectors=end-start)
    return result


def attach(geometry, base, attenuation, request):
    """Return an immutable patient view or the unattenuated scanner cache."""
    geometry = Path(geometry); base = Path(base)
    if attenuation is None: return geometry
    manifest = json.loads((geometry/'manifest.json').read_text())
    from miphys_directional_packed_v140 import SCANNER_FORMAT
    if manifest['directionalDetectorOperator']['storage'] != SCANNER_FORMAT:
        raise ValueError('Cannot attach patient factors to a coupled directional cache')
    code = Path(__file__).parent
    identity = dict(contract=CONTRACT,scannerManifestSha256=digest(geometry/'manifest.json'),
        attenuation=attenuation,implementation={n:digest(code/n) for n in
            ('miphys_directional_attenuation_v141.py','miphys_directional_packed_v140.py')})
    key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    folder = geometry/'patient-attenuation-v141'/key; folder.mkdir(parents=True,exist_ok=True)
    with (folder/'build.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target = folder/'manifest.json'
        if target.exists():
            if json.loads(target.read_text()).get('directionalPatientAttenuation',{}).get('identity') != identity:
                raise ValueError('Patient attenuation operator identity mismatch')
            return folder
        state = dict(folder=str(folder),base=str(base),geometryFolder=str(geometry),
            geometryManifestSha256=identity['scannerManifestSha256'],attenuation=attenuation,
            identity=key,buildPhase='patient-attenuation',angular=[],timing=False,
            detectorCount=sum(t[2]-t[1] for t in manifest['directionalPartitions'])+1,
            raysTotal=sum(c['factorized']['rays'] for c in manifest['chunks']))
        from miphys_directional_cluster_v134 import build
        results = build(state,manifest['directionalPartitions'],request)
        out = copy.deepcopy(manifest); out['key'] = key
        out['chunks'] = [c for r in results for c in r['chunks']]
        if len(out['chunks']) != len(manifest['chunks']):
            raise ValueError('Incomplete patient attenuation chunk coverage')
        out['directionalPatientAttenuation'] = dict(identity=identity,scannerCache=str(geometry),
            storage='one-float64-transmission-per-stored-ray',fullDetectorSegment=True)
        out['directionalDetectorOperator']['attenuation'] = attenuation
        out['geometricResponse']['attenuationIncluded'] = True
        det = folder/'detectors.npz'
        if not det.exists(): det.symlink_to(geometry/'detectors.npz')
        atomic(folder/'build-report.json',dict(contract=CONTRACT,rays=sum(r['rays'] for r in results),
            storedBytes=sum(r['storedBytes'] for r in results),scannerCache=str(geometry),
            parts=len(results),attenuation=attenuation))
        atomic(target,out)
    return folder

# Compact v142 extension: fixed-size packed shards, independent of measured
# subset, image, detector-response selection and reconstruction iteration.
COMPACT_CONTRACT = 'miphys-compact-patient-transmission-v161'
COMPACT_PAGE_RAYS = 131072
COMPACT_SHARDS = 32
COMPACT_STATE = None


def compact_identity(op, state):
    from miphys_directional_cluster_v134 import encode
    patient = op.manifest.get('directionalPatientAttenuation')
    if not patient or state.get('angular') or 'transmission' not in state:
        return None
    code = Path(__file__).parent
    from miphys_subset_store_v1 import numerical_digest
    identity = dict(contract=COMPACT_CONTRACT, builder=numerical_digest(Path(__file__),['compact_incident']), pageRays=COMPACT_PAGE_RAYS, scanner=state['scanner'],
        configuration=state['cfg'], attenuation=patient['identity']['attenuation'],
        implementation={name:digest(code/name) for name in
            ('miphys_directional_compact_v142.py','miphys_directional_detector_v111.py',
             'miphys_siddon_part1.py','miphys_voxel_attenuation_v68.py','cached_effects.py')})
    raw = json.dumps(identity,default=encode,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    key = hashlib.sha256(raw).hexdigest()
    return key, Path(state['base'])/'patient-attenuation-v141'/key


def compact_incident(incident):
    """Original full detector segments and ray order; no endpoint expansion."""
    from miphys_directional_compact_v142 import groups
    state = COMPACT_STATE; pieces = []; count = 0
    for batch in groups(state,incident):
        a,b = batch[:2]
        values = np.asarray(state['transmission'](a,b),dtype='<f8')
        if values.shape != (len(a),) or not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):
            raise ValueError('Invalid compact patient factors')
        count += values.nbytes
        if count > 256*1024**2:raise MemoryError('One detector exceeds the bounded patient-factor buffer')
        pieces.append(values)
    return incident, np.concatenate(pieces) if pieces else np.empty(0,dtype='<f8')


def compact_receipt(folder, number, key, full=False):
    path = folder/('shard-%02d.json'%number)
    if not path.exists():return None
    result = json.loads(path.read_text()); data = folder/('shard-%02d.bin'%number)
    if result.get('key') != key or result.get('shard') != number or result.get('pageRays') != COMPACT_PAGE_RAYS:
        raise ValueError('Patient factor shard identity mismatch')
    if data.stat().st_size != result['bytes'] or (full and digest(data)!=result['sha256']):
        raise ValueError('Patient factor shard checksum/size mismatch')
    return result


def compact_rank(context_path, local=False, publish=None):
    """One writer per shard; allocated CPUs integrate distinct incidents in RAM."""
    import concurrent.futures as cf
    import multiprocessing as mp
    from miphys_directional_cluster_v134 import decode
    from miphys_voxel_attenuation_v68 import VoxelTransmission, location
    context = json.loads(Path(context_path).read_text()); folder = Path(context['folder'])
    rank = 0 if local else int(os.environ['SLURM_PROCID'])
    if not 0<=rank<context['nodes'] or (not local and int(os.environ['SLURM_NTASKS'])!=context['nodes']):
        raise RuntimeError('Patient cache rank allocation mismatch')
    with (folder/'writers.lock').open('a+b') as lease:
        fcntl.flock(lease,fcntl.LOCK_SH|fcntl.LOCK_NB)
        if json.loads((folder/'context.json').read_text())['attempt'] != context['attempt']:
            raise RuntimeError('Stale patient cache attempt')
        if digest(folder/'state.json')!=context['stateSha256'] or digest(Path(__file__))!=context['runtimeSha256']:
            raise ValueError('Patient cache build inputs changed')
        global COMPACT_STATE
        state = json.loads((folder/'state.json').read_text(),object_hook=decode)
        desc = state['attenuation']
        if desc.get('voxelMap'):
            path = location(Path(state['base']),desc['voxelMap'])
            if digest(path)!=desc['voxelMap']['sha256']:raise ValueError('Patient mu-map checksum mismatch')
            state['transmission'] = VoxelTransmission(path,desc['voxelMap'])
            # Shared read-only pages inherited by fork workers. No repeated
            # random scratch faults on the material map during integration.
            state['transmission'].data = np.array(state['transmission'].data,copy=True)
            state['transmission'].data.flags.writeable = False
        else:
            from cached_effects import transmission
            state['transmission'] = lambda a,b:transmission(a,b,desc['shapes'])
        COMPACT_STATE = state
        report = dict(rank=rank,attempt=context['attempt'],status='building',workers=context['workers'],
            incidentsDone=0,rays=0,bytes=0,shardsReused=0)
        last = 0.
        def update(force=False):
            nonlocal last
            if force or time.monotonic()-last>=2:
                atomic(folder/('rank-%02d.json'%rank),report);last=time.monotonic()
                if publish:publish()
        update(True)
        try:
            # Only scientific arrays and geometry are inherited; this dedicated
            # single-threaded rank has no live worker threads when it forks.
            with cf.ProcessPoolExecutor(max_workers=context['workers'],mp_context=mp.get_context('fork')) as pool:
                for number in range(rank,context['shards'],context['nodes']):
                    incidents = list(range(number,state['detectors']-1,context['shards']))
                    saved = compact_receipt(folder,number,context['key'],full=True)
                    if saved is not None:
                        if sorted(map(int,saved['incidents']))!=incidents:raise ValueError('Incomplete patient shard coverage')
                        report['incidentsDone']+=len(incidents);report['rays']+=saved['rays'];report['bytes']+=saved['bytes'];report['shardsReused']+=1
                        update();continue
                    data = folder/('shard-%02d.bin'%number);temp=data.with_suffix('.partial')
                    index={};sha=hashlib.sha256();rays=0;iterator=iter(incidents);pending={}
                    def submit():
                        i=next(iterator,None)
                        if i is not None:pending[pool.submit(compact_incident,i)]=i
                    for _ in range(2*context['workers']):submit()
                    with temp.open('wb',buffering=1024**2) as stream:
                        while pending:
                            ready,_=cf.wait(pending,timeout=2,return_when=cf.FIRST_COMPLETED)
                            for future in ready:
                                expected=pending.pop(future);i,values=future.result()
                                if i!=expected:raise ValueError('Patient incident result mismatch')
                                pages=[]
                                for start in range(0,len(values),COMPACT_PAGE_RAYS):
                                    raw=values[start:start+COMPACT_PAGE_RAYS].tobytes()
                                    if stream.tell()+len(raw)>context['shardBudget']:raise OSError('Patient factor shard exceeded storage budget')
                                    pages.append([stream.tell(),len(raw)//8,hashlib.sha256(raw).hexdigest()])
                                    stream.write(raw);sha.update(raw)
                                index[str(i)]=dict(rays=len(values),pages=pages)
                                rays+=len(values);report['rays']+=len(values);report['bytes']+=values.nbytes;report['incidentsDone']+=1
                                submit()
                            update()
                        stream.flush();os.fsync(stream.fileno())
                    temp.replace(data)
                    atomic(folder/('shard-%02d.json'%number),dict(key=context['key'],shard=number,pageRays=COMPACT_PAGE_RAYS,
                        rays=rays,bytes=data.stat().st_size,sha256=sha.hexdigest(),incidents=index))
            report['status']='complete';update(True)
        except BaseException as exc:
            report.update(status='failed',error=str(exc));update(True);raise
        finally:COMPACT_STATE=None


def prepare_compact(op, request, root):
    """Build once using the existing allocation; subsequent jobs only read metadata.

    Complete shards survive interruption. One coordinator plus shared rank leases
    excludes duplicate concurrent builders, including orphan ranks.
    """
    import subprocess,sys,uuid
    from miphys_directional_compact_v142 import load_state, FORMAT
    from miphys_directional_cluster_v134 import encode, terminate
    if op.manifest.get('directionalDetectorOperator',{}).get('storage')!=FORMAT:return None
    state=load_state(op);identity=compact_identity(op,state)
    if identity is None:return None
    key,folder=identity;folder.mkdir(parents=True,exist_ok=True);root=Path(root);started=time.monotonic()
    def finished(status,manifest):
        result=dict(status=status,key=key,path=str(folder),rays=manifest['rays'],storedBytes=manifest['bytes'],
            shards=manifest['shards'],elapsedSeconds=time.monotonic()-started,scope='full detector-segment transmission; independent of image and measured subsets')
        print('Patient attenuation cache: '+json.dumps(result),flush=True)
        if hasattr(op,'_compact_runtime161'):del op._compact_runtime161
        return result
    def ready():
        target=folder/'manifest.json'
        if not target.exists():return None
        value=json.loads(target.read_text())
        if value.get('contract')!=COMPACT_CONTRACT or value.get('key')!=key:raise ValueError('Patient cache identity mismatch')
        return value
    with (folder/'build.lock').open('a+b') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('Waiting for another job to finish this same patient attenuation cache',flush=True)
            atomic(root/'progress.json',dict(stage='Preparing directional patient attenuation cache · waiting for existing builder',updatedAt=time.time()))
            fcntl.flock(lock,fcntl.LOCK_EX)
        manifest=ready()
        if manifest:return finished('reused',manifest)
        nodes=int(request.get('nodes',1));cpus=int(request.get('workers',1));n=len(state['scanner']['ids'])
        if nodes<1 or cpus<1:raise ValueError('Invalid patient cache allocation')
        if nodes>1 and (not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_JOB_NUM_NODES','0'))!=nodes or int(os.environ.get('SLURM_CPUS_PER_TASK','0'))<cpus):
            raise RuntimeError('Patient cache preparation requires the requested Slurm allocation')
        shards=min(COMPACT_SHARDS,max(1,n-1))
        # Bound queued result arrays and temporary integration buffers; forked
        # scanner and mu-map pages are shared, not duplicated per worker.
        memory=int(request.get('memoryGbPerNode',128))*2**30
        workers=min(cpus,max(1,int(memory*.6)//(1024**3)),max(1,n-1))
        with (folder/'writers.lock').open('a+b') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            from miphys_directional_storage_v140 import preflight
            storage=preflight(folder,list(range(shards)),0,request,extra_entries=3*nodes+10)
            # Conservative geometric upper bound, before admission/FOV clipping.
            rays_per_pair=16 if state['cfg']['detectorGeometry']=='finite-face-gauss2' else 1
            upper=max(sum(n-i-1 for i in range(k,n-1,shards)) for k in range(shards))*rays_per_pair*8
            if upper*shards>storage['cacheByteBudget']:raise OSError('Insufficient headroom for bounded patient transmission cache: up to %.3f GiB'%(upper*shards/2**30))
            build_state=dict(scanner=state['scanner'],cfg=state['cfg'],detectors=n,base=str(state['base']),
                attenuation=op.manifest['directionalPatientAttenuation']['identity']['attenuation'])
            (folder/'state.json').write_text(json.dumps(build_state,default=encode,allow_nan=False,separators=(',',':')))
            context=dict(key=key,folder=str(folder),nodes=nodes,workers=workers,shards=shards,shardBudget=upper,
                stateSha256=digest(folder/'state.json'),runtimeSha256=digest(Path(__file__)),attempt=uuid.uuid4().hex)
            atomic(folder/'context.json',context)
        def publish():
            reports=[]
            for rank in range(nodes):
                path=folder/('rank-%02d.json'%rank)
                if path.exists():
                    r=json.loads(path.read_text())
                    if r.get('attempt')==context['attempt']:reports.append(r)
            atomic(root/'progress.json',dict(stage='Preparing directional patient attenuation cache',chunksDone=sum(r['incidentsDone'] for r in reports),
                chunksTotal=n-1,progressUnit='incident detectors',nodes=nodes,nodesReported=len(reports),actualWorkers=sum(r['workers'] for r in reports),
                sensitivityCache=None,patientAttenuationCache=dict(status='building',key=key,rays=sum(r['rays'] for r in reports)),updatedAt=time.time()))
            for r in reports:
                if r['status']=='failed':raise RuntimeError('Patient attenuation rank failed: '+r['error'])
            return reports
        print('Preparing reusable patient attenuation: %s nodes, %s workers/node, at most %s packed data files; no voxel coefficients stored'%(nodes,workers,shards),flush=True)
        publish()
        if nodes==1:compact_rank(folder/'context.json',local=True,publish=publish)
        else:
            command=native_runtime.rank_command(Path(__file__).resolve(),['--compact-rank',str(folder/'context.json')],nodes,cpus)
            process=subprocess.Popen(command,start_new_session=True,env=native_runtime.child_environment())
            try:
                while process.poll() is None:publish();time.sleep(2)
                if process.returncode:raise RuntimeError('Patient attenuation build exited '+str(process.returncode))
            finally:terminate(process)
        reports=publish()
        if len(reports)!=nodes or any(r['status']!='complete' for r in reports):raise ValueError('Incomplete patient cache ranks')
        receipts=[]
        for k in range(shards):
            r=compact_receipt(folder,k,key)
            if r is None or sorted(map(int,r['incidents']))!=list(range(k,n-1,shards)):raise ValueError('Incomplete patient cache coverage')
            receipts.append(dict(bytes=r['bytes'],sha256=digest(folder/('shard-%02d.json'%k))))
        manifest=dict(contract=COMPACT_CONTRACT,key=key,shards=shards,files=receipts,
            rays=sum(r['rays'] for r in reports),bytes=sum(r['bytes'] for r in reports),pageRays=COMPACT_PAGE_RAYS)
        atomic(folder/'manifest.json',manifest)
        return finished('built',manifest)


class CompactRuntime:
    """Bounded sequential reads; immutable decoded pages/pair indices share 64 MiB."""
    def __init__(self,op,state):
        from collections import OrderedDict
        self.op=op;self.items=OrderedDict();self.bytes=0;self.limit=64*1024**2
        self.files=OrderedDict();self.indices={};self.manifest=None;self.readSeconds=0.;self.bytesRead=0
        identity=compact_identity(op,state)
        if identity:
            key,self.folder=identity;path=self.folder/'manifest.json'
            if path.exists():
                self.manifest=json.loads(path.read_text())
                if self.manifest.get('key')!=key or self.manifest.get('contract')!=COMPACT_CONTRACT or self.manifest.get('pageRays')!=COMPACT_PAGE_RAYS:
                    raise ValueError('Invalid compact patient cache identity')
    def remember(self,key,value):
        value.flags.writeable=False
        if value.nbytes<=self.limit:
            while self.items and self.bytes+value.nbytes>self.limit:
                _,old=self.items.popitem(last=False);self.bytes-=old.nbytes
            self.items[key]=value;self.bytes+=value.nbytes
        return value
    def pairs(self,chunk):
        from miphys_directional_compact_v142 import pair_keys
        spec=chunk['factorized'];key=('pairs',chunk['folder'],spec['pairOffset'],spec['pairBytes'],spec['pairCount'],spec['pairSha256'])
        if key in self.items:self.items.move_to_end(key);return self.items[key]
        return self.remember(key,pair_keys(self.op.root,chunk))
    def factors(self,incident,ordinals):
        shard=incident%self.manifest['shards']
        if shard not in self.indices:
            raw=(self.folder/('shard-%02d.json'%shard)).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=self.manifest['files'][shard]['sha256']:raise ValueError('Patient factor index checksum mismatch')
            self.indices[shard]=json.loads(raw)
        info=self.indices[shard]['incidents'].get(str(incident))
        if info is None or np.any(ordinals<0) or np.any(ordinals>=info['rays']):raise ValueError('Patient factor ray alignment mismatch')
        output=np.empty(len(ordinals));pages=ordinals//COMPACT_PAGE_RAYS
        for page in np.unique(pages):
            key=('factors',incident,int(page))
            if key in self.items:self.items.move_to_end(key);values=self.items[key]
            else:
                t=time.perf_counter();offset,count,sha=info['pages'][int(page)]
                if not 0<=offset or count<=0 or offset+count*8>self.manifest['files'][shard]['bytes']:raise ValueError('Patient factor page bounds')
                if shard not in self.files:
                    if len(self.files)>=4:_,old=self.files.popitem(last=False);old.close()
                    stream=(self.folder/('shard-%02d.bin'%shard)).open('rb',buffering=0)
                    if os.fstat(stream.fileno()).st_size!=self.manifest['files'][shard]['bytes']:stream.close();raise ValueError('Patient factor data size mismatch')
                    self.files[shard]=stream
                self.files.move_to_end(shard);stream=self.files[shard];stream.seek(offset);raw=stream.read(count*8)
                if len(raw)!=count*8 or hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('Patient factor page checksum mismatch')
                values=np.frombuffer(raw,dtype='<f8')
                if not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):raise ValueError('Invalid cached transmission')
                values=self.remember(key,values);self.bytesRead+=len(raw);self.readSeconds+=time.perf_counter()-t
            mask=pages==page;output[mask]=values[ordinals[mask]%COMPACT_PAGE_RAYS]
        return output
    def close(self):
        for stream in self.files.values():stream.close()
        self.files.clear()
    def __del__(self):self.close()


def compact_runtime_cache(op,state):
    if not hasattr(op,'_compact_runtime161'):op._compact_runtime161=CompactRuntime(op,state)
    return op._compact_runtime161


if __name__=='__main__':
    if native_runtime.launch_check(): raise SystemExit(0)
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compact-rank',type=Path,required=True)
    compact_rank(parser.parse_args().compact_rank)
