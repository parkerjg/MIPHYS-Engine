"""Step 2: frozen scanner response R for the v2 factorization y=R(Gx).

R[m,p] = sum_s w[s] P(mA|pA,s) P(mB|pB,s), canonical unordered m.
Entry subcells and correlated endpoint directions are retained in each sample.
This is NOT the earlier voxel-dependent sum_s R_s G_s. Step 3 is separate.
"""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from miphys_projector_v2 import angular_samples, digest, endpoint_nodes, save_json

CONTRACT='miphys-pair-response-v285'
ALGORITHM='paired-16-area-quadrature-f64-v285'
FILES={'indptr.bin':'<u8','measured_pair_keys.bin':'<u8','probability.bin':'<f8','accepted.bin':'<f8','same_face_loss.bin':'<f8'}
SOURCES=('miphys_response_v285.py','miphys_pair_response_v285.cpp','miphys_projector_v2.py',
         'miphys_native_runtime_v212.py','miphys_directional_detector_v111.py','miphys_directional_native_v146.py','miphys_directional_native_v146.cpp','miphys_siddon_part1.py')

def load_inputs(request, *, pair_plan=False):
    from miphys_siddon_part1 import scanner
    cache=Path(request['cache']).resolve();manifest=json.loads((cache/'manifest.json').read_text())
    if digest(cache/'manifest.json')!=request['geometryManifestSha256']:raise ValueError('Selected geometry manifest changed')
    angular=manifest.get('angularDistribution',{})
    if pair_plan:
        # Only the job-local compact builder can opt into a matrix-free pair plan.
        # This is a different verification contract from a stored V2 projector.
        if (manifest.get('contract')!='miphys-otf-pair-plan-v1' or manifest.get('status')!='complete'
            or manifest.get('pairVerification',{}).get('passed') is not True
            or manifest.get('entries')!=0 or not manifest.get('pairs')
            or sum(ch['pairs'] for ch in manifest['chunks'])!=manifest['pairs']):
            raise ValueError('Expected a verified on-the-fly detector pair plan')
    else:
        if manifest.get('contract')!='miphys-merged-angular-projector-v2' or manifest.get('status')!='complete':raise ValueError('A completed step-1 v2 projector is required')
        check=manifest.get('step1Verification',{})
        if check.get('passed') is not True or check.get('complete') is not True:raise ValueError('Step 1 must pass before response preparation')
        if check.get('file')!='step1-verification.json' or digest(cache/check['file'])!=check.get('sha256'):raise ValueError('Step 1 payload checksum mismatch')
        report=json.loads((cache/check['file']).read_text())
        if not report.get('passed') or not report.get('complete') or report.get('cacheKey')!=manifest['key']:raise ValueError('Step 1 report identity mismatch')
    if angular.get('file')!='angular-distribution-v2.npz' or digest(cache/angular['file'])!=angular.get('sha256'):raise ValueError('Angular payload checksum mismatch')
    model=request['empiricalDetectorModel'];payload=model['payload']
    if hashlib.sha256(payload.encode()).hexdigest()!=model['sha256']:raise ValueError('Frozen #12 model checksum mismatch')
    model=json.loads(payload)
    if model.get('mode')!='directional-v111' or model.get('referenceSurface')!='entrance' or model.get('illuminationOrigin')!='entrance-v111':raise ValueError('Choose a directional entrance-origin #12 response')
    # Parse the SAME scanner geometry used to construct the saved projector.
    scene=Path(request['geometryScene']);geometry=scanner(scene)
    identity=json.loads((cache/'identity.json').read_text())
    serialized={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in geometry.items()}
    sha=hashlib.sha256(json.dumps(serialized,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if identity.get('scannerSha256')!=sha or identity.get('key')!=manifest['key']:raise ValueError('Scanner geometry does not match projector')
    # The response may have different JSON presentation, but physical IDs/coordinates must match.
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w',suffix='.json') as f:
        json.dump({'scanner':{'geometry':model['geometry']}},f);f.flush();response_geometry=scanner(f.name)
    for name in ('ids','centers','blocks','crystalSizeMm','boreNormals'):
        if not np.array_equal(geometry[name],response_geometry[name]):raise ValueError('Response/projector physical geometry mismatch: '+name)
    with np.load(cache/angular['file'],allow_pickle=False) as z:
        nodes=z['nodes_mm'].copy();normals=z['outward_normals'].copy();weights=z['quadrature_weights'].copy()
    if nodes.dtype!=np.dtype('<f8') or weights.dtype!=np.dtype('<f8') or not np.array_equal(weights,np.full(16,1/16)):raise ValueError('Unsupported angular quadrature')
    if not np.array_equal(normals,geometry['boreNormals'][geometry['blocks']]) or not np.array_equal(nodes,endpoint_nodes(geometry['centers'],normals,geometry['crystalSizeMm'])):raise ValueError('Angular endpoints differ from scanner')
    fingerprint=dict(contract=CONTRACT,algorithm=ALGORITHM,geometryManifestSha256=request['geometryManifestSha256'],
        angularSha256=angular['sha256'],modelSha256=request['empiricalDetectorModel']['sha256'],
        sources={name:digest(Path(__file__).with_name(name)) for name in SOURCES})
    key=hashlib.sha256(json.dumps(fingerprint,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(cache=cache,manifest=manifest,model=model,geometry=geometry,nodes=nodes,normals=normals,weights=weights,identity=fingerprint,key=key)

class ResponseBuilder:
    def __init__(self,inputs,native_cache):
        from miphys_directional_native_v146 import FastTable
        from miphys_native_runtime_v212 import prepare_spec
        self.inputs=inputs;self.table=FastTable(inputs['model'],inputs['geometry'],prepare_spec(native_cache,'response'))
        self.lib=C.CDLL(prepare_spec(native_cache,'pair-response285'));self.fn=self.lib.fold285
        self.fn.argtypes=[C.c_int,C.c_int,C.c_uint64,C.c_uint64]+[C.c_void_p]*14+[C.c_int];self.fn.restype=C.c_int
        self.blocks=np.ascontiguousarray(inputs['geometry']['blocks'],dtype='<i8')
        size=np.asarray(inputs['geometry']['crystalSizeMm'][:2])
        self.entry=np.array([(t,z) for t in (-1,1) for z in (-1,1)])*size/(2*np.sqrt(3))
        self.capacity=1_000_000 # bounded native/output workspace; adapt batch if necessary
    def fold(self,pairs):
        pairs=np.asarray(pairs,dtype='<u4').reshape(-1,2);n=len(pairs);i=self.inputs
        a,b,_=angular_samples(i['nodes'],i['normals'],pairs)
        ea=np.tile(np.repeat(self.entry,4,axis=0),(n,1));eb=np.tile(self.entry,(n*4,1))
        left=self.table.many(np.repeat(pairs[:,0],16),a.reshape(-1,3),ea)
        right=self.table.many(np.repeat(pairs[:,1],16),b.reshape(-1,3),eb)
        ptr=np.empty(n+1,dtype='<u8');keys=np.empty(self.capacity,dtype='<u8');prob=np.empty(self.capacity,dtype='<f8')
        accepted=np.zeros(n,dtype='<f8');sameface=np.zeros(n,dtype='<f8');error=C.create_string_buffer(1024)
        arrays=(*left,*right,i['weights'],self.blocks,ptr,keys,prob,accepted,sameface)
        rc=self.fn(n,16,len(self.blocks),self.capacity,*[v.ctypes.data for v in arrays],error,len(error))
        if rc==2:raise BufferError('One response batch exceeds bounded workspace')
        if rc:raise ValueError(error.value.decode())
        return dict(zip(FILES,(ptr,keys[:ptr[-1]].copy(),prob[:ptr[-1]].copy(),accepted,sameface)))
    def batches(self,pairs):
        # 2 endpoint tables, each with up to 1024 outcomes/sample; bound input arrays too.
        size=max(1,min(64,32*2**20//max(1,self.table.maximum*16*24)))
        first=0
        while first<len(pairs):
            count=min(size,len(pairs)-first)
            try:data=self.fold(pairs[first:first+count])
            except BufferError:
                if count==1:raise MemoryError('A single pair exceeds the bounded response workspace; no probability tails were dropped')
                size=max(1,count//2);continue
            yield first,data;first+=count


def validate_chunk(folder,receipt,detectors,hashes=True):
    folder=Path(folder);n=int(receipt['inputPairs']);nnz=int(receipt['entries'])
    arrays={}
    for name,dt in FILES.items():
        count=n+1 if name=='indptr.bin' else n if name in ('accepted.bin','same_face_loss.bin') else nnz
        path=folder/name
        if path.stat().st_size!=count*8 or (hashes and digest(path)!=receipt['files'][name]['sha256']):raise ValueError('Response payload checksum/size mismatch: '+name)
        arrays[name]=np.memmap(path,mode='r',dtype=dt) if count else np.empty(0,dtype=dt)
    ptr=arrays['indptr.bin'];prob=arrays['probability.bin'];keys=arrays['measured_pair_keys.bin']
    if ptr[0]!=0 or ptr[-1]!=nnz or np.any(ptr[1:]<ptr[:-1]):raise ValueError('Invalid response CSR offsets')
    sums=np.zeros(n,dtype='<f8')
    for off in range(0,nnz,262144):
        end=min(nnz,off+262144);k=np.asarray(keys[off:end]);p=np.asarray(prob[off:end]);lo=k//detectors;hi=k%detectors
        if np.any(lo>=hi) or np.any(hi>=detectors):raise ValueError('Invalid measured-pair keys')
        if not np.isfinite(p).all() or np.any(p<=0):raise ValueError('Invalid response coefficients')
        rows=np.searchsorted(ptr,np.arange(off,end,dtype='<u8'),side='right')-1
        start=int(rows[0]);stop=int(rows[-1])+1
        sums[start:stop]+=np.bincount(rows-start,weights=p,minlength=stop-start)
        if len(k)>1 and np.any((k[1:]<=k[:-1])&(rows[1:]==rows[:-1])):raise ValueError('Duplicate or unordered response destinations')
        if off and ptr[rows[0]]<off and keys[off]<=keys[off-1]:raise ValueError('Duplicate or unordered response destinations')
    for first in range(0,n,262144):
        stop=min(n,first+262144);acc=arrays['accepted.bin'][first:stop];loss=arrays['same_face_loss.bin'][first:stop]
        if not np.isfinite(acc).all() or not np.isfinite(loss).all() or np.any(acc<0) or np.any(loss<0) or np.any(acc>1+1e-10) or not np.allclose(sums[first:stop]+loss,acc,rtol=2e-12,atol=2e-13):raise ValueError('Response mass accounting failed')
    return True


def build_chunk(builder,out,index):
    import fcntl
    i=builder.inputs;ch=i['manifest']['chunks'][index];root=Path(out);folder=root/'chunks'/f'{index:06d}';folder.parent.mkdir(parents=True,exist_ok=True)
    with (folder.parent/f'{index:06d}.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=i['cache']/ch['folder']/'pairs.bin'
        if source.stat().st_size!=ch['pairs']*8 or digest(source)!=ch['files']['pairs.bin']['sha256']:raise ValueError('Incident-pair checksum mismatch')
        pair_sha=ch['files']['pairs.bin']['sha256']
        if (folder/'receipt.json').exists():
            receipt=json.loads((folder/'receipt.json').read_text())
            if receipt.get('key')!=i['key'] or receipt.get('sourcePairsSha256')!=pair_sha:raise ValueError('Response resume identity mismatch')
            validate_chunk(folder,receipt,len(builder.blocks));return dict(receipt,reused=True)
        tmp=folder.with_name(folder.name+'.partial');shutil.rmtree(tmp,ignore_errors=True);tmp.mkdir()
        pairs=np.memmap(source,dtype='<u4',mode='r',shape=(ch['pairs'],2)) if ch['pairs'] else np.empty((0,2),dtype='<u4')
        handles={name:(tmp/name).open('wb') for name in FILES};nnz=0;accepted_sum=loss_sum=0.;minimum=1.;maximum=0.
        try:
            np.array([0],dtype='<u8').tofile(handles['indptr.bin'])
            for first,data in builder.batches(pairs):
                (data['indptr.bin'][1:]+nnz).tofile(handles['indptr.bin']);nnz+=len(data['probability.bin'])
                for name in FILES:
                    if name!='indptr.bin':data[name].tofile(handles[name])
                acc=data['accepted.bin'];loss=data['same_face_loss.bin'];survival=acc-loss
                accepted_sum+=float(acc.sum());loss_sum+=float(loss.sum());minimum=min(minimum,float(survival.min()));maximum=max(maximum,float(survival.max()))
            for handle in handles.values():handle.flush();os.fsync(handle.fileno())
        finally:
            for handle in handles.values():handle.close()
        receipt=dict(contract=CONTRACT,key=i['key'],chunk=index,sourceFolder=ch['folder'],sourcePairsSha256=pair_sha,
            inputPairs=ch['pairs'],entries=nnz,acceptedSum=accepted_sum,sameFaceLossSum=loss_sum,
            minRetainedProbability=minimum if len(pairs) else 0.,maxRetainedProbability=maximum,
            files={name:dict(bytes=(tmp/name).stat().st_size,sha256=digest(tmp/name)) for name in FILES})
        validate_chunk(tmp,receipt,len(builder.blocks));save_json(tmp/'receipt.json',receipt)
        if folder.exists():raise ValueError('Uncommitted response directory exists')
        os.replace(tmp,folder);return dict(receipt,reused=False)


def finish(inputs,out,receipts):
    out=Path(out);expected=inputs['manifest']['chunks'];receipts=sorted(receipts,key=lambda x:x['chunk'])
    if [r['chunk'] for r in receipts]!=list(range(len(expected))):raise ValueError('Response preparation is incomplete')
    if any(r['key']!=inputs['key'] or r['inputPairs']!=expected[k]['pairs'] or r['sourcePairsSha256']!=expected[k]['files']['pairs.bin']['sha256'] for k,r in enumerate(receipts)):raise ValueError('Response chunk identity mismatch')
    n=sum(r['inputPairs'] for r in receipts);nnz=sum(r['entries'] for r in receipts)
    summary=dict(contract=CONTRACT,key=inputs['key'],passed=True,complete=True,inputPairs=n,entries=nnz,chunks=len(receipts),
        payloadBytes=sum(f['bytes'] for r in receipts for f in r['files'].values()),
        meanRetainedProbability=sum(r['acceptedSum']-r['sameFaceLossSum'] for r in receipts)/n if n else 0.,
        meanSameFaceLoss=sum(r['sameFaceLossSum'] for r in receipts)/n if n else 0.,
        meanDetectionLoss=1-sum(r['acceptedSum'] for r in receipts)/n if n else 0.,
        reusedChunks=sum(bool(r.get('reused')) for r in receipts),identity=inputs['identity'],
        formula='R[m,p] = sum_s w_s P(mA|pA,s) P(mB|pB,s)',coefficientDtype='float64-le',
        sourceRows='Original geometry chunk order and pairs.bin order',destinationKey='min(detA,detB)*detectorCount + max(detA,detB)',
        detectorCount=len(inputs['geometry']['ids']),sameFaceRejected=True,additionalDestinationAcceptanceCuts=False,
        geometryRebuilt=False,storedSubrayVoxelData=False,renormalized=False,simulationConnected=False,
        approximation='Factorized post-projection response R(Gx); not the original voxel-dependent sum_s R_s G_s',
        validation='All response chunks: hashes, CSR ordering, finite FP64 coefficients, probability mass; scalar reference comparison is covered by release tests, not every production row',completedAt=time.time())
    save_json(out/'verification.json',summary)
    manifest=dict(contract=CONTRACT,status='complete',key=inputs['key'],identity=inputs['identity'],detectorCount=summary['detectorCount'],
        geometryRoot=str(inputs['cache']),geometryKey=inputs['manifest']['key'],chunks=[{k:v for k,v in r.items() if k!='reused'} for r in receipts],
        verification=dict(file='verification.json',sha256=digest(out/'verification.json')))
    save_json(out/'manifest.json',manifest);return summary


def apply_chunk(folder,receipt,values,measured_keys,transpose=False):
    """Reference R / R.T interface for step 3; caller owns global measured-row routing.
    Signed values are supported for adjoint tests. No image/voxel multiplication.
    """
    folder=Path(folder);ptr=np.fromfile(folder/'indptr.bin','<u8');keys=np.fromfile(folder/'measured_pair_keys.bin','<u8');prob=np.fromfile(folder/'probability.bin','<f8')
    measured_keys=np.asarray(measured_keys,dtype='<u8');values=np.asarray(values,dtype='<f8')
    if measured_keys.ndim!=1 or np.any(measured_keys[1:]<=measured_keys[:-1]):raise ValueError('Measured keys must be unique and sorted')
    where=np.searchsorted(measured_keys,keys)
    if np.any(where>=len(measured_keys)) or not np.array_equal(measured_keys[where],keys):raise ValueError('Measured routing omits response destinations')
    rows=np.repeat(np.arange(receipt['inputPairs']),np.diff(ptr).astype(int))
    expected=len(measured_keys) if transpose else receipt['inputPairs']
    if values.shape!=(expected,) or not np.isfinite(values).all():raise ValueError('Response vector shape/value mismatch')
    return np.bincount(rows if transpose else where,weights=prob*values[where if transpose else rows],minlength=receipt['inputPairs'] if transpose else len(measured_keys))
