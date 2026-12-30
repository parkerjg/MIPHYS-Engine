"""Project into INCIDENT pairs, then apply the saved scanner response.

V290 never multiplies #12 probabilities into voxel coefficients. U is independent
of #12, including its cache key and chunk structure. Forward: R(Ux). Adjoint:
U.T(R.T y). Source operators and measured readout/background processing stay in
their existing pipeline. R is the saved pair-averaged Step 2 model, not a
voxel-dependent conditional-response model.
"""
import copy,ctypes as C,fcntl,hashlib,json,shutil,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from miphys_cached_projector import CachedProjector
from miphys_projector_v2 import digest,save_json,angular_samples
from miphys_merged_response_v286 import mapped,validate_request,sorted_keys
from miphys_response_v285 import ResponseBuilder,validate_chunk
from miphys_source_effects_v287 import source

CONTRACT='miphys-post-projection-response-v290'
BLOCK=65536
FILES=('pairs.bin','keys.bin','indptr.bin','destination.bin','probability.bin','reverse.bin','endpoint.bin','channel.bin')

def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
def metadata(folder,names):return {n:dict(bytes=(folder/n).stat().st_size,sha256=digest(folder/n)) for n in names}
def verify(folder,files,full):
    for n,m in files.items():
        p=folder/n
        if p.stat().st_size!=m['bytes'] or (full and digest(p)!=m['sha256']):raise ValueError('Post-response checksum/size mismatch: '+n)

class OrientedBuilder(ResponseBuilder):
    """Same Step 2 quadrature, with endpoint-swap information retained."""
    def __init__(self,inputs,cache):
        super().__init__(inputs,cache)
        from miphys_native_runtime_v212 import prepare,FLAGS
        self.lib=C.CDLL(prepare(Path(cache)/'oriented-response-v290',Path(__file__).with_name('miphys_pair_response_v290.cpp'),FLAGS,['fold290']))
        self.fn=self.lib.fold290;self.fn.argtypes=[C.c_int,C.c_int,C.c_uint64,C.c_uint64]+[C.c_void_p]*14+[C.c_int];self.fn.restype=C.c_int
    def rows(self,pairs):
        for first,data in self.batches(pairs):
            ptr=data['indptr.bin'];key=data['measured_pair_keys.bin'];prob=data['probability.bin']
            for row in range(len(ptr)-1):
                k=key[ptr[row]:ptr[row+1]];p=prob[ptr[row]:ptr[row+1]];dest=k//2
                start=np.r_[0,np.flatnonzero(dest[1:]!=dest[:-1])+1] if len(k) else np.empty(0,dtype=int)
                yield first+row,dest[start],np.add.reduceat(p,start) if len(k) else p,np.add.reduceat(p*(k%2),start) if len(k) else p

class SavedRows:
    """Read Step 2 rows; add timing orientation without changing the saved model.

    Full-angular transport may reach incident pairs absent from the collinear
    geometry. Those response-only rows use the SAME saved angular endpoint
    distribution. They never trace rays or access voxel coefficients.
    """
    def __init__(self,request,gm):
        from check_pair_response_v285 import check
        self.d=request['mergedProjectorV286'];self.job=Path(self.d['responseRoot']);check(self.job)
        self.rm=json.loads((self.job/'response/manifest.json').read_text());self.gm=gm;self.base=Path(request['cache']);self.request=request
        if digest(self.job/'response/manifest.json')!=self.d['responseManifestSha256'] or self.rm['key']!=self.d['responseKey'] or self.rm['identity']['geometryManifestSha256']!=self.d['geometryManifestSha256'] or self.rm['identity']['modelSha256']!=self.d['modelSha256'] or len(self.rm['chunks'])!=len(gm['chunks']):raise ValueError('Saved #12 response differs from selected projector/model')
        self.ends=np.array([c['end'] for c in gm['chunks']]);self.builder=None
        self.side=self.job/'post-response-v290'/fingerprint(dict(response=self.d['responseManifestSha256'],source=digest(__file__),native=digest(Path(__file__).with_name('miphys_pair_response_v290.cpp'))))
        self.side.mkdir(parents=True,exist_ok=True);self.loaded=None
    def oriented(self):
        if self.builder is None:
            from miphys_response_v285 import load_inputs
            q=json.loads((self.job/'request.json').read_text())
            inputs=load_inputs(q);self.builder=OrientedBuilder(inputs,self.side/'native')
        return self.builder
    def chunk(self,index,timed):
        if self.loaded is not None and self.loaded[0]==(index,timed):return self.loaded[1]
        g=self.gm['chunks'][index];r=self.rm['chunks'][index];folder=self.job/'response/chunks'/f'{index:06d}'
        if r['sourceFolder']!=g['folder'] or r['sourcePairsSha256']!=g['files']['pairs.bin']['sha256'] or r['inputPairs']!=g['pairs']:raise ValueError('Saved response incident row mismatch')
        validate_chunk(folder,r,self.gm['detectorCount'],hashes=True)
        path=self.base/g['folder']/'pairs.bin'
        if digest(path)!=g['files']['pairs.bin']['sha256']:raise ValueError('Incident pair checksum mismatch')
        pair=mapped(path,'<u4').reshape(-1,2);keys=pair[:,0].astype('<u8')*self.gm['detectorCount']+pair[:,1]
        ptr=mapped(folder/'indptr.bin','<u8');dest=mapped(folder/'measured_pair_keys.bin','<u8');prob=mapped(folder/'probability.bin','<f8');rev=None
        if timed:
            target=self.side/f'{index:06d}';target.mkdir(exist_ok=True)
            with (target/'build.lock').open('a+b') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if (target/'complete.json').exists():verify(target,json.loads((target/'complete.json').read_text()),True)
                else:
                    with (target/'reverse.partial').open('wb') as out:
                        for row,k,p,reverse in self.oriented().rows(pair):
                            a,b=int(ptr[row]),int(ptr[row+1]);saved=np.asarray(prob[a:b])
                            if not np.array_equal(k,dest[a:b]) or not np.allclose(p,saved,rtol=5e-12,atol=2e-14):raise ValueError('Timing response differs from saved Step 2 marginal')
                            # Preserve the exact saved marginal; orientation is a split of it.
                            split=np.divide(reverse,p,out=np.zeros_like(p),where=p>0)*saved
                            split.astype('<f8').tofile(out)
                    (target/'reverse.partial').replace(target/'reverse.bin');save_json(target/'complete.json',metadata(target,['reverse.bin']))
            rev=mapped(target/'reverse.bin','<f8')
        self.loaded=((index,timed),(keys,ptr,dest,prob,rev));return self.loaded[1]
    def rows(self,pairs,timed):
        n=self.gm['detectorCount'];which=np.searchsorted(self.ends,pairs[:,0],side='right')
        for index in np.unique(which):
            at=np.flatnonzero(which==index);keys=pairs[at,0].astype('<u8')*n+pairs[at,1]
            if index>=len(self.ends):raise ValueError('Incident detector outside saved geometry')
            kk,ptr,dest,prob,rev=self.chunk(int(index),timed);loc=np.searchsorted(kk,keys)
            found=loc<len(kk)
            if len(kk):found&=kk[np.minimum(loc,len(kk)-1)]==keys
            for pos,row,ok in zip(at,loc,found):
                if ok:
                    a,b=int(ptr[row]),int(ptr[row+1]);yield int(pos),dest[a:b],prob[a:b],np.zeros(b-a) if rev is None else rev[a:b]
                else:
                    for _,keys,prob,reverse in self.oriented().rows(pairs[pos:pos+1]):yield int(pos),keys,prob,reverse



def detector_state(request,base):
    """Freeze detector-only factors separately from the incident projector."""
    from miphys_detector_effects_v289 import preparation,initialize
    from miphys_siddon_part1 import scanner
    import tempfile
    parent=source(request);op=SimpleNamespace(root=base);use=bool((request.get('acquisitionPhysics') if request['kind']=='acquisition' else request.get('corrections',{})).get('empiricalDetector'))
    model=json.loads(parent['empiricalDetectorModel']['payload']) if parent.get('empiricalDetectorModel') else None
    identity,compact=preparation(request,base,use,model)
    with tempfile.NamedTemporaryFile(mode='w',suffix='.json') as f:
        json.dump(dict(scanner=parent['experiment']['scanner']),f);f.flush();geometry=scanner(f.name)
    with np.load(base/'detectors.npz',allow_pickle=False) as z:
        if list(map(str,z['ids']))!=geometry['ids'] or not np.array_equal(z['centers_mm'],geometry['centers']):raise ValueError('Detector model scanner differs from saved projector')
    angular=json.loads((base/'manifest.json').read_text())['angularDistribution']
    if angular.get('file')!='angular-distribution-v2.npz' or digest(base/angular['file'])!=angular['sha256']:raise ValueError('Saved angular distribution checksum mismatch')
    with np.load(base/'angular-distribution-v2.npz',allow_pickle=False) as z:nodes=z['nodes_mm'].copy();normals=z['outward_normals'].copy()
    state=dict(detectorRequestV289=compact,base=str(base),scanner=geometry,use=use,model=model,channelWeights=None)
    initialize(state)
    return identity,state,nodes,normals


def prepare(request,core):
    d,use=validate_request(request);base=Path(request['cache']);gm=json.loads((base/'manifest.json').read_text())
    if gm.get('contract')!='miphys-merged-angular-projector-v2' or gm.get('status')!='complete' or gm.get('step1Verification',{}).get('passed') is not True:raise ValueError('Verified complete v2 geometry required')
    detector,state,nodes,normals=detector_state(request,base)
    timed=bool(getattr(core,'transport_v288',False) and core.manifest['transportV288']['identity']['tof'])
    identity=dict(contract=CONTRACT,incidentManifestSha256=digest(core.root/'manifest.json'),descriptor=d,selectedResponse=use,detector=detector,timing=timed,implementation={n:digest(Path(__file__).with_name(n)) for n in ('miphys_post_response_v290.py','miphys_pair_response_v290.cpp','miphys_merged_response_v286.py','miphys_response_v285.py')})
    root=base/'post-projection-v290'/fingerprint(identity);root.mkdir(parents=True,exist_ok=True)
    with (root/'build.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);target=root/'manifest.json'
        if target.exists():
            m=json.loads(target.read_text())
            if m['postResponseV290']['identity']!=identity:raise ValueError('Post-response identity mismatch')
            for ch in m['chunks']:verify(root/ch['folder'],ch['files'],request.get('_verifyFullV286',False))
            if request.get('_verifyFullV286') and d.get('responseRoot'):
                saved=SavedRows(request,gm)
                for i in range(len(gm['chunks'])):saved.chunk(i,timed)
            return root
        saved=SavedRows(request,gm) if d.get('responseRoot') else None
        chunks=[];n=gm['detectorCount']
        for index,g in enumerate(core.chunks):
            folder=root/'chunks'/f'{index:06d}';shutil.rmtree(folder,ignore_errors=True);folder.mkdir(parents=True)
            pair=mapped(core.root/g['folder']/'pairs.bin','<u4').reshape(-1,2);count=len(pair);nominal=pair[:,0].astype('<u8')*n+pair[:,1]
            # Only detector-pair records are written; never voxel or ray records.
            # Iterate in incident order even when saved geometry partitions differ.
            endpoint=np.ones(count,dtype='<f8')
            if state.get('endpointV289'):
                for first in range(0,count,1024):
                    p=pair[first:first+1024];a,b,w=angular_samples(nodes,normals,p)
                    endpoint[first:first+len(p)]=np.sum(w*state['endpointV289'](p[:,0,None],a)*state['endpointV289'](p[:,1,None],b),axis=1)
            endpoint.tofile(folder/'endpoint.bin')
            channel=state['channelWeights'];(np.ones(n) if channel is None else channel).astype('<f8').tofile(folder/'channel.bin')
            handles={name:(folder/name).open('wb') for name in ('indptr.bin','destination.bin','probability.bin','reverse.bin')}
            try:
                total=0;np.array([0],dtype='<u8').tofile(handles['indptr.bin'])
                rows=saved.rows(pair,timed) if saved else ((k,np.array([nominal[k]],dtype='<u8'),np.ones(1),np.zeros(1)) for k in range(count))
                seen=0
                for row,keys,prob,rev in rows:
                    if row!=seen:raise ValueError('Incomplete post-response rows')
                    seen+=1
                    keys.astype('<u8').tofile(handles['destination.bin']);prob.astype('<f8').tofile(handles['probability.bin']);rev.astype('<f8').tofile(handles['reverse.bin']);total+=len(keys);np.array([total],dtype='<u8').tofile(handles['indptr.bin'])
                if seen!=count:raise ValueError('Incomplete post-response rows')
            finally:
                for handle in handles.values():handle.close()
            keys=sorted_keys(folder,[nominal,mapped(folder/'destination.bin','<u8')],block=BLOCK)
            with (folder/'pairs.bin').open('wb') as out:
                for first in range(0,len(keys),BLOCK):
                    k=keys[first:first+BLOCK];np.column_stack((k//n,k%n)).astype('<u4').tofile(out)
            chunks.append(dict(folder=str(folder.relative_to(root)),incidentIndex=index,pairs=len(keys),incidentPairs=count,responseEntries=total,entries=0,files=metadata(folder,FILES)))
        shutil.copyfile(base/'detectors.npz',root/'detectors.npz')
        m=copy.deepcopy(core.manifest);m.update(chunks=chunks,key=fingerprint(identity),pairs=sum(ch['pairs'] for ch in chunks),entries=0)
        m['postResponseV290']=dict(identity=identity,incidentRoot=str(core.root),incidentEntries=core.manifest['entries'],incidentPairs=core.manifest['pairs'],empiricalDetectorInProjection=False,responseAfterProjection=True,formula='H = R U; H.T = U.T R.T',timing='Incident path timing, reversed on measured endpoint exchange; no detector transit delay',approximation='Saved pair-averaged angular response after incident projection; not per-voxel conditional detector interpolation')
        m['directionalDetectorOperator']=dict(contract=CONTRACT,storage='post-projection-pair-response',timing=timed)
        save_json(target,m)
    return root

class PostResponseProjector(CachedProjector):
    def __init__(self,request,selection=None):
        if request.get('sourceEffectsVersion')!=290:raise ValueError('Post-projection response requires frozen version 290')
        validate_request(request)
        from miphys_transport_v288 import selected,Transport
        self.core=Transport(request,selection) if selected(request) else CachedProjector(request['cache'],**(selection or request['selection']),response='geometric-density-v1',allow_merged_v2=True)
        self.__dict__.update({k:v for k,v in self.core.__dict__.items() if k not in ('root','manifest','chunks','factorized','transport_v288','corrected','detector_effects_v289')})
        self.root=prepare(request,self.core);self.manifest=json.loads((self.root/'manifest.json').read_text());self.chunks=self.manifest['chunks']
        self.corrected=self.manifest['postResponseV290']['identity']['selectedResponse'];self.post_response_v290=True;self.factorized=True;self.merged_v286=True;self.detector_effects_v289=True
        self.metrics=dict(projectionSeconds=0.,responseSeconds=0.,projectionCalls=0,responseCalls=0,backprojectionSeconds=0.,responseTransposeSeconds=0.)
    def blocks(self,chunk):raise ValueError('Post-projection detector response does not expand voxel coefficients')
    def transform(self,values,chunk,transpose=False):
        ch=self.chunks[chunk['incidentIndex']];folder=self.root/ch['folder'];keys=mapped(folder/'keys.bin','<u8');n=ch['incidentPairs'];selected=chunk.get('_selectedRows')
        values=np.asarray(values,dtype=float);expected=int(chunk['pairs']) if transpose else n
        if values.ndim not in (1,2) or len(values)!=expected or not np.isfinite(values).all():raise ValueError('Invalid post-response vector')
        tail=values.shape[1:];timed=bool(tail)
        if transpose and selected is not None:
            full=np.zeros((len(keys),)+tail);full[selected]=values;values=full
        out=np.zeros((n if transpose else len(keys),)+tail);endpoint=mapped(folder/'endpoint.bin','<f8');channel=mapped(folder/'channel.bin','<f8');detectors=self.manifest['detectorCount']
        if self.corrected:
            ptr=mapped(folder/'indptr.bin','<u8');dest=mapped(folder/'destination.bin','<u8');prob=mapped(folder/'probability.bin','<f8');rev=mapped(folder/'reverse.bin','<f8')
            step=max(1,BLOCK//max(1,values.shape[-1] if timed else 1))
            for first in range(0,len(dest),step):
                stop=min(first+step,len(dest));rows=np.searchsorted(ptr,np.arange(first,stop,dtype='<u8'),side='right')-1;k=dest[first:stop];where=np.searchsorted(keys,k)
                if np.any(where>=len(keys)) or not np.array_equal(keys[where],k):raise ValueError('Missing measured response destination')
                w=prob[first:stop]*channel[k//detectors]*channel[k%detectors]*endpoint[rows]
                vv=values[where if transpose else rows]
                if timed:
                    wr=rev[first:stop]*channel[k//detectors]*channel[k%detectors]*endpoint[rows]
                    weighted=(w-wr)[:,None]*vv+wr[:,None]*vv[:,::-1]
                else:weighted=w*vv
                np.add.at(out,rows if transpose else where,weighted)
        else:
            g=self.core.chunks[chunk['incidentIndex']];pair=mapped(self.core.root/g['folder']/'pairs.bin','<u4').reshape(-1,2);where=np.searchsorted(keys,pair[:,0].astype('<u8')*detectors+pair[:,1]);w=endpoint[:,None] if timed else endpoint
            if transpose:out[:]=values[where]*w
            else:np.add.at(out,where,values*w)
        return out[selected] if not transpose and selected is not None else out
    def project(self,chunk,image=None,values=None,out=None,timing=None):
        if (image is None)==(values is None):raise ValueError('Choose post-response forward or transpose')
        self.core.block=self.block;g=self.core.chunks[chunk['incidentIndex']]
        if timing is not None:
            frozen=self.core.timing_model if getattr(self.core,'saved_timing_v311',False) else self.core.manifest.get('transportV288',{}).get('identity',{}).get('tof')
            if timing!=frozen:raise ValueError('TOF differs from frozen incident projector')
        if image is not None:
            begin=time.perf_counter();incident=self.core.project(g,image=image,timing=timing) if timing else self.core.forward_chunk(image,g)
            middle=time.perf_counter();result=self.transform(incident,chunk);end=time.perf_counter()
            self.metrics['projectionSeconds']+=middle-begin;self.metrics['responseSeconds']+=end-middle;self.metrics['projectionCalls']+=1;self.metrics['responseCalls']+=int(self.corrected)
            return result
        begin=time.perf_counter();incident=self.transform(values,chunk,True);middle=time.perf_counter()
        result=self.core.project(g,values=incident,out=out,timing=timing) if timing else self.core.back_chunk(incident,g,out)
        self.metrics['responseTransposeSeconds']+=middle-begin;self.metrics['backprojectionSeconds']+=time.perf_counter()-middle
        return result
    def forward_chunk(self,image,chunk):return self.project(chunk,image=image)
    def back_chunk(self,values,chunk,out=None):return self.project(chunk,values=values,out=out)
    def forward_sensitivity_chunk(self,image,chunk,weights=None,out=None):return self.forward_chunk(image,chunk),self.back_chunk(np.ones(int(chunk['pairs'])) if weights is None else weights,chunk,out)
    def report(self,root):
        import os,socket
        folder=Path(root)/'post-response-profiles-v290';folder.mkdir(exist_ok=True)
        save_json(folder/(socket.gethostname()+'-'+str(os.getpid())+'.json'),dict(contract=CONTRACT,incidentRoot=str(self.core.root),incidentEntries=self.core.manifest['entries'],empiricalDetector=self.corrected,scope='Cumulative worker seconds; projection and detector response measured separately, not job wall time',**self.metrics))
    def description(self):return dict(super().description(),contract=CONTRACT,corrected=self.corrected,formula='H = R U; H.T = U.T R.T' if self.corrected else 'H = U; H.T = U.T',approximation=self.manifest['postResponseV290']['approximation'],postResponse=self.manifest['postResponseV290'])

def resolve(request,selection=None):return PostResponseProjector(request,selection)
