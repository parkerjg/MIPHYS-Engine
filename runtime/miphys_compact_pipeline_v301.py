"""Compact #12 consumer: R(Ux), U.T(R.T y), without stored pair-response rows.

Only a losslessly compressed, conservative measured-coordinate list is retained.
It is built from endpoint support, without interpolating every incident pair.
Probabilities and timing orientation are regenerated in bounded RAM per call.
"""
import copy,ctypes as C,fcntl,hashlib,io,json,os,shutil,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from miphys_projector_v2 import digest,save_json,angular_samples
from miphys_compact_response_v299 import CompactResponse,verify as verify_compact
from miphys_post_response_v290 import PostResponseProjector,detector_state,fingerprint,mapped
from miphys_merged_response_v286 import validate_request
from miphys_cached_projector import CachedProjector

CONTRACT='miphys-compact-post-response-v301'
ROUTING_BUDGET=2*2**30
MIN_FREE=2*2**30

def checked_descriptor(request):
    d,use=validate_request(request)
    if request.get('compactPipelineVersion')!=301:raise ValueError('Compact consumer version is not frozen')
    if request['kind']=='reconstruction':
        parent=json.loads((Path(request['acquisition'])/'request.json').read_text())
        if parent.get('compactPipelineVersion')!=301:raise ValueError('Compact reconstruction requires a matching acquisition')
    if d.get('responseRoot'):
        if d.get('responseStorage')!='compact-v299':raise ValueError('Compact consumer requires shared response tables, not expanded response files')
        root=Path(d['responseRoot']);verified=verify_compact(root);m=json.loads((root/'compact-response/manifest.json').read_text())
        if digest(root/'compact-response/manifest.json')!=d['responseManifestSha256'] or m['key']!=d['responseKey'] or m['identity']['modelSha256']!=d['modelSha256'] or m['identity']['geometryManifestSha256']!=d['geometryManifestSha256'] or not verified['report']['allSamplesBitwiseEqual']:raise ValueError('Compact response differs from frozen acquisition descriptor')
    return d,use

@lru_cache(maxsize=1)
def routing_keys(root,folder,sha,count):
    p=Path(root)/folder/'coordinates.npz'
    if digest(p)!=sha:raise ValueError('Compact measured-coordinate checksum mismatch')
    from miphys_compact_coordinates_v332 import decode
    keys=decode(p.read_bytes(),count)
    keys.flags.writeable=False;return keys

def pair_coordinates(root,chunk):
    r=chunk['compactRoutingV301'];keys=routing_keys(str(root),chunk['folder'],r['sha256'],int(chunk['pairs']));n=r['detectors']
    if len(keys) and (np.any(keys//n>=keys%n) or keys[-1]>=n*n):raise ValueError('Invalid compact measured pair')
    return np.column_stack((keys//n,keys%n)).astype('<u4')

def decode_coordinates(raw,chunk):
    r=chunk['compactRoutingV301'];n=r['detectors']
    if len(raw)!=r['bytes'] or hashlib.sha256(raw).hexdigest()!=r['sha256']:raise ValueError('Compact coordinate packet checksum mismatch')
    from miphys_compact_coordinates_v332 import decode
    keys=decode(raw,int(chunk['pairs']))
    if len(keys) and (np.any(keys[1:]<=keys[:-1]) or np.any(keys//n>=keys%n) or keys[-1]>=n*n):raise ValueError('Invalid coordinate order')
    return np.column_stack((keys//n,keys%n)).astype('<u4')

class EndpointSupport:
    def __init__(self,compact):
        self.t=compact.table;self.n=len(compact.blocks);self.positions=self.t.nt*self.t.nz;self.local=[]
        cells=self.t.grid**2*(1+(len(self.t.p)-1)*len(self.t.a))
        for pos in range(self.positions):
            first,last=int(self.t.ptr[pos*cells]),int(self.t.ptr[(pos+1)*cells]);o=np.unique(self.t.delta[first:last],axis=0);t,z=divmod(pos,self.t.nz)
            self.local.append(o[:,0].astype(np.int64)*self.positions+(t+o[:,1])*self.t.nz+z+o[:,2])
    @lru_cache(maxsize=2048)
    def destinations(self,index):
        face,pos=divmod(int(index),self.positions)
        # Exact union over all tabulated angles/entry cells, plus nominal identity
        # for reconstructions with #12 correction disabled. No probabilities pruned.
        return np.unique(np.r_[index,(self.local[pos]+face*self.positions)%self.n]).astype(np.int64)
    def keys(self,pairs,byte_limit):
        n=self.n;bytes_per_row=(n+7)//8
        if n*bytes_per_row>byte_limit:raise MemoryError('Insufficient RAM for bounded compact coordinate preparation')
        bits=np.zeros((n,bytes_per_row),dtype=np.uint8)
        if len(pairs):np.bitwise_or.at(bits,(pairs[:,0],pairs[:,1]//8),(1<<(pairs[:,1]%8)).astype(np.uint8))
        for incident in np.unique(pairs[:,0]):
            left=self.destinations(int(incident));right=np.unique(np.concatenate([self.destinations(int(v)) for v in np.unique(pairs[pairs[:,0]==incident,1])]))
            mask=np.zeros(bytes_per_row,dtype=np.uint8);np.bitwise_or.at(mask,right//8,(1<<(right%8)).astype(np.uint8))
            for a in left:
                # Upper canonical triangle, with same-face coincidences excluded.
                start=((a//self.positions)+1)*self.positions
                if start<n:
                    row=mask.copy();row[:start//8]=0
                    if start%8:row[start//8]&=np.uint8(255<<(start%8)&255)
                    bits[a]|=row
                low=right[right//self.positions<a//self.positions]
                bits[low,a//8]|=np.uint8(1<<(a%8))
        parts=[];count=0
        for a in np.flatnonzero(bits.any(axis=1)):
            b=np.flatnonzero(np.unpackbits(bits[a],bitorder='little')[:n]);count+=len(b)
            if bits.nbytes+count*16>byte_limit:raise MemoryError('Measured coordinates exceed bounded preparation RAM; increase node memory')
            parts.append(np.uint64(a)*n+b.astype('<u8'))
        return np.concatenate(parts) if parts else np.empty(0,dtype='<u8')

def prepare(request,core,compact):
    d,use=checked_descriptor(request);base=Path(request['cache']);detector,state,nodes,normals=detector_state(request,base)
    identity=dict(savedAngular=getattr(core,'angular_identity',None),savedTiming=getattr(core,'timing_identity',None),savedAttenuation=getattr(core,'attenuation_identity',None),contract=CONTRACT,incidentManifestSha256=digest(core.root/'manifest.json'),descriptor=d,selectedResponse=use,detector=detector,implementation={n:digest(Path(__file__).with_name(n)) for n in ('miphys_compact_pipeline_v301.py','miphys_pair_response_v290.cpp','miphys_compact_coordinates_v332.py','miphys_compact_coordinates_v332.cpp')})
    if request.get('sharedAb6'):identity['sharedAb6']=request['sharedAb6']['sha256']
    root=Path(request.get('_applicationRootV286',str(Path.cwd()/'merged-application-v286')))/('compact301-'+fingerprint(identity));root.mkdir(parents=True,exist_ok=True)
    n=core.manifest['detectorCount'];memory=int(request.get('memoryGbPerNode',128)*2**30)
    with (root/'build.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/'manifest.json').exists():
            m=json.loads((root/'manifest.json').read_text())
            if m['postResponseV290']['identity']!=identity:raise ValueError('Compact consumer identity changed')
            # Coordinator verifies packets. Workers verify each packet when used,
            # avoiding thousands of metadata reads per worker at initialization.
            if request.get('_verifyFullV286'):
                for c in m['chunks']:
                    p=root/c['folder']/'coordinates.npz';r=c['compactRoutingV301']
                    if p.stat().st_size!=r['bytes'] or digest(p)!=r['sha256']:raise ValueError('Compact routing changed')
            return root,state,nodes,normals
        from miphys_compact_coordinates_v332 import prepare as prepare_coordinates, phase_heartbeat
        progress_root=Path(request.get('_applicationRootV286',str(Path.cwd()/'merged-application-v286'))).parent
        prep_started=time.monotonic()
        def report(stage,done,total,extra=None):
            value=dict(coordinatePreparationVersion=332,elapsedSec=time.monotonic()-prep_started,stage=stage,chunksDone=done,chunksTotal=total,expandedResponseBytes=0,updatedAt=time.time(),**(extra or {}))
            save_json(root/'progress.json',value)
            if (progress_root/'request.json').exists():save_json(progress_root/'progress.json',value)
            cpu=value.get('workerCpuCores');detail=f"; {cpu:.1f} CPU cores" if cpu is not None else ''
            activity=('; '+str(value['activeWorkerHeartbeats'])+' worker heartbeats') if 'activeWorkerHeartbeats' in value else ''
            print(f'COMPACT 332: {stage}: {done}/{total}'+activity+detail,flush=True)
        shared,receipts=prepare_coordinates(request,core,compact,EndpointSupport,report)
        chunks=[];used=0
        with phase_heartbeat(report,'Linking shared compact coordinate packets',len(receipts),len(receipts)):
            for index,r in enumerate(receipts):
                folder=root/'chunks'/f'{index:06d}';folder.mkdir(parents=True,exist_ok=True)
                src=shared/'chunks'/f'{index:06d}'/'coordinates.npz';target=folder/'coordinates.npz'
                if target.exists():
                    if not os.path.samefile(src,target):raise ValueError('Run coordinate link differs from shared packet')
                else:os.link(src,target) # Same filesystem; never silently duplicate payload.
                used+=r['bytes']
                chunks.append(dict(folder=str(folder.relative_to(root)),incidentIndex=index,pairs=r['pairs'],incidentPairs=r['incidentPairs'],entries=0,compactRoutingV301=dict(detectors=n,bytes=r['bytes'],sha256=r['sha256'],codec=r['codec']),files={}))
        shutil.copyfile(base/'detectors.npz',root/'detectors.npz')
        m=copy.deepcopy(core.manifest);m.update(chunks=chunks,key=fingerprint(identity),pairs=sum(c['pairs'] for c in chunks),entries=0)
        m['postResponseV290']=dict(identity=identity,incidentRoot=str(core.root),incidentEntries=core.manifest['entries'],incidentPairs=core.manifest['pairs'],empiricalDetectorInProjection=False,responseAfterProjection=True,formula='H = R U; H.T = U.T R.T',approximation='Saved pair-averaged angular response after incident projection; no per-voxel response interpolation',routingBytes=used,sharedCoordinateRoot=str(shared),coordinatePreparationVersion=332,expandedResponseBytes=0,scalarProjectionBytes=8*sum(c['pairs'] for c in chunks))
        if request.get('savedAttenuationVersion')==309:
            m['savedAttenuationOperator']=dict(contract='miphys-pair-averaged-attenuation-v309',enabled=core.use_attenuation,identity=core.attenuation_identity,factorRoot=str(core.attenuation_root) if core.attenuation_root else None,formula='H = R A G; H.T = G.T A R.T',runtimeRayTracing=False)
        if getattr(core,'saved_angular_v313',False):
            m['angularOperatorV313']=dict(core.manifest['angularOperatorV313'],enabled=core.use_angular)
            m['savedAttenuationOperator']['formula']='H[m,v] = sum_p B[m,p](v) A[p] G[p,v], then R; matched transpose' if core.use_angular else 'H = R A G; H.T = G.T A R.T'
        if getattr(core,'saved_timing_v311',False):m['savedTimingOperator']=dict(contract='miphys-saved-conditional-timing-v311',identity=core.timing_identity,model=core.timing_model,runtimeRayTracing=False,expandedTimingBytes=0,formula='G[p,v] P(bin|p,v), followed by pair attenuation and detector response')
        m['directionalDetectorOperator']=dict(contract=CONTRACT,storage='compact-on-demand-v301',timing=bool(request.get('tofModel')))
        save_json(root/'manifest.json',m)
        bins=int(request.get('tofModel',{}).get('settings',{}).get('binCount',-1))+2 if request.get('tofModel') else 1
        save_json(root/'storage-plan.json',dict(contract=CONTRACT,routingBytes=used,routingBudgetBytes=ROUTING_BUDGET,expandedResponseBytes=0,projectionVectorLogicalBytes=m['postResponseV290']['scalarProjectionBytes']*bins,projectionStorage='Lossless compressed values; scientific outputs are separate from the response-table and routing budgets'))
    return root,state,nodes,normals

class CompactProjector(PostResponseProjector):
    def __init__(self,request,selection=None):
        d,use=checked_descriptor(request)
        from miphys_transport_v288 import selected,Transport
        if request.get('savedAttenuationVersion')==309:
            from miphys_pair_attenuation_v309 import SavedAttenuationProjector
            if request.get('savedTimingVersion')==311:
                from miphys_saved_timing_v311 import SavedTimingProjector
                self.core=SavedTimingProjector(request,selection)
            else:self.core=SavedAttenuationProjector(request,selection)
        else:
            if selected(request):raise ValueError('This request requires the retired expanded transport cache. Rebuild the projector with saved attenuation geometry and submit a new acquisition; no runtime tracing fallback is allowed.')
            self.core=CachedProjector(request['cache'],**(selection or request['selection']),response='geometric-density-v1',allow_merged_v2=True)
        if request.get('savedAngularVersion')==313:
            from miphys_angular_redistribution_v313 import AngularProjector
            self.core=AngularProjector(request,self.core)
            from miphys_angular_weights import use_built
            self.core=use_built(request,self.core)
        self.__dict__.update({k:v for k,v in self.core.__dict__.items() if k not in ('root','manifest','chunks','factorized','transport_v288','corrected','detector_effects_v289')})
        cache=Path(request.get('_applicationRootV286',str(Path.cwd()/'merged-application-v286')))/'native301'
        self.compact=CompactResponse(Path(d['responseRoot'])/'compact-response',cache) if d.get('responseRoot') else None
        self.oriented=None;self.native_cache=cache
        self.root,self.detector_state,self.nodes,self.normals=prepare(request,self.core,self.compact)
        self.manifest=json.loads((self.root/'manifest.json').read_text());self.chunks=self.manifest['chunks'];self.corrected=use
        self.post_response_v290=True;self.compact_pipeline_v301=True;self.factorized=True;self.merged_v286=True;self.detector_effects_v289=True
        self.metrics=dict(projectionSeconds=0.,responseSeconds=0.,projectionCalls=0,responseCalls=0,backprojectionSeconds=0.,responseTransposeSeconds=0.)
        self.shared_ab6 = bool(request.get('sharedAb6'))
        if self.shared_ab6:
            from miphys_ab6_shared import bind
            self.ab6_apply = bind(self,request)

    def project(self,chunk,image=None,values=None,out=None,timing=None):
        if self.shared_ab6:
            return self.ab6_apply(chunk,image=image,values=values,out=out,timing=timing)
        return super().project(chunk,image=image,values=values,out=out,timing=timing)

    def batches(self,pair,timed):
        if timed and self.oriented is None:
            from miphys_native_runtime_v212 import prepare,FLAGS
            self.oriented=copy.copy(self.compact);self.oriented.lib=C.CDLL(prepare(self.native_cache/'oriented301',Path(__file__).with_name('miphys_pair_response_v290.cpp'),FLAGS,['fold290']))
            self.oriented.fn=self.oriented.lib.fold290;self.oriented.fn.argtypes=[C.c_int,C.c_int,C.c_uint64,C.c_uint64]+[C.c_void_p]*14+[C.c_int];self.oriented.fn.restype=C.c_int
        for first,data in self.compact.batches(pair):
            ptr=data['indptr.bin'];dest=data['measured_pair_keys.bin'];prob=data['probability.bin'];reverse=np.zeros(len(prob))
            if timed:
                from miphys_post_response_v290 import OrientedBuilder
                for row,k,p,rev in OrientedBuilder.rows(self.oriented,pair[first:first+len(ptr)-1]):
                    a,b=int(ptr[row]),int(ptr[row+1])
                    if not np.array_equal(k,dest[a:b]) or not np.allclose(p,prob[a:b],rtol=5e-12,atol=2e-14):raise ValueError('Compact timing orientation differs from scalar response')
                    reverse[a:b]=np.divide(rev,p,out=np.zeros_like(p),where=p>0)*prob[a:b]
            yield first,ptr,dest,prob,reverse
    def transform(self,values,chunk,transpose=False):
        ch=self.chunks[chunk['incidentIndex']];r=ch['compactRoutingV301'];keys=routing_keys(str(self.root),ch['folder'],r['sha256'],ch['pairs']);g=self.core.chunks[chunk['incidentIndex']]
        from miphys_angular_redistribution_v313 import coordinates
        pair=coordinates(self.core,g);n=len(pair);selected=chunk.get('_selectedRows');values=np.asarray(values,dtype=float)
        if values.ndim not in (1,2) or len(values)!=(int(chunk['pairs']) if transpose else n) or not np.isfinite(values).all():raise ValueError('Invalid compact response vector')
        tail=values.shape[1:];timed=bool(tail)
        if transpose and selected is not None:
            full=np.zeros((len(keys),)+tail);full[selected]=values;values=full
        out=np.zeros((n if transpose else len(keys),)+tail)
        endpoint=np.ones(n)
        fn=self.detector_state.get('endpointV289')
        if fn:
            for first in range(0,n,1024):
                p=pair[first:first+1024];a,b,w=angular_samples(self.nodes,self.normals,p);endpoint[first:first+len(p)]=np.sum(w*fn(p[:,0,None],a)*fn(p[:,1,None],b),axis=1)
        if not self.corrected:
            where=np.searchsorted(keys,pair[:,0].astype('<u8')*r['detectors']+pair[:,1]);w=endpoint[:,None] if timed else endpoint
            if transpose:out[:]=values[where]*w
            else:np.add.at(out,where,values*w)
        elif np.any(values):
            channel=self.detector_state['channelWeights'];detectors=r['detectors']
            for first,ptr,dest,prob,rev in self.batches(pair,timed):
                rows=np.repeat(np.arange(len(ptr)-1),np.diff(ptr).astype(int))+first;where=np.searchsorted(keys,dest)
                if np.any(where>=len(keys)) or not np.array_equal(keys[where],dest):raise ValueError('Compact measured routing omits a response destination')
                factor=endpoint[rows]
                if channel is not None:factor=factor*channel[dest//detectors]*channel[dest%detectors]
                w=prob*factor;v=values[where if transpose else rows]
                weighted=((w-rev*factor)[:,None]*v+(rev*factor)[:,None]*v[:,::-1]) if timed else w*v
                np.add.at(out,rows if transpose else where,weighted)
        return out[selected] if not transpose and selected is not None else out
    def description(self):return dict(super().description(),contract=CONTRACT,projectionEngine='AB6' if self.shared_ab6 else 'V301',responseStorage='shared FP64 tables; bounded on-demand pair interpolation',expandedResponseBytes=0,savedAttenuation=self.manifest.get('savedAttenuationOperator'),savedTiming=self.manifest.get('savedTimingOperator'),savedAngular=self.manifest.get('angularOperatorV313'))

def resolve(request,selection=None):return CompactProjector(request,selection)
