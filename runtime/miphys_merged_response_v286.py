"""Apply the saved v285 pair response AFTER merged v2 geometry.

Each geometry chunk emits measured-pair contributions. Existing detector-domain
assembly sums duplicates across chunks BEFORE noise/ratios. Backprojection reads
that same global ratio into each chunk and applies G.T R.T. No ray regeneration.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
from miphys_cached_projector import CachedProjector
from check_pair_response_v285 import check
from miphys_response_v285 import validate_chunk
from miphys_projector_v2 import digest, save_json

CONTRACT='miphys-merged-response-v286'
BLOCK=262144

def mapped(path,dtype):
    return np.memmap(path,dtype=dtype,mode='r') if Path(path).stat().st_size else np.empty(0,dtype=dtype)

def merge_unique(a,b,out,block=BLOCK):
    """Merge two sorted unique disk runs with bounded NumPy work buffers."""
    a=mapped(a,'<u8');b=mapped(b,'<u8');i=j=0
    with Path(out).open('wb') as f:
        while i<len(a) and j<len(b):
            end_a=min(len(a),i+block);end_b=min(len(b),j+block)
            cutoff=min(a[end_a-1],b[end_b-1])
            ia=i+int(np.searchsorted(a[i:end_a],cutoff,side='right'))
            jb=j+int(np.searchsorted(b[j:end_b],cutoff,side='right'))
            np.union1d(a[i:ia],b[j:jb]).astype('<u8').tofile(f);i,j=ia,jb
        for arr,start in [(a,i),(b,j)]:
            for k in range(start,len(arr),block):arr[k:k+block].tofile(f)

def sorted_keys(folder,sources,block=BLOCK):
    runs=[]
    for source in sources:
        for first in range(0,len(source),block):
            path=folder/f'run-{len(runs):08d}.bin';np.unique(source[first:first+block]).astype('<u8').tofile(path);runs.append(path)
    generation=0
    while len(runs)>1:
        new=[]
        for i in range(0,len(runs),2):
            if i+1==len(runs):new.append(runs[i]);continue
            path=folder/f'merge-{generation}-{i}.bin';merge_unique(runs[i],runs[i+1],path,block)
            runs[i].unlink();runs[i+1].unlink();new.append(path)
        runs=new;generation+=1
    target=folder/'keys.bin'
    if runs:runs[0].replace(target)
    else:target.touch()
    return mapped(target,'<u8')

def validate_request(request):
    d=request['mergedProjectorV286']
    if d.get('version')!=286 or request.get('kind') not in ('acquisition','reconstruction') or request.get('response')!='geometric-density-v1':raise ValueError('Invalid v286 acquisition/reconstruction contract')
    effects=request.get('acquisitionPhysics',{}) if request['kind']=='acquisition' else request.get('corrections',{})
    from miphys_source_effects_v287 import validate as validate_effects
    validate_effects(request)
    blocked=('scatterModel','detectorPsfModel','crystalModel','rateEffectsModel','randomsModel','energyEfficiencyModel')+(() if request.get('sourceEffectsVersion')==288 else ('attenuationCorrection','tofModel'))
    if request.get('sourceEffectsVersion',286)<289 and any(request.get(k) for k in blocked):raise ValueError('Unsupported v2 physics payload for this deployment stage')
    if digest(Path(request['cache'])/'manifest.json')!=d['geometryManifestSha256']:raise ValueError('V286 geometry manifest changed')
    if request['kind']=='reconstruction':
        parent=json.loads((Path(request['acquisition'])/'request.json').read_text())
        if parent.get('mergedProjectorV286')!=d or Path(parent['cache']).resolve()!=Path(request['cache']).resolve():raise ValueError('Reconstruction must use its frozen v286 acquisition operator')
    use=bool(effects.get('empiricalDetector'))
    if use and not d.get('responseRoot'):raise ValueError('Prepare the matching #12 response in Scanners before running')
    if d.get('responseRoot'):
        model=request.get('empiricalDetectorModel')
        if not model or model['sha256']!=d['modelSha256'] or hashlib.sha256(model['payload'].encode()).hexdigest()!=d['modelSha256']:raise ValueError('Frozen #12 model differs from prepared response')
    return d,use

def prepare(request,root):
    d,use=validate_request(request);cache=Path(request['cache']);gm=json.loads((cache/'manifest.json').read_text())
    if gm.get('contract')!='miphys-merged-angular-projector-v2' or gm.get('status')!='complete' or gm.get('step1Verification',{}).get('passed') is not True:raise ValueError('Verified v2 geometry required')
    identity=dict(contract=CONTRACT,descriptor=d,source=digest(__file__))
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'operator.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=root/'operator'
        if (target/'manifest.json').exists():
            m=json.loads((target/'manifest.json').read_text())
            if m.get('applicationIdentity')!=identity:raise ValueError('V286 application identity changed; submit a new run')
            for ch in m['chunks']:
                for name,meta in ch['files'].items():
                    path=target/ch['folder']/name
                    if path.stat().st_size!=meta['bytes'] or (request.get('_verifyFullV286') and digest(path)!=meta['sha256']):raise ValueError('V286 measured routing checksum/size mismatch')
            if request.get('_verifyFullV286') and d.get('responseRoot'):
                job=Path(d['responseRoot']);check(job)
                if digest(job/'response/manifest.json')!=d['responseManifestSha256']:raise ValueError('Prepared response manifest changed')
                response=json.loads((job/'response/manifest.json').read_text())
                for index,r in enumerate(response['chunks']):validate_chunk(job/'response/chunks'/f'{index:06d}',r,gm['detectorCount'],hashes=True)
            return target
        response=None
        if d.get('responseRoot'):
            job=Path(d['responseRoot']);check(job)
            if digest(job/'response/manifest.json')!=d['responseManifestSha256']:raise ValueError('Prepared response manifest changed')
            response=json.loads((job/'response/manifest.json').read_text())
            if response['key']!=d['responseKey'] or response['identity']['geometryManifestSha256']!=d['geometryManifestSha256'] or response['identity']['modelSha256']!=d['modelSha256'] or response['detectorCount']!=gm['detectorCount'] or len(response['chunks'])!=len(gm['chunks']):raise ValueError('Prepared response does not match frozen geometry/model')
        temp=root/'operator.partial';shutil.rmtree(temp,ignore_errors=True);temp.mkdir()
        chunks=[];detectors=gm['detectorCount']
        for index,g in enumerate(gm['chunks']):
            budget=int(request.get('memoryGbPerNode',128)*2**30*.4)
            if int(g['pairs'])*64+BLOCK*128>budget:raise MemoryError('Insufficient preparation memory for incident-pair routing; increase node memory')
            folder=temp/'chunks'/f'{index:06d}';folder.mkdir(parents=True)
            source=cache/g['folder']/'pairs.bin'
            if digest(source)!=g['files']['pairs.bin']['sha256']:raise ValueError('Incident geometry pair checksum mismatch')
            pairs=mapped(source,'<u4').reshape(-1,2)
            nominal=pairs[:,0].astype('<u8')*detectors+pairs[:,1]
            sources=[nominal];r=None
            if response:
                r=response['chunks'][index];rf=Path(d['responseRoot'])/'response/chunks'/f'{index:06d}'
                if r['sourceFolder']!=g['folder'] or r['inputPairs']!=g['pairs'] or r['sourcePairsSha256']!=g['files']['pairs.bin']['sha256']:raise ValueError('Response incident-pair ordering changed')
                validate_chunk(rf,r,detectors,hashes=True);sources.append(mapped(rf/'measured_pair_keys.bin','<u8'))
            keys=sorted_keys(folder,sources)
            with (folder/'pairs.bin').open('wb') as f:
                for first in range(0,len(keys),BLOCK):
                    k=keys[first:first+BLOCK];np.column_stack((k//detectors,k%detectors)).astype('<u4').tofile(f)
            chunks.append(dict(folder=str(folder.relative_to(temp)),pairs=len(keys),entries=0,geometryIndex=index,geometryPairs=g['pairs'],responseEntries=r['entries'] if r else 0,files={name:dict(bytes=(folder/name).stat().st_size,sha256=digest(folder/name)) for name in ('keys.bin','pairs.bin')}))
        shutil.copyfile(cache/'detectors.npz',temp/'detectors.npz')
        m=dict(gm,chunks=chunks,applicationIdentity=identity,mergedResponseV286=dict(contract=CONTRACT,formula='H=R G; H.T=G.T R.T',approximation='Pair-averaged angular response after merged geometry; not voxel-dependent per-subray transport'),directionalDetectorOperator=dict(contract=CONTRACT,storage='paired-response-csr-v286'))
        save_json(temp/'manifest.json',m);temp.replace(target)
    return target

class MergedResponseProjector(CachedProjector):
    def __init__(self,request,selection=None):
        d,self.corrected=validate_request(request);selection=selection or request['selection']
        self.geometry=CachedProjector(request['cache'],slice_mm=selection.get('slice_mm'),start_native=selection.get('start_native',0),slices=selection.get('slices'),response='geometric-density-v1',allow_merged_v2=True)
        self.__dict__.update({k:v for k,v in self.geometry.__dict__.items() if k not in ('root','manifest','chunks','factorized')})
        self.root=prepare(request,request.get('_applicationRootV286',str(Path.cwd()/'merged-application-v286')))
        self.manifest=json.loads((self.root/'manifest.json').read_text());self.chunks=self.manifest['chunks'];self.factorized=True;self.merged_v286=True;self.descriptor=d
        self.response_manifest=json.loads((Path(d['responseRoot'])/'response/manifest.json').read_text()) if d.get('responseRoot') else None
    def blocks(self,chunk):raise ValueError('V286 uses separate geometry and pair-response passes; voxel-response expansion is disabled')
    def transform(self,values,chunk,transpose=False):
        original=self.chunks[chunk['geometryIndex']];g=self.geometry.chunks[chunk['geometryIndex']]
        keys=mapped(self.root/original['folder']/'keys.bin','<u8');n=int(g['pairs']);selected=chunk.get('_selectedRows')
        values=np.asarray(values,dtype=float)
        expected=int(chunk['pairs']) if transpose else n
        if values.shape!=(expected,) or not np.isfinite(values).all():raise ValueError('Invalid v286 response vector')
        if transpose and selected is not None:
            full=np.zeros(len(keys));full[selected]=values;values=full
        out=np.zeros(n if transpose else len(keys))
        if not self.corrected:
            pairs=mapped(self.geometry.root/g['folder']/'pairs.bin','<u4').reshape(-1,2)
            nominal=pairs[:,0].astype('<u8')*self.manifest['detectorCount']+pairs[:,1];where=np.searchsorted(keys,nominal)
            if transpose:out[:]=values[where]
            else:np.add.at(out,where,values)
        else:
            receipt=self.response_manifest['chunks'][chunk['geometryIndex']];folder=Path(self.descriptor['responseRoot'])/'response/chunks'/f"{chunk['geometryIndex']:06d}"
            ptr=mapped(folder/'indptr.bin','<u8');dest=mapped(folder/'measured_pair_keys.bin','<u8');prob=mapped(folder/'probability.bin','<f8')
            for first in range(0,len(dest),BLOCK):
                last=min(len(dest),first+BLOCK);rows=np.searchsorted(ptr,np.arange(first,last,dtype='<u8'),side='right')-1;where=np.searchsorted(keys,dest[first:last])
                if np.any(where>=len(keys)) or not np.array_equal(keys[where],dest[first:last]):raise ValueError('Missing response destinations')
                idx=rows if transpose else where;weights=prob[first:last]*values[where if transpose else rows]
                np.add.at(out,idx,weights)
        return out[selected] if not transpose and selected is not None else out
    def forward_chunk(self,image,chunk):
        self.geometry.block=self.block
        return self.transform(self.geometry.forward_chunk(image,self.geometry.chunks[chunk['geometryIndex']]),chunk)
    def back_chunk(self,values,chunk,out=None):
        self.geometry.block=self.block
        return self.geometry.back_chunk(self.transform(values,chunk,True),self.geometry.chunks[chunk['geometryIndex']],out)
    def forward_sensitivity_chunk(self,image,chunk,weights=None,out=None):
        return self.forward_chunk(image,chunk),self.back_chunk(np.ones(int(chunk['pairs'])) if weights is None else weights,chunk,out)
    def description(self):
        return dict(super().description(),contract=CONTRACT,corrected=self.corrected,formula='H=R G; H.T=G.T R.T' if self.corrected else 'H=G; H.T=G.T',pairOrder='per-chunk measured contributions; global detector readout sums duplicates',approximation=self.manifest['mergedResponseV286']['approximation'])

def resolve(request,selection=None):return MergedResponseProjector(request,selection)
