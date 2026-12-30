"""V2 conditional transport cache. Trace/quadrature only during preparation.

Merge directly into (measured pair, native voxel, timing bin) coefficients.
No ray paths or angular sample coefficients survive preparation. Attenuation,
conditional #12 response and signed timing are applied BEFORE this merge.
The v290 incident-only branch disables that conditional #12 calculation; its
compact detector response is applied AFTER projection. v307 changes reservation
and progress accounting only; it preserves these scientific operators.
"""
import copy,fcntl,hashlib,json,os,shutil,tempfile,time
from pathlib import Path
import numpy as np
from miphys_projector_v2 import digest,save_json
from miphys_cached_projector import CachedProjector
from miphys_merged_response_v286 import mapped
CONTRACT='miphys-conditional-transport-v288'
DT=np.dtype([('pair','<u8'),('voxel','<u4'),('bin','<u4'),('weight','<f8')])
KEY=np.dtype([('pair','<u8'),('voxel','<u4'),('bin','<u4')])
BLOCK=65536
STATE=None

def key_array(a):
    k=np.empty(len(a),KEY)
    for f in KEY.names:k[f]=a[f]
    return k

def compact(a):
    if not len(a):return a
    a=a[np.argsort(key_array(a),kind='stable')];k=key_array(a)
    starts=np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1];out=a[starts].copy()
    out['weight']=np.add.reduceat(a['weight'],starts)
    return out

def merge(a,b,out,progress=None):
    """Bounded sorted-run merge/reduction, retaining every positive coefficient."""
    a=mapped(a,DT);b=mapped(b,DT);i=j=0
    with Path(out).open('wb') as f:
        while i<len(a) and j<len(b):
            aa=a[i:i+BLOCK];bb=b[j:j+BLOCK];ka=key_array(aa);kb=key_array(bb)
            cutoff=ka[-1] if tuple(ka[-1])<tuple(kb[-1]) else kb[-1]
            ia=int(np.searchsorted(ka,cutoff,side='right'));jb=int(np.searchsorted(kb,cutoff,side='right'))
            reduced=compact(np.concatenate((aa[:ia],bb[:jb])));reduced.tofile(f);i+=ia;j+=jb
            if progress:progress((ia+jb)*DT.itemsize,reduced.nbytes)
        for v,start in ((a,i),(b,j)):
            for first in range(start,len(v),BLOCK):
                block=v[first:first+BLOCK];block.tofile(f)
                if progress:progress(block.nbytes,block.nbytes)

def selected(request):
    from miphys_source_effects_v287 import source
    s=source(request);p=s.get('acquisitionPhysics',{})
    from miphys_gaussian_noncollinearity_v82 import descriptor
    return request.get('sourceEffectsVersion',0)>=288 and bool(p.get('attenuation') or p.get('tof') or (p.get('nonCollinearity') and descriptor(s) is None) or (request.get('sourceEffectsVersion')==289 and (p.get('energyEfficiency') or p.get('crystalVariation'))))

def init_build(state):
    global STATE
    STATE=dict(state);s=STATE
    if s['use']:
        from miphys_directional_native_v146 import FastTable
        if digest(s['responseNativeLibrary'])!=s['responseNativeSha256']:raise ValueError('Transport response accelerator changed')
        s['table']=FastTable(s['model'],s['scanner'],s['responseNativeLibrary'])
    else:s['table']=None
    if s.get('detectorRequestV289'):
        from miphys_detector_effects_v289 import initialize
        initialize(s)
    if s['angular']:
        from miphys_directional_angular_v143 import initialize
        initialize(s)
    if s['attenuation']:
        d=s['attenuation']
        if d.get('voxelMap'):
            from miphys_voxel_attenuation_v68 import VoxelTransmission,location
            s['transmission']=VoxelTransmission(location(Path(s['base']),d['voxelMap']),d['voxelMap'])
        else:
            from cached_effects import transmission
            s['transmission']=lambda a,b:transmission(a,b,d['shapes'])

def events(s,i):
    if s['angular']:
        from miphys_directional_angular_v143 import uncached_events
        for key,reverse,v,w,p,delay,a,b,points in uncached_events(s,i):
            if 'transmission' in s:w=w*s['transmission'](np.broadcast_to(a,points.shape),points)*s['transmission'](points,np.broadcast_to(b,points.shape))
            yield key,v,w*p,None if delay is None else (-delay if reverse else delay)
        return
    from miphys_directional_compact_v142 import groups,paired
    from miphys_siddon_part1 import chords
    cfg=s['cfg'];low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2
    for a,b,d,weights,ea,eb,jj,en,ex in groups(s,i):
        row,v,length,mid=chords(a,b,np.asarray(cfg['grid']),low,low+cfg['fovMm'],en,ex,return_midpoint=True)
        if s['use']:
            left=s['table'].many(np.full(len(jj),i,dtype='<u4'),-d,ea);right=s['table'].many(jj,d,eb)
        else:
            ptr=np.arange(len(jj)+1,dtype='<u8');left=(ptr,np.full(len(jj),i,dtype='<u4'),np.ones(len(jj)));right=(ptr,jj.astype('<u4'),np.ones(len(jj)))
        trans=s['transmission'](a,b) if 'transmission' in s else np.ones(len(a))
        if s.get('endpointV289'):
            trans=trans*s['endpointV289'](i,-d)*s['endpointV289'](jj,d)
        for k in range(len(jj)):
            take=row==k
            if not take.any():continue
            keys,probs,reverse=paired(s,left,right,k)
            w=length[take]*weights[k]*trans[k];vox=v[take]
            # chords returns the fractional midpoint along a -> b.
            delay=(2*mid[take]-1)*np.linalg.norm(b[k]-a[k])/.299792458 if s['timing'] else None
            for key,p,rev in zip(keys,probs,reverse):yield int(key),vox,w*p,None if delay is None else (-delay if rev else delay)

def verify(folder,ch,full=True):
    for n,meta in ch['files'].items():
        p=folder/ch['folder']/n
        if p.stat().st_size!=meta['bytes'] or (full and digest(p)!=meta['sha256']):raise ValueError('Transport coefficient checksum/size mismatch')


class Progress307:
    """Sample task counters in shared memory; workers never write status files."""
    def __init__(self,state,number):
        self.state=state;self.number=number;self.last=0.;self.cpu=time.process_time_ns()
        self.values=dict(transportPhase=1,transportWritten=0,transportMergeRead=0,
            transportLive=0,transportFinal=0,rays=0,bytes=0,entries=0,detectors=0,reused=0)
        self.send(force=True)
    def send(self,force=False,**values):
        self.values.update(values);now=time.monotonic()
        if force or now-self.last>=.5:
            self.last=now
            self.state.get('_progress',lambda *a,**k:None)(self.number,
                **self.values,transportCpuNs=time.process_time_ns()-self.cpu)
    def write(self,count):
        self.values['transportWritten']+=count;self.values['transportLive']+=count
        self.send()
    def merged(self,read,written):
        self.values['transportMergeRead']+=read;self.write(written)

def build_chunk(task):
    s=STATE;number,start,end=task;folder=Path(s['folder']);part=folder/f'part-{number:06d}';part.mkdir(exist_ok=True)
    progress=Progress307(s,number)
    done=part/'complete.json'
    from miphys_directional_storage_v140 import reserve
    if done.exists():
        progress.send(force=True,transportPhase=4)
        receipt=json.loads(done.read_text())
        if receipt['identity']!=s['identity'] or receipt['partition']!=list(task):raise ValueError('Transport partition identity changed')
        for ch in receipt['chunks']:
            verify(folder,ch);progress.send()
        reserve(s,receipt['storedBytes'])
        progress.send(force=True,transportPhase=5,transportLive=receipt['storedBytes'],
            transportFinal=receipt['storedBytes'],bytes=receipt['storedBytes'],reused=1,
            detectors=end-start,entries=sum(ch['entries'] for ch in receipt['chunks']))
        return receipt
    # Incomplete temporary runs are isolated to this partition and reproducible.
    for old in part.iterdir():
        if old.is_dir():shutil.rmtree(old)
        else:old.unlink()
    runs=[];pending=[];count=0;generated=0;written=0
    def flush():
        nonlocal pending,count,written
        if not count:return
        a=compact(np.concatenate(pending));p=part/f'run-{len(runs):08d}.bin';reserve(s,a.nbytes);a.tofile(p);written+=a.nbytes;runs.append(p);pending=[];count=0
        progress.write(a.nbytes)
    from miphys_tof_v106 import edges,bin_probability
    model=s['timing'];ed=edges(model) if model else None
    sigma=model['settings']['timingFwhmPs']/np.sqrt(8*np.log(2)) if model else None
    for i in range(start,end):
        for pair,vox,w,delay in events(s,i):
            generated+=len(vox)
            if not np.isfinite(w).all() or np.any(w<0):raise ValueError('Invalid transport probability')
            for t in range(len(ed)-1 if model else 1):
                wt=w*bin_probability(delay,ed[t],ed[t+1],sigma) if model else w
                for first in range(0,len(vox),BLOCK):
                    vv=vox[first:first+BLOCK];ww=wt[first:first+BLOCK];keep=ww>0
                    a=np.empty(int(keep.sum()),DT);a['pair']=pair;a['voxel']=vv[keep];a['bin']=t;a['weight']=ww[keep]
                    pending.append(a);count+=len(a)
                    if count>=BLOCK:flush()
            progress.send(rays=generated,bytes=written,detectors=i-start)
        flush()
    generation=0
    progress.send(force=True,transportPhase=2,rays=generated,bytes=written)
    while len(runs)>1:
        newer=[]
        for n in range(0,len(runs),2):
            if n+1==len(runs):newer.append(runs[n]);continue
            p=part/f'merge-{generation}-{n}.bin'
            # Account conservatively for scratch merge writes as well as output.
            inputs=runs[n].stat().st_size+runs[n+1].stat().st_size
            reserve(s,inputs)
            merge(runs[n],runs[n+1],p,progress.merged);runs[n].unlink();runs[n+1].unlink();newer.append(p)
            progress.values['transportLive']-=inputs;progress.send()
        generation+=1;runs=newer
    chunks=[];stored=0
    progress.send(force=True,transportPhase=3)
    if runs:
        data=mapped(runs[0],DT)
        for first in range(0,len(data),4*BLOCK):
            a=data[first:first+4*BLOCK];chdir=part/f'chunk-{len(chunks):06d}';chdir.mkdir()
            keys=np.unique(a['pair']);pairs=np.column_stack((keys//s['detectors'],keys%s['detectors'])).astype('<u4')
            reserve(s,a.nbytes+pairs.nbytes);a.tofile(chdir/'transport.bin');pairs.tofile(chdir/'pairs.bin')
            progress.write(a.nbytes+pairs.nbytes)
            progress.send(force=True,transportPhase=4)
            files={n:dict(bytes=(chdir/n).stat().st_size,sha256=digest(chdir/n)) for n in ('transport.bin','pairs.bin')}
            chunks.append(dict(folder=str(chdir.relative_to(folder)),pairs=len(keys),entries=len(a),files=files))
            stored+=sum(v['bytes'] for v in files.values())
            progress.send(transportPhase=3)
        del data
        progress.values['transportLive']-=runs[0].stat().st_size
        runs[0].unlink()
    receipt=dict(identity=s['identity'],partition=list(task),chunks=chunks,rays=generated,storedBytes=stored)
    save_json(done,receipt)
    progress.send(force=True,transportPhase=5,rays=generated,bytes=stored,detectors=end-start,
        transportFinal=stored,entries=sum(ch['entries'] for ch in chunks))
    return receipt

def prepare(request):
    from miphys_merged_response_v286 import validate_request
    d,use=validate_request(request)
    post=request.get('sourceEffectsVersion')==290
    if post:use=False
    from miphys_source_effects_v287 import source
    from miphys_gaussian_noncollinearity_v82 import descriptor as gaussian
    from miphys_attenuation_v66 import descriptor as attenuation
    from miphys_siddon_part1 import scanner
    parent=source(request);base=Path(request['cache']);gm=json.loads((base/'manifest.json').read_text());flags=parent['acquisitionPhysics'] if request['kind']=='acquisition' else request.get('corrections',{})
    if gm.get('contract')!='miphys-merged-angular-projector-v2' or not gm.get('step1Verification',{}).get('passed') or gm.get('status')!='complete':raise ValueError('Verified complete v2 geometry required')
    with tempfile.NamedTemporaryFile(mode='w+',suffix='.json') as f:
        json.dump(dict(scanner=parent['experiment']['scanner'],acquisition=dict(coincidence=dict(acceptance=gm['scannerAcceptance']))),f);f.flush();c=scanner(f.name)
    with np.load(base/'detectors.npz',allow_pickle=False) as z:
        if list(map(str,z['ids']))!=c['ids'] or not np.array_equal(z['centers_mm'],c['centers']):raise ValueError('Transport scanner differs from frozen projector')
    angular=None
    if flags.get('nonCollinearity') and gaussian(parent) is None:
        from miphys_noncollinearity_v75 import config
        angular=config(Path.cwd(),request)
    ac=attenuation(base,parent) if flags.get('attenuation') else None
    timing=parent.get('tofModel') if flags.get('tof') else None
    model=None
    if not post and parent.get('empiricalDetectorModel'):
        from miphys_empirical_detector_v109 import validate
        model=validate(request)
    extra={};native=None;detector_identity=None
    if request.get('sourceEffectsVersion')==289:
        from miphys_detector_effects_v289 import preparation
        detector_identity,detector_request=preparation(request,base,use,model)
        extra['detectorRequestV289']=detector_request
    if use:
        from miphys_directional_native_v146 import prepare as native_prepare
        native=native_prepare(base);extra.update(responseNativeLibrary=native,responseNativeSha256=digest(native))
    if angular:
        from miphys_noncollinearity_native_v75 import prepare as angular_prepare
        lib=angular_prepare(base)
        extra.update(angular=[(p['label'],p['definition']['quadrature']) for p in angular['parts']],labels=angular['labels'],labelSha=angular['identity']['materialMap']['sha256'],pathOrder=angular['identity']['integration']['path'],nativeLibrary=lib,nativeLibrarySha256=digest(lib))
    names=['miphys_transport_v288.py','miphys_siddon_part1.py','miphys_directional_detector_v111.py','miphys_directional_compact_v142.py','miphys_directional_angular_v143.py','miphys_directional_native_v146.py','miphys_directional_native_v146.cpp','miphys_noncollinearity_geometry_v75.py','miphys_noncollinearity_native_v75.py','miphys_noncollinearity_native_v75.cpp','miphys_tof_v106.py','miphys_voxel_attenuation_v68.py','cached_effects.py']
    identity=dict(contract='miphys-incident-transport-v290' if post else CONTRACT,nativeSha256={k:extra[k] for k in ('responseNativeSha256','nativeLibrarySha256') if k in extra},geometryManifestSha256=d['geometryManifestSha256'],conditionalResponseSha256=parent.get('empiricalDetectorModel',{}).get('sha256') if use else None,attenuation=ac,angular=angular['identity'] if angular else None,tof=timing,implementation={n:digest(Path(__file__).with_name(n)) for n in names})
    if detector_identity is not None:identity['detectorEffectsV289']=detector_identity
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();folder=base/('incident-transport-v290' if post else 'transport-v288')/key;folder.mkdir(parents=True,exist_ok=True)
    with (folder/'build.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);target=folder/'manifest.json'
        if target.exists():
            out=json.loads(target.read_text())
            if out['transportV288']['identity']!=identity:raise ValueError('Transport cache identity changed')
            for ch in out['chunks']:verify(folder,ch,request.get('_verifyFullV286',False))
        else:
            state=dict(base=str(base),folder=str(folder),identity=key,scanner=c,cfg=gm['configuration'],use=use,model=model,channelWeights=None,angular=[],timing=timing,attenuation=ac,buildPhase='transport-v288',detectors=len(c['ids']),**{k:v for k,v in extra.items() if k!='angular'})
            state['angular']=extra.get('angular',[])
            state['incidentOnlyV290']=post
            tasks=[(i,i,i+1) for i in range(len(c['ids'])-1)]
            from miphys_directional_cluster_v134 import build
            results=build(state,tasks,request);chunks=[ch for r in results for ch in r['chunks']]
            if not chunks:raise ValueError('Conditional transport has no detectable support')
            out=copy.deepcopy(gm);out.update(key=key,chunks=chunks,pairs=sum(ch['pairs'] for ch in chunks),entries=sum(ch['entries'] for ch in chunks))
            out['transportV288']=dict(identity=identity,timingBins=timing['settings']['binCount']+2 if timing else 1,formula='H = T; T includes selected path attenuation, conditional detector response and timing',storedSubrayVoxelData=False,conditionalResponse=True,preparation='Transient finite-face paths or material angular quadrature; merged FP64 measured-pair/voxel/bin coefficients',baseProjectorUnchanged=True)
            if post:
                out['transportV288'].update(formula='U = incident transport; detector response applied after projection',conditionalResponse=False,empiricalDetectorInProjection=False,preparation='Incident finite-face or material-angular coefficients; selected attenuation and timing only')
            # Existing readout treats this as an already measured-domain operator.
            out['directionalDetectorOperator']=dict(contract=CONTRACT,storage='merged-transport-v288',timing=bool(timing))
            shutil.copyfile(base/'detectors.npz',folder/'detectors.npz');save_json(target,out)
    return folder

class Transport(CachedProjector):
    def __init__(self,request,selection=None):
        super().__init__(request['cache'],**(selection or request['selection']),response='geometric-density-v1',allow_merged_v2=True)
        self.root=prepare(request);self.manifest=json.loads((self.root/'manifest.json').read_text());self.chunks=self.manifest['chunks']
        self.factorized=True;self.merged_v286=True;self.transport_v288=True
        self.detector_effects_v289='detectorEffectsV289' in self.manifest['transportV288']['identity']
        self.corrected=bool(self.manifest['transportV288']['identity']['conditionalResponseSha256'])
    def blocks(self,chunk):raise ValueError('Transport uses merged conditional coefficients')
    def project(self,chunk,image=None,values=None,out=None,timing=None):
        if (image is None)==(values is None):raise ValueError('Choose transport forward or transpose')
        timed=timing is not None;model=self.manifest['transportV288']['identity']['tof'];bins=self.manifest['transportV288']['timingBins']
        if timed and timing!=model:raise ValueError('TOF model differs from frozen transport')
        count=int(chunk['pairs']);shape=(count,bins) if timed else (count,)
        if image is not None:
            if np.shape(image)!=self.shape:raise ValueError('Transport image shape mismatch')
            result=np.zeros(shape);x=np.asarray(image).ravel()
        else:
            if np.shape(values)!=shape:raise ValueError('Transport data shape mismatch')
            result=np.zeros(self.shape) if out is None else out
        pair=mapped(self.root/chunk['folder']/'pairs.bin','<u4').reshape(-1,2);keys=pair[:,0].astype('<u8')*self.manifest['detectorCount']+pair[:,1]
        data=mapped(self.root/chunk['folder']/'transport.bin',DT);selected=chunk.get('_selectedRows');plane=self.nx*self.ny
        for first in range(0,len(data),BLOCK):
            a=data[first:first+BLOCK];row=np.searchsorted(keys,a['pair']);v=a['voxel'].astype(np.int64);z=v//plane;keep=(z>=self.start)&(z<self.stop)
            if selected is not None:
                rr=np.searchsorted(selected,row);keep&=(rr<len(selected))
                if len(selected):keep&=selected[np.minimum(rr,len(selected)-1)]==row
                row=rr
            if not keep.any():continue
            row=row[keep];col=((z[keep]-self.start)//self.factor)*plane+v[keep]%plane;w=a['weight'][keep]*self.coefficient_scale;t=a['bin'][keep]
            if image is not None:np.add.at(result,(row,t) if timed else row,w*x[col])
            else:np.add.at(result.ravel(),col,w*(values[row,t] if timed else values[row]))
        return result
    def forward_chunk(self,image,chunk):return self.project(chunk,image=image)
    def back_chunk(self,values,chunk,out=None):return self.project(chunk,values=values,out=out)
    def forward_sensitivity_chunk(self,image,chunk,weights=None,out=None):return self.forward_chunk(image,chunk),self.back_chunk(np.ones(int(chunk['pairs'])) if weights is None else weights,chunk,out)
    def description(self):return dict(super().description(),contract=CONTRACT,formula='H = T; H.T = T.T',corrected=self.corrected,approximation='Finite-face Gauss quadrature; chord-midpoint TOF or full material angular vertex quadrature; conditional entrance #12 interpolation; no detector transit delay',transport=self.manifest['transportV288'])

def resolve(request,selection=None):return Transport(request,selection)
