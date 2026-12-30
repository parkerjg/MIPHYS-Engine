"""H[m,v] = sum_p B[m,p](v) A[p] G[p,v], then separate compact #12.

Full tabulated material angular CDF quadrature; first-order detector mapping.
The approximation is frozen explicitly. Legacy curved-vertex transport is not
silently converted. Only bounded coordinate lists are persisted at runtime.
"""
import copy,ctypes as ct,fcntl,hashlib,io,json,os,socket,time
from pathlib import Path
import numpy as np
from miphys_attenuation_geometry_v309 import atomic,checked,digest,load,mm,ptr,verify
from miphys_angular_geometry_v313 import read_block

CONTRACT='miphys-factorized-angular-redistribution-v313'
SCRATCH_LIMIT=64*2**20

def native(root):
    from miphys_native_runtime_v212 import prepare_spec
    lib=ct.CDLL(prepare_spec(root,'angular313'));P=ct.c_void_p;I=ct.c_int;U=ct.c_uint64
    lib.support313.argtypes=[U,P,P,P,I,P,I,I,I,P,ct.c_double,P,P,P,U,P];lib.support313.restype=I
    lib.angular313.argtypes=[I,ct.c_uint32,ct.c_uint32,P,P,I,P,I,I,I,P,P,I,P,P,P,U,P,I,P,U,I,P,P];lib.angular313.restype=ct.c_int64
    return lib

def coordinates(core,chunk):
    if getattr(core,'saved_angular_v313',False):
        from miphys_compact_pipeline_v301 import pair_coordinates
        return pair_coordinates(core.root,chunk)
    path=core.root/chunk['folder']/'pairs.bin'
    if digest(path)!=chunk['files']['pairs.bin']['sha256']:raise ValueError('Incident pair checksum mismatch')
    return mm(path,'<u4').reshape(-1,2)

class AngularProjector:
    def __init__(self,request,inner,prepare_coordinates=True):
        from miphys_source_effects_v287 import source
        from miphys_noncollinearity_physics_v75 import quadrature
        frozen=source(request);model=frozen.get('nonCollinearityModel',{})
        if request.get('savedAngularVersion')!=313 or frozen.get('savedAngularVersion')!=313 or model.get('contract')!='miphys-material-acollinearity-v75' or not frozen.get('acquisitionPhysics',{}).get('nonCollinearity'):raise ValueError('Missing frozen factorized angular operator; no legacy conversion')
        if request.get('nonCollinearityModel',model)!=model:raise ValueError('Cannot replace frozen angular model')
        if digest(Path(__file__).with_name('miphys_noncollinearity_library_v75.json'))!=model.get('librarySha256'):raise ValueError('Frozen angular library checksum mismatch')
        self.inner=inner;self.__dict__.update({k:v for k,v in inner.__dict__.items() if k not in ('root','manifest','chunks')})
        self.saved_angular_v313=True;self.use_angular=request['kind']=='acquisition' or bool(request.get('corrections',{}).get('nonCollinearity'))
        self.geometry=inner.root/'attenuation-geometry-v309';gm=verify(self.geometry,sizes=False);d=gm['summary'].get('angularGeometryV313',{})
        desc=inner.manifest.get('attenuationGeometryV309',{})
        if digest(self.geometry/'manifest.json')!=desc.get('sha256') or d.get('passed') is not True or d.get('contract')!='miphys-factorized-angular-geometry-v313':raise ValueError('Rebuild projector with default v313 angular geometry; no tracing fallback')
        names=('angular-layout-v313.json','plan.json')
        if not checked(self.geometry,{n:gm['files'][n] for n in names}):raise ValueError('Saved angular geometry checksum mismatch')
        self.layout=load(self.geometry/'angular-layout-v313.json');l=self.layout;self.plan=load(self.geometry/'plan.json')
        self.xs=np.asarray(l['transverseCentersMm'],dtype='<f8');self.zs=np.asarray(l['axialCentersMm'],dtype='<f8');self.surface=np.array([l['widthMm'],l['heightMm'],l['periodMm']],dtype='<f8')
        self.centres=np.asarray(l['detectorCentersMm'],dtype='<f8');rule=l['acceptance'];mode={'pair-angle':0,'ring-difference':1,'angle-and-ring':2}[rule['mode']]
        self.rule=np.array([mode,np.tan(np.deg2rad(rule['maxAngleDeg'])),rule.get('maxRingDifference') or 0],dtype='<f8');self.n=inner.manifest['detectorCount']
        self.excluded=np.unique(np.array([a*self.n+b for a,b in l['excludedPairs']],dtype='<u8'))
        cfg=inner.manifest['configuration'];field=model['materialMap'];path=Path(field['path']);grid={k:cfg[k] for k in ('grid','fovMm','centerMm')}
        if field.get('grid')!=grid or field.get('dims')!=cfg['grid'] or path.stat().st_size!=2*int(np.prod(cfg['grid'])) or digest(path)!=field['sha256']:raise ValueError('Frozen angular material map checksum/grid mismatch')
        self.labels=mm(path,'<u2');self.kernels={};self.quadrature_reports={};order=model.get('integration',{})
        for m in model['materials']:
            label=int(m['label'])
            if label in self.kernels or not 0<=label<65535:raise ValueError('Invalid angular material label')
            q=quadrature(m,order.get('radial',16),order.get('azimuth',32));phi=np.arange(q['azimuth'])*(2*np.pi/q['azimuth']);theta=np.asarray(q['anglesRad'])[:,None]
            self.kernels[label]=np.column_stack(((theta*np.cos(phi)).ravel(),(theta*np.sin(phi)).ravel(),np.repeat(np.asarray(q['weights'])/len(phi),len(phi)))).astype('<f8')
            self.quadrature_reports[label]=q
        if any(int(v) not in self.kernels and v!=65535 for v in np.unique(self.labels)):raise ValueError('Missing angular law for material label')
        self.max_angle=max((q['maxSampledAngleRad'] for q in self.quadrature_reports.values()),default=0.)
        self.tasks={}
        for i,t in enumerate(self.plan['scaleTasks']):self.tasks.setdefault(t['chunk'],[]).append((i,t))
        app=Path(request.get('_applicationRootV286',str(Path.cwd()/'merged-application-v286')))
        self.lib=native(app/'native313');self._geometry_cache={};self.progress_root=app.parent/'angular-progress-v313';self.progress_root.mkdir(parents=True,exist_ok=True)
        self.step=np.asarray(cfg['fovMm'])/cfg['grid'];self.low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2
        model_id=copy.deepcopy(model);model_id['materialMap'].pop('path',None)
        self.identity=dict(contract=CONTRACT,geometrySha256=digest(self.geometry/'manifest.json'),model=model_id,implementation={n:digest(Path(__file__).with_name(n)) for n in ('miphys_angular_redistribution_v313.py','miphys_angular_redistribution_v313.cpp','miphys_angular_geometry_v313.py')})
        from miphys_angular_weights import coordinate_compatibility
        coordinate_compatibility(self.identity['implementation'])
        self.angular_identity=hashlib.sha256(json.dumps(self.identity,sort_keys=True).encode()).hexdigest()
        self.routing_identity=dict(contract='miphys-angular-coordinates-v313',geometrySha256=self.identity['geometrySha256'],maxSampledAngleRad=self.max_angle,implementation=self.identity['implementation'])
        self.routing_key=hashlib.sha256(json.dumps(self.routing_identity,sort_keys=True).encode()).hexdigest()
        if not prepare_coordinates:return
        self.root=self.prepare(request,gm);self.manifest=load(self.root/'manifest.json');self.chunks=self.manifest['chunks'];self.total_pairs=0
        # Coordinate support is independent of the source map. Scientific operator
        # identity still freezes the material labels and every angular setting.
        self.manifest['key']=self.angular_identity
        self.manifest['angularOperatorV313'].update(identity=self.identity,coordinateIdentity=self.routing_identity)

    def block_geometry(self,index):
        if index not in self._geometry_cache:self._geometry_cache={index:read_block(self.geometry,index)}
        return self._geometry_cache[index]

    def prepare(self,request,gm):
        # All angular coordinate variants together share the build-time reserve.
        parent=self.inner.root/'angular-coordinates-v313';parent.mkdir(exist_ok=True);root=parent/self.routing_key
        cap=self.plan['angularRoutingReserveBytes'];memory=int(request.get('memoryGbPerNode',128)*2**30*.20)
        if self.n*((self.n+7)//8)>memory:raise MemoryError('Angular coordinate bitset exceeds preparation memory budget')
        with (parent/'prepare.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if (root/'manifest.json').exists():
                m=load(root/'manifest.json')
                if m.get('angularOperatorV313',{}).get('identity')!=self.routing_identity:raise ValueError('Angular coordinate identity mismatch')
                for c in m['chunks']:
                    p=root/c['folder']/'coordinates.npz';r=c['compactRoutingV301']
                    if p.stat().st_size!=r['bytes'] or (request.get('_verifyFullV286') and digest(p)!=r['sha256']):raise ValueError('Angular coordinate checksum mismatch')
                return root
            # Count completed and partial versions; never overwrite/delete another run.
            used=sum(p.stat().st_size for p in parent.glob('*/*') if p.is_file())+sum(p.stat().st_size for p in parent.glob('*/chunks/*/*') if p.is_file())
            if root.exists():
                import shutil
                own=sum(p.stat().st_size for p in root.rglob('*') if p.is_file());shutil.rmtree(root);used-=own
            root.mkdir();chunks=[];written=0;l=self.layout
            for ci,g in enumerate(self.inner.chunks):
                pair=coordinates(self.inner,g);bits=np.zeros((self.n,(self.n+7)//8),dtype='u1')
                for index,task in self.tasks[ci]:
                    p=np.ascontiguousarray(pair[task['begin']:task['begin']+task['count']]);geo=self.block_geometry(index)
                    code=self.lib.support313(len(p),ptr(p),ptr(geo),ptr(self.xs),len(self.xs),ptr(self.zs),l['nz'],l['nt'],l['faces'],ptr(self.surface),self.max_angle,ptr(self.centres),ptr(self.rule),ptr(self.excluded),len(self.excluded),ptr(bits))
                    if code:raise ValueError('Angular coordinate range exceeds supported unfolded surface')
                    atomic(root/'progress.json',dict(stage='Preparing bounded angular coordinates',chunk=ci,chunksTotal=len(self.inner.chunks),pairsDone=task['begin']+len(p),pairsTotal=len(pair),routingBytes=written,updatedAt=time.time()))
                    print(f'Angular coordinates: chunk {ci+1}/{len(self.inner.chunks)}, pairs {task["begin"]+len(p)}/{len(pair)}; {written} bytes',flush=True)
                pieces=[];count=0
                for a in np.flatnonzero(bits.any(axis=1)):
                    b=np.flatnonzero(np.unpackbits(bits[a],bitorder='little')[:self.n]);count+=len(b)
                    if bits.nbytes+count*48>memory:raise MemoryError('Angular coordinate vectors exceed bounded preparation memory')
                    pieces.append(np.uint64(a)*self.n+b.astype('<u8'))
                keys=np.concatenate(pieces) if pieces else np.empty(0,dtype='<u8');buf=io.BytesIO();np.savez_compressed(buf,delta=np.diff(keys,prepend=np.uint64(0)).astype('<u8'));raw=buf.getvalue()
                # Reserve receipts/manifest before publishing each packet.
                if used+written+len(raw)+8192+1024*len(self.inner.chunks)>cap:raise ValueError('Combined projector angular-coordinate reserve exhausted; no expanded matrix written and no existing cache removed')
                folder=root/'chunks'/f'{ci:06d}';folder.mkdir(parents=True);(folder/'coordinates.npz').write_bytes(raw);written+=len(raw)
                chunks.append(dict(folder=str(folder.relative_to(root)),incidentIndex=ci,pairs=len(keys),incidentPairs=len(pair),entries=0,files={},compactRoutingV301=dict(detectors=self.n,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())))
            m=copy.deepcopy(self.inner.manifest);m.update(key=self.routing_key,chunks=chunks,pairs=sum(c['pairs'] for c in chunks),entries=0)
            m['angularOperatorV313']=dict(identity=self.routing_identity,formula='H[m,v] = sum_p B[m,p](v) A[p] G[p,v]; compact detector response follows',approximation=l['approximation'],routingBytes=written,routingReserveBytes=cap,expandedAngularBytes=0,runtimeRayTracing=False)
            raw=json.dumps(m,indent=2,allow_nan=False).encode();progress=root/'progress.json';extra=progress.stat().st_size if progress.exists() else 0
            if used+written+len(raw)+extra>cap:raise ValueError('Angular coordinate manifest exceeds combined storage reserve')
            atomic(root/'manifest.json',m)
        return root

    def project(self,chunk,image=None,values=None,out=None,timing=None):
        from miphys_compact_pipeline_v301 import routing_keys
        if (image is None)==(values is None):raise ValueError('Choose angular forward or transpose')
        if timing is not None and (not getattr(self,'saved_timing_v311',False) or timing!=self.timing_model):raise ValueError('Angular timing differs from frozen conditional model')
        selected=chunk.get('_selectedRows');ci=chunk['incidentIndex'];full=self.chunks[ci];r=full['compactRoutingV301'];keys=routing_keys(str(self.root),full['folder'],r['sha256'],full['pairs']);g=self.inner.chunks[ci]
        bins=timing['settings']['binCount']+2 if timing else 1;tail=(bins,) if timing else ()
        if image is not None:
            image=np.asarray(image)
            if image.shape!=self.shape or not np.isfinite(image).all():raise ValueError('Invalid angular image')
            result=np.zeros((len(keys),bins));x=image.ravel()
        else:
            values=np.asarray(values,dtype='<f8')
            if values.shape!=(int(chunk['pairs']),)+tail or not np.isfinite(values).all():raise ValueError('Invalid angular vector')
            values=values.reshape(-1,bins)
            if selected is not None:
                expanded=np.zeros((len(keys),bins));expanded[selected]=values;values=expanded
            result=np.zeros(self.shape) if out is None else out
            if result.shape!=self.shape or not result.flags.c_contiguous:raise ValueError('Invalid angular transpose output')
        pair=coordinates(self.inner,g)
        if not self.use_angular:
            pos=np.searchsorted(keys,pair[:,0].astype('<u8')*self.n+pair[:,1])
            if image is not None:
                f=self.inner.project(g,image=image,timing=timing) if timing else self.inner.forward_chunk(image,g);np.add.at(result,pos,f.reshape(-1,bins))
            else:return self.inner.project(g,values=values[pos],out=result,timing=timing) if timing else self.inner.back_chunk(values[pos,0],g,result)
        else:
            off=self.inner._array(g,'indptr.bin','<u8',g['pairs']+1);vox=self.inner._array(g,'voxel.bin','<u4',g['entries']);coeff=self.inner._array(g,'length_mm.bin','<f8',g['entries']);factor=self.inner.factors(g)
            plane=self.nx*self.ny;l=self.layout;last=0.;started=time.perf_counter();intervals=0
            if timing:
                from miphys_tof_v106 import edges
                ee=edges(timing)
            for index,task in self.tasks[ci]:
                geo=self.block_geometry(index)
                if timing:scales,ex,exrows=self.inner.scale_block(index)
                for within in range(task['count']):
                    row=task['begin']+within;row_first,row_stop=map(int,off[row:row+2]);tile_voxels=max(1,SCRATCH_LIMIT//(bins*160+256)-1)
                    for first in range(row_first,row_stop,tile_voxels):
                        stop=min(row_stop,first+tile_voxels);v=vox[first:stop];z=v//plane;keep=(z>=self.start)&(z<self.stop);v=np.asarray(v[keep],dtype='<u4')
                        if len(v):
                            xyz=self.low+(np.column_stack((v%self.nx,v//self.nx%self.ny,v//plane))+.5)*self.step
                            t=np.clip(geo[within,0]+xyz@geo[within,1:4],0.,1.);column=((v//plane-self.start)//self.factor)*plane+v%plane
                            w=np.asarray(coeff[first:stop])[keep]*self.coefficient_scale*(factor if np.isscalar(factor) else factor[row]);labels=self.labels[v]
                            if timing:
                                a,b=np.searchsorted(exrows,[within,within+1]);ov=ex[a:b].copy();ov[:,0]&=65535;k=self.inner.kernel(pair[row],v,scales[within],ov,ee)
                            else:k=np.ones((len(v),1))
                            for label in np.unique(labels):
                                if label==65535:continue
                                ids=np.flatnonzero(labels==label);ids=ids[np.argsort(t[ids],kind='stable')];tt=np.ascontiguousarray(t[ids]);powers=np.column_stack((np.ones(len(ids)),tt,tt*tt));kern=self.kernels[int(label)]
                                if image is not None:
                                    weighted=(w[ids]*x[column[ids]])[:,None]*k[ids];prefix=np.zeros((len(ids)+1,bins,3));np.cumsum(weighted[:,:,None]*powers[:,None,:],axis=0,out=prefix[1:]);inp=prefix;target=result
                                else:inp=np.ascontiguousarray(values);target=np.zeros((len(ids)+1,bins,3))
                                code=self.lib.angular313(int(image is None),int(pair[row,0]),int(pair[row,1]),ptr(geo[within]),ptr(self.xs),len(self.xs),ptr(self.zs),l['nz'],l['nt'],l['faces'],ptr(self.surface),ptr(kern),len(kern),ptr(self.centres),ptr(self.rule),ptr(self.excluded),len(self.excluded),ptr(tt),len(tt),ptr(keys),len(keys),bins,ptr(inp),ptr(target))
                                if code<0:raise ValueError('Angular redistribution destination missing from saved coordinate set')
                                intervals+=code
                                if image is None:
                                    np.cumsum(target,axis=0,out=target);b=np.sum(target[:-1]*powers[:,None,:],axis=2);np.add.at(result.ravel(),column[ids],w[ids]*np.sum(b*k[ids],axis=1))
                    self.total_pairs+=1;now=time.perf_counter()
                    if now-last>=5 or row+1==len(pair):
                        last=now;report=dict(stage='Factorized angular '+('forward' if image is not None else 'transpose'),chunk=ci,pairsDone=row+1,pairsTotal=len(pair),totalPairsProcessed=self.total_pairs,intervals=intervals,processCpuSeconds=time.process_time(),elapsedChunkSeconds=now-started,updatedAt=time.time(),expandedAngularBytes=0)
                        atomic(self.progress_root/(socket.gethostname()+'-'+str(os.getpid())+'.json'),report)
                        print(f'Angular {report["stage"]}: chunk {ci+1}, pairs {row+1}/{len(pair)}, {intervals} integrated intervals; no angular matrix written',flush=True)
        if image is None:return result
        if selected is not None:result=result[selected]
        return result if timing else result[:,0]

    def forward_chunk(self,image,chunk):return self.project(chunk,image=image)
    def back_chunk(self,values,chunk,out=None):return self.project(chunk,values=values,out=out)
