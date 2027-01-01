"""Rank-local FP64 on-demand geometry. Arrays are kept alive for the C++ context."""
import ctypes as C
from pathlib import Path
import numpy as np
from forward import addr

def validate(st, tables,plan):
    cfg=st['m']['configuration']
    grid=cfg['grid']
    if st['factor']!=1 or st['start'] or tuple(grid[::-1])!=tuple(st['shape']):
        raise ValueError('Use a full native reconstruction without cropping or axial grouping')
    if (cfg.get('endpointPsf') or cfg.get('detectorGeometry','finite-face-gauss2')!='finite-face-gauss2'
        or any(type(v)!=int or v<1 or v>32767 for v in grid) or int(np.prod(grid))>=2**32):
        raise ValueError('Expected a finite-face V2 native grid')
    nf,nt,nz=(plan['dimensions'][k] for k in ('faces','tangential','axial'))
    n=nf*nt*nz
    a=tables['nodes'];b=tables['face_normals'];size=tables['crystal_size']
    if any(not np.isfinite(v).all() for v in (a,b,size)) or a.shape!=(n,4,3) or b.shape!=(nf,3) or size.shape!=(3,) or (size<=0).any():
        raise ValueError('Invalid frozen scanner coordinates')
    if not np.allclose((b*b).sum(axis=1),1.,atol=1e-12,rtol=0) or np.any(b[:,2]!=0):
        raise ValueError('Requires transverse unit normals')
    g=a.reshape(nf*nt,nz,2,2,3)
    if not ((g[...,:2]==g[:,:1,:,:1,:2]).all() and (g[...,2]==g[:1,:,:1,:,2]).all()):
        raise ValueError('Detector node locations do not factor into shared transverse and axial coordinates')
    radii=np.einsum('fdj,fj->fd',a.reshape(nf,-1,3),b)
    radius=float(np.median(radii))
    if radius<=0 or np.max(np.abs(radii-radius))>1e-7:
        raise ValueError('Expected a common bore radius')
    fov=np.asarray(cfg['fovMm'],dtype=float);low=np.asarray(cfg['centerMm'])-fov/2
    if fov.shape!=(3,) or low.shape!=(3,) or (fov<=0).any() or not np.isfinite(low+fov).all():
        raise ValueError('Invalid geometry grid')
    # Outside the inscribed FOV, use the frozen face-to-face distance
    # for clipping instead of a radius inferred by rounding node locations.
    if np.any(np.sum(np.maximum(b*low,b*(low+fov)),axis=1)>=radius-1e-6):
        radius=float(st['q']['experiment']['scanner']['geometry']['faceToFaceCm'])*5.
        if np.max(abs(radii-radius))>1e-8:raise ValueError('Bore and entrance nodes disagree')
    return np.array(list(grid)+[nf,nt,nz],'i4'),np.r_[low,fov,radius,size[0]*size[1],st['scale']].astype('f8')

class Fly:
    packet_bytes = 0  # traced in memory, no v311 packets read

    def __init__(self,lib,st,tables,plan):
        if tables is None:
            from plan import digest
            dist=st['m']['angularDistribution']
            path=st['base']/dist['file']
            from ram_scanner import angular_bytes
            import io,hashlib
            raw=angular_bytes.get(str(path))
            if raw is None:raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=dist['sha256']:raise ValueError('V2 scanner quadrature identity changed')
            dim=plan['dimensions']
            with np.load(io.BytesIO(raw),allow_pickle=False) as file:
                nodes=file['nodes_mm'];norm=file['outward_normals']
            width=dim['tangential']*dim['axial']
            if not np.array_equal(norm,np.repeat(norm[::width],width,axis=0)):raise ValueError('Unexpected entrance normals')
            sizes=st['q']['experiment']['scanner']['geometry']['segmentation']
            size=(sizes['crystalSizeTangentialMm'],sizes['crystalSizeAxialMm'],1.)
            tables=dict(nodes=np.ascontiguousarray(nodes),face_normals=np.ascontiguousarray(norm[::width]),crystal_size=np.array(size))
        g,p=validate(st,tables,plan)
        self.nv=int(np.prod(g[:3],dtype=np.int64))
        self.nodes=tables['nodes'];self.norm=tables['face_normals']
        if any(v.dtype!=np.float64 or not v.flags.c_contiguous for v in (self.nodes,self.norm)):
            raise ValueError('Expected FP64 contiguous compact nodes')
        self.lib=lib
        P,I=C.c_void_p,C.c_int
        lib.fly_new.argtypes=[P]*4;lib.fly_new.restype=P
        lib.fly_free.argtypes=[P];lib.fly_free.restype=None
        lib.fly_apply.argtypes=[P,I,I,I]+[P]*6;lib.fly_apply.restype=I
        self.ctx=lib.fly_new(*map(addr,(g,p,self.nodes,self.norm)))
        if not self.ctx:raise MemoryError('Allocating rank geometry context')
        self.stats=np.zeros((4,8),'u8')
        self.arrays={}
        self.width=0
        self.sigma=0.
        self.angular=bool(st.get('applyAngularRows'))
        if st.get('timed'):
            from miphys_tof_v106 import edges
            model=plan['timing']['model']
            self.arrays['edges']=edges(model)
            self.width=len(self.arrays['edges'])-1
            self.sigma=model['settings']['timingFwhmPs']/np.sqrt(8*np.log(2.))
            if not 3<=self.width<=129 or not 0<self.sigma<=10000:raise ValueError('Invalid TOF window')
        if self.angular:self.prepare_angular(st,plan)
        lib.fly_stream.argtypes=[P,P,I,I,I,P,P,I,P,P,P,P,P,P,P];lib.fly_stream.restype=I
        lib.fly_release.argtypes=[P];lib.fly_release.restype=None
    def __del__(self):
        if getattr(self,'ctx',None):self.lib.fly_free(self.ctx)
    def project(self,op,kind,sub,x,y):
        n=len(op.pairs)
        if x.size!=(self.nv,n,8*n)[kind] or y.size!=(n,self.nv,8*self.nv)[kind]:
            raise ValueError('Incorrect matrix-free workspace shape')
        if any(v.dtype!=np.float64 or not v.flags.c_contiguous for v in (x,y,op.att)) or not y.flags.writeable:
            raise ValueError('Expected contiguous FP64 buffers')
        if self.angular:
            self.stream(op,kind,sub,x,y,False)
            return y
        rc=self.lib.fly_apply(self.ctx,kind,n,sub,*map(addr,(op.pairs,op.mask,op.att,x,y,self.stats[kind])))
        if rc:raise RuntimeError('Matrix-free projection failed (check crossing memory and grid), code '+str(rc))
        return y
    def receipt(self):
        return {name:dict(zip(['activePairs','zeroSkipped','contributingRays','crossingBytesEstimate','transverseKeys','axialKeys','angularProducts','timedSegments'],map(int,row)))
                for name,row in zip(['forward','transpose','sensitivity','routing'],self.stats)}

    def prepare_angular(self,st,plan):
        from frozen import load
        from plan import digest
        from miphys_noncollinearity_physics_v75 import quadrature
        model=st['q']['nonCollinearityModel']
        library=Path(__file__).with_name('miphys_noncollinearity_library_v75.json')
        if digest(library)!=model['librarySha256']:raise ValueError('Angular law changed')
        root=st['base']/'attenuation-geometry-v309'
        manifest=root/'manifest.json'
        name='angular-layout-v313.json'
        if (digest(manifest)!=st['m']['attenuationGeometryV309']['sha256'] or
            digest(root/name)!=load(manifest)['files'][name]['sha256']):
            raise ValueError('Angular scanner layout mismatch')
        lay=load(root/name)
        nf,nt,nz=(plan['dimensions'][k] for k in ('faces','tangential','axial'))
        if (nf,nt,nz)!=(lay['faces'],lay['nt'],lay['nz']):raise ValueError('Incompatible detector topology')
        n=nf*nt*nz
        mode={'pair-angle':0,'ring-difference':1,'angle-and-ring':2}
        rule=lay['acceptance']
        a=self.arrays
        a.update(xs=np.array(lay['transverseCentersMm'],'<f8'),zs=np.array(lay['axialCentersMm'],'<f8'),
            surface=np.array([lay['widthMm'],lay['heightMm'],lay['periodMm']],'<f8'),
            centres=np.array(lay['detectorCentersMm'],'<f8'),
            rule=np.array([mode[rule['mode']],np.tan(np.deg2rad(rule['maxAngleDeg'])),rule.get('maxRingDifference') or 0],'<f8'),
            excluded=np.unique(np.array([l*n+r for l,r in lay['excludedPairs']],'<u8')))
        if a['xs'].shape!=(nt*nf,) or a['zs'].shape!=(nz,) or a['centres'].shape!=(n,3):
            raise ValueError('Bad angular coordinates')
        field=model['materialMap']; path=Path(field['path'])
        cfg=st['m']['configuration']
        if (field['grid']!={k:cfg[k] for k in ('grid','fovMm','centerMm')} or
            digest(path)!=field['sha256'] or path.stat().st_size!=2*self.nv):
            raise ValueError('Angular material map mismatch')
        a['labels']=np.fromfile(path,dtype='<u2')
        counts=np.zeros(65536,'<i4')
        values=[]
        order=model.get('integration',{})
        for material in sorted(model['materials'],key=lambda m:int(m['label'])):
            label=int(material['label'])
            if not 0<=label<65535 or counts[label]:raise ValueError('Bad material index')
            q=quadrature(material,order.get('radial',16),order.get('azimuth',32))
            phi=np.arange(q['azimuth'])*(2*np.pi/q['azimuth'])
            theta=np.asarray(q['anglesRad'])[:,None]
            v=np.column_stack(((theta*np.cos(phi)).ravel(),(theta*np.sin(phi)).ravel(),np.repeat(np.asarray(q['weights'])/len(phi),len(phi))))
            values.append(v);counts[label]=len(v)
        if any(label!=65535 and not counts[label] for label in np.unique(a['labels'])):
            raise ValueError('No angular kernel for material')
        a['offsets']=np.r_[np.int32(0),np.cumsum(counts,dtype='<i4')]
        a['samples']=np.ascontiguousarray(np.concatenate(values),dtype='<f8')
        self.normals=np.repeat(self.norm,nt*nz,axis=0)

    def angular_operator(self,store,index):
        from miphys_angular_geometry_v313 import parameters
        from inputs import pair_data,load_geometry,VECTOR_IO
        from operator3 import Operator,Coefficients
        from types import SimpleNamespace
        segs=store.group_segments[index]
        start,stop=store.spans[index]
        before=VECTOR_IO.copy()
        pairs=pair_data(segs,stop-start)
        geo=parameters(self.nodes,self.normals,pairs)
        att=np.ones(len(pairs))
        if store.st['attenuation']:
            load_geometry(store.st,segs,SimpleNamespace(att=att),scalar_only=True)
        # First use determines the sparse detector routing only. All
        # angular weights are regenerated for every operator application.
        data=SimpleNamespace(nominal=pairs,transmission=att,params=geo)
        keys=self.stream(data,3,8,None,None,False)
        n=store.st['n']
        if not len(keys):keys=np.asarray([int(pairs[0,0])*n+int(pairs[0,1])],'<u8')
        destinations=np.column_stack((keys//n,keys%n)).astype('<u4')
        op=Operator(store.kernel,destinations,store.plan['dimensions'],store.st['shape'],1,
                    store.workspace,direct=store.direct)
        op.nominal=pairs;op.transmission=att;op.params=geo;op.keys=keys
        op.timing=store.timing;op.fly=self
        if store.direct:
            from combined_detector import fill_direct_weights
            fill_direct_weights(store.st,destinations,op.factors)
            op.k.direct_support(len(destinations),store.nf,store.pos,
                *map(addr,(destinations,op.factors,op.mask,op.mass,op.rect)))
        else:
            coef=Coefficients(op.k,store.plan,store.tables,None,'compute',store.args.build/'miphys_osem.so',1)
            for a in range(0,len(destinations),4096):
                b=min(len(destinations),a+4096)
                coef.fill(a,b,destinations[a:b],op.wa[a:b],op.wb[a:b])
            if store.st.get('crystalChannels') is not None:
                op.k.scale_channels(len(destinations),1,*map(addr,(destinations,op.nb,store.st['crystalChannels'],op.wa,op.wb)))
            op.prepare_support()
            store.io['coefficientsComputed']+=coef.built
            store.io['coefficientComputeSeconds']+=coef.prepare_s
        store.io['scannerReadBytes']+=VECTOR_IO['bytes']-before['bytes']
        store.io['scannerReadCalls']+=VECTOR_IO['calls']-before['calls']
        return op

    def stream(self,op,kind,sub,x,y,timed):
        lookup=kind==3
        pairs,att=(op.nominal,op.transmission) if self.angular else (op.pairs,op.att)
        dst=C.POINTER(C.c_uint64)();count=C.c_uint64()
        info=StreamInputs()
        for k,v in self.arrays.items():setattr(info,k,v.ctypes.data)
        if self.angular:
            info.geom=op.params.ctypes.data
            info.ne=len(self.arrays['excluded'])
        if timed:info.bins=self.width;info.sigma=self.sigma
        nout=0 if lookup else len(op.pairs)
        if not lookup:
            required=(self.nv,nout*(self.width if timed else 1),8*nout)[kind]
            produced=(nout*(self.width if timed else 1),self.nv,8*self.nv)[kind]
            if (x.size!=required or y.size!=produced or not y.flags.writeable or
                    any(u.dtype!=np.float64 or not u.flags.c_contiguous for u in (x,y,att))):
                raise ValueError('Bad dynamic geometry buffers')
        rc=self.lib.fly_stream(self.ctx,C.byref(info),kind,sub,len(pairs),addr(pairs),addr(att),nout,
            None if lookup or not self.angular else addr(op.keys),None if lookup else addr(op.mask),
            None if lookup else addr(x),None if lookup else addr(y),addr(self.stats[kind]),C.byref(dst),C.byref(count))
        if rc:raise RuntimeError('Native streaming projection failed with code '+str(rc))
        if lookup:
            try:
                if count.value>2**31-1:raise ValueError('Too many redirected pairs')
                return np.ctypeslib.as_array(dst,shape=(count.value,)).copy() if count.value else np.empty(0,'<u8')
            finally:self.lib.fly_release(dst)

    def apply(self,op,sub,image,back,lines):
        if back:self.stream(op,1,sub,lines,op.private[0],True)
        else:self.stream(op,0,sub,image,lines,True)

class StreamInputs(C.Structure):
    _fields_=[(n,C.c_void_p) for n in ('geom','xs','zs','surface','centres','rule','excluded',
                  'labels','samples','offsets','edges')]+[('ne',C.c_uint64),('bins',C.c_int),('sigma',C.c_double)]
