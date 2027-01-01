"""Saved v311 timing geometry on contiguous AB6 rank-owned rows."""
import ctypes as C
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from forward import addr
from plan import digest


def validate_model(st,plan):
    from miphys_tof_v106 import freeze
    q,r=st['q'],st['r']
    m=q.get('tofModel') or {}
    if (q.get('savedTimingVersion')!=311 or r.get('savedTimingVersion')!=311
            or not q['acquisitionPhysics'].get('tof') or not q.get('countStatisticsModel')
            or m!=r.get('tofModel') or m!=freeze(m.get('settings'),m.get('randomHalfWindowPs',0)/1000,True)):
        raise ValueError('TOF requires the acquisition’s frozen v311 timing geometry and physical counts')
    d=q['mergedProjectorV286']
    if d.get('onFlyPairs'):
        key=d.get('mpiRecipe') or d['geometryManifestSha256']
        if plan['timing']!=dict(geometrySha256=key,model=m):
            raise ValueError('On-the-fly timing recipe changed')
        return
    geo=st['m'].get('attenuationGeometryV309',{})
    if (not geo.get('timingGeometryV311',{}).get('passed') or
            geo.get('sha256')!=plan['timing']['geometrySha256'] or m!=plan['timing']['model']):
        raise ValueError('Saved scanner timing geometry and execution plan differ')


class TimingGeometry:
    def __init__(self,st,plan,build,rank):
        from miphys_attenuation_geometry_v309 import Reader,load,checked
        from miphys_tof_v106 import edges
        root=st['base']/'attenuation-geometry-v309'
        self.root=root
        if digest(root/'manifest.json')!=plan['timing']['geometrySha256']:
            raise ValueError('Saved timing manifest changed')
        gm=load(root/'manifest.json')
        desc=gm['summary']['timingGeometryV311']
        if (gm['status']!='complete' or gm['baseKey']!=st['m']['key'] or desc['file']!='bore-clips-v311.npy'
                or desc['contract']!='miphys-saved-timing-geometry-v311' or not desc['passed']):
            raise ValueError('Invalid saved timing geometry')
        self.files=gm['files']
        needed=['plan.json','xy-headers.npy','z-headers.npy','xy-t.bin','z-t.bin','xy-axis.bin',
                'xy-lookup.npy','detector-families.npy','z-groups.npy','z-representatives.npy',desc['file']]
        if not checked(root,{k:self.files[k] for k in needed},hashes=rank==0):
            raise ValueError('Saved timing shared arrays changed')
        r=self.reader=Reader(root,need_attenuation=False)
        bore=np.load(root/desc['file'],allow_pickle=False)
        if bore.shape!=(r.plan['transverseFamilies'],4,2) or bore.dtype!=np.dtype('<f8'):
            raise ValueError('Invalid bore intervals')
        model=plan['timing']['model']
        self.fwhm=model['settings']['timingFwhmPs']
        self.edges=edges(model)
        self.width=len(self.edges)-1
        self.shared=(r.xh.copy(),r.zh.copy(),r.xt.copy(),r.zt.copy(),r.axes.copy(),r.dims,bore,
                     np.asarray(st['m']['configuration']['grid'],'<i4'),np.asarray(r.plan['grid']['emissionOffset'],'<i4'),self.edges)
        self.tasks={}
        for i,t in enumerate(r.plan['scaleTasks']):
            self.tasks.setdefault(t['chunk'],[]).append((t['begin'],t['count'],i))
        self.cached_task=None
        self.packet_bytes=0
        self.fn=C.CDLL(str(build/'tof311.so')).project311
        self.fn.argtypes=[C.c_int]*6+[C.c_uint64,C.c_double]+[C.c_void_p]*24+[C.c_int]
        self.fn.restype=C.c_int

    def scales(self,index):
        from miphys_attenuation_geometry_v309 import load,mm,read_scales
        if self.cached_task!=index:
            stem=f'scales/{index:06d}'
            path=self.root/(stem+'.json')
            if digest(path)!=self.files[stem+'.json']['sha256']:raise ValueError('Timing scale receipt changed')
            receipt=load(path)
            data=read_scales(self.root,index,receipt)
            path=self.root/(stem+'.exc')
            if digest(path)!=receipt['files'][path.name]['sha256']:raise ValueError('Timing exceptions changed')
            ex=mm(path,'<u4').reshape(-1,2)
            self.block=data,ex,ex[:,0]>>16
            self.cached_task=index
        return self.block

    def packet(self,chunk,first,pairs):
        n=len(pairs)
        scales=np.empty((n,32),'<f8')
        ends=np.zeros(n+1,'<u8')
        corrections=[]
        filled=0
        for begin,count,index in self.tasks[chunk]:
            a,b=max(first,begin),min(first+n,begin+count)
            if a>=b:continue
            if a!=first+filled:raise ValueError('Gap in saved timing rows')
            data,ex,rows=self.scales(index)
            if len(data)!=count:raise ValueError('Saved timing row count differs')
            scales[a-first:b-first]=data[a-begin:b-begin]
            l,h=np.searchsorted(rows,[a-begin,b-begin])
            if h>l:
                v=ex[l:h].copy();v[:,0]&=65535
                corrections.append(v)
                ends[a-first+1:b-first+1]=np.bincount(rows[l:h]-(a-begin),minlength=b-a)
            filled+=b-a
        if filled!=n:raise ValueError('Incomplete saved timing rows')
        np.cumsum(ends,out=ends)
        overrides=np.concatenate(corrections) if corrections else np.empty((0,2),'<u4')
        orders=bytearray()
        family=np.empty((n,4),'<u8')
        r=self.reader
        # Axial families in the same saved group use the same order record.
        known={}
        for i,pair in enumerate(pairs):
            t,z=r.ids(pair)
            key=t,int(r.groups[z])
            if key not in known:
                v=r.record(t,z)
                known[key]=len(orders),len(v)
                orders.extend(v)
            family[i]=(t,z,*known[key])
        self.packet_bytes+=scales.nbytes+len(orders)+overrides.nbytes
        return family,np.frombuffer(orders if orders else b'\0','u1'),scales,ends,overrides

    def apply(self,op,sub,image,back,lines):
        for (base,packet,native),(ptr,voxel,w) in zip(op.time_slabs,op.slabs):
            arrays=(*self.shared,*packet,ptr,native,voxel,w,op.att,op.mask,image,lines,op.private)
            rc=self.fn(len(ptr)-1,self.width,base,sub,back,op.threads,op.nv,self.fwhm,*map(addr,arrays),len(op.pairs))
            if rc:raise ValueError(f'Saved timing decoder rejected LOR geometry ({rc})')


class TimedBackground:
    """Scale just the requested face block. All bins share one base expectation."""
    def __init__(self, blocks, weight, correct):
        self.blocks, self.weight, self.correct = blocks, weight, correct

    def __getitem__(self, key):
        values = self.blocks[key]
        if self.correct:
            return values*self.weight
        return values if self.weight > 0 else np.zeros_like(values)


class TimingRoutes:
    """Pack only the active detector bins of each time plane for rank zero."""
    def __init__(self,wire,store,observations,options):
        from exchange import Routes
        self.planes=[Routes(wire,store,y,defer_buffers=True,**kw) for y,kw in zip(observations,options)]
        mem=np.empty(max(p.mem_size for p in self.planes))
        if not wire.rank:
            rx=np.empty(max(p.maxwire for p in self.planes))
            buffer=np.empty(max(p.buffer_size for p in self.planes))
            incoming=[np.empty(max(sizes)) for sizes in zip(*(p.receive_sizes for p in self.planes))]
        for p in self.planes:
            p.mem=mem
            if not wire.rank:p.rx=rx;p.buffer=buffer;p.incoming=incoming
        self.width=len(self.planes)
        self.flip=np.arange(store.nf**2)//store.nf > np.arange(store.nf**2)%store.nf
        self.timing=store.timing
        self.unsupported_psf=[];self.zero_primary=[];self.zero_scatter=[]

    def bytes(self,rank):
        sizes=np.zeros(8,dtype=np.int64)
        for route in self.planes:
            links=route.local if rank else [l for peer,items in route.peers.items() if peer for l in items]
            for link in links:sizes[link.sub]+=link.count*8
        return sizes.tolist()

    def start(self,sub):
        for p in self.planes:p.tx.fill(0.)

    def project(self,op,sub,image,back,rect):
        lines=np.zeros((self.width,len(op.pairs)))
        if not back:
            tick=perf_counter()
            self.timing.apply(op,sub,image,False,lines)
            elapsed=perf_counter()-tick
        original=op.line
        try:
            for t,p in enumerate(self.planes):
                p.clear_tiles(sub)
                if back:p.unpack(sub)
                for reverse,bin_index in ((False,t),(True,self.width-1-t)):
                    ptrs=np.where(self.flip==reverse,p.ptr,np.uintp(0))
                    if not ptrs.any():continue
                    op.line=original if back else lines[bin_index]
                    op.response(sub,back,ptrs,rect)
                    if back:lines[bin_index]+=original
                if not back:
                    off=0
                    for link in p.local:
                        if link.sub==sub:
                            p.tx[off:off+link.count]+=link.extract(p.tiles[link.t])
                            off+=link.count
        finally:op.line=original
        if back:
            tick=perf_counter()
            self.timing.apply(op,sub,image,True,lines)
            elapsed=perf_counter()-tick
        return elapsed

    def exchange(self,sub):
        handles=[None]*self.width
        tick=perf_counter()
        if self.planes[0].wire.rank:
            # All local predictions can leave immediately. The master reuses its
            # receive workspace plane by plane before returning the measured ratios.
            handles=[p.wire.send_prediction(p.tx[:sum(l.count for l in p.local if l.sub==sub)]) for p in self.planes]
        for p,handle in zip(self.planes,handles):
            p.post_predictions(sub)
            p.exchange(sub,packed=True,send_handle=handle)
        self.phaseTimes={k:sum(p.phaseTimes[k] for p in self.planes) for k in self.planes[0].phaseTimes}
        if self.planes[0].wire.rank:self.workerSendStart=tick
        if self.planes[0].unsupported_psf:
            rows=[p.unsupported_psf[-1] for p in self.planes]
            self.unsupported_psf.append((sub,sum(r[1] for r in rows),sum(r[2] for r in rows)))
        if self.planes[0].zero_primary:
            rows=[p.zero_primary[-1] for p in self.planes]
            self.zero_primary.append(dict(subset=sub+1,bins=sum(r['bins'] for r in rows),
                                     observationsOverExposure=sum(r['observationsOverExposure'] for r in rows)))
        if self.planes[0].zero_scatter:
            self.zero_scatter.append(dict(subset=sub+1,omitted=sum(p.zero_scatter[-1]['omitted'] for p in self.planes)))


def stack_path(folder,key):
    return folder/('tof-%04d-%04d.npy'%key)


def publish_planes(folder,key,marginal,expected,model,width,timing_mean,writer=None):
    """Condition the existing v106 timing draws on the independently acquired pair counts."""
    from miphys_count_statistics_v96 import rng
    poisson=model['settings']['poisson']
    measured=np.zeros_like(marginal)
    saves=np.empty((width,*marginal.shape),dtype=marginal.dtype)
    checksum=hashlib.sha256()
    positive=0
    total=np.zeros_like(expected)
    values=[]
    for t in range(width):
        mu=np.ascontiguousarray(timing_mean(t))
        if not np.isfinite(mu).all() or np.any(mu<0):raise ValueError('Invalid expected TOF counts')
        values.append(mu)
    # Accumulate from the tails before drawing. The last supported bin at each
    # detector pair gets probability one, even when later tail bins are exactly zero.
    for mu in reversed(values):
        total+=mu
        if poisson:np.divide(mu,total,out=mu,where=total>0)
    if not np.allclose(total,expected,rtol=2e-10,atol=1e-300) or np.any((marginal>0)&(total==0)):
        raise ValueError(f'Saved timing expectation differs from the independent scalar projection on faces {key}')
    unassigned=marginal.copy() if poisson else None
    for t,mu in enumerate(values):
        if poisson:
            draw=rng(model['settings']['seed'],'tof-v106:%d:%d:%d'%(*key,t)).binomial(unassigned,mu)
            unassigned-=draw
        else:draw=mu
        measured+=draw
        saves[t]=draw
        checksum.update(memoryview(draw).cast('B'))
        positive+=int(np.count_nonzero(draw))
    if writer is None:
        np.save(stack_path(folder,key),saves,allow_pickle=False)
    else:
        writer.save(stack_path(folder,key).name,saves)
    del saves
    if poisson and not np.array_equal(measured,marginal):raise ValueError('Sampled TOF counts did not close exactly')
    if not poisson and not np.allclose(measured,marginal,rtol=2e-10,atol=1e-300):raise ValueError('Expected TOF counts did not close')
    return checksum.hexdigest(),positive,float(np.max(np.abs(total-expected))),float(np.max(np.abs(measured-marginal)))


class SparseCounts:
    def __init__(self,y):
        self.shape=y.shape
        self.size=y.size
        self.index=np.flatnonzero(y).astype(np.intp,copy=False)
        self.value=y.ravel()[self.index]

    def __array__(self,dtype=None,copy=None):
        y=np.zeros(self.shape,dtype=dtype or self.value.dtype)
        y.flat[self.index]=self.value
        return y

    def __gt__(self,value):
        return np.asarray(self)>value


class SavedPlanes:
    def __init__(self,folder,manifest,unblurred):
        self.width=manifest['identity']['timing']['model']['settings']['binCount']+2
        self.folder=folder
        self.packed='timingIndexSha256' in manifest
        self.model=manifest['physicalCounts']
        self.planes=[{} for _ in range(self.width)]
        self.support=[{} for _ in self.planes] if unblurred else None
        self.peak=0.
        self.positive=0

    def read(self,entry,original):
        key=tuple(entry['faces'])
        if self.packed:
            from miphys_array_store_v150 import load
            stack=load(stack_path(self.folder/'timing',key),allow_pickle=False)
        else:
            stack=np.load(stack_path(self.folder,key),allow_pickle=False)
        if stack.dtype!=original.dtype or stack.shape!=(self.width,*original.shape) or not stack.flags.c_contiguous:
            raise ValueError(f'Invalid timing layout on faces {key}')
        total=np.zeros_like(original)
        checksum=hashlib.sha256()
        if self.support is not None:
            from detector_support import timed_support
            flags=timed_support(self.folder,key)
            if (flags.shape!=(self.width,(total.size+7)//8) or flags.dtype!=np.uint8 or
                    hashlib.sha256(flags).hexdigest()!=entry['tofIdealSupportSha256']):
                raise ValueError('Invalid saved ideal timing support')
        for t,y in enumerate(stack):
            if np.any(y<0) or not np.isfinite(y).all():raise ValueError(f'Invalid TOF counts on faces {key}, bin {t}')
            checksum.update(memoryview(y).cast('B'))
            total+=y
            if self.support is not None:
                self.support[t][key]=np.unpackbits(flags[t],count=total.size).reshape(total.shape).view(bool)
            rate=np.divide(y,self.model['exposureSeconds'])
            n=int(np.count_nonzero(rate))
            self.positive+=n
            self.planes[t][key]=SparseCounts(rate) if n*2<rate.size else rate
        if checksum.hexdigest()!=entry['tofSha256']:raise ValueError(f'Saved TOF counts changed on faces {key}')
        same=np.array_equal(total,original) if self.model['poisson'] else np.allclose(total,original,rtol=2e-10,atol=1e-300)
        if not same:raise ValueError(f'Saved timing bins do not recover measured pair counts on faces {key}')
        self.peak=max(self.peak,float(np.max(np.abs(original-total))))


class AcquisitionPlanes:
    """Stream all timing planes of one face pair to the writer before advancing."""
    def __init__(self,w,tiles,nf,pos):
        from acquire import packets,SPARSE
        self.pos=pos;self.nf=nf;self.w=w
        self.sources={}
        meta=[]
        for t,plane in enumerate(tiles):
            header,arrays=packets(plane)
            for h,view in zip(header,arrays):
                a,b=divmod(h[0],nf)
                self.sources[tuple(sorted((a,b))),t,h[0]]=view
                meta.append((t,h))
        self.routes={}
        def register(peer,header):
            for t,h in header:
                a,b=divmod(h[0],nf)
                self.routes.setdefault((tuple(sorted((a,b))),t),[]).append((peer,h))
        if w.rank:
            w.tell(json.dumps(meta).encode(),0)
            register(w.rank,meta)
            for key,t in sorted(self.routes):
                for _,h in self.routes[key,t]:
                    v=self.sources.pop((key,t,h[0]))
                    if h[-1]:
                        payload=np.empty(h[-1],dtype=SPARSE)
                        idx=np.flatnonzero(v);payload['index']=idx;payload['value']=v.flat[idx]
                    else:payload=np.ascontiguousarray(v)
                    w.transfer(payload,0,True)
        else:
            register(0,meta)
            for peer in range(1,w.size):register(peer,json.loads(w.hear(peer).tobytes()))

    def plane(self,key,t):
        from acquire import SPARSE
        out=np.zeros((self.pos,self.pos))
        for peer,h in self.routes.pop((key,t),[]):
            tile,r,c,height,width,count=h
            a,b=divmod(tile,self.nf)
            i,j=r-a*self.pos,c-b*self.pos
            target=(out if a<b else out.T)[i:i+height,j:j+width]
            if target.shape!=(height,width):raise ValueError('Timing tile exceeds detector face')
            if peer==0:target+=self.sources.pop((key,t,tile))
            elif count:
                payload=np.empty(count,dtype=SPARSE)
                self.w.transfer(payload,peer,False)
                idx=payload['index'];target.flat[idx]=target.flat[idx]+payload['value']
            else:
                payload=np.empty((height,width))
                self.w.transfer(payload,peer,False)
                target+=payload
        return out
