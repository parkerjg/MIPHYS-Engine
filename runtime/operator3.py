import ctypes as C
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from forward import addr, neighbors, TYPES
from psf_cache import intervals, filename, read_block, write_block, identity, jsonbytes, cache_dir

P,I,U=C.c_void_p,C.c_int,C.c_uint64
clock=time.perf_counter

class Kernel:
    def __init__(self,path):
        self.lib=k=C.CDLL(str(path))
        k.prepare9.argtypes=[U]+[I]*8+[P]*12+[C.POINTER(I)]
        k.direct_response.argtypes=[I]*6+[P]*6
        k.direct_response.restype=None
        k.direct_support.argtypes=[I]*3+[P]*5
        k.direct_support.restype=None
        k.rate_mass.argtypes=[I]*4+[P]*7
        k.rate_mass.restype=None
        k.scale_channels.argtypes=[I,I,P,P,P,P,P]
        k.scale_channels.restype=None
        k.support.argtypes=[I]*4+[P]*7
        k.response_forward.argtypes=[I]*5+[P]*9
        k.response_back.argtypes=[I]*6+[P]*8
        for f in (k.support,k.response_forward,k.response_back): f.restype=None
        k.geo_new.restype=P
        k.geo_add.argtypes=[P,C.c_uint32,I,I]+[P]*4
        k.geo_apply.argtypes=[P,I,I,I,U]+[P]*4
        k.geo_reduce.argtypes=[I,U,P,P];k.geo_reduce.restype=None
        k.geo_bytes.argtypes=[P];k.geo_bytes.restype=U
        k.geo_free.argtypes=[P];k.geo_free.restype=None

class Operator:
    def __init__(self,k,pairs,dim,shape,threads,workspace=None,saved_mask=None,direct=False,endpoints=None):
        self.k=k.lib;self.pairs=pairs; self.threads=threads; self.shape=tuple(shape)
        f,t,z=[dim[x] for x in ('faces','tangential','axial')]
        self.nz=z;self.nf=f;self.pos=t*z;self.n=f*t*z;self.nv=int(np.prod(shape))
        if len(pairs)>=2**31 or self.nv>=2**32 or len(pairs)==0:raise ValueError('Local native index range')
        if (np.any(pairs[:,0]>=pairs[:,1]) or pairs.max()>=self.n or
            np.any(pairs[1:,0]<pairs[:-1,0]) or
            np.any((pairs[1:,0]==pairs[:-1,0])&(pairs[1:,1]<=pairs[:-1,1]))):
            raise ValueError('Expected canonical first-detector ordered LORs')
        self.nb=workspace[0] if workspace else neighbors(f,t,z)
        self.start=None if direct else np.r_[0,np.cumsum(np.bincount(pairs[:,0],minlength=self.n))].astype('i4')
        self.fly=None
        self.att=np.ones(len(pairs));self.line=np.zeros(len(pairs))
        self.direct=direct
        if direct:
            if np.any(pairs[:,0]//self.pos==pairs[:,1]//self.pos):
                raise ValueError('Geometric detector readout requires inter-face LORs')
            self.factors=np.ones(len(pairs))
        elif endpoints is not None:
            self.wa,self.wb=endpoints
        else:
            self.wa=np.empty((len(pairs),81));self.wb=np.empty_like(self.wa)
        self.mask=np.zeros(len(pairs),'u1') if saved_mask is None else saved_mask
        self.mass=np.zeros((8,len(pairs))) if saved_mask is None else None
        self.rect=np.full((f*f,4),-1,'i4')
        self.private,self.correction=workspace[1:] if workspace else (np.empty((threads,self.nv)),np.empty(self.nv))
        self.geo=self.k.geo_new()
        if not self.geo:raise MemoryError('Cannot allocate geometry store')
        self.slabs=[]

    def coefficients(self,plan,ranges,tables,dim,cache,mode,library,subset=None,channels=None):
        source=Coefficients(self.k,plan,tables,cache,mode,library,self.threads)
        def fill(a,b,pairs,left,right):
            source.fill(a,b,pairs,left,right)
            if channels is not None:
                self.k.scale_channels(len(pairs), self.threads, *map(addr,(pairs,self.nb,channels,left,right)))
        for a,b in source.blocks(*ranges):
            seg=slice(a-ranges[0],b-ranges[0])
            if subset is None or mode!='compute':
                fill(a,b,self.pairs[seg],self.wa[seg],self.wb[seg])
                continue
            # Gather small active batches. The response kernels ignore all inactive rows.
            active=np.flatnonzero(self.mask[seg] & (1<<subset))+seg.start
            for j in range(0,len(active),4096):
                idx=active[j:j+4096]
                left=np.empty((len(idx),81));right=np.empty_like(left)
                fill(0,len(idx),self.pairs[idx],left,right)
                self.wa[idx]=left;self.wb[idx]=right
        self.prepare_support()
        return source.receipt()

    def prepare_support(self):
        if self.mass is not None:
            self.k.support(len(self.pairs),self.nf,self.pos,self.threads,
                           *map(addr,(self.pairs,self.nb,self.wa,self.wb,self.mask,self.mass,self.rect)))

    def geometry_add(self,first,ptr,v,w):
        if len(v)!=len(w) or ptr[0]!=0 or ptr[-1]!=len(v) or np.any(ptr[1:]<ptr[:-1]) or np.any(v>=self.nv) or np.any(~np.isfinite(w)) or np.any(w<0):raise ValueError('Invalid resident geometry')
        if (ptr.dtype!=np.dtype('uint64') or v.dtype!=np.dtype('uint32') or w.dtype!=np.dtype('float64')
            or any(not a.flags.c_contiguous for a in (ptr,v,w))):raise ValueError('Unexpected native CSR layout')
        self.slabs.append((ptr,v,w))
        if self.k.geo_add(self.geo,first,len(ptr)-1,self.threads,*map(addr,(ptr,v,w,self.mask[first:]))):raise ValueError('Geometry allocation failed')

    def geometry(self,x,sub,back):
        if self.fly is not None:
            if back==2:return self.fly.project(self,1,sub,x,self.private[0])
            if back:raise RuntimeError('Use the fused sensitivity operation')
            return self.fly.project(self,0,sub,x,self.line)
        out=self.correction if back else self.line
        if not back:out.fill(0.)
        if self.k.geo_apply(self.geo,sub,back,self.threads,self.nv,*map(addr,(self.att,x,out,self.private))):raise RuntimeError('Resident geometry application failed')
        return out

    def response(self,sub,back,ptrs,rect=None):
        if rect is None:rect=self.rect
        if self.direct:
            self.k.direct_response(len(self.pairs),self.nf,self.pos,sub,back,self.threads,
                                   *map(addr,(self.pairs,self.factors,self.mask,ptrs,rect,self.line)))
            return
        if back:
            self.k.response_back(len(self.pairs),self.nf,self.pos,self.nz,sub,self.threads,*map(addr,(self.pairs,self.nb,self.mask,self.wa,self.wb,ptrs,rect,self.line)))
        else:
            self.k.response_forward(self.n,self.pos,self.nz,sub,self.threads,*map(addr,(self.pairs,self.start,self.nb,self.mask,self.wa,self.wb,self.line,ptrs,rect)))

    def release_geometry(self):
        self.k.geo_free(self.geo)
        self.geo=self.k.geo_new()
        if not self.geo:raise MemoryError('Cannot reset geometry store')
        self.slabs.clear()

    def __del__(self):
        if getattr(self,'geo',None):self.k.geo_free(self.geo)

class Coefficients:
    """Shared startup and scanner-cache reader/writer. Each committed block is atomic."""
    def __init__(self,native,plan,tables,cache,mode,library,threads):
        self.start=clock();self.native=native;self.plan=plan;self.t=tables;self.mode=mode
        self.threads=threads;self.capacity=4*int(np.diff(tables['table_ptr']).max())
        self.stats=np.empty((threads,8));self.built=self.read=self.written=0
        self.prepare_s=self.read_s=self.write_s=0.
        self.folder=None
        if mode!='compute':
            self.folder=cache_dir(cache,plan);self.key=self.folder.name
            meta=self.folder/'identity.json';doc=identity(plan)
            if mode=='build':
                self.folder.mkdir(parents=True,exist_ok=True)
                if not meta.exists():
                    from tempfile import NamedTemporaryFile
                    with NamedTemporaryFile(dir=self.folder,delete=False) as tmp:tmp.write(jsonbytes(doc))
                    Path(tmp.name).replace(meta)
                self.binary=hashlib.sha256(Path(library).read_bytes()).hexdigest()
            if json.loads(meta.read_text())!=doc:raise ValueError('Cache identity mismatch')
    def blocks(self,lo,hi):
        for part in self.plan['parts']:
            if part['lo']>=hi or part['hi']<=lo:continue
            for a,b in intervals(part):
                x,y=max(lo,a),min(hi,b)
                if x>=y:continue
                if self.folder and (x!=a or y!=b):raise ValueError('Persistent cache block crosses rank boundary')
                yield x,y
    def fill(self,a,b,pairs,wa,wb):
        path=self.folder/filename(a,b) if self.folder else None
        tick=clock()
        if path and (self.mode=='reuse' or path.exists()):
            read_block(path,a,b,pairs,wa,wb,self.key);self.read_s+=clock()-tick;self.read+=wa.nbytes+wb.nbytes
            return
        d=self.plan['dimensions'];t=self.t;team=I()
        args=[pairs]+[t[k] for k in TYPES]+[wa,wb,self.stats]
        rc=self.native.prepare9(len(pairs),d['faces'],d['tangential'],d['axial'],d['entryGrid'],len(t['polar']),len(t['azimuth']),self.capacity,self.threads,*map(addr,args),C.byref(team))
        if rc or team.value!=self.threads or int(self.stats[:,7].sum())!=len(pairs):raise RuntimeError('Coefficient generation failed')
        self.prepare_s+=clock()-tick;self.built+=len(pairs)
        if path:
            tick=clock();write_block(path,a,b,pairs,wa,wb,self.key,self.stats.sum(axis=0),self.binary)
            self.write_s+=clock()-tick;self.written+=wa.nbytes+wb.nbytes
    def receipt(self):
        return dict(coefficientSetupSeconds=clock()-self.start,computeSeconds=self.prepare_s,readSeconds=self.read_s,writeSeconds=self.write_s,
                    calculatedLORs=self.built,loadedBytes=self.read,storedBytes=self.written)
