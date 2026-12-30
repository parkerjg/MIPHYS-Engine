"""Bind the build-time v313 weights to each AB6 worker's own nominal LORs."""
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from forward import addr
from miphys_angular_weights import cache_identity, committed, matrices, read_span
from operator3 import Coefficients, Operator
from plan import digest
from tof import TimingGeometry


def configure(st,plan,acquiring):
    root,identity=cache_identity(st['q'],st['base'])
    receipt=json.loads((st['acq']/'angular-weights.json').read_text())
    if (receipt!=plan.get('angularWeights') or receipt['cacheKey']!=root.name or
            Path(receipt['root'])!=root or digest(root/'manifest.json')!=receipt['manifestSha256'] or
            receipt['materialMapSha256']!=identity['model']['materialMap']['sha256']):
        raise ValueError('The selected material-angular cache differs from the acquisition')
    st['weightRoot']=root
    st['angularInventory']=committed(root,identity,st['m']['chunks'])
    st['applyAngularRows']=acquiring or bool(st['r']['corrections'].get('nonCollinearity'))


class AngularTiming(TimingGeometry):
    def conditional(self,ci,first,pairs):
        family,orders,scales,ends,overrides=self.packet(ci,first,pairs)
        xh,zh,xt,zt,axes,grid,bore,emission,offset,edges=self.shared
        # project311 and timing311 are exported by the same native build.
        fn=self.decoder
        def kernel(row,v):
            t,z,at,n=map(int,family[row]);a,b=map(int,ends[row:row+2]);v=np.ascontiguousarray(v,dtype='<u4')
            prob=np.empty((len(v),self.width))
            rc=fn(addr(xh[t]),addr(zh[z]),addr(xt),addr(zt),addr(axes),addr(orders[at:]),n,addr(scales[row]),
                  addr(grid),addr(overrides[a:b]),b-a,addr(bore[t]),addr(emission),addr(offset),addr(v),len(v),
                  addr(edges),self.width,self.fwhm,addr(prob))
            if rc:raise ValueError(f'Angular nominal LOR timing decoder returned {rc}')
            return prob
        return kernel

    def __init__(self,st,plan,build,rank):
        super().__init__(st,plan,build,rank)
        self.decoder=ct.CDLL(str(build/'tof311.so')).timing311
        p,u=ct.c_void_p,ct.c_uint32
        self.decoder.argtypes=[p]*6+[ct.c_uint64,p,p,p,u,p,p,p,p,u,p,u,ct.c_double,p]
        self.decoder.restype=ct.c_int

    def apply(self,op,sub,image,back,lines):
        for t,m in enumerate(op.angular_tof):
            if back:op.private[0]+=m.T@np.where(op.mask & (1<<sub),lines[t],0.)
            else:lines[t]=m@image


def transmission(st,ci,first,count):
    if not st['attenuation']:return 1.
    from inputs import vector
    folder,manifest,tasks=st['attenuation']
    values=np.full(count,np.nan)
    for i,t in enumerate(tasks):
        if t['chunk']!=ci:continue
        a=t['begin'];b=a+t['count'];lo,hi=max(a,first),min(b,first+count)
        if lo>=hi:continue
        name=f'factors/{i:06d}.f64'
        arr=vector(folder/name,'<f8',hi-lo,lo-a)
        if lo==a and hi==b:
            import hashlib
            if hashlib.sha256(arr).hexdigest()!=manifest['files'][name]['sha256']:
                raise ValueError('Angular nominal LOR attenuation checksum mismatch')
        values[lo-first:hi-first]=arr
    if not np.isfinite(values).all() or (values<0).any() or (values>1).any():raise ValueError('Invalid angular nominal LOR attenuation')
    return values


def load_group(store,index):
    from scipy.sparse import csr_matrix, vstack
    from inputs import VECTOR_IO,vector
    resident=store.mode=='ultrafast'
    if resident and index in store.operators:return store.operators[index]
    start=perf_counter();st=store.st;plan=store.plan
    n=st['n'];cfg=st['m']['configuration'];segs=store.group_segments[index]
    parts=[];keys=[];read_bytes=0;entries=0;before=VECTOR_IO.copy()
    for s,first,count,_ in segs:
        ci=s['chunk'];r=st['angularInventory']['chunks'][ci];root=st['weightRoot']
        data=read_span(root,ci,first,first+count,r)
        read_bytes+=sum(a.nbytes for a in data);entries+=len(data[-1])
        att=transmission(st,ci,first,count)
        pairs=vector(s['path'],'<u4',2*count,2*first).reshape(-1,2)
        kernel=store.timing.conditional(ci,first,pairs) if store.timing else None
        dest,scalar,time=matrices(data,int(np.prod(cfg['grid'])),st['scale'],att,st['shape'],st['start'],st['factor'],
                                  kernel,store.timing.width if store.timing else 1)
        parts.append([scalar,*time]);keys.append(dest)
        fallback=int(pairs[0,0])*n+int(pairs[0,1])
        del data
    all_keys=np.concatenate(keys)
    unique,inv=np.unique(all_keys,return_inverse=True)
    if not len(unique):unique=np.array([fallback],dtype='<u8')
    pairs=np.column_stack((unique//n,unique%n)).astype('<u4')
    merge=csr_matrix((np.ones(len(inv)),(inv,np.arange(len(inv)))),shape=(len(unique),len(inv)))
    op=Operator(store.kernel,pairs,plan['dimensions'],st['shape'],store.args.threads,store.workspace,direct=store.direct)
    op.timing=store.timing
    if store.direct:
        from combined_detector import fill_direct_weights
        fill_direct_weights(st,pairs,op.factors)
        op.k.direct_support(len(pairs),store.nf,store.pos,*map(addr,(pairs,op.factors,op.mask,op.mass,op.rect)))
    else:
        coef=Coefficients(op.k,plan,store.tables,None,'compute',store.args.build/'miphys_osem.so',op.threads)
        for a in range(0,len(pairs),4096):
            b=min(a+4096,len(pairs));coef.fill(a,b,pairs[a:b],op.wa[a:b],op.wb[a:b])
        if st.get('crystalChannels') is not None:
            op.k.scale_channels(len(pairs),op.threads,*map(addr,(pairs,op.nb,st['crystalChannels'],op.wa,op.wb)))
        op.prepare_support()
        store.io['coefficientsComputed']+=coef.built;store.io['coefficientComputeSeconds']+=coef.prepare_s
    planes=[(merge@vstack(items,format='csr')).tocsr() for items in zip(*parts)]
    scalar=planes[0]
    op.geometry_add(0,scalar.indptr.astype('<u8'),scalar.indices.astype('<u4'),scalar.data)
    op.angular_tof=planes[1:]
    if resident:store.operators[index]=op
    store.io['geometryLoads']+=1;store.io['geometryEntriesRead']+=entries
    store.io['geometryPayloadBytes']+=read_bytes;store.io['scannerReadBytes']+=read_bytes+VECTOR_IO['bytes']-before['bytes']
    store.io['scannerReadCalls']+=5*len(segs)+VECTOR_IO['calls']-before['calls']
    store.io['loadSeconds']+=perf_counter()-start
    return op
