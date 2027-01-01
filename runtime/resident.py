"""Rank-owned AB6 data. Each call binds a new operator and new masks."""
import hashlib
import os
import socket
import resource
import time
from collections import Counter
from types import SimpleNamespace
import numpy as np
from forward import addr,read_tables
from inputs import VECTOR_IO,load_geometry,pair_data
from operator3 import Operator,Coefficients
from plan import digest
from ram_scanner import read


def require(ok,message):
    if not ok:raise ValueError(message)


def readonly(arrays):
    for x in arrays:x.flags.writeable=False
    return arrays


class Session:
    def __init__(self,rank,job):
        self.rank,self.job=rank,job
        self.lookup=self.pairs=self.factors=self.owner=self.slabs=self.raw=None
        self.operators={}  # angular CSR variants keyed by attenuation and timing
        self.weights={}
        self.times={}
        self.stats=Counter()
        self.store=None

    def begin(self,name):
        require(self.store is None,'Stage did not close')
        self.name=name
        self.tick=time.monotonic()
        self.prior=self.stats.copy()
        self.bytes=VECTOR_IO['bytes']

    def tables(self,plan,st):
        from site_math import subset_schedule
        j=self.job
        subset_schedule(st['r']['iterations'], st['subsets'])
        require(plan['geometryManifestSha256']==j['geometrySha'] and
                plan['responseManifestSha256']==j['responseSha'] and
                str(st['acq'])==j['acquisition'] and hashlib.sha256(read(st['acq']/'request.json')).hexdigest()==j['acquisitionSha'] and
                st['factor']==1 and st['start']==0 and
                list(st['shape'])==j['shape'],
                'Frozen acquisition, scanner or grid changed')
        if st['direct'] or st.get('directionalComparison'):return None
        if self.lookup is None:
            self.lookup=read_tables(plan,st['cm'])
            readonly(self.lookup.values())
            self.stats['tableLoads']+=1
        return self.lookup

    def timing(self,st,plan,args):
        # Only the matrix operation changes when switching angular rows
        # off. The nominal ray packets and timing geometry stay identical.
        angular='angularWeights' in plan
        if angular not in self.times:
            from tof import TimingGeometry
            Timing=TimingGeometry
            if angular:
                from angular_rows import AngularTiming
                class Timing(AngularTiming):
                    def apply(self,op,*args):
                        method=AngularTiming.apply if hasattr(op,'angular_tof') else TimingGeometry.apply
                        return method(self,op,*args)
            t=Timing(st,plan,args.build,args.rank)
            original=t.packet
            packets={}
            def packet(chunk,first,pairs):
                key=(chunk,first,len(pairs))
                if key not in packets:
                    packets[key]=original(chunk,first,pairs)
                    self.stats['timingPackets']+=1
                return packets[key]
            t.packet=packet
            self.times[angular]=t
        return self.times[angular]

    def angular(self,s,att):
        # Nominal attenuation and signed timing must precede destination merging.
        from miphys_angular_weights import read_span, matrices
        from scipy.sparse import csr_matrix,vstack
        st=s.st
        key=(att is not None, bool(s.timing))
        if key in self.operators:return self.operators[key]
        if self.raw is None:
            self.raw=[]
            for seg,first,n,offset in s.group_segments[0]:
                ci=seg['chunk']
                data=read_span(st['weightRoot'],ci,first,first+n,st['angularInventory']['chunks'][ci])
                self.raw.append(readonly(data))
                self.stats['angularBytes']+=sum(x.nbytes for x in data)
            self.stats['angularLoads']+=1
        parts=[];keys=[]
        for data,(seg,first,n,off) in zip(self.raw,s.group_segments[0]):
            pairs=self.pairs[off:off+n]
            kernel=s.timing.conditional(seg['chunk'],first,pairs) if s.timing else None
            dst,scalar,planes=matrices(data,s.nv,st['scale'],1. if att is None else att[off:off+n],
                                st['shape'],0,1,kernel,s.timing.width if s.timing else 1)
            parts.append([scalar,*planes]);keys.append(dst)
        unique,inv=np.unique(np.concatenate(keys),return_inverse=True)
        nd=st['n']
        if not len(unique):unique=np.asarray([int(pairs[0,0])*nd+int(pairs[0,1])],'<u8')
        dest=np.column_stack((unique//nd,unique%nd)).astype('<u4')
        merge=csr_matrix((np.ones(len(inv)),(inv,np.arange(len(inv)))),shape=(len(unique),len(inv)))
        planes=[(merge@vstack(m,format='csr')).tocsr() for m in zip(*parts)]
        m=planes[0]
        values=(dest,[(m.indptr.astype('<u8'),m.indices.astype('<u4'),m.data)],planes[1:])
        self.operators[key]=values
        self.stats['angularBindings']+=1
        return values

    def make_operator(self,s,pairs):
        st=s.st
        key=hashlib.sha256(pairs).digest() if not s.direct else None
        op=Operator(s.kernel,pairs,s.plan['dimensions'],st['shape'],1,s.workspace,
                    direct=s.direct,endpoints=self.weights.get(key))
        op.timing=s.timing
        op.time_slabs=[]
        if s.direct:
            from combined_detector import fill_direct_weights
            fill_direct_weights(st,pairs,op.factors)
            op.k.direct_support(len(pairs),s.nf,s.pos,*map(addr,(pairs,op.factors,op.mask,op.mass,op.rect)))
        else:
            if key not in self.weights:
                c=Coefficients(op.k,s.plan,s.tables,None,'compute',s.args.build/'miphys_osem.so',1)
                for a in range(0,len(pairs),32768):
                    b=min(a+32768,len(pairs))
                    c.fill(a,b,pairs[a:b],op.wa[a:b],op.wb[a:b])
                require(c.built==len(pairs),'Incomplete #12 response')
                self.weights[key]=readonly((op.wa,op.wb))
                self.stats['endpointPairsBuilt']+=c.built
                s.io['coefficientsComputed']=c.built
                s.io['coefficientComputeSeconds']=c.prepare_s
            # Detector calibration is recipe-specific. Never mutate shared weights.
            if st.get('crystalChannels') is not None:
                op.wa,op.wb=op.wa.copy(),op.wb.copy()
                op.k.scale_channels(len(pairs),1,*map(addr,(pairs,op.nb,st['crystalChannels'],op.wa,op.wb)))
            op.prepare_support()
        return op

    def attach(self,s):
        require(self.store is None and s.mode=='ultrafast' and not s.fly and
                not s.args.cache and s.args.threads==1 and s.args.rank==self.rank,'Wrong rank or mode')
        self.store=s
        st=s.st;segs=s.group_segments[0]
        key=(s.lo,s.hi,st['scale'],tuple((a['path'],a['sha256'],b,c,d) for a,b,c,d in segs))
        if self.pairs is None:
            self.owner=key
            self.pairs=pair_data(segs,s.hi-s.lo)
            self.pairs.flags.writeable=False
            self.stats['pairLoads']+=1
        require(self.owner==key,'Changed rank ownership')
        att=None
        if st['attenuation']:
            root,am,tasks=st['attenuation']
            require(str(root)==self.job['factorRoot'] and digest(root/'manifest.json')==self.job['factorSha'],
                    'Attenuation identity changed')
            if self.factors is None:
                self.factors=np.empty(len(self.pairs),dtype='<f8')
                load_geometry(st,segs,SimpleNamespace(att=self.factors),scalar_only=True)
                self.factors.flags.writeable=False
                self.stats['attenuationLoads']+=1
            att=self.factors
        if s.angular_rows:
            pairs,slabs,times=self.angular(s,att)
        else:
            pairs,slabs=self.pairs,self.slabs
        op=self.make_operator(s,pairs)
        if s.angular_rows:op.angular_tof=times
        elif att is not None:op.att=att
        if slabs is None:
            info=load_geometry(st,segs,op,load_attenuation=False)
            require(sum(len(p)-1 for p,_,_ in op.slabs)==s.hi-s.lo,'Invalid rank coverage')
            self.slabs=tuple(readonly(x) for x in op.slabs)
            self.stats['geometryLoads']+=1
            self.stats['geometryBytes']+=info['rawGeometryPayloadBytes']
            s.io['geometryPayloadBytes']=info['rawGeometryPayloadBytes']
            s.io['geometryLoads']=1
        else:
            # Use stage-local support pointers even if the CSR never changes.
            first=0;idx=0
            for ptr,v,w in slabs:
                n=len(ptr)-1
                if op.k.geo_add(op.geo,first,n,1,*map(addr,(ptr,v,w,op.mask[first:]))):
                    raise MemoryError('Geometry binding failed')
                op.slabs.append((ptr,v,w))
                if s.timing and not s.angular_rows:
                    while first>=segs[idx][3]+segs[idx][2]:idx+=1
                    seg,a,count,offset=segs[idx]
                    require(first+n<=offset+count,'Timing span crosses geometry chunk')
                    pkt=s.timing.packet(seg['chunk'],a+first-offset,pairs[first:first+n])
                    op.time_slabs.append((first,pkt,v))
                first+=n
            require(first==len(pairs),'Invalid resident span')
        s.operators[0]=op
        s.io['scannerReadBytes']=VECTOR_IO['bytes']-self.bytes
        return op

    def finish(self):
        s=self.store
        require(s is not None,'Stage skipped projector')
        delta=self.stats-self.prior
        for key in ('geometryLoads','angularLoads','pairLoads','attenuationLoads','tableLoads'):
            require(self.stats[key]<=1,'Repeated load '+key)
        extra=VECTOR_IO['bytes']-self.bytes
        require(extra==s.io['scannerReadBytes'] and (extra==0 or any(delta[k] for k in
                ('geometryLoads','pairLoads','attenuationLoads'))),'Unexpected scanner reads')
        rec={k:delta[k] for k in ('pairLoads','geometryLoads','geometryBytes','angularLoads','angularBytes',
                                 'angularBindings','timingPackets','tableLoads','endpointPairsBuilt','attenuationLoads')}
        rec.update(stage=self.name,rank=self.rank,host=socket.gethostname(),pid=os.getpid(),lo=s.lo,hi=s.hi,
                   scannerVectorBytes=extra,peakRankGiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                   seconds=time.monotonic()-self.tick)
        self.store=None
        return rec
