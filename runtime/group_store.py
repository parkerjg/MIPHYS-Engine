"""Persistent rank state shared by the resident and grouped execution paths."""
import hashlib
from time import perf_counter
import numpy as np
from forward import neighbors,addr
from inputs import pair_data, load_geometry, VECTOR_IO

from operator3 import Operator

def segment_slice(segments, begin, end):
    result=[]
    for item,start,count,off in segments:
        lo,hi=max(begin,off),min(end,off+count)
        if lo<hi:result.append((item,start+lo-off,hi-lo,lo-begin))
    return result

def subset_segments(mask, segments, rows_per_block=256):
    """Keep contiguous file reads. Skip an entire raw span when no row reaches the subset."""
    result=[[] for _ in range(8)]
    for item,start,count,offset in segments:
        starts=np.arange(0,count,rows_per_block,dtype=np.int64)
        bits=np.bitwise_or.reduceat(mask[offset:offset+count],starts)
        for sub,output in enumerate(result):
            active=(bits & (1<<sub))!=0
            edges=np.flatnonzero(np.diff(np.r_[False,active,False]))
            for i,j in edges.reshape(-1,2):
                lo=int(starts[i]);hi=count if j==len(starts) else int(starts[j])
                output.append((item,start+lo,hi-lo,offset+lo))
    return result

class RankStore:
    def __init__(self,args,kernel,plan,st,tables,bounds,segments,layout,mode):
        self.session = getattr(args, 'session', None)
        self.args=args;self.kernel=kernel;self.plan=plan;self.st=st;self.tables=tables
        self.lo,self.hi=bounds
        self.mode=mode
        self.spans=[bounds] if mode=='ultrafast' else layout['groups']
        self.keep_endpoints=mode=='ultrafast' or layout['retainEndpoints']
        self.group_segments=[segment_slice(segments,a-self.lo,b-self.lo) for a,b in self.spans]
        dim=plan['dimensions'];self.nf=dim['faces'];self.pos=dim['tangential']*dim['axial']
        self.nv=int(np.prod(st['shape']))
        self.rect=np.full((self.nf*self.nf,4),-1,'i4')
        self.direct=bool(st.get('direct'))
        self.workspace=(None if self.direct else neighbors(self.nf,dim['tangential'],dim['axial']),
                        np.empty((args.threads,self.nv)),np.empty(self.nv))
        self.timing=None
        if mode=='onfly' and st.get('timed'):
            pass
        elif st.get('timed') and self.session is not None:
            self.timing=self.session.timing(st,plan,args)
        elif st.get('timed'):
            from tof import TimingGeometry
            if st.get('applyAngularRows'):
                from angular_rows import AngularTiming
                self.timing=AngularTiming(st,plan,args.build,args.rank)
            else:self.timing=TimingGeometry(st,plan,args.build,args.rank)
        self.angular_rows=bool(st.get('applyAngularRows'))
        if self.angular_rows and mode!='onfly':
            self.keep_endpoints=mode=='ultrafast'
        if st.get('d',{}).get('onFlyPairs') and mode!='onfly':
            raise ValueError('A detector pair plan has no saved geometry coefficients')
        self.fly=None
        if mode=='onfly':
            if (not self.keep_endpoints or args.threads!=1
                    or any(b-a>32768 for a,b in self.spans)):
                raise ValueError('On-the-fly requires grouped native directional reconstruction')
            from fly import Fly
            self.fly=Fly(kernel.lib,st,tables,plan)
            if st.get('timed'):self.timing=self.fly
        self.endpoints=self._shared_endpoints(getattr(args,'operator_cache',None))
        self.operators={}
        self.active=[]
        self.masks=[]
        self.io=dict(geometryLoads=0,geometryEntriesRead=0,geometryPayloadBytes=0,scannerReadBytes=0,
                     scannerReadCalls=0,coefficientReadBytes=0,coefficientsComputed=0,coefficientsReused=0,coefficientComputeSeconds=0.,coefficientReadSeconds=0.,geometryLoadSeconds=0.,loadSeconds=0.)
        if self.timing:self.io['decodedTimingPayloadBytes']=0
        self.accum=self.workspace[1][0] if args.threads==1 else self.workspace[2]
        self.kernel_lib=kernel.lib
        self.imageClears=0;self.imageSums=0
        self.keep_last=args.keep_last_group and mode=='conventional'
        self.held=None
        self.reusedGroups=0

    def _shared_endpoints(self,cache):
        """One rank's unscaled #12 weights, shared only inside this MPI batch."""
        if cache is None:return None
        # Angular redistribution can change the destination LORs. Crystal
        # normalization acts on assigned channels and scales the weights in place.
        if (self.fly is None or self.angular_rows or self.args.cache
                or self.st['q'].get('crystalModel') or self.st.get('crystalChannels') is not None
                or not self.plan.get('responseManifestSha256')):
            cache.pop('directionalEndpoints',None)
            return None
        # A #12-off comparison uses its own direct operator. Keep the endpoint
        # arrays for a subsequent matched recipe, without binding them here.
        if self.direct:return None
        key=(self.plan['geometryManifestSha256'],self.plan['responseManifestSha256'],
             tuple(sorted(self.plan['dimensions'].items())),tuple(map(tuple,self.spans)))
        if cache.get('directionalEndpoints',(None,))[0]!=key:
            cache['directionalEndpoints']=(key,{})
        return cache['directionalEndpoints'][1]

    def load(self,index,sub=None):
        if self.session is not None and index in self.operators:return self.operators[index]
        if self.session is not None:
            if index != 0 or sub is not None:
                raise RuntimeError('Unexpected first access to a batch operator')
            return self.session.attach(self)
        return self._load(index,sub)

    def _load(self,index,sub=None):
        if self.angular_rows and self.fly is not None:
            if index not in self.operators:self.operators[index]=self.fly.angular_operator(self,index)
            return self.operators[index]
        if self.angular_rows:
            from angular_rows import load_group
            return load_group(self,index)
        start=perf_counter()
        a,b=self.spans[index];segs=self.group_segments[index]
        op=self.operators.get(index)
        if op is not None and (self.mode=='ultrafast' or self.fly is not None):return op
        before=VECTOR_IO.copy()
        if op is None:
            pairs=pair_data(segs,b-a)
            saved_mask=None if sub is None else self.masks[index]
            endpoints=None
            if self.endpoints is not None:
                digest=hashlib.sha256(pairs).digest()
                if index in self.endpoints:
                    if self.endpoints[index][0]==digest:
                        endpoints=self.endpoints[index][1]
                    else:
                        del self.endpoints[index]
            op=Operator(self.kernel,pairs,self.plan['dimensions'],self.st['shape'],self.args.threads,
                        self.workspace,saved_mask,self.direct,endpoints=endpoints)
            op.timing=self.timing
            op.time_slabs=[]
            if self.direct:
                if self.st.get('energyWeights') is not None or self.st.get('crystalChannels') is not None:
                    from combined_detector import fill_direct_weights
                    tick=perf_counter()
                    fill_direct_weights(self.st,pairs,op.factors)
                    self.io['coefficientsComputed']+=len(pairs)
                    self.io['coefficientComputeSeconds']+=perf_counter()-tick
                if sub is None:
                    op.k.direct_support(len(pairs),self.nf,self.pos,
                        *map(addr,(pairs,op.factors,op.mask,op.mass,op.rect)))
            elif endpoints is not None:
                # Only the endpoint probabilities are shared. Rebind support,
                # sensitivity, attenuation and all writable buffers per recipe.
                op.prepare_support()
                self.io['coefficientsReused']+=len(pairs)
            else:
                res=op.coefficients(self.plan,(a,b),self.tables,self.plan['dimensions'],self.args.cache,
                                    self.args.coefs,self.args.build/'miphys_osem.so',sub,self.st.get('crystalChannels'))
                if self.endpoints is not None:
                    op.wa.flags.writeable=op.wb.flags.writeable=False
                    self.endpoints[index]=(digest,(op.wa,op.wb))
                self.io['coefficientReadBytes']+=res['loadedBytes']
                self.io['coefficientsComputed']+=res['calculatedLORs']
                self.io['coefficientComputeSeconds']+=res['computeSeconds']
                self.io['coefficientReadSeconds']+=res['readSeconds']
            if self.keep_endpoints:self.operators[index]=op
        if self.fly is not None:
            if sub is not None:raise RuntimeError('Missing resident response')
            op.fly=self.fly
            if self.st['attenuation']:load_geometry(self.st,segs,op,scalar_only=True)
            self.io['scannerReadBytes']+=VECTOR_IO['bytes']-before['bytes']
            self.io['scannerReadCalls']+=VECTOR_IO['calls']-before['calls']
            self.io['loadSeconds']+=perf_counter()-start
            return op
        ranges=segs if sub is None else self.active[index][sub]
        read_start=perf_counter()
        info=load_geometry(self.st,ranges,op,load_attenuation=(sub is None or not self.keep_endpoints))
        self.io['geometryLoadSeconds']+=perf_counter()-read_start
        self.io['geometryLoads']+=1
        self.io['geometryEntriesRead']+=info['rawGeometryPayloadBytes']//12
        self.io['geometryPayloadBytes']+=info['rawGeometryPayloadBytes']
        self.io['scannerReadBytes']+=VECTOR_IO['bytes']-before['bytes']
        if self.timing:self.io['decodedTimingPayloadBytes']=self.timing.packet_bytes
        self.io['scannerReadCalls']+=VECTOR_IO['calls']-before['calls']
        self.io['loadSeconds']+=perf_counter()-start
        return op

    def release(self,op):
        if self.mode=='conventional' and self.keep_endpoints:
            op.release_geometry()
            op.time_slabs.clear()

    def prepare(self,window,rank,rate=None):
        sensitivity=np.zeros((8,self.nv))
        psf=enabled=None
        if self.direct:
            from combined_detector import measured_mask,sensitivity_mass
            enabled=measured_mask(self.st)
            if (enabled is not None or rate is not None) and self.st['r']['corrections'].get('detectorPsf'):
                from geometric_detector import face_response
                psf=self.st.get('detectorFacePsf') or face_response(self.st)
        for i in range(len(self.spans)):
            print('Rank {} setup group {}/{} LORs {}'.format(rank,i+1,len(self.spans),self.spans[i]),flush=True)
            op=self.load(i)
            valid=op.rect[:,0]>=0;old=self.rect[:,0]>=0;both=valid&old
            self.rect[valid&~old]=op.rect[valid&~old]
            for c in (0,2):self.rect[both,c]=np.minimum(self.rect[both,c],op.rect[both,c])
            for c in (1,3):self.rect[both,c]=np.maximum(self.rect[both,c],op.rect[both,c])
            if self.fly:
                self.active.append([bool(np.any(op.mask & (1<<s))) for s in range(8)])
            if self.mode=='conventional':
                if not self.angular_rows:self.masks.append(op.mask)
                if self.angular_rows:self.active.append([bool(np.any(op.mask & (1<<s))) for s in range(8)])
                else:self.active.append(subset_segments(op.mask,self.group_segments[i]))
            if self.direct and (enabled is not None or rate is not None):
                sensitivity_mass(op,psf,enabled,rate)
            elif rate is not None:
                table,groups,width=rate
                op.k.rate_mass(len(op.pairs),self.pos,width,self.args.threads,
                    *map(addr,(op.pairs,op.nb,op.wa,op.wb,groups,table,op.mass)))
            if window is not None:window.add(op.pairs)
            if self.fly:
                self.fly.project(op,2,0,op.mass,sensitivity)
            else:
                for sub in range(8):
                    sensitivity[sub]+=op.geometry(op.mass[sub],sub,True)
            del op.mass
            self.release(op)
            del op
        return sensitivity

    def apply(self,sub,routes,image,back,*,first=True,last=True):
        self.responseSeconds = self.geometrySeconds = 0.
        if back and first:
            self.workspace[1].fill(0.)
            self.imageClears+=1
        active=[i for i in range(len(self.spans)) if self.mode=='ultrafast' or self.active[i][sub]]
        if not back and self.held is not None:raise RuntimeError('Previous subset still owns a group')
        if back and self.keep_last and active:
            if self.held is None or self.held[:2]!=(sub,active[-1]):raise RuntimeError('Wrong group retained for transpose')
            active=[active[-1],*active[:-1]]
        for i in active:
            if back and self.held is not None:
                _,_,op=self.held
                self.held=None
                self.reusedGroups+=1
            else:op=self.load(i,sub)
            tick = perf_counter()
            if self.timing:
                split=routes.project(op,sub,image,back,self.rect)
                self.geometrySeconds+=split
                self.responseSeconds+=perf_counter()-tick-split
            elif back:
                op.response(sub,True,routes.ptr,self.rect)
                split = perf_counter()
                op.geometry(op.line,sub,2)
                self.responseSeconds += split-tick
                self.geometrySeconds += perf_counter()-split
            else:
                op.geometry(image,sub,False)
                split = perf_counter()
                op.response(sub,False,routes.ptr,self.rect)
                self.geometrySeconds += split-tick
                self.responseSeconds += perf_counter()-split
            if self.keep_last and not back and i==active[-1]:
                self.held=(sub,i,op)
            else:self.release(op)
            del op
        if back and last and self.args.threads>1:
            self.kernel_lib.geo_reduce(self.args.threads,self.nv,addr(self.workspace[1]),addr(self.accum))
            self.imageSums+=1
        return self.accum
