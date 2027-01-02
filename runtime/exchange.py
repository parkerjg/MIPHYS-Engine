"""Persistent rank-to-root routes. Exchange only bins with positive observations."""
import ctypes as C
import numpy as np
from time import perf_counter
from forward import addr

class Wire:
    def __init__(self,path,serial=False):
        self.bytes=0
        self.rank=0;self.size=1;self.lib=None
        if serial:return
        self.lib=k=C.CDLL(str(path))
        r=C.c_int();n=C.c_int()
        k.move.argtypes=[C.c_void_p,C.c_uint64,C.c_int,C.c_int]
        k.broadcast_image.argtypes=[C.c_void_p,C.c_uint64]
        k.post_receive.argtypes=[C.c_void_p,C.c_uint64,C.c_int]
        k.post_receive.restype=C.c_void_p
        k.finish_receive.argtypes=[C.c_void_p]
        if k.begin(C.byref(r),C.byref(n)):raise RuntimeError('MPI startup failed')
        self.rank=r.value;self.size=n.value
    def transfer(self,array,peer,send):
        if not array.flags.c_contiguous:raise ValueError('Noncontiguous MPI buffer')
        if self.lib.move(addr(array),array.nbytes,peer,send):raise RuntimeError('MPI transfer failed')
        self.bytes+=array.nbytes
    def tell(self,data,peer):
        raw=np.frombuffer(data,dtype='u1')
        self.transfer(np.array([len(raw)],'u8'),peer,True);self.transfer(raw,peer,True)
    def hear(self,peer):
        n=np.empty(1,'u8');self.transfer(n,peer,False)
        raw=np.empty(int(n[0]),'u1');self.transfer(raw,peer,False);return raw
    def image(self,x):
        if self.size==1:return
        if not x.flags.c_contiguous or (self.rank and not x.flags.writeable):
            raise ValueError('Invalid MPI image buffer')
        if self.lib.broadcast_image(addr(x),x.nbytes):raise RuntimeError('Image broadcast failed')
        # Account for logical deliveries, independent of the MPI transport.
        self.bytes+=x.nbytes*(1 if self.rank else self.size-1)
    def post(self,arrays):
        pending=[]
        for peer,a in enumerate(arrays,1):
            handle=self.lib.post_receive(addr(a),a.nbytes,peer)
            if not handle:raise MemoryError('MPI receive allocation failed')
            self.bytes+=a.nbytes
            pending.append(handle)
        return pending

    def send_prediction(self,array):
        f=self.lib.post_send
        f.argtypes=[C.c_void_p,C.c_uint64,C.c_int]
        f.restype=C.c_void_p
        handle=f(addr(array),array.nbytes,0)
        if not handle:raise MemoryError('MPI prediction send allocation failed')
        self.bytes+=array.nbytes
        return handle

    def sum_image(self,x,arrays,pending):
        if self.rank:
            self.transfer(x,0,True)
            return None
        result=x.copy()
        # Every receive is already posted. Sum in rank order for repeatability.
        for a,handle in zip(arrays,pending):
            if self.lib.finish_receive(handle):raise RuntimeError('Correction receive failed')
            result+=a
        return result

class Link:
    """A fixed rectangle in the rank's oriented map and root's canonical map."""
    def __init__(self,t,r,nf,pos,mask=None):
        self.t=t;fa,fb=divmod(t,nf);a,b=sorted((fa,fb));self.key=a,b
        self.flip=fa>fb;self.sub=(fa+fb)//2%8
        al,ah,bl,bh=r
        self.rows=slice(al-fa*pos,ah-fa*pos);self.cols=slice(bl-fb*pos,bh-fb*pos)
        self.shape=(ah-al,bh-bl);self.size=int(np.prod(self.shape))
        self.idx=None
        if mask is not None:self.index(mask)
    def index(self,bits):
        if len(bits)==1 and bits[0]==0:self.idx=np.empty(0,'i4')
        elif len(bits)==1 and bits[0]==1:self.idx=None
        else:
            flags=bits[1:].view(bool).reshape(self.shape)
            self.idx=flags if np.count_nonzero(flags)*4>=self.size else np.flatnonzero(flags).astype('i4')
        self.count=self.size if self.idx is None else (np.count_nonzero(self.idx) if self.idx.dtype==bool else len(self.idx))
    def view(self,a):
        return (a.T if self.flip else a)[self.rows,self.cols]
    def extract(self,a):
        if self.idx is None:return np.ascontiguousarray(a).reshape(-1)
        return a[self.idx] if self.idx.dtype==bool else a.flat[self.idx]
    def add(self,target,payload):
        a=self.view(target)
        if self.idx is None:a+=payload.reshape(self.shape)
        elif self.idx.dtype==bool:a[self.idx]+=payload
        else:a.flat[self.idx]=a.flat[self.idx]+payload

class InitialSupport:
    # A face pair belongs to one subset. Timing routes own a separate mask
    # for each time plane. Never edit the readout or omit later failures.
    def __init__(self):
        self.recording = True
        self.masks = {}
        self.total = self.omitted = 0.
        self.bins = 0

    def apply(self, key, y, prediction, active):
        if self.recording:
            if key in self.masks or not np.isfinite(prediction).all() or (prediction < 0).any():
                raise ValueError('Invalid initial forward projection in #12 comparison')
            skip = active & (prediction == 0)
            self.masks[key] = np.packbits(skip)
            self.bins += int(skip.sum())
            self.total += float(y.sum(dtype=np.float64))
            self.omitted += float(y[skip].sum(dtype=np.float64))
        else:
            skip = np.unpackbits(self.masks[key], count=y.size).reshape(y.shape).view(np.bool_)
        active &= ~skip
        return active


class Routes:
    def __init__(self,wire,op,observed,background=None,use_randoms=False,rate=None,scatter=None,psf=None,ideal_support=None,measured_mask=None,defer_buffers=False,prepared_links=None):
        self.wire=wire;self.observed=observed
        self.background=background;self.use_randoms=use_randoms
        self.psf=psf; self.ideal_support=ideal_support; self.unsupported_psf=[]
        self.rate=rate
        self.measured_mask=measured_mask
        self.scatter=scatter;self.zero_scatter=[]
        self.zero_primary=[]
        self.comparison = None
        self.peers={};self.local=[];nf=op.nf;pos=op.pos
        self.pred={};self.ptr=np.zeros(nf*nf,np.uintp)
        if prepared_links is not None:
            self.local,self.peers=prepared_links
        else:
            self._connect(wire,op,observed,psf,nf,pos)
        # One workspace, reused by every subset for both predictions and ratios.
        self.mem_size=max(sum(l.size for l in self.local if l.sub==s) for s in range(8))
        if not defer_buffers:self.mem=np.empty(self.mem_size)
        self.tx=np.empty(max(sum(l.count for l in self.local if l.sub==s) for s in range(8)))
        if not wire.rank:
            self.maxwire=max(sum(l.count for l in links if l.sub==s) for links in self.peers.values() for s in range(8))
            self.receive_sizes=[max(sum(l.count for l in self.peers[r] if l.sub==s) for s in range(8)) for r in range(1,wire.size)]
            self.buffer_size=max(sum(v.size for k,v in observed.items() if sum(k)//2%8==s) for s in range(8))
            if not defer_buffers:
                self.rx=np.empty(self.maxwire)
                self.incoming=[np.empty(size) for size in self.receive_sizes]
                self.buffer=np.empty(self.buffer_size)

    def _connect(self,wire,op,observed,psf,nf,pos):
        positive={k:y>0 for k,y in observed.items()} if not wire.rank else {}
        if psf is not None:
            from geometric_detector import route_support
            positive=route_support(psf,observed)
        if wire.rank:wire.transfer(op.rect,0,True)
        for r in (range(wire.size) if not wire.rank else [wire.rank]):
            rect=op.rect
            if not wire.rank and r:
                rect=np.empty_like(op.rect);wire.transfer(rect,r,False)
            links=[]
            for t,row in enumerate(rect):
                if row[0]<0:continue
                link=Link(t,row,nf,pos)
                if not wire.rank:
                    field=positive.get(link.key)
                    active=None if field is None else link.view(field)
                    if active is None or not active.any():mask=np.array([0],'u1')
                    elif active.all():mask=np.array([1],'u1')
                    else:mask=np.r_[np.uint8(2),active.ravel().view('u1')] if r else None
                    if r:wire.tell(mask.tobytes(),r)
                    if mask is None or len(mask)>1:
                        # Root retains views of one global mask per face pair, shared across ranks.
                        link.count=int(np.count_nonzero(active))
                        link.idx=active
                    else:link.index(mask)
                else:link.index(wire.hear(0))
                links.append(link)
            if not wire.rank:self.peers[r]=links
            if r==wire.rank:self.local=links

    def start(self,sub):
        self.post_predictions(sub)
        self.clear_tiles(sub)

    def post_predictions(self,sub):
        if not self.wire.rank:
            views=[a[:sum(l.count for l in self.peers[r] if l.sub==sub)]
                   for r,a in enumerate(self.incoming,1)]
            self.pending=self.wire.post(views)
    def clear_tiles(self,sub):
        self.tiles={};off=0;self.ptr.fill(0)
        for l in self.local:
            if l.sub!=sub:continue
            a=self.mem[off:off+l.size].reshape(l.shape);a.fill(0);off+=l.size
            self.tiles[l.t]=a;self.ptr[l.t]=a.ctypes.data
    def exchange(self,sub,packed=False,send_handle=None):
        w=self.wire
        self.phaseTimes=dict(predictionSendSeconds=0.,predictionGatherSeconds=0.,ratioComputeSeconds=0.,ratioDistributeSeconds=0.)
        local=[l for l in self.local if l.sub==sub];off=0
        for l in local:
            if not packed:self.tx[off:off+l.count]=l.extract(self.tiles[l.t])
            off+=l.count
        tx=self.tx[:off]
        if w.rank:
            tick=perf_counter();self.workerSendStart=tick
            if send_handle is None:w.transfer(tx,0,True)
            elif w.lib.finish_receive(send_handle):raise RuntimeError('TOF prediction send failed')
            self.phaseTimes['predictionSendSeconds']=perf_counter()-tick
            w.transfer(tx,0,False)
        else:
            tick=perf_counter();off=0;global_map={}
            for k,v in self.observed.items():
                if sum(k)//2%8!=sub:continue
                a=self.buffer[off:off+v.size].reshape(v.shape);a.fill(0);off+=v.size;global_map[k]=a
            for peer,links in self.peers.items():
                group=[l for l in links if l.sub==sub and l.count];total=sum(l.count for l in group)
                raw=self.incoming[peer-1][:total] if peer else tx
                if peer and w.lib.finish_receive(self.pending[peer-1]):raise RuntimeError('Prediction receive failed')
                off=0
                for l in group:
                    l.add(global_map[l.key],raw[off:off+l.count]);off+=l.count
            self.phaseTimes['predictionGatherSeconds']=perf_counter()-tick;tick=perf_counter()
            skipped_bins = 0
            skipped_observations = 0.
            scatter_bins=0;scatter_observed=0.
            psf_bins=0; psf_signal=0.
            for key,a in global_map.items():
                y=np.asarray(self.observed[key]);active=y>0
                if self.psf is not None:a[:]=self.psf.apply(*key,a)
                if self.measured_mask is not None:
                    from crystal_channels import apply_block
                    apply_block(a,key,self.measured_mask)
                if self.rate is not None:
                    survival=self.rate.primary_block(key)
                    a*=survival
                if self.background is not None or self.scatter is not None:
                    if not np.isfinite(a).all() or np.any(a<0):
                        raise ValueError(f'Invalid primary prediction on faces {key}')
                if self.scatter is not None and self.scatter.corrected:self.scatter.add(key,a)
                if self.background is not None:
                    b=self.background[key]
                    if self.use_randoms:
                        a+=b
                    elif self.comparison is None:
                        # Positive observations with zero primary prediction can occur when randoms
                        # populate bins outside the image model. Report the omitted observations.
                        skip=active & (a==0) & b
                        skipped_bins+=int(np.count_nonzero(skip))
                        skipped_observations+=float(y[skip].sum())
                        active &= ~skip
                if getattr(self,'trace_prediction',None) is not None:
                    self.trace_prediction[tuple(key)] = a.copy().ravel()
                if self.comparison is not None:
                    active = self.comparison.apply(key, y, a, active)
                if self.comparison is None and self.scatter is not None and not self.scatter.corrected:
                    skip_idx=self.scatter.unsupported(key,active,a)
                    scatter_bins+=len(skip_idx);scatter_observed+=float(y.reshape(-1)[skip_idx].sum())
                    active.reshape(-1)[skip_idx]=False
                if self.ideal_support is not None:
                    skip=active & (a==0) & ~self.ideal_support[key]
                    psf_bins+=int(skip.sum());psf_signal+=float(y[skip].sum())
                    active &= ~skip
                bad=active & ((a<=0)|~np.isfinite(a))
                if bad.any():raise ValueError('Subset {} face pair {} has {} positive bins without finite positive prediction; first {}, observed total there {:.12g}'.format(sub+1,key,bad.sum(),np.argwhere(bad)[0].tolist(),float(y[bad].sum())))
                if self.comparison is not None and self.comparison.recording:
                    a.fill(0.)
                else:
                    np.divide(y,a,out=a,where=active);a[~active]=0
                if self.measured_mask is not None:apply_block(a,key,self.measured_mask)
                if self.rate is not None:a*=survival
                if self.psf is not None:a[:]=self.psf.apply(*key,a,transpose=True)
            if self.ideal_support is not None:self.unsupported_psf.append((sub,psf_bins,psf_signal))
            if self.background is not None and not self.use_randoms:
                self.zero_primary.append(dict(subset=sub+1,bins=skipped_bins,observationsOverExposure=skipped_observations))
            if self.scatter is not None and not self.scatter.corrected:
                self.zero_scatter.append(dict(subset=sub+1,bins=scatter_bins,omitted=scatter_observed))
            self.phaseTimes['ratioComputeSeconds']=perf_counter()-tick;tick=perf_counter()
            for peer,links in self.peers.items():
                group=[l for l in links if l.sub==sub and l.count]
                raw=self.rx if peer else tx;off=0
                for l in group:
                    raw[off:off+l.count]=l.extract(l.view(global_map[l.key]));off+=l.count
                if peer:w.transfer(raw[:off],peer,True)
            self.phaseTimes['ratioDistributeSeconds']=perf_counter()-tick
        if not packed:self.unpack(sub)

    def unpack(self,sub):
        off=0
        for l in self.local:
            if l.sub!=sub:continue
            a=self.tiles[l.t];v=self.tx[off:off+l.count];off+=l.count
            if l.idx is None:a[:]=v.reshape(l.shape)
            else:
                a.fill(0)
                if l.idx.dtype==bool:a[l.idx]=v
                else:a.flat[l.idx]=v
