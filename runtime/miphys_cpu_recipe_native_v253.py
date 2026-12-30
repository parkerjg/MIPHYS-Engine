"""Bounded compiled execution directly from lossless v230 recipes."""
import ctypes as C,time
import numpy as np
from types import SimpleNamespace
S=SimpleNamespace(ptr=lambda a: None if a is None else a.ctypes.data)
class Config(C.Structure):
    _fields_=[(n,C.c_int64) for n in ('detectors','rows','nx','ny','nz','start','stop','factor','subsets','nf','nt','tz','grid','np','na','cells','entries')]+[('scale',C.c_double),('low',C.c_double*3),('high',C.c_double*3)]
TABLE=('ptr','delta','prob','blocks','channels','keys','labels','edges')
class Table(C.Structure):_fields_=[(n,C.c_void_p) for n in TABLE]
RECIPE=('a','b','weight','enter','leave','trans','lcoord','rcoord','ltag','rtag')
class Recipe(C.Structure):_fields_=[('rays',C.c_int64)]+[(n,C.c_void_p) for n in RECIPE]
SYMBOLS=['native_error234','native_config_size234','native_table_size234','native_recipe_size234','native_context234','native_context_free234','native_context_stats234','native_plan234','native_plan_free234','native_apply234','native_stats234','native_apply_into234','native_trace_mode234','native_trace_stats234','native_plan_mode234','native_routing_stats234']

def library(path):
    lib=C.CDLL(str(path));lib.native_error234.restype=C.c_char_p
    for name,cls in [('config',Config),('table',Table),('recipe',Recipe)]:
        f=getattr(lib,'native_'+name+'_size234');f.restype=C.c_size_t
        if f()!=C.sizeof(cls):raise ValueError('Native recipe ABI differs: '+name)
    lib.native_context234.argtypes=[C.POINTER(Config),C.POINTER(Table)];lib.native_context234.restype=C.c_void_p
    lib.native_context_free234.argtypes=[C.c_void_p];lib.native_context_free234.restype=None
    lib.native_context_stats234.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p];lib.native_context_stats234.restype=None
    lib.native_plan234.argtypes=[C.c_void_p,C.POINTER(Recipe)];lib.native_plan234.restype=C.c_void_p
    lib.native_plan_free234.argtypes=[C.c_void_p];lib.native_plan_free234.restype=None
    lib.native_apply234.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p];lib.native_apply234.restype=C.c_int
    lib.native_stats234.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p];lib.native_stats234.restype=None
    lib.native_apply_into234.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_int];lib.native_apply_into234.restype=C.c_int
    lib.native_trace_mode234.argtypes=[C.c_void_p,C.c_int];lib.native_trace_mode234.restype=None
    lib.native_trace_stats234.argtypes=[C.c_void_p,C.c_void_p];lib.native_trace_stats234.restype=None
    lib.native_plan_mode234.argtypes=[C.c_void_p,C.POINTER(Recipe),C.c_int];lib.native_plan_mode234.restype=C.c_void_p
    lib.native_routing_stats234.argtypes=[C.c_void_p,C.c_void_p];lib.native_routing_stats234.restype=None
    return lib


def fail(lib):raise ValueError(lib.native_error234().decode())

class Context:
    def __init__(self,lib,op,state,keys,labels,subsets):
        self.lib=lib;self.op=op;self.handle=None;self.plans=0
        table=state['table'];cfg=state['cfg'];low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2;high=low+cfg['fovMm']
        data=dict(ptr=np.ascontiguousarray(table.ptr,dtype='<u8'),delta=np.ascontiguousarray(table.delta,dtype='<i4'),prob=np.ascontiguousarray(table.prob,dtype='<f8'),blocks=np.ascontiguousarray(state['scanner']['blocks'],dtype='<i8'),channels=None if state['channelWeights'] is None else np.ascontiguousarray(state['channelWeights'],dtype='<f8'),keys=np.ascontiguousarray(keys,dtype='<u8'),labels=np.ascontiguousarray(labels,dtype='<i4'),edges=np.concatenate([np.linspace(low[j],high[j],int(cfg['grid'][j])+1)[1:-1] for j in range(3)]))
        n=len(data['blocks']);rows=len(keys)
        if data['keys'].shape!=(rows,) or data['labels'].shape!=(rows,) or data['blocks'].shape!=(n,) or (data['channels'] is not None and data['channels'].shape!=(n,)):raise ValueError('Invalid scanner/index vector shape')
        if data['delta'].shape not in ((len(data['prob']),3),(3*len(data['prob']),)) or data['ptr'].ndim!=1:raise ValueError('Invalid MC array dimensions')
        if list(cfg['grid'])!=[op.nx,op.ny,op.nz] or tuple(op.shape)!=((op.stop-op.start)//op.factor,op.ny,op.nx):raise ValueError('Private grid shape differs')
        if int(np.prod(op.shape))*8>2**31 or sum(a.nbytes for a in data.values() if a is not None)>512*2**20:raise MemoryError('Native context inputs exceed bounded RAM')
        self.refs=data;self.c=Config(n,rows,op.nx,op.ny,op.nz,op.start,op.stop,op.factor,subsets,table.nf,table.nt,table.nz,table.grid,len(table.p),len(table.a),len(table.ptr)-1,len(table.prob),op.coefficient_scale,(C.c_double*3)(*low),(C.c_double*3)(*high))
        self.t=Table(*[S.ptr(data[k]) for k in TABLE]);t=time.perf_counter();self.handle=lib.native_context234(C.byref(self.c),C.byref(self.t));self.setupSeconds=time.perf_counter()-t
        if not self.handle:fail(lib)
        sec=np.zeros(1);count=np.zeros(1,dtype='uint64');lib.native_context_stats234(self.handle,S.ptr(sec),S.ptr(count));self.stats=dict(seconds=self.setupSeconds,nativeSeconds=float(sec[0]),routingOwnedBytes=int(count[0]),borrowedInputBytes=sum(a.nbytes for a in data.values() if a is not None),scope='One immutable shared MC table and one chunk pair index; chunk routing rebuilt when chunk changes, included separately in timing.')
    def close(self):
        if self.plans:raise RuntimeError('Close recipe plans before their context')
        if self.handle:self.lib.native_context_free234(self.handle);self.handle=None

class Plan:
    def __init__(self,context,arrays,batched=True):
        self.context=context;self.lib=context.lib;self.handle=None;self.refs={};n=len(arrays['weight'])
        if not 1<=n<=32768 or not context.handle:raise ValueError('Invalid ray count/context')
        for name in RECIPE:
            a=np.ascontiguousarray(arrays[name],dtype='<u8' if name.endswith('tag') else '<f8');want=(3*n,) if name in ('a','b') else (n,2) if name.endswith('coord') else (n,)
            if a.shape!=want:raise ValueError('Invalid recipe shape: '+name)
            self.refs[name]=a
        self.d=Recipe(n,*[S.ptr(self.refs[k]) for k in RECIPE]);t=time.perf_counter();self.handle=self.lib.native_plan_mode234(context.handle,C.byref(self.d),int(batched));self.setupSeconds=time.perf_counter()-t
        if not self.handle:fail(self.lib)
        context.plans+=1
    def apply(self,mode,x,subset=-1):
        if mode not in ('forward','back'):raise ValueError('Unknown mode')
        x=np.ascontiguousarray(x,dtype='float64');shape=self.context.op.shape;rows=self.context.c.rows
        if x.shape!=(shape if mode=='forward' else (rows,)) or not np.isfinite(x).all():raise ValueError('Invalid input vector')
        out=np.empty(rows if mode=='forward' else shape)
        status=self.lib.native_apply234(self.handle,0 if mode=='forward' else 1,subset,S.ptr(x),S.ptr(out))
        if status:fail(self.lib)
        if not np.isfinite(out).all():raise ValueError('Nonfinite output')
        return out
    def apply_into(self,mode,x,out,subset=-1):
        """Internal batch call: caller validates finite input once and final output once."""
        if not self.handle or mode not in ('forward','back'):raise ValueError('Invalid plan/direction')
        shape=self.context.op.shape;rows=self.context.c.rows
        for a,want in ((x,shape if mode=='forward' else (rows,)),(out,(rows,) if mode=='forward' else shape)):
            if a.shape!=want or a.dtype!=np.float64 or not a.flags.c_contiguous:raise ValueError('Invalid batch vector')
        if not out.flags.writeable or np.shares_memory(x,out):raise ValueError('Aliased/read-only batch output')
        if self.lib.native_apply_into234(self.handle,0 if mode=='forward' else 1,subset,S.ptr(x),S.ptr(out),1):fail(self.lib)
    def trace_mode(self,fast=True):
        if not self.handle:raise ValueError('Closed plan')
        self.lib.native_trace_mode234(self.handle,int(fast))
    def stats(self):
        routing=np.zeros(2,dtype='uint64');self.lib.native_routing_stats234(self.handle,S.ptr(routing));trace=np.zeros(2,dtype='uint64');self.lib.native_trace_stats234(self.handle,S.ptr(trace));sec=np.zeros(5);count=np.zeros(4,dtype='uint64');self.lib.native_stats234(self.handle,S.ptr(sec),S.ptr(count))
        return dict(batchedPairs=int(routing[0]),scalarPairs=int(routing[1]),traversedSegments=int(trace[0]),midpointFallbackSegments=int(trace[1]),planSeconds=self.setupSeconds,stagesSeconds=dict(zip(('basisAndGrouping','pairMapping','geometryApply','responseApply','nativeApplyTotal'),map(float,sec))),bytesIncludingReserve=int(count[0]),groups=int(count[1]),endpoints=int(count[2]),mappedPairs=int(count[3]))
    def close(self):
        if self.handle:self.lib.native_plan_free234(self.handle);self.handle=None;self.context.plans-=1
