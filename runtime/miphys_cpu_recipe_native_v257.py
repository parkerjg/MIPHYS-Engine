"""Shared bounded recipe application for scalar/TOF simulation and reconstruction."""
import ctypes as C
import math
import numpy as np
import miphys_cpu_recipe_native_v253 as B
from miphys_cpu_recipe_native_v253 import Config,Table,Recipe,Context,S,fail

def library(path):
    lib=B.library(path)
    lib.native_threads272.argtypes=[C.c_int];lib.native_threads272.restype=C.c_int
    lib.native_threads272(1)
    lib.native_project257.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int64,C.c_int64,C.c_void_p,C.c_void_p,C.c_double]+[C.c_void_p]*4
    lib.native_project257.restype=C.c_int
    lib.native_tof_count273.argtypes=[C.c_void_p,C.c_void_p];lib.native_tof_count273.restype=C.c_int
    for name in ('native_tof_build273','native_tof_attach273'):
        f=getattr(lib,name);f.argtypes=[C.c_void_p,C.c_int64,C.c_void_p,C.c_double,C.c_void_p,C.c_void_p,C.c_uint64];f.restype=C.c_int
    lib.native_tof_stats273.argtypes=[C.c_void_p,C.c_void_p];lib.native_tof_stats273.restype=None
    return lib

def timing_parameters(timing):
    if timing is None:return 1,None,1.
    from miphys_tof_v106 import settings,edges,CONTRACT
    if timing.get('contract')!=CONTRACT:raise ValueError('Unknown TOF contract')
    checked=settings(timing.get('settings'))
    edge=np.ascontiguousarray(edges({'settings':checked}),dtype='<f8')
    return len(edge)-1,edge,checked['timingFwhmPs']/math.sqrt(8*math.log(2))

class Plan(B.Plan):
    def close(self):
        super().close()
        self.timing_refs=None
    def build_timing(self,bins,edges,sigma):
        ptr=np.empty(self.d.rays+1,dtype='<u8')
        if self.lib.native_tof_count273(self.handle,S.ptr(ptr)):fail(self.lib)
        count=int(ptr[-1])
        if count*(bins+2)*8>64*2**20:raise MemoryError('TOF kernel frame exceeds 64 MiB')
        data=np.empty((count,bins+2),dtype='<f8')
        if self.lib.native_tof_build273(self.handle,bins,S.ptr(edges),sigma,S.ptr(ptr),S.ptr(data),count):fail(self.lib)
        return ptr,data
    def attach_timing(self,table,bins,edges,sigma):
        ptr,data=table
        if ptr.shape!=(self.d.rays+1,) or ptr.dtype!=np.uint64 or not ptr.flags.c_contiguous or data.ndim!=2 or data.shape[1]!=bins+2 or data.dtype!=np.float64 or not data.flags.c_contiguous:raise ValueError('Invalid cached TOF table shape')
        if self.lib.native_tof_attach273(self.handle,bins,S.ptr(edges),sigma,S.ptr(ptr),S.ptr(data),len(data)):fail(self.lib)
        self.timing_refs=(ptr,data)
    def timing_stats(self):
        counts=np.zeros(2,dtype='<u8');self.lib.native_tof_stats273(self.handle,S.ptr(counts))
        return dict(timingWeightsComputed=int(counts[0]),timingCachedSegmentsUsed=int(counts[1]))

    def project_into(self,image,values,projection,back,rowmap,rows,bins,edges,sigma,subset=0):
        """Caller validates inputs once per chunk; each bounded plan accumulates."""
        if not self.handle:raise ValueError('Closed recipe plan')
        mode=2 if projection is not None and back is not None else 0 if projection is not None else 1
        shape=self.context.op.shape;rowshape=(rows,bins) if bins>1 else (rows,)
        if mode!=1 and image is None:raise ValueError('Forward projection requires an image')
        if mode==1 and values is None:raise ValueError('Backprojection requires values')
        if rowmap.shape!=(self.context.c.rows,) or rowmap.dtype!=np.int64 or not rowmap.flags.c_contiguous:raise ValueError('Invalid selected row mapping')
        for array,want in ((image,shape),(values,rowshape),(projection,rowshape),(back,shape)):
            if array is not None and (array.shape!=want or array.dtype!=np.float64 or not array.flags.c_contiguous):raise ValueError('Invalid shared projector vector')
        for output in (projection,back):
            if output is None:continue
            if not output.flags.writeable:raise ValueError('Read-only shared projector output')
            for source in (image,values):
                if source is not None and np.shares_memory(output,source):raise ValueError('Aliased shared projector input/output')
        if self.lib.native_project257(self.handle,mode,subset,bins,rows,S.ptr(rowmap),S.ptr(edges),sigma,S.ptr(image),S.ptr(values),S.ptr(projection),S.ptr(back)):fail(self.lib)
