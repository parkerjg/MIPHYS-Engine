"""Compiled batched directional interpolation, retaining the scalar table model."""
import ctypes as C
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from miphys_directional_detector_v111 import Table

LIBRARIES={}

def prepare(folder):
    from miphys_native_runtime_v212 import prepare_spec
    return prepare_spec(folder,'response')

class FastTable(Table):
    def __init__(self,model,scanner,library=None):
        super().__init__(model,scanner)
        path=library or prepare(Path(tempfile.gettempdir())/'miphys-directional-native')
        if path not in LIBRARIES:
            lib=C.CDLL(path);fn=lib.directional_lookup
            fn.argtypes=[C.c_int]*8+[C.c_void_p]*14+[C.c_int];fn.restype=C.c_int
            LIBRARIES[path]=(lib,fn)
        self.fn=LIBRARIES[path][1]
        self.topology_fn=LIBRARIES[path][0].directional_topology
        self.topology_fn.argtypes=[C.c_int,C.c_uint64,C.c_uint64]+[C.c_void_p]*13+[C.c_int];self.topology_fn.restype=C.c_int
        self.blocks=np.ascontiguousarray(scanner['blocks'],dtype='<i8')
        n=self.nt*self.nz*self.grid**2*(1+(len(self.p)-1)*len(self.a));ordered=[None]*n
        for (t,z,p,a,u,v),kernel in self.cells.items():
            pi=int(np.searchsorted(self.p,p));ai=int(np.searchsorted(self.a,a))
            cell=(((t*self.nz+z)*self.grid+u)*self.grid+v)*(1+(len(self.p)-1)*len(self.a))+(0 if pi==0 else 1+(pi-1)*len(self.a)+ai)
            ordered[cell]=kernel
        self.maximum=max(1,4*max(len(c) for c in ordered))
        self.ptr=np.r_[0,np.cumsum([len(c) for c in ordered],dtype=np.uint64)].astype('<u8')
        self.delta=np.array([e['offset'] for cell in ordered for e in cell],dtype='<i4').reshape(-1,3)
        self.prob=np.array([e['probability'] for cell in ordered for e in cell],dtype='<f8')
        self.normals=np.ascontiguousarray(scanner['boreNormals'],dtype='<f8');self.size=np.asarray(scanner['crystalSizeMm'][:2],dtype='<f8')
        # Native CSR owns the immutable table; do not keep another Python object graph per worker.
        self.cells.clear()
    def many(self,indices,directions,entries):
        indices=np.ascontiguousarray(indices,dtype='<u4');directions=np.ascontiguousarray(directions,dtype='<f8');entries=np.ascontiguousarray(entries,dtype='<f8')
        if getattr(self,'session',None) is not None:return self.session.call(self,indices,directions,entries)
        return self._many(indices,directions,entries)
    def _many(self,indices,directions,entries):
        indices=np.ascontiguousarray(indices,dtype='<u4');count=len(indices)
        directions=np.ascontiguousarray(directions,dtype='<f8');entries=np.ascontiguousarray(entries,dtype='<f8')
        if directions.shape!=(count,3) or entries.shape!=(count,2) or not np.isfinite(directions).all() or not np.isfinite(entries).all():raise ValueError('Invalid directional batch inputs')
        ptr=np.zeros(count+1,dtype='<u8');ids=np.empty(count*self.maximum,dtype='<u4');values=np.empty(count*self.maximum,dtype='<f8');error=C.create_string_buffer(1024)
        arrays=[self.p,self.a,self.normals,self.size,self.ptr,self.delta,self.prob,indices,directions,entries,ptr,ids,values]
        status=self.fn(count,self.nf,self.nt,self.nz,self.grid,len(self.p),len(self.a),self.maximum,*[C.c_void_p(a.ctypes.data) for a in arrays],error,len(error))
        if status:raise ValueError(error.value.decode())
        return ptr,ids[:ptr[-1]].copy(),values[:ptr[-1]].copy()
    def lookup(self,index,direction,entry):
        ptr,ids,p=self.many([index],np.asarray(direction).reshape(1,3),np.asarray(entry).reshape(1,2))
        return dict(zip(ids.tolist(),p.tolist()))
    def columns(self,index,directions,entry):
        directions=np.asarray(directions);count=len(directions)
        ptr,ids,p=self.many(np.full(count,index,dtype='<u4'),directions,np.broadcast_to(entry,(count,2)))
        out={};rows=np.repeat(np.arange(count),np.diff(ptr).astype(np.int64))
        _,first=np.unique(ids,return_index=True)
        for dest in ids[np.sort(first)]:
            keep=ids==dest;v=np.zeros(count);v[rows[keep]]=p[keep];out[int(dest)]=v
        return out

    def topology(self,left,right,weights,channels,capacity=2_000_000):
        capacity=max(1,int(capacity));output=np.empty(capacity,dtype='<u8');count=C.c_uint64();active=C.c_uint64();error=C.create_string_buffer(1024)
        weights=np.ascontiguousarray(weights,dtype='<f8');channels=None if channels is None else np.ascontiguousarray(channels,dtype='<f8')
        arrays=[*left,*right,self.blocks,channels,weights,output]
        status=self.topology_fn(len(weights),len(self.c['ids']),capacity,*[None if a is None else C.c_void_p(a.ctypes.data) for a in arrays],C.byref(count),C.byref(active),error,len(error))
        if status==2:return None
        if status:raise ValueError(error.value.decode())
        return output[:count.value],active.value
