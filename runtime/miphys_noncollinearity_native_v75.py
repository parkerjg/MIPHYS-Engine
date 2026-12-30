"""Optional compiled implementation of the same angular integral, no new model."""
import ctypes as C
import fcntl,json,os,shutil,subprocess,uuid
from functools import lru_cache
from pathlib import Path
import numpy as np
from miphys_noncollinearity_physics_v75 import digest,canonical

def prepare(base):
    from miphys_native_runtime_v212 import prepare_spec
    return prepare_spec(base,'angular')

class Sample(C.Structure):
    _fields_=[('voxel',C.c_uint32),('x',C.c_double),('y',C.c_double),('z',C.c_double),('p',C.c_double)]

class Coefficient(C.Structure):
    _fields_=[('voxel',C.c_uint32),('p',C.c_double)]

@lru_cache(maxsize=2)
def load(path):
    lib=C.CDLL(path);d=C.POINTER(C.c_double);i=C.POINTER(C.c_int)
    lib.angular_samples.argtypes=[d,d,d,d,d,d,C.c_int,d,C.c_int,C.c_double,i,d,d,C.c_double,C.c_double,d,d,C.c_int,C.c_int,d,d,C.c_int,C.POINTER(C.POINTER(Sample)),C.POINTER(C.c_uint64)]
    lib.angular_samples.restype=C.c_int;lib.angular_free.argtypes=[C.c_void_p]
    lib.angular_samples_attenuated.argtypes=lib.angular_samples.argtypes[:-2]+[C.c_void_p,C.c_double]+lib.angular_samples.argtypes[-2:]
    lib.angular_samples_attenuated.restype=C.c_int
    if hasattr(lib,'angular_coefficients'):
        lib.angular_coefficients.argtypes=lib.angular_samples.argtypes[:-2]+[C.c_void_p,C.c_double,C.POINTER(C.c_uint16),C.c_int,C.POINTER(C.POINTER(Coefficient)),C.POINTER(C.c_uint64)]
        lib.angular_coefficients.restype=C.c_int
    lib.angular_mu_create.argtypes=[d,d,i,C.POINTER(C.c_float),C.POINTER(C.c_void_p)];lib.angular_mu_create.restype=C.c_int
    lib.angular_mu_free.argtypes=[C.c_void_p];lib.angular_mu_free.restype=None
    lib.angular_mu_mode.argtypes=[C.c_void_p];lib.angular_mu_mode.restype=C.c_int
    lib.angular_mu_transmission.argtypes=[C.c_void_p,d,d,C.c_uint64,d];lib.angular_mu_transmission.restype=C.c_int
    lib.angular_voxel_transmission.argtypes=[d,d,C.c_uint64,d,d,i,C.POINTER(C.c_float),d]
    lib.angular_voxel_transmission.restype=C.c_int
    return lib

def voxel_transmission(model,a,b):
    path=os.environ.get('MIPHYS_ANGULAR_NATIVE')
    if not path or getattr(model,'additional_shapes',[]):return model(a,b)
    lib=load(path);keep=[]
    def d(value):
        x=np.ascontiguousarray(value,dtype=np.float64);keep.append(x);return x.ctypes.data_as(C.POINTER(C.c_double))
    a=np.asarray(a);b=np.asarray(b)
    dims=np.ascontiguousarray(model.dims,dtype=np.int32);out=np.empty(len(a),dtype=np.float64)
    code=lib.angular_voxel_transmission(d(a),d(b),len(a),d(model.inverse),d(model.affine[:,3]),dims.ctypes.data_as(C.POINTER(C.c_int)),model.data.ctypes.data_as(C.POINTER(C.c_float)),out.ctypes.data_as(C.POINTER(C.c_double)))
    if code:raise RuntimeError('Native photon-leg attenuation traversal failed')
    return out

class NativeVoxelTransmission:
    """Own one exact region hierarchy per worker; retain its borrowed mu mmap."""
    def __init__(self,model,path=None):
        self.model=model;self.path=path or os.environ['MIPHYS_ANGULAR_NATIVE']
        self.lib=load(self.path);self.handle=C.c_void_p()
        inv=np.ascontiguousarray(model.inverse,dtype=np.float64)
        origin=np.ascontiguousarray(model.affine[:,3],dtype=np.float64)
        dims=np.ascontiguousarray(model.dims,dtype=np.int32)
        d=C.POINTER(C.c_double)
        code=self.lib.angular_mu_create(inv.ctypes.data_as(d),origin.ctypes.data_as(d),dims.ctypes.data_as(C.POINTER(C.c_int)),model.data.ctypes.data_as(C.POINTER(C.c_float)),C.byref(self.handle))
        if code:raise RuntimeError('Exact attenuation hierarchy initialization failed')
        self.mode='uniform-region-hierarchy' if self.lib.angular_mu_mode(self.handle) else 'voxel-dda'
    def close(self):
        if self.handle:
            self.lib.angular_mu_free(self.handle);self.handle=C.c_void_p()
    def __del__(self):
        if getattr(self,'handle',None):self.close()
    def __call__(self,a,b):
        if not self.handle:raise RuntimeError('Attenuation context is closed')
        a=np.ascontiguousarray(a,dtype=np.float64);b=np.ascontiguousarray(b,dtype=np.float64)
        if a.ndim!=2 or a.shape[1]!=3 or b.shape!=a.shape:raise ValueError('Photon endpoints must have matching N x 3 shapes')
        out=np.empty(len(a),dtype=np.float64);d=C.POINTER(C.c_double)
        code=self.lib.angular_mu_transmission(self.handle,a.ctypes.data_as(d),b.ctypes.data_as(d),len(a),out.ctypes.data_as(d))
        if code:raise RuntimeError('Exact photon-leg attenuation traversal failed')
        return out

def hierarchy_bytes(dims):
    """Conservative peak: compact map, block spans, hierarchy and axis lookup tables."""
    shape=[int(x) for x in dims];total=5*int(np.prod(shape))+8*sum(shape)+12
    while any(x>1 for x in shape):
        shape=[(x+1)//2 for x in shape];total+=4*int(np.prod(shape))
    return total

@lru_cache(maxsize=1)
def cached_voxel_transmission(base,descriptor,native_path):
    from miphys_voxel_attenuation_v68 import VoxelTransmission,location
    m=json.loads(descriptor);model=VoxelTransmission(location(base,m),m)
    return NativeVoxelTransmission(model,native_path) if native_path and not model.additional_shapes else model

def samples(a,b,na,nb,c,cfg,q,planes,path_order,attenuation=None,face_divisor=1):
    path=os.environ.get('MIPHYS_ANGULAR_NATIVE')
    if not path:return None
    lib=load(path);arrays=[]
    def d(a):
        x=np.ascontiguousarray(a,dtype=np.float64);arrays.append(x);return x.ctypes.data_as(C.POINTER(C.c_double))
    grid=np.ascontiguousarray(cfg['grid'],dtype=np.int32);spacing=np.asarray(cfg['fovMm'])/grid
    low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2;gx,gw=np.polynomial.legendre.leggauss(path_order)
    output=C.POINTER(Sample)();count=C.c_uint64()
    args=[d(a),d(b),d(na),d(nb),d(planes[0]),d(planes[1]),len(planes[1]),d(c['boreNormals']),len(c['boreNormals']),c['boreRadius'],grid.ctypes.data_as(C.POINTER(C.c_int)),d(low),d(spacing),float(np.prod(c['crystalSizeMm'][:2])),float(np.prod(spacing)),d(q['anglesRad']),d(q['weights']),len(q['weights']),q['azimuth'],d(gx),d(gw),path_order]
    if attenuation is not None:
        if not isinstance(attenuation,NativeVoxelTransmission) or attenuation.path!=path or not attenuation.handle:raise ValueError('Invalid fused attenuation context')
        code=lib.angular_samples_attenuated(*args,attenuation.handle,float(face_divisor),C.byref(output),C.byref(count))
    else:code=lib.angular_samples(*args,C.byref(output),C.byref(count))
    if code:raise RuntimeError('Angular integration failed (native code '+str(code)+')')
    try:
        if not count.value:return np.empty(0,dtype='<u4'),np.empty((0,3)),np.empty(0)
        data=np.ctypeslib.as_array(output,shape=(count.value,))
        positions=None if attenuation is not None else np.column_stack((data['x'],data['y'],data['z']))
        return data['voxel'].copy(),positions,data['p'].copy()
    finally:lib.angular_free(output)


def coefficients(a,b,na,nb,c,cfg,q,planes,path_order,attenuation=None,face_divisor=1,support=None):
    """Same quadrature, compact native voxel reduction, optional exact mask."""
    path=os.environ['MIPHYS_ANGULAR_NATIVE'];lib=load(path);arrays=[]
    if not hasattr(lib,'angular_coefficients'):raise RuntimeError('v81 coefficient runtime is missing; deploy all four updated tools together')
    def d(value):
        x=np.ascontiguousarray(value,dtype=np.float64);arrays.append(x);return x.ctypes.data_as(C.POINTER(C.c_double))
    grid=np.ascontiguousarray(cfg['grid'],dtype=np.int32);spacing=np.asarray(cfg['fovMm'])/grid
    low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2;gx,gw=np.polynomial.legendre.leggauss(path_order)
    mu=None
    if attenuation is not None:
        if not isinstance(attenuation,NativeVoxelTransmission) or attenuation.path!=path or not attenuation.handle:raise ValueError('Invalid fused attenuation context')
        mu=attenuation.handle
    labels=None;label=-1
    if support is not None:
        labels=support.labels.ctypes.data_as(C.POINTER(C.c_uint16));label=support.label
    output=C.POINTER(Coefficient)();count=C.c_uint64()
    code=lib.angular_coefficients(d(a),d(b),d(na),d(nb),d(planes[0]),d(planes[1]),len(planes[1]),d(c['boreNormals']),len(c['boreNormals']),c['boreRadius'],grid.ctypes.data_as(C.POINTER(C.c_int)),d(low),d(spacing),float(np.prod(c['crystalSizeMm'][:2])),float(np.prod(spacing)),d(q['anglesRad']),d(q['weights']),len(q['weights']),q['azimuth'],d(gx),d(gw),path_order,mu,float(face_divisor),labels,label,C.byref(output),C.byref(count))
    if code:raise RuntimeError('Angular coefficient integration failed (native code '+str(code)+')')
    try:
        if not count.value:return np.empty(0,dtype='<u4'),np.empty(0,dtype='<f8')
        data=np.ctypeslib.as_array(output,shape=(count.value,))
        v=data['voxel'].copy();p=data['p'].copy()
        if not np.all(np.isfinite(p)) or np.any(p<0):raise ValueError('Invalid accumulated angular coefficient')
        return v,p
    finally:lib.angular_free(output)
