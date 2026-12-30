"""Durable, content-addressed primary TOF projections, before downstream effects.

One atomic receipt per completed physical chunk. No acquisition ID, noise seed,
exposure, scatter, randoms or rate law enters this identity.
The exact effective source, physical operator, timing law and pair efficiency do.
Files remain reusable after a worker, rank, allocation or consuming run exits.
"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import numpy as np

CONTRACT='miphys-tof-primary-cache-v272'
HEADER=65536
PREFIX=struct.Struct('<8sQ32s')
MAGIC=b'MIPHT272'

def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def token(v):return hashlib.sha256(canonical(v)).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def array_digest(a):return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()

def dependencies(value):
    """Content-addressed descriptors survive a copy to another run directory."""
    if isinstance(value,list):return [dependencies(x) for x in value]
    if not isinstance(value,dict):return value
    return {k:dependencies(v) for k,v in value.items()
            if not (k in ('path','file') and ('sha256' in value or 'sha256Raw' in value))}

def implementation():
    # Conservative source identity. Settings are keyed by actual stage inputs;
    # a different numerical implementation never silently consumes old results.
    names=('miphys_tof_v106.py','miphys_intrinsic_pipeline_v93.py','miphys_cached_projector.py',
           'miphys_directional_cpu_v257.py','miphys_cpu_recipe_native_v257.py','miphys_cpu_recipe_v257.cpp',
           'miphys_directional_projector_v149.py','miphys_directional_projector_v193.cpp',
           'miphys_directional_projector_v149.cpp','miphys_energy_efficiency_v95.py',
           'miphys_directional_compact_v142.py','miphys_directional_attenuation_v141.py',
           'miphys_tof_cache_v272.py','miphys_tof_kernel_cache_v273.py','miphys_crystals_v107.py','miphys_cpu_recipe_native_v253.py',
           'miphys_cpu_recipe_encode_v253.cpp','miphys_cpu_recipe_codec_v253.py','miphys_native_runtime_v212.py',
           'miphys_directional_detector_v111.py','miphys_directional_native_v146.cpp',
           'miphys_directional_cpu_v193.py','miphys_directional_clip_v193.cpp',
           'miphys_voxel_attenuation_v68.py','cached_effects.py')
    return {n:digest(Path(__file__).with_name(n)) for n in names}

def stage_identity(op,image,timing,request,command):
    return dict(contract=CONTRACT,cpuProjectorVersion=request.get('cpuProjectorVersion',0),operator=dependencies(op.manifest),
        selection=dict(start=op.start,stop=op.stop,factor=op.factor,shape=list(op.shape),scale=op.coefficient_scale),
        source=dict(shape=list(image.shape),dtype=image.dtype.str,sha256=array_digest(image)),
        timing={k:timing[k] for k in ('contract','settings','timing','sign','tails') if k in timing},
        efficiency=dependencies(request.get('energyEfficiencyModel')),
        crystalFactors=dependencies(request.get('crystalModel')) if not request.get('empiricalDetectorModel') else None,
        pairEffects={k:request.get('acquisitionPhysics',{}).get(k,False) for k in ('energyEfficiency','crystalVariation')},
        subsets=command['subsets'],subset=command['subset'],implementation=implementation())

class Cache:
    def __init__(self,folder,identity):
        self.identity=identity;self.key=token(identity);self.folder=Path(folder)/self.key
        self.folder.mkdir(parents=True,exist_ok=True)
        receipt=self.folder/'identity.json'
        with (self.folder/'identity.lock').open('a+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            if receipt.exists():
                if token(json.loads(receipt.read_text()))!=self.key:raise ValueError('TOF cache identity receipt mismatch')
            else:
                from miphys_cpu_recipe_store_v253 import atomic
                atomic(receipt,identity)
        self.hits=self.built=0
    def path(self,i):
        if type(i) is not int or i<0:raise ValueError('Invalid TOF chunk index')
        return self.folder/('%06d.bin'%i)
    @contextlib.contextmanager
    def chunk(self,i,shape):
        # A per-chunk lock prevents duplicate work across concurrent runs. A
        # killed writer releases it; only the atomic published file is trusted.
        p=self.path(i)
        with p.with_suffix('.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            p.with_suffix('.partial').unlink(missing_ok=True)
            value=self.read(i,shape) if p.exists() else None
            yield value
    def read(self,i,shape):
        p=self.path(i);expected=int(np.prod(shape))*8
        with p.open('rb') as f:
            raw=f.read(PREFIX.size)
            if len(raw)!=PREFIX.size:raise ValueError('Truncated TOF cache header')
            magic,n,sha=PREFIX.unpack(raw)
            if magic!=MAGIC or not 0<n<HEADER-PREFIX.size:raise ValueError('Invalid TOF cache header')
            raw=f.read(n)
            if hashlib.sha256(raw).digest()!=sha:raise ValueError('TOF cache receipt checksum mismatch')
            d=json.loads(raw)
            if d.get('key')!=self.key or d.get('chunk')!=i or d.get('shape')!=list(shape) or d.get('bytes')!=expected or os.fstat(f.fileno()).st_size!=HEADER+expected:raise ValueError('TOF cache identity/length mismatch')
            f.seek(HEADER);value=np.fromfile(f,dtype='<f8',count=expected//8).reshape(shape)
        if array_digest(value)!=d['sha256'] or not np.isfinite(value).all():raise ValueError('TOF cache payload checksum/nonfinite failure')
        self.hits+=1;return value
    def save(self,i,value):
        value=np.ascontiguousarray(value,dtype='<f8')
        if not np.isfinite(value).all():raise ValueError('Cannot cache nonfinite TOF projection')
        import shutil
        if shutil.disk_usage(self.folder).free < value.nbytes+HEADER+2*2**30:raise OSError('Insufficient storage to commit this TOF chunk. Previously committed chunks remain cached; free space or increase the allocation before retrying.')
        p=self.path(i);tmp=p.with_suffix('.partial')
        meta=canonical(dict(key=self.key,chunk=i,shape=list(value.shape),bytes=value.nbytes,sha256=array_digest(value)))
        try:
            with tmp.open('xb') as f:
                f.write(PREFIX.pack(MAGIC,len(meta),hashlib.sha256(meta).digest()));f.write(meta);f.seek(HEADER)
                value.tofile(f);f.flush();os.fsync(f.fileno())
            os.replace(tmp,p)
            fd=os.open(self.folder,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
        finally:tmp.unlink(missing_ok=True)
        self.built+=1
    def report(self,root):
        from miphys_cpu_recipe_store_v253 import atomic
        import socket
        folder=Path(root)/'tof-cache-profiles-v272';folder.mkdir(exist_ok=True)
        atomic(folder/(socket.gethostname()+'-'+str(os.getpid())+'.json'),dict(contract=CONTRACT,key=self.key,path=str(self.folder),chunksReused=self.hits,chunksBuilt=self.built,updatedAt=time.time()))
