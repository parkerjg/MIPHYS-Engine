"""Native voxel μ-map line integrals in world mm; values are cm^-1.

Voxel centers are defined by the supplied 3x4 affine. Piecewise-constant cells
extend half a voxel around each center. Integrate the entire detector segment,
not just its intersection with the emission/reconstruction grid.
"""
import fcntl,hashlib,json,os,shutil,uuid
from pathlib import Path
import numpy as np

def metadata(m):
 if m.get('contract')!='miphys-voxel-mu-v68' or m.get('units')!='cm^-1' or m.get('dtype')!='float32-le':raise ValueError('Invalid voxel attenuation contract or units')
 dims=np.asarray(m['dims'])
 if dims.shape!=(3,) or not np.issubdtype(dims.dtype,np.integer) or np.any(dims<1) or np.prod(dims)>67108864:raise ValueError('Invalid μ-map dimensions')
 a=np.asarray(m['affineMm'],dtype=float)
 if a.shape!=(12,) or not np.all(np.isfinite(a)):raise ValueError('Invalid μ-map affine')
 a=a.reshape(3,4)
 if abs(np.linalg.det(a[:,:3]))<1e-12:raise ValueError('Singular μ-map affine')
 sha=m.get('sha256','')
 if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):raise ValueError('Invalid μ-map hash')
 return dims,a

def location(base,m):return Path(base)/'material-maps-v68'/m['sha256']/'mu.f32'

def prepare(base,m):
 dims,a=metadata(m);p=location(base,m);p.parent.mkdir(parents=True,exist_ok=True)
 with (p.parent/'prepare.lock').open('a+b') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  n=int(np.prod(dims))*4
  if (p.parent/'complete').exists():
   if p.stat().st_size!=n:raise ValueError('Shared μ-map size mismatch')
   return p
  source=Path(m['path']);tmp=p.with_name('mu.tmp-'+uuid.uuid4().hex);h=hashlib.sha256()
  try:
   with source.open('rb') as src,tmp.open('wb') as dst:
    for b in iter(lambda:src.read(1024*1024),b''):h.update(b);dst.write(b)
    dst.flush();os.fsync(dst.fileno())
   if tmp.stat().st_size!=n or h.hexdigest()!=m['sha256']:raise ValueError('μ-map checksum mismatch')
   data=np.memmap(tmp,dtype='<f4',mode='r')
   for start in range(0,len(data),1048576):
    v=data[start:start+1048576]
    if not np.all(np.isfinite(v)) or np.any(v<0):raise ValueError('μ-map values must be finite and nonnegative')
   del data
   tmp.replace(p);(p.parent/'complete').write_text(m['sha256'])
  finally:
   if tmp.exists():tmp.unlink()
 return p

def validate_additional_shapes(m):
 """Conservative separation guard: never silently double-count map materials."""
 dims,a=metadata(m)
 corners=np.array([[x,y,z] for x in [-.5,dims[0]-.5] for y in [-.5,dims[1]-.5] for z in [-.5,dims[2]-.5]])@a[:,:3].T+a[:,3]
 low=corners.min(axis=0);high=corners.max(axis=0)
 for s in m.get('additionalShapes',[]):
  half=np.array(s['half'] if s['type']=='box' else [s['radius'],s['radius'],s.get('halfZ',s['radius'])])
  c=np.array(s['center'])
  if np.all(np.minimum(high,c+half)-np.maximum(low,c-half)>1e-8):
   raise ValueError('Separate material intersects the mu-map bounds; provide a resolved combined map to avoid double counting. No material was omitted.')

class VoxelTransmission:
 def __init__(self,path,m,*,in_memory=False,buffer=None):
  self.additional_shapes=m.get('additionalShapes',[]);validate_additional_shapes(m)
  self.dims,self.affine=metadata(m);self.inverse=np.linalg.inv(self.affine[:,:3])
  if in_memory:
   self.data=np.fromfile(path,dtype='<f4') if buffer is None else np.frombuffer(buffer,dtype='<f4')
   if (self.data.size!=np.prod(self.dims) or hashlib.sha256(self.data).hexdigest()!=m['sha256']
       or not np.isfinite(self.data).all() or np.any(self.data<0)):
    raise ValueError('Invalid native attenuation map for singles')
  else:
   self.data=np.memmap(path,dtype='<f4',mode='r',shape=(int(np.prod(self.dims)),))
 def __call__(self,a,b):
  from miphys_siddon_part1 import chords
  a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
  p=(a-self.affine[:,3])@self.inverse.T;q=(b-self.affine[:,3])@self.inverse.T
  d=q-p;low=np.full(3,-.5);high=self.dims-.5
  enter=np.zeros(len(a));leave=np.ones(len(a));valid=np.ones(len(a),dtype=bool)
  for k in range(3):
   moving=d[:,k]!=0
   valid&=moving|((p[:,k]>=low[k])&(p[:,k]<high[k]))
   lo=np.full(len(a),-np.inf);hi=np.full(len(a),np.inf)
   x=np.zeros(len(a));y=np.zeros(len(a))
   np.divide(low[k]-p[:,k],d[:,k],out=x,where=moving);np.divide(high[k]-p[:,k],d[:,k],out=y,where=moving)
   lo[moving]=np.minimum(x[moving],y[moving]);hi[moving]=np.maximum(x[moving],y[moving])
   enter=np.maximum(enter,lo);leave=np.minimum(leave,hi)
  valid&=leave>enter;out=np.ones(len(a))
  # Bound temporary crossing arrays independently of map and scanner size.
  ids=np.flatnonzero(valid)
  for start in range(0,len(ids),64):
   ix=ids[start:start+64]
   rows,vox,length=chords(p[ix],q[ix],self.dims,low,high,enter[ix],leave[ix])
   ratio=np.linalg.norm(b[ix]-a[ix],axis=1)/np.linalg.norm(d[ix],axis=1)
   tau=np.bincount(rows,weights=length*ratio[rows]*self.data[vox]/10.,minlength=len(ix))
   out[ix]=np.exp(-tau)
  if self.additional_shapes:
   from cached_effects import transmission
   out*=transmission(a,b,self.additional_shapes)
  return out
