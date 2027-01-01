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

def _contact(m, data):
    """Verify a table approached from -Y, including fractional boundary cells."""
    dims, a = metadata(m)
    step = np.diag(a[:, :3])
    if np.any(a[:, :3] != np.diag(step)):
        raise ValueError('Support contact needs an axis-aligned map in scanner coordinates')
    bg = m['supportBackgroundCmInv']
    if (type(bg) not in (int, float) or not 0 <= bg <= float(np.finfo('f4').max)
            or (bg > 0 and np.float32(bg) == 0)):
        raise ValueError('Invalid support background coefficient')
    # The map is stored in float32. Equality with the explicit exterior
    # material is exact in that representation, never a low-mu threshold.
    mu = np.asarray(data).reshape(tuple(dims[::-1]))
    background = np.float32(bg)
    if mu.min() != background or (background > 0 and mu.max() == background):
        raise ValueError('Declared support background does not match the minimum of a nonuniform map')
    axes = [a[k, 3] + np.arange(n)*step[k] for k, n in enumerate(dims)]
    half = abs(step)/2
    high_x = -np.inf
    volume = contact = depth = 0.
    shapes = m['additionalShapes']
    if not shapes:
        raise ValueError('Missing attenuation support')
    for s in shapes:
        if s['type'] != 'box' or s['mu'] <= float(background)/10:
            raise ValueError('Contact requires support boxes denser than the declared exterior')
        c, h = np.asarray(s['center']), np.asarray(s['half'])
        lo, hi = c-h, c+h
        if lo[0] < high_x - 1e-8:
            raise ValueError('Support segments must be ordered and disjoint in X')
        high_x = hi[0]
        widths = [np.minimum(axis+half[k], hi[k])-np.maximum(axis-half[k], lo[k])
                  for k, axis in enumerate(axes)]
        x, y, z = [np.flatnonzero(d > 1e-8) for d in widths]
        if not (x.size and y.size and z.size):
            continue
        # Inspect full voxel extents, including grazing intersections. Only
        # contact below the centre of the first solid layer is admissible.
        # Process one Y plane at a time, with bounded temporaries.
        dx, dy, dz = (w[i] for w, i in zip(widths, (x,y,z)))
        batch = max(1, 262144//len(x))
        for j, width in zip(y, dy):
            penetration = float(hi[1] - (axes[1][j]-half[1]))
            for start in range(0, len(z), batch):
                part = slice(start, start+batch)
                solid = mu[z[part,None], j, x] != background
                if solid.any():
                    if hi[1] >= axes[1][j]:
                        raise ValueError(f'Support crosses a foreground voxel centre at Y = {axes[1][j]:g} mm. '
                                         'Review placement or supply a resolved combined map.')
                    depth = max(depth, penetration)
                    contact += float(width * (dz[part] @ (solid @ dx)))
                volume += float(width * dz[part].sum() * dx.sum())
    return dict(backgroundCmInv=float(bg), displacedBackgroundMm3=round(volume-contact, 6),
                retainedMaterialMm3=round(contact, 6), maxContactMm=round(depth, 9))


def _support_intervals(a, b, shapes):
    """Store only segments crossed by at least one ray in this batch."""
    from cached_effects import shape_interval
    intervals = []
    total = np.zeros(len(a))
    for shape in shapes:
        lo, hi = shape_interval(a, b, shape)
        if np.any(hi > lo):
            total += (hi-lo)*shape['mu']
            intervals.append((lo, hi, shape['mu']))
    return total*np.linalg.norm(b-a, axis=1), intervals


def _remove_overlap(terms, rows, ix, length, mid, scale, background, air, intervals):
    """Charge each physical interval once, including fractional voxel chords."""
    distance, grid_length = scale
    delta = length/(2*grid_length[rows])
    left, right = mid-delta, mid+delta
    for lo, hi, support_mu in intervals:
        hit = np.flatnonzero(hi[ix] > lo[ix])
        if not len(hit):
            continue
        # Chords are grouped by ray. Avoid expanding every support interval
        # against all the chords of rays that miss it.
        start = np.searchsorted(rows, hit)
        stop = np.searchsorted(rows, hit, side='right')
        for first, last in zip(start, stop):
            if first == last:
                continue
            ray = rows[first]
            sl = slice(first, last)
            overlap = np.maximum(0., np.minimum(right[sl], hi[ix[ray]]) -
                                 np.maximum(left[sl], lo[ix[ray]]))
            terms[sl] -= overlap * distance[ray] * np.where(background[sl], air, support_mu)


def validate_additional_shapes(m, data=None):
 """Conservative separation guard: never silently double-count map materials."""
 if 'supportBackgroundCmInv' in m:
  if m.get('composition')!='support-contact-v1' or data is None:
   raise ValueError('Missing contact composition or attenuation samples')
  result=_contact(m,data)
  if 'supportContact' in m and result!=m['supportContact']:
   raise ValueError('Frozen support contact differs from the supplied map')
  return result
 dims,a=metadata(m)
 corners=np.array([[x,y,z] for x in [-.5,dims[0]-.5] for y in [-.5,dims[1]-.5] for z in [-.5,dims[2]-.5]])@a[:,:3].T+a[:,3]
 low=corners.min(axis=0);high=corners.max(axis=0)
 for s in m.get('additionalShapes',[]):
  half=np.array(s['half'] if s['type']=='box' else [s['radius'],s['radius'],s.get('halfZ',s['radius'])])
  c=np.array(s['center'])
  if np.all(np.minimum(high,c+half)-np.maximum(low,c-half)>1e-8):
   raise ValueError('Separate material intersects the mu-map bounds. Check support placement. For contact with known exterior material, declare --support-background-cm-inv MU or supply a resolved combined map.')

class VoxelTransmission:
 def __init__(self,path,m,*,in_memory=False,buffer=None):
  self.additional_shapes=m.get('additionalShapes',[])
  self.dims,self.affine=metadata(m);self.inverse=np.linalg.inv(self.affine[:,:3])
  if in_memory:
   self.data=np.fromfile(path,dtype='<f4') if buffer is None else np.frombuffer(buffer,dtype='<f4')
   if (self.data.size!=np.prod(self.dims) or hashlib.sha256(self.data).hexdigest()!=m['sha256']
       or not np.isfinite(self.data).all() or np.any(self.data<0)):
    raise ValueError('Invalid native attenuation map for singles')
  else:
   self.data=np.memmap(path,dtype='<f4',mode='r',shape=(int(np.prod(self.dims)),))
  self.contact=validate_additional_shapes(m,self.data)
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
  if self.contact:
   air=float(np.float32(self.contact['backgroundCmInv']))
   support_tau,intervals=_support_intervals(a,b,self.additional_shapes)
  ids=np.flatnonzero(valid)
  for start in range(0,len(ids),64):
   ix=ids[start:start+64]
   result=chords(p[ix],q[ix],self.dims,low,high,enter[ix],leave[ix],return_midpoint=bool(self.contact))
   rows,vox,length=result[:3]
   physical=np.linalg.norm(b[ix]-a[ix],axis=1)
   grid_length=np.linalg.norm(d[ix],axis=1)
   ratio=physical/grid_length
   terms=length*ratio[rows]*self.data[vox]/10.
   if self.contact:
    _remove_overlap(terms,rows,ix,length,result[3],(physical,grid_length),self.data[vox]==air,air/10.,intervals)
   tau=np.bincount(rows,weights=terms,minlength=len(ix))
   if self.contact:support_tau[ix]+=tau
   else:out[ix]=np.exp(-tau)
  if self.contact:return np.exp(-support_tau)
  if self.additional_shapes:
   from cached_effects import transmission
   out*=transmission(a,b,self.additional_shapes)
  return out
