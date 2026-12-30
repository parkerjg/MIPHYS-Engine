"""Deterministic, material-dependent source displacement; explicit matched adjoint.

R = sum_m C_m M_m; R.T = sum_m M_m C_m.T. Material masks are on the
projector's native grid. This is a local homogeneous-kernel approximation,
not transport through material interfaces. Kernels are conditional per positron.
Uniform source/destination voxel volumes are integrated, including the origin
singularity. No Gaussian substitution, tail renormalization, or image rescaling.
"""
import fcntl, hashlib, itertools, json, os, uuid
from functools import lru_cache
from pathlib import Path
import numpy as np
from miphys_range_library_v1 import KernelLibrary, RangeKernel

CONTRACT='miphys-material-range-v69r'
INTEGRATOR='tent-cell-gauss-duffy-v1'
BOUNDARY='zero-exterior'
BASIS='uniform-source-and-destination-voxel'
TAIL=1e-10

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def descriptor(source):
    d=source.get('positronRangeModel')
    if d is None:return None
    if (d.get('contract')!=CONTRACT or d.get('boundary')!=BOUNDARY or
        d.get('basis')!=BASIS or d.get('interfaceModel')!='source-material-local-kernel'):
        raise ValueError('Unsupported positron range model; historical models are not reinterpreted')
    return d

def identity(d):
    if d is None:return None
    out=json.loads(json.dumps(d));out['materialMap'].pop('path',None);out.pop('assetCache',None)
    return out

def summary(d):
    if d is None:return None
    return dict(contract=CONTRACT,isotope=d['isotope'],catalogSha256=d['catalogSha256'],
        modelSha256=fingerprint(identity(d)),interfaceModel=d['interfaceModel'],
        materialMapSha256=d['materialMap']['sha256'],materialSampling=d['materialMap'].get('sampling'),
        materials={label:{key:entry.get(key) for key in ('material','kind','backend','reference_model','relative_electron_density','cache_key')}
                   for label,entry in d['kernels'].items()},boundary=BOUNDARY,basis=BASIS,
        note='Local homogeneous source-material kernels; crossing material interfaces is approximate. Complete frozen coefficients are in acquisition request.json.')

def freeze(d):
    """Resolve once at acquisition. Recons use the saved concrete coefficients."""
    descriptor({'positronRangeModel':d})
    if 'kernels' in d:return d
    lib=KernelLibrary()
    if d['catalogSha256']!=lib.catalog_sha256:raise ValueError('Range catalog changed before execution; resubmit')
    d=json.loads(json.dumps(d));d['kernels']={}
    for m in d['materials']:
        if m.get('catalogMaterial'):
            k=lib.kernel(d['isotope'],m['catalogMaterial'],allow_estimate=True)
        else:
            rho=float(m['densityGcm3']);fractions=m['massFractions']
            # Only a composition+density match selects a published direct fit.
            match=next((key for key,value in lib.catalog['materials'].items()
                if abs(rho-value['density_g_cm3'])<1e-8 and
                set(fractions)==set(value['mass_fractions']) and
                all(abs(fractions[e]-value['mass_fractions'][e])<1e-5 for e in fractions)),None)
            k=lib.kernel(d['isotope'],match,allow_estimate=True) if match else lib.custom_material(
                d['isotope'],rho,fractions,name=m.get('name','custom'))
        d['kernels'][str(m['label'])]=k.metadata
    return d

@lru_cache(maxsize=16)
def quadrature(order):
    x,w=np.polynomial.legendre.leggauss(order);x=(x+1)/2;w=w/2
    q=np.array(list(itertools.product(x,repeat=3)))
    weight=np.prod(np.array(list(itertools.product(w,repeat=3))),axis=1)
    tent=np.array([np.prod(np.where(np.array(b),q,1-q),axis=1) for b in itertools.product((0,1),repeat=3)])
    return q,weight,tent

def origin_integral(k,h,order):
    # Split the first octant cell into three pyramids. The Duffy Jacobian
    # cancels r^-2; Jacobi quadrature handles the remaining t^(n_min-1).
    from scipy.special import roots_jacobi
    if len(k.branches)>1:
        total=np.zeros(8)
        for b in k.branches:
            entry=k.metadata;entry['branches']=[dict(weight=1.,a_per_mm=b.a_per_mm,b_per_mm=b.b_per_mm,c_per_mm=b.c_per_mm,n=b.n)]
            total+=b.weight*origin_integral(RangeKernel(entry,k.catalog_sha256),h,order)
        return total
    power=min(b.n for b in k.branches)
    t,wt=roots_jacobi(order,0,power-1);t=(t+1)/2;wt=wt/(2**power)
    u,wu=np.polynomial.legendre.leggauss(order);u=(u+1)/2;wu=wu/2
    T,U,V=np.meshgrid(t,u,u,indexing='ij');W=wt[:,None,None]*wu[None,:,None]*wu[None,None,:]
    result=np.zeros(8)
    for axis in range(3):
        q=np.stack((T,T*U,T*V),axis=-1);q=np.roll(q,axis,axis=-1)
        r=np.linalg.norm(q*h,axis=-1)
        density=k.density_3d(r)*np.prod(h)*T**(3-power)*W
        for i,b in enumerate(itertools.product((0,1),repeat=3)):
            result[i]+=np.sum(density*np.prod(np.where(b,q,1-q),axis=-1))
    return result

def cell_integral(k,h,cells,order):
    q,w,tent=quadrature(order)
    r=np.linalg.norm((cells[:,None,:]+q[None,:,:])*h,axis=-1)
    density=k.density_3d(r)*np.prod(h)*w
    return density@tent.T

def integrate(k,spacing,shape):
    """Integrate the triangular source/destination overlap, not rho(center).

    Reflection symmetry is exact. The finite grid bounds unnecessary offsets;
    missing probability is never added back. Refinement estimates numerical
    error, distinct from uncertainty in the published physical fit.
    """
    h=np.asarray(spacing,float);shape=np.asarray(shape,int)
    if h.shape!=(3,) or np.any(h<=0) or not np.isfinite(h).all() or np.any(shape<1):raise ValueError('Invalid range grid')
    radius=k.quantile(1-TAIL)
    n=np.minimum(np.ceil(radius/h).astype(int),shape-1)
    if np.prod(2*n+1)>40000000:raise ValueError('Range stencil exceeds 40 million coefficients; use a smaller native domain or coarser grid')
    half=np.zeros(tuple(n+1));cells_shape=n+1;error=0.;refined=0
    bits=np.array(list(itertools.product((0,1),repeat=3)))
    def deposit(cells,values):
        for b,col in zip(bits,values.T):
            dst=cells+b;keep=np.all(dst<=n,axis=1)
            np.add.at(half,tuple(dst[keep].T),col[keep])
    previous=origin_integral(k,h,16)
    for order in (32,64,96):
        current=origin_integral(k,h,order);delta=np.abs(current-previous).sum()
        if delta<2e-10:break
        previous=current
    if delta>2e-8:raise ValueError('Range origin quadrature did not converge')
    deposit(np.zeros((1,3),int),current[None,:]);error+=delta
    total=int(np.prod(cells_shape))
    for first in range(1,total,1024):
        cells=np.array(np.unravel_index(np.arange(first,min(first+1024,total)),cells_shape)).T
        low=cell_integral(k,h,cells,2);high=cell_integral(k,h,cells,4)
        delta=np.abs(high-low).sum(axis=1)
        unresolved=delta>1e-6*high.sum(axis=1)+1e-16
        for order in (8,12,20,32,48):
            if not unresolved.any():break
            idx=np.flatnonzero(unresolved);refined+=len(idx)
            better=cell_integral(k,h,cells[idx],order)
            delta[idx]=np.abs(better-high[idx]).sum(axis=1);high[idx]=better
            unresolved=delta>1e-6*high.sum(axis=1)+1e-16
        if unresolved.any():raise ValueError('Range voxel quadrature did not converge')
        error+=delta.sum();deposit(cells,high)
    # At an offset of zero, both signs of that displacement contribute.
    for axis in range(3):
        sl=[slice(None)]*3;sl[axis]=0;half[tuple(sl)]*=2
    out=half
    for axis in range(3):out=np.concatenate((np.flip(np.take(out,np.arange(1,n[axis]+1),axis=axis),axis=axis),out),axis=axis)
    mass=float(out.sum());error*=8
    if not np.isfinite(out).all() or out.min()<0 or mass>1+2e-6 or error>2e-6:raise ValueError('Range probability integration failed')
    report=dict(integrator=INTEGRATOR,spacingZYX=h.tolist(),shape=list(out.shape),
        integratedMass=mass,omittedOffsetMassEstimate=max(0.,1-mass),
        quadratureL1RefinementEstimate=float(error),tailProbabilityBound=TAIL,
        tailRadiusMm=radius,refinedCells=refined,normalization='none')
    return out,report

def stencil(entry,spacing,shape,folder):
    entry=dict(entry);catalog=entry.pop('catalog_sha256');entry.pop('cache_key',None)
    k=RangeKernel(entry,catalog)
    desc=dict(branches=entry['branches'],catalogSha256=catalog,spacingZYX=list(spacing),domainShapeZYX=list(shape),
        integrator=INTEGRATOR,basis=BASIS,tail=TAIL,implementation={
            name:file_hash(Path(__file__).with_name(name)) for name in ('miphys_positron_range_v69.py','miphys_range_library_v1.py')})
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);key=fingerprint(desc)
    path=folder/(key+'.npy');meta=folder/(key+'.json')
    with (folder/(key+'.lock')).open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if meta.exists():
            report=json.loads(meta.read_text())
            if report['descriptor']!=desc or file_hash(path)!=report['sha256']:raise ValueError('Range stencil cache checksum/identity mismatch')
            return np.load(path,allow_pickle=False,mmap_mode='r'),{**report,'cacheHit':True}
        print('Integrating reusable positron kernel: '+entry.get('material','material'),flush=True)
        value,report=integrate(k,spacing,shape)
        tmp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
        with tmp.open('wb') as f:np.save(f,value,allow_pickle=False);f.flush();os.fsync(f.fileno())
        tmp.replace(path);report.update(descriptor=desc,sha256=file_hash(path))
        from miphys_attenuation_v66 import atomic
        atomic(meta,report)
        return np.load(path,allow_pickle=False,mmap_mode='r'),{**report,'cacheHit':False}

class Displacement:
    def __init__(self,k):self.kernel=k
    def _apply(self,image,k):
        from scipy.signal import fftconvolve
        image=np.asarray(image,dtype=float)
        if image.ndim!=3 or not np.isfinite(image).all():raise ValueError('Invalid range input')
        if k.size<=729:
            # Explicit shifts retain every nonzero weight. Some generic spatial
            # filters discard weights below machine epsilon, which is unsafe
            # for sensitivity ratios at the edge of sparse angular support.
            out=np.zeros_like(image);center=np.array(k.shape)//2
            for offset in np.argwhere(k!=0):
                delta=offset-center
                if any(abs(int(d))>=n for d,n in zip(delta,image.shape)):continue
                dest=tuple(slice(max(0,int(d)),min(n,n+int(d))) for d,n in zip(delta,image.shape))
                src=tuple(slice(max(0,-int(d)),min(n,n-int(d))) for d,n in zip(delta,image.shape))
                out[dest]+=float(k[tuple(offset)])*image[src]
        else:
            out=fftconvolve(image,k,mode='same')
            # This is an INTEGER reachability convolution, not a coefficient
            # threshold. Remove only mathematically unreachable destinations;
            # never drop a small positive physical stencil coefficient.
            support=fftconvolve((image!=0).astype(float),(k!=0).astype(float),mode='same')
            out[support<.5]=0.

        if np.all(image>=0):
            tol=1e-12*max(float(image.max()),1e-300)
            if out.min() < -tol:raise ValueError('Range FFT positivity failure')
            out=np.maximum(out,0)
        return out
    def forward(self,image):return self._apply(image,self.kernel)
    def transpose(self,image):return self._apply(image,self.kernel[::-1,::-1,::-1])

class MaterialDisplacement:
    def __init__(self,labels,components,reports):self.labels=labels;self.components=components;self.reports=reports
    def forward(self,image):
        image=np.asarray(image,float)
        if image.shape!=self.labels.shape:raise ValueError('Range image/native material grid mismatch')
        out=np.zeros_like(image)
        for label,C in self.components.items():
            source=np.where(self.labels==label,image,0)
            if np.any(source):out+=C.forward(source)
        return out
    def transpose(self,image):
        image=np.asarray(image,float)
        if image.shape!=self.labels.shape:raise ValueError('Range transpose/native material grid mismatch')
        out=np.zeros_like(image)
        for label,C in self.components.items():
            mask=self.labels==label;back=C.transpose(image);out[mask]=back[mask]
        return out

def operator(configuration,d):
    return _operator(json.dumps(configuration,sort_keys=True),json.dumps(d,sort_keys=True))

@lru_cache(maxsize=2)
def _operator(configuration_json,descriptor_json):
    configuration=json.loads(configuration_json);d=json.loads(descriptor_json)
    descriptor({'positronRangeModel':d})
    if 'kernels' not in d:raise ValueError('Freeze concrete range coefficients before projection')
    shape=tuple(configuration['grid'][::-1]);spacing=tuple((np.asarray(configuration['fovMm'])/configuration['grid'])[::-1])
    m=d['materialMap'];path=Path(m['path'])
    if tuple(m['dims'][::-1])!=shape or m['grid']!={k:configuration[k] for k in ('grid','fovMm','centerMm')}:raise ValueError('Frozen range material grid differs from selected projector')
    if path.stat().st_size!=int(np.prod(shape))*2 or file_hash(path)!=m['sha256']:raise ValueError('Range material checksum/dimensions mismatch')
    labels=np.fromfile(path,dtype='<u2').reshape(shape)
    components={};reports={};equivalent={}
    for label in np.unique(labels):
        if label==65535:continue # Explicit vacuum: no annihilations in this local model.
        entry=d['kernels'].get(str(label))
        if entry is None:raise ValueError('No concrete range kernel for material label '+str(label))
        signature=fingerprint(entry['branches'])
        if signature in equivalent:
            canonical=equivalent[signature];labels[labels==label]=canonical
            reports[str(label)]={**reports[str(canonical)],'sharedWithMaterial':int(canonical)}
            continue
        value,report=stencil(entry,spacing,shape,d['assetCache'])
        components[int(label)]=Displacement(value);reports[str(label)]=report
        equivalent[signature]=int(label)
    return MaterialDisplacement(labels,components,reports)
