"""Explicit acquisition models around the immutable saved projector.

Only analytic attenuation is a physical transport calculation here. Gaussian
range/non-collinearity and uniform-pair backgrounds are opt-in surrogates, not
Geant4-equivalent models. No reconstruction correction is implied.
"""
import json
from pathlib import Path
import numpy as np

DEFAULTS = dict(attenuation=False, poisson=True, rangeFwhmMm=0.,
               noncollinearityFwhmMm=0., scatterFraction=0., randomFraction=0.)

def settings(raw=None):
    raw={} if raw is None else raw
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS):
        raise ValueError('Unknown acquisition effect')
    out=dict(DEFAULTS,**raw)
    for key in ['attenuation','poisson']:
        if type(out[key]) is not bool:raise ValueError(key+' must be boolean')
    for key in ['rangeFwhmMm','noncollinearityFwhmMm','scatterFraction','randomFraction']:
        value=out[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or value<0:
            raise ValueError('Invalid '+key)
        if value>(20 if key.endswith('Mm') else .9):raise ValueError(key+' exceeds model limit')
    if out['scatterFraction']+out['randomFraction']>=.95:
        raise ValueError('Combined background fraction must be below 95%')
    return out

def gaussian_cell_kernel(fwhm, spacing):
    """Cell-to-cell average of a Gaussian convolution of piecewise constant x.

    Unlike a Gaussian sampled at voxel centers, this retains subvoxel blurring.
    The integral is over both source and destination cells. Kernel truncates at
    eight sigma plus a voxel; outside-image activity is lost, never reflected.
    """
    from scipy.special import ndtr
    if fwhm==0:return np.ones(1)
    sigma=fwhm/np.sqrt(8*np.log(2))
    radius=int(np.ceil(8*sigma/spacing))+1
    v=np.arange(-radius,radius+1)*spacing
    def H(t):
        u=t/sigma
        return t*ndtr(u)+sigma*np.exp(-.5*u*u)/np.sqrt(2*np.pi)
    w=np.maximum((H(v+spacing)-2*H(v)+H(v-spacing))/spacing,0)
    w=(w+w[::-1])/2
    return w/w.sum()

def blurred_source(truth, cfg, effects):
    from scipy.ndimage import convolve1d
    # Independent Gaussian approximations compose by adding variances.
    fwhm=np.hypot(effects['rangeFwhmMm'],effects['noncollinearityFwhmMm'])
    if fwhm==0:return np.array(truth,dtype=float,copy=True)
    out=np.array(truth,dtype=float,copy=True)
    spacing=(np.asarray(cfg['fovMm'])/np.asarray(cfg['grid']))[::-1]
    for axis,d in enumerate(spacing):
        out=convolve1d(out,gaussian_cell_kernel(fwhm,d),axis=axis,mode='constant',cval=0.)
    return out

def _xyz(value):
    if not isinstance(value,dict):raise ValueError('Missing geometric coordinates')
    a=np.array([value.get(k,0) for k in 'xyz'],dtype=float)
    if not np.all(np.isfinite(a)):raise ValueError('Nonfinite coordinates')
    return a

def attenuation_shapes(experiment, skip_voxel=False):
    """Resolve analytic frozen scene, rejecting unsupported material geometry.

    Scene objects are authoritative when present, including hidden objects.
    Legacy attenuation is used only when no attenuation-bound object exists.
    Overlapping material shapes are rejected at ray integration (no double mu).
    """
    shapes=[]
    objects=experiment.get('scene',{}).get('objects',[])
    bound=any('attenuation' in o.get('legacyBindings',[]) for o in objects)
    for obj in objects:
        if obj.get('visible',True) is False or 'attenuator' not in obj.get('roles',[]):continue
        if skip_voxel and obj.get('geometry',{}).get('type')=='voxel':continue
        if obj.get('geometry',{}).get('type')=='curved-slab':
            shapes.extend(table_shapes(obj));continue
        shapes.append(_shape(obj.get('geometry',{}),obj.get('material',{}).get('mu511CmInv'),
                             obj.get('transform',{}),obj.get('id','scene attenuator')))
    att=experiment.get('attenuation')
    if not bound and isinstance(att,dict) and att.get('enabled',True) is not False:
        geom=att.get('geometry',{})
        if geom.get('type') not in [None,'none','off'] and not (skip_voxel and geom.get('type') in ['nifti','voxel']):
            shapes.append(_shape(geom,att.get('mu511CmInv'),
                dict(translationCm=geom.get('centerCm',{})),'legacy attenuation'))
    if not shapes and not skip_voxel:raise ValueError('No supported visible frozen attenuator. Freeze a new acquisition with an analytic cylinder, sphere or box.')
    return shapes

def table_shapes(obj):
    """Same midpoint slab representation as MIPHYS_PET_TABLES.transportBoxes."""
    g=obj['geometry'];size=_xyz(g.get('sizeCm'));w,t,length=size
    sag=float(g.get('sagittaCm',0));n=g.get('segmentCount',49)
    if np.any(size<=0) or not np.isfinite(sag) or not 0<=sag<w/2 or type(n) is not int or not 8<=n<=256:
        raise ValueError('Invalid curved patient table dimensions or segment count')
    tr=obj.get('transform',{});center=_xyz(tr.get('translationCm',{}))
    radius=(w*w/4+sag*sag)/(2*sag) if sag>1e-9 else None
    out=[]
    for i in range(n):
        x=-w/2+(i+.5)*w/n;rise=radius-np.sqrt(max(0,radius*radius-x*x)) if radius else 0.
        transform={**tr,'translationCm':dict(zip('xyz',center+[x,rise,0]))}
        out.append(_shape(dict(type='box',sizeCm=dict(x=w/n,y=t,z=length)),obj.get('material',{}).get('mu511CmInv'),transform,str(obj.get('id','table'))+'__seg_'+str(i).zfill(3)))
    for shape in out:shape['halfOpenX']=True
    return out

def _shape(g,mu,transform,name):
    if g.get('type') not in ['sphere','cylinder','box']:
        raise ValueError('Unsupported attenuator '+str(name)+': '+str(g.get('type'))+'; no material is silently omitted')
    if mu is None or isinstance(mu,bool) or not np.isfinite(mu) or mu<0:
        raise ValueError('Missing or invalid mu511CmInv for '+str(name))
    if np.any(np.abs(_xyz(transform.get('rotationDeg',{})))>1e-10):
        raise ValueError('Rotated attenuation geometry not supported: '+str(name))
    if transform.get('scale') is not None or transform.get('scaleXYZ') is not None:
        raise ValueError('Scaled attenuation geometry not supported: '+str(name))
    result=dict(type=g['type'],mu=float(mu)/10,center=(_xyz(transform.get('translationCm',{}))*10).tolist(),id=name)
    if g['type']=='box':
        size=_xyz(g.get('sizeCm'))*10
        if np.any(size<=0):raise ValueError('Invalid box size')
        result['half']=(size/2).tolist()
    else:
        radius=float(g.get('radiusCm',0))*10
        if not np.isfinite(radius) or radius<=0:raise ValueError('Invalid attenuator radius')
        result['radius']=radius
        if g['type']=='cylinder':
            half=float(g.get('lengthCm',0))*5
            if not np.isfinite(half) or half<=0:raise ValueError('Invalid cylinder length')
            result['halfZ']=half
    return result

def shape_interval(a,b,shape):
    a=np.asarray(a,float)-shape['center'];d=np.asarray(b,float)-shape['center']-a
    lo=np.zeros(len(a));hi=np.ones(len(a));valid=np.ones(len(a),bool)
    def slab(axis,half):
        nonlocal lo,hi,valid
        moving=np.abs(d[:,axis])>1e-14
        t1=np.divide(-half-a[:,axis],d[:,axis],out=np.full(len(a),-np.inf),where=moving)
        t2=np.divide(half-a[:,axis],d[:,axis],out=np.full(len(a),np.inf),where=moving)
        lo=np.maximum(lo,np.minimum(t1,t2));hi=np.minimum(hi,np.maximum(t1,t2))
        valid &= moving | ((a[:,axis]>=-half)&(a[:,axis]<half) if axis==0 and shape.get('halfOpenX') else (np.abs(a[:,axis])<=half))
    if shape['type']=='box':
        for axis,half in enumerate(shape['half']):slab(axis,half)
    else:
        axes=3 if shape['type']=='sphere' else 2
        q=np.sum(d[:,:axes]**2,axis=1);beta=2*np.sum(a[:,:axes]*d[:,:axes],axis=1)
        c=np.sum(a[:,:axes]**2,axis=1)-shape['radius']**2;disc=beta**2-4*q*c
        moving=q>1e-24;valid &= np.where(moving,disc>=0,c<=0)
        root=np.sqrt(np.maximum(disc,0))
        t1=np.divide(-beta-root,2*q,out=np.full(len(a),-np.inf),where=moving)
        t2=np.divide(-beta+root,2*q,out=np.full(len(a),np.inf),where=moving)
        lo=np.maximum(lo,t1);hi=np.minimum(hi,t2)
        if axes==2:slab(2,shape['halfZ'])
    hi=np.where(valid,np.maximum(lo,hi),lo)
    return lo,hi

def transmission(a,b,shapes):
    tau=np.zeros(len(a));length=np.linalg.norm(np.asarray(b)-np.asarray(a),axis=1);intervals=[]
    for shape in shapes:
        if shape['mu']==0:continue
        lo,hi=shape_interval(a,b,shape)
        for oldlo,oldhi in intervals:
            if np.any(np.minimum(hi,oldhi)-np.maximum(lo,oldlo)>1e-10):
                raise ValueError('Overlapping attenuation materials require a resolved material map; refusing double counting')
        intervals.append((lo,hi));tau+=(hi-lo)*length*shape['mu']
    return np.exp(-tau)

def effect_description(e):
    return dict(attenuation='analytic full detector-to-detector Beer-Lambert' if e['attenuation'] else 'off',
        positronRange=dict(model='homogeneous isotropic Gaussian approximation',fwhmMm=e['rangeFwhmMm']) if e['rangeFwhmMm'] else 'off',
        nonCollinearity=dict(model='shift-invariant isotropic image-blur surrogate; NOT angular transport',fwhmMm=e['noncollinearityFwhmMm']) if e['noncollinearityFwhmMm'] else 'off',
        scatter=dict(model='synthetic uniform accepted-pair background; NOT Compton scatter',fraction=e['scatterFraction']) if e['scatterFraction'] else 'off',
        randoms=dict(model='synthetic uniform accepted-pair background; NOT singles-derived',fraction=e['randomFraction']) if e['randomFraction'] else 'off',
        poisson=e['poisson'],reconstructionCorrections='none')

def reproject(root,s,op,e,ctx,groups,gate,counts):
    """Optional expensive forward pass, using existing geometry, never rebuilding it."""
    from run_cached_web import atomic,phase,init
    import concurrent.futures as cf
    truth=np.load(Path(s['acquisition'])/'truth.npy',allow_pickle=False)
    blurred=blurred_source(truth,op.manifest['configuration'],e)
    np.save(Path(root)/'effective-source.npy',blurred)
    (Path(root)/'primary').mkdir(exist_ok=True)
    atomic(Path(root)/'progress.json',dict(stage='Reprojecting Gaussian source model (geometry read)',iteration=0))
    init(str(root),gate,counts)
    with cf.ProcessPoolExecutor(max_workers=len(groups),mp_context=ctx,initializer=init,initargs=(str(root),gate,counts)) as pool:
        phase(pool,'effects_forward',groups)
    return dict(sourceSum=float(truth.sum()),effectiveSourceSum=float(blurred.sum()),
                lostOutsideGrid=float(truth.sum()-blurred.sum()))
