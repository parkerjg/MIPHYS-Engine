"""Additional detector resolution: a frozen, distance-dependent Gaussian bank.

D = sum_k C_k diag(w_k). D.T = sum_k diag(w_k) C_k.T.
Widths interpolate in variance. This empirical image-space approximation is
separate from crystal geometry, range, acollinearity and detection efficiency.
"""
import copy, json, math
from functools import lru_cache
import numpy as np
from miphys_gaussian_noncollinearity_v82 import axis_kernel

CONTRACT='miphys-detector-psf-v90'
DEFAULTS=dict(centerFwhmMm=1.,distanceFwhmMm=1.,referenceDistanceMm=100.,distanceMetric='transverse',referencePointMm=[0.,0.,0.])
BANK_SIZE=8

def settings(raw=None):
    raw={} if raw is None else raw
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS):raise ValueError('Unknown detector PSF setting')
    s={**copy.deepcopy(DEFAULTS),**raw}
    for k,lo,hi in [('centerFwhmMm',0,20),('distanceFwhmMm',0,20),('referenceDistanceMm',.001,10000)]:
        v=s[k]
        if isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid detector PSF '+k)
        s[k]=float(v)
    if s['distanceMetric'] not in ('transverse','3d'):raise ValueError('Invalid detector PSF distance metric')
    p=s['referencePointMm']
    if not isinstance(p,list) or len(p)!=3 or any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or abs(v)>1e5 for v in p):raise ValueError('Invalid detector PSF reference point')
    s['referencePointMm']=list(map(float,p))
    return s

def freeze(raw,cfg):
    s=settings(raw)
    grid={k:list(cfg[k]) for k in ('grid','fovMm','centerMm')}
    n=np.asarray(grid['grid']);f=np.asarray(grid['fovMm']);c=np.asarray(grid['centerMm'])
    if n.shape!=(3,) or any(type(v) is not int or v<1 for v in grid['grid']) or f.shape!=(3,) or c.shape!=(3,) or not np.isfinite(f).all() or not np.isfinite(c).all() or np.any(f<=0):raise ValueError('Invalid detector PSF grid')
    extent=np.abs(c-np.asarray(s['referencePointMm']))+f/2-f/n/2
    dims=2 if s['distanceMetric']=='transverse' else 3
    max_variance=s['centerFwhmMm']**2+s['distanceFwhmMm']**2*float(extent[:dims]@extent[:dims])/s['referenceDistanceMm']**2
    if max_variance>100**2:raise ValueError('Detector PSF exceeds 100 mm within this grid; check widths and distance units')
    low=s['centerFwhmMm']**2
    widths=[math.sqrt(low)] if max_variance==low else [math.sqrt(low+(max_variance-low)*i/(BANK_SIZE-1)) for i in range(BANK_SIZE)]
    return dict(contract=CONTRACT,settings=s,grid=grid,bankFwhmMm=widths,basis='uniform-source-and-destination-voxel',boundary='zero-exterior',tailSigma=8.,calibration='user-specified-residual-detector-blur',interpolation='linear-variance-source-weights')

def descriptor(source):
    if not source.get('acquisitionPhysics',{}).get('detectorPsf'):return None
    d=source.get('detectorPsfModel')
    if isinstance(d,dict) and d.get('contract')=='miphys-intrinsic-detector-psf-v93':return None
    if not isinstance(d,dict) or d.get('contract')!=CONTRACT:raise ValueError('Missing or unsupported frozen detector PSF')
    expected=freeze(d.get('settings'),d.get('grid',{}))
    if set(d)!=set(expected) or any(d[k]!=expected[k] for k in expected if k!='bankFwhmMm') or len(d['bankFwhmMm'])!=len(expected['bankFwhmMm']) or not np.allclose(d['bankFwhmMm'],expected['bankFwhmMm'],rtol=2e-14,atol=1e-14):raise ValueError('Frozen detector PSF identity mismatch')
    return d

def summary(d):
    if d is None:return None
    return dict(**copy.deepcopy(d),approximation='Empirical residual image-space Gaussian mixture, not a full detector interaction/readout model; no automatic material calibration',formula='FWHM(d)^2 = centerFwhmMm^2 + (distanceFwhmMm*d/referenceDistanceMm)^2',chain='A_mu D B R; transpose R.T B.T D.T A_mu.T; no boundary or count renormalization')

class DetectorPSF:
    def __init__(self,cfg,d):
        descriptor(dict(acquisitionPhysics={'detectorPsf':True},detectorPsfModel=d))
        if any(list(cfg[k])!=d['grid'][k] for k in ('grid','fovMm','centerMm')):raise ValueError('Detector PSF grid differs from projector')
        self.shape=tuple(cfg['grid'][::-1]);s=d['settings'];n=np.asarray(cfg['grid']);f=np.asarray(cfg['fovMm']);c=np.asarray(cfg['centerMm'])
        axes=[c[k]-f[k]/2+(np.arange(n[k])+.5)*f[k]/n[k]-s['referencePointMm'][k] for k in range(3)]
        distance2=axes[0][None,None,:]**2+axes[1][None,:,None]**2
        if s['distanceMetric']=='3d':distance2=distance2+axes[2][:,None,None]**2
        widths=d['bankFwhmMm'];count=len(widths)
        if count==1:self.position=np.zeros((1,1,1))
        else:self.position=np.clip(s['distanceFwhmMm']**2*distance2/s['referenceDistanceMm']**2/(widths[-1]**2-widths[0]**2)*(count-1),0,count-1)
        self.axes=[]
        for width in widths:
            self.axes.append(tuple(np.array([1.]) if width==0 else axis_kernel(h,width/math.sqrt(8*math.log(2)),size) for h,size in zip((f/n)[::-1],self.shape)))
    def weight(self,k):return np.maximum(0,1-np.abs(self.position-k))
    def convolve(self,x,axes):
        from scipy.ndimage import convolve1d
        for dim,k in enumerate(axes):
            if len(k)>1:x=convolve1d(x,k,axis=dim,mode='constant',cval=0.)
        return x
    def apply(self,x,transpose=False):
        x=np.asarray(x,dtype=float)
        if x.shape!=self.shape or not np.isfinite(x).all():raise ValueError('Invalid detector PSF image')
        out=np.zeros(self.shape)
        for k,axes in enumerate(self.axes):
            w=self.weight(k)
            if not np.any(w):continue
            if transpose:out+=w*self.convolve(x,axes)
            else:out+=self.convolve(w*x,axes)
        return out
    def forward(self,x):return self.apply(x)
    def transpose(self,x):return self.apply(x,True)

def operator(cfg,d):return _operator(json.dumps(cfg,sort_keys=True),json.dumps(d,sort_keys=True))
@lru_cache(maxsize=2)
def _operator(c,d):return DetectorPSF(json.loads(c),json.loads(d))
