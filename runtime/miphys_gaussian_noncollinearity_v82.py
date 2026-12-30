"""Independent material-conditioned Gaussian approximation to acollinearity.

B = sum_m sum_k w_mk C_mk M_m; B.T reverses masks and convolution.
Mixtures are fitted offline; legacy single Gaussians keep their saved coefficients.
Uniform source/destination voxels are integrated analytically, not sampled at
centers. Gaussian tails and out-of-grid mass are NOT renormalized. Application
uses separable 1-D convolutions; the existing photon projector is unchanged.
"""
import copy, hashlib, json, math
from functools import lru_cache
from pathlib import Path
import numpy as np

CONTRACT='miphys-material-gaussian-acollinearity-v82'
MIXTURE_CONTRACT='miphys-material-gaussian-mixture-v84'
METHOD='gaussian-material-v82'
FULL='full-angular-v75'
BASIS='uniform-source-and-destination-voxel'
BOUNDARY='zero-exterior'
TAIL_SIGMA=8.

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def mixture_components(k,contract=None):
    if contract==CONTRACT or (contract is None and 'components' not in k):return [dict(k,weight=1.)]
    parts=k.get('components')
    if not isinstance(parts,list) or not 1<=len(parts)<=6:raise ValueError('Invalid Gaussian mixture components')
    weights=[c.get('weight') for c in parts]
    if any(isinstance(w,bool) or not isinstance(w,(float,int)) or not math.isfinite(w) or w<=0 for w in weights) or abs(math.fsum(weights)-1)>1e-12:
        raise ValueError('Gaussian mixture weights must be positive and sum to one')
    return parts

def descriptor(source):
    if not source.get('acquisitionPhysics',{}).get('nonCollinearity'):return None
    d=source.get('nonCollinearityModel') or {}
    if d.get('contract') not in (CONTRACT,MIXTURE_CONTRACT):
        if d.get('method')==METHOD:raise ValueError('Unsupported frozen Gaussian contract')
        return None
    if d.get('method')!=METHOD or d.get('basis')!=BASIS or d.get('boundary')!=BOUNDARY or d.get('tailSigma')!=TAIL_SIGMA:
        raise ValueError('Unsupported frozen Gaussian non-collinearity model')
    diameter=d.get('effectiveDiameterMm')
    if not isinstance(diameter,(float,int)) or not math.isfinite(diameter) or diameter<=0:raise ValueError('Invalid Gaussian scanner diameter')
    kernels=d.get('kernels')
    if not isinstance(kernels,dict) or not kernels:raise ValueError('Missing frozen material Gaussian widths')
    for label,k in kernels.items():
        components=mixture_components(k,d['contract'])
        for c in components:
            width=c.get('angularFwhmDeg');spatial=c.get('spatialFwhmMm')
            if not isinstance(width,(float,int)) or isinstance(width,bool) or not math.isfinite(width) or not 0<width<=5:raise ValueError('Invalid Gaussian angular width')
            expected=diameter*.25*math.radians(width)
            if not isinstance(spatial,(float,int)) or not math.isfinite(spatial) or not math.isclose(spatial,expected,rel_tol=1e-12):raise ValueError('Gaussian spatial/angular width mismatch')
    return d

def identity(d):
    if d is None:return None
    out=copy.deepcopy(d);out['materialMap'].pop('path',None)
    return out

def summary(d):
    if d is None:return None
    return dict(contract=d['contract'],method=METHOD,effectiveDiameterMm=d['effectiveDiameterMm'],
        kernels=d['kernels'],materialMapSha256=d['materialMap']['sha256'],basis=BASIS,
        boundary=BOUNDARY,tailSigma=TAIL_SIGMA,
        approximation='Central-FOV isotropic image response; angular-path/attenuation coupling and directional variation are approximated',
        chain='A_mu * B * R; transpose R.T * B.T * A_mu.T; zero exterior, no activity/count renormalization')

def axis_kernel(spacing,sigma,size):
    """Integral of Gaussian displacement against the source/destination tent."""
    from scipy.special import erfc
    if not math.isfinite(spacing+sigma) or spacing<=0 or sigma<=0 or size<1:raise ValueError('Invalid Gaussian grid')
    radius=min(size-1,int(math.ceil(TAIL_SIGMA*sigma/spacing))+1)
    x=np.arange(radius+2,dtype=float)*spacing
    h=sigma*np.exp(-.5*(x/sigma)**2)/math.sqrt(2*math.pi)-.5*x*erfc(x/(sigma*math.sqrt(2)))
    w=np.empty(radius+1);w[0]=1+2*(h[1]-h[0])/spacing
    if radius:w[1:]=(h[:-2]-2*h[1:-1]+h[2:])/spacing
    if w.min() < -2e-14 or not np.isfinite(w).all():raise ValueError('Gaussian voxel integration failed')
    w=np.maximum(w,0.)
    return np.concatenate((w[:0:-1],w))

class MaterialGaussian:
    def __init__(self,configuration,d,labels):
        self.shape=tuple(configuration['grid'][::-1]);self.labels=np.asarray(labels)
        if self.labels.shape!=self.shape:raise ValueError('Gaussian material grid mismatch')
        spacing=(np.asarray(configuration['fovMm'])/configuration['grid'])[::-1]
        self.components={};self.mixtures={};self.groups={};self.reports={}
        for label in np.unique(labels):
            if label==65535:continue
            entry=d['kernels'].get(str(label))
            if entry is None:raise ValueError('Missing Gaussian width for material label '+str(label))
            parts=mixture_components(entry,d.get('contract'))
            key=float(entry['spatialFwhmMm']) if 'components' not in entry else tuple((float(c['weight']),float(c['spatialFwhmMm'])) for c in parts)
            if key not in self.mixtures:
                kernels=[]
                for c in parts:
                    sigma=float(c['spatialFwhmMm'])/math.sqrt(8*math.log(2))
                    axes=tuple(axis_kernel(h,sigma,n) for h,n in zip(spacing,self.shape))
                    kernels.append((float(c['weight']),axes))
                self.mixtures[key]=kernels;self.groups[key]=[]
                if 'components' not in entry:self.components[key]=kernels[0][1]
            self.groups[key].append(int(label))
            self.reports[str(label)]={**entry,
                'componentAxisLengthsZYX':[[len(k) for k in axes] for w,axes in self.mixtures[key]],
                'retainedStencilMass':float(sum(w*np.prod([k.sum() for k in axes]) for w,axes in self.mixtures[key]))}
    def _convolve(self,image,axes):
        from scipy.ndimage import convolve1d
        out=np.asarray(image,dtype=float)
        for axis,k in enumerate(axes):out=convolve1d(out,k,axis=axis,mode='constant',cval=0.)
        return out
    def _check(self,image):
        image=np.asarray(image,dtype=float)
        if image.shape!=self.shape or not np.isfinite(image).all():raise ValueError('Invalid Gaussian image')
        return image
    def forward(self,image):
        image=self._check(image);out=np.zeros(self.shape)
        for key,mixture in self.mixtures.items():
            mask=np.isin(self.labels,self.groups[key]);part=np.where(mask,image,0.)
            if np.any(part):
                for weight,axes in mixture:out+=weight*self._convolve(part,axes)
        return out
    def transpose(self,image):
        image=self._check(image);out=np.zeros(self.shape)
        for key,mixture in self.mixtures.items():
            mask=np.isin(self.labels,self.groups[key])
            for weight,axes in mixture:
                part=self._convolve(image,tuple(k[::-1] for k in axes))
                out[mask]+=weight*part[mask]
        return out

def operator(configuration,d):return _operator(json.dumps(configuration,sort_keys=True),json.dumps(d,sort_keys=True))

@lru_cache(maxsize=2)
def _operator(configuration_json,descriptor_json):
    cfg=json.loads(configuration_json);d=json.loads(descriptor_json)
    descriptor(dict(acquisitionPhysics={'nonCollinearity':True},nonCollinearityModel=d))
    field=d['materialMap'];p=Path(field['path']);shape=tuple(cfg['grid'][::-1])
    if field.get('dtype')!='uint16-le' or field.get('dims')!=cfg['grid'] or field.get('grid')!={k:cfg[k] for k in ('grid','fovMm','centerMm')}:
        raise ValueError('Gaussian material grid differs from selected projector')
    if p.stat().st_size!=int(np.prod(shape))*2 or file_hash(p)!=field['sha256']:raise ValueError('Gaussian material checksum mismatch')
    return MaterialGaussian(cfg,d,np.fromfile(p,dtype='<u2').reshape(shape))

def resolve(request,selection=None):
    """Gaussian uses the existing base/per-ray attenuated photon operator.

    Full angular acquisitions still resolve through the original v81 code.
    Construct a photon-only acquisition request to avoid changing that code or
    its cache identity. Reconstructions may only read completed AC coefficients.
    """
    if request.get('mergedProjectorV286'):
        if request.get('compactPipelineVersion')==301:
            from miphys_compact_pipeline_v301 import resolve
            return resolve(request,selection)
        if request.get('sourceEffectsVersion')==290:
            from miphys_post_response_v290 import resolve
            return resolve(request,selection)
        from miphys_transport_v288 import selected,resolve as transport_resolve
        if selected(request):return transport_resolve(request,selection)
        from miphys_merged_response_v286 import resolve as merged_resolve
        return merged_resolve(request,selection)
    from miphys_attenuation_v66 import resolve as photon_resolve,source_request
    source=source_request(request);d=descriptor(source)
    if source.get('empiricalDetectorModel'):
        from miphys_empirical_detector_v109 import descriptor as detector_descriptor
        if detector_descriptor(request).get('mode')=='directional-v111':
            from miphys_directional_detector_v111 import resolve as directional_resolve
            return directional_resolve(request,selection)
    if d is None:return photon_resolve(request,selection)
    photon=dict(source,cache=request['cache'],selection=selection or request['selection'],kind='acquisition')
    photon['acquisitionPhysics']={**source['acquisitionPhysics'],'nonCollinearity':False,
        'attenuation':source['acquisitionPhysics'].get('attenuation',False) and (request['kind']=='acquisition' or request.get('corrections',{}).get('attenuation',request.get('attenuationCorrection',False)))}
    op=photon_resolve(photon,selection)
    if request['kind']!='acquisition' and getattr(op,'attenuation_v66',None):op.attenuation_v66['build']=False
    return op

def prepare(root,request):
    from miphys_attenuation_v66 import source_request,atomic
    if request.get('mergedProjectorV286'):
        from miphys_source_effects_v287 import validate
        validate(request)
        if descriptor(source_request(request)) is None:return request
    d=descriptor(source_request(request))
    if d is None:
        if source_request(request).get('empiricalDetectorModel'):
            from miphys_empirical_detector_v109 import descriptor as detector_descriptor
            if detector_descriptor(request)['mode']=='directional-v111':return request
        from miphys_noncollinearity_v75 import prepare as angular_prepare
        return angular_prepare(root,request)
    # Frozen identity participates in checkpoint provenance; source activity is
    # absent from projector-owned sensitivity identity.
    request=copy.deepcopy(request)
    request['gaussianNonCollinearityIdentity']=identity(d)
    atomic(Path(root)/'request.json',request)
    atomic(Path(root)/'noncollinearity-operator.json',dict(enabled=request['kind']=='acquisition' or request.get('corrections',{}).get('nonCollinearity',False),**summary(d)))
    return request
