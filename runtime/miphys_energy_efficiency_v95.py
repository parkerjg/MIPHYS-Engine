"""Saved detector efficiency, conditional on an incident reference-plane ray.

Spectrum bins retain no-deposit and full-energy atoms separately. Source-count
units remain those of the existing native projector; this adds detection losses.
"""
import functools,hashlib,json,re
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from miphys_crystals_v107 import source
from scipy.special import ndtr
CONTRACT='miphys-energy-efficiency-v95'
ENERGIES=np.array([100,125,150,175,200,250,300,350,400,450,475,500,511.])
COSINES=np.array([0,.1,.25,.5,.75,1.]);AZIMUTHS=np.linspace(0,np.pi/2,5)

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def descriptor(s):
    d=source(s).get('energyEfficiencyModel')
    if d and d.get('contract')!=CONTRACT:raise ValueError('Unknown saved energy efficiency')
    return d

def validate(m):
    if m.get('contract')!=CONTRACT or m.get('method')!='isolated-crystal-photon-mc-v95':raise ValueError('Unsupported detector response table')
    for k,a in [('energies',ENERGIES),('cosines',COSINES),('azimuths',AZIMUTHS)]:
        b=np.asarray(m[k]);
        if b.shape!=a.shape or not np.allclose(a,b,rtol=0,atol=1e-12):raise ValueError('Invalid detector response axes')
    g=m.get('geometry',{});size=np.asarray(g.get('crystalSizeMm',[]),float)
    if g.get('material') not in ['lso','bgo','plastic'] or g.get('reference')!='crystal-center-cross-section' or g.get('boundary')!='isolated-crystal-escape-lost' or size.shape!=(3,) or not np.isfinite(size).all() or np.any(size<=0) or np.any(size>1000):raise ValueError('Invalid efficiency crystal geometry')
    if not re.fullmatch('[a-f0-9]{64}',m.get('coefficientId','')):raise ValueError('Invalid detector coefficient identity')
    s=m['settings'];n=s['histories'];bins=s['bins']
    if set(s)!={'histories','bins','seed'} or type(s['seed']) is not int or not 0<=s['seed']<=2147483647:raise ValueError('Invalid detector response seed')
    if type(n) is not int or not 200<=n<=100000 or bins not in [64,128,256,512]:raise ValueError('Invalid detector response sampling')
    counts=np.asarray(m['counts'],float)
    if counts.shape!=(len(ENERGIES)*len(COSINES)*len(AZIMUTHS),bins+2) or not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts!=np.floor(counts)) or not np.all(counts.sum(1)==n):raise ValueError('Invalid detector spectrum accounting')
    return counts.reshape(len(ENERGIES),len(COSINES),len(AZIMUTHS),bins+2)/n

class Response:
    def __init__(self,model,window,resolution):
        mass=validate(model);bins=model['settings']['bins'];fraction=np.r_[0,(np.arange(bins)+.5)/bins,1.];deposited=ENERGIES[:,None]*fraction[None,:]
        if len(window)!=2 or not np.isfinite(window).all() or not 0<=window[0]<window[1] or not np.isfinite(resolution) or not 0<=resolution<=100:raise ValueError('Invalid energy acceptance settings')
        if resolution==0:accepted=((deposited>=window[0])&(deposited<=window[1])).astype(float)
        else:
            sigma=resolution/100*np.sqrt(511*deposited)/np.sqrt(8*np.log(2));lo=np.divide(window[0]-deposited,sigma,out=np.full_like(deposited,np.inf),where=sigma>0);hi=np.divide(window[1]-deposited,sigma,out=np.full_like(deposited,np.inf),where=sigma>0)
            accepted=np.where(lo>=0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
        accepted[:,0]=0 # No interaction cannot become a detected event under blur.
        self.values=np.sum(mass*accepted[:,None,None,:],axis=3);self.interpolator=RegularGridInterpolator((ENERGIES,COSINES,AZIMUTHS),self.values,bounds_error=True)
    def probability(self,energy,direction,normal):
        u=np.asarray(direction,float);n=np.asarray(normal,float);E=np.broadcast_to(np.asarray(energy,float),u.shape[:-1]);mu=np.sum(u*n,axis=-1)
        if np.any(E<100-1e-8) or np.any(E>511+1e-8):raise ValueError('Photon energy outside saved efficiency model')
        tangent=np.stack((-n[...,1],n[...,0],np.zeros_like(n[...,0])),axis=-1);t=np.abs(np.sum(u*tangent,axis=-1));z=np.abs(u[...,2]);phi=np.arctan2(z,t)
        q=np.stack((np.clip(E,100,511),np.clip(mu,0,1),phi),axis=-1)
        return np.where(mu>=-1e-12,self.interpolator(q),0.)

@functools.lru_cache(maxsize=8)
def frozen(serialized):
    d=json.loads(serialized);p=Path(d['path'])
    if digest(p)!=d['sha256']:raise ValueError('Saved energy-efficiency checksum mismatch')
    m=json.loads(p.read_text())
    if d.get('contract')!=CONTRACT or m['geometry']!=d['geometry']:raise ValueError('Saved efficiency geometry mismatch')
    return Response(m,d['energyWindowKeV'],d['energyResolutionFwhmPercentAt511'])

def operator(s):
    d=descriptor(s);return frozen(json.dumps(d,sort_keys=True)) if d else None

def selected(s):return descriptor(s) is not None and (s['kind']=='acquisition' or s.get('corrections',{}).get('energyEfficiency',False))

@functools.lru_cache(maxsize=8)
def detector_geometry(cache,experiment_json):
    # Native ring/opposed-head faces are ordered by azimuth, starting at +x.
    with np.load(Path(cache)/'detectors.npz',allow_pickle=False) as f:ids=list(map(str,f['ids']));xyz=f['centers_mm']
    e=json.loads(experiment_json);g=e['scanner']['geometry'];faces=list(dict.fromkeys(x.split(':')[0] for x in ids));n=len(faces)
    if (g['type']=='opposed_heads' and n!=2) or (g['type']=='ring' and n!=g['ring']['blocks']):raise ValueError('Detector response face count mismatch')
    lookup={v:i for i,v in enumerate(faces)};angle=np.array([lookup[x.split(':')[0]]*2*np.pi/n for x in ids]);normals=np.column_stack((np.cos(angle),np.sin(angle),np.zeros(len(angle))))
    return xyz,normals

def pair_factors(op,chunk,s):
    if getattr(op,'detector_effects_v289',False):return None  # embedded per photon before coefficient merge
    from miphys_crystals_v107 import selected as crystal_selected,pair_factors as crystal_pairs
    if crystal_selected(s) and not source(s).get('empiricalDetectorModel'):return crystal_pairs(op,chunk,s)
    if not selected(s):return None
    response=operator(s);acq=source(s);xyz,normals=detector_geometry(str(op.root),json.dumps(acq['experiment'],sort_keys=True));p=np.fromfile(op.root/chunk['folder']/'pairs.bin',dtype='<u4').reshape(-1,2)
    if len(p)!=int(chunk['pairs']):raise ValueError('Efficiency pair topology mismatch')
    if np.any(p>=len(xyz)):raise ValueError('Invalid efficiency detector pair')
    result=np.empty(len(p))
    for start in range(0,len(p),65536):
        pair=p[start:start+65536];delta=xyz[pair[:,1]]-xyz[pair[:,0]];u=delta/np.linalg.norm(delta,axis=1)[:,None]
        result[start:start+len(pair)]=response.probability(511.,-u,normals[pair[:,0]])*response.probability(511.,u,normals[pair[:,1]])
    return result
