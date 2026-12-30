"""Static physical crystal response and independent singles-based normalization.

Crystal efficiencies and gain-scaled deposited energy act before residual readout;
the disabled-channel mask also acts after readout. Normalization contains measured
effective response factors only. It never supplies the generating efficiency/gain.
"""
import base64,functools,hashlib,json,math,time
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
from scipy.special import ndtr
import miphys_intrinsic_psf_v93 as psf
from miphys_progress_v150 import atomic

CONTRACT='miphys-crystal-variation-v107'
NORM='miphys-crystal-normalization-v107'
DEFAULTS=dict(efficiencyMean=.97,efficiencySdPercent=2.,gainSdPercent=1.,seed=10701,disabledIds=[],overrides=[])

def settings(raw=None):
    raw={} if raw is None else raw
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS):raise ValueError('Unknown crystal setting')
    s={**DEFAULTS,**raw}
    for key,lo,hi in [('efficiencyMean',.01,1.),('efficiencySdPercent',0,50),('gainSdPercent',0,20)]:
        if type(s[key]) not in (float,int) or not math.isfinite(s[key]) or not lo<=s[key]<=hi:raise ValueError('Invalid '+key)
        s[key]=float(s[key])
    if type(s['seed']) is not int or not 0<=s['seed']<=4294967295:raise ValueError('Invalid crystal seed')
    ids=s['disabledIds'];rows=s['overrides']
    if not isinstance(ids,list) or len(ids)>200000 or any(not isinstance(i,str) or not 1<=len(i)<=128 for i in ids) or len(set(ids))!=len(ids):raise ValueError('Invalid disabled crystal IDs')
    if not isinstance(rows,list) or len(rows)>10000:raise ValueError('Invalid crystal overrides')
    seen=set()
    for row in rows:
        if not isinstance(row,dict) or set(row)-{'id','efficiency','gain'} or not isinstance(row.get('id'),str) or not 1<=len(row['id'])<=128 or row['id'] in seen:raise ValueError('Invalid crystal override')
        seen.add(row['id'])
        for k,lo,hi in [('efficiency',0.,1.),('gain',.5,1.5)]:
            if k in row and (type(row[k]) not in (float,int) or not math.isfinite(row[k]) or not lo<=row[k]<=hi):raise ValueError('Invalid crystal '+k)
    return s

def freeze(raw,window,resolution,mc_gain=None):
    if not isinstance(window,list) or len(window)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in window) or not 0<=window[0]<window[1]<=2000:raise ValueError('Invalid crystal energy window')
    if type(resolution) not in (int,float) or not math.isfinite(resolution) or not 0<=resolution<=100:raise ValueError('Invalid crystal energy resolution')
    model=dict(contract=CONTRACT,settings=settings(raw),energyWindowKeV=list(map(float,window)),energyResolutionFwhmPercentAt511=float(resolution),gainConvention='E_measured = gain * (E_deposit + Gaussian_noise); no-deposit excluded',placement='efficiency/gain before intrinsic readout; disabled mask also after readout',drift=False)

    if mc_gain is not None:
        settings_=model['settings']
        varying=settings_['gainSdPercent']>0 or any(row.get('gain',1)!=1 for row in settings_['overrides'])
        if mc_gain not in ('unity','photopeak-ratio-v126') or (varying and mc_gain=='unity'):
            raise ValueError('Non-unity crystal gains require the MC photopeak approximation')
        model.update(mcGainMethod=mc_gain,placement='efficiency, gain and enabled mask on assigned MC readout channel')
    return model

@functools.lru_cache(maxsize=4)
def _source(path):return json.loads((Path(path)/'request.json').read_text())
def source(s):return s if s['kind']=='acquisition' else _source(str(s['acquisition']))
def descriptor(s):return source(s).get('crystalModel')
def selected(s):return bool(descriptor(s)) and (s['kind']=='acquisition' or s.get('corrections',{}).get('crystalNormalization',False))
def topology(op):return _topology(str(op.root))
@functools.lru_cache(maxsize=4)
def _topology(cache):
    with arrays.load(Path(cache)/'detectors.npz',allow_pickle=False) as f:ids=list(map(str,f['ids']));xyz=f['centers_mm'].astype('<f8')
    return ids,hashlib.sha256(('\n'.join(ids)).encode()+xyz.tobytes()).hexdigest()

@functools.lru_cache(maxsize=4)
def _state(cache,serialized):
    d=json.loads(serialized)
    if d!=freeze(d.get('settings'),d.get('energyWindowKeV'),d.get('energyResolutionFwhmPercentAt511'),d.get('mcGainMethod')):raise ValueError('Invalid frozen crystal model')
    with arrays.load(Path(cache)/'detectors.npz',allow_pickle=False) as f:ids=list(map(str,f['ids']))
    s=d['settings'];rng=np.random.Generator(np.random.Philox(s['seed']));n=len(ids)
    eff=np.clip(s['efficiencyMean']*(1+s['efficiencySdPercent']/100*rng.standard_normal(n)),0,1)
    gain=np.clip(1+s['gainSdPercent']/100*rng.standard_normal(n),.5,1.5);enabled=np.ones(n,dtype=bool);lookup={v:i for i,v in enumerate(ids)}
    for name in s['disabledIds']:
        if name not in lookup:raise ValueError('Unknown disabled crystal '+name)
        enabled[lookup[name]]=False
    for row in s['overrides']:
        if row['id'] not in lookup:raise ValueError('Unknown crystal override '+row['id'])
        i=lookup[row['id']]
        if 'efficiency' in row:eff[i]=row['efficiency']
        if 'gain' in row:gain[i]=row['gain']
    enabled&=eff>0;eff*=enabled
    if not enabled.any():raise ValueError('Every crystal is disabled')
    return eff,gain,enabled

@functools.lru_cache(maxsize=4)
def _configuration(cache):return json.loads((Path(cache)/'manifest.json').read_text())['configuration']

def state(op,s):
    acq=source(s)
    if not acq.get('countStatisticsModel') or not acq.get('acquisitionPhysics',{}).get('crystalVariation'):raise ValueError('Crystal variation requires Physical counts and its acquisition switch')
    if _configuration(str(op.root)).get('endpointPsf'):raise ValueError('Crystal variation requires a geometric projector without embedded endpoint PSF')
    if acq.get('detectorPsfModel') and psf.descriptor(acq) is None:raise ValueError('Crystal variation requires the separate intrinsic readout model')
    if acq.get('crystalCalibration') and not acq.get('randomsModel'):raise ValueError('Crystal calibration requires its independent singles stage')
    return _state(str(op.root),json.dumps(descriptor(s),sort_keys=True))
def signature(s):
    d=descriptor(s);e=source(s).get('energyEfficiencyModel')
    sig=dict(energyWindowKeV=d['energyWindowKeV'],energyResolutionFwhmPercentAt511=d['energyResolutionFwhmPercentAt511'],energyEfficiencySha256=e['sha256'] if e else None)

    if source(s).get('empiricalDetectorModel'):
        sig.update(empiricalDetectorSha256=source(s)['empiricalDetectorModel']['sha256'],mcGainMethod=d['mcGainMethod'])
    return sig

def mc_weights(op,s,model):
    """Measured-channel efficiency relative to the characterized unit-gain 511 keV response."""
    d=descriptor(s)
    if model['mode'] not in ('stationary-single-photon-v109','directional-v111') or d.get('mcGainMethod') not in ('unity','photopeak-ratio-v126'):
        raise ValueError('Choose the crystal gain model in #11 before submitting')
    if d['energyWindowKeV']!=model['windowKeV'] or not math.isclose(d['energyResolutionFwhmPercentAt511'],model['resolutionPercent'],abs_tol=1e-8):
        raise ValueError('Crystal and MC readout settings differ')
    eff,gain,_=state(op,s)
    if d['mcGainMethod']=='unity':return eff
    window=d['energyWindowKeV'];resolution=d['energyResolutionFwhmPercentAt511']
    unit=accept([511.],[1.],window,resolution)[0,0]
    if unit<=0:raise ValueError('Zero reference photopeak acceptance')
    # Cap the candidate's absolute acceptance before efficiency; preserve boundary losses.
    peak=max((cell['acceptance'] for cell in model['cells']),default=0.) if model['mode']=='directional-v111' else model['acceptance']
    if peak<=0:raise ValueError('No detectable MC calibration cells')
    return eff*np.minimum(1/peak,accept([511.],gain,window,resolution)[:,0]/unit)

def accept(deposited,gains,window,resolution):
    E=np.asarray(deposited)[None,:];g=np.asarray(gains)[:,None];sigma=resolution/100*np.sqrt(511*E)/math.sqrt(8*math.log(2));lo=window[0]/g;hi=window[1]/g
    if resolution==0:return ((E>0)&(E>=lo)&(E<=hi)).astype(float)
    a=np.divide(lo-E,sigma,out=np.full(np.broadcast_shapes(lo.shape,E.shape),np.inf),where=sigma>0);b=np.divide(hi-E,sigma,out=np.full_like(a,np.inf),where=sigma>0)
    return np.where(E>0,np.maximum(np.where(a>=0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a)),0),0.)

class Endpoint:
    """Exact gain-window folding at 511 keV on the saved angular spectrum grid."""
    def __init__(self,op,s,ideal=False):
        from miphys_energy_efficiency_v95 import validate,COSINES,AZIMUTHS
        self.eff,self.gain,self.enabled=state(op,s);self.eff=self.eff.copy();self.gain=self.gain.copy()
        if ideal:self.eff[:]=1.;self.gain[:]=1.
        d=descriptor(s);energy=source(s).get('energyEfficiencyModel')
        if s['kind']!='acquisition' and not s.get('corrections',{}).get('energyEfficiency'):energy=None
        n=len(self.gain);self.tables=None
        if energy:
            p=Path(energy['path'])
            if psf.digest(p)!=energy['sha256']:raise ValueError('Crystal efficiency spectrum checksum mismatch')
            table=json.loads(p.read_text());mass=validate(table)[-1];bins=table['settings']['bins'];deposited=511*np.r_[0,(np.arange(bins)+.5)/bins,1.]
            self.tables=np.empty((n,len(COSINES),len(AZIMUTHS)))
            for start in range(0,n,2048):
                acceptance=accept(deposited,self.gain[start:start+2048],d['energyWindowKeV'],d['energyResolutionFwhmPercentAt511'])
                self.tables[start:start+len(acceptance)]=(acceptance@mass.reshape(-1,bins+2).T).reshape(-1,len(COSINES),len(AZIMUTHS))
        else:self.photopeak=accept([511.],self.gain,d['energyWindowKeV'],d['energyResolutionFwhmPercentAt511'])[:,0]
        self.cosines=COSINES;self.azimuths=AZIMUTHS
    def probability(self,indices,direction,normal):
        u=np.asarray(direction);n=np.asarray(normal);ix=np.broadcast_to(indices,u.shape[:-1]);mu=np.sum(u*n,axis=-1)
        if self.tables is None:return np.where(mu>=-1e-12,self.photopeak[ix]*self.eff[ix],0.)
        tangent=np.stack((-n[...,1],n[...,0],np.zeros_like(n[...,0])),-1);phi=np.arctan2(np.abs(u[...,2]),np.abs(np.sum(u*tangent,axis=-1)))
        mu=np.clip(mu,0,1);phi=np.clip(phi,0,np.pi/2);a=np.clip(np.searchsorted(self.cosines,mu,side='right')-1,0,len(self.cosines)-2);b=np.clip(np.searchsorted(self.azimuths,phi,side='right')-1,0,len(self.azimuths)-2)
        x=(mu-self.cosines[a])/(self.cosines[a+1]-self.cosines[a]);y=(phi-self.azimuths[b])/(self.azimuths[b+1]-self.azimuths[b])
        v=(1-x)*(1-y)*self.tables[ix,a,b]+x*(1-y)*self.tables[ix,a+1,b]+(1-x)*y*self.tables[ix,a,b+1]+x*y*self.tables[ix,a+1,b+1]
        return np.where(np.sum(u*n,axis=-1)>=-1e-12,v*self.eff[ix],0.)
    def channel(self,i):
        outer=self
        class Channel:
            def probability(self,energy,direction,normal):return outer.probability(i,direction,normal)
        return Channel()

@functools.lru_cache(maxsize=4)
def _endpoint(cache,serialized,ideal):
    class Op:root=Path(cache)
    return Endpoint(Op(),json.loads(serialized),ideal)
def endpoint(op,s,ideal=False):return _endpoint(str(op.root),json.dumps(s,sort_keys=True),ideal)

def norm_factors(profile,n):
    if not isinstance(profile,dict) or profile.get('contract')!=NORM or profile.get('detectors')!=n:raise ValueError('Invalid measured crystal normalization')
    raw=base64.b64decode(profile.get('factorsF32',''),validate=True)
    if len(raw)!=4*n:raise ValueError('Normalization factor size mismatch')
    if profile.get('id')!='crystalnorm_'+hashlib.sha256(raw+profile.get('calibrationRequestSha256','').encode()).hexdigest()[:32]:raise ValueError('Normalization factor identity mismatch')
    x=np.frombuffer(raw,dtype='<f4').astype(float)
    if not np.isfinite(x).all() or np.any(x<0) or np.any(x>10) or not x.any():raise ValueError('Invalid measured crystal factors')
    return x

@functools.lru_cache(maxsize=4)
def _normalization(cache,parent,serialized,response_key,model_key):
    profile=json.loads(serialized);ids,key=_topology(cache);factors=norm_factors(profile,len(ids))
    if profile.get('topologySha256')!=key or profile.get('response')!=json.loads(response_key):raise ValueError('Normalization topology or energy settings differ from acquisition')
    if profile.get('calibrationRequestSha256')==psf.digest(Path(parent)/'request.json'):raise ValueError('Use a separate acquisition to assess normalization; self-calibration is blocked')
    enabled=_state(cache,model_key)[2]
    if np.any(enabled&(factors<=0)):raise ValueError('Normalization lacks support for an enabled crystal; acquire a new calibration')
    return factors

def normalization(op,s):
    state(op,s)  # Validate acquisition prerequisites before accepting a profile.
    if s.get('mcAbsolute'):
        parent=Path(s['acquisition']);request=json.loads((parent/'request.json').read_text());native=Path(request['acquisition'])
        if (s.get('crystalNormalization') or {}).get('calibrationRequestSha256')==psf.digest(native/'request.json'):raise ValueError('Use an independent crystal calibration, not the matched native test acquisition')
    return _normalization(str(op.root),str(s['acquisition']),json.dumps(s.get('crystalNormalization'),sort_keys=True),json.dumps(signature(s),sort_keys=True),json.dumps(descriptor(s),sort_keys=True))

def pair_factors(op,chunk,s):
    from miphys_energy_efficiency_v95 import detector_geometry
    acq=source(s);xyz,normals=detector_geometry(str(op.root),json.dumps(acq['experiment'],sort_keys=True));pairs=psf.pairs(op,chunk)
    physical=s['kind']=='acquisition';response=endpoint(op,s,ideal=not physical);norm=None if physical else normalization(op,s);result=np.empty(len(pairs))
    for start in range(0,len(pairs),65536):
        p=pairs[start:start+65536];delta=xyz[p[:,1]]-xyz[p[:,0]];u=delta/np.linalg.norm(delta,axis=1)[:,None]
        v=response.probability(p[:,0],-u,normals[p[:,0]])*response.probability(p[:,1],u,normals[p[:,1]])
        if norm is not None:v*=norm[p[:,0]]*norm[p[:,1]]
        result[start:start+len(p)]=v
    return result

def mask(op,s,response,a,b):
    enabled=state(op,s)[2];return np.outer(enabled[response.groups[a]],enabled[response.groups[b]])

@progress_io.stage('Crystal response')
@arrays.transaction
def acquisition(root,s,op):
    root=Path(root);response=psf.Response.load(op.root,__import__('miphys_intrinsic_pipeline_v93').detector_model(s));meta=psf.inventory(root/'detector-readout',response.model)
    if not s.get('empiricalDetectorModel'):
        from miphys_scatter_pipeline_v94 import receipt
        total=0.
        for a,b,y in psf.iter_blocks(root/'detector-readout',verify=True):
            y=y*mask(op,s,response,a,b);arrays.save(root/'detector-readout'/psf.block_name(a,b),y);total+=float(y.sum())
        meta.update(blocks=[receipt(root/'detector-readout',*x['faces']) for x in meta['blocks']],outputSum=total)
    meta['crystalModel']=s['crystalModel'];atomic(root/'detector-readout/blocks.json',meta)
    eff,gain,enabled=state(op,s);ids,key=topology(op);np.savez(root/'crystal-state-v107.npz',ids=np.asarray(ids),efficiency=eff,gain=gain,enabled=enabled)
    atomic(root/'crystal-report.json',dict(contract=CONTRACT,model=s['crystalModel'],topologySha256=key,detectors=len(ids),disabled=int((~enabled).sum()),efficiencyRange=[float(eff.min()),float(eff.max())],gainRange=[float(gain.min()),float(gain.max())],drift=False,truthFile='crystal-state-v107.npz',normalization='separate measured profile; physical truth is not used as correction'))

def calibrate(root,s,op,actual,reference):
    """Publish observed singles and fit solely from those counts/reference/mask."""
    from miphys_randoms_v104 import integrals
    from miphys_count_statistics_v96 import rng
    if any(s.get('acquisitionPhysics',{}).get(k) for k in ('attenuation','positronRange','nonCollinearity','detectorPsf','scatter','randoms','rateEffects','tof')):raise ValueError('Independent crystal calibration requires other acquisition effects off, except energy efficiency and physical counts')
    if s['experiment'].get('source',{}).get('geometry',{}).get('type')!='cylinder':raise ValueError('Independent calibration requires a uniform cylinder source')
    root=Path(root);i1,_=integrals(s['countStatisticsModel']);means=actual*i1;ideal=reference*i1
    counts=rng(s['countStatisticsModel']['settings']['seed'],'crystal-normalization-v107').poisson(means) if s['countStatisticsModel']['settings']['poisson'] else means
    enabled=state(op,s)[2];ids,key=topology(op)
    if np.any(enabled&(ideal<100)):raise ValueError('Normalization reference has fewer than 100 expected singles in an enabled crystal; increase exposure or source coverage')
    if np.any(enabled&(counts<25)):raise ValueError('Normalization has fewer than 25 counts in an enabled crystal; increase exposure; zero counts are not classified as dead')
    factors=np.divide(counts,ideal,out=np.zeros_like(ideal),where=enabled&(ideal>0))
    if np.any(factors>10):raise ValueError('Normalization factors exceed the supported range; inspect source/response coverage')
    np.savez(root/'crystal-normalization-counts-v107.npz',observedSingles=counts,referenceExpectedSingles=ideal,declaredEnabled=enabled)
    raw=factors.astype('<f4').tobytes();cal_id=psf.digest(root/'request.json');ref=s['experiment']['scanner'].get('definition',{})
    profile=dict(contract=NORM,id='crystalnorm_'+hashlib.sha256(raw+cal_id.encode()).hexdigest()[:32],label='Independent native crystal normalization',createdAt=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),detectors=len(ids),topologySha256=key,response=signature(s),factorsF32=base64.b64encode(raw).decode(),factorConvention='forward effective endpoint efficiency, not inverse correction weights',calibrationRequestSha256=cal_id,scannerId=ref.get('id'),scannerVersion=ref.get('version'),configurationFingerprint=ref.get('configurationFingerprint'),provenance=dict(backend='native-discrete-v107',method='independent uniform-source singles / unit-crystal reference',noise=s['countStatisticsModel']['settings']['poisson']),qc=dict(observedSingles=float(counts.sum()),minimumEnabledCounts=float(counts[enabled].min()),maximumRelativePoissonSE=float(1/np.sqrt(counts[enabled].min())) if s['countStatisticsModel']['settings']['poisson'] else 0.,disabled=int((~enabled).sum()),factorMin=float(factors[enabled].min()),factorMax=float(factors[enabled].max())),limitations=['Known calibration source activity, exposure and geometry required; their errors are not estimated','Effective per-crystal window factors do not separately identify physical gain and intrinsic efficiency','Gain with angular deposited-energy spectra is not exactly separable; independent image/source-position validation required','Independent-bin Poisson singles approximation; prompt/singles covariance not modeled'])
    if s.get('scannerNormalizationOnly'):
        profile['provenance']['readout']='AB6-9x9' if s.get('empiricalDetectorModel') else 'AB6-geometric'
        profile['provenance']['source']='centered uniform cylinder; face-local singles quadrature'
    atomic(root/'crystal-normalization-v107.json',profile)
    return profile
