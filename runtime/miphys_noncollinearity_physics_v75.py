"""Material-dependent two-photon angular distribution, independent-atom model.

Bohlen et al. JINST 7 (2012) P07018, equations 2.11, 3.1-3.4 and 3.6.
Tabulated Biggs profiles replace that paper's fitted profile parameterization.
This is not FLUKA, a measured tissue kernel, or a conduction-electron model.
Electron populations use Geant4's neutral-atom binding table. Chemical bonds,
positronium and in-flight annihilation are outside this version's model.
"""
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np

CONTRACT='miphys-material-acollinearity-v75'
ME=510998.95
ALPHA=7.2973525693e-3

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'))

def derive_element(entry,angles):
    """Offline table generation. Integrate momentum and isotropic COM orientation.

    For fixed COM boost q=gamma*beta, delta=2 atan(q sin(theta*)).
    Its conditional CDF is analytic; no Monte Carlo samples or Gaussian fit.
    """
    from scipy.interpolate import PchipInterpolator
    p=np.r_[0.,np.geomspace(1e-6,100.,16384)]
    capture=0.;cdf=np.zeros(len(angles));shell_reports=[]
    for shell in entry['shells']:
        E=float(shell['bindingEv']);n=float(shell['electrons'])
        chance=n*np.exp(-.5*(E/23.)**2)
        if chance==0:continue  # floating-point underflow, explicitly reported below
        jp=np.asarray(entry['logComptonProfiles'][str(shell['profileIndex'])])
        # Non-increasing profile is required for a nonnegative radial PDF.
        if np.max(np.diff(jp))>1e-6:raise ValueError('Nonmonotone source Compton profile')
        curve=PchipInterpolator(entry['logOnePlusMomentumAu'],np.minimum.accumulate(jp),extrapolate=False)
        z=np.log1p(p);z=np.minimum(z,entry['logOnePlusMomentumAu'][-1])
        J=np.exp(curve(z));I=-2*p*J*curve.derivative()(z)/(1+p)
        if np.min(I)<-1e-12:raise ValueError('Negative radial momentum density')
        I=np.maximum(I,0)
        F=np.sqrt(2*ME*E)/(ALPHA*ME)
        R=.9*np.exp(-.5*(p/(.7*F))**2)+.1*np.exp(-.5*(p/(1.5*F))**2)
        pdf=I*R;norm=np.trapezoid(pdf,p)
        if not norm>0:raise ValueError('Empty annihilation momentum profile')
        pdf/=norm
        momentum=p*ALPHA*ME;energy=2*ME-E
        if np.any((momentum>=energy)&(pdf>1e-30)):raise ValueError('Invalid annihilation kinematics')
        q=momentum/np.sqrt(np.maximum(energy**2-momentum**2,1.))
        value=np.zeros(len(angles))
        for start in range(0,len(angles),64):
            ratio=np.divide(np.tan(angles[start:start+64,None]/2),q[None,:],out=np.full((len(angles[start:start+64]),len(q)),np.inf),where=q[None,:]>0)
            r=np.minimum(ratio,1.)
            # Stable 1-sqrt(1-r*r), including extremely small angles.
            conditional=r*r/(1+np.sqrt(np.maximum(0,1-r*r)))
            value[start:start+64]=np.trapezoid(conditional*pdf,p,axis=1)
        value[0]=0.;cdf+=chance*value;capture+=chance
        shell_reports.append(dict(bindingEv=E,electrons=n,captureWeight=chance,
            momentumTailBoundaryPdf=float(pdf[-1]),radialNormalizationBeforeSelection=float(np.trapezoid(I,p))))
    cdf/=capture
    if not 1-cdf[-1]<1e-10:raise ValueError('Angular table does not cover the momentum distribution')
    return dict(captureWeight=capture,cdf=cdf.tolist(),shells=shell_reports)

@lru_cache(maxsize=1)
def library():
    path=Path(__file__).with_name('miphys_noncollinearity_library_v75.json')
    data=json.loads(path.read_text())
    if data.get('contract')!=CONTRACT:raise ValueError('Unsupported non-collinearity library')
    return data

def material(spec):
    if 'catalogMaterial' in spec:
        cat=json.loads(Path(__file__).with_name('miphys_positron_range_catalog_v1.json').read_text())
        m=cat['materials'].get(spec['catalogMaterial'])
        if m is None:raise ValueError('Unknown material '+str(spec['catalogMaterial']))
        fractions=m['mass_fractions']
    else:fractions=spec.get('massFractions')
    if not isinstance(fractions,dict) or not fractions:raise ValueError('Elemental mass fractions are required for non-collinearity')
    if any(not np.isfinite(v) or v<0 for v in fractions.values()) or abs(sum(fractions.values())-1)>1e-3:raise ValueError('Invalid material mass fractions')
    # This version has no free-electron-gas response; never pretend a neutral atom
    # is the validated response of elemental metal.
    metals={'Al','Ca','Fe','K','Mg','Na','Zn'}
    present={k for k,v in fractions.items() if v>0}
    if len(present)==1 and present&metals:raise ValueError('Elemental metal requires a conduction-electron response; not supported by the bound-electron library')
    lib=library();cdf=np.zeros(len(lib['anglesRad']));total=0.
    for symbol,w in fractions.items():
        if w==0:continue
        e=lib['elements'].get(symbol)
        if e is None:raise ValueError('No angular response for element '+symbol)
        a=w/e['atomicMass']*e['captureWeight'];cdf+=a*np.asarray(e['cdf']);total+=a
    cdf/=total
    if not np.all(np.isfinite(cdf)) or np.min(np.diff(cdf))<-1e-13:raise ValueError('Invalid angular CDF')
    return dict(contract=CONTRACT,massFractions=fractions,anglesRad=lib['anglesRad'],cdf=cdf.tolist(),
                model='Bohlen bound-electron independent-atom approximation',densityScaling=False)

def quadrature(spec,radial=16,azimuth=32):
    if type(radial) is not int or radial not in (4,8,16,32,64,128):raise ValueError('Angular radial order must be 4, 8, 16, 32, 64 or 128')
    if type(azimuth) is not int or azimuth not in (8,16,32,64,128):raise ValueError('Angular azimuth order must be 8, 16, 32, 64 or 128')
    d=material(spec);cdf=np.asarray(d['cdf']);angles=np.asarray(d['anglesRad'])
    # Remove flat CDF sections for an unambiguous inverse. Gauss integration covers
    # [0,1]; no arbitrary angular/FWHM cutoff or count renormalization is applied.
    keep=np.r_[True,np.diff(cdf)>0];u,w=np.polynomial.legendre.leggauss(radial)
    theta=np.interp((u+1)/2,cdf[keep],angles[keep]);weights=w/2
    return dict(anglesRad=theta.tolist(),weights=weights.tolist(),azimuth=azimuth,
                definition=d,quadrature='Gauss-Legendre inverse CDF / uniform azimuth',
                maxSampledAngleRad=float(theta[-1]),tableTailProbability=float(max(0,1-cdf[-1])))

if __name__=='__main__':
    atoms=json.loads(Path(__file__).with_name('miphys_noncollinearity_atoms_v75.json').read_text())
    angles=np.r_[0.,np.geomspace(1e-7,.25,2048)]
    output=dict(contract=CONTRACT,anglesRad=angles.tolist(),sources=atoms['sources'],modelCitation=atoms['modelCitation'],
        atomicDataSha256=digest(Path(__file__).with_name('miphys_noncollinearity_atoms_v75.json')),elements={},
        scope='Neutral bound-electron independent-atom model; no conduction electrons, chemical bonding, positronium or in-flight annihilation. Not a validated tissue measurement.')
    for symbol,e in atoms['elements'].items():
        output['elements'][symbol]=dict(atomicMass=e['atomicMass'],**derive_element(e,angles));print(symbol,flush=True)
    Path(__file__).with_name('miphys_noncollinearity_library_v75.json').write_text(canonical(output)+'\n')
