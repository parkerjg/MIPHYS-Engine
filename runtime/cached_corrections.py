"""Matched saved-variant corrections for H=g diag(a) A B E, mean Hx+b.

E expands requested slices onto the native grid. Each saved source operator
uses its actual transpose in reverse order, including spatially varying PSF. b is an expected background,
never a subtraction of noisy counts. Zero-count rows remain in H.T(1).
"""
import json
from pathlib import Path
import numpy as np
from cached_effects import blurred_source, transmission

KEYS=('empiricalDetector','crystalNormalization','tof','rateEffects','attenuation','scatter','randoms','positronRange','nonCollinearity','detectorPsf','energyEfficiency')
FIELDS=dict(scatter='scatterFraction',randoms='randomFraction',
            positronRange='rangeFwhmMm',nonCollinearity='noncollinearityFwhmMm')

def options(request):
    raw=request.get('corrections',{})
    if not isinstance(raw,dict) or set(raw)-set(KEYS):raise ValueError('Unknown reconstruction correction')
    out={k:False for k in KEYS}
    out['attenuation']=request.get('attenuationCorrection',False)
    out.update(raw)
    if any(type(v) is not bool for v in out.values()):raise ValueError('Corrections must be on or off')
    if 'attenuationCorrection' in request and 'attenuation' in raw and request['attenuationCorrection']!=raw['attenuation']:
        raise ValueError('Conflicting attenuation correction settings')
    return out

def model(request,op):
    selected=options(request)
    m=dict(selected=selected,gain=1.,shapes=[],background=0.,
           blur=dict(rangeFwhmMm=0.,noncollinearityFwhmMm=0.))
    from miphys_attenuation_v66 import source_request,enabled
    source=source_request(request)
    from miphys_energy_efficiency_v95 import descriptor as efficiency_descriptor
    ed=efficiency_descriptor(source);m['energyEfficiency']=ed if selected['energyEfficiency'] else None
    if selected['energyEfficiency'] and ed is None:raise ValueError('Saved acquisition has no energy-efficiency model')
    from miphys_detector_psf_v90 import descriptor as psf_descriptor
    pd=psf_descriptor(source)
    m['detectorPsf']=pd if selected['detectorPsf'] else None
    if selected['detectorPsf'] and pd is None and source.get('detectorPsfModel',{}).get('contract')!='miphys-intrinsic-detector-psf-v93':raise ValueError('Saved acquisition has no detector PSF model')
    from miphys_positron_range_v69 import descriptor
    m['range']=descriptor(source) if selected['positronRange'] else None
    if selected['positronRange'] and source.get('kind')=='acquisition' and m['range'] is None:raise ValueError('Saved acquisition has no positron range model')
    from miphys_noncollinearity_v75 import enabled as angular_enabled
    from miphys_gaussian_noncollinearity_v82 import descriptor as gaussian_descriptor
    gd=gaussian_descriptor(source)
    m['gaussian']=gd if selected['nonCollinearity'] else None
    m['angular']=angular_enabled(source) and gd is None and selected['nonCollinearity']
    if selected['nonCollinearity'] and source.get('kind')=='acquisition' and not angular_enabled(source):raise ValueError('Acquisition has no material angular response')
    if selected['empiricalDetector']:
        from miphys_empirical_detector_v109 import validate as validate_empirical
        m['empiricalDetector']=validate_empirical(request)
    if selected['crystalNormalization']:
        from miphys_crystals_v107 import normalization
        normalization(op,request)
    if selected['tof']:
        from miphys_tof_v106 import validate as validate_tof
        validate_tof(source)
    if selected['rateEffects']:
        from miphys_rate_effects_v105 import validate as validate_rate
        validate_rate(source)
    if selected['randoms'] and source.get('kind')=='acquisition' and not source.get('acquisitionPhysics',{}).get('randoms'):raise ValueError('Acquisition has no saved singles/randoms estimate')
    if source.get('empiricalDetectorModel') or source.get('crystalModel') or source.get('tofModel') or source.get('randomsModel') or ed or enabled(source) or descriptor(source) or angular_enabled(source) or pd or source.get('detectorPsfModel',{}).get('contract')=='miphys-intrinsic-detector-psf-v93':
        if selected['scatter'] and source.get('scatterModel',{}).get('contract')!='miphys-object-sss-dss-v94':raise ValueError('Acquisition has no saved object scatter estimate')
        if selected['randoms']:
            from miphys_randoms_v104 import validate
            validate(source)
        # Attenuation is already embedded per ray in the selected operator.
        return m
    if not any(selected.values()):return m
    acquisition=Path(request['acquisition'])
    kind=json.loads((acquisition/'request.json').read_text())['kind']
    if kind=='poisson':
        report=json.loads((acquisition/'poisson-report.json').read_text())
        effects=report.get('effects',{})
        for k,field in FIELDS.items():
            if selected[k] and not effects.get(field,0)>0:
                raise ValueError(k+' correction requires that effect in the saved variant')
        m['gain']=float(report['referenceProjectionSum'])/float(report['effectedProjectionSum'])
        pair_count=sum(int(c['pairs']) for c in op.chunks)
        fraction=sum(float(effects.get(FIELDS[k],0)) for k in ('scatter','randoms') if selected[k])
        m['background']=float(report['referenceProjectionSum'])*fraction/pair_count
        for k in ('positronRange','nonCollinearity'):
            if selected[k]:m['blur'][FIELDS[k]]=float(effects[FIELDS[k]])
    elif any(selected[k] for k in FIELDS):
        raise ValueError('MC/background/blur estimates are not available: these corrections currently require saved discrete variants')
    if selected['attenuation']:
        from cached_attenuation import model as attenuation_model
        ac=attenuation_model(acquisition)
        m.update(gain=ac['gain'],shapes=ac['shapes'])
    if not np.isfinite(m['gain']) or m['gain']<=0 or not np.isfinite(m['background']) or m['background']<0:
        raise ValueError('Invalid frozen correction scale/background')
    return m

def has_blur(m):return bool(m.get('detectorPsf')) or bool(m.get('range')) or bool(m.get('gaussian')) or any(m['blur'].values())

def blur(image,op,m):
    # The material-dependent operator has a separate, explicitly ordered transpose.
    if m.get('range'):
        from miphys_positron_range_v69 import operator
        image=operator(op.manifest['configuration'],m['range']).forward(image)
    elif any(m['blur'].values()):image=blurred_source(image,op.manifest['configuration'],m['blur'])
    if m.get('gaussian'):
        from miphys_gaussian_noncollinearity_v82 import operator
        image=operator(op.manifest['configuration'],m['gaussian']).forward(image)
    if m.get('detectorPsf'):
        from miphys_detector_psf_v90 import operator
        image=operator(op.manifest['configuration'],m['detectorPsf']).forward(image)
    return image

def transpose(image,op,m):
    if m.get('detectorPsf'):
        from miphys_detector_psf_v90 import operator
        image=operator(op.manifest['configuration'],m['detectorPsf']).transpose(image)
    if m.get('gaussian'):
        from miphys_gaussian_noncollinearity_v82 import operator
        image=operator(op.manifest['configuration'],m['gaussian']).transpose(image)
    if m.get('range'):
        from miphys_positron_range_v69 import operator
        return operator(op.manifest['configuration'],m['range']).transpose(image)
    return blurred_source(image,op.manifest['configuration'],m['blur']) if any(m['blur'].values()) else image


def expand(image,op):
    native=np.zeros((op.nz,op.ny,op.nx))
    native[op.start:op.stop]=np.repeat(image,op.factor,axis=0)
    return native

def reduce(native,op):
    return native[op.start:op.stop].reshape(op.shape[0],op.factor,op.ny,op.nx).sum(axis=1)

def attach_background(data,y,chunk,op,m,centers=None):
    if not m['background'] or not len(data['y']):return
    factor=m['gain']
    if m['shapes']:
        path=op.root/chunk['folder']/'pairs.bin'
        if path.stat().st_size!=int(chunk['pairs'])*8:raise ValueError('Invalid detector pair file')
        pairs=np.fromfile(path,dtype='<u4').reshape(-1,2)[y>0]
        if np.any(pairs>=len(centers)):raise ValueError('Invalid detector pair index')
        factor=factor*transmission(centers[pairs[:,0]],centers[pairs[:,1]],m['shapes'])
    offset=np.broadcast_to(m['background']/factor,data['y'].shape).copy()
    if not np.all(np.isfinite(offset)) or np.any(offset<0):raise ValueError('Invalid background in projector units')
    data['backgroundOverFactor']=offset

def sensitivity(root,request,op,ctx,groups,gate,counts):
    from miphys_cached_projector import CachedProjector
    from run_cached_web import atomic
    from miphys_attenuation_v66 import source_request,enabled,full_sensitivity
    from miphys_noncollinearity_v75 import enabled as angular_enabled
    if enabled(source_request(request)) or source_request(request).get('positronRangeModel') or angular_enabled(source_request(request)) or source_request(request).get('acquisitionPhysics',{}).get('detectorPsf'):
        native=full_sensitivity(root,request,op,ctx,groups,gate,counts) if (enabled(source_request(request)) or angular_enabled(source_request(request))) else np.load(Path(request['acquisition'])/'sensitivity.npy',allow_pickle=False)
        if native.shape!=(op.nz,op.ny,op.nx):raise ValueError('Invalid native sensitivity dimensions')
        m=model(request,op)
        result=reduce(transpose(native,op,m),op)
        on=options(request)['attenuation']
        report=dict(contract='miphys-ray-attenuation-v66',enabled=on,selected=options(request),
            label='per-ray attenuation' if on else 'attenuation uncorrected' if enabled(source_request(request)) else 'attenuation off',
            model='H = per-ray attenuated geometric projector' if on else 'H = original geometric projector',
            acquisitionGain=1.,fullSensitivity=True,zeroCountPairsIncluded=True,
            scaling='Physical source density preserved; no count or image normalization')
        from miphys_positron_range_v69 import summary as range_summary
        report['positronRange']=range_summary(m.get('range'))
        if m.get('range'):report['label'] += ' + isotope/material range';report['model']='H = selected photon projector * R * E; sensitivity = E.T * R.T * A.T * 1'
        atomic(Path(root)/'attenuation-correction.json',report)
        from miphys_gaussian_noncollinearity_v82 import descriptor as gaussian_descriptor,summary as gaussian_summary
        gd=gaussian_descriptor(source_request(request))
        if gd:
            report['nonCollinearity']=dict(enabled=bool(m.get('gaussian')),**gaussian_summary(gd))
            report['label']+=' + material Gaussian approximation' if m.get('gaussian') else ' + Gaussian non-collinearity uncorrected'
            report['model']='H = A_mu * B * R * E; sensitivity = E.T * R.T * B.T * A_mu.T * 1' if m.get('gaussian') else 'H = selected photon projector * R * E; Gaussian response omitted by request'
        elif angular_enabled(source_request(request)):
            report['nonCollinearity']=dict(enabled=m['angular'],operator=op.manifest.get('nonCollinearityOperator') or op.manifest.get('directionalDetectorOperator',{}).get('angular'),location='annihilation material',pairOrder='all scanner-admitted pairs')
            report['label']+=' + material non-collinearity' if m['angular'] else ' + non-collinearity uncorrected'
            report['model']='H = selected material photon operator * R * E; sensitivity = E.T * R.T * H_photon.T * 1'
        report['attenuationEnabled']=on;report['enabled']=bool(on or m.get('range') or m.get('angular') or m.get('gaussian'))
        from miphys_detector_psf_v90 import descriptor as psf_descriptor,summary as psf_summary
        pd=psf_descriptor(source_request(request))
        if pd:
            report['detectorPsf']=dict(enabled=bool(m.get('detectorPsf')),model=psf_summary(pd))
            report['enabled']=bool(report['enabled'] or m.get('detectorPsf'))
            report['label']+=' + detector PSF' if m.get('detectorPsf') else ' + detector PSF uncorrected'
            report['model']='H = selected A_mu D B R E; sensitivity = E.T R.T B.T D.T A_mu.T 1; unchecked factors omitted'
        atomic(Path(root)/'reconstruction-corrections.json',report)
        return result
    m=model(request,op);native_op=CachedProjector(op.root,response=op.response)
    if m['selected']['attenuation']:
        from cached_attenuation import corrected_sensitivity
        native=corrected_sensitivity(root,request,native_op,ctx,groups,gate,counts)
    else:
        native=np.load(Path(request['acquisition'])/'sensitivity.npy',allow_pickle=False)*m['gain']
        atomic(Path(root)/'attenuation-correction.json',dict(enabled=False))
    if native.shape!=native_op.shape:raise ValueError('Expected full native geometric sensitivity')
    result=reduce(transpose(native,op,m),op)
    enabled=[k for k,v in m['selected'].items() if v]
    report=dict(contract='miphys-reconstruction-corrections-v1',enabled=bool(enabled),
        selected=m['selected'],label=', '.join(enabled) if enabled else 'none',
        model='H = gain * diag(transmission) * A * B * E; predicted = H*x + background',
        acquisitionGain=m['gain'],backgroundPerPair=m['background'],blur=m['blur'],
        fullSensitivity=True,zeroCountPairsIncluded=True,
        noise='Poisson MLEM likelihood; no inverse-noise filter',
        scope='Backgrounds and Gaussian corrections use frozen discrete surrogate models, not MC-derived estimates. MC attenuation uses frozen material geometry; its absolute activity scale remains unknown.',
        selection='Native-grid blur with zero activity outside requested support; transpose then sum native planes',
        partialCorrections='Unchecked effects are omitted; selecting only some effects intentionally leaves model mismatch.')
    ac_path=Path(root)/'attenuation-correction.json'
    ac_report=json.loads(ac_path.read_text())
    ac_report['otherCorrections']={k:v for k,v in m['selected'].items() if k!='attenuation'}
    ac_report['chainReport']='reconstruction-corrections.json'
    if m['background'] or has_blur(m):
        ac_report['numerator']='Uses the complete correction chain; see reconstruction-corrections.json'
    atomic(ac_path,ac_report)
    atomic(Path(root)/'reconstruction-corrections.json',report)
    return result
