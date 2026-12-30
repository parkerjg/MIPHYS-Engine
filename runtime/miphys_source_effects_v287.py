"""Versioned source operators for the v2 chain D G B P E.

P: existing frozen material positron-range kernels.
B: explicitly selected existing Gaussian/mixture acollinearity approximation.
E: crop/thickness expansion. Existing reconstruction applies E.T P.T B.T G.T D.T.
Full-angular transport is never converted to B by this adapter.
"""
import json
from pathlib import Path

VERSION=287
ALLOWED=('empiricalDetector','countStatistics','positronRange','nonCollinearity')

def source(request):
    return request if request['kind']=='acquisition' else json.loads((Path(request['acquisition'])/'request.json').read_text())

def validate(request):
    version=request.get('sourceEffectsVersion',286)
    if type(version) is not int or version not in (286,287,288,289,290):raise ValueError('Unsupported v2 source-effects version')
    parent=source(request)
    if request['kind']=='reconstruction' and version!=parent.get('sourceEffectsVersion',286):raise ValueError('Source-effects version differs from frozen acquisition')
    allowed=ALLOWED+('attenuation','tof','scatter','detectorPsf','energyEfficiency','crystalVariation','crystalNormalization','randoms','rateEffects') if version>=289 else ALLOWED+('attenuation','tof') if version>=288 else ALLOWED if version==287 else ('empiricalDetector','countStatistics')
    effects=request.get('acquisitionPhysics',{}) if request['kind']=='acquisition' else request.get('corrections',{})
    unsupported=[key for key,value in effects.items() if value and key not in allowed]
    if unsupported:raise ValueError('V2 effects stage '+str(version)+' does not yet support: '+', '.join(unsupported))
    flags=parent.get('acquisitionPhysics',{})
    if version>=289:
        fields={'scatter':'scatterModel','detectorPsf':'detectorPsfModel','energyEfficiency':'energyEfficiencyModel','crystalVariation':'crystalModel','rateEffects':'rateEffectsModel','countStatistics':'countStatisticsModel'}
        for effect,field in fields.items():
            if bool(flags.get(effect))!=bool(parent.get(field)):raise ValueError('Frozen effect/model mismatch: '+effect)
            correction='crystalNormalization' if effect=='crystalVariation' else effect
            if request['kind']=='reconstruction' and effects.get(correction) and not flags.get(effect):raise ValueError('Correction requires its frozen acquisition effect: '+correction)
            if request['kind']=='reconstruction' and field in request and request[field]!=parent.get(field):raise ValueError('Reconstruction cannot replace frozen model: '+field)
        singles=bool(flags.get('randoms') or flags.get('rateEffects') or parent.get('crystalCalibration'))
        if singles!=bool(parent.get('randomsModel')):raise ValueError('Frozen singles/randoms flag/model mismatch')
        if request['kind']=='reconstruction' and effects.get('randoms') and not flags.get('randoms'):raise ValueError('Randoms correction requires acquisition randoms')
    if version>=288:
        for key in ('attenuation','tof'):
            if request['kind']=='reconstruction' and effects.get(key) and not flags.get(key):raise ValueError('Correction requires its frozen acquisition effect: '+key)
        if bool(flags.get('tof'))!=bool(parent.get('tofModel')):raise ValueError('Frozen TOF flag/model mismatch')
        if parent.get('tofModel'):
            from miphys_tof_v106 import validate as validate_tof
            validate_tof(parent)
            if request['kind']=='reconstruction' and request.get('tofModel')!=parent['tofModel']:raise ValueError('Reconstruction cannot replace frozen TOF model')
    if version==286:
        if request.get('positronRangeModel') or request.get('nonCollinearityModel'):raise ValueError('V286 has no source-effects integration; submit a new v287 acquisition')
        return
    from miphys_positron_range_v69 import descriptor as range_descriptor
    from miphys_gaussian_noncollinearity_v82 import descriptor as gaussian_descriptor
    for key,field,descriptor in [('positronRange','positronRangeModel',range_descriptor),('nonCollinearity','nonCollinearityModel',gaussian_descriptor)]:
        on=bool(flags.get(key));model=parent.get(field)
        if on!=bool(model):raise ValueError('Frozen source effect/model mismatch: '+key)
        if on and descriptor(parent) is None and not (version>=288 and key=='nonCollinearity' and model.get('contract')=='miphys-material-acollinearity-v75'):raise ValueError('Unsupported source model; full-angular transport requires v288')
        if request['kind']=='reconstruction':
            if effects.get(key) and not on:raise ValueError('Correction requires its frozen acquisition effect: '+key)
            if field in request and request[field]!=model:raise ValueError('Reconstruction cannot replace frozen source model: '+key)

def description(request):
    parent=source(request);flags=parent.get('acquisitionPhysics',{}) if request['kind']=='acquisition' else request.get('corrections',{})
    from miphys_gaussian_noncollinearity_v82 import descriptor
    use_p=bool(flags.get('positronRange'));use_b=bool(flags.get('nonCollinearity') and descriptor(parent));use_d=bool(flags.get('empiricalDetector'))
    forward=('D ' if use_d else '')+'G '+('B ' if use_b else '')+('P ' if use_p else '')+'E'
    transpose='E.T '+('P.T ' if use_p else '')+('B.T ' if use_b else '')+'G.T'+(' D.T' if use_d else '')
    from miphys_transport_v288 import selected
    transport=selected(request)
    if transport:
        forward='T '+('B ' if use_b else '')+('P ' if use_p else '')+'E'
        transpose='E.T '+('P.T ' if use_p else '')+('B.T ' if use_b else '')+'T.T'
    if request.get('sourceEffectsVersion')==290 and transport:
        forward=('D ' if use_d else '')+forward
        transpose+=(' D.T' if use_d else '')
    if request.get('sourceEffectsVersion',0)>=289:
        # T/G describes primary photon transport; L is residual detector PSF and
        # W is post-readout mask/normalization/rate survival. Background is additive.
        use_l=bool(flags.get('detectorPsf'))
        use_w=bool(flags.get('rateEffects') or flags.get('crystalVariation') or flags.get('crystalNormalization'))
        forward=('W ' if use_w else '')+('L ' if use_l else '')+forward
        transpose+=(' L.T' if use_l else '')+(' W.T' if use_w else '')
    if request.get('savedAttenuationVersion')==309:
        forward=forward.replace('T ',('A ' if flags.get('attenuation') else '')+'G ')
        transpose=transpose.replace('T.T','G.T'+(' A' if flags.get('attenuation') else ''))
    if request.get('savedTimingVersion')==311:
        forward=forward.replace('G ','G_TOF ');transpose=transpose.replace('G.T','G_TOF.T')
    if request.get('savedAngularVersion')==313 and flags.get('nonCollinearity'):
        forward=forward.replace('G_TOF ','N_v[A G_TOF] ' if flags.get('attenuation') else 'N_v[G_TOF] ') if request.get('savedTimingVersion')==311 else forward.replace('G ','N_v[A G] ' if flags.get('attenuation') else 'N_v[G] ')
        forward=forward.replace('A N_v[','N_v[')
        transpose='Matched transpose of '+forward.strip()
    from miphys_positron_range_v69 import identity as range_identity
    from miphys_gaussian_noncollinearity_v82 import identity as gaussian_identity
    return dict(contract='miphys-post-projection-effects-v290' if request.get('sourceEffectsVersion')==290 else 'miphys-full-effects-v289' if request.get('sourceEffectsVersion',0)>=289 else 'miphys-source-effects-v288' if transport else 'miphys-source-effects-v287',formula='H = '+forward.strip(),transpose=transpose,sensitivity=transpose+' 1',backgrounds='selected saved scatter and randoms, excluded from primary sensitivity',
        enabled=dict(positronRange=use_p,gaussianNonCollinearity=use_b,factorizedMaterialNonCollinearity=bool(request.get('savedAngularVersion')==313 and flags.get('nonCollinearity')),empiricalDetector=use_d),
        rangeIdentity=range_identity(parent.get('positronRangeModel')),
        gaussianIdentity=gaussian_identity(descriptor(parent)),
        transportEffects={k:bool(flags.get(k)) for k in ('attenuation','tof','nonCollinearity')} if transport else None,
        boundary='Native-grid zero exterior; no lost-mass renormalization',
        sourceApproximation='V313: material angular quadrature with first-order source-position detector redistribution, uniform entrance footprint, nominal-pair conditional TOF and pair-averaged attenuation; no perturbed-path attenuation or runtime ray tracing.' if request.get('savedAngularVersion')==313 else 'V309: pair-averaged attenuation A on merged geometry G; fixed-grid mu sampling; compact detector response follows projection. No runtime ray tracing.' if request.get('savedAttenuationVersion')==309 else 'V290: saved pair-averaged detector response AFTER incident projection, independently of selected attenuation/angular/TOF; source operators retain their frozen models.' if request.get('sourceEffectsVersion')==290 else 'Transport T uses selected finite-face/vertex attenuation, conditional #12 and signed timing; source P/B retain existing local homogeneous source-material range kernels and explicitly selected central-FOV Gaussian/mixture acollinearity; no full-angular substitution')

def acquisition_sensitivity(request,op,photon_sensitivity):
    """Photon sensitivity remains available separately; return full source H.T 1."""
    import numpy as np
    result=np.asarray(photon_sensitivity)
    from miphys_gaussian_noncollinearity_v82 import descriptor,operator
    gd=descriptor(request)
    if gd:result=operator(op.manifest['configuration'],gd).transpose(result)
    if request.get('positronRangeModel'):
        from miphys_positron_range_v69 import operator as range_operator
        result=range_operator(op.manifest['configuration'],request['positronRangeModel']).transpose(result)
    return result
