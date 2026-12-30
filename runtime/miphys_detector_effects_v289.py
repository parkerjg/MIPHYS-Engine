"""Detector probabilities at conditional photon directions, before v2 merging.

Acquisition uses physical endpoint gains/efficiencies. Reconstruction uses only
its selected ideal spectral response and independently measured normalization.
Assigned #12 channel factors remain separate from incident endpoint factors.
"""
import copy,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def preparation(request,base,use,model):
    from miphys_source_effects_v287 import source
    from miphys_projector_v2 import digest
    import miphys_crystals_v107 as crystals
    import miphys_energy_efficiency_v95 as energy
    parent=source(request);op=SimpleNamespace(root=base)
    # Keep large activity payloads out of each distributed worker's state.
    keys=('kind','acquisition','acquisitionPhysics','corrections','crystalModel','crystalNormalization','crystalCalibration','energyEfficiencyModel','countStatisticsModel','randomsModel','empiricalDetectorModel','detectorPsfModel')
    compact={k:copy.deepcopy(v) for k,v in request.items() if k in keys}
    selected_crystals=crystals.selected(request)
    selected_energy=energy.selected(request)
    identity=dict(version=289,useConditionalResponse=use,energy=None,crystals=None,normalization=None)
    if selected_energy:
        energy.operator(request)  # check content hash, axes and probabilities now
        identity['energy']={k:v for k,v in energy.descriptor(request).items() if k!='path'}
    if selected_crystals:
        crystals.state(op,request)
        if request['kind']=='acquisition':identity['crystals']=crystals.descriptor(request)
        else:
            crystals.normalization(op,request)
            # Correction depends on measured factors and the known mask, not truth gains.
            identity['crystals']=dict(signature=crystals.signature(request),enabled=crystals.state(op,request)[2].tolist())
            identity['normalization']=request['crystalNormalization']
    names=('miphys_detector_effects_v289.py','miphys_crystals_v107.py','miphys_energy_efficiency_v95.py')
    identity['implementation']={n:digest(Path(__file__).with_name(n)) for n in names}
    return identity,compact


def initialize(state):
    import miphys_crystals_v107 as crystals
    import miphys_energy_efficiency_v95 as energy
    s=state['detectorRequestV289'];op=SimpleNamespace(root=Path(state['base']))
    parent=crystals.source(s);physical=s['kind']=='acquisition';c=state['scanner']
    state['endpointV289']=None
    if parent.get('empiricalDetectorModel'):
        # #12 already includes its energy window. Do not fold it again.
        if state['use'] and physical and crystals.selected(s):
            state['channelWeights']=crystals.mc_weights(op,s,state['model'])
        return
    response=None;normalization=None
    if crystals.selected(s):
        response=crystals.endpoint(op,s,ideal=not physical)
        if not physical:normalization=crystals.normalization(op,s)
        def probability(indices,direction):
            ix=np.broadcast_to(indices,np.shape(direction)[:-1]);normal=c['boreNormals'][c['blocks'][ix]]
            p=response.probability(ix,direction,normal)
            return p if normalization is None else p*normalization[ix]
    elif energy.selected(s):
        response=energy.operator(s)
        def probability(indices,direction):
            ix=np.broadcast_to(indices,np.shape(direction)[:-1]);normal=c['boreNormals'][c['blocks'][ix]]
            return response.probability(511.,direction,normal)
    if response is not None:state['endpointV289']=probability


def acquisition_sensitivity(root,s,op):
    """H.T(1) for primary counts only, including post-readout channel/rate loss.

    Rates are conditioned on this acquisition's frozen singles load. Additive
    scatter/randoms do not become part of primary sensitivity. Files keep the
    measured-plane transpose bounded to one face pair at a time.
    """
    import miphys_array_store_v150 as arrays
    import miphys_intrinsic_psf_v93 as psf
    from miphys_intrinsic_pipeline_v93 import detector_model,atomic
    from miphys_source_effects_v287 import acquisition_sensitivity as source_transpose
    from miphys_energy_efficiency_v95 import pair_factors
    root=Path(root);response=psf.Response.load(op.root,detector_model(s));folder=root/'primary-sensitivity-back-v289';folder.mkdir(exist_ok=True)
    survival=None
    if s.get('rateEffectsModel'):
        from miphys_rate_effects_v105 import load
        survival,_,_=load(root,response.model)
    for a,b,y in psf.iter_blocks(root/'detector-readout'):
        v=np.ones_like(y) if survival is None else survival(a,b)
        if s.get('crystalModel') and not s.get('empiricalDetectorModel'):
            from miphys_crystals_v107 import mask
            v=v*mask(op,s,response,a,b)
        arrays.save(folder/psf.block_name(a,b),response.apply(a,b,v,transpose=True))
    result=np.zeros(op.shape)
    if getattr(op,'shared_ab6',False):
        from miphys_ab6_phase import forward
        arrays.commit()
        workers=json.loads((root/'execution-resources.json').read_bytes())['workersPerNode']
        result=forward(root,s,op,workers,weighted=True)
    else:
        for ch in op.chunks:
            v=psf.extract(op,ch,response,folder);eff=pair_factors(op,ch,s)
            op.back_chunk(v if eff is None else v*eff,ch,result)
    arrays.save(root/'photon-sensitivity-v289.npy',result)
    arrays.save(root/'sensitivity.npy',source_transpose(s,op,result))
    atomic(root/'primary-sensitivity-v289.json',dict(contract='miphys-primary-sensitivity-v289',includes=['conditional photon transport','selected detector response','known disabled-channel mask','frozen primary rate survival','source operator transpose'],excludes=['additive scatter','additive randoms'],rateDerivative='fixed acquired singles load; not a derivative through the count-rate model'))
    arrays.remove_tree(folder)
