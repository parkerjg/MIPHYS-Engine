"""Exercise the production scatter acquisition and read its existing v123 planes for the dense oracle."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def configure(q,folder,base,N,descriptor):
    import miphys_scatter_v94 as physics
    from pathlib import Path
    def save(path,data):
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(data))
        return hashlib.sha256(path.read_bytes()).hexdigest()
    # Stand-in saved attenuation operator for the compact scanner fixture.
    geom=base/'attenuation-geometry-v309';factors=folder/'attenuation'
    tasks=save(geom/'plan.json',dict(scaleTasks=[dict(chunk=0,begin=0,count=N)]))
    gm=save(geom/'manifest.json',{'files':{'plan.json':{'sha256':tasks}}})
    f=factors/'factors/000000.f64';f.parent.mkdir(parents=True)
    np.full(N,.9,dtype='<f8').tofile(f)
    am=save(factors/'manifest.json',dict(status='complete',identity=dict(geometrySha256=gm),
            pairs=N,files={'factors/000000.f64':dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest())}))
    save(folder/'merged-application-v286/compact301-fixture/manifest.json',dict(postResponseV290=dict(identity=dict(descriptor=descriptor)),
         savedAttenuationOperator=dict(enabled=True,factorRoot=str(factors),identity=am)))
    # Dense synthetic scatterer exercises both orders in the tiny fixture.
    labels=folder/'material.u16';np.zeros(8,dtype='<u2').tofile(labels)
    q['experiment']['scene']={'objects':[dict(id='water',roles=['attenuator'],geometry=dict(type='box',
        sizeCm=dict(x=.2,y=.2,z=.2)),material=dict(mu511CmInv=1.536))]}
    q['experiment']['environment']={'world':{'material':'vacuum'}}
    q['matchedScatterVersion']=1
    q['acquisitionPhysics'].update(scatter=True,attenuation=True)
    q['scatterModel']=dict(contract=physics.CONTRACT,settings=physics.settings(dict(coupledHistories=65536,mcEnergyApproximation=1,seed=328)),
        materialMap=dict(path=str(labels),sha256=hashlib.sha256(labels.read_bytes()).hexdigest()),materials=[dict(label=0,densityGcm3=16.,massFractions={'H':.1119,'O':.8881})],
        energyWindowKeV=[425,650],energyResolutionFwhmPercentAt511=12,
        crossSectionsSha256=hashlib.sha256(Path(physics.__file__).with_name('miphys_scatter_xsections_v94.json').read_bytes()).hexdigest())


def acquire(acq,base,q,n,nt):
    import miphys_array_store_v150 as arrays
    import miphys_intrinsic_psf_v93 as psf
    from miphys_scatter_pipeline_v94 import response_model
    from miphys_scatter_histories_v123 import Background,acquisition
    # Supply the empty legacy primary readout. The MPI code projects the real
    # fixture primary during matched acquisition. Scatter runs in full.
    def primary(root,s,op):
        folder=root/'detector-readout';folder.mkdir()
        (folder/'blocks.json').write_text(json.dumps(dict(contract=psf.CONTRACT,model=response_model(s),blocks=[])))
    op=SimpleNamespace(root=base,manifest=json.loads((base/'manifest.json').read_text()))
    with patch('miphys_intrinsic_pipeline_v93.acquisition',primary):acquisition(acq,q,op,2)
    bg=Background(acq,response_model(q))
    dense=np.zeros((n,n))
    for a,b in bg.paths:dense[a*nt:(a+1)*nt,b*nt:(b+1)*nt]=bg.plane(a,b)
    assert dense.sum()>0 and min(bg.audit['acceptedSamplePairs'])>0
    return dense,bg.audit
