"""Frozen scanner and attenuation identity checks from Step 2c."""
import json,hashlib
import numpy as np
from pathlib import Path

from ram_scanner import read
def load(p):return json.loads(read(p))

def load_digest(path):
    raw=read(path)
    return json.loads(raw),hashlib.sha256(raw).hexdigest()

def input_state(args, request=None, acquiring=False):
    acq=Path(args.acquisition).resolve();recon=Path(args.reconstruction).resolve()
    q=load(acq/'request.json');r=request if request is not None else load(recon/'request.json')
    d=q['mergedProjectorV286'];base=Path(q['cache']).resolve();compact=None
    m,geometry_sha=load_digest(base/'manifest.json')
    cm=None
    if q.get('compactPipelineVersion')!=301 or r.get('compactPipelineVersion')!=301 or r['mergedProjectorV286']!=d or Path(r['acquisition']).resolve()!=acq or Path(r['cache']).resolve()!=base:raise ValueError('Acquisition/reconstruction identity mismatch')
    if m.get('status')!='complete' or m['configuration'].get('projectorVersion')!=2 or geometry_sha!=d['geometryManifestSha256']:
        raise ValueError('Expected verified v2 geometry')
    if d.get('onFlyPairs') or m.get('contract')=='miphys-otf-pair-plan-v1':
        if (d.get('onFlyPairs') is not True or m.get('contract')!='miphys-otf-pair-plan-v1'
                or m.get('entries')!=0 or m.get('pairVerification',{}).get('passed') is not True
                or m.get('pairVerification',{}).get('complete') is not True):
            raise ValueError('Unverified on-the-fly pair plan')
    elif m.get('step1Verification',{}).get('passed') is not True:
        raise ValueError('Expected verified v2 geometry')
    if q['acquisitionPhysics'].get('empiricalDetector'):
        compact=Path(d['responseRoot']).resolve()/'compact-response'
        cm,response_sha=load_digest(compact/'manifest.json')
        if response_sha!=d['responseManifestSha256'] or cm['key']!=d['responseKey'] or cm['identity']['geometryManifestSha256']!=d['geometryManifestSha256'] or cm['identity']['modelSha256']!=d['modelSha256']:raise ValueError('Compact response identity mismatch')
        marker=load(compact/'complete.json');v,verification_sha=load_digest(compact/'verification.json')
        if marker['manifestSha256']!=d['responseManifestSha256'] or marker['reportSha256']!=verification_sha or v.get('allSamplesBitwiseEqual') is not True:raise ValueError('Compact preparation receipt mismatch')
    elif d.get('responseRoot') or d.get('responseManifestSha256'):
        raise ValueError('Geometric acquisition unexpectedly references a #12 response')
    cfg=m['configuration'];nx,ny,nz=map(int,cfg['grid']);sel={} if acquiring else r['selection'];ratio=float(sel.get('slice_mm',cfg['nativeSliceMm']))/cfg['nativeSliceMm'];factor=round(ratio);start=int(sel.get('start_native',0));slices=int(sel.get('slices') or (nz-start)//factor)
    if factor<1 or abs(factor-ratio)>1e-8 or start<0 or start+slices*factor>nz:raise ValueError('Invalid selected grid')
    shape=(slices,ny,nx);subsets=int(r['subsets']);n=int(m['detectorCount'])
    from geometric_detector import dimensions
    dim=cm['dimensions'] if cm else dimensions(q)
    if not 1<=subsets<=32 or dim['faces']*dim['tangential']*dim['axial']!=n:raise ValueError('Invalid geometry/response dimensions')
    # Request the saved scalar attenuation only, never generate a cache from this pilot.
    attenuation=None
    if acquiring:
        selected=bool(q['acquisitionPhysics'].get('attenuation'))
    else:
        selected=bool(r.get('corrections',{}).get('attenuation',r.get('attenuationCorrection',False))) and not args.geometry_only
    if selected and (d.get('onFlyPairs') or (q.get('fileContract') and q.get('onFlyAttenuationSha256'))):
        from otf_attenuation import read_factors, FOLDER
        attenuation = read_factors(q, m, acq / FOLDER)
    elif selected:
        matches={}
        for p in ((acq if acquiring else recon)/'merged-application-v286').glob('compact301-*/manifest.json'):
            a=load(p);ident=a.get('postResponseV290',{}).get('identity',{});at=a.get('savedAttenuationOperator',{})
            if ident.get('descriptor')==d and at.get('enabled') is True and at.get('factorRoot'):
                ar=Path(at['factorRoot']).resolve();matches[str(ar)]=at['identity']
        # The acquisition's saved factors are also compatible with this reconstruction if the reconstruction has not initialized them.
        if not matches and not acquiring:
            for p in (acq/'merged-application-v286').glob('compact301-*/manifest.json'):
                a=load(p);ident=a.get('postResponseV290',{}).get('identity',{});at=a.get('savedAttenuationOperator',{})
                if ident.get('descriptor')==d and at.get('enabled') is True and at.get('factorRoot'):matches[str(Path(at['factorRoot']).resolve())]=at['identity']
        if len(matches)!=1:raise ValueError('No unique saved attenuation receipt; use --geometry-only for explicitly uncorrected pilot or identify the compatible saved cache')
        ar,sha=next(iter(matches.items()));ar=Path(ar);am,att_sha=load_digest(ar/'manifest.json');geo=base/'attenuation-geometry-v309';gm,att_geo_sha=load_digest(geo/'manifest.json')
        if att_sha!=sha or am.get('status')!='complete' or am['identity']['geometrySha256']!=att_geo_sha or am['pairs']!=m['pairs']:raise ValueError('Saved attenuation identity mismatch')
        tasks,task_sha=load_digest(geo/'plan.json')
        if task_sha!=gm['files']['plan.json']['sha256']:raise ValueError('Saved attenuation task checksum mismatch')
        attenuation=(ar,am,tasks['scaleTasks'])
    return dict(acq=acq,recon=recon,q=q,r=r,d=d,base=base,m=m,compact=compact,cm=cm,shape=shape,subsets=subsets,n=n,start=start,factor=factor,scale=float(np.prod(np.asarray(cfg['fovMm'])/cfg['grid'])),attenuation=attenuation)
