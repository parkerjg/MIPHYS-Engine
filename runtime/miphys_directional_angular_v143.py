"""Bounded regeneration of the full material-angular directional operator.

Retains the original radial/azimuth/path/entrance quadrature and exact material
mask. No angular sample coefficients are persisted. Patient attenuation is
applied separately on a->vertex and vertex->b. Only measured-pair topology is
cached, keyed by the frozen material/angular definition as well as the scanner.
"""
import json
import os
from pathlib import Path
import time
import zlib
import hashlib
import numpy as np
from miphys_attenuation_v66 import digest
from miphys_directional_cluster_v134 import atomic


def initialize(s):
    if digest(s['nativeLibrary']) != s['nativeLibrarySha256']:
        raise ValueError('Angular accelerator checksum mismatch')
    if digest(s['labels']) != s['labelSha']:
        raise ValueError('Compact angular material-map checksum mismatch')
    if Path(s['labels']).stat().st_size != 2*int(np.prod(s['cfg']['grid'])):
        raise ValueError('Compact angular material-map size mismatch')
    os.environ['MIPHYS_ANGULAR_NATIVE']=s['nativeLibrary']
    from miphys_noncollinearity_geometry_v75 import cached_material_support
    c=s['scanner'];cfg=s['cfg']
    s['entrance']={**c,'centers':c['centers']-c['boreNormals'][c['blocks']]*c['crystalSizeMm'][2]/2}
    s['supports']=[cached_material_support(s['labels'],s['labelSha'],label,
        tuple(cfg['grid']),tuple(cfg['fovMm']),tuple(cfg['centerMm'])) for label,q in s['angular']]


def samples(s,i,j,q,support):
    """Use the existing native integrator, one endpoint/radial node at a time.

    There is exactly one native sample callback per invocation. Quadrature
    nodes, weights and their order are retained; batching does not approximate
    the angular law. A vertex must pass the original exact material mask.
    """
    from miphys_noncollinearity_geometry_v75 import endpoints,pair_response
    c=s['entrance'];cfg=s['cfg'];finite=cfg['detectorGeometry']=='finite-face-gauss2'
    aa=endpoints(c['centers'][i],c['boreNormals'][c['blocks'][i]],c['crystalSizeMm'],finite)
    bb=endpoints(c['centers'][j],c['boreNormals'][c['blocks'][j]],c['crystalSizeMm'],finite)
    divisor=len(aa)*len(bb)
    for a in aa:
        for b in bb:
            # pair_response only indexes the two selected detector centres.
            single={**c,'centers':{i:a,j:b}};one={**cfg,'detectorGeometry':'center-ray'}
            for k in range(len(q['weights'])):
                quad={**q,'weights':q['weights'][k:k+1],'anglesRad':q['anglesRad'][k:k+1]}
                batch=[]
                pair_response(single,one,i,j,quad,None,s['pathOrder'],support,
                    sample_sink=lambda a,b,v,x,w:batch.append((v,x,w)))
                if len(batch)>1:raise RuntimeError('Angular sampler exceeded its bounded callback contract')
                for vox,points,weight in batch:
                    weight=weight/divisor
                    yield a,b,vox,points,weight


def events(s,i):
    from miphys_directional_response_cache_v146 import session
    with session(s,i):yield from uncached_events(s,i)

def uncached_events(s,i):
    """Yield one measured destination pair with a bounded vector of vertices."""
    from miphys_directional_detector_v111 import admitted
    c=s['scanner'];n=len(c['ids']);centres=s['entrance']['centers'];table=s['table']
    def entry(detector,endpoint):
        normal=c['boreNormals'][c['blocks'][detector]];delta=endpoint-centres[detector]
        return [delta@[-normal[1],normal[0],0.],delta[2]]
    for j in admitted(c,s['cfg'],i):
        j=int(j)
        for (_,q),support in zip(s['angular'],s['supports']):
            for a,b,vox,points,weight in samples(s,i,j,q,support):
                ea,eb=entry(i,a),entry(j,b)
                for begin in range(0,len(vox),256):
                    sl=slice(begin,begin+256);active=weight[sl]>0
                    if not active.any():continue
                    p=points[sl][active];v=vox[sl][active];w=weight[sl][active]
                    if not np.isfinite(w).all() or np.any(w>1+1e-10):raise ValueError('Invalid regenerated angular coefficient')
                    s['_angularSamples']=s.get('_angularSamples',0)+len(v)
                    da=a-p;db=b-p;ra=np.linalg.norm(da,axis=1);rb=np.linalg.norm(db,axis=1)
                    left=table.columns(i,da/ra[:,None],ea) if s['use'] else {i:np.ones(len(p))}
                    right=table.columns(j,db/rb[:,None],eb) if s['use'] else {j:np.ones(len(p))}
                    if s.get('endpointV289'):
                        w=w*s['endpointV289'](i,da/ra[:,None])*s['endpointV289'](j,db/rb[:,None])
                    delay=(ra-rb)/.299792458 if s['timing'] else None
                    for li,lp in left.items():
                        if s['channelWeights'] is not None:lp=lp*s['channelWeights'][li]
                        for ri,rp0 in right.items():
                            if c['blocks'][li]==c['blocks'][ri]:continue
                            rp=rp0 if s['channelWeights'] is None else rp0*s['channelWeights'][ri]
                            keep=(lp>0)&(rp>0)
                            if not keep.any():continue
                            probability=lp[keep]*rp[keep]
                            if not np.isfinite(probability).all() or np.any(probability<0):raise ValueError('Invalid angular endpoint probability')
                            key=min(li,ri)*n+max(li,ri)
                            yield key,li>ri,v[keep],w[keep],probability,None if delay is None else delay[keep],a,b,p[keep]


def build_chunk(s,task):
    from miphys_directional_compact_v142 import PAIR_LIMIT,ANGULAR_FORMAT
    from miphys_directional_storage_v140 import reserve
    number,start,end=task;n=len(s['scanner']['ids'])
    folder=Path(s['folder'])/('part-%06d'%number);folder.mkdir(exist_ok=True)
    path=folder/'pairs.bin';receipt=folder/'complete.json'
    from miphys_directional_response_cache_v146 import progress_values
    def progress(number,**values):s.get('_progress',lambda *a,**k:None)(number,**values,**progress_values(s))
    if receipt.exists():
        saved=json.loads(receipt.read_text());info=saved['file']
        if saved.get('partition')!=list(task) or saved.get('identity')!=s['identity']:raise ValueError('Angular index identity mismatch')
        if not path.exists() or path.stat().st_size!=info['bytes'] or digest(path)!=info['sha256']:raise ValueError('Angular index checksum mismatch')
        s['_responseMetrics']=dict(saved.get('responseMetrics',{}))
        reserve(s,info['bytes']);progress(number,rays=saved['rays'],bytes=info['bytes'],detectors=end-start,reused=1)
        return saved
    chunks=[];s['_angularSamples']=0;last=0.
    with path.open('wb') as stream:
        for i in range(start,end):
            keys=set();first=ordinal=0
            def finish():
                nonlocal first,keys
                if not keys:first=ordinal;return
                values=np.array(sorted(keys),dtype='<u8');delta=np.diff(values,prepend=np.uint64(0)).astype('<u8')
                packed=zlib.compress(delta.view('u1').reshape(-1,8).T.copy().tobytes(),9);reserve(s,len(packed))
                offset=stream.tell();stream.write(packed)
                spec=dict(format=ANGULAR_FORMAT,offset=0,bytes=0,pairOffset=offset,pairBytes=len(packed),
                    pairCount=len(values),pairSha256=hashlib.sha256(values.tobytes()).hexdigest(),detectors=n,
                    incident=i,eventStart=first,eventStop=ordinal,rays=0,events=ordinal-first,
                    anchorFaces=np.unique(s['scanner']['blocks'][(values//n).astype(np.int64)]).astype(int).tolist())
                chunks.append(dict(folder=folder.name,pairs=len(values),entries=0,factorized=spec,files={}))
                keys=set();first=ordinal
            for event in events(s,i):
                ordinal+=1;keys.add(event[0])
                if len(keys)>=PAIR_LIMIT:finish()
                if time.monotonic()-last>=2:
                    progress(number,rays=s['_angularSamples'],bytes=stream.tell(),detectors=i-start);last=time.monotonic()
            finish();progress(number,rays=s['_angularSamples'],bytes=stream.tell(),detectors=i+1-start)
        stream.flush();os.fsync(stream.fileno())
    info=dict(bytes=path.stat().st_size,sha256=digest(path))
    for ch in chunks:ch['files']={'pairs.bin':info}
    result=dict(partition=list(task),identity=s['identity'],chunks=chunks,rays=s['_angularSamples'],
        progressUnit='angular quadrature samples',storedBytes=info['bytes'],file=info,storage=ANGULAR_FORMAT,responseMetrics=s.get('_responseMetrics',{}))
    atomic(receipt,result)
    progress(number,rays=result['rays'],bytes=info['bytes'],detectors=end-start)
    return result


def records(op,chunk,s):
    from miphys_directional_compact_v142 import pair_keys
    spec=chunk['factorized'];keys=pair_keys(op.root,chunk);selected=chunk.get('_selectedRows');plane=op.nx*op.ny
    if not 0<=spec['eventStart']<spec['eventStop']:raise ValueError('Invalid angular event interval')
    if selected is not None and not len(selected):return
    for ordinal,event in enumerate(events(s,spec['incident'])):
        if ordinal>=spec['eventStop']:break
        if ordinal<spec['eventStart']:continue
        key,reverse,v,w,probability,delay,a,b,points=event
        row=int(np.searchsorted(keys,key))
        if row>=len(keys) or keys[row]!=key:raise ValueError('Angular measured pair missing from compact index')
        if selected is not None:
            r=int(np.searchsorted(selected,row))
            if r>=len(selected) or selected[r]!=row:continue
            row=r
        z=v//plane;keep=(z>=op.start)&(z<op.stop)
        if not keep.any():continue
        v=v[keep];z=z[keep];w=w[keep];p=points[keep];probability=probability[keep]
        if 'transmission' in s:
            transmission=s['transmission'](np.broadcast_to(a,p.shape),p)*s['transmission'](p,np.broadcast_to(b,p.shape))
            if not np.isfinite(transmission).all() or np.any(transmission<0) or np.any(transmission>1):raise ValueError('Invalid angular photon-leg attenuation')
            w=w*transmission
        col=((z-op.start)//op.factor)*plane+v%plane
        # Group samples for this measured pair; H and H.T use these same values.
        yield np.array([row]),np.ones(1),np.array([reverse]),col.astype(np.int64),w*op.coefficient_scale*probability,None if delay is None else delay[keep]
