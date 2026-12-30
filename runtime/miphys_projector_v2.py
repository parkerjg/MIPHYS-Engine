"""Geometry-only v2: merged FP64 CSR and shared entrance-face angular quadrature.
No per-ray voxel arrays, response distributions, lengths, or subset copies.
The two endpoint directions remain correlated through the 4x4 sample ordering.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

CONTRACT='miphys-merged-angular-projector-v2'
ANGULAR='miphys-angular-distribution-v2'
FILES={'pairs.bin','indptr.bin','voxel.bin','geometric_probability.bin','preview.npz'}

def is_v2(cfg):return cfg.get('projectorVersion')==2

def endpoint_nodes(centers,normals,size):
    centers=np.asarray(centers,dtype=np.float64);normals=np.asarray(normals,dtype=np.float64)
    offsets=np.array([(t,z) for t in (-1,1) for z in (-1,1)],dtype=np.float64)*np.asarray(size[:2])/(2*np.sqrt(3))
    tangent=np.column_stack((-normals[:,1],normals[:,0],np.zeros(len(normals))))
    face=centers-normals*size[2]/2
    return face[:,None,:]+tangent[:,None,:]*offsets[None,:,0,None]+np.array([0.,0.,1.])*offsets[None,:,1,None]

def angular_samples(nodes,normals,pairs):
    """Return paired GLOBAL incoming photon directions and area weights.
    Shape (pairs,16,3); A-major/B-minor ordering. A receives -d, B receives d.
    This evaluates coordinates only, never Siddon ray tracing. All 16 samples
    retain 1/16 weight, including samples that miss a selected image volume.
    """
    pairs=np.asarray(pairs,dtype=np.int64).reshape(-1,2)
    a=np.repeat(nodes[pairs[:,0]],4,axis=1);b=np.tile(nodes[pairs[:,1]],(1,4,1))
    delta=b-a;d=delta/np.linalg.norm(delta,axis=2)[...,None]
    return -d,d,np.full((len(pairs),16),1/16,dtype='<f8')

def local_directions(d,normals):
    """Components (tangential, axial, depth), with depth outward into crystal."""
    tangent=np.stack((-normals[...,1],normals[...,0],np.zeros(normals.shape[:-1])),axis=-1)
    return np.stack((np.sum(d*tangent,axis=-1),d[...,2],np.sum(d*normals,axis=-1)),axis=-1)

def v2_response():
    return dict(contract='miphys-merged-geometric-probability-v2',file='geometric_probability.bin',dtype='float64-le',
        input='annihilations per voxel',units='dimensionless',raysPerPair=16,normalizedRayWeight=0.0625,
        samplingSurface='entrance',quadrature='2x2 Gauss-Legendre nodes per entrance face; 4x4 paired samples',
        formula='sum_r(length_mm_r * area1 * area2 * cos1_r * cos2_r / (32*pi*distance_r^2*voxel_volume))',
        storedSubrayVoxelData=False,detectorEfficiencyIncluded=False,attenuationIncluded=False,
        responseStage='after projection',unorderedPairs=True)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def save_json(path,value):
    path=Path(path);tmp=Path(str(path)+'.tmp')
    with tmp.open('w') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def reference_row(c,cfg,i,j):
    """Independent scalar plane-intersection reference, used for build spot checks.
    Does not call the vectorized production clip/chords/merge implementations.
    """
    normal=c['boreNormals'][c['blocks']];nodes=endpoint_nodes(c['centers'][[i,j]],normal[[i,j]],c['crystalSizeMm'])
    grid=np.asarray(cfg['grid']);low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2
    high=low+cfg['fovMm'];spacing=(high-low)/grid;volume=np.prod(spacing);area=np.prod(c['crystalSizeMm'][:2]);result={}
    for a in nodes[0]:
        for b in nodes[1]:
            delta=b-a;distance=np.linalg.norm(delta);d=delta/distance;lo=0.;hi=1.
            for k in range(3):
                if delta[k]==0:
                    if not low[k]<=a[k]<high[k]:hi=-1
                else:
                    edges=sorted(((low[k]-a[k])/delta[k],(high[k]-a[k])/delta[k]));lo=max(lo,edges[0]);hi=min(hi,edges[1])
            for n in c['boreNormals']:
                den=float(delta@n);bound=float(c['boreRadius']-a@n)
                if den>0:hi=min(hi,bound/den)
                elif den<0:lo=max(lo,bound/den)
                elif bound<0:hi=-1
            if hi<=lo:continue
            cuts=[lo,hi]
            for k in range(3):
                if delta[k]!=0:
                    cuts.extend(t for t in (np.linspace(low[k],high[k],int(grid[k])+1)[1:-1]-a[k])/delta[k] if lo<t<hi)
            cuts=sorted(set(cuts));scale=area*area*max(0.,-d@normal[i])*max(0.,d@normal[j])/(32*np.pi*distance**2*volume)
            for left,right in zip(cuts,cuts[1:]):
                xyz=np.clip(np.floor((a+(left+right)*.5*delta-low)/spacing).astype(int),0,grid-1)
                v=int(xyz[0]+grid[0]*(xyz[1]+grid[1]*xyz[2]));result[v]=result.get(v,0.)+(right-left)*distance*scale
    return result

def validate_chunk_v2(root,meta,c,cfg,hashes=False):
    root=Path(root);p=meta['pairs'];n=meta['entries']
    if set(meta['files'])!=FILES or {x.name for x in root.glob('*.bin')}!=FILES-{'preview.npz'}:raise ValueError('Unexpected v2 payload: per-ray/length data prohibited')
    arrays={}
    for name,dt,count in [('pairs.bin','<u4',p*2),('indptr.bin','<u8',p+1),('voxel.bin','<u4',n),('geometric_probability.bin','<f8',n)]:
        f=root/name
        if f.stat().st_size!=count*np.dtype(dt).itemsize:raise ValueError('V2 payload dimensions differ: '+name)
        if hashes and digest(f)!=meta['files'][name]['sha256']:raise ValueError('V2 checksum mismatch: '+name)
        arrays[name]=np.memmap(f,dtype=dt,mode='r') if count else np.empty(0,dtype=dt)
    ptr=arrays['indptr.bin'];vox=arrays['voxel.bin'];prob=arrays['geometric_probability.bin'];pairs=arrays['pairs.bin'].reshape(-1,2)
    if ptr[0]!=0 or ptr[-1]!=n or np.any(ptr[1:]<=ptr[:-1]):raise ValueError('V2 CSR has invalid or empty rows')
    if p and (np.any(pairs[:,0]<meta['start']) or np.any(pairs[:,0]>=meta['end']) or np.any(pairs[:,0]>=pairs[:,1]) or np.any(pairs>=len(c['centers']))):raise ValueError('V2 pair bounds invalid')
    packed=pairs[:,0].astype(np.uint64)*len(c['centers'])+pairs[:,1]
    if np.any(packed[1:]<=packed[:-1]):raise ValueError('V2 duplicate/unordered pairs')
    # Bounded blocks; mask row starts so descending IDs across rows are legal.
    for off in range(0,n,262144):
        stop=min(n,off+262144);v=vox[off:stop];w=prob[off:stop]
        if np.any(v>=np.prod(cfg['grid'])) or not np.isfinite(w).all() or np.any(w<0) or np.any(w>1):raise ValueError('Invalid v2 indices/FP64 probabilities')
        begin=max(1,off);ids=np.arange(begin,stop,dtype=np.uint64)
        invalid=vox[begin:stop]<=vox[begin-1:stop-1]
        starts=ptr[np.searchsorted(ptr,begin):np.searchsorted(ptr,stop)]
        invalid[np.searchsorted(ids,starts)]=False
        if invalid.any():raise ValueError('V2 row contains duplicate or unordered voxel IDs')
    maxerr=0.
    if p:
        i,j=map(int,pairs[0]);expected=reference_row(c,cfg,i,j);start,stop=map(int,ptr[:2]);actual=dict(zip(map(int,vox[start:stop]),map(float,prob[start:stop])))
        for v in set(expected)|set(actual):
            x=expected.get(v,0.);y=actual.get(v,0.);maxerr=max(maxerr,abs(x-y))
            if not np.isclose(x,y,rtol=2e-12,atol=2e-15):raise ValueError('Independent 16-ray reference mismatch')
    planning_stride=16384
    planning_offsets=ptr[planning_stride:p:planning_stride].tolist()
    previous=meta.get('step1Verification',{})
    if 'planningEntryOffsets' in previous and (previous.get('planningEntryStride')!=planning_stride or previous['planningEntryOffsets']!=planning_offsets):
        raise ValueError('Saved planning entry counts differ from the geometry row pointers')
    return dict(contract='miphys-step1-chunk-v2',passed=True,rows=p,entries=n,uniqueVoxelsPerRow=True,coefficientDtype='float64-le',
        planningEntryStride=planning_stride,planningEntryOffsets=planning_offsets,
        storedSubrayVoxelData=False,referencePairsChecked=int(p>0),referenceMaxAbsoluteError=maxerr)

def finish_v2(out,c,cfg,manifest,workers=1,node_count=1):
    """Publish angular payload and report only after all chunk validations pass."""
    out=Path(out);parts=manifest['chunks'];normal=np.asarray(c['boreNormals'][c['blocks']],dtype='<f8')
    nodes=endpoint_nodes(c['centers'],normal,c['crystalSizeMm']).astype('<f8')
    payload=out/'angular-distribution-v2.npz';tmp=out/'angular-distribution-v2.tmp'
    with tmp.open('wb') as f:
        np.savez(f,nodes_mm=nodes,outward_normals=normal,quadrature_weights=np.full(16,1/16,dtype='<f8'))
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,payload)
    # Validate serialization, weights, and angular unit/sign convention.
    with np.load(payload,allow_pickle=False) as z:
        if not np.array_equal(z['nodes_mm'],nodes) or not np.array_equal(z['quadrature_weights'],np.full(16,1/16)):raise ValueError('Angular payload did not round-trip')
    sampled=[]
    for ch in parts:
        check=ch.get('step1Verification',{})
        if check.get('passed') is not True or check.get('contract')!='miphys-step1-chunk-v2' or check.get('rows')!=ch['pairs'] or check.get('entries')!=ch['entries']:raise ValueError('Missing v2 chunk verification')
        if ch['pairs']:
            with (out/ch['folder']/'pairs.bin').open('rb') as f:pair=np.fromfile(f,dtype='<u4',count=2).reshape(1,2)
            da,db,w=angular_samples(nodes,normal,pair)
            if not np.allclose(np.linalg.norm(da,axis=2),1,rtol=0,atol=1e-14) or not np.array_equal(da,-db) or not np.all(w.sum(axis=1)==1):raise ValueError('Angular distribution validation failed')
            if len(sampled)<3:
                ia,ib=map(int,pair[0]);sampled.append(dict(pair=[ia,ib],incomingA=da[0].tolist(),incomingB=db[0].tolist(),
                    localA=local_directions(da[0],np.broadcast_to(normal[ia],(16,3))).tolist(),localB=local_directions(db[0],np.broadcast_to(normal[ib],(16,3))).tolist(),weights=w[0].tolist()))
    desc=dict(contract=ANGULAR,file=payload.name,sha256=digest(payload),bytes=payload.stat().st_size,dtype='float64-le',
        crystalSizeMm=list(c['crystalSizeMm']),detectorCount=len(nodes),nodesPerDetector=4,samplesPerPair=16,samplingSurface='entrance',sampleOrder='A-major B-minor',
        directionConvention='incoming photon: A=-(B-A)/distance; B=+(B-A)/distance',
        localAxes=['tangential (-ny,nx,0)','axial (0,0,1)','depth outward normal'],
        weights='normalized area quadrature, 1/16 each; retain misses; no detection-loss renormalization',
        representation='shared endpoint coordinates; paired directions evaluated without ray tracing',storedSubrayVoxelData=False)
    manifest['angularDistribution']=desc
    payload_bytes=sum(ch['files'][k]['bytes'] for ch in parts for k in FILES-{'preview.npz'})
    report=dict(contract='miphys-step1-verification-v2',passed=True,complete=manifest['status']=='complete',cacheKey=manifest['key'],
        pairs=manifest['pairs'],entries=manifest['entries'],chunks=len(parts),coefficientDtype='float64-le',samplingSurface='entrance',
        uniqueVoxelsPerRow=True,storedSubrayVoxelData=False,storedLengthData=False,storedSubsetCopies=False,responseIncluded=False,
        referencePairsChecked=sum(ch['step1Verification']['referencePairsChecked'] for ch in parts),
        referenceMaxAbsoluteError=max((ch['step1Verification']['referenceMaxAbsoluteError'] for ch in parts),default=0.),
        geometryPayloadBytes=payload_bytes,angularPayloadBytes=desc['bytes'],
        fpBpArrayBytes=12*manifest['entries']+8*(manifest['pairs']+len(parts)),
        ramScope='FP/BP CSR arrays only; excludes images, response, workers and runtime overhead',
        angularDistribution=desc,angularExamples=sampled,
        verification='All rows checked for unique voxel IDs and valid FP64 coefficients; first nonempty pair in each chunk compared with independent scalar 16-ray reference. Build payloads SHA256 inventoried.',
        performance='Full-scanner forward/back timing is not measured in step 1.')
    if cfg.get('savedAttenuationVersion')==309:
        from miphys_attenuation_geometry_v309 import build
        build(out,c,cfg,manifest,workers,node_count)
        report['attenuationGeometryV309']=manifest['attenuationGeometryV309']
    save_json(out/'step1-verification.json',report)
    manifest['step1Verification']={k:v for k,v in report.items() if k not in ('angularExamples','angularDistribution')}
    manifest['step1Verification'].update(file='step1-verification.json',sha256=digest(out/'step1-verification.json'))
    print('STEP 1 '+('PASS' if report['complete'] else 'PARTIAL')+': merged FP64 rows; no subray voxel data; angular distribution verified; '+str(payload_bytes)+' geometry bytes; '+str(desc['bytes'])+' angular bytes',flush=True)


def verify_projector(out,scene):
    """Full read-only recheck; explicitly requested because it reads all bytes."""
    from miphys_siddon_part1 import scanner
    out=Path(out).resolve();m=json.loads((out/'manifest.json').read_text());c=scanner(scene)
    if m.get('contract')!=CONTRACT or m.get('status')!='complete':raise ValueError('A complete v2 projector is required')
    cfg=m['configuration'];identity=json.loads((out/'identity.json').read_text())
    scanner_only={k:(x.tolist() if isinstance(x,np.ndarray) else x) for k,x in c.items()}
    expected=hashlib.sha256(json.dumps(scanner_only,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if identity.get('scannerSha256')!=expected or identity.get('key')!=m['key'] or identity.get('configuration')!=cfg:raise ValueError('Scene/configuration does not match the built projector')
    end=pairs=entries=0
    for ch in m['chunks']:
        if ch['start']!=end or ch['end']<=end or ch['folder']!=f"chunks/{ch['start']:06d}-{ch['end']:06d}":raise ValueError('Invalid chunk coverage')
        path=out/ch['folder'];validate_chunk_v2(path,ch,c,cfg,hashes=True)
        if (path/'reconstruction-layout-v62').exists():raise ValueError('Unexpected subset geometry copy')
        end=ch['end'];pairs+=ch['pairs'];entries+=ch['entries']
    if end!=len(c['centers'])-1 or pairs!=m['pairs'] or entries!=m['entries']:raise ValueError('Incomplete coverage/totals')
    desc=m['angularDistribution'];report=m['step1Verification']
    if desc.get('file')!='angular-distribution-v2.npz' or report.get('file')!='step1-verification.json':raise ValueError('Invalid v2 payload paths')
    for item in (desc,report):
        if digest(out/item['file'])!=item['sha256']:raise ValueError('V2 payload checksum mismatch')
    with np.load(out/desc['file'],allow_pickle=False) as z:
        normals=c['boreNormals'][c['blocks']]
        np.testing.assert_array_equal(z['nodes_mm'],endpoint_nodes(c['centers'],normals,c['crystalSizeMm']))
        np.testing.assert_array_equal(z['outward_normals'],normals)
        np.testing.assert_array_equal(z['quadrature_weights'],np.full(16,1/16))
    saved=json.loads((out/report['file']).read_text())
    if not saved.get('passed') or not saved.get('complete') or saved.get('cacheKey')!=m['key']:raise ValueError('Invalid verification report')
    return dict(passed=True,pairs=pairs,entries=entries,chunks=len(m['chunks']),verification='Full payload SHA256 and structure rechecked; independent reference spot checks and angular table rechecked',buildReport=saved)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Read-only full verification of a completed v2 projector')
    p.add_argument('weights',type=Path);p.add_argument('--scene',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(verify_projector(args.weights,args.scene),indent=2,allow_nan=False))
