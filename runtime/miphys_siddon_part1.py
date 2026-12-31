#!/usr/bin/env python3
"""PART 1: pair-driven, exact ray/voxel chord lengths. Python + NumPy only.

Install: python -m pip install numpy matplotlib
Example:
 python miphys_siddon_part1.py --scene experiment.miphys.json \
   --matrix 256 256 --transverse-fov-mm 300 300 --native-slice-mm 0.8 --workers 2 --out projector256_native08

Choose center-ray (legacy) or finite-face-gauss2 (16 quadrature subrays).
Finite mode samples 2x2 interior Gauss nodes per crystal cross-section at
crystal-center depth, merges voxel contributions and divides by 16 including
misses. Both modes save EVERY positive intersection without pruning.
Lengths define L. A separate geometric_probability.bin stores dimensionless
geometric acceptance coefficients with the same normalized quadrature. No detector efficiency,
attenuation, isotope yield or exposure is included in that sidecar. It is not a
complete physical-count system matrix; finite mode does not integrate DOI.
Forward: line_integral[p] = sum_v length_mm[p,v] * image[v].
Use miphys_cached_projector.py for forward/backprojection and geometry-only MLEM.
Native caches default to the entire active scanner axial extent, rounded outward
to whole native planes, centered at z=0. --axial-bounds-mm selects an aligned
subvolume. Patient slice count is not a build input.

The PNG is a FORWARD projection of a voxelized test cylinder, not a reconstruction
or a sensitivity image. Display binning does not modify saved pair coefficients.

Coordinates: scanner mm, x/y/z increasing; image shape (NZ,NY,NX), x fastest.
Physical-crystal regular rings/opposed heads from MIPHYS export or Compute config.
Pure Python scanner parser is checked against the website Vision 600 coordinates.

Output manifest.json requires status='complete' for a full matrix. --limit-chunks
creates an explicitly PARTIAL benchmark that can later resume without this flag.
Chunk files: pairs.bin uint32[N,2]; indptr.bin uint64[N+1];
             voxel.bin uint32[nnz]; length_mm.bin float64[nnz].
Indices and bytes are little-endian. Chunks enumerate unique unordered pairs.
Small positive lengths are retained; zero-volume boundary contacts are omitted.
Exactness refers to a piecewise-constant voxel image and each straight sampled ray,
up to floating-point roundoff, NOT to the finite-crystal physical response.

Changing geometry/grid/acceptance/code needs a new output folder. Worker count
and batch size can change on resume. Ctrl+C retains completed chunks.
The full matrix may be large: 20 bytes/nonzero plus 16 bytes/pair and metadata.
The optional v309 attenuation geometry encoder requires a C++17 compiler.
"""
import argparse
import concurrent.futures as futures
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def atomic(path,obj):
    tmp=Path(str(path)+'.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def scanner(path):
    doc=path if isinstance(path,dict) else json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if 'inputs' in doc and 'config' in doc['inputs']:
        c=doc['inputs']['config'];opt=doc.get('options',{})
    elif isinstance(doc.get('scanner',{}).get('geometry'),dict):
        g=doc['scanner']['geometry'];co=doc.get('acquisition',{}).get('coincidence',{})
        c=dict(geometry={'ring':'ring','opposed_heads':'heads'}.get(g.get('type')),
               faceToFaceCm=g.get('faceToFaceCm'),depthCm=g.get('detectorDepthCm'),
               axialLengthCm=g.get('axialLengthCm'),ringBlocks=g.get('ring',{}).get('blocks'),
               headWidthCm=g.get('opposedHeads',{}).get('headWidthCm'),
               segmentation=g.get('segmentation'),coincidence=co);opt={}
    else:c=doc.get('config',doc.get('scannerConfig',doc));opt=doc.get('options',{})
    if c.get('geometry') not in ('ring','heads'):raise ValueError('Only ring/opposed-head scanner geometry supported')
    s=c.get('segmentation',{})
    if s.get('mode')!='physical-crystals':raise ValueError('physical-crystals segmentation required')
    def num(d,k,default=None):
        v=d.get(k,default)
        if not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError(f'Invalid/missing {k}')
        return float(v)
    def count(k):
        v=num(s,k)
        if v<1 or v!=int(v):raise ValueError(f'Invalid {k}')
        return int(v)
    size_t=num(s,'crystalSizeTangentialMm');size_z=num(s,'crystalSizeAxialMm')
    cg=num(s,'crystalGapMm',0);mg=num(s,'miniBlockGapMm',0);bg=num(s,'axialBlockGapMm',0)
    if min(size_t,size_z)<=0 or min(cg,mg,bg)<0:raise ValueError('Invalid crystal sizes/gaps')
    def axis(groups,minis,cells,size,group_gap):
        positions=[];cursor=0.
        for g in range(groups):
            for m in range(minis):
                for k in range(cells):
                    positions.append(cursor+size/2);cursor+=size
                    if k<cells-1:cursor+=cg
                    elif m<minis-1:cursor+=mg
                    elif g<groups-1:cursor+=group_gap
        return np.asarray(positions)-cursor/2,cursor
    ts,width=axis(1,count('miniBlocksTangential'),count('crystalsPerMiniTangential'),size_t,0)
    zs,height=axis(count('axialBlockRings'),count('miniBlocksAxial'),count('crystalsPerMiniAxial'),size_z,bg)
    n=2 if c['geometry']=='heads' else num(c,'ringBlocks')
    if n!=int(n) or (c['geometry']=='ring' and n<8):raise ValueError('Invalid block count')
    n=int(n);gap=num(c,'faceToFaceCm')*10;depth=num(c,'depthCm')*10
    if min(gap,depth)<=0:raise ValueError('Invalid scanner dimensions')
    if c['geometry']=='heads' and (width>num(c,'headWidthCm')*10+1e-9 or height>num(c,'axialLengthCm')*10+1e-9):
        raise ValueError('Crystals exceed head envelope')
    centers=[];ids=[];blocks=[];rings=[];normals=[]
    for b in range(n):
        angle=b*2*np.pi/n;er=np.array([np.cos(angle),np.sin(angle),0.]);er[np.abs(er)<1e-15]=0
        et=np.array([-er[1],er[0],0.]);normals.append(er)
        name=('A' if b==0 else 'B') if c['geometry']=='heads' else f'{b+1:02d}'
        for t,u in enumerate(ts):
            for z,w in enumerate(zs):
                centers.append(er*(gap/2+depth/2)+et*u+[0,0,w]);ids.append(f'{name}:{t+1}:{z+1}')
                blocks.append(b);rings.append(z)
    co=c.get('coincidence',{})
    raw=opt.get('acceptance') or co.get('acceptance') or {}
    rule=dict(mode=raw.get('mode','pair-angle'),maxAngleDeg=raw.get('maxAngleDeg',opt.get('maxObliquityDeg',co.get('maxObliquityDeg',90))),
              maxRingDifference=raw.get('maxRingDifference'),excludedPairs=raw.get('excludedPairs',[]))
    if rule['mode'] not in ('pair-angle','ring-difference','angle-and-ring'):raise ValueError('Unknown acceptance mode')
    if not isinstance(rule['maxAngleDeg'],(int,float)) or not 0<=rule['maxAngleDeg']<=90:raise ValueError('Invalid acceptance angle')
    if rule['mode']!='pair-angle' and (not isinstance(rule['maxRingDifference'],int) or rule['maxRingDifference']<0):raise ValueError('Invalid ring difference')
    lut={v:k for k,v in enumerate(ids)};excluded=[]
    for pair in rule['excludedPairs']:
        if not isinstance(pair,list) or len(pair)!=2 or any(v not in lut for v in pair):raise ValueError('Invalid excluded pair')
        excluded.append(sorted([lut[v] for v in pair]))
    return dict(centers=np.asarray(centers),ids=ids,blocks=np.asarray(blocks),rings=np.asarray(rings),
                boreNormals=np.asarray(normals),boreRadius=gap/2,rule=rule,excluded=excluded,
                crystalSizeMm=[size_t,size_z,depth],axialExtentMm=height)


def clip_rays(a,b,low,high,normals,radius):
    """Clip segment parameters to the image box and convex scanner bore."""
    d=b-a;enter=np.zeros(len(a));leave=np.ones(len(a));ok=np.ones(len(a),bool)
    for k in range(3):
        moving=d[:,k]!=0
        ok &= moving | ((a[:,k]>=low[k]) & (a[:,k]<high[k]))
        t0=np.zeros(len(a));t1=np.zeros(len(a))
        np.divide(low[k]-a[:,k],d[:,k],out=t0,where=moving)
        np.divide(high[k]-a[:,k],d[:,k],out=t1,where=moving)
        enter=np.maximum(enter,np.where(moving,np.minimum(t0,t1),-np.inf))
        leave=np.minimum(leave,np.where(moving,np.maximum(t0,t1),np.inf))
    for n in normals:
        den=d[:,0]*n[0]+d[:,1]*n[1];dist=radius-a[:,0]*n[0]-a[:,1]*n[1]
        t=np.zeros(len(a));np.divide(dist,den,out=t,where=den!=0)
        enter=np.maximum(enter,np.where(den<0,t,-np.inf))
        leave=np.minimum(leave,np.where(den>0,t,np.inf))
        ok &= (den!=0)|(dist>=0)
    return enter,leave,ok & (leave>enter)


def chords(a,b,grid,low,high,enter,leave,return_midpoint=False):
    """Vectorized Siddon: sort grid-plane crossing parameters for each ray.
    Returns ray indices, flattened voxel indices, actual lengths in mm.
    """
    d=b-a;spacing=(high-low)/grid
    cuts=[enter[:,None],leave[:,None]]
    for k in range(3):
        edges=np.linspace(low[k],high[k],int(grid[k])+1)[1:-1]
        t=np.full((len(a),len(edges)),np.inf)
        np.divide(edges[None,:]-a[:,k,None],d[:,k,None],out=t,where=d[:,k,None]!=0)
        t[(t<=enter[:,None])|(t>=leave[:,None])]=np.inf;cuts.append(t)
    t=np.sort(np.concatenate(cuts,axis=1),axis=1)
    left,right=t[:,:-1],t[:,1:]
    valid=np.isfinite(right)&(right>left)&(left>=enter[:,None])&(right<=leave[:,None])
    row,col=np.nonzero(valid)
    mid=(left[row,col]+right[row,col])/2
    ijk=np.floor((a[row]+mid[:,None]*d[row]-low)/spacing).astype(np.int64)
    # Only roundoff at exact faces can require clipping; geometric clipping above
    # establishes that these midpoints lie inside the grid.
    ijk=np.minimum(np.maximum(ijk,0),grid-1)
    ids=ijk[:,0]+grid[0]*(ijk[:,1]+grid[1]*ijk[:,2])
    lengths=(right[row,col]-left[row,col])*np.linalg.norm(d[row],axis=1)
    result=row,ids.astype('<u4'),lengths.astype('<f8')
    return (*result,mid) if return_midpoint else result


STATE=None
def init_worker(state):
    global STATE
    STATE=state


def is_v2(cfg):return cfg.get('projectorVersion')==2

# V1 consumers can stage the original runtime set without importing v2 helpers.
def endpoint_nodes(*args):
    from miphys_projector_v2 import endpoint_nodes as impl
    return impl(*args)
def finish_v2(*args):
    from miphys_projector_v2 import finish_v2 as impl
    return impl(*args)
def validate_chunk_v2(*args):
    from miphys_projector_v2 import validate_chunk_v2 as impl
    return impl(*args)
def v2_response():
    from miphys_projector_v2 import v2_response as impl
    return impl()

DETECTOR_GEOMETRIES=('center-ray','finite-face-gauss2')


def detector_geometry(value='center-ray'):
    if value not in DETECTOR_GEOMETRIES:raise ValueError('Unsupported detector geometry')
    return value


def geometric_response_metadata(model='center-ray',endpoint_psf=None):
    if endpoint_psf is not None:
        if model!='finite-face-gauss2':raise ValueError('Endpoint PSF requires finite-face geometry')
        from miphys_endpoint_psf_v92 import metadata
        return metadata(endpoint_psf)
    detector_geometry(model)
    if model=='finite-face-gauss2':
        return dict(contract='miphys-finite-face-geometric-probability-v1',file='geometric_probability.bin',
                    dtype='float64-le',units='dimensionless',input='annihilations per voxel',
                    formula='sum_r(length_mm_r * area1_mm2 * area2_mm2 * cos1_r * cos2_r / (32*pi*separation_mm_r^2*voxel_volume_mm3))',
                    quadrature='tensor Gauss-Legendre 2x2 per crystal cross-section at crystal-center depth',
                    raysPerPair=16,normalizedRayWeight=0.0625,pairAcceptance='crystal-center angle and ring rules',
                    lengthMeaning='mean subray intersection length; misses contribute zero',
                    unorderedPairs=True,detectorEfficiencyIncluded=False,attenuationIncluded=False,positronYieldIncluded=False,
                    limitations=['16-ray quadrature; convergence depends on voxel size and geometry',
                                'Fixed crystal-center depth; no depth-of-interaction integration',
                                'No range, acollinearity, scatter, randoms, energy/timing acceptance or dead time'])
    return dict(contract='miphys-center-ray-geometric-probability-v1',file='geometric_probability.bin',
                dtype='float64-le',units='dimensionless',input='annihilations per voxel',
                formula='length_mm * area1_mm2 * area2_mm2 * cos1 * cos2 / (2*pi*separation_mm^2*voxel_volume_mm3)',
                quadrature='one midpoint sample per crystal cross-section at crystal-center depth',
                raysPerPair=1,unorderedPairs=True,detectorEfficiencyIncluded=False,
                attenuationIncluded=False,positronYieldIncluded=False,
                limitations=['Center-ray quadrature; not finite-face integration',
                             'No range, acollinearity, scatter, randoms, energy/timing acceptance or dead time',
                             'Geometry probability approximation requires spatial/quadrature convergence validation'])


def center_ray_probability_per_mm(a,b,normal_a,normal_b,area1,area2,voxel_volume):
    """Midpoint quadrature of isotropic unordered-pair phase space.
    dV dOmega = cos1*cos2 / D^2 * dA1*dA2*ds. Division by
    2*pi accounts for unlabeled opposite photons, by V for uniform voxel activity.
    The reference surfaces are crystal-center cross-sections, not entry faces.
    """
    delta=np.asarray(b)-np.asarray(a);distance2=np.sum(delta*delta,axis=-1)
    if np.any(distance2<=0) or min(area1,area2,voxel_volume)<=0:raise ValueError('Invalid geometric response dimensions')
    direction=delta/np.sqrt(distance2)[...,None]
    cosine1=np.maximum(0,-np.sum(direction*np.asarray(normal_a),axis=-1))
    cosine2=np.maximum(0,np.sum(direction*np.asarray(normal_b),axis=-1))
    return area1*area2*cosine1*cosine2/(2*np.pi*distance2*voxel_volume)


def pair_coefficients(c,cfg,i,js,attenuators=None):
    """One CSR row per pair. Integrate first, then merge equal voxel IDs.

    Admission is defined by detector centers outside this function. Clipping is
    done on EVERY subray: a centerline miss must not discard a footprint hit.
    Temporary arrays are bounded by the caller's pair batch, never the scanner.
    """
    model=detector_geometry(cfg.get('detectorGeometry','center-ray'))
    grid=np.asarray(cfg['grid']);low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2
    high=low+cfg['fovMm'];centers=c['centers'];js=np.asarray(js,dtype=np.int64)
    a=np.broadcast_to(centers[i],(len(js),3));b=centers[js]
    na=np.broadcast_to(c['boreNormals'][c['blocks'][i]],a.shape);nb=c['boreNormals'][c['blocks'][js]]
    rays=1;ray_weights=None
    if cfg.get('endpointPsf') is not None:
        if model!='finite-face-gauss2':raise ValueError('Endpoint PSF requires finite-face geometry')
        from miphys_endpoint_psf_v92 import endpoints
        aa,wa=endpoints(a,na,c['crystalSizeMm'],cfg['endpointPsf']);bb,wb=endpoints(b,nb,c['crystalSizeMm'],cfg['endpointPsf'])
        count=len(wa);rays=count*count
        a=np.repeat(aa,count,axis=1).reshape(-1,3);b=np.tile(bb,(1,count,1)).reshape(-1,3)
        na=np.repeat(na,rays,axis=0);nb=np.repeat(nb,rays,axis=0)
        ray_weights=np.tile(np.outer(wa,wb).ravel(),len(js))
    elif model=='finite-face-gauss2':
        # Four interior nodes on each rectangular cross-section. Each endpoint
        # has normalized area weight 1/4, so every endpoint combination has 1/16.
        tangential,axial=np.array([(t,z) for t in (-1,1) for z in (-1,1)]).T
        tangential=tangential*c['crystalSizeMm'][0]/(2*np.sqrt(3))
        axial=axial*c['crystalSizeMm'][1]/(2*np.sqrt(3))
        def nodes(p,n):
            tangent=np.column_stack((-n[:,1],n[:,0],np.zeros(len(n))))
            return p[:,None,:]+tangent[:,None,:]*tangential[None,:,None]+np.array([0.,0.,1.])*axial[None,:,None]
        aa=endpoint_nodes(a,na,c['crystalSizeMm']) if is_v2(cfg) else nodes(a,na);bb=endpoint_nodes(b,nb,c['crystalSizeMm']) if is_v2(cfg) else nodes(b,nb)
        a=np.repeat(aa,4,axis=1).reshape(-1,3);b=np.tile(bb,(1,4,1)).reshape(-1,3)
        na=np.repeat(na,16,axis=0);nb=np.repeat(nb,16,axis=0);rays=16
    en,ex,valid=clip_rays(a,b,low,high,c['boreNormals'],c['boreRadius'])
    if not valid.any():return js[:0],np.empty(0,dtype=np.int64),np.empty(0,dtype='<u4'),np.empty(0,dtype='<f8'),np.empty(0,dtype='<f8')
    ray_ids=np.flatnonzero(valid)
    sub,vox,length=chords(a[valid],b[valid],grid,low,high,en[valid],ex[valid])
    area=np.prod(c['crystalSizeMm'][:2]);volume=float(np.prod((high-low)/grid))
    scale=center_ray_probability_per_mm(a[valid],b[valid],na[valid],nb[valid],area,area,volume)
    weights=ray_weights[ray_ids[sub]] if ray_weights is not None else 1/rays
    probability=length*scale[sub]*weights
    if attenuators is not None:
        from cached_effects import transmission
        probability *= (attenuators(a[valid],b[valid]) if callable(attenuators) else transmission(a[valid],b[valid],attenuators))[sub]
    length=length*weights;row=ray_ids[sub]//rays
    if rays>1 and len(row):
        order=np.lexsort((vox,row));row=row[order];vox=vox[order];length=length[order];probability=probability[order]
        first=np.r_[0,np.flatnonzero((row[1:]!=row[:-1])|(vox[1:]!=vox[:-1]))+1]
        length=np.add.reduceat(length,first);probability=np.add.reduceat(probability,first);row=row[first];vox=vox[first]
    kept,rows=np.unique(row,return_inverse=True)
    return js[kept],rows,vox,length.astype('<f8'),probability.astype('<f8')


def build_chunk(job):
    start,end,destination=job;s=STATE;c=s['scanner'];cfg=s['cfg'];root=Path(destination)
    if root.exists():shutil.rmtree(root)  # Only this task's uncommitted .partial dir.
    root.mkdir();centers=c['centers'];n=len(centers);grid=np.array(cfg['grid'])
    low=np.array(cfg['centerMm'])-np.array(cfg['fovMm'])/2;high=low+cfg['fovMm']
    excluded={}
    for i,j in c['excluded']:excluded.setdefault(i,set()).add(j)
    rule=c['rule'];angle=cfg['maxObliquityDeg']
    if rule['mode']!='ring-difference':angle=min(angle,rule['maxAngleDeg'])
    ring_limit=rule['maxRingDifference'] if rule['mode']!='pair-angle' else None
    if cfg['maxRingDifference'] is not None:ring_limit=cfg['maxRingDifference'] if ring_limit is None else min(ring_limit,cfg['maxRingDifference'])
    pairs=nnz=0;last=time.monotonic();hist=np.zeros((cfg['views'],cfg['radialBins']));hits=np.zeros_like(hist,dtype=np.uint64)
    files={k:(root/(k+'.bin')).open('wb') for k in (['pairs','indptr','voxel','geometric_probability'] if is_v2(cfg) else ['pairs','indptr','voxel','length_mm','geometric_probability'])}
    np.array([0],dtype='<u8').tofile(files['indptr'])
    try:
        for i in range(start,end):
            # Vectorized pair admission. A pair is considered only with j>i.
            js=np.arange(i+1,n);delta=centers[js]-centers[i];trans=np.hypot(delta[:,0],delta[:,1])
            keep=(c['blocks'][js]!=c['blocks'][i])&(trans>0)
            if angle<90:keep &= np.abs(delta[:,2])<=trans*np.tan(np.deg2rad(angle))+1e-10
            if ring_limit is not None:keep &= np.abs(c['rings'][js]-c['rings'][i])<=ring_limit
            if i in excluded:keep &= ~np.isin(js,list(excluded[i]))
            js=js[keep]
            batch=max(1,s['batch']//geometric_response_metadata(cfg.get('detectorGeometry','center-ray'),cfg.get('endpointPsf'))['raysPerPair'])
            for off in range(0,len(js),batch):
                j,row,vox,length,probability=pair_coefficients(c,cfg,i,js[off:off+batch])
                if not len(j):continue
                a=np.broadcast_to(centers[i],(len(j),3));b=centers[j]
                counts=np.bincount(row,minlength=len(j))
                if np.any(counts==0):raise RuntimeError('Nonempty clipped ray has no voxel intersection')
                pair=np.column_stack((np.full(len(j),i),j)).astype('<u4');pair.tofile(files['pairs'])
                (nnz+np.cumsum(counts,dtype=np.uint64)).astype('<u8').tofile(files['indptr'])
                vox.tofile(files['voxel'])
                if not is_v2(cfg):length.tofile(files['length_mm'])
                if not np.all(np.isfinite(probability)) or np.any(probability<0) or np.any(probability>1):raise ValueError('Invalid geometric probability; refine the detector-face quadrature')
                probability.astype('<f8').tofile(files['geometric_probability'])
                # Forward project a voxelized cylinder using SAVED coefficient values.
                xyz=np.column_stack((vox%grid[0],(vox//grid[0])%grid[1],vox//(grid[0]*grid[1])))
                loc=low+(xyz+.5)*(high-low)/grid-np.array(cfg['centerMm'])
                inside=(loc[:,0]**2+loc[:,1]**2<=cfg['cylinderRadiusMm']**2)&(np.abs(loc[:,2])<=cfg['cylinderLengthMm']/2)
                proj=np.bincount(row,weights=(probability if is_v2(cfg) else length)*inside,minlength=len(j))
                # Display only: axial sum over all accepted obliquities, no SSRB
                # used in the saved matrix. Pair endpoints remain unbinned.
                d=b-a;norm=np.hypot(d[:,0],d[:,1]);nx=-d[:,1]/norm;ny=d[:,0]/norm
                flip=(ny<0)|((ny==0)&(nx<0));nx[flip]*=-1;ny[flip]*=-1
                theta=np.arctan2(ny,nx);rad=nx*a[:,0]+ny*a[:,1]
                # Radial coordinate relative to the requested grid center.
                rad-=nx*cfg['centerMm'][0]+ny*cfg['centerMm'][1]
                ti=np.minimum((theta/np.pi*cfg['views']).astype(int),cfg['views']-1)
                ri=np.floor((rad+cfg['displayRadiusMm'])/(2*cfg['displayRadiusMm'])*cfg['radialBins']).astype(int)
                good=(ri>=0)&(ri<cfg['radialBins'])
                np.add.at(hist,(ti[good],ri[good]),proj[good]);np.add.at(hits,(ti[good],ri[good]),1)
                nnz+=len(vox);pairs+=len(j)
            if time.monotonic()-last>5:
                atomic(root/'progress.json',dict(start=start,end=end,detector=i+1,pairs=pairs,entries=nnz));last=time.monotonic()
        for f in files.values():f.flush();os.fsync(f.fileno())
    finally:
        for f in files.values():f.close()
    np.savez(root/'preview.npz',sum=hist,hits=hits)
    metadata=dict(start=start,end=end,pairs=pairs,entries=nnz,files={})
    for p in root.glob('*.bin'):metadata['files'][p.name]=dict(bytes=p.stat().st_size,sha256=sha(p))
    metadata['files']['preview.npz']=dict(bytes=(root/'preview.npz').stat().st_size,sha256=sha(root/'preview.npz'))
    from miphys_projector_layout_v62 import ensure
    if is_v2(cfg):
        metadata['step1Verification']=validate_chunk_v2(root,metadata,c,cfg)
    else:ensure(root,metadata,'geometric_probability.bin',8)
    atomic(root/'done.json',metadata)
    return metadata


def preview(out,cfg,parts,complete):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hist=np.zeros((cfg['views'],cfg['radialBins']));hits=np.zeros_like(hist)
    for part in parts:
        with np.load(out/part['folder']/'preview.npz') as data:hist+=data['sum'];hits+=data['hits']
    mean=np.divide(hist,hits,out=np.full_like(hist,np.nan),where=hits>0)
    fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    radius=cfg['displayRadiusMm'];extent=[-radius,radius,180,0]
    for ax,data,title in zip(axes,[hist,mean,hits],(['Cylinder: summed geometric probability','Mean geometric probability per pair','Detector-pair sampling density'] if is_v2(cfg) else ['Cylinder: summed line integrals','Mean line integral per sampled pair','Detector-pair sampling density'])):
        im=ax.imshow(data,aspect='auto',extent=extent,interpolation='nearest');ax.set_title(title)
        ax.set_xlabel('Radial coordinate (mm)');ax.set_ylabel('Angle (degrees)');fig.colorbar(im,ax=ax)
    fig.suptitle(('COMPLETE' if complete else 'PARTIAL BENCHMARK')+' — forward-projection sinograms; axial/oblique pairs combined')
    fig.savefig(out/'projection.png',dpi=160);plt.close(fig)
    if is_v2(cfg):np.savez(out/'projection.npz',summed_geometric_probability=hist,mean_geometric_probability=mean,pair_count=hits)
    else:np.savez(out/'projection.npz',summed_line_integrals=hist,mean_line_integral=mean,pair_count=hits)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--grid',type=int,nargs=3,metavar=('NX','NY','NZ'))
    p.add_argument('--fov-mm',type=float,nargs=3,metavar=('X','Y','Z'))
    p.add_argument('--matrix',type=int,nargs=2,metavar=('NX','NY'))
    p.add_argument('--transverse-fov-mm',type=float,nargs=2)
    p.add_argument('--native-slice-mm',type=float)
    p.add_argument('--projector-version',type=int,choices=(1,2),default=1)
    p.add_argument('--saved-attenuation-version',type=int,choices=(0,309),default=None)
    p.add_argument('--detector-geometry',choices=DETECTOR_GEOMETRIES,default='center-ray')
    p.add_argument('--center-mm',type=float,nargs=3,default=[0,0,0])
    p.add_argument('--max-obliquity-deg',type=float,default=20)
    p.add_argument('--max-ring-difference',type=int)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--endpoint-psf-json',help='Frozen residual detector-local response settings')
    p.add_argument('--nodes',type=int,default=1,help='Slurm nodes; workers is per node. Requires a matching multi-node allocation.')
    p.add_argument('--batch-pairs',type=int,default=1024,help='Controls temporary memory per worker')
    p.add_argument('--detectors-per-chunk',type=int,default=16)
    p.add_argument('--limit-chunks',type=int,help='Build first N chunks only, explicitly partial; omit later to complete')
    p.add_argument('--cylinder-radius-mm',type=float,help='Preview only; default quarter of smaller XY FOV')
    p.add_argument('--cylinder-length-mm',type=float,help='Preview only; default half axial FOV')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inspect',action='store_true')
    p.add_argument('--axial-bounds-mm',type=float,nargs=2,help='Native volume Z start/stop edges in scanner coordinates')
    a=p.parse_args()
    if a.projector_version==2:
        if a.endpoint_psf_json is not None:p.error('Projector v2 is geometry only; detector response is applied after projection')
        a.detector_geometry='finite-face-gauss2'
    c=scanner(a.scene);n=len(c['centers'])
    native=a.native_slice_mm
    if native is not None or a.matrix is not None or a.transverse_fov_mm is not None:
        if a.grid is not None or a.fov_mm is not None:p.error('Use native cache settings OR legacy grid/FOV, not both')
        if native is None or not math.isfinite(native) or native<=0 or not a.matrix or not a.transverse_fov_mm:p.error('Cache requires --matrix NX NY --transverse-fov-mm X Y --native-slice-mm positive_mm')
        if a.axial_bounds_mm is not None:
            lo,hi=a.axial_bounds_mm
            if not all(math.isfinite(v) for v in [lo,hi]) or hi<=lo:p.error('Invalid axial bounds')
            count=(hi-lo)/native;nz=round(count)
            if nz<1 or abs(count-nz)>1e-7:p.error('Z range must be a whole-number multiple of native slice thickness')
            a.center_mm[2]=(lo+hi)/2
        else:
            if a.center_mm[2]!=0:p.error('Full axial cache is centered on the scanner; z center must be zero')
            nz=max(1,math.ceil(c['axialExtentMm']/native-1e-10))
        a.grid=[*a.matrix,nz];a.fov_mm=[*a.transverse_fov_mm,nz*native]
    elif a.grid is None or a.fov_mm is None:p.error('Specify native cache settings (or legacy --grid and --fov-mm)')
    if any(v<=0 for v in a.grid) or math.prod(a.grid)>=2**32:p.error('Grid must have 1..2^32-1 voxels')
    if any(not math.isfinite(v) or v<=0 for v in a.fov_mm):p.error('FOV must be finite and positive')
    if any(not math.isfinite(v) for v in a.center_mm):p.error('Invalid center')
    if not 0<=a.max_obliquity_deg<=90:p.error('Invalid angle')
    if min(a.workers,a.batch_pairs,a.detectors_per_chunk)<=0:p.error('Worker, batch, chunk sizes must be positive')
    if a.nodes<1:p.error('Node count must be positive')
    if a.limit_chunks is not None and a.limit_chunks<1:p.error('limit-chunks must be positive')
    if a.max_ring_difference is not None and a.max_ring_difference<0:p.error('Invalid ring difference')
    radius=a.cylinder_radius_mm if a.cylinder_radius_mm is not None else min(a.fov_mm[:2])/4
    length=a.cylinder_length_mm if a.cylinder_length_mm is not None else a.fov_mm[2]/2
    if not math.isfinite(radius+length) or min(radius,length)<=0 or radius>min(a.fov_mm[:2])/2 or length>a.fov_mm[2]:p.error('Preview cylinder must fit inside grid')
    cfg=dict(grid=a.grid,fovMm=a.fov_mm,centerMm=a.center_mm,maxObliquityDeg=a.max_obliquity_deg,maxRingDifference=a.max_ring_difference,
             cylinderRadiusMm=radius,cylinderLengthMm=length,views=180,radialBins=a.grid[0],displayRadiusMm=math.hypot(*a.fov_mm[:2])/2,
             detectorsPerChunk=a.detectors_per_chunk,detectorGeometry=a.detector_geometry)
    if a.projector_version==2:cfg.update(projectorVersion=2,samplingSurface='entrance',angularDistribution='shared-endpoint-quadrature-v2')
    if a.saved_attenuation_version is None:a.saved_attenuation_version=309 if a.projector_version==2 else 0
    if a.saved_attenuation_version:
        if a.projector_version!=2:p.error('Saved attenuation geometry requires projector v2')
        cfg['savedAttenuationVersion']=a.saved_attenuation_version
        cfg['savedTimingGeometryVersion']=311
        cfg['savedScaleStorageVersion']=312
        cfg['savedAngularGeometryVersion']=313
    if a.endpoint_psf_json is not None:
        from miphys_endpoint_psf_v92 import settings
        cfg['endpointPsf']=settings(json.loads(a.endpoint_psf_json))
        geometric_response_metadata(a.detector_geometry,cfg['endpointPsf'])
    if native is not None:cfg.update(cachePolicy='full-axial-native-v2',nativeSliceMm=native,scannerAxialExtentMm=c['axialExtentMm'],axialOriginMm=a.center_mm[2]-a.fov_mm[2]/2)
    if a.axial_bounds_mm is not None:cfg.update(axialBoundsMm=a.axial_bounds_mm)
    identity=dict(configuration=cfg,codeSha256=sha(__file__))
    if is_v2(cfg):identity['projectorV2CodeSha256']=sha(Path(__file__).with_name('miphys_projector_v2.py'))
    if cfg.get('endpointPsf') is not None:identity['endpointCodeSha256']=sha(Path(__file__).with_name('miphys_endpoint_psf_v92.py'))
    if native is not None:
        scanner_only={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in c.items()}
        identity['scannerSha256']=hashlib.sha256(json.dumps(scanner_only,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    else:identity['sceneSha256']=sha(a.scene)
    if cfg.get('savedAttenuationVersion')==309:
        identity['savedAttenuationCode']={n:sha(Path(__file__).with_name(n)) for n in ('miphys_angular_geometry_v313.py','miphys_attenuation_geometry_v309.py','miphys_attenuation_geometry_v309.cpp','miphys_saved_jobs_v309.py')}
        if not a.inspect:
            from miphys_attenuation_geometry_v309 import native
            native(a.out.parent/'native-preflight-v309')
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    print(f'Crystals: {n:,}; grid XYZ {a.grid}; voxel mm {np.array(a.fov_mm)/a.grid}',flush=True)
    print(f'Pair-driven Siddon, exact chord lengths; {a.workers} persistent Python workers.',flush=True)
    ray_count=geometric_response_metadata(a.detector_geometry,cfg.get('endpointPsf'))['raysPerPair']
    print('V2: tracing 16 entrance-face samples per pair; saving merged coefficients, angular distribution and compact attenuation geometry.',flush=True) if is_v2(cfg) else print(f'Saving {a.detector_geometry}: {ray_count} rays per pair, merged voxel coefficients. Detector efficiency and experiment effects are separate.',flush=True)
    if a.inspect:return
    if a.nodes>1:
        from miphys_siddon_cluster_v1 import build
        return build(a,c,cfg,identity,key)
    # Check optional plotting dependency before starting an expensive build.
    import matplotlib
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);lock=out/'build.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise ValueError('build.lock exists; remove only if no build is running')
    os.write(fd,str(os.getpid()).encode());os.close(fd);pool=None
    try:
        marker=out/'identity.json'
        if marker.exists():
            if json.loads(marker.read_text())['key']!=key:raise ValueError('Different configuration/code: use a new output folder')
        else:
            if any(q.name!='build.lock' for q in out.iterdir()):raise ValueError('Output must be empty or a matching Siddon build')
            atomic(marker,dict(key=key,**identity))
        if not (out/'detectors.npz').exists():np.savez(out/'detectors.npz',centers_mm=c['centers'],ids=c['ids'],blocks=c['blocks'],rings=c['rings'])
        if is_v2(cfg) and (out/'manifest.json').exists():
            previous=json.loads((out/'manifest.json').read_text());previous['status']='incomplete';atomic(out/'manifest.json',previous)
        chunks=out/'chunks';chunks.mkdir(exist_ok=True);parts=[];jobs=[]
        all_ranges=[(i,min(i+a.detectors_per_chunk,n-1)) for i in range(0,n-1,a.detectors_per_chunk)]
        selected=all_ranges[:a.limit_chunks] if a.limit_chunks else all_ranges
        for i,j in selected:
            folder=chunks/f'{i:06d}-{j:06d}'
            if (folder/'done.json').exists():
                item=json.loads((folder/'done.json').read_text())
                for name,meta in item['files'].items():
                    q=folder/name
                    if q.stat().st_size!=meta['bytes'] or sha(q)!=meta['sha256']:raise ValueError(f'Corrupt chunk: {q}')
                parts.append(dict(item,folder=str(folder.relative_to(out)).replace(os.sep,'/')))
            else:jobs.append((i,j,str(folder)+'.partial'))
        manifest=dict(contract='miphys-siddon-lengths-v1',status='incomplete',key=key,configuration=cfg,
                      detectorCount=n,scannerAcceptance=c['rule'],units='mm',imageShapeZYX=list(reversed(a.grid)),
                      matrix='L[p,v]=quadrature mean intersection length in voxel v',solidAngleIncluded=False,
                      efficienciesIncluded=False,reconstructionSensitivityIncluded=False,geometricResponse=geometric_response_metadata(a.detector_geometry,cfg.get('endpointPsf')))
        if is_v2(cfg):manifest.update(contract='miphys-merged-angular-projector-v2',units='dimensionless',matrix='G[p,v]=sum of 16 entrance-face quadrature contributions',solidAngleIncluded=True,geometricResponse=v2_response())
        atomic(out/'manifest.json',manifest)
        print(f'Reusing {len(parts)} chunks; building {len(jobs)} of {len(all_ranges)} total. {12 if is_v2(cfg) else 20} bytes/nonzero + 16 bytes/pair.',flush=True)
        started=time.monotonic();reused=len(parts)
        ctx=mp.get_context('spawn')
        pool=futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=ctx,initializer=init_worker,initargs=(dict(scanner=c,cfg=cfg,batch=a.batch_pairs),))
        todo=iter(jobs);running={}
        def fill():
            while len(running)<a.workers*2:
                job=next(todo,None)
                if job is None:break
                running[pool.submit(build_chunk,job)]=job
        fill()
        while running:
            done,_=futures.wait(running,timeout=5,return_when=futures.FIRST_COMPLETED)
            for f in done:
                job=running.pop(f);item=f.result();temp=Path(job[2]);final=Path(str(temp).removesuffix('.partial'))
                os.replace(temp,final);parts.append(dict(item,folder=str(final.relative_to(out)).replace(os.sep,'/')))
            elapsed=time.monotonic()-started;pairs=sum(t['pairs'] for t in parts);entries=sum(t['entries'] for t in parts)
            print(f'{len(parts)}/{len(selected)} chunks saved | {pairs:,} pairs | {entries:,} {"coefficients" if is_v2(cfg) else "lengths"} | {elapsed:.1f} s',flush=True)
            fill()
        pool.shutdown();pool=None
        parts.sort(key=lambda x:x['start']);complete=len(selected)==len(all_ranges)
        manifest.update(status='complete' if complete else 'partial-benchmark',chunks=parts,
                        pairs=sum(t['pairs'] for t in parts),entries=sum(t['entries'] for t in parts))
        if is_v2(cfg):finish_v2(out,c,cfg,manifest,a.workers,a.nodes)
        atomic(out/'manifest.json',manifest);preview(out,cfg,parts,complete)
        print(f"{manifest['status']}: {manifest['pairs']:,} pairs; {manifest['entries']:,} {'coefficients' if is_v2(cfg) else 'lengths'}. Open {out/'projection.png'}",flush=True)
    finally:
        if pool:
            # Explicit termination avoids waiting for long-running chunks after Ctrl+C.
            processes=list((getattr(pool,'_processes',None) or {}).values())
            for proc in processes:
                if proc.is_alive():proc.terminate()
            pool.shutdown(wait=True,cancel_futures=True)
        lock.unlink(missing_ok=True)


if __name__=='__main__':
    mp.freeze_support()
    try:main()
    except KeyboardInterrupt:
        print('Stopped. Completed chunks retained; repeat command to resume.',file=sys.stderr);sys.exit(130)
    except Exception as e:
        print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
