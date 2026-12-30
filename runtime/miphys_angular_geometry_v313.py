"""Build-time, material-independent geometry for factorized acollinearity.

Ten FP64 values per nominal pair: affine source fraction and two symmetric
distance-scaled angular Jacobians. No angular sample, voxel or material axis.
"""
import hashlib,json,zlib
from pathlib import Path
import numpy as np
from miphys_attenuation_geometry_v309 import atomic,checked,load,digest

CONTRACT='miphys-factorized-angular-geometry-v313'
BYTES_PER_PAIR=80
MAX_ROWS=65536

def layout(c,cfg):
    normals=c['boreNormals'];blocks=c['blocks'];centers=c['centers']
    nz=int(np.max(c['rings']))+1;nt=int(np.sum(blocks==0))//nz;nf=len(normals)
    ids=np.arange(len(centers))
    if not np.array_equal(blocks,ids//(nt*nz)) or not np.array_equal(c['rings'],ids%nz):raise ValueError('Angular geometry requires the saved regular face/tangential/axial detector ordering')
    tangent=np.column_stack((-normals[:,1],normals[:,0],normals[:,2]))
    ts=(centers[:nt*nz:nz]*tangent[0]).sum(1);zs=centers[:nz,2]
    # Unfold the regular polygon at the entrance faces, preserving real gaps.
    pitch=2*c['boreRadius']*np.tan(np.pi/nf) if nf>2 else 0.
    width,height=map(float,c['crystalSizeMm'][:2])
    if nf>2 and ts[-1]-ts[0]+width>pitch+1e-8:raise ValueError('Overlapping unfolded detector faces are unsupported by angular redistribution')
    x=np.concatenate([ts+f*pitch for f in range(nf)]) if nf>2 else ts
    rule=dict(c['rule']);angle=cfg['maxObliquityDeg']
    if rule['mode']!='ring-difference':angle=min(angle,rule['maxAngleDeg'])
    ring=rule['maxRingDifference'] if rule['mode']!='pair-angle' else None
    if cfg.get('maxRingDifference') is not None:ring=cfg['maxRingDifference'] if ring is None else min(ring,cfg['maxRingDifference'])
    rule.update(mode='pair-angle' if ring is None else 'angle-and-ring',maxAngleDeg=angle,maxRingDifference=ring)
    return dict(contract=CONTRACT,faces=nf,nt=nt,nz=nz,widthMm=width,heightMm=height,
        transverseCentersMm=x.tolist(),axialCentersMm=zs.tolist(),periodMm=nf*pitch,
        surface='unfolded regular entrance polygon' if nf>2 else 'separate opposed entrance planes',
        approximation='First-order angular displacement using native voxel centres projected onto the nominal chord, with source fractions clamped to [0,1]; uniform entrance-crystal footprint; equal mixture of the two anchored-photon mappings. Pair-averaged attenuation precedes redistribution. Conditional timing remains attached to the nominal pair.',
        runtimeRayTracing=False,detectorCentersMm=c['centers'].tolist(),acceptance=rule,excludedPairs=c['excluded'])

def parameters(nodes,normals,pairs):
    centre=nodes.mean(axis=1);a=centre[pairs[:,0]];b=centre[pairs[:,1]]
    d=b-a;d2=np.einsum('ij,ij->i',d,d);distance=np.sqrt(d2);u=d/distance[:,None]
    beta=d/d2[:,None];alpha=-np.einsum('ij,ij->i',a,beta)
    result=[alpha[:,None],beta]
    for endpoint,sign in ((0,-1),(1,1)):
        normal=normals[pairs[:,endpoint]];tangent=np.column_stack((-normal[:,1],normal[:,0],normal[:,2]));v=sign*u
        c=np.einsum('ij,ij->i',v,normal);s=np.column_stack((np.einsum('ij,ij->i',v,tangent),v[:,2]))
        if np.any(c<=1e-10):raise ValueError('Grazing/back-facing nominal pair cannot use the first-order angular geometry')
        # I + ss^T/[c(1+c)], including normal incidence without division by |s|.
        k=1/(c*(1+c));result.append(distance[:,None]*np.column_stack((1+k*s[:,0]**2,k*s[:,0]*s[:,1],1+k*s[:,1]**2)))
    out=np.column_stack(result).astype('<f8')
    if not np.isfinite(out).all():raise ValueError('Invalid angular geometry')
    return out

def write_block(path,values):
    values=np.ascontiguousarray(values,dtype='<f8');n=len(values)
    if values.shape!=(n,10) or not 0<n<=MAX_ROWS:raise ValueError('Invalid angular block shape')
    raw=values.tobytes();v=values.view('u1').reshape(n,10,8)
    shuffled=b''.join(v[i:i+1024].transpose(2,1,0).tobytes() for i in range(0,n,1024))
    packed=zlib.compress(shuffled,1);codec='shuffle1024-zlib'
    if len(packed)>=len(raw):packed=raw;codec='raw'
    path=Path(path);tmp=path.with_suffix('.angular-partial');tmp.write_bytes(packed);tmp.replace(path)
    return dict(contract=CONTRACT,pairs=n,columns=10,lossless=True,codec=codec,rawBytes=len(raw),storedBytes=len(packed),rawSha256=hashlib.sha256(raw).hexdigest(),sha256=digest(path))

def read_block(root,index):
    root=Path(root);stem=f'{index:06d}';rec=load(root/'scales'/(stem+'.json'));m=rec.get('angularGeometryV313',{});path=root/'scales'/(stem+'.a313')
    n=m.get('pairs');size=n*80 if type(n) is int else 0
    if not 0<size<=MAX_ROWS*80 or n!=rec['pairs'] or m.get('columns')!=10 or m.get('contract')!=CONTRACT or m.get('lossless') is not True or m.get('rawBytes')!=size or not 0<m.get('storedBytes',0)<=size or path.stat().st_size!=m['storedBytes'] or digest(path)!=m['sha256']:raise ValueError('Invalid saved angular block envelope/checksum')
    data=path.read_bytes()
    if m['codec']=='raw':raw=data
    elif m['codec']=='shuffle1024-zlib':
        dec=zlib.decompressobj();shuffled=dec.decompress(data,size+1)
        if len(shuffled)!=size or not dec.eof or dec.unused_data or dec.unconsumed_tail:raise ValueError('Invalid compressed angular block')
        src=np.frombuffer(shuffled,'u1');out=np.empty((n,10,8),'u1')
        for i in range(0,n,1024):
            count=min(1024,n-i);out[i:i+count]=src[i*80:(i+count)*80].reshape(8,10,count).transpose(2,1,0)
        raw=out.tobytes()
    else:raise ValueError('Unknown angular block codec')
    if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=m['rawSha256']:raise ValueError('Decoded angular block checksum mismatch')
    return np.frombuffer(raw,'<f8').reshape(n,10)
