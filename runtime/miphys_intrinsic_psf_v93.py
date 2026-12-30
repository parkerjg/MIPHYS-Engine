"""Residual detector-local readout blur, AFTER projection. No new ray tracing.

One stationary Gaussian per detector-face axis. A photon assigned to crystal i
is reassigned by Gaussian localization error followed by nearest-centre readout.
Readout is clipped to that face's edge channels. This conditional positioning
model preserves counts; it does not model losses, light yield or photon scatter.
For distinct faces a,b: measured = R_a @ ideal @ R_b.T.
"""
import json, math, hashlib
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
from scipy.special import ndtr
from scipy.sparse import csr_matrix, kron

CONTRACT='miphys-intrinsic-detector-psf-v93'
DEFAULTS=dict(method='gaussian-detector-counts-v93',tangentialFwhmMm=1.,axialFwhmMm=1.)

def settings(raw=None):
    raw={} if raw is None else raw
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS):raise ValueError('Unknown intrinsic detector PSF setting')
    s={**DEFAULTS,**raw}
    if s['method']!=DEFAULTS['method']:raise ValueError('Unknown intrinsic detector PSF method')
    for k in ('tangentialFwhmMm','axialFwhmMm'):
        if isinstance(s[k],bool) or not isinstance(s[k],(float,int)) or not math.isfinite(s[k]) or not 0<=s[k]<=20:raise ValueError('Invalid '+k)
        s[k]=float(s[k])
    return s

def freeze(raw=None):
    return dict(contract=CONTRACT,settings=settings(raw),domain='detector-pair counts',
                readout='nearest-centre-within-face-edge-clamp',calibration='user-specified-residual-localization',
                efficiency='unity',noiseOrder='response-before-Poisson')

def descriptor(request):
    d=request.get('detectorPsfModel')
    if not d or d.get('contract')!=CONTRACT:return None
    if d!=freeze(d.get('settings')):raise ValueError('Intrinsic detector PSF descriptor mismatch')
    return d

def axis_response(centres,fwhm):
    c=np.asarray(centres,dtype=float)
    if c.ndim!=1 or not len(c) or not np.isfinite(c).all() or np.any(np.diff(c)<=0):raise ValueError('Readout centres must be strictly increasing')
    if fwhm==0:return csr_matrix(np.eye(len(c)))
    edges=np.r_[-np.inf,(c[:-1]+c[1:])/2,np.inf]
    sigma=fwhm/math.sqrt(8*math.log(2))
    lo=(edges[:-1,None]-c)/sigma;hi=(edges[1:,None]-c)/sigma
    # Survival-function difference avoids cancellation in the positive tail.
    weights=np.where(lo>=0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
    if not np.allclose(weights.sum(axis=0),1,rtol=0,atol=3e-14) or np.any(weights<0):raise ValueError('Invalid Gaussian readout weights')
    return csr_matrix(weights)

class Response:
    def __init__(self,ids,centres,model):
        if model!=freeze(model.get('settings')):raise ValueError('Unsupported detector response')
        self.model=model;self.ids=list(map(str,ids));self.centres=np.asarray(centres,dtype=float)
        if self.centres.shape!=(len(ids),3) or not np.isfinite(self.centres).all() or len(set(self.ids))!=len(ids):raise ValueError('Invalid detector identities/coordinates')
        groups={}
        for i,name in enumerate(self.ids):
            parts=name.split(':')
            if len(parts)!=3:raise ValueError('Intrinsic PSF needs physical-crystal face:tangential:axial IDs')
            face,t,z=parts;groups.setdefault(face,[]).append((int(t),int(z),i))
        self.groups=[];self.matrices=[];self.group=np.empty(len(ids),dtype=int);self.local=np.empty(len(ids),dtype=int)
        for g,entries in enumerate(groups.values()):
            entries.sort();ts=sorted(set(t for t,z,i in entries));zs=sorted(set(z for t,z,i in entries))
            if len(entries)!=len(ts)*len(zs) or [(t,z) for t,z,i in entries]!=[(t,z) for t in ts for z in zs]:raise ValueError('Incomplete detector readout face')
            indices=np.array([i for t,z,i in entries],dtype=int)
            xyz=self.centres[indices].reshape(len(ts),len(zs),3)
            # Existing scanner contract: planar ring faces or opposed heads.
            tc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz[:,0,:2],axis=0),axis=1))]
            zc=xyz[0,:,2]
            if not np.allclose(xyz[:,:,2],zc[None,:],atol=1e-8) or not np.allclose(xyz[:,:,:2],xyz[:,0:1,:2],atol=1e-8):raise ValueError('Unsupported detector-face coordinates')
            self.groups.append(indices);self.group[indices]=g;self.local[indices]=np.arange(len(indices))
            s=model['settings'];self.matrices.append(kron(axis_response(tc,s['tangentialFwhmMm']),axis_response(zc,s['axialFwhmMm']),format='csr'))

    @classmethod
    def load(cls,cache,model):
        with arrays.load(Path(cache)/'detectors.npz',allow_pickle=False) as d:return cls(d['ids'],d['centers_mm'],model)

    def apply(self,a,b,values,transpose=False):
        x=np.asarray(values,dtype=float)
        if a==b:raise ValueError('Same-face coincidences are outside the intrinsic PSF model')
        if x.shape!=(len(self.groups[a]),len(self.groups[b])) or not np.isfinite(x).all() or np.any(x<0):raise ValueError('Invalid detector-pair count block')
        A,B=self.matrices[a],self.matrices[b]
        if transpose:A,B=A.T,B.T
        return B.dot(A.dot(x).T).T

    def split(self,pairs):
        p=np.asarray(pairs,dtype=int)
        if p.ndim!=2 or p.shape[1]!=2 or np.any(p<0) or np.any(p>=len(self.ids)) or np.any(p[:,0]>=p[:,1]):raise ValueError('Invalid physical detector pair IDs')
        a,b=self.group[p[:,0]],self.group[p[:,1]]
        if np.any(a>=b):raise ValueError('Expected ordered distinct detector faces')
        return a,b,self.local[p[:,0]],self.local[p[:,1]]

def subset(a,b,n):
    # Preserve the verified one/two-subset controls. For three or more subsets,
    # a fixed face separation advances one angular view when both faces advance
    # by one. Interleave those views instead of hashing triangular pair indices.
    if n<=2:return (b*(b-1)//2+a)%n
    return ((a+b)//2)%n

def subset_partition(n):
    return ('measured-unordered-face-pair-triangular-index-mod-S' if n<=2 else
            'measured-face-midpoint-angular-interleave-v165')

def validate_subset_geometry(response,n):
    """The angular index assumes cyclic, equally spaced planar ring faces."""
    if n<=2:return
    centres=np.asarray([response.centres[g,:2].mean(axis=0) for g in response.groups])
    centred=centres-centres.mean(axis=0)
    radii=np.linalg.norm(centred,axis=1)
    angles=np.arctan2(centred[:,1],centred[:,0])
    steps=np.angle(np.exp(1j*(np.roll(angles,-1)-angles)))
    expected=2*np.pi/len(centres)
    if (len(centres)<3 or radii.min()<=0 or
        not np.allclose(radii,radii.mean(),rtol=1e-6,atol=1e-6) or
        not (np.allclose(steps,expected,rtol=0,atol=1e-6) or
             np.allclose(steps,-expected,rtol=0,atol=1e-6))):
        raise ValueError('Angular OSEM needs cyclically ordered, equally spaced ring faces. Use 1 subset (MLEM), or 2 subsets where supported.')

def block_name(a,b):return '%04d-%04d.npy'%(a,b)

def chunks_for_face(op,response,a):
    lo=int(response.groups[a].min());hi=int(response.groups[a].max())+1
    for i,c in enumerate(op.chunks):
        if 'factorized' in c and a not in c['factorized']['anchorFaces']:continue
        # Old caches lacking these fields are checked by reading their pairs.
        if 'start' not in c or (int(c['start'])<hi and int(c['end'])>lo):yield i,c

def pairs(op,c):
    if c.get('compactRoutingV301'):
        from miphys_compact_pipeline_v301 import pair_coordinates
        return pair_coordinates(op.root,c)
    if 'factorized' in c:
        from miphys_directional_packed_v140 import pairs as packed_pairs
        return packed_pairs(op.root,c)
    p=np.fromfile(op.root/c['folder']/'pairs.bin',dtype='<u4')
    if p.size!=2*int(c['pairs']):raise ValueError('Detector pair file size mismatch')
    return p.reshape(-1,2)

def digest(path):
    return arrays.digest(path)

def inventory(folder,model=None):
    meta=json.loads((Path(folder)/'blocks.json').read_text())
    if meta.get('contract')!=CONTRACT or (model is not None and meta.get('model')!=model):raise ValueError('Readout model identity mismatch')
    if meta.get('model')!=freeze(meta.get('model',{}).get('settings')):raise ValueError('Invalid saved readout model')
    seen=set()
    for item in meta['blocks']:
        a,b=item['faces']
        if type(a) is not int or type(b) is not int or not 0<=a<b or (a,b) in seen or item['file']!=block_name(a,b):raise ValueError('Invalid readout block identity')
        seen.add((a,b))
    return meta

def iter_blocks(folder,verify=False,subsets=1,selected=None):
    folder=Path(folder);meta=inventory(folder)
    for item in meta['blocks']:
        a,b=item['faces']
        if selected is not None and subset(a,b,subsets)!=selected:continue
        path=folder/item['file']
        if arrays.size(path)!=item['bytes'] or (verify and digest(path)!=item['sha256']):raise ValueError('Readout block checksum/size mismatch')
        x=arrays.load(path,mmap_mode='r',allow_pickle=False)
        if list(x.shape)!=item['shape'] or not np.isfinite(x).all() or np.any(x<0):raise ValueError('Invalid saved readout block')
        yield a,b,x

@arrays.transaction
def pack_legacy(op,response,source,destination,progress=lambda x:None,subsets=1,selected=None,budget=2**30,timing_bin=None,face_filter=None):
    """One anchor face in memory; reads each native chunk once per intersecting face.
    Output includes ALL readout bins on each face pair, including bins without
    geometric rows. Nothing is clipped to the original projector row list.
    """
    destination=Path(destination);destination.mkdir(exist_ok=True);items=[];before=after=0.
    for a,indices in enumerate(response.groups):
        blocks={};used=0
        for i,c in chunks_for_face(op,response,a):
            p=pairs(op,c);aa,bb,ii,jj=response.split(p)
            bs=[int(b) for b in np.unique(bb[aa==a]) if (selected is None or subset(a,int(b),subsets)==selected) and (face_filter is None or face_filter(a,int(b)))]
            if not bs:continue
            values=arrays.load(Path(source)/('%06d.npy'%i),mmap_mode='r',allow_pickle=False)
            if timing_bin is not None:values=values[:,timing_bin]
            if values.shape!=(len(p),) or not np.isfinite(values).all() or np.any(values<0):raise ValueError('Invalid latent projection')
            for b in bs:
                if b not in blocks:
                    shape=(len(indices),len(response.groups[b]));used+=int(np.prod(shape))*8
                    if used+int(np.prod(shape))*32>budget:raise MemoryError('Intrinsic PSF count buffers exceed the per-node memory budget; increase Run memory')
                    blocks[b]=np.zeros(shape)
                mask=(aa==a)&(bb==b)
                np.add.at(blocks[b],(ii[mask],jj[mask]),values[mask])
        for b,x in blocks.items():
            y=response.apply(a,b,x);before+=float(x.sum());after+=float(y.sum())
            file=block_name(a,b);arrays.save(destination/file,y);items.append(dict(faces=[a,b],file=file,shape=list(y.shape),bytes=arrays.size(destination/file),sha256=digest(destination/file)))
        progress(dict(stage='Intrinsic detector blur · expected pair counts',facesDone=a+1,facesTotal=len(response.groups)))
    if not math.isclose(before,after,rel_tol=2e-12,abs_tol=1e-10):raise ValueError('Intrinsic PSF count conservation failed')
    meta=dict(contract=CONTRACT,model=response.model,blocks=items,inputSum=before,outputSum=after,subset=selected,subsets=subsets)
    arrays.commit();(destination/'blocks.json').write_text(json.dumps(meta));return meta

def pack(op,response,source,destination,progress=lambda x:None,subsets=1,selected=None,budget=2**30,timing_bin=None,face_filter=None):
    import os
    if os.environ.get('SLURM_JOB_ID'):
        from miphys_readout_cluster_v152 import pack as assemble
    else:
        from miphys_readout_assembly_v151 import pack as assemble
    return assemble(op,response,source,destination,progress,subsets,selected,budget,timing_bin,face_filter)


def extract(op,c,response,folder):
    p=pairs(op,c);aa,bb,ii,jj=response.split(p);y=np.zeros(len(p))
    for a,b in set(zip(aa.tolist(),bb.tolist())):
        path=Path(folder)/block_name(a,b)
        if arrays.exists(path):
            x=arrays.load(path,mmap_mode='r',allow_pickle=False);m=(aa==a)&(bb==b);y[m]=x[ii[m],jj[m]]
    return y

def display_rows(folder,response,block_size=65536):
    for a,b,x in iter_blocks(folder):
        for start in range(0,x.size,block_size):
            q=np.arange(start,min(x.size,start+block_size));values=np.asarray(x).ravel()[q];keep=values>0;q=q[keep]
            yield np.column_stack((response.groups[a][q//x.shape[1]],response.groups[b][q%x.shape[1]])).astype('<u4'),values[keep]
