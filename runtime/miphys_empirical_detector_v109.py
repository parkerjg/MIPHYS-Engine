"""Substochastic endpoint migration, unordered-pair pushforward and exact adjoint.

The stationary MC reference is explicit; it is NOT an angle-conditioned DOI model.
Pair blocks remain on disk. Cross-face migration is retained; same-face pairs lost.
"""
import hashlib,json,math,shutil,tempfile
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
from scipy.sparse import coo_matrix
import miphys_intrinsic_psf_v93 as psf
CONTRACT='miphys-empirical-detector-response-v109'
def source(s):return s if s.get('kind')=='acquisition' else json.loads((Path(s['acquisition'])/'request.json').read_text())
def descriptor(s):
    d=source(s).get('empiricalDetectorModel')
    if not d:return None
    if d.get('contract')!=CONTRACT or hashlib.sha256(d.get('payload','').encode()).hexdigest()!=d.get('sha256'):raise ValueError('MC response checksum mismatch')
    model=json.loads(d['payload'])
    if model.get('contract')!=CONTRACT or model.get('mode') not in ('stationary-single-photon-v109','directional-v111'):raise ValueError('Unsupported MC response')
    return model

def validate(s):
    acq=source(s);model=descriptor(s)
    if not model:raise ValueError('Missing frozen MC response')
    if not acq.get('acquisitionPhysics',{}).get('empiricalDetector'):raise ValueError('MC response switch/model mismatch')
    excluded=['energyEfficiency','detectorPsf']
    for k in excluded:
        if acq.get('acquisitionPhysics',{}).get(k):raise ValueError('MC response cannot combine with '+k)
    if acq['acquisitionPhysics'].get('scatter') and acq.get('scatterModel',{}).get('settings',{}).get('mcEnergyApproximation')!=1:
        raise ValueError('MC response with object scatter requires an explicit scattered-energy approximation')
    if acq.get('crystalCalibration') and not acq.get('crystalModel'):raise ValueError('MC calibration requires crystal variation')
    if bool(acq['acquisitionPhysics'].get('crystalVariation'))!=bool(acq.get('crystalModel')):raise ValueError('Crystal switch/model mismatch')
    if acq.get('crystalModel') and not acq['crystalModel'].get('mcGainMethod'):raise ValueError('Missing MC crystal readout convention')
    if acq.get('response')!='geometric-density-v1':raise ValueError('MC response requires a geometric probability acquisition')
    if s.get('kind')=='reconstruction':
        subsets=s.get('subsets',1)
        if type(subsets) is not int or not 1<=subsets<=32:raise ValueError('MC response requires 1–32 OSEM subsets')
        if s.get('empiricalDetectorModel')!=acq['empiricalDetectorModel']:raise ValueError('MC response requires the exact saved model')
    if model.get('mode')=='directional-v111':
        from miphys_directional_detector_v111 import validate
        validate(s,model)
    return model

class Response:
    def __init__(self,base,model,channel_weights=None):
        self.base=base;self.model=model;self.groups=base.groups;self.ids=base.ids;self.maps=[]
        nf=model['faces'];nt=model['tangential'];nz=model['axial'];self.nf=nf
        if nf!=len(base.groups) or any(len(x)!=nt*nz for x in base.groups):raise ValueError('MC response detector topology mismatch')
        kernel=model['kernel'];total=0.;seen=set()
        if not 1<=len(kernel)<=256:raise ValueError('Invalid migration kernel size')
        for e in kernel:
            offset=e['offset'];p=e['probability']
            if len(offset)!=3 or any(type(x) is not int for x in offset) or tuple(offset) in seen or not math.isfinite(p) or not 0<p<=1:raise ValueError('Invalid migration probability')
            seen.add(tuple(offset));total+=p
        if total>1+1e-12 or not math.isclose(total,model['acceptance'],abs_tol=1e-12):raise ValueError('Migration mass mismatch')
        for a,indices in enumerate(base.groups):
            blocks={}
            for col,index in enumerate(indices):
                _,t,z=self.ids[index].split(':');t=int(t)-1;z=int(z)-1
                for e in kernel:
                    df,dt,dz=e['offset'];c=a+df
                    if model['geometry']['type']=='ring':c%=nf
                    tt=t+dt;zz=z+dz
                    if not 0<=c<nf or not 0<=tt<nt or not 0<=zz<nz:continue
                    rows,cols,values=blocks.setdefault(c,([],[],[]));rows.append(tt*nz+zz);cols.append(col);values.append(e['probability'])
            maps={c:coo_matrix((v,(r,k)),shape=(nt*nz,nt*nz)).tocsr() for c,(r,k,v) in blocks.items()}
            if channel_weights is not None:
                for dest,matrix in maps.items():
                    # Each CSR row is an assigned detector, regardless of which column illuminated it.
                    matrix.data *= np.repeat(channel_weights[self.groups[dest]],np.diff(matrix.indptr))
            self.maps.append(maps)
        self.survival=np.concatenate([sum((np.asarray(m.sum(axis=0)).ravel() for m in maps.values()),np.zeros(len(base.groups[a]))) for a,maps in enumerate(self.maps)])
        if np.any(self.survival>1+1e-12):raise ValueError('Endpoint response creates probability')
    @classmethod
    def load(cls,op,s,unit_channels=False):
        m=validate(s)
        if op.manifest['configuration'].get('endpointPsf'):raise ValueError('Embedded endpoint PSF would be counted twice')
        if m['faces']*m['tangential']*m['axial']*len(m['kernel'])*64>int(s.get('memoryGbPerNode',128)*2**30*.2):raise MemoryError('MC migration matrices exceed reserved memory budget')
        from miphys_siddon_part1 import scanner
        # Compare physical coordinates/IDs, not a scanner name or version label.
        with tempfile.NamedTemporaryFile(mode='w+',suffix='.json') as f:
            json.dump({'scanner':{'geometry':m['geometry']},'acquisition':{'coincidence':{}}},f);f.flush();geometry=scanner(f.name)
        base=psf.Response.load(op.root,psf.freeze({'tangentialFwhmMm':0.,'axialFwhmMm':0.}))
        if list(map(str,geometry['ids']))!=base.ids or not np.allclose(geometry['centers'],base.centres,atol=1e-7,rtol=0):raise ValueError('Frozen MC response geometry differs from projector')
        weights=None
        if s['kind']=='acquisition' and s.get('crystalModel') and not unit_channels:
            from miphys_crystals_v107 import mc_weights
            weights=mc_weights(op,s,m)
        return cls(base,m,weights)
    def pair_plane_bytes(self):
        # Conservative bound for a float64 matrix for every distinct pair of faces.
        sizes=[len(indices) for indices in self.groups]
        return (sum(sizes)**2-sum(n*n for n in sizes))*4

    def singles(self,incident):
        """Apply the single-photon table once, before random pairing or load grouping."""
        incident=np.asarray(incident,dtype=float)
        if incident.shape!=(len(self.ids),) or np.any(incident<0) or not np.isfinite(incident).all():
            raise ValueError('Invalid incident crystal singles')
        measured=np.zeros_like(incident)
        for face,indices in enumerate(self.groups):
            for dest,probabilities in self.maps[face].items():
                measured[self.groups[dest]]+=probabilities @ incident[indices]
        if measured.sum()>incident.sum()*(1+2e-12)+1e-10:
            raise ValueError('Single-photon MC response creates counts')
        return measured

    def branches(self,a,b,subsets=1,selected=None):
        for c,A in self.maps[a].items():
            for d,B in self.maps[b].items():
                if c!=d and (selected is None or psf.subset(min(c,d),max(c,d),subsets)==selected):yield c,d,A,B
    def push(self,a,b,x,subsets=1,selected=None,reverse=None):
        for c,d,A,B in self.branches(a,b,subsets,selected):
            source=reverse if c>d and reverse is not None else x
            y=B.dot(A.dot(source).T).T
            yield (c,d,y) if c<d else (d,c,y.T)
    def pull(self,a,b,get,subsets=1,selected=None,reverse_get=None):
        x=np.zeros((len(self.groups[a]),len(self.groups[b])))
        for c,d,A,B in self.branches(a,b,subsets,selected):
            read=reverse_get if c>d and reverse_get is not None else get
            y=read(min(c,d),max(c,d))
            if y is None:continue
            if c>d:y=y.T
            x+=B.T.dot(A.T.dot(y).T).T
        return x
    def sensitivity(self,a,b,subsets=1,selected=None):
        x=np.zeros((len(self.groups[a]),len(self.groups[b])))
        for c,d,A,B in self.branches(a,b,subsets,selected):x+=np.outer(np.asarray(A.sum(axis=0)).ravel(),np.asarray(B.sum(axis=0)).ravel())
        return x

class SubsetWeights:
    """B.T M_s 1 from endpoint column sums, without dense pair sensitivity files.

    M_s selects MEASURED unordered face pairs. A latent pair can contribute to
    several subsets; no assignment is made from its original face pair.
    """
    def __init__(self,masses):
        self.masses=masses;self._support={}

    @classmethod
    def from_response(cls,response):
        if not hasattr(response,'_subset_weights'):
            response._subset_weights=cls([{c:np.asarray(A.sum(axis=0)).ravel() for c,A in maps.items()} for maps in response.maps])
        return response._subset_weights

    def save(self,path):
        np.savez(path,faces=np.array(len(self.masses)),**{
            'f%d_d%d'%(a,c):v for a,maps in enumerate(self.masses) for c,v in maps.items()})

    @classmethod
    def load(cls,path):
        with arrays.load(path,allow_pickle=False) as data:
            masses=[{} for _ in range(int(data['faces']))]
            for k in data.files:
                if k=='faces':continue
                a,c=map(int,k[1:].split('_d'));v=np.asarray(data[k],float)
                if v.ndim!=1 or not np.isfinite(v).all() or np.any(v<0):raise ValueError('Invalid MC subset endpoint weights')
                masses[a][c]=v
        return cls(masses)

    def branches(self,a,b,subsets,selected):
        for c,A in self.masses[a].items():
            for d,B in self.masses[b].items():
                if c!=d and (selected is None or psf.subset(min(c,d),max(c,d),subsets)==selected):yield A,B

    def support(self,subsets,selected):
        key=(subsets,selected)
        if key in self._support:return self._support[key]
        n=len(self.masses);out=np.zeros((n,n),dtype=bool)
        for a in range(n):
            for b in range(a+1,n):out[a,b]=any(True for _ in self.branches(a,b,subsets,selected))
        self._support[key]=out
        return out

    def rows(self,a,b,i,j,subsets,selected):
        out=np.zeros(len(a))
        if not len(a):return out
        # Group with bounded NumPy arrays, never a Python tuple per crystal pair.
        keys=a*len(self.masses)+b;order=np.argsort(keys,kind='stable')
        cuts=np.r_[0,np.flatnonzero(np.diff(keys[order]))+1,len(order)]
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            row=order[lo:hi];aa=a[row[0]];bb=b[row[0]];ii=i[row];jj=j[row];v=np.zeros(len(row))
            for A,B in self.branches(aa,bb,subsets,selected):v+=A[ii]*B[jj]
            out[row]=v
        return out

def receipt(folder,a,b):
    path=Path(folder)/psf.block_name(a,b);x=arrays.load(path,mmap_mode='r',allow_pickle=False)
    return dict(faces=[a,b],file=path.name,shape=list(x.shape),bytes=arrays.size(path),sha256=psf.digest(path))
def inventory(folder,response,pairs,before,after,subsets=1,selected=None):
    meta=dict(contract=psf.CONTRACT,model=response.base.model,empiricalDetector=response.model,blocks=[receipt(folder,*p) for p in sorted(pairs)],inputSum=before,outputSum=after,subsets=subsets,subset=selected)
    arrays.commit();(Path(folder)/'blocks.json').write_text(json.dumps(meta,allow_nan=False));return meta

@arrays.transaction
def pack(op,response,source,destination,progress=lambda x:None,budget=2**30,subsets=1,selected=None,timing_bin=None,timing_bins=None):
    destination=Path(destination);destination.mkdir(exist_ok=True);latent=destination.with_name(destination.name+'-geometric')
    if arrays.exists(latent):arrays.remove_tree(latent)
    latent.mkdir()
    support=SubsetWeights.from_response(response).support(subsets,selected) if selected is not None else None
    filter_faces=(lambda a,b: support[a,b]) if support is not None else None
    psf.pack(op,response.base,source,latent,progress,budget=budget,face_filter=filter_faces,timing_bin=timing_bin)
    mirror=None
    if timing_bin is not None:
        opposite=timing_bins-1-timing_bin
        if opposite!=timing_bin:
            # Stored TOF is t_first - t_second in measured canonical pair order.
            # A migration which exchanges the endpoint order uses the opposite plane (tails included).
            mirror=latent.with_name(latent.name+'-reverse')
            if arrays.exists(mirror):arrays.remove_tree(mirror)
            mirror.mkdir()
            psf.pack(op,response.base,source,mirror,progress,budget=budget,face_filter=filter_faces,timing_bin=opposite)
    seen=set();before=0.;accumulator=arrays.Accumulator(destination,max(1,budget//2))
    for a,b,x in psf.iter_blocks(latent):
        # Sparse-dense products use a handful of full face blocks, never D x D.
        if x.nbytes*8>budget:raise MemoryError('MC response face-block products exceed memory budget')
        before+=float(x.sum())
        reverse=None
        if mirror is not None:
            reverse=arrays.load(mirror/psf.block_name(a,b),mmap_mode='r',allow_pickle=False)
            before+=float(reverse.sum())
        for c,d,y in response.push(a,b,x,subsets,selected,reverse):
            accumulator.add(psf.block_name(c,d),y);seen.add((c,d))
        progress(dict(stage='MC detector response · migration and detection loss',inputFaces=[a,b],outputBlocks=len(seen)))
    accumulator.finish()
    after=sum(float(arrays.load(destination/psf.block_name(*p),mmap_mode='r').sum()) for p in seen)
    if after>before*(1+2e-12)+1e-10:raise ValueError('Pair response creates counts')
    meta=inventory(destination,response,seen,before,after,subsets,selected)
    arrays.remove_tree(latent)
    if mirror is not None:arrays.remove_tree(mirror)
    return meta

def latent_pairs(op,response):
    key=(str(op.root),tuple((c['folder'],c['pairs']) for c in op.chunks))
    cached=getattr(response,'_latent_pair_cache',None)
    if cached is not None and cached[0]==key:return cached[1]
    pairs=set()
    for chunk in op.chunks:
        a,b,_,_=response.base.split(psf.pairs(op,chunk));pairs.update(zip(a.tolist(),b.tolist()))
    result=sorted(pairs);response._latent_pair_cache=(key,result);return result
@arrays.transaction
def sensitivity_blocks(op,response,destination,budget=2**30):
    destination=Path(destination);destination.mkdir(exist_ok=True)
    for a,b in latent_pairs(op,response):
        if len(response.groups[a])*len(response.groups[b])*8*4>budget:raise MemoryError('MC sensitivity blocks exceed budget')
        arrays.save(destination/psf.block_name(a,b),response.sensitivity(a,b))
@arrays.transaction
def write_adjoint(op,response,destination,read,budget,subsets,selected,reverse_read=None):
    """B-transpose of a measured subset, optionally exchanging opposite timing planes."""
    destination=Path(destination);destination.mkdir(exist_ok=True)
    support=SubsetWeights.from_response(response).support(subsets,selected)
    for a,b in latent_pairs(op,response):
        if not support[a,b]:continue
        if len(response.groups[a])*len(response.groups[b])*64>budget:raise MemoryError('MC adjoint blocks exceed budget')
        values=response.pull(a,b,read,subsets,selected,reverse_read)
        arrays.save(destination/psf.block_name(a,b),values)

@arrays.transaction
def transpose_blocks(op,response,folder,budget=2**30,subsets=1,selected=None,timing_bins=None):
    folder=Path(folder);temp=folder.with_name(folder.name+'-transpose')
    if arrays.exists(temp):arrays.remove_tree(temp)
    temp.mkdir()
    def reader(directory):
        def read(a,b):
            path=directory/psf.block_name(a,b)
            return arrays.load(path,mmap_mode='r',allow_pickle=False) if arrays.exists(path) else None
        return read
    if timing_bins is None:
        write_adjoint(op,response,temp,reader(folder),budget,subsets,selected)
    else:
        for t in range(timing_bins):
            name='%03d'%t
            write_adjoint(op,response,temp/name,reader(folder/name),budget,subsets,selected,
                          reader(folder/('%03d'%(timing_bins-1-t))))
    arrays.remove_tree(folder);arrays.rename(temp,folder)
