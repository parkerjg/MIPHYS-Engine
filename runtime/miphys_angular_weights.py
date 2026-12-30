"""Uncompressed, material-specific v313 weights, grouped by nominal LOR.

Each virtual row has one nominal LOR, oriented destination and sparse list of
(native voxel, angular probability times geometric probability). Attenuation,
voxel volume and conditional TOF are applied when binding the projector.
"""
import ctypes as ct
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from miphys_attenuation_geometry_v309 import digest, ptr
from miphys_native_runtime_v212 import atomic, canonical

CONTRACT = 'miphys-v313-native-angular-weights-1'
DTYPES = {'nominal': '<u8', 'keys': '<u8', 'ends': '<u8', 'voxels': '<u4', 'weights': '<f8'}
EMIT = ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.POINTER(ct.c_double), ct.c_int)


def coordinate_compatibility(implementation):
    # The build-only constructor exit changes the file hash but leaves the v313
    # operator and routing bytes identical. Preserve existing BR200 coordinates
    # only for this exact pair of revisions. Later edits get their own identity.
    name='miphys_angular_redistribution_v313.py'
    if implementation[name]=='8c8d251a07547da411bad83d3580a2729518d9592a13c6f2b13d8d2e988d18d9':
        implementation[name]='c868aa3be006867d768e0ab97b7107dde42619ca09f9566a748a9c18ada9b677'


def cache_identity(request, base):
    from miphys_source_effects_v287 import source
    frozen = source(request)
    model = json.loads(json.dumps(frozen['nonCollinearityModel']))
    model['materialMap'].pop('path', None)
    if frozen.get('savedAngularVersion') != 313 or not frozen['acquisitionPhysics'].get('nonCollinearity'):
        raise ValueError('Select a saved material-angular v313 acquisition')
    here = Path(__file__).parent
    sources = ('miphys_angular_weights.py','miphys_angular_weights.cpp', 'miphys_angular_redistribution_v313.cpp',
               'miphys_angular_geometry_v313.py', 'miphys_noncollinearity_physics_v75.py')
    identity = dict(contract=CONTRACT, baseSha256=frozen['mergedProjectorV286']['geometryManifestSha256'],
                    model=model, sources={s:digest(here/s) for s in sources})
    key = hashlib.sha256(canonical(identity).encode()).hexdigest()
    return Path(base)/'angular-weights-v313'/key, identity


def builder(request):
    from miphys_angular_redistribution_v313 import AngularProjector
    from miphys_cached_projector import CachedProjector
    raw = CachedProjector(request['cache'], response='geometric-density-v1', allow_merged_v2=True)
    if digest(raw.root/'manifest.json') != request['mergedProjectorV286']['geometryManifestSha256']:
        raise ValueError('Geometry differs from the frozen acquisition')
    return AngularProjector(request, raw, prepare_coordinates=False)


def native(core):
    from miphys_native_runtime_v212 import prepare, FLAGS
    src = Path(__file__).with_suffix('.cpp')
    # Include the referenced v313 implementation in the native binary identity.
    lib = ct.CDLL(prepare(core.progress_root.parent/'native-angular-weights'/digest(src.with_name('miphys_angular_redistribution_v313.cpp')),
                          src, FLAGS, ['build_weights']))
    p, i, u = ct.c_void_p, ct.c_int, ct.c_uint64
    fn = lib.build_weights
    fn.argtypes = [ct.c_uint32,ct.c_uint32,p,p,i,p,i,i,i,p,p,i,p,p,p,u,p,i,EMIT]
    fn.restype = i
    return fn


def section(core, ci, first, stop, folder, fn):
    from miphys_angular_redistribution_v313 import coordinates
    from contextlib import ExitStack
    c = core.inner.chunks[ci]
    pairs = coordinates(core.inner,c)
    if not 0 <= first <= stop <= len(pairs): raise ValueError('Invalid nominal row interval')
    raw = core.inner
    offsets = raw._array(c,'indptr.bin','<u8',len(pairs)+1)
    voxels = raw._array(c,'voxel.bin','<u4',c['entries'])
    weights = raw._array(c,'length_mm.bin','<f8',c['entries'])
    if offsets[0]!=0 or offsets[-1]!=len(voxels) or np.any(offsets[1:]<offsets[:-1]):
        raise ValueError('Invalid geometric row offsets')
    surface=core.layout
    plane=core.nx*core.ny
    count=nnz=0
    shifted_mass=total_mass=0.
    planning=[];destinations=set()
    max_row_entries=max_row_destinations=0
    first_det=core.n;last_det=-1
    started=perf_counter()
    expected=first
    with ExitStack() as stack:
        files={k:stack.enter_context((folder/k).open('wb')) for k in DTYPES}
        np.zeros(1,'<u8').tofile(files['nominal'])
        np.zeros(1,'<u8').tofile(files['ends'])
        for index,task in core.tasks.get(ci,[]):
            begin=task['begin']
            lo,hi=max(begin,first),min(stop,begin+task['count'])
            if lo>=hi:continue
            if lo!=expected:raise ValueError('Angular geometry tasks do not cover the nominal rows')
            expected=hi
            geom=core.block_geometry(index)
            for row in range(lo,hi):
                old_nnz=nnz
                row_destinations=set()
                g=geom[row-begin]
                left,right=map(int,pairs[row])
                for a in range(int(offsets[row]),int(offsets[row+1]),1024):
                    b=min(int(offsets[row+1]),a+1024)
                    v=voxels[a:b]; w=weights[a:b]; labels=core.labels[v]
                    if not np.isfinite(w).all() or (w<0).any():raise ValueError('Invalid geometric probability')
                    xyz=core.low+(np.column_stack((v%core.nx,v//core.nx%core.ny,v//plane))+.5)*core.step
                    frac=np.clip(g[0]+xyz@g[1:4],0.,1.)
                    for label in np.unique(labels):
                        if label==65535:continue
                        ids=np.flatnonzero(labels==label)
                        ids=ids[np.argsort(frac[ids],kind='stable')]
                        t=np.ascontiguousarray(frac[ids])
                        err=[]
                        @EMIT
                        def write(key,values,size):
                            nonlocal nnz,count,total_mass,shifted_mass
                            try:
                                coeff=np.ctypeslib.as_array(values,(size,))*w[ids]
                                if not np.isfinite(coeff).all():raise ValueError('Nonfinite angular weight')
                                keep=coeff>0
                                if keep.any():
                                    values_out=coeff[keep]
                                    mass=float(values_out.sum())
                                    total_mass+=mass
                                    if key//2!=left*core.n+right:shifted_mass+=mass
                                    row_destinations.add(key//2)
                                    nnz+=len(values_out);count+=1
                                    files['keys'].write(int(key).to_bytes(8,'little'))
                                    files['ends'].write(nnz.to_bytes(8,'little'))
                                    files['voxels'].write(v[ids[keep]].astype('<u4',copy=False).tobytes())
                                    files['weights'].write(values_out.astype('<f8',copy=False).tobytes())
                                return 0
                            except Exception as exc:
                                err.append(exc)
                                return 1
                        q=core.kernels[int(label)]
                        rc=fn(left,right,ptr(g),ptr(core.xs),len(core.xs),ptr(core.zs),surface['nz'],surface['nt'],
                              surface['faces'],ptr(core.surface),ptr(q),len(q),ptr(core.centres),ptr(core.rule),
                              ptr(core.excluded),len(core.excluded),ptr(t),len(t),write)
                        if err:raise err[0]
                        if rc:raise RuntimeError(f'Native angular cache build failed ({rc})')
                files['nominal'].write(count.to_bytes(8,'little'))
                destinations.update(row_destinations)
                max_row_entries=max(max_row_entries,nnz-old_nnz)
                max_row_destinations=max(max_row_destinations,len(row_destinations))
                if (row-first+1)%2048==0 or row+1==stop:
                    if destinations:
                        first_det=min(first_det,min(destinations)//core.n)
                        last_det=max(last_det,max(destinations)//core.n)
                    planning.append([row-first+1,nnz,len(destinations)])
                    destinations.clear()
        if expected!=stop:raise ValueError('Incomplete nominal row coverage')
    return dict(chunk=ci,first=first,stop=stop,baseEntries=int(offsets[stop]-offsets[first]),entries=nnz,
                planning=planning,maxRowEntries=max_row_entries,maxRowDestinations=max_row_destinations,
                firstDetector=first_det if last_det>=0 else int(pairs[first,0]) if first<stop else 0,
                stopDetector=last_det+1 if last_det>=0 else int(pairs[stop-1,0])+1 if first<stop else 0,
                virtualRows=count,probabilityMass=total_mass,offNominalPairMass=shifted_mass,
                buildSeconds=perf_counter()-started,files={k:dict(bytes=(folder/k).stat().st_size,sha256=digest(folder/k)) for k in DTYPES})


def shard(root,identity,core,ci,fn,verify=False):
    root.mkdir(parents=True,exist_ok=True)
    dest=root/f'chunk-{ci:06d}'
    with (root/f'chunk-{ci:06d}.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dest.exists():
            # Only the lock holder can own this chunk's staging directory.
            tmp=root/f'.building-{ci:06d}'
            if tmp.exists():shutil.rmtree(tmp)
            tmp.mkdir()
            try:
                rep=section(core,ci,0,core.inner.chunks[ci]['pairs'],tmp,fn)
                rep['cacheKey']=root.name
                atomic(tmp/'receipt.json',rep)
                tmp.rename(dest)
            finally:
                if tmp.exists():shutil.rmtree(tmp)
        r=json.loads((dest/'receipt.json').read_text())
        if (r['cacheKey']!=root.name or r['chunk']!=ci or r['first']!=0 or r['stop']!=core.inner.chunks[ci]['pairs']):
            raise ValueError('Angular shard differs from requested nominal range')
        for k in DTYPES:
            path=dest/k
            if path.stat().st_size!=r['files'][k]['bytes'] or (verify and digest(path)!=r['files'][k]['sha256']):
                raise ValueError(f'Damaged angular cache shard {ci}: {k}')
        return r


def publish(root,identity,core):
    records=[]
    for ci,c in enumerate(core.inner.chunks):
        path=root/f'chunk-{ci:06d}'/'receipt.json'
        r=json.loads(path.read_text())
        if r['chunk']!=ci or r['first']!=0 or r['stop']!=c['pairs'] or r['cacheKey']!=root.name:
            raise ValueError('Incomplete angular build')
        records.append(dict(chunk=ci,nominalPairs=r['stop'],entries=r['entries'],virtualRows=r['virtualRows'],
                            payloadBytes=sum(f['bytes'] for f in r['files'].values()),receiptSha256=digest(path),
                            **{k:r[k] for k in ('planning','maxRowEntries','maxRowDestinations','firstDetector','stopDetector')}))
    result=dict(identity=identity,key=root.name,chunks=records,entries=sum(r['entries'] for r in records),
                payloadBytes=sum(r['payloadBytes'] for r in records))
    atomic(root/'manifest.json',result)
    return result


def read_span(root,ci,first,stop,receipt):
    p=root/f'chunk-{ci:06d}'
    if not 0<=first<=stop<=receipt['nominalPairs']:raise ValueError('Angular read outside nominal range')
    def read(name,start,count):
        dtype=np.dtype(DTYPES[name])
        with (p/name).open('rb') as stream:
            stream.seek(start*dtype.itemsize)
            data=np.fromfile(stream,dtype,count=count)
        if len(data)!=count:raise ValueError(f'Truncated angular {name}')
        return data
    nominal=read('nominal',first,stop-first+1)
    if np.any(nominal[1:]<nominal[:-1]) or nominal[-1]>receipt['virtualRows']:raise ValueError('Invalid angular nominal offsets')
    a,b=map(int,nominal[[0,-1]])
    keys=read('keys',a,b-a)
    ends=read('ends',a,b-a+1)
    if np.any(ends[1:]<ends[:-1]) or ends[-1]>receipt['entries']:raise ValueError('Invalid angular voxel offsets')
    lo,hi=map(int,ends[[0,-1]])
    v=read('voxels',lo,hi-lo);w=read('weights',lo,hi-lo)
    if not np.isfinite(w).all() or np.any(w<=0):raise ValueError('Invalid cached angular probability')
    return nominal-a, keys, ends-lo, v, w


def matrices(data,native,scale,attenuation,shape,start,factor,kernel=None,width=1):
    """Bind nominal attenuation and timing before coalescing equal destinations."""
    from scipy.sparse import coo_matrix
    nominal,keys,ends,v,w=data
    if np.any(v>=native):raise ValueError('Angular native voxel exceeds grid')
    dest,dest_index=np.unique(keys//2,return_inverse=True)
    entry_rows=np.repeat(np.arange(len(keys)),np.diff(ends).astype(np.intp))
    owner=np.repeat(np.arange(len(nominal)-1),np.diff(nominal).astype(np.intp))
    plane=shape[1]*shape[2]; z=v//plane
    keep=(z>=start)&(z<start+shape[0]*factor)
    rows=entry_rows[keep];weights=w[keep]*scale
    column=((z[keep]-start)//factor)*plane+v[keep]%plane
    origin=owner[rows]
    if not np.isscalar(attenuation):weights*=np.asarray(attenuation)[origin]
    else:weights*=attenuation
    dest_rows=dest_index[rows]
    def matrix(coef):
        out=coo_matrix((coef,(dest_rows,column)),shape=(len(dest),int(np.prod(shape)))).tocsr()
        out.eliminate_zeros()
        return out
    result=matrix(weights)
    timed=[]
    if kernel is not None:
        native_vox=v[keep]
        reverse=(keys[rows]&1).astype(bool)
        cond=np.empty((len(weights),width))
        cuts=np.r_[0,np.flatnonzero(np.diff(origin))+1,len(origin)]
        for a,b in zip(cuts,cuts[1:]):
            if a==b:continue
            uq,ix=np.unique(native_vox[a:b],return_inverse=True)
            prob=kernel(int(origin[a]),uq)[ix]
            flags=reverse[a:b]
            prob[flags]=prob[flags,::-1]
            cond[a:b]=prob
        timed=[matrix(weights*cond[:,t]) for t in range(width)]
    return dest,result,timed


def committed(root,identity,core_chunks):
    doc=json.loads((root/'manifest.json').read_text())
    if (doc.get('identity')!=identity or doc.get('key')!=root.name or
            len(doc.get('chunks',[]))!=len(core_chunks) or
            any(r['chunk']!=i or r['nominalPairs']!=c['pairs'] for i,(r,c) in enumerate(zip(doc['chunks'],core_chunks)))):
        raise ValueError('Angular cache identity or nominal row inventory differs')
    return doc


def timing_callback(core,ci,first,pairs,model):
    from miphys_tof_v106 import edges
    boundaries=edges(model)
    tasks=core.tasks[ci]
    starts=np.array([t['begin'] for _,t in tasks])
    def kernel(row,v):
        nominal=first+row
        index,task=tasks[int(np.searchsorted(starts,nominal,side='right'))-1]
        offset=nominal-task['begin']
        scales,ex,exrows=core.inner.scale_block(index)
        a,b=np.searchsorted(exrows,[offset,offset+1])
        overrides=ex[a:b].copy()
        overrides[:,0]&=65535
        return core.inner.kernel(pairs[row],v,scales[offset],overrides,boundaries)
    return kernel,len(boundaries)-1


class WeightedProjector:
    """Drop-in for the factorized angular stage of the compact projector."""
    def __init__(self,core,root,doc):
        self.__dict__.update(core.__dict__)
        self.reference=core;self.weight_root=root;self.weight_doc=doc
        self.last=None

    def project(self,chunk,image=None,values=None,out=None,timing=None):
        from miphys_compact_pipeline_v301 import routing_keys
        from miphys_angular_redistribution_v313 import coordinates
        if (image is None)==(values is None):raise ValueError('Select forward or transpose')
        if timing is not None and timing!=getattr(self,'timing_model',None):raise ValueError('Frozen timing model differs')
        ci=chunk['incidentIndex']
        full=self.chunks[ci];g=self.inner.chunks[ci]
        key=(ci,timing is not None)
        if self.last!=key:
            data=read_span(self.weight_root,ci,0,g['pairs'],self.weight_doc['chunks'][ci])
            kernel,width=timing_callback(self.reference,ci,0,coordinates(self.inner,g),timing) if timing else (None,1)
            dest,scalar,timed=matrices(data,len(self.labels),self.coefficient_scale,self.inner.factors(g),
                                       self.shape,self.start,self.factor,kernel,width)
            keys=routing_keys(str(self.root),full['folder'],full['compactRoutingV301']['sha256'],full['pairs'])
            pos=np.searchsorted(keys,dest)
            if np.any(pos>=len(keys)) or not np.array_equal(keys[pos],dest):raise ValueError('Angular cache exceeds frozen support')
            self.bound=(pos,timed if timing else [scalar],len(keys))
            self.last=key
        pos,mats,n=self.bound
        sel=chunk.get('_selectedRows')
        if image is not None:
            x=np.asarray(image)
            if x.shape!=self.shape or not np.isfinite(x).all():raise ValueError('Invalid angular image')
            y=np.zeros((n,len(mats)))
            for t,m in enumerate(mats):y[pos,t]=m @ x.ravel()
            if sel is not None:y=y[sel]
            return y if timing else y[:,0]
        y=np.asarray(values)
        if y.shape!=(int(chunk['pairs']),)+((len(mats),) if timing else ()) or not np.isfinite(y).all():
            raise ValueError('Invalid angular transpose input')
        y=y.reshape(len(y),len(mats))
        if sel is not None:
            rows=np.zeros((n,len(mats)));rows[sel]=y;y=rows
        ans=np.zeros(self.shape) if out is None else out
        if ans.shape!=self.shape or not ans.flags.c_contiguous:raise ValueError('Invalid angular transpose output')
        for t,m in enumerate(mats):ans.ravel()[:]+=m.T @ y[pos,t]
        return ans

    def forward_chunk(self,image,chunk):return self.project(chunk,image=image)
    def back_chunk(self,values,chunk,out=None):return self.project(chunk,values=values,out=out)


def use_built(request,core):
    if not core.use_angular:return core
    root,ident=cache_identity(request,core.inner.root)
    if (root/'manifest.json').exists():
        return WeightedProjector(core,root,committed(root,ident,core.inner.chunks))
    if request.get('buildAngularWeights'):
        raise ValueError('The requested material-angular weight build is incomplete')
    return core
