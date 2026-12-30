"""AB6 group operator with the compact measured-coordinate storage interface.

No second projector. Geometry, #12, attenuation, angular rows and timing come
from the AB6 runtime staged by Ab6Batch. Tiles remain oriented
until transfer to/from the canonical detector-pair vector.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE / 'ab6-shared'
if not (BUILD/'acquire.py').is_file():
    raise RuntimeError('Missing signed-off HD AB6 batch runtime')
sys.path.insert(0, str(BUILD))
from acquire import forward_group, tile_pointers
from forward import read_tables
from group_store import RankStore
from operator3 import Kernel
from plan import digest


def read(path):
    return json.loads(path.read_bytes())


def bind(op, request):
    from miphys_compact_pipeline_v301 import routing_keys
    base = Path(request['cache'])
    d = request['mergedProjectorV286']
    m = read(base/'manifest.json')
    if digest(base/'manifest.json') != d['geometryManifestSha256'] or not m['step1Verification']['passed']:
        raise ValueError('AB6 geometry changed')
    # Reserve the largest resident chunk and a bounded oriented tile workspace.
    op.ab6_bytes=max((int(c['pairs'])*1536+int(c['entries'])*32 for c in m['chunks']),default=0)
    core = op.core
    native = getattr(core, 'inner', core)
    q = request if request['kind']=='acquisition' else read(Path(request['acquisition'])/'request.json')
    dim = op.compact.manifest['dimensions'] if op.compact is not None else None
    if dim is None:
        from geometric_detector import dimensions
        dim = dimensions(q)
    n = dim['faces']*dim['tangential']*dim['axial']
    if n != m['detectorCount'] or len(op.chunks)!=len(m['chunks']):
        raise ValueError('AB6 coordinate and scanner dimensions disagree')
    att = None
    if getattr(native,'use_attenuation',False):
        ar = native.attenuation_root
        gm = base/'attenuation-geometry-v309'
        am = read(ar/'manifest.json')
        if (digest(ar/'manifest.json')!=native.attenuation_identity or
                am['identity']['geometrySha256']!=digest(gm/'manifest.json') or
                digest(gm/'plan.json')!=read(gm/'manifest.json')['files']['plan.json']['sha256']):
            raise ValueError('AB6 attenuation identity mismatch')
        att = ar,am,read(gm/'plan.json')['scaleTasks']
    st = dict(base=base, m=m, q=q, r=request, n=n, shape=op.shape, start=op.start,
              factor=op.factor, scale=float(np.prod(np.asarray(m['configuration']['fovMm'])/m['configuration']['grid'])),
              attenuation=att, direct=not op.corrected, timed=False)
    if getattr(core,'use_angular',False):
        if not hasattr(core,'weight_doc'):
            raise ValueError('AB6 requires verified material-angular weights')
        st.update(applyAngularRows=True,weightRoot=core.weight_root,angularInventory=core.weight_doc)
    plan = dict(dimensions=dim, parts=[dict(lo=0,hi=m['pairs'])],
                detectorOperator='directional' if op.corrected else 'geometric')
    if op.corrected:
        plan.update(compact=str(Path(d['responseRoot'])/'compact-response'),
                    responseManifestSha256=d['responseManifestSha256'])
        channels = op.detector_state.get('channelWeights')
        if channels is not None:
            st['crystalChannels']=np.ascontiguousarray(channels,dtype='<f8')
            if st['crystalChannels'].shape!=(n,):
                raise ValueError('Invalid AB6 assigned channel weights')
    elif op.detector_state.get('endpointV289'):
        # Use the HD paired entrance-face weights, including the measured
        # normalization only when it was requested for reconstruction.
        if q.get('crystalModel') and (request['kind']=='acquisition' or
                                     request.get('corrections',{}).get('crystalNormalization')):
            from combined_detector import CrystalWeights
            st['energyWeights']=CrystalWeights(st,request,request['kind']=='acquisition')
            if request['kind']=='reconstruction':
                from miphys_crystals_v107 import normalization
                st['crystalChannels']=normalization(SimpleNamespace(root=base),request)
        else:
            from geometric_detector import EnergyWeights
            st['energyWeights']=EnergyWeights(st)
    tables = read_tables(plan)
    bounds = np.cumsum([0]+[int(c['pairs']) for c in m['chunks']]).tolist()
    if bounds[-1]!=m['pairs']:
        raise ValueError('Incomplete AB6 LOR coverage')
    args = SimpleNamespace(rank=int(os.getenv('SLURM_PROCID','0')),threads=1,cache=None,
                           coefs='compute',build=BUILD,keep_last_group=False)
    kernel=Kernel(BUILD/'miphys_osem.so')
    stores={}
    def load(index,timing):
        if timing is not None and timing!=getattr(native,'timing_model',None):
            raise ValueError('AB6 timing model mismatch')
        key=bool(timing)
        if key not in stores:
            state=dict(st,timed=key)
            if key:
                plan['timing']=dict(geometrySha256=m['attenuationGeometryV309']['sha256'],model=timing)
            # One owned group in memory. All ranks reuse their tables and workspace.
            stores[key]=RankStore(args,kernel,plan,state,tables,(0,0),[],
                                  dict(groups=[],retainEndpoints=False),'ultrafast')
        for other in stores.values():other.operators.clear()
        store=stores[key]
        lo,hi=bounds[index:index+2]
        c=m['chunks'][index]
        item=dict(chunk=index,offset=0,rows=hi-lo,path=str(base/c['folder']/'pairs.bin'),
                  sha256=c['files']['pairs.bin']['sha256'])
        store.spans=[(lo,hi)]
        store.group_segments=[[(item,0,hi-lo,0)]]
        store.operators.clear()
        return store.load(0)

    def apply(chunk,image=None,values=None,out=None,timing=None,sensitivity=False):
        if (image is None)==(values is None):
            raise ValueError('Select one AB6 projection direction')
        i=chunk['incidentIndex']
        full=op.chunks[i]
        r=full['compactRoutingV301']
        keys=routing_keys(str(op.root),full['folder'],r['sha256'],full['pairs'])
        selected=chunk.get('_selectedRows')
        width=timing['settings']['binCount']+2 if timing else 1
        shape=(len(keys),width) if timing else (len(keys),)
        back=image is None
        if back or sensitivity:
            if out is None:out=np.zeros(op.shape)
            if out.shape!=op.shape or out.dtype!=np.float64:
                raise ValueError('AB6 output image shape or dtype mismatch')
        if not m['chunks'][i]['pairs']:
            if len(keys):raise ValueError('Unexpected AB6 coordinates for empty geometry')
            return out if back else np.zeros(shape)
        g=load(i,timing)
        rect=g.rect.astype(np.int64)
        cells=int(((rect[:,1]-rect[:,0])*(rect[:,3]-rect[:,2])).sum())
        if cells*8*(1+width if timing and not back else 1)>512*2**20+len(keys)*width*24:
            raise MemoryError('AB6 tile footprint exceeds the reserved chunk workspace')
        if not back:
            x=np.ascontiguousarray(image,dtype='<f8')
            if x.shape!=op.shape:raise ValueError('AB6 input image shape mismatch')
            tiles={}
            planes=[{} for _ in range(width)] if timing else None
            forward_group(g,x.reshape(-1),tiles,planes)
            result=np.zeros(shape)
            for t,plane in enumerate(planes if timing else [tiles]):
                for tile,(row,col,block) in plane.items():
                    reverse=tile//g.nf>tile%g.nf
                    target=result[:,t] if timing else result
                    # forward_group has already reversed the timing planes.
                    for start in range(0,len(block),64):
                        u,v=np.nonzero(block[start:start+64])
                        a,b=row+start+u,col+v
                        dest=(b*n+a if reverse else a*n+b).astype('<u8')
                        where=np.searchsorted(keys,dest)
                        if np.any(where>=len(keys)) or not np.array_equal(keys[where],dest):
                            raise ValueError('AB6 output outside frozen measured support')
                        target[where]+=block[start+u,v]
            if sensitivity:
                for sub in range(8):
                    out+=g.geometry(g.mass[sub],sub,True).reshape(op.shape)
            return result if selected is None else result[selected]

        y=np.zeros(shape)
        y[:] = values if selected is None else 0.
        if selected is not None:y[selected]=values
        tiles={}
        pointers,rect=tile_pointers(g,tiles)
        links=[[] for _ in range(8)]
        for tile,(row,col,block) in tiles.items():
            rev=tile//g.nf>tile%g.nf
            # Same face subset as response.cpp and geometry.cpp.
            links[((tile//g.nf+tile%g.nf)//2)%8].append((rev,row,col,block))
        if timing:g.private.fill(0.)
        for sub in range(8):
            lines=np.zeros((width,len(g.pairs)))
            for t in range(width):
                for rev,row,col,block in links[sub]:
                    source=y[:,width-1-t if rev else t] if timing else y
                    for start in range(0,len(block),64):
                        part=block[start:start+64]
                        a=np.arange(row+start,row+start+len(part))[:,None]
                        b=np.arange(col,col+block.shape[1])[None,:]
                        dest=(b*n+a if rev else a*n+b).astype('<u8')
                        idx=np.searchsorted(keys,dest)
                        valid=idx<len(keys)
                        valid[valid]&=keys[idx[valid]]==dest[valid]
                        part.fill(0.)
                        part[valid]=source[idx[valid]]
                g.line.fill(0.)
                g.response(sub,True,pointers,rect)
                lines[t]=g.line
            if timing:g.timing.apply(g,sub,out.ravel(),True,lines)
            else:out+=g.geometry(lines[0],sub,True).reshape(op.shape)
        if timing:out+=g.private[0].reshape(op.shape)
        return out
    return apply
