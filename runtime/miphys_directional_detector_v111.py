"""Directional entrance-face projector, frozen conditional probabilities and exact CSR adjoint.

Builds a reusable packed, factorized operator. Never applies a post-projection average.
Entry cells are uniform MC averages, used piecewise constantly. Angular interpolation
is convex and bounded. Detector faces rotate; t/z positions never translate.
"""
import fcntl, hashlib, json, math, os, shutil, tempfile, time
from pathlib import Path
import numpy as np
from miphys_cached_projector import CachedProjector
from miphys_attenuation_v66 import atomic, digest, source_request
from miphys_siddon_part1 import scanner, clip_rays, chords, center_ray_probability_per_mm
CONTRACT='miphys-directional-projector-v111'
MODE='directional-v111'
STATE=None

def validate(s,m):
    if m.get('referenceSurface')!='entrance' or m.get('illuminationOrigin')!='entrance-v111':raise ValueError('Directional model needs entrance-face coordinates')
    source=source_request(s)
    for k in ('energyEfficiencyModel','detectorPsfModel'):
        if source.get(k):raise ValueError('Directional response cannot combine with '+k)
    if s.get('kind') not in ('acquisition','reconstruction'):raise ValueError('Directional response supports native acquisition/reconstruction only')

class Table:
    def __init__(self,m,c):
        self.m=m;self.c=c;self.nf=len(c['boreNormals']);self.nt=m['tangential'];self.nz=m['axial'];self.grid=m['axes']['entryGrid']
        self.p=np.asarray(m['axes']['polarDeg'],float);self.a=np.asarray(m['axes']['azimuthDeg'],float)
        if self.nf!=m['faces'] or len(c['ids'])!=self.nf*self.nt*self.nz:raise ValueError('Directional scanner topology mismatch')
        if not 1<=self.grid<=5 or len(self.p)<2 or self.p[0]!=0 or self.p[-1]>75 or np.any(np.diff(self.p)<=0) or len(self.a)<3 or self.a[0]<0 or self.a[-1]>=360 or np.any(np.diff(self.a)<=0) or np.max(np.diff(np.r_[self.a,self.a[0]+360]))>180:raise ValueError('Invalid directional interpolation axes')
        self.cells={}
        for cell in m['cells']:
            t,z=cell['position'];u,v=cell['entry'];p=cell['polarDeg'];a=cell['azimuthDeg']
            if not(0<=t<self.nt and 0<=z<self.nz and 0<=u<self.grid and 0<=v<self.grid and p in self.p and a in ([0] if p==0 else self.a)):raise ValueError('Directional cell outside grid')
            key=(t,z,float(p),float(a),u,v)
            if key in self.cells:raise ValueError('Duplicate directional cell')
            total=0.;offsets=set()
            if len(cell['kernel'])>256:raise ValueError('Too many directional outcomes')
            for e in cell['kernel']:
                df,dt,dz=e['offset'];prob=e['probability']
                if any(type(x) is not int for x in e['offset']) or not(0<=df<self.nf and 0<=t+dt<self.nt and 0<=z+dz<self.nz) or not math.isfinite(prob) or not 0<prob<=1 or tuple(e['offset']) in offsets:raise ValueError('Invalid directional outcome')
                offsets.add(tuple(e['offset']));total+=prob
            if not math.isclose(total,cell['acceptance'],abs_tol=1e-12) or total>1+1e-12:raise ValueError('Directional probability mass mismatch')
            self.cells[key]=cell['kernel']
        expected=self.nt*self.nz*self.grid**2*(1+(len(self.p)-1)*len(self.a))
        if len(self.cells)!=expected:raise ValueError('Incomplete directional position/angle/entry coverage')

    def lookup(self,index,direction,entry):
        """direction is outward photon direction in world coordinates, entry local mm."""
        f=int(self.c['blocks'][index]);n=self.c['boreNormals'][f];tangent=np.array([-n[1],n[0],0.])
        normal=float(direction@n)
        if normal<=0:raise ValueError('Photon does not enter selected detector face')
        polar=math.degrees(math.acos(np.clip(normal,-1,1)));az=math.degrees(math.atan2(direction[2],direction@tangent))%360
        if polar>self.p[-1]+1e-8:raise ValueError('Directional coverage exceeded at %s: polar %.6g > %.6g degrees; extend characterization'%(self.c['ids'][index],polar,self.p[-1]))
        coords=np.asarray(entry)/np.asarray(self.c['crystalSizeMm'][:2])+.5
        if np.any(coords< -1e-9) or np.any(coords>1+1e-9):raise ValueError('Entrance position outside characterized face')
        u,v=np.minimum(self.grid-1,np.floor(np.maximum(coords,0)*self.grid).astype(int))
        t=index//self.nz%self.nt;z=index%self.nz
        ip=int(np.searchsorted(self.p,polar,side='left'));ip=min(max(ip,1),len(self.p)-1);p0,p1=self.p[ip-1:ip+1];wp=np.clip((polar-p0)/(p1-p0),0,1)
        ia=int(np.searchsorted(self.a,az,side='right'));lo=(ia-1)%len(self.a);hi=ia%len(self.a);a0=self.a[lo];a1=self.a[hi]
        if hi==0:a1+=360
        if az<a0:az+=360
        wa=(az-a0)/(a1-a0);out={}
        for p,w in ((p0,1-wp),(p1,wp)):
            if w<=0:continue
            for a,h in ([(0.,1.)] if p==0 else [(self.a[lo],1-wa),(self.a[hi],wa)]):
                if h<=0:continue
                for e in self.cells[(t,z,float(p),float(a),int(u),int(v))]:
                    df,dt,dz=e['offset'];j=((f+df)%self.nf)*self.nt*self.nz+(t+dt)*self.nz+z+dz
                    out[j]=out.get(j,0.)+w*h*e['probability']
        if sum(out.values())>1+2e-12:raise ValueError('Interpolation creates probability')
        return out

    def columns(self,index,directions,entry):
        directions=np.asarray(directions)
        f=int(self.c['blocks'][index]);n=self.c['boreNormals'][f];tangent=np.array([-n[1],n[0],0.])
        polar=np.rad2deg(np.arccos(np.clip(directions@n,-1,1)))
        if np.any(polar>self.p[-1]+1e-8):raise ValueError('Directional coverage exceeded at %s: %.4f degrees, characterized to %.4f'%(self.c['ids'][index],polar.max(),self.p[-1]))
        coords=np.asarray(entry)/np.asarray(self.c['crystalSizeMm'][:2])+.5
        if np.any(coords< -1e-9) or np.any(coords>1+1e-9):raise ValueError('Entrance position outside characterized face')
        u,v=np.minimum(self.grid-1,np.floor(np.maximum(coords,0)*self.grid).astype(int))
        az=np.rad2deg(np.arctan2(directions[:,2],directions@tangent))%360
        ip=np.clip(np.searchsorted(self.p,polar),1,len(self.p)-1)
        wp=np.clip((polar-self.p[ip-1])/(self.p[ip]-self.p[ip-1]),0,1)
        hi=np.searchsorted(self.a,az,side='right')%len(self.a);lo=(hi-1)%len(self.a)
        wa=((az-self.a[lo])%360)/((self.a[hi]-self.a[lo])%360)
        t=index//self.nz%self.nt;z=index%self.nz;out={}
        for level,pw in ((ip-1,1-wp),(ip,wp)):
            for angle,aw in ((lo,1-wa),(hi,wa)):
                w=pw*aw;active=np.flatnonzero(w>0)
                keys=level[active]*len(self.a)+np.where(level[active]==0,0,angle[active])
                for key in np.unique(keys):
                    pi,ai=divmod(int(key),len(self.a));rows=active[keys==key]
                    for item in self.cells[t,z,self.p[pi],self.a[ai] if pi else 0.,u,v]:
                        df,dt,dz=item['offset'];dest=((f+df)%self.nf)*self.nt*self.nz+(t+dt)*self.nz+z+dz
                        if dest not in out:out[dest]=np.zeros(len(directions))
                        out[dest][rows]+=w[rows]*item['probability']
        return out

def admitted(c,cfg,i):
    js=np.arange(i+1,len(c['ids']));d=c['centers'][js]-c['centers'][i];trans=np.hypot(d[:,0],d[:,1]);keep=(c['blocks'][js]!=c['blocks'][i])&(trans>0)
    rule=c['rule'];angle=cfg['maxObliquityDeg'];limit=None
    if rule['mode']!='ring-difference':angle=min(angle,rule['maxAngleDeg'])
    if rule['mode']!='pair-angle':limit=rule['maxRingDifference']
    if cfg['maxRingDifference'] is not None:limit=cfg['maxRingDifference'] if limit is None else min(limit,cfg['maxRingDifference'])
    if angle<90:keep&=abs(d[:,2])<=trans*np.tan(np.deg2rad(angle))+1e-10
    if limit is not None:keep&=abs(c['rings'][js]-c['rings'][i])<=limit
    ex=[b for a,b in c['excluded'] if a==i]
    if ex:keep&=~np.isin(js,ex)
    return js[keep]

def entrance_batch(c,cfg,i,js):
    """Front-surface Gauss nodes with explicit local coordinates and outward directions."""
    nf=c['boreNormals'];ni=nf[c['blocks'][i]];nj=nf[c['blocks'][js]];size=c['crystalSizeMm']
    positions=np.array([(t,z) for t in (-1,1) for z in (-1,1)],float)*np.asarray(size[:2])/(2*np.sqrt(3)) if cfg['detectorGeometry']=='finite-face-gauss2' else np.zeros((1,2))
    k=len(positions);rays=k*k
    a0=c['centers'][i]-ni*size[2]/2;b0=c['centers'][js]-nj*size[2]/2
    ti=np.array([-ni[1],ni[0],0.]);tj=np.column_stack((-nj[:,1],nj[:,0],np.zeros(len(js))))
    aa=a0+positions[:,0,None]*ti+positions[:,1,None]*[0,0,1]
    bb=b0[:,None,:]+positions[None,:,0,None]*tj[:,None,:]+positions[None,:,1,None]*[0,0,1]
    a=np.tile(np.repeat(aa,k,axis=0),(len(js),1));b=np.tile(bb,(1,k,1)).reshape(-1,3)
    # For each j: a0/b0,b1,... then a1/b0,b1,...
    na=np.broadcast_to(ni,a.shape);nb=np.repeat(nj,rays,axis=0)
    entry_a=np.tile(np.repeat(positions,k,axis=0),(len(js),1));entry_b=np.tile(positions,(len(js)*k,1));which_j=np.repeat(js,rays)
    low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2;high=low+cfg['fovMm']
    en,ex,valid=clip_rays(a,b,low,high,nf,c['boreRadius']);idx=np.flatnonzero(valid)
    if not len(idx):return
    a=a[idx];b=b[idx];na=na[idx];nb=nb[idx];d=(b-a);d/=np.linalg.norm(d,axis=1)[:,None]
    volume=np.prod(np.asarray(cfg['fovMm'])/cfg['grid']);area=np.prod(size[:2]);weights=center_ray_probability_per_mm(a,b,na,nb,area,area,volume)/rays
    yield a,b,d,weights,entry_a[idx],entry_b[idx],which_j[idx],en[idx],ex[idx]

def ray_batch(c,cfg,i,js):
    for a,b,d,weights,ea,eb,jj,en,ex in entrance_batch(c,cfg,i,js):
        low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2;high=low+cfg['fovMm']
        row,vox,length,mid=chords(a,b,np.asarray(cfg['grid']),low,high,en,ex,return_midpoint=True)
        yield a,b,d,row,vox,length,weights,ea,eb,jj,mid

def init_build(state):
    global STATE
    STATE=state;STATE['table']=Table(state['model'],state['scanner'])
    if state['angular']:
        os.environ['MIPHYS_ANGULAR_NATIVE']=state['nativeLibrary']
        from miphys_noncollinearity_geometry_v75 import cached_material_support
        cfg=state['cfg'];c=state['scanner']
        STATE['entrance']={**c,'centers':c['centers']-c['boreNormals'][c['blocks']]*c['crystalSizeMm'][2]/2}
        STATE['supports']=[cached_material_support(state['labels'],state['labelSha'],label,
            tuple(cfg['grid']),tuple(cfg['fovMm']),tuple(cfg['centerMm'])) for label,q in state['angular']]
    if state['attenuation'] and state['attenuation'].get('voxelMap'):
        from miphys_voxel_attenuation_v68 import VoxelTransmission,location
        STATE['transmission']=VoxelTransmission(location(Path(state['base']),state['attenuation']['voxelMap']),state['attenuation']['voxelMap'])

    elif state['attenuation']:
        from cached_effects import transmission
        STATE['transmission']=lambda a,b:transmission(a,b,state['attenuation']['shapes'])

def build_chunk(task):
    number,start,end=task;s=STATE;c=s['scanner'];cfg=s['cfg'];folder=Path(s['folder'])/('part-%06d'%number);folder.mkdir(exist_ok=True);receipt=folder/'complete.json'
    progress=s.get('_progress',lambda *a,**kw:None)
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved.get('partition')!=list(task):raise ValueError('Directional partition receipt mismatch')
        checked=set()
        for part in saved['chunks']:
            if Path(part['folder'])!=folder.relative_to(Path(s['folder'])):raise ValueError('Directional partition path mismatch')
            for name,info in part['files'].items():
                path=Path(s['folder'])/part['folder']/name
                if str(path) in checked:continue
                if not path.exists() or path.stat().st_size!=info['bytes'] or digest(path)!=info['sha256']:raise ValueError('Directional cache checksum mismatch')
                checked.add(str(path))
        from miphys_directional_storage_v140 import reserve
        reserve(s,saved['storedBytes'])
        progress(number,rays=saved['rays'],entries=saved['pathEntries'],bytes=saved['storedBytes'],detectors=end-start,reused=1)
        return saved
    from miphys_directional_packed_v140 import Writer
    writer=Writer(folder,s,task);last_progress=0.
    def record(left,right,vox,weight,delay,entrance_a=None,entrance_b=None):
        nonlocal last_progress
        writer.record(left,right,vox,weight,delay,entrance_a,entrance_b)
        if time.monotonic()-last_progress>=2:
            progress(number,rays=writer.rays,entries=writer.path_entries,bytes=writer.stored_bytes())
            last_progress=time.monotonic()

    def angular_pair(i,j):
        from miphys_noncollinearity_geometry_v75 import pair_response
        entrance=s['entrance'];centres=entrance['centers']
        def collect(a,b,vox,points,weight):
            def entry(detector,endpoint):
                normal=c['boreNormals'][c['blocks'][detector]];delta=endpoint-centres[detector]
                return [delta@[-normal[1],normal[0],0.],delta[2]]
            ea=entry(i,a);eb=entry(j,b)
            for begin in range(0,len(vox),256):
                sl=slice(begin,begin+256);active=weight[sl]>0
                if not np.any(active):continue
                p=points[sl][active];da=a-p;db=b-p;ra=np.linalg.norm(da,axis=1);rb=np.linalg.norm(db,axis=1)
                left=s['table'].columns(i,da/ra[:,None],ea) if s['use'] else {i:1.}
                right=s['table'].columns(j,db/rb[:,None],eb) if s['use'] else {j:1.}
                record(left,right,vox[sl][active],weight[sl][active],(ra-rb)/.299792458)
        for (_,q),support in zip(s['angular'],s['supports']):
            pair_response(entrance,cfg,i,j,q,s.get('transmission'),s['pathOrder'],support,sample_sink=collect)

    try:
        for i in range(start,end):
            js=admitted(c,cfg,i)
            if s['angular']:
                for j in js:angular_pair(i,int(j))
            else:
                for off in range(0,len(js),32):
                    for a,b,d,ray,vox,length,weights,ea,eb,jj,mid in ray_batch(c,cfg,i,js[off:off+32]):
                        if s.get('transmission'):weights*=s['transmission'](a,b)
                        for k,j in enumerate(jj):
                            hit=ray==k
                            if not hit.any():continue
                            left=s['table'].lookup(i,-d[k],ea[k]) if s['use'] else {i:1.}
                            right=s['table'].lookup(int(j),d[k],eb[k]) if s['use'] else {int(j):1.}
                            delay=(2*mid[hit]-1)*np.linalg.norm(b[k]-a[k])/.299792458 if s['timing'] else None
                            record(left,right,vox[hit],length[hit]*weights[k],delay,a[k],b[k])
            writer.finish_chunk()
            progress(number,rays=writer.rays,entries=writer.path_entries,bytes=writer.stored_bytes(),detectors=i+1-start)
        result=writer.finish();atomic(receipt,result)
        progress(number,rays=result['rays'],entries=result['pathEntries'],bytes=result['storedBytes'],detectors=end-start)
        return result
    finally:writer.close()

def digest_weights(weights):
    return hashlib.sha256(weights.astype('<f8').tobytes()).hexdigest() if weights is not None else None

def resolve(request,selection=None):
    from miphys_empirical_detector_v109 import validate as validate_model
    from miphys_attenuation_v66 import descriptor as attenuation_descriptor
    m=validate_model(request);base=Path(request['cache']).resolve();source=source_request(request);manifest=json.loads((base/'manifest.json').read_text());cfg=manifest['configuration']
    if cfg.get('endpointPsf') or manifest.get('nonCollinearityOperator'):raise ValueError('Directional response needs an ordinary geometric cache')
    use=request['kind']=='acquisition' or request.get('corrections',{}).get('empiricalDetector',False)
    ac=source.get('acquisitionPhysics',{}).get('attenuation',False) and (request['kind']=='acquisition' or request.get('corrections',{}).get('attenuation',False))
    atten=attenuation_descriptor(base,source) if ac else None
    with tempfile.NamedTemporaryFile(mode='w+',suffix='.json') as f:
        # Freeze admission from the original cache, checked against scanner inventory below.
        json.dump({'scanner':{'geometry':m['geometry']},'acquisition':source.get('experiment',{}).get('acquisition',{})},f);f.flush();c=scanner(f.name)
    with np.load(base/'detectors.npz',allow_pickle=False) as det:
        if list(map(str,det['ids']))!=c['ids'] or not np.allclose(det['centers_mm'],c['centers'],rtol=0,atol=1e-7):raise ValueError('Directional geometry differs from selected cache')
    # Admission belongs to the saved geometry, not current acquisition defaults.
    c['rule']=manifest['scannerAcceptance']
    lookup={v:i for i,v in enumerate(c['ids'])}
    c['excluded']=[sorted([lookup[a],lookup[b]]) for a,b in c['rule'].get('excludedPairs',[])]
    code=Path(__file__).parent
    from miphys_gaussian_noncollinearity_v82 import descriptor as gaussian
    full_angular=(source['acquisitionPhysics'].get('nonCollinearity') and gaussian(source) is None and
                  (request['kind']=='acquisition' or request.get('corrections',{}).get('nonCollinearity')))
    angular=None
    if full_angular:
        from miphys_noncollinearity_v75 import config
        angular=config(Path.cwd(),request)
    timing=bool(source.get('tofModel')) and (request['kind']=='acquisition' or request.get('corrections',{}).get('tof',False))
    channel_weights=None
    if source.get('crystalModel') and request['kind']=='acquisition':
        from miphys_crystals_v107 import mc_weights
        from types import SimpleNamespace
        channel_weights=mc_weights(SimpleNamespace(root=base),source,m)
    # Every supported directional model now uses compact regenerated coefficients.
    # Straight indices are patient-independent; angular indices also freeze the
    # material map/law, while attenuation remains a separate runtime view.
    from miphys_directional_compact_v142 import resolve as compact_resolve
    return compact_resolve(request,selection,base,manifest,m,c,source,use,timing,channel_weights,atten,angular=angular)
