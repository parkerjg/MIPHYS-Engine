"""Sample independent annihilations for coupled scatter, retaining scattered singles and pair timing.

Coordinates in mm, energies in keV. Saved MC detector response (#12) with #2 samples the frozen annihilation angular law at emission.
The deterministic primary projector remains responsible for all zero-scatter pairs.
"""
from pathlib import Path
import concurrent.futures as futures
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import miphys_native_bootstrap_v215 as native_runtime
native_runtime.restore()
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
from miphys_progress_v150 import atomic
import miphys_intrinsic_psf_v93 as psf
import miphys_scatter_v94 as physics

CONTRACT = 'miphys-coupled-scatter-histories-v123'
BATCH = 8192
EVENT = np.dtype([('first','<i4'),('second','<i4'),('order','u1'),('dt','<f8'),('weight','<f8')])
C_MM_PS = .299792458


def coupled(s):
    p = s.get('acquisitionPhysics', {})
    return p.get('scatter', False) and (any(p.get(k) for k in ('randoms','rateEffects','tof','crystalVariation','empiricalDetector')) or (s.get('sourceEffectsVersion',0)>=289 and p.get('nonCollinearity')))


def isotropic(rng, n):
    z = rng.uniform(-1, 1, n)
    phi = rng.uniform(0, 2*np.pi, n)
    radial = np.sqrt(1-z*z)
    return np.column_stack((radial*np.cos(phi), radial*np.sin(phi), z))


def compton(rng, energy, direction):
    """Rejection sampling of dσ/dΩ with the forward Klein–Nishina value as envelope."""
    remaining = np.arange(len(energy))
    cosine = np.empty(len(energy))
    while remaining.size:
        trial = rng.uniform(-1,1,len(remaining))
        ratio = 1/(1+energy[remaining]/511*(1-trial))
        accept = 2*rng.random(len(trial)) < ratio*ratio*(ratio+1/ratio-1+trial*trial)
        cosine[remaining[accept]] = trial[accept]
        remaining = remaining[~accept]
    ref = np.zeros_like(direction)
    ref[:,2] = 1
    ref[np.abs(direction[:,2])>.9] = [1,0,0]
    u = np.cross(direction,ref)
    u /= np.linalg.norm(u,axis=1)[:,None]
    v = np.cross(direction,u)
    phi = rng.uniform(0,2*np.pi,len(energy))
    unit = cosine[:,None]*direction + np.sqrt(1-cosine*cosine)[:,None]*(np.cos(phi)[:,None]*u+np.sin(phi)[:,None]*v)
    return physics.compton_energy(energy,cosine), unit


def total_kn(energy):
    x = energy/511
    t = 1+2*x
    return 2*np.pi*(2.8179403262e-12)**2*((1+x)/x**2*(2*(1+x)/t-np.log1p(2*x)/x)+np.log1p(2*x)/(2*x)-(1+3*x)/t**2)


def propagate(rng, medium, source, directions, majorant):
    pos=source.copy(); unit=directions.copy(); size=len(pos)
    energy=np.full(size,511.); order=np.zeros(size,np.int8); length=np.zeros(size)
    alive=np.ones(size,bool); moving=np.arange(size)
    while moving.size and majorant>0:
        p=pos[moving]; u=unit[moving]
        distance=np.full_like(u,np.inf)
        np.divide(np.where(u>0,medium.high,medium.low)-p,u,out=distance,where=u!=0)
        exit_at=distance.min(axis=1)
        step=rng.exponential(1/majorant,len(moving))
        inside=step<exit_at
        # Retain the last in-grid vertex; detector intersection adds the final free flight.
        hit=moving[inside]; step=step[inside]
        if not hit.size: break
        pos[hit]+=unit[hit]*step[:,None]; length[hit]+=step
        voxel=np.clip(((pos[hit]-medium.low)/medium.spacing).astype(int),0,medium.dims-1)
        material=medium.index[voxel[:,2],voxel[:,1],voxel[:,0]]
        mu=np.zeros(len(hit))
        for m in np.unique(material[material>=0]):
            take=material==m
            mu[take]=np.interp(np.log(energy[hit[take]]),np.log(medium.energy),medium.mu[m])
        draw=rng.random(len(hit))*majorant
        real=draw<mu
        incoherent=medium.ne[np.maximum(material,0)]*total_kn(energy[hit])
        scatter=real & (draw<incoherent) & (order[hit]<2)
        alive[hit[real & ~scatter]]=False
        indices=hit[scatter]
        energy[indices],unit[indices]=compton(rng,energy[indices],unit[indices])
        order[indices]+=1
        moving=hit[alive[hit]]
    return pos,unit,energy,order,length,alive


def nearest(axis,x):
    right=np.minimum(np.searchsorted(axis,x),len(axis)-1); left=np.maximum(right-1,0)
    return np.where(np.abs(x-axis[left])<=np.abs(x-axis[right]),left,right)


class Detector:
    def __init__(self,op,s,c):
        from miphys_scatter_pipeline_v94 import response_model
        from miphys_empirical_detector_v109 import descriptor
        self.c=c;self.s=s
        self.blur=response_model(s)['settings']
        self.response=psf.Response.load(op.root,psf.freeze(dict(tangentialFwhmMm=0,axialFwhmMm=0)))
        self.empirical=descriptor(s);self.directional=None
        if self.empirical and s['scatterModel']['settings'].get('mcEnergyApproximation')!=1:
            raise ValueError('Choose the explicit scattered-energy approximation in Object scatter settings')
        if self.empirical and self.empirical['mode']=='directional-v111':
            from miphys_directional_detector_v111 import Table
            self.directional=Table(self.empirical,c)
            self.peak=max(cell['acceptance'] for cell in self.empirical['cells'])
        self.window=s['scatterModel']['energyWindowKeV'];self.res=s['scatterModel']['energyResolutionFwhmPercentAt511']
        self.axes=[]
        for face,group in enumerate(self.response.groups):
            normal=c['boreNormals'][face]; tangent=np.array([-normal[1],normal[0],0])
            xyz=c['centers'][group]; z=np.unique(xyz[:,2]); t=xyz[::len(z)]@tangent
            self.axes.append((normal,tangent,t,z,group))
        self.crystals=None;self.efficiency=None;self.spectra=None
        if s.get('crystalModel'):
            from miphys_crystals_v107 import state
            self.crystals=state(op,s)
        if s.get('energyEfficiencyModel'):
            from miphys_energy_efficiency_v95 import operator,validate
            self.efficiency=operator(s)
            if self.crystals is not None:
                model=json.loads(Path(s['energyEfficiencyModel']['path']).read_text())
                self.spectra=validate(model).cumsum(axis=-1)
                self.spectra[...,-1]=1.

    def intercept(self,p,u,alive):
        c=self.c; idx=np.full(len(p),-1,int); steps=np.full(len(p),np.inf); entry=np.zeros((len(p),2))
        depth=c['crystalSizeMm'][2];plane=c['boreRadius']+(0 if self.directional else depth/2)
        for normal,tangent,ts,zs,group in self.axes:
            cos=u@normal; dist=np.full(len(p),np.inf)
            np.divide(plane-p@normal,cos,out=dist,where=cos>1.e-12)
            rows=np.flatnonzero(alive & (dist>=0) & (dist<steps))
            if not len(rows): continue
            at=p[rows]+dist[rows,None]*u[rows]; t=at@tangent; z=at[:,2]
            it=nearest(ts,t); iz=nearest(zs,z); du=t-ts[it]; dv=z-zs[iz]
            keep=(abs(du)<=c['crystalSizeMm'][0]/2)&(abs(dv)<=c['crystalSizeMm'][1]/2)
            k=rows[keep];idx[k]=group[it[keep]*len(zs)+iz[keep]];steps[k]=dist[k]
            entry[k,0]=du[keep];entry[k,1]=dv[keep]
        return idx,steps,entry

    def gain_spectrum(self,rng,E,u,n,gain):
        from miphys_energy_efficiency_v95 import ENERGIES,COSINES,AZIMUTHS
        # Stochastically interpolate folded spectrum nodes, including the zero and full-energy atoms.
        def node(axis,x):
            hi=np.clip(np.searchsorted(axis,x),1,len(axis)-1);lo=hi-1
            return np.where(rng.random(len(x))<np.clip((x-axis[lo])/(axis[hi]-axis[lo]),0,1),hi,lo)
        tangent=np.stack((-n[:,1],n[:,0],np.zeros(len(n))),axis=1)
        a=node(ENERGIES,E);b=node(COSINES,(u*n).sum(1));h=node(AZIMUTHS,np.arctan2(abs(u[:,2]),abs((u*tangent).sum(1))))
        deposit=np.empty(len(E));bins=self.spectra.shape[-1]-2
        for start in range(0,len(E),512):
            sl=slice(start,start+512);cdf=self.spectra[a[sl],b[sl],h[sl]]
            ix=(cdf<rng.random((len(cdf),1))).sum(axis=1)
            fraction=np.where(ix==0,0,np.where(ix==bins+1,1,(ix-.5)/bins))
            deposit[sl]=ENERGIES[a[sl]]*fraction
        return gain_window(deposit,gain,self.window,self.res)

    def read(self,rng,track,intersection):
        p,u,energy,order,length,alive=track
        incident,flight,entry=intersection;dest=incident.copy();w=np.zeros(len(p))
        rows=np.flatnonzero(incident>=0); ids=incident[rows];E=energy[rows]
        normal=self.c['boreNormals'][self.c['blocks'][ids]]
        if self.empirical:
            baseline=physics.energy_acceptance(511.,self.window,self.res)
            relative=physics.energy_acceptance(E,self.window,self.res)/baseline
            # Keep the measured conditional assignment at 511; window-ratio scaling is opt-in.
            if self.directional:
                for k,h in enumerate(rows):
                    dist=self.directional.lookup(ids[k],u[h],entry[h]);mass=sum(dist.values())
                    if mass>0:
                        dest[h]=rng.choice(list(dist),p=np.array(list(dist.values()))/mass)
                        if self.crystals is None:w[h]=min(1.,mass*relative[k])
                        else:
                            efficiency,gains,_=self.crystals;j=dest[h]
                            # #11 transfer is separable at 511 keV (so an independent singles calibration applies).
                            gained=gain_window(E[k:k+1],gains[j:j+1],self.window,self.res)[0]/baseline
                            if E[k]==511.:w[h]=efficiency[j]*mass*min(1/self.peak,gained)
                            else:w[h]=efficiency[j]*min(1.,mass*gained)
            else:
                m=self.empirical; kernel=m['kernel']; probability=np.array([v['probability'] for v in kernel])
                offset=np.array([v['offset'] for v in kernel])[rng.choice(len(kernel),len(ids),p=probability/probability.sum())]
                f=self.c['blocks'][ids]+offset[:,0];local=self.response.local[ids]
                t=local//m['axial']+offset[:,1];z=local%m['axial']+offset[:,2]
                if m['geometry']['type']=='ring': f%=m['faces']
                ok=(f>=0)&(f<m['faces'])&(t>=0)&(t<m['tangential'])&(z>=0)&(z<m['axial'])
                dest[rows[~ok]]=-1;dest[rows[ok]]=(f[ok]*m['tangential']+t[ok])*m['axial']+z[ok]
                kept=rows[ok]
                if self.crystals is None:
                    w[kept]=np.minimum(1.,probability.sum()*relative[ok])
                else:
                    efficiency,gains,_=self.crystals
                    channel=dest[kept]
                    ratio=gain_window(E[ok],gains[channel],self.window,self.res)/baseline
                    w[kept]=efficiency[channel]*np.minimum(1.,probability.sum()*ratio)
        else:
            if self.crystals is not None:
                efficiency,gains,enabled=self.crystals
                prob=self.gain_spectrum(rng,E,u[rows],normal,gains[ids]) if self.spectra is not None else gain_window(E,gains[ids],self.window,self.res)
                prob*=efficiency[ids]
            elif self.efficiency:
                prob=self.efficiency.probability(E,u[rows],normal)
            else:
                prob=physics.energy_acceptance(E,self.window,self.res)/physics.energy_acceptance(511.,self.window,self.res)
            w[rows]=prob
            if self.s.get('detectorPsfModel'):
                # Nearest centre after Gaussian displacement gives the same integrated
                # midpoint-bin probabilities as the native PSF, including edge tails.
                for face in np.unique(self.c['blocks'][ids]):
                    take=rows[self.c['blocks'][ids]==face]
                    _,_,ts,zs,group=self.axes[face]
                    t,z=divmod(self.response.local[incident[take]],len(zs))
                    sigma=math.sqrt(8*math.log(2))
                    measured_t=nearest(ts,ts[t]+rng.normal(size=len(t))*self.blur['tangentialFwhmMm']/sigma)
                    measured_z=nearest(zs,zs[z]+rng.normal(size=len(t))*self.blur['axialFwhmMm']/sigma)
                    dest[take]=group[measured_t*len(zs)+measured_z]
            if self.crystals is not None:w[rows]*=self.crystals[2][dest[rows]]
        if self.directional and self.s.get('matchedScatterVersion')==1:
            # Same cyclic tangential and axial crop used by matched #12 singles.
            table=self.directional
            source=incident[rows];target=dest[rows]
            dt=(target//table.nz-source//table.nz)%(table.nf*table.nt)
            outside=(np.minimum(dt,table.nf*table.nt-dt)>4)|(np.abs(target%table.nz-source%table.nz)>4)
            w[rows[outside]]=0.
        return incident,dest,w,order,length+flight


def gain_window(energy,gain,window,resolution):
    # Gain scales the already blurred energy, matching the primary crystal model.
    e=np.asarray(energy);positive=e>0;result=np.zeros_like(e,float)
    result[positive]=physics.energy_acceptance(e[positive],np.asarray(window)[:,None]/gain[positive],resolution)
    return result


def accepted_pairs(c,cfg,a,b):
    xyz=c['centers'][b]-c['centers'][a];trans=np.hypot(xyz[:,0],xyz[:,1])
    rule=c['rule'];angle=cfg['maxObliquityDeg']
    if rule['mode']!='ring-difference': angle=min(angle,rule['maxAngleDeg'])
    keep=(trans>0)&(c['blocks'][a]!=c['blocks'][b])
    if angle<90:keep&=abs(xyz[:,2])<=trans*np.tan(np.deg2rad(angle))+1.e-10
    limits=[x for x in (cfg.get('maxRingDifference'),rule['maxRingDifference'] if rule['mode']!='pair-angle' else None) if x is not None]
    if limits:keep&=abs(c['rings'][a]-c['rings'][b])<=min(limits)
    if c['excluded']:
        n=len(c['ids']);keys=np.minimum(a,b)*n+np.maximum(a,b)
        keep&=~np.isin(keys,[min(x,y)*n+max(x,y) for x,y in c['excluded']])
    return keep


class Sampler:
    def __init__(self,root,s,cache,*,prepared=None):
        from miphys_siddon_part1 import scanner
        from miphys_scatter_pipeline_v94 import validate_domain
        from types import SimpleNamespace
        self.s=s;self.root=Path(root);cache=Path(cache)
        manifest = prepared['manifest'] if prepared else json.loads((cache/'manifest.json').read_text())
        self.cfg=manifest['configuration']
        d=s['scatterModel'];self.opt=physics.settings(d['settings'])
        validate_domain(s,self.cfg)
        if d['crossSectionsSha256']!=psf.digest(Path(__file__).with_name('miphys_scatter_xsections_v94.json')):
            raise ValueError('Frozen scatter cross sections differ')
        material=Path(d['materialMap']['path'])
        if prepared:
            q = prepared['activity']
            labels = prepared['labels']
            if hashlib.sha256(labels).hexdigest() != d['materialMap']['sha256']:
                raise ValueError('Scatter material checksum mismatch')
        else:
            if psf.digest(material)!=d['materialMap']['sha256']:raise ValueError('Scatter material checksum mismatch')
            source=next(self.root/file for file in ['annihilation-source.npy','truth.npy'] if arrays.exists(self.root/file))
            q=arrays.load(source,mmap_mode='r')
            labels=np.memmap(material,mode='r',dtype='<u2')
        self.medium=physics.Medium(self.cfg,labels,d['materials'],q)
        self.majorant=float(np.max(self.medium.mu))
        self.vox=np.flatnonzero(q.ravel()>0)
        self.cdf=np.cumsum(q.ravel()[self.vox],dtype=float)
        if not self.vox.size:raise ValueError('Empty scatter source')
        self.amount=self.cdf[-1]*np.prod(self.medium.spacing)
        self.scanner=scanner(s['experiment'] if prepared else self.root/'scatter-v123/scene.json')
        self.scanner['rule']=manifest['scannerAcceptance']
        lut={k:i for i,k in enumerate(self.scanner['ids'])}
        self.scanner['excluded']=[[lut[a],lut[b]] for a,b in self.scanner['rule']['excludedPairs']]
        self.detector=Detector(SimpleNamespace(root=cache),s,self.scanner)

        self.opening=None
        if (self.detector.empirical or s.get('sourceEffectsVersion',0)>=289) and s['acquisitionPhysics'].get('nonCollinearity'):
            from miphys_gaussian_noncollinearity_v82 import descriptor,mixture_components
            from miphys_noncollinearity_physics_v75 import quadrature
            model=s['nonCollinearityModel'];field=model['materialMap'];file=Path(field['path'])
            if prepared:
                self.opening_labels = prepared['opening']
                if self.opening_labels.size != q.size or hashlib.sha256(self.opening_labels).hexdigest() != field['sha256']:
                    raise ValueError('Invalid annihilation material map for scatter')
            else:
                if arrays.size(file)!=2*q.size or psf.digest(file)!=field['sha256']:raise ValueError('Invalid annihilation material map for scatter')
                self.opening_labels=np.memmap(file,mode='r',dtype='<u2')
            self.opening={}
            if descriptor(s):
                for label,k in model['kernels'].items():
                    mixture=mixture_components(k,model['contract'])
                    self.opening[int(label)]=('gaussian',np.deg2rad([x['angularFwhmDeg'] for x in mixture])/np.sqrt(8*np.log(2)),[x['weight'] for x in mixture])
            else:
                for mat in model['materials']:
                    kernel=quadrature(mat,model['integration']['radial'],model['integration']['azimuth'])
                    self.opening[mat['label']]=('angular',kernel['anglesRad'],kernel['weights'])

    def partner(self,rng,u,vox):
        if self.opening is None:return -u
        labels=self.opening_labels[vox];angle=np.zeros(len(u))
        for label in np.unique(labels):
            if int(label) not in self.opening:raise ValueError('Missing scatter emission angular law for annihilation material '+str(label))
            mode,values,weights=self.opening[int(label)];take=labels==label
            value=rng.choice(values,int(take.sum()),p=weights)
            angle[take]=rng.rayleigh(value) if mode=='gaussian' else value
        ref=np.zeros_like(u);ref[:,2]=1.;ref[np.abs(u[:,2])>.9]=[1.,0.,0.]
        v=np.cross(u,ref);v/=np.linalg.norm(v,axis=1)[:,None]
        phi=rng.uniform(0,2*np.pi,len(u))
        return -u*np.cos(angle)[:,None]+np.sin(angle)[:,None]*(v*np.cos(phi)[:,None]+np.cross(u,v)*np.sin(phi)[:,None])

    def sample(self,batch):
        opt=self.opt; n=min(BATCH,opt['coupledHistories']-batch*BATCH)
        rng=np.random.Generator(np.random.Philox(np.random.SeedSequence([123,opt['seed'],batch])))
        vox=self.vox[np.searchsorted(self.cdf,rng.random(n)*self.cdf[-1],side='right')]
        xyz=np.array(np.unravel_index(vox,self.medium.index.shape)).T[:,::-1]
        source=self.medium.low+(xyz+rng.random((n,3)))*self.medium.spacing
        u=isotropic(rng,n)
        tracks=[propagate(rng,self.medium,source,v,self.majorant) for v in (u,self.partner(rng,u,vox))]
        intersections=[self.detector.intercept(track[0],track[1],track[5]) for track in tracks]
        if self.detector.empirical and not self.s.get('randomsModel'):
            # Directional coverage is required only for incident pairs entering the scatter estimate.
            total=tracks[0][3]+tracks[1][3]
            a=intersections[0][0];b=intersections[1][0]
            paired=(a>=0)&(b>=0)&(total>0)&(total<=2)
            ids=np.flatnonzero(paired)
            paired[ids]=accepted_pairs(self.scanner,self.cfg,a[ids],b[ids])
            a[~paired]=-1;b[~paired]=-1
        hits=[self.detector.read(rng,track,hit) for track,hit in zip(tracks,intersections)]
        singles=np.zeros(len(self.scanner['ids']));scale=self.amount/opt['coupledHistories']
        for _,dest,w,order,_ in hits:
            keep=(order>0)&(dest>=0)&(w>0)
            if not self.detector.empirical or self.s.get('randomsModel'):np.add.at(singles,dest[keep],w[keep]*scale)
        ia,a,wa,oa,la=hits[0];ib,b,wb,ob,lb=hits[1]
        order=oa+ob; kept=np.flatnonzero((wa>0)&(wb>0)&(a>=0)&(b>=0)&(order>0)&(order<=2))
        c=self.scanner
        kept=kept[accepted_pairs(c,self.cfg,ia[kept],ib[kept]) & (c['blocks'][a[kept]]!=c['blocks'][b[kept]])]
        a=a[kept];b=b[kept];sign=np.where(a<b,1.,-1.)
        e=np.empty(len(kept),EVENT)
        e['first']=np.minimum(a,b);e['second']=np.maximum(a,b);e['order']=order[kept]
        e['dt']=sign*(la[kept]-lb[kept])/C_MM_PS;e['weight']=scale*wa[kept]*wb[kept]
        return singles,e,np.count_nonzero((oa[kept]==1)&(ob[kept]==1)),e['weight'][(oa[kept]==1)&(ob[kept]==1)].sum()


def worker_init(root,cache):
    global SAMPLER
    root=Path(root);SAMPLER=Sampler(root,json.loads((root/'request.json').read_text()),cache)


def worker(batch):
    folder=SAMPLER.root/'scatter-v123/shards'
    single,event,both,both_weight=SAMPLER.sample(batch)
    idx=np.flatnonzero(single);tmp=folder/('%06d.tmp.npz'%batch);path=folder/('%06d.npz'%batch)
    np.savez(tmp,indices=idx,singles=single[idx],events=event,both=both,bothWeight=both_weight)
    arrays.replace(tmp,path)


def rank(root,job,rank_id,ranks):
    batches=range(rank_id,job['batches'],ranks)
    if not len(batches):return
    with futures.ProcessPoolExecutor(max_workers=min(len(batches),job['workers']),initializer=worker_init,initargs=(root,job['cache'])) as pool:
        for completed,_ in enumerate(pool.map(worker,batches),1):
            atomic(Path(root)/'scatter-v123'/('rank-%d.json'%rank_id),dict(completed=completed,total=len(batches)))
            if ranks==1:
                atomic(Path(root)/'progress.json',dict(stage='Sampling object-scatter histories',batchesDone=completed,batchesTotal=len(batches),updatedAt=time.time()))


@progress_io.stage('Coupled object scatter')
@arrays.transaction
def acquisition(root,s,op,workers):
    from miphys_intrinsic_pipeline_v93 import acquisition as primary_acquisition,detector_model
    from miphys_scatter_pipeline_v94 import receipt,save_array
    import shutil
    root=Path(root);model=s['scatterModel'];opt=physics.settings(model['settings'])
    if not s['acquisitionPhysics'].get('attenuation') or s['response']!='geometric-density-v1':raise ValueError('Coupled scatter requires attenuation and a geometric projector')
    if s.get('crystalCalibration'):raise ValueError('Object scatter cannot be used in an independent crystal calibration')
    folder=root/'scatter-v123';folder.mkdir(exist_ok=True)
    for sub in ['shards','pairs']:(folder/sub).mkdir(exist_ok=True)
    atomic(folder/'scene.json',s['experiment'])
    # A successful restart regenerates its deterministic batches and never adds to previous scatter.
    count=opt['coupledHistories'];batches=math.ceil(count/BATCH)
    cfg=op.manifest['configuration'];voxels=math.prod(cfg['grid'])
    worker_bytes=voxels*64+128*2**20
    budget=int(s.get('memoryGbPerNode',128)*2**30*.35)
    if worker_bytes>budget:raise MemoryError('Increase node memory for scatter source and material arrays')
    if count*(2*EVENT.itemsize+16)>budget:raise MemoryError('Reduce scatter histories or increase node memory for reduction')
    job=dict(cache=str(op.root),batches=batches,workers=min(workers,8,max(1,budget//worker_bytes)))
    atomic(folder/'job.json',job)
    report=lambda x:atomic(root/'progress.json',{**x,'updatedAt':time.time()})
    report(dict(stage='Sampling object-scatter histories',histories=count,batches=batches))
    for status in folder.glob('rank-*.json'):status.unlink()
    nodes=min(int(s.get('nodes',1)),batches)
    if nodes>1:
        with (folder/'workers.log').open('a') as log:
            command=native_runtime.rank_command(Path(__file__).resolve(),['--rank',str(root)],nodes,workers,exclusive=False,cpu_bind=False,unbuffered=False)
            with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=native_runtime.child_environment()) as proc:
                while proc.poll() is None:
                    completed=sum(json.loads(p.read_text())['completed'] for p in folder.glob('rank-*.json'))
                    report(dict(stage='Sampling object-scatter histories',batchesDone=completed,batchesTotal=batches,updatedAt=time.time()))
                    try:proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:pass
                if proc.returncode:raise RuntimeError('Scatter history worker failed. See scatter-v123/workers.log.')
    else:rank(root,job,0,1)
    response=psf.Response.load(op.root,detector_model(s));singles=np.zeros(len(response.ids));blocks={};both_weight=0.;both_hits=0
    for i in range(batches):
        with arrays.load(folder/'shards'/('%06d.npz'%i),allow_pickle=False) as shard:
            singles[shard['indices']]+=shard['singles'];events=shard['events']
            both_weight+=float(shard['bothWeight']);both_hits+=int(shard['both'])
        key=response.group[events['first']]*len(response.groups)+response.group[events['second']]
        indices=np.argsort(key,kind='stable')
        for group in np.split(indices,np.flatnonzero(np.diff(key[indices]))+1) if len(indices) else []:
            face=divmod(int(key[group[0]]),len(response.groups))
            blocks.setdefault(face,[]).append(events[group])
    singles_sha=None
    if not s.get('empiricalDetectorModel') or s.get('randomsModel'):
        save_array(folder/'singles.npy',singles)
        singles_sha=psf.digest(folder/'singles.npy')
    primary_acquisition(root,s,op)
    measured=root/'detector-readout';meta=psf.inventory(measured,response.model);original={tuple(v['faces']):v for v in meta['blocks']}
    sums=np.zeros(3);squared=np.zeros(2);samples=np.zeros(2,int);receipts=[];entries=[]
    for a,b in sorted(set(blocks)|set(original)):
        name=psf.block_name(a,b);shape=(len(response.groups[a]),len(response.groups[b]))
        x=arrays.load(measured/name) if (a,b) in original else np.zeros(shape)
        sums[0]+=x.sum()
        if (a,b) in blocks:
            e=np.concatenate(blocks.pop((a,b)))
            e['first']=response.local[e['first']];e['second']=response.local[e['second']]
            save_array(folder/'pairs'/name,e)
            entries.append(dict(faces=[a,b],file=name,shape=list(shape),sha256=psf.digest(folder/'pairs'/name)))
            if s.get('matchedScatterVersion')==1:
                entries[-1]['dataSha256']=hashlib.sha256(e).hexdigest()
            np.add.at(x,(e['first'],e['second']),e['weight'])
            for order in [1,2]:
                which=e['order']==order;weights=e['weight'][which];sums[order]+=weights.sum();squared[order-1]+=weights@weights;samples[order-1]+=which.sum()
        save_array(measured/name,x);receipts.append(receipt(measured,a,b))
    identity=hashlib.sha256(json.dumps(dict(contract=CONTRACT,request=psf.digest(root/'request.json'),pairs=entries,singles=singles_sha),sort_keys=True).encode()).hexdigest()
    meta.update(blocks=receipts,identity=identity,inputSum=float(sums.sum()),outputSum=float(sums.sum()))
    atomic(measured/'blocks.json',meta)
    atomic(folder/'inventory.json',dict(identity=identity,entries=entries,singlesSha256=singles_sha))
    audit=dict(contract=CONTRACT,identity=identity,inventorySha256=psf.digest(folder/'inventory.json'),settings=opt,primarySum=sums[0],singleSum=sums[1],doubleSum=sums[2],doubleSamePhotonSum=sums[2]-both_weight,doubleBothPhotonsSum=both_weight,scatterFraction=float(sums[1:].sum()/sums.sum()) if sums.sum() else 0,acceptedSamplePairs=samples.tolist(),bothPhotonsScatteredSamples=both_hits,histories=count,nodes=nodes,workersPerNode=job['workers'],singlesRatePerUnitPositronYield=singles.sum(),correction='fixed simulated scatter estimate from known activity and materials, optionally split by scattered path timing',mcEnergyApproximation=bool(s.get('empiricalDetectorModel')),limitations=['sampled first and second Compton orders; independent seeds and larger histories needed to assess integration noise','free-electron redistribution with scattering probability capped by tabulated total attenuation','antiparallel emission; neglected Rayleigh, higher orders and DOI timing'])
    if (s.get('empiricalDetectorModel') or s.get('sourceEffectsVersion',0)>=289) and s['acquisitionPhysics'].get('nonCollinearity'):
        emission=s['nonCollinearityModel']
        audit['emissionOpening']=dict(method=emission.get('method','full-angular-v75'),
                                      materialMapSha256=emission['materialMap']['sha256'],location='annihilation voxel')
        audit['limitations'][-1]='Annihilation opening sampled from selected material angular law; Rayleigh photon scatter, higher scatter orders and DOI timing omitted.'
    audit['integrationStandardErrorByOrder']=[float(np.sqrt(max(0,(count*squared[k]-sums[k+1]**2)/(count-1)))) if samples[k]>0 else None for k in range(2)]
    if s.get('empiricalDetectorModel'):
        if not singles_sha:audit.pop('singlesRatePerUnitPositronYield')
        if s.get('crystalModel'):audit['mcCrystalGainMethod']=s['crystalModel']['mcGainMethod']
        audit['limitations'].append('Scattered photon acceptance uses the Gaussian full-energy window ratio relative to 511 keV; conditional crystal migration is held at its characterized 511 keV value.')
    if s.get('matchedScatterVersion')==1:
        d=s['mergedProjectorV286']
        audit.update(matchedScatterVersion=1,geometrySha256=d['geometryManifestSha256'],responseSha256=d.get('responseManifestSha256'))
    atomic(root/'scatter-report.json',audit)
    arrays.remove_tree(folder/'shards')


class Background:
    def __init__(self,root,model):
        self.root=Path(root);folder=self.root/'scatter-v123'
        self.audit=json.loads((self.root/'scatter-report.json').read_text())
        if self.audit['contract']!=CONTRACT or psf.digest(folder/'inventory.json')!=self.audit['inventorySha256']:raise ValueError('Scatter inventory checksum mismatch')
        inv=json.loads((folder/'inventory.json').read_text());meta=psf.inventory(self.root/'detector-readout',model)
        if inv['identity']!=self.audit['identity'] or meta.get('identity')!=inv['identity']:raise ValueError('Scatter readout identity mismatch')
        if inv['singlesSha256'] and psf.digest(folder/'singles.npy')!=inv['singlesSha256']:raise ValueError('Scattered singles checksum mismatch')
        self.shapes={tuple(v['faces']):tuple(v['shape']) for v in meta['blocks']};self.paths={}
        for v in inv['entries']:
            pair=tuple(v['faces']);path=folder/'pairs'/psf.block_name(*pair)
            if tuple(v['shape'])!=self.shapes.get(pair) or v['file']!=path.name or psf.digest(path)!=v['sha256']:raise ValueError('Scatter pair checksum or topology mismatch')
            self.paths[pair]=path
        self.tof=json.loads((self.root/'request.json').read_text()).get('tofModel')
        if self.tof:
            from miphys_tof_v106 import edges
            self.edges=edges(self.tof);self.sigma=self.tof['settings']['timingFwhmPs']/math.sqrt(8*math.log(2))

    def plane(self,a,b,t=None,order=None):
        pair=(a,b)
        if pair not in self.paths:return 0.
        e=arrays.load(self.paths[pair],allow_pickle=False,mmap_mode='r')
        if order is not None:e=e[e['order']==order]
        weight=e['weight']
        if t is not None:
            from miphys_tof_v106 import bin_probability
            weight=weight*bin_probability(e['dt'],self.edges[t],self.edges[t+1],self.sigma)
        image=np.zeros(self.shapes[pair])
        np.add.at(image,(e['first'],e['second']),weight)
        return image


if __name__=='__main__':
    if native_runtime.launch_check(): raise SystemExit(0)
    if len(sys.argv)!=3 or sys.argv[1]!='--rank':raise SystemExit('Use --rank ACQUISITION')
    root=Path(sys.argv[2])
    rank(root,json.loads((root/'scatter-v123/job.json').read_text()),int(os.environ['SLURM_PROCID']),int(os.environ['SLURM_NTASKS']))
