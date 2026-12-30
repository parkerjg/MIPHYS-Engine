"""Non-TOF SSS + DSS probability integrals for the CURRENT material/activity grid.

Watson, Hu, Zhou, IEEE TRPMS 4 (2020) 570-584, doi:10.1109/TRPMS.2020.2990335.
Includes 1+0, 0+1, 2+0, 0+2, 1+1 collisions. Numerical quadrature, not photon
histories. Object-specific path integrals are cached only within this acquisition.
Units throughout: mm, keV, activity/mm^3; output uses the existing ideal-511-keV
primary scale, not measured detector efficiency or exposure-scaled counts.
"""
import hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.special import ndtr

CONTRACT='miphys-object-sss-dss-v94'
DEFAULTS=dict(scatterGrid=6,pairMultiplicity=8,detectorTangential=3,detectorAxial=5,seed=9401,coupledHistories=1000000,mcEnergyApproximation=0)
LIMITS=dict(scatterGrid=(2,16),pairMultiplicity=(1,64),detectorTangential=(2,16),detectorAxial=(2,24),seed=(0,2147483647),coupledHistories=(1000,50000000),mcEnergyApproximation=(0,1))

def settings(raw=None):
    if raw is None:raw={}
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS):raise ValueError('Unknown SSS+DSS setting')
    out={**DEFAULTS,**raw}
    for key,(lo,hi) in LIMITS.items():
        if type(out[key]) is not int or not lo<=out[key]<=hi:raise ValueError('Invalid scatter '+key)
    return out

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def compton_energy(energy,cosine):return energy/(1+energy/511.*(1-np.clip(cosine,-1,1)))

def klein_nishina(energy,cosine):
    """Unpolarized differential cross section per electron, mm^2/sr."""
    c=np.clip(cosine,-1,1);r=1/(1+energy/511.*(1-c))
    return .5*(2.8179403262e-12)**2*r*r*(r+1/r-(1-c*c))

def energy_acceptance(energy,window,resolution):
    e=np.asarray(energy,float);sigma=resolution/100.*np.sqrt(511.*e)/math.sqrt(8*math.log(2))
    if resolution==0:return ((e>=window[0])&(e<=window[1])).astype(float)
    lo=(window[0]-e)/sigma;hi=(window[1]-e)/sigma
    return np.where(lo>=0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))

def materials(definitions):
    table=json.loads(Path(__file__).with_name('miphys_scatter_xsections_v94.json').read_text())
    catalog=json.loads(Path(__file__).with_name('miphys_positron_range_catalog_v1.json').read_text())
    mu=[];electrons=[];labels=[]
    for spec in definitions:
        m=catalog['materials'].get(spec.get('catalogMaterial')) if 'catalogMaterial' in spec else None
        if 'catalogMaterial' in spec and m is None:raise ValueError('Unknown scatter material')
        fractions=m['mass_fractions'] if m else spec['massFractions']
        rho=m['density_g_cm3'] if m else spec['densityGcm3']
        if not np.isfinite(rho) or rho<=0 or abs(sum(fractions.values())-1)>1e-3:raise ValueError('Invalid material density/composition')
        total=np.zeros(len(table['energyKeV']));ne=0.
        for symbol,w in fractions.items():
            if w<0 or not np.isfinite(w) or symbol not in table['elements']:raise ValueError('Unsupported scatter element '+symbol)
            atom=table['elements'][symbol];w=w/sum(fractions.values())
            total+=w*np.asarray(atom['totalCm2G'])*rho/10
            ne+=w*atom['Z_over_A']*rho*6.02214076e23/1000
        labels.append(spec['label']);mu.append(total);electrons.append(ne)
    if len(set(labels))!=len(labels):raise ValueError('Duplicated material labels')
    return np.asarray(table['energyKeV']),np.asarray(mu),np.asarray(electrons),labels

class Medium:
    def __init__(self,configuration,labels,definitions,activity):
        self.cfg=configuration;self.dims=np.asarray(configuration['grid'],int)
        self.spacing=np.asarray(configuration['fovMm'])/self.dims
        self.low=np.asarray(configuration['centerMm'])-np.asarray(configuration['fovMm'])/2
        self.high=self.low+configuration['fovMm'];self.labels=np.asarray(labels).reshape(tuple(self.dims[::-1]))
        self.activity=np.asarray(activity,float)
        if self.activity.shape!=self.labels.shape or not np.isfinite(self.activity).all() or np.any(self.activity<0):raise ValueError('Invalid scatter activity grid')
        self.energy,self.mu,self.ne,ids=materials(definitions)
        lookup=np.full(65536,-1,int);lookup[ids]=np.arange(len(ids));self.index=lookup[self.labels]
        if np.any((self.labels!=65535)&(self.index<0)):raise ValueError('Undefined material label')
        if len(ids)>128:raise ValueError('Scatter supports up to 128 distinct material compositions')

    def paths(self,a,b):
        """Exact chords through piecewise-constant native material/activity cells."""
        from miphys_siddon_part1 import chords
        a=np.atleast_2d(a);b=np.atleast_2d(b);d=b-a;n=len(a)
        enter=np.zeros(n);leave=np.ones(n);valid=np.ones(n,bool)
        for k in range(3):
            moving=d[:,k]!=0;valid&=moving|((a[:,k]>=self.low[k])&(a[:,k]<self.high[k]))
            u=np.divide(self.low[k]-a[:,k],d[:,k],out=np.full(n,-np.inf),where=moving)
            v=np.divide(self.high[k]-a[:,k],d[:,k],out=np.full(n,np.inf),where=moving)
            enter=np.maximum(enter,np.minimum(u,v));leave=np.minimum(leave,np.maximum(u,v))
        valid&=leave>enter;q=np.zeros(n);tau=np.zeros((n,len(self.energy)))
        for start in range(0,n,32):
            ids=np.arange(start,min(n,start+32));ids=ids[valid[ids]]
            if not len(ids):continue
            row,vox,length=chords(a[ids],b[ids],self.dims,self.low,self.high,enter[ids],leave[ids])
            q[ids]=np.bincount(row,weights=length*self.activity.ravel()[vox],minlength=len(ids))
            mat=self.index.ravel()[vox];ok=mat>=0
            lengths=np.zeros((len(ids),len(self.mu)))
            np.add.at(lengths,(row[ok],mat[ok]),length[ok]);tau[ids]=lengths@self.mu
        return q,tau

    def points(self,grid,seed):
        """One volume-weighted point per occupied spatial cell AND material.

        Thin/low-volume materials retain their own quadrature point. Seed freezes
        within-cell jitter; refine grid and vary seed to measure quadrature error.
        """
        rng=np.random.default_rng(seed);nx,ny,nz=self.dims
        bx,by,bz=[np.unique(np.linspace(0,n,min(grid,n)+1,dtype=int)) for n in self.dims]
        pts=[];volume=[];mat=[];q=[];voxel_volume=float(np.prod(self.spacing))
        for k in range(len(bz)-1):
            for j in range(len(by)-1):
                for i in range(len(bx)-1):
                    block=self.index[bz[k]:bz[k+1],by[j]:by[j+1],bx[i]:bx[i+1]]
                    for m in np.unique(block):
                        if m<0:continue
                        choices=np.flatnonzero(block.ravel()==m);chosen=int(rng.choice(choices))
                        z,y,x=np.unravel_index(chosen,block.shape);xyz=np.array([x+bx[i],y+by[j],z+bz[k]])
                        pts.append(self.low+(xyz+rng.random(3))*self.spacing)
                        volume.append(len(choices)*voxel_volume);mat.append(m);q.append(self.activity[xyz[2],xyz[1],xyz[0]])
        if len(pts)>8192:raise ValueError('Scatter quadrature exceeds 8192 points; choose a coarser grid')
        if not pts:raise ValueError('No scattering material in the frozen grid')
        return np.asarray(pts),np.asarray(volume),np.asarray(mat),np.asarray(q)

def pair_samples(points,volume,multiplicity,seed):
    """Spatial-supercell stratification, weighted for unequal material cell volumes.
    Every ordered supercell pair is sampled; multiplicity >= N is exhaustive.
    This is an independent implementation of the published reduction principle.
    """
    n=len(points);rng=np.random.default_rng(seed);g=min(n,max(1,int(math.ceil(math.sqrt(n*multiplicity)))))
    # Morton ordering keeps contiguous groups spatially local.
    xyz=np.clip(((points-points.min(0))/np.maximum(np.ptp(points,axis=0),1e-9)*1023).astype(np.uint64),0,1023)
    key=np.zeros(n,np.uint64)
    for bit in range(10):
        for axis in range(3):key|=((xyz[:,axis]>>bit)&1)<<(3*bit+axis)
    groups=np.array_split(np.argsort(key,kind='stable'),g);pairs=[];weights=[]
    for a in groups:
        for b in groups:
            wa=volume[a];wb=volume[b]
            i=int(rng.choice(a,p=wa/wa.sum()));j=int(rng.choice(b,p=wb/wb.sum()))
            pairs.append((i,j));weights.append(wa.sum()*wb.sum())
    # Include each sampled trajectory and its reversal with half weight: exact
    # detector exchange symmetry at finite quadrature, without count doubling.
    p=np.asarray(pairs,int);w=np.asarray(weights)
    return np.vstack((p,p[:,::-1])),np.r_[w,w]/2

def interpolate_energy(tau,energy,grid):
    """Optical depth linear in log(E), bounded by explicitly tabulated energies."""
    e=np.asarray(energy);x=np.log(np.clip(e,grid[0],grid[-1]))
    pos=(x-np.log(grid[0]))/(np.log(grid[-1]/grid[0]))*(len(grid)-1)
    lo=np.minimum(pos.astype(int),len(grid)-2);f=pos-lo
    return tau[np.arange(len(e)),lo]*(1-f)+tau[np.arange(len(e)),lo+1]*f

def local_integral(mu,radius,power):
    """Sphere mean of exp(-mu*r)/r^2 (power=0), or r*exp(-mu*r)/r^2.
    The latter tends to 3/(2R), from direct radial integration; it is not 3/R.
    """
    mu=np.asarray(mu,dtype=float);radius=np.asarray(radius,dtype=float);u=mu*radius
    if power==0:
        value=np.divide(-np.expm1(-u),u,out=np.ones_like(u),where=u!=0)
        return 3/radius**2*value
    value=np.where(np.abs(u)<1e-3,.5-u/3+u*u/8-u**3/30,
                   np.divide(-np.expm1(-u)-u*np.exp(-u),u*u,out=np.full_like(u,.5),where=u!=0))
    return 3/radius*value

def prepare(medium,detectors,normals,areas,options,progress=lambda x:None):
    p,v,m,local_q=medium.points(options['scatterGrid'],options['seed'])
    pairs,pw=pair_samples(p,v,options['pairMultiplicity'],options['seed']+1);i,j=pairs.T
    delta=p[j]-p[i];distance=np.linalg.norm(delta,axis=1);same=i==j
    direction=np.divide(delta,distance[:,None],out=np.zeros_like(delta),where=distance[:,None]>0)
    # Isotropic six-axis quadrature within a same-cell spherical surrogate.
    original=np.flatnonzero(same)
    if len(original):
        keep=np.flatnonzero(~same);indices=np.r_[keep,np.repeat(original,6)]
        pairs=pairs[indices];pw=pw[indices];direction=direction[indices];distance=distance[indices]
        direction[len(keep):]=np.tile(np.r_[np.eye(3),-np.eye(3)],(len(original),1));pw[len(keep):]/=6
        i,j=pairs.T;same=i==j
    qss,tss=medium.paths(p[i],p[j]);radius=(3*v[i]/(4*np.pi))**(1/3)
    n=len(detectors);tau=[];activity=[];unit=[];geometry=[]
    for d,(D,normal,area) in enumerate(zip(detectors,normals,areas)):
        delta=D-p;r=np.linalg.norm(delta,axis=1)
        if np.any(r<1e-6):raise ValueError('Scatter material intersects detector sample')
        u=delta/r[:,None];unit.append(u);geometry.append(area*np.maximum(u@normal,0)/r**2)
        q,t=medium.paths(np.broadcast_to(D,p.shape),p);activity.append(q);tau.append(t)
        if d%8==0 or d==n-1:progress(dict(stage='SSS+DSS: caching object paths',detectorsDone=d+1,detectorsTotal=n,scatterPoints=len(p),scatterPairs=len(pairs)))
    return dict(points=p,volume=v,ne=medium.ne[m],energy=medium.energy,mu=medium.mu[m],localQ=local_q,
                pairI=i,pairJ=j,pairWeight=pw,pairDirection=direction,pairDistance=distance,pairSame=same,
                pairRadius=radius,pairQ=qss,pairTau=tss,detectorQ=np.asarray(activity),
                detectorTau=np.asarray(tau),detectorNormals=np.asarray(normals),detectorUnit=np.asarray(unit),detectorGeometry=np.asarray(geometry))

def evaluate(data,A,B,window,resolution,efficiency=None):
    """Single, 2+0/0+2 and 1+1 contributions for one sampled detector pair."""
    d=data;grid=d['energy'];uA=d['detectorUnit'][A];uB=d['detectorUnit'][B]
    ga=d['detectorGeometry'][A];gb=d['detectorGeometry'][B];ta=d['detectorTau'][A];tb=d['detectorTau'][B]
    qa=d['detectorQ'][A];qb=d['detectorQ'][B];normal=energy_acceptance(511.,window,resolution)
    if normal<=0:raise ValueError('Energy window must accept 511 keV')
    accept=lambda e:energy_acceptance(e,window,resolution)/normal
    c=-np.einsum('ij,ij->i',uA,uB);e=compton_energy(511.,c)
    if efficiency is None:
        ab=ba=accept(e)
    else:
        a511=efficiency.probability(511.,uA,d['detectorNormals'][A]);b511=efficiency.probability(511.,uB,d['detectorNormals'][B])
        ab=a511*efficiency.probability(e,uB,d['detectorNormals'][B]);ba=b511*efficiency.probability(e,uA,d['detectorNormals'][A])
    single=np.sum(d['volume']*d['ne']*klein_nishina(511.,c)*ga*gb/(2*np.pi)*
                  (qa*np.exp(-ta[:,-1]-interpolate_energy(tb,e,grid))*ab+qb*np.exp(-tb[:,-1]-interpolate_energy(ta,e,grid))*ba))
    i=d['pairI'];j=d['pairJ'];u=d['pairDirection'];same=d['pairSame'];R=d['pairRadius']
    c1=-np.einsum('ij,ij->i',uA[i],u);c2=np.einsum('ij,ij->i',uB[j],u)
    e1=compton_energy(511.,c1);e2=compton_energy(511.,c2);e12=compton_energy(e1,c2)
    kn1=klein_nishina(511.,c1);kn2=klein_nishina(511.,c2)
    common=d['pairWeight']*d['ne'][i]*d['ne'][j]*ga[i]*gb[j]/(2*np.pi)
    inv=np.divide(1,d['pairDistance']**2,out=np.zeros_like(R),where=~same)
    def bridge(e):
        result=inv*np.exp(-interpolate_energy(d['pairTau'],e,grid))
        result[same]=local_integral(interpolate_energy(d['mu'][i[same]],e[same],grid),R[same],0)
        return result
    if efficiency is None:
        w20=w02=accept(e12);w11=accept(e1)*accept(e2)
    else:
        w20=a511[i]*efficiency.probability(e12,uB[j],d['detectorNormals'][B])
        w02=b511[j]*efficiency.probability(e12,uA[i],d['detectorNormals'][A])
        w11=efficiency.probability(e1,uA[i],d['detectorNormals'][A])*efficiency.probability(e2,uB[j],d['detectorNormals'][B])
    t20=qa[i]*np.exp(-ta[i,-1]-interpolate_energy(tb[j],e12,grid))*bridge(e1)*kn1*klein_nishina(e1,c2)*w20
    t02=qb[j]*np.exp(-tb[j,-1]-interpolate_energy(ta[i],e12,grid))*bridge(e2)*kn2*klein_nishina(e2,c1)*w02
    source=d['pairQ']*inv*np.exp(-d['pairTau'][:,-1])
    source[same]=d['localQ'][i[same]]*local_integral(d['mu'][i[same],-1],R[same],1)
    t11=source*np.exp(-interpolate_energy(ta[i],e1,grid)-interpolate_energy(tb[j],e2,grid))*kn1*kn2*w11
    result=np.array([single,np.sum(common*(t20+t02)),np.sum(common*t11)])
    if not np.isfinite(result).all() or np.any(result<0):raise ValueError('Invalid SSS/DSS probability integral')
    return result
