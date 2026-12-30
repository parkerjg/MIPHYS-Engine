"""Deterministic two-photon finite-detector response in curved coordinates.

The integration curves are loci of possible annihilation vertices, NOT curved
photon trajectories. Each photon travels straight from its vertex to a detector.
For fixed opening deficit delta, endpoints a,b, and transverse azimuth, the
vertices lie on a circular arc. Grid crossings are analytic quadratic roots.
The change-of-variables Jacobian recovers the collinear phase-space factor as
delta -> 0. This avoids voxel-center sampling of a very narrow angular density.
"""
import numpy as np
from functools import lru_cache

class MaterialSupport:
    """Exact voxel label selection; no source/activity-dependent clipping."""
    def __init__(self,labels,label,cfg):
        self.labels=np.asarray(labels).reshape(-1)
        self.label=int(label)
        if not 0<=self.label<=65535 or self.labels.dtype!=np.dtype('<u2') or not self.labels.flags.c_contiguous or len(self.labels)!=int(np.prod(cfg['grid'])):raise ValueError('Invalid material support map')
        ids=np.flatnonzero(self.labels==self.label);self.empty=len(ids)==0
        self.low=self.high=None
        if not self.empty:
            nx,ny,nz=map(int,cfg['grid']);spacing=np.asarray(cfg['fovMm'])/cfg['grid'];origin=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2
            indices=(ids%nx,(ids//nx)%ny,ids//(nx*ny))
            # Envelope rejection only; integration retains its original grid cuts.
            # Guard matches/exceeds the root acceptance tolerance in the kernel.
            guard=1e-7+64*np.finfo(float).eps*max(1.,np.max(np.abs(origin)),np.max(np.abs(cfg['fovMm'])))
            self.low=origin+np.array([x.min() for x in indices])*spacing-guard
            self.high=origin+np.array([x.max()+1 for x in indices])*spacing+guard

@lru_cache(maxsize=8)
def cached_material_support(path,sha256,label,grid,fov,center):
    # The caller verifies the immutable map hash when preparing the context.
    labels=np.memmap(path,dtype='<u2',mode='r')
    return MaterialSupport(labels,label,dict(grid=list(grid),fovMm=list(fov),centerMm=list(center)))

def rho_at(l,D,delta):
    c=D/np.tan(delta)
    return 2*l*(D-l)/(np.sqrt(c*c+4*l*(D-l))+c)

def crossings(a,u,e,D,delta,normals,offsets):
    """Every intersection of the vertex arc with a list of planes."""
    normals=np.asarray(normals);h=np.asarray(offsets)-normals@a
    U=normals@u;E=normals@e;c=D/np.tan(delta)
    A=U*U+E*E;B=-2*h*U-c*E*U-D*E*E;C=h*h+c*E*h
    roots=[]
    straight=np.abs(E)<1e-14
    good=straight&(np.abs(U)>1e-14)
    roots.extend((h[good]/U[good]).tolist())
    good=(~straight)&(A>1e-28)
    A=A[good];B=B[good];C=C[good];h=h[good];U=U[good];E=E[good]
    discr=B*B-4*A*C;ok=discr>=0
    A=A[ok];B=B[ok];C=C[ok];h=h[ok];U=U[ok];E=E[ok]
    q=-.5*(B+np.copysign(np.sqrt(discr[ok]),B))
    for l in (q/A,np.divide(C,q,out=np.full_like(q,np.nan),where=q!=0)):
        valid=np.isfinite(l)&(l>0)&(l<D)
        ii=np.flatnonzero(valid);ll=l[ii]
        if len(ii):
            residual=U[ii]*ll+E[ii]*rho_at(ll,D,delta)-h[ii]
            roots.extend(ll[np.abs(residual)<1e-7].tolist())
    return np.array(roots)

def grid_planes(cfg,bore_normals=None,bore_radius=None):
    grid=np.asarray(cfg['grid']);fov=np.asarray(cfg['fovMm']);low=np.asarray(cfg['centerMm'])-fov/2
    normals=[];offsets=[]
    for axis,n in enumerate(grid):
        normals.extend([np.eye(3)[axis]]*(int(n)+1));offsets.extend(np.linspace(low[axis],low[axis]+fov[axis],int(n)+1))
    if bore_normals is not None:
        normals.extend(bore_normals);offsets.extend(np.full(len(bore_normals),bore_radius))
    return np.asarray(normals),np.asarray(offsets)

def arc_samples(a,b,e,delta,cfg,planes,path_order=2,bore_normals=None,bore_radius=None):
    """Return native voxel IDs, annihilation positions and dl quadrature weights."""
    D=np.linalg.norm(b-a);u=(b-a)/D
    cut=crossings(a,u,e,D,delta,*planes)
    cut=np.unique(np.r_[0.,cut[(cut>0)&(cut<D)],D])
    lo=cut[:-1];hi=cut[1:];good=(hi-lo)>1e-10
    lo=lo[good];hi=hi[good];mid=(lo+hi)/2
    xyz=a+mid[:,None]*u+rho_at(mid,D,delta)[:,None]*e
    low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2;spacing=np.asarray(cfg['fovMm'])/cfg['grid']
    ijk=np.floor((xyz-low)/spacing).astype(np.int64)
    good=np.all((ijk>=0)&(ijk<cfg['grid']),axis=1)
    if bore_normals is not None:good &= np.all(xyz@np.asarray(bore_normals).T<=bore_radius+1e-9,axis=1)
    lo=lo[good];hi=hi[good];ijk=ijk[good]
    q,w=np.polynomial.legendre.leggauss(path_order)
    l=((lo+hi)[:,None]/2+(hi-lo)[:,None]*q/2).ravel()
    dl=((hi-lo)[:,None]*np.broadcast_to(w,(len(lo),path_order))/2).ravel()
    rho=rho_at(l,D,delta)
    x=a+l[:,None]*u+rho[:,None]*e
    vox=ijk[:,0]+cfg['grid'][0]*(ijk[:,1]+cfg['grid'][1]*ijk[:,2])
    return np.repeat(vox,path_order),x,l,rho,dl

def endpoints(center,normal,size,finite):
    if not finite:return np.asarray(center)[None,:]
    t=np.array([-normal[1],normal[0],0.]);z=np.array([0.,0.,1.])
    return np.array([center+t*i*size[0]/(2*np.sqrt(3))+z*j*size[1]/(2*np.sqrt(3)) for i in (-1,1) for j in (-1,1)])

def pair_response(c,cfg,i,j,q,attenuation=None,path_order=2,support=None,sample_sink=None):
    """One material's coefficients, optionally restricted to its exact voxel mask.

    p_voxel = integral_voxel [area_a area_b cos_a cos_b /
        (2 pi r_a^2 r_b^2)] K(delta) dx / voxelVolume.
    K is normalized over solid angle around the opposite photon direction.
    Radial-CDF quadrature and azimuth averaging absorb K sin(delta) ddelta dphi.
    """
    if support is not None and support.empty:return np.empty(0,dtype='<u4'),np.empty(0,dtype='<f8')
    finite=cfg.get('detectorGeometry','center-ray')=='finite-face-gauss2'
    na=c['boreNormals'][c['blocks'][i]];nb=c['boreNormals'][c['blocks'][j]]
    aa=endpoints(c['centers'][i],na,c['crystalSizeMm'],finite)
    bb=endpoints(c['centers'][j],nb,c['crystalSizeMm'],finite)
    wa=np.full(len(aa),1/len(aa));wb=np.full(len(bb),1/len(bb))
    if cfg.get('endpointPsf') is not None:
        from miphys_endpoint_psf_v92 import endpoints as response_endpoints
        aa,wa=response_endpoints(c['centers'][i],na,c['crystalSizeMm'],cfg['endpointPsf'])
        bb,wb=response_endpoints(c['centers'][j],nb,c['crystalSizeMm'],cfg['endpointPsf'])
    area=float(np.prod(c['crystalSizeMm'][:2]));volume=float(np.prod(np.asarray(cfg['fovMm'])/cfg['grid']))
    planes=grid_planes(cfg,c['boreNormals'],c['boreRadius']);all_v=[];all_p=[]
    for a,weight_a in zip(aa,wa):
      for b,weight_b in zip(bb,wb):
        face_divisor=1/(weight_a*weight_b)
        # Conservative envelope of every sampled vertex arc. Rows are still
        # retained; this skips only integration curves that cannot reach the grid.
        separation=np.linalg.norm(b-a);extra=separation/2*np.tan(max(q['anglesRad'])/2)
        low=np.asarray(cfg['centerMm'])-np.asarray(cfg['fovMm'])/2-extra;high=low+np.asarray(cfg['fovMm'])+2*extra
        if support is not None:low=np.maximum(low,support.low-extra);high=np.minimum(high,support.high+extra)
        enter=0.;leave=1.;hit=True
        for axis in range(3):
            delta=b[axis]-a[axis]
            if delta==0:
                if a[axis]<low[axis] or a[axis]>high[axis]:hit=False
            else:
                t0=(low[axis]-a[axis])/delta;t1=(high[axis]-a[axis])/delta
                enter=max(enter,min(t0,t1));leave=min(leave,max(t0,t1))
        if not hit or leave<enter:continue
        from miphys_noncollinearity_native_v75 import samples as native_samples,coefficients as native_coefficients,NativeVoxelTransmission
        import os
        if os.environ.get('MIPHYS_ANGULAR_NATIVE'):
            fused=isinstance(attenuation,NativeVoxelTransmission)
            if sample_sink is None and (attenuation is None or fused):
                vox,p=native_coefficients(a,b,na,nb,c,cfg,q,planes,path_order,attenuation,face_divisor,support)
                if len(vox):all_v.append(vox);all_p.append(p)
                continue
            batch=max(1,262144//max(1,2*len(planes[1])*path_order*q['azimuth']))
            for first in range(0,len(q['weights']),batch):
                qq={**q,'weights':q['weights'][first:first+batch],'anglesRad':q['anglesRad'][first:first+batch]}
                vox,x,p=native_samples(a,b,na,nb,c,cfg,qq,planes,path_order)
                if support is not None and len(vox):
                    take=support.labels[vox]==support.label;vox=vox[take];x=x[take];p=p[take]
                p/=face_divisor
                if attenuation is not None and len(vox):p*=attenuation(np.broadcast_to(a,x.shape),x)*attenuation(x,np.broadcast_to(b,x.shape))
                if sample_sink is not None:
                    if len(vox):sample_sink(a,b,vox,x,p)
                    continue
                if len(vox):
                    order=np.argsort(vox,kind='stable');vox=vox[order];p=p[order]
                    starts=np.r_[0,np.flatnonzero(vox[1:]!=vox[:-1])+1]
                    all_v.append(vox[starts]);all_p.append(np.add.reduceat(p,starts))
            continue
        D=np.linalg.norm(b-a);u=(b-a)/D
        reference=np.eye(3)[np.argmin(np.abs(u))];v=np.cross(u,reference);v/=np.linalg.norm(v);w=np.cross(u,v)
        for delta,radial_weight in zip(q['anglesRad'],q['weights']):
          if not 0<delta<np.pi/2:raise ValueError('Unsupported angular quadrature')
          for phi in (np.arange(q['azimuth'])+.5)*2*np.pi/q['azimuth']:
            e=np.cos(phi)*v+np.sin(phi)*w
            vox,x,l,rho,dl=arc_samples(a,b,e,delta,cfg,planes,path_order,c['boreNormals'],c['boreRadius'])
            if support is not None and len(vox):
                take=support.labels[vox]==support.label;vox=vox[take];x=x[take];l=l[take];rho=rho[take];dl=dl[take]
            if not len(vox):continue
            r1=np.linalg.norm(x-a,axis=1);r2=np.linalg.norm(x-b,axis=1)
            ca=np.maximum(0,-((x-a)@na)/r1);cb=np.maximum(0,-((x-b)@nb)/r2)
            dr=D/(np.sin(delta)**2)*rho/(2*rho+D/np.tan(delta))
            jac=rho*dr/np.sin(delta)
            p=dl*jac*ca*cb*area*area/(2*np.pi*r1*r1*r2*r2*volume)
            p*=radial_weight/(q['azimuth']*face_divisor)
            if attenuation is not None:
                p*=attenuation(np.broadcast_to(a,x.shape),x)*attenuation(x,np.broadcast_to(b,x.shape))
            if not np.all(np.isfinite(p)) or np.any(p<0):raise ValueError('Invalid angular response coefficient')
            if sample_sink is None:all_v.append(vox);all_p.append(p)
            else:sample_sink(a,b,vox,x,p)
    if not all_v or not any(len(v) for v in all_v):return np.empty(0,dtype='<u4'),np.empty(0,dtype='<f8')
    v=np.concatenate(all_v);p=np.concatenate(all_p);order=np.argsort(v,kind='stable');v=v[order];p=p[order]
    first=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1];p=np.add.reduceat(p,first);v=v[first]
    return v[p>0].astype('<u4'),p[p>0].astype('<f8')

def accepted_partners(c,cfg,i):
    """Scanner admission, without any centerline/FOV intersection rejection."""
    js=np.arange(i+1,len(c['centers']));delta=c['centers'][js]-c['centers'][i];trans=np.hypot(delta[:,0],delta[:,1])
    keep=(c['blocks'][js]!=c['blocks'][i])&(trans>0);rule=c['rule'];angle=cfg['maxObliquityDeg']
    if rule['mode']!='ring-difference':angle=min(angle,rule['maxAngleDeg'])
    limit=rule['maxRingDifference'] if rule['mode']!='pair-angle' else None
    if cfg.get('maxRingDifference') is not None:limit=cfg['maxRingDifference'] if limit is None else min(limit,cfg['maxRingDifference'])
    if angle<90:keep &= np.abs(delta[:,2])<=trans*np.tan(np.deg2rad(angle))+1e-10
    if limit is not None:keep &= np.abs(c['rings'][js]-c['rings'][i])<=limit
    excluded=[b for a,b in c['excluded'] if a==i]
    if excluded:keep &= ~np.isin(js,excluded)
    return js[keep]
