"""Detector-local localization response, integrated with finite crystal aperture.

Independent zero-mean Gaussian residual errors in tangential, axial and depth
coordinates. Aperture is uniform on the crystal face, included ONCE. Positive
2/3-point quadrature integrates its convolution with the residual Gaussian.
This is a calibrated localization model, not a detector transport simulation.
"""
import math
import numpy as np
CONTRACT='miphys-endpoint-psf-v92'
DEFAULTS=dict(tangentialFwhmMm=0.,axialFwhmMm=0.,depthFwhmMm=0.,quadrature=2)
def settings(raw):
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS):raise ValueError('Unknown endpoint PSF setting')
    s={**DEFAULTS,**raw}
    for k in ('tangentialFwhmMm','axialFwhmMm','depthFwhmMm'):
        v=s[k]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=20:raise ValueError('Invalid endpoint PSF '+k)
        s[k]=float(v)
    if type(s['quadrature']) is not int or s['quadrature'] not in (2,3):raise ValueError('Endpoint quadrature must be 2 or 3')
    return s

def axis_nodes(aperture_mm,fwhm_mm,order):
    # Moments of independent U[-a,a] + N(0,sigma^2). Three nodes match
    # moments 0..5; two match 0..3. Zero widths give an exact delta.
    a=aperture_mm/2;sigma=fwhm_mm/math.sqrt(8*math.log(2))
    v=a*a/3+sigma*sigma
    if v==0:return np.array([0.]),np.array([1.])
    if order==2:return np.array([-math.sqrt(v),math.sqrt(v)]),np.array([.5,.5])
    fourth=a**4/5+2*a*a*sigma*sigma+3*sigma**4
    node=math.sqrt(fourth/v);w=v*v/(2*fourth)
    return np.array([-node,0.,node]),np.array([w,1-2*w,w])

def local_nodes(size,raw):
    s=settings(raw);axes=[axis_nodes(size[0],s['tangentialFwhmMm'],s['quadrature']),axis_nodes(size[1],s['axialFwhmMm'],s['quadrature']),axis_nodes(0,s['depthFwhmMm'],s['quadrature'])]
    nodes=[];weights=[]
    for t,wt in zip(*axes[0]):
      for z,wz in zip(*axes[1]):
       for d,wd in zip(*axes[2]):nodes.append([t,z,d]);weights.append(wt*wz*wd)
    return np.asarray(nodes),np.asarray(weights)

def endpoints(centers,normals,size,raw):
    p=np.asarray(centers,float);n=np.asarray(normals,float);local,w=local_nodes(size,raw)
    tangent=np.stack((-n[...,1],n[...,0],np.zeros(n.shape[:-1])),axis=-1)
    out=p[...,None,:]+tangent[...,None,:]*local[:,0,None]+np.array([0.,0.,1.])*local[:,1,None]+n[...,None,:]*local[:,2,None]
    return out,w

def metadata(raw):
    s=settings(raw);n=s['quadrature'];rays=n**4*(n*n if s['depthFwhmMm']>0 else 1)
    return dict(contract='miphys-endpoint-psf-geometric-probability-v92',file='geometric_probability.bin',dtype='float64-le',units='dimensionless',input='annihilations per voxel',endpointResponse=dict(contract=CONTRACT,settings=s),quadrature='positive tensor moment quadrature of uniform face convolved with Gaussian residual localization',raysPerPair=rays,pairAcceptance='crystal-center angle and ring rules',lengthMeaning='weighted mean subray intersection length; misses contribute zero',unorderedPairs=True,detectorEfficiencyIncluded=False,attenuationIncluded=False,positronYieldIncluded=False,limitations=['Calibrated zero-mean Gaussian residual localization; not first-interaction transport or material-derived readout','Finite quadrature requires convergence validation for the chosen grid','No detector efficiency, inter-crystal scatter, energy acceptance or DOI bias prediction'])

def pair_covariance(a,b,point,normal_a,normal_b,raw):
    # First-order covariance transverse to the nominal LOR, for inspection.
    s=settings(raw);a=np.asarray(a,float);b=np.asarray(b,float);p=np.asarray(point,float);u=b-a;D=np.linalg.norm(u)
    if not D>0:raise ValueError('Coincident endpoints')
    u/=D;t=float((p-a)@u/D)
    if not 0<=t<=1:raise ValueError('Point is outside the detector segment')
    P=np.eye(3)-np.outer(u,u);cov=[]
    for n in [normal_a,normal_b]:
        n=np.asarray(n,float);basis=np.stack(([-n[1],n[0],0],[0,0,1],n),axis=1)
        C=basis@np.diag([s[k]**2/(8*math.log(2)) for k in ('tangentialFwhmMm','axialFwhmMm','depthFwhmMm')])@basis.T
        cov.append(P@C@P)
    return (1-t)**2*cov[0]+t*t*cov[1]
