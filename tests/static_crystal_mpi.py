"""Small 16-face #11/#8/#9 scanner, independent detector and dense OSEM references.
Run: python tests/static_crystal_mpi.py runtime [--randoms] [--without-crystals] [--expected] [--rates] [--processor] [--scatter] [--relative --expected] [--geometric [--energy] [--psf]]
"""
import base64
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

TOOLS=Path(__file__).resolve().parents[1]/'runtime'
AB=TOOLS
sys.path[:0]=[str(AB),str(TOOLS)]
from crystal_channels import reconstruction_channels
from miphys_crystals_v107 import freeze, norm_factors, topology
from miphys_randoms_v104 import freeze as singles_model
from miphys_siddon_part1 import scanner
from types import SimpleNamespace


def save(path,value):
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call(cmd,cwd):
    p=subprocess.run(cmd,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120,
                     env=dict(os.environ,PYTHONPATH=str(TOOLS),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
    if p.returncode:
        raise RuntimeError(p.stdout[-16000:])


def check_grouped_sensitivity(build):
    from operator3 import Kernel
    from forward import addr
    from miphys_rate_tables import expand, pair_index
    rng=np.random.default_rng(173)
    faces,positions,width,rows=16,8,3,19
    groups=np.array([0,0,1,1,0,0,2,2],dtype='<i4')
    n=faces*positions
    pairs=rng.integers(0,n,(rows,2),dtype='<u4')
    neighbors=rng.integers(-2,n,(n,81),dtype='<i4')
    left,right=rng.random((2,rows,81))
    factors=rng.uniform(.1,.95,(faces*(faces-1)//2,width,width))
    result=np.zeros((8,rows));reference=np.zeros_like(result)
    Kernel(build/'miphys_osem.so').lib.rate_mass(rows,positions,width,2,
        *map(addr,(pairs,neighbors,left,right,groups,factors,result)))
    for row,(first,last) in enumerate(pairs):
        for i,wi in zip(neighbors[first],left[row]):
            for j,wj in zip(neighbors[last],right[row]):
                if min(i,j)<0:continue
                x,y=sorted((int(i),int(j)))
                a,b=x//positions,y//positions
                if a==b:continue
                reference[((a+b)//2)%8,row]+=wi*wj*factors[pair_index(a,b),groups[x%positions],groups[y%positions]]
    np.testing.assert_allclose(result,reference,rtol=2e-14)
    np.testing.assert_array_equal(expand(factors,2,13,groups),
                                 factors[pair_index(2,13)][groups[:,None],groups[None,:]])


def check(folder,build,randoms=False,crystals=True,poisson=True,rates=False,processor=False,scatter=False,relative=False,geometric=False,blur=False,energy=False):
    if rates:check_grouped_sensitivity(build)
    nf,nt,nz=16,2,1
    n=nf*nt*nz
    dims=dict(faces=nf,tangential=nt,axial=nz,entryGrid=1)
    geo=dict(type='ring',faceToFaceCm=3.5 if scatter else 20,detectorDepthCm=2,axialLengthCm=10,ring=dict(blocks=nf),
             segmentation=dict(mode='physical-crystals',crystalSizeTangentialMm=3.,crystalSizeAxialMm=3.,
                 miniBlocksTangential=1,crystalsPerMiniTangential=nt,axialBlockRings=1,miniBlocksAxial=1,crystalsPerMiniAxial=nz))
    ref=dict(id='scanner_fixture',version=1,configurationFingerprint='unit-scanner')
    experiment=dict(id='norm',scanner=dict(geometry=geo,definition=ref),source=dict(geometry=dict(type='cylinder',centerCm=dict(x=0,y=0,z=0))))
    cal,acq,base,compact,readout=[folder/x for x in ['cal','acq','weights','response/compact-response','measured']]
    for d in (cal,acq,base,compact):d.mkdir(parents=True)
    save(cal/'experiment.json',experiment)
    c=scanner(cal/'experiment.json')
    ids=c['ids']
    np.savez(base/'detectors.npz',ids=ids,centers_mm=c['centers'])
    cfg=dict(grid=[2,2,2],fovMm=[2,2,2],centerMm=[0,0,0],axialOriginMm=-1,nativeSliceMm=1,projectorVersion=2,maxObliquityDeg=90,detectorGeometry='finite-face-gauss2')
    pairs=np.asarray([(a,b) for a in range(n) for b in range(a+1,n) if 6<=b//nt-a//nt<=10],dtype='<u4')
    N=len(pairs)
    rng=np.random.default_rng(312)
    weights=rng.uniform(.03,.18,(N,8))
    if randoms or rates: weights *= .003 if scatter else 2e-6
    files={}
    for name,array in [('pairs.bin',pairs),('voxel.bin',np.tile(np.arange(8,dtype='<u4'),N)),
                       ('indptr.bin',np.arange(N+1,dtype='<u8')*8),('geometric_probability.bin',weights)]:
        array.tofile(base/name)
        files[name]=dict(sha256=hashlib.sha256((base/name).read_bytes()).hexdigest())
    ch=dict(folder='',start=0,end=n,pairs=N,entries=8*N,files=files)
    geometry_sha=save(base/'manifest.json',dict(status='complete',step1Verification=dict(passed=True),configuration=cfg,
                                                    chunks=[ch],pairs=N,detectorCount=n,scannerAcceptance=dict(mode='pair-angle',maxAngleDeg=90,excludedPairs=[[ids[1],ids[2]]])))
    axes=dict(polarDeg=[0,75],azimuthDeg=[0,90,180,270],entryGrid=1)
    cells=[];ptr=[0];offset=[];prob=[]
    for t in range(nt):
        for polar,az in [(0,0)]+[(75,a) for a in axes['azimuthDeg']]:
            outcomes=[([0,0,0],.5),([0,1-2*t,0],.22),([1,0,0],.07),([6,0,0],.06)]
            cells.append(dict(position=[t,0],entry=[0,0],polarDeg=polar,azimuthDeg=az,acceptance=.85,
                              kernel=[dict(offset=o,probability=w) for o,w in outcomes]))
            offset.extend(o for o,w in outcomes);prob.extend(w for o,w in outcomes);ptr.append(len(prob))
    m=dict(contract='miphys-empirical-detector-response-v109',mode='directional-v111',referenceSurface='entrance',illuminationOrigin='entrance-v111',
           geometry=geo,axes=axes,cells=cells,windowKeV=[425,650],resolutionPercent=12,**{k:dims[k] for k in ('faces','axial','tangential')})
    raw=json.dumps(m);mc=dict(contract=m['contract'],payload=raw,sha256=hashlib.sha256(raw.encode()).hexdigest())
    normals=c['boreNormals'];normal=normals[c['blocks']];tan=np.stack((-normal[:,1],normal[:,0],np.zeros(n)),axis=1)
    entrance=c['centers']-normal*10
    nodes=np.stack([entrance+(i*tan+j*np.array([0,0,1]))*3/math.sqrt(12) for i in (-1,1) for j in (-1,1)],axis=1)
    tables=dict(nodes=nodes,polar=np.array(axes['polarDeg'],'<f8'),azimuth=np.array(axes['azimuthDeg'],'<f8'),face_normals=normals,
                crystal_size=np.array(c['crystalSizeMm'],'<f8'),table_ptr=np.array(ptr,'<u8'),
                offsets=np.array(offset,'<i4'),probabilities=np.array(prob,'<f8'))
    table_files={}
    for name,a in tables.items():
        f=compact/(name+'.npy');np.save(f,np.ascontiguousarray(a))
        table_files[f.name]=dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),shape=list(a.shape))
    response_sha=save(compact/'manifest.json',dict(key='response',dimensions=dims,files=table_files,
        identity=dict(geometryManifestSha256=geometry_sha,modelSha256=mc['sha256'])))
    report_sha=save(compact/'verification.json',dict(allSamplesBitwiseEqual=True))
    save(compact/'complete.json',dict(manifestSha256=response_sha,reportSha256=report_sha))
    d=dict(responseKey='response',modelSha256=mc['sha256'],responseRoot=str(compact.parent),geometryManifestSha256=geometry_sha,responseManifestSha256=response_sha)
    cuts=[N*i//4 for i in range(5)]
    plan=dict(geometry=str(base),compact=str(compact),dimensions=dims,nodes=4,incidentPairs=N,**{k:d[k] for k in ['geometryManifestSha256','responseManifestSha256']},
        parts=[dict(lo=a,hi=b,segments=[dict(chunk=0,offset=a,path=str(base/'pairs.bin'),rows=b-a,sha256=hashlib.sha256(pairs[a:b]).hexdigest())]) for a,b in zip(cuts,cuts[1:])])
    if geometric:
        manifest=json.loads((base/'manifest.json').read_text())
        path=base/'angular-distribution-v2.npz'
        np.savez(path,nodes_mm=nodes,outward_normals=normal)
        manifest['angularDistribution']=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        d=dict(geometryManifestSha256=save(base/'manifest.json',manifest))
        plan.update(geometryManifestSha256=d['geometryManifestSha256'],responseManifestSha256=None,
                    compact=None,dimensions={k:dims[k] for k in ('faces','tangential','axial')},
                    detectorOperator='geometric',detectorModels={})
    save(folder/'plan.json',plan)
    hardware=freeze(dict(efficiencyMean=.80,efficiencySdPercent=0,gainSdPercent=0,disabledIds=[ids[0]],overrides=[dict(id=ids[3],efficiency=.42)]),[425,650],0 if geometric else 12,None if geometric else 'unity')
    physical=np.full(n,.80);physical[0]=0;physical[3]=.42
    cat=TOOLS/'miphys_count_isotopes_v96.json'
    nuclear=json.loads(cat.read_bytes())['isotopes']['ge68']
    def counts(duration,seed,activity):
        lam=math.log(2)/nuclear['halfLifeSeconds']
        return dict(contract='miphys-physical-counts-v96',settings=dict(durationSeconds=duration,seed=seed,poisson=True),
                    isotope='ge68',catalogSha256=hashlib.sha256(cat.read_bytes()).hexdigest(),nuclearData=nuclear,
                    exposureSeconds=-math.expm1(-lam*duration)*nuclear['positronYield']/lam,source=dict(contract='miphys-count-source-v96',
                    inputUnits='Bq/mm3',referenceTime='scan-start',fullSourceActivityBq=activity,rasterActivityBq=activity))
    common=dict(kind='acquisition',cache=str(base),response='geometric-density-v1',compactPipelineVersion=301,experiment=experiment,
            empiricalDetectorModel=mc,crystalModel=hardware,mergedProjectorV286=d,acquisitionPhysics=dict(countStatistics=True,empiricalDetector=True,crystalVariation=True))
    if geometric:
        del common['empiricalDetectorModel']
        common['acquisitionPhysics']['empiricalDetector']=False
    if energy:
        from energy_fixture import freeze as freeze_energy
        assert geometric
        descriptor=freeze_energy(folder,[425,650])
        path=Path(descriptor['path'])
        spectrum=json.loads(path.read_bytes())
        spectrum['geometry']['crystalSizeMm']=list(c['crystalSizeMm'])
        spectrum['counts']=[[500]+[0]*64+[500] for row in spectrum['counts']]
        descriptor.update(geometry=spectrum['geometry'],sha256=save(path,spectrum))
        descriptor['modelId']=descriptor['sha256']
        common.update(energyEfficiencyModel=descriptor)
        common['acquisitionPhysics']['energyEfficiency']=True
        plan['detectorModels']['energyEfficiency']={k:v for k,v in descriptor.items() if k!='path'}
        save(folder/'plan.json',plan)
    activity=np.full((2,2,2),37e6/8,dtype='<f4')
    save(cal/'request.json',dict(common,crystalCalibration=True,scannerNormalizationOnly=True,randomsModel=singles_model({},4),
        sourceGzip=base64.b64encode(gzip.compress(activity.tobytes())).decode(),countStatisticsModel=counts(3600,1101,37e6)))
    call([sys.executable,str(TOOLS/'run_cached_web.py')],cal)
    profile=json.loads((cal/'crystal-normalization-v107.json').read_text());measured=norm_factors(profile,n)
    with np.load(cal/'crystal-normalization-counts-v107.npz') as archive:
        np.testing.assert_allclose(measured,archive['observedSingles']/archive['referenceExpectedSingles'],rtol=6e-8)
    assert np.max(abs(measured-physical))<.003 and measured[0]==0
    ref['normalization']=dict(id=profile['id'],profile=profile)
    truth=np.arange(312.,320.).reshape(2,2,2)
    if randoms or rates: truth *= 1e5
    np.save(acq/'truth.npy',truth)
    duration=6600 if rates else 1000
    if rates:
        nuclear=json.loads(cat.read_bytes())['isotopes']['f18']
    ct=counts(duration,781,float(truth.sum()));epoch=int(time.time())+1
    if rates:ct['isotope']='f18'
    ct['settings']['poisson']=poisson
    q=dict(common,countStatisticsModel=ct)
    if not crystals:
        q.pop('crystalModel');q['acquisitionPhysics'].pop('crystalVariation')
        physical=np.ones(n)
    if randoms or rates:q['randomsModel']=singles_model({},4)
    if randoms:
        q['acquisitionPhysics']['randoms']=True
        q['matchedRandomsVersion']=1
    tau_scale=.02 if scatter else 1.
    if rates:
        from miphys_rate_effects_v105 import freeze as freeze_rates
        q['acquisitionPhysics']['rateEffects']=True
        q['matchedRateVersion']=1
        q['rateEffectsModel']=freeze_rates(dict(grouping='crystal' if processor else 'block',
            deadTimeNs=5000*tau_scale, pileupWindowNs=1800*tau_scale, deadTimeMode='paralyzable' if processor else 'nonparalyzable',
            coincidenceDeadTimeNs=6000*tau_scale if processor else 0))
    if scatter:
        import scatter_fixture
        scatter_fixture.configure(q,acq,base,N,d)
    if blur:
        import miphys_intrinsic_psf_v93 as intrinsic
        q['detectorPsfModel']=intrinsic.freeze(dict(tangentialFwhmMm=4.,axialFwhmMm=0.))
        q['acquisitionPhysics']['detectorPsf']=True
        response=intrinsic.Response.load(base,q['detectorPsfModel'])
        plan['detectorModels']['detectorPsf']=q['detectorPsfModel']
        save(folder/'plan.json',plan)
    if geometric and scatter:q['scatterModel']['settings']['mcEnergyApproximation']=0
    if scatter and energy:q['scatterModel']['settings']['coupledHistories']=2097152
    if relative:
        assert (scatter or '--compare12' in sys.argv) and not (randoms or rates or poisson)
        del q['countStatisticsModel']
        q['acquisitionPhysics']['countStatistics']=False
    save(acq/'request.json',q)
    inline = '--inline' in sys.argv
    if inline:
        import miphys_ab6_inline as staged
        readout = acq/'detector-readout-9x9'
        q.update(inlineAb6Version='experiment-ab6-inline-v2',pipelineRunId='5'*32,
                 sourceGzip=base64.b64encode(gzip.compress(truth.astype('<f4').tobytes())).decode())
        save(acq/'request.json',q)
        if not (rates or randoms or scatter):
            (acq/'truth.npy').unlink()
            staged.prepare(acq)

    _,digest=topology(SimpleNamespace(root=base))
    save(acq/'crystal-report.json',dict(topologySha256=digest,model=hardware))
    # Recon can only succeed if it reads the known mask, never the physical efficiencies.
    np.savez(acq/'crystal-state-v107.npz',ids=ids,enabled=physical>0)
    request=dict(kind='reconstruction',acquisition=str(acq),cache=str(base),compactPipelineVersion=301,subsets=8,
        mergedProjectorV286=d,selection=dict(start_native=0,slices=2,slice_mm=1),countStatisticsModel=ct,
        response='geometric-density-v1',acquisitionCrystalVariation=crystals,crystalAcquisitionEpoch=epoch)
    if relative:
        del request['countStatisticsModel']
        ct['exposureSeconds']=1.
    H=np.zeros((n,n,8))
    def destinations(i):
        # Absolute measured IDs; the 6-face tail is outside the 9x9 stencil.
        if geometric:return [(i,1.)]
        return [(i,.5),(i^1,.22),((i+nt)%n,.07)]
    sc=np.zeros((n,n))
    if scatter:
        sc,sa=scatter_fixture.acquire(acq,base,q,n,nt)
        request.update(matchedScatterVersion=1,scatterInventorySha256=sa['inventorySha256'])
    bg=np.zeros((n,n))
    if randoms or rates:
        import miphys_array_store_v150 as arrays
        from miphys_randoms_v104 import acquisition, rectangle_solid_angle
        from miphys_scatter_pipeline_v94 import response_model
        import miphys_intrinsic_psf_v93 as psf
        primary=acq/'detector-readout'
        if not scatter:
            primary.mkdir()
            save(primary/'blocks.json',dict(contract=psf.CONTRACT,model=response_model(q),blocks=[]))
        op=SimpleNamespace(root=base,manifest=json.loads((base/'manifest.json').read_text()))
        audit=acquisition(acq,q,op)
        request['randomsModel']=q['randomsModel']
        if randoms:
            request.update(matchedRandomsVersion=1,randomsBackgroundSha256=audit['backgroundManifestSha256'])
        if rates:
            from miphys_rate_effects_v105 import acquisition as collect_rates
            collect_rates(acq,q,op)
            receipt_path=acq/'rate-effects-v105/matched/receipt.json'
            request.update(matchedRateVersion=1,rateEffectsModel=q['rateEffectsModel'],
                           rateReceiptSha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest())
        # Independent full-aperture integral; constant response in this scanner
        # allows us to analytically factor the migration out of the integral.
        pts=np.indices(truth.shape).reshape(3,-1)[::-1].T-.5
        singles=np.zeros(n)
        for i in range(n):
            omega=rectangle_solid_angle(pts,entrance[i],normal[i],c['crystalSizeMm'][:2])
            if scatter:
                from cached_effects import attenuation_shapes,transmission
                size=np.asarray(c['crystalSizeMm'][:2]);omega=np.zeros(len(pts))
                for x in (-.25,.25):
                    for z in (-.25,.25):
                        end=entrance[i]+x*size[0]*tan[i]+[0.,0.,z*size[1]]
                        omega+=rectangle_solid_angle(pts,end,normal[i],size/2)*transmission(
                            pts,np.broadcast_to(end,pts.shape),attenuation_shapes(q['experiment']))
            inc=(truth.ravel()@omega)*nuclear['positronYield']/(2*np.pi)
            for j,w in destinations(i): singles[j]+=w*inc
        if geometric:
            from cached_effects import attenuation_shapes,transmission
            for i,center in enumerate(c['centers']):
                omega=rectangle_solid_angle(pts,center,normal[i],c['crystalSizeMm'])
                if scatter:omega*=transmission(pts,np.broadcast_to(center,pts.shape),attenuation_shapes(q['experiment']))
                singles[i]=truth.ravel()@omega*nuclear['positronYield']/(2*np.pi)
        if energy:singles*=.5
        singles*=physical
        if blur:
            for i,idx in enumerate(response.groups):singles[idx]=response.matrices[i]@singles[idx]
            singles*=physical>0
        if scatter:singles+=arrays.load(acq/'scatter-v123/singles.npy')*nuclear['positronYield']
        np.testing.assert_allclose(arrays.load(acq/'randoms-v104/singles-start-cps.npy'),singles,rtol=2e-12)
        lam=math.log(2)/nuclear['halfLifeSeconds']
        i2=-math.expm1(-2*lam*duration)/(2*lam)
        bg=(8e-9 if randoms else 0.)*i2/ct['exposureSeconds']*np.outer(singles,singles)
        face=np.arange(n)//nt
        bg[face[:,None]>=face[None,:]]=0
        bg[1,2]=0
        np.testing.assert_allclose(audit['randomExpectedCounts'],bg.sum()*ct['exposureSeconds'],rtol=3e-12)
        for a in range(nf):
            for b in range(a+1,nf):
                block=arrays.load(acq/'randoms-v104/background'/psf.block_name(a,b))
                np.testing.assert_allclose(block,bg[a*nt:(a+1)*nt,b*nt:(b+1)*nt],rtol=3e-12)
    for row,(a,b) in enumerate(pairs):
        for i,w in destinations(int(a)):
            for j,v in destinations(int(b)):
                if i//nt!=j//nt:H[min(i,j),max(i,j)]+=w*v*weights[row]
    # Direct time integration over individual measured detector pairs, independent
    # of the acquisition's grouped tables and decay-variable quadrature.
    if energy:H*=.25
    if scatter:H*=.9
    def forward_operator(factors):
        A=H*factors[:,None,None]*factors[None,:,None]
        if blur:
            for a,ia in enumerate(response.groups):
                for b,ib in enumerate(response.groups[a+1:],a+1):
                    for voxel in range(A.shape[-1]):
                        plane=A[:,:,voxel]
                        plane[np.ix_(ia,ib)]=response.apply(a,b,plane[np.ix_(ia,ib)])
            A*=(physical[:,None,None]>0)&(physical[None,:,None]>0)
        return A
    prim=forward_operator(physical)@truth.ravel()
    F=np.ones_like(prim);G=np.ones_like(prim)
    if rates:
        t,w=np.polynomial.legendre.leggauss(80)
        z=np.exp(-lam*(t+1)*duration/2)
        load=singles if processor else np.repeat(singles.reshape(nf,nt).sum(1),nt)
        x=z[:,None]*load[None,:]*tau_scale
        if processor:
            live=np.exp(-x*(5000+1800)*1e-9)
        else:
            live=((1+x*1800e-9)/(1+x*5000e-9))*np.exp(-2*x*1800e-9)
        prompts=nuclear['positronYield']*z*np.einsum('ti,ij,tj->t',live,prim+sc,live)
        prompts+=ct['exposureSeconds']/i2*z**2*np.einsum('ti,ij,tj->t',live,bg,live)
        coin=1/(1+(6000e-9*tau_scale if processor else 0)*prompts)
        F=(live.T*(w*z*coin))@live/(w@z)
        G=(live.T*(w*z*z*coin))@live/(w@(z*z))
        assert F.min()<.99
    def command(script,*args):
        call(['mpiexec','-n','4',sys.executable,str(AB/script),*map(str,args)],folder)
    def persist(out,mode,on,bg_on,sc_on):
        out.mkdir()
        norm=crystals and (on or randoms or rates or scatter)
        r=dict(request,corrections=dict(empiricalDetector=not geometric,energyEfficiency=energy,detectorPsf=blur,crystalNormalization=norm,randoms=bg_on,rateEffects=rates and on,scatter=sc_on,attenuation=scatter),
               crystalNormalization=profile if norm else None)
        if inline:r['pipelineRunId']=q['pipelineRunId']
        save(out/'request.json',r)
        save(out/'execution.json',dict(mode=mode,nodes=1,ranksPerNode=4,threadsPerRank=1,incidentPairs=N,scannerRun=str(out),
             scannerPlan=str(folder/'plan.json'),matchedReadout=str(readout),ranks=[dict(cuts=[a,(a+b)//2,b] if mode=='conventional' else [a,b],
             retainEndpoints=i%2==0) for i,(a,b) in enumerate(zip(cuts,cuts[1:]))]))
        if '--cut-runs' in sys.argv and mode=='conventional':
            execution=json.loads((out/'execution.json').read_text())
            for entry in execution['ranks']:
                a,mid,b=entry.pop('cuts')
                entry['cutRuns']=[a,mid-a,2] if b-mid==mid-a else [a,mid-a,1,b-mid,1]
            save(out/'execution.json',execution)
        return r
    comparison = '--compare12' in sys.argv
    if comparison:
        assert not any((crystals,geometric,blur,energy,randoms,rates,scatter))
        ideal = np.zeros_like(H)
        for i,(a,b) in enumerate(pairs):
            ideal[min(a,b),max(a,b)] += weights[i]
    digests=[];images={}
    for mode in ('ultrafast','conventional'):
        configs=[(on, randoms and (on or rates)) for on in (False,True)]
        if randoms and rates and mode=='ultrafast':configs.extend([(True,False),(False,False)])
        cases=[(on,bg_on,False) for on,bg_on in configs]
        if scatter:
            cases=[(True,randoms,False),(True,randoms,True)]
            if randoms and mode=='ultrafast':cases.extend([(True,False,True),(False,True,True),(False,False,False)])
        for on,bg_on,sc_on in cases:
            out=folder/(mode+str(on)+str(bg_on)+str(sc_on));r=persist(out,mode,on,bg_on,sc_on)
            if comparison:
                r['corrections']['empiricalDetector']=on
                r['reportUnsupportedMcBins']=not on
                save(out/'request.json',r)
            st=dict(q=q,r=r,n=n,base=base,acq=acq,direct=geometric)
            if on and crystals:
                import copy
                for key in ('later','foreign','wrong response'):
                    bad=copy.deepcopy(st)
                    if key=='later':bad['r']['crystalAcquisitionEpoch']=0
                    elif key=='foreign':bad['q']['experiment']['scanner']['definition']['version']=999
                    else:bad['r']['crystalNormalization']['response']['energyWindowKeV']=[300,600]
                    try:reconstruction_channels(bad)
                    except ValueError:pass
                    else:raise AssertionError('Accepted '+key+' calibration')
            if inline:
                save(out/'scanner-plan.json',plan)
                if randoms or rates or scatter:
                    (acq/'ab6-background-ready').touch()
                    staged.bind(out)
            if not readout.exists() and inline:
                fwd = acq/'ab6'
                persist(fwd,'conventional' if '--cut-runs' in sys.argv else 'ultrafast',True,randoms,scatter)
                save(fwd/'scanner-plan.json',plan)
                if randoms or rates or scatter: staged.bind(fwd)
                cmd = ['acquire.py','--inline','--execution-plan',fwd/'execution.json','--build',build,'--out',readout]
                command(*cmd)
                subprocess.run([sys.executable,str(TOOLS/'reqon_ab6_report.py'),'generated'],check=True,cwd=fwd,
                       env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(AB,TOOLS)))))
                staged.check(fwd,True)
            if not readout.exists():command('acquire.py','--execution-plan',out/'execution.json','--build',build,'--out',readout)
            if comparison or randoms or rates or scatter:
                save(out/'scanner-plan.json',plan)
                # Exercise the same staged job reporter invoked by the website.
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,(AB,TOOLS))))
                def report(action):
                    subprocess.run([sys.executable,str(TOOLS/'reqon_ab6_report.py'),action],check=True,cwd=out,env=env,timeout=20)
                report('reused' if digests or inline else 'generated')
                if inline: staged.check(out)
            manifest=json.loads((readout/'blocks.json').read_text());raw=np.zeros((n,n),dtype='<i8' if poisson else '<f8')
            if rates:
                m=manifest['rateEffects']
                for key,total in [('primaryBeforeCounts',prim.sum()),('primaryAfterCounts',(prim*F).sum()),
                                  ('randomBeforeCounts',bg.sum()),('randomAfterCounts',(bg*G).sum())]:
                    np.testing.assert_allclose(m[key],ct['exposureSeconds']*total,rtol=2e-12)
                np.testing.assert_allclose(m['minimumCoincidenceLive'],coin.min(),rtol=.002)
            for block in manifest['blocks']:
                a,b=block['faces'];tile=np.load(readout/block['file']);raw[a*nt:(a+1)*nt,b*nt:(b+1)*nt]=tile
                rate=(H[a*nt:(a+1)*nt,b*nt:(b+1)*nt]@truth.ravel())*physical[a*nt:(a+1)*nt,None]*physical[None,b*nt:(b+1)*nt]
                key=int.from_bytes(hashlib.sha256(('miphys-v96|781|faces:'+str([a,b])).encode()).digest()[:16],'little')
                sl=np.s_[a*nt:(a+1)*nt,b*nt:(b+1)*nt]
                rate=(prim[sl]+sc[sl])*F[sl]+bg[sl]*G[sl]
                expected=np.random.Generator(np.random.Philox(key=key)).poisson(rate*ct['exposureSeconds']) if poisson else rate*ct['exposureSeconds']
                np.testing.assert_allclose(tile,expected,rtol=0 if poisson else 1e-12)
            command('run.py','--execution-plan',out/'execution.json','--build',build,'--out',out,'--mode',mode)
            factors=measured if r['corrections']['crystalNormalization'] else (physical>0).astype(float)
            A=forward_operator(factors) if not comparison or on else ideal
            image=np.ones(8)
            if rates and on:A*=F[:,:,None]
            face=np.arange(n)//nt;subsets=(face[:,None]+face[None,:])//2%8
            for it in range(3):
                for s in range(8):
                    rows=subsets==s;h=A[rows];y=raw[rows]/ct['exposureSeconds'];pred=h@image + (bg[rows]*G[rows] if bg_on else 0.)
                    if sc_on:pred+=(sc*F)[rows]
                    ratio=np.divide(y,pred,out=np.zeros_like(y),where=pred>0)
                    image*=h.T@ratio/h.sum(axis=0)
                disk=np.fromfile(out/f'iteration-{it+1:02d}.nii',dtype='<f8',offset=352)
                np.testing.assert_allclose(disk,image,rtol=1e-12)
            summary=json.loads((out/'summary.json').read_text());assert summary['completedUpdates']==24
            if crystals:
                norm=r['corrections']['crystalNormalization']
                assert summary['crystalNormalization']['applied']==norm
                assert summary['crystalNormalization']['profileId']==(profile['id'] if norm else None)
            if comparison or randoms or rates or scatter: report('result')
            if rates:
                rec=summary['rateEffects']
                assert rec['applied']==on and json.loads((out/'reqon-result.json').read_text())['rateEffects']==rec
            if randoms:
                record=summary['randoms']
                assert json.loads((out/'reqon-result.json').read_text())['randoms']==record
                if mode=='ultrafast':
                    assert all(row['warmIO']['scannerReadBytes']==0 for row in summary['workerReports'])
                assert record['applied']==bg_on and (record['maxOmittedCounts']>0)==(not bg_on)
                assert record['backgroundManifestSha256']==request['randomsBackgroundSha256']
            if scatter:
                sr=summary['scatter'];np.testing.assert_allclose(sr['expectedScatter'],(sc*F).sum()*ct['exposureSeconds'],rtol=1e-12)
                assert sr['applied']==sc_on and json.loads((out/'reqon-result.json').read_text())['scatter']==sr
            if comparison:
                report('result')
                result=json.loads((out/'reqon-result.json').read_bytes())
                assert result['mode']==mode and result['completedUpdates']==24
                digests.append(result['measuredSha'])
                if not on:
                    audit=result['mcSupportAudit']
                    missing=(ideal.sum(axis=2)==0)&(raw>0)
                    assert audit['positiveBinsExcluded']==missing.sum() and missing.any()
                    np.testing.assert_allclose([audit['excluded'],audit['measured']],[raw[missing].sum(),raw.sum()],rtol=1e-12)
                else:assert 'mcSupportAudit' not in result
            else:digests.append(summary['scatter' if scatter else 'rateEffects' if rates else 'randoms' if randoms else 'crystalNormalization']['countsSha256'])
            if scatter:
                if bg_on==randoms and on:images[sc_on]=image
            elif not (rates and randoms) or bg_on:images[on]=image
    if scatter:
        from scatter_background import SavedScatter
        import miphys_array_store_v150 as arrays
        payload=acq/'scatter-v123/pairs'
        inv=json.loads((acq/'scatter-v123/inventory.json').read_bytes())
        first=payload/inv['entries'][0]['file']
        original=arrays.load(first,allow_pickle=False)
        altered=original.copy();altered['weight'][0]*=.5
        from unittest.mock import patch
        reader=arrays.load
        def changed(path,**kwargs):
            return altered if Path(path)==first else reader(path,**kwargs)
        with patch.object(arrays,'load',changed):
            try:SavedScatter(st,plan,False)
            except ValueError as error:assert 'changed' in str(error)
            else:raise AssertionError('Changed scatter weights accepted')
    if rates:
        from rate_survival import receipt, Tables
        _,electronics=receipt(st,plan)
        st['electronics']=electronics
        record=manifest['rateEffects']
        parent=acq/'rate-effects-v105/matched'
        factor=(readout/'electronics' if processor else parent)/'primary.npy'
        with factor.open('r+b') as f:
            f.seek(-1,2);byte=f.read(1);f.seek(-1,2);f.write(bytes([byte[0]^1]))
        try: Tables(st,readout,record,True,False)
        except ValueError as e:assert 'changed' in str(e)
        else:raise AssertionError('A changed survival table was accepted')
    assert len(set(digests))==1
    err=lambda x:float(np.linalg.norm(x-truth.ravel())/np.linalg.norm(truth))
    if scatter:
        assert np.max(abs(images[True]-images[False]))>1e-10
        print(f"PASS saved scatter, {sa['histories']} histories, singles/doubles {sa['acceptedSamplePairs']}, same prompts, {len(digests)} MPI reconstructions")
    if comparison: assert not np.allclose(images[True],images[False])
    elif not randoms and not rates and not scatter: assert err(images[True])<.05 and err(images[False])>.2
    if rates and not scatter:
        assert err(images[True])<err(images[False])
        print(f"PASS #9 grouping={q['rateEffectsModel']['settings']['grouping']}, global processor={processor}, randoms={randoms}, Poisson={poisson}.")
    if randoms and not scatter:
        assert err(images[True])<err(images[False]) and np.sum(raw[(H.sum(axis=2)==0)&(bg>0)])>0
        print(f'PASS #8 with crystals={crystals}, Poisson={poisson}. One background and one set of prompts, both modes and both correction settings, 24 updates each.')
    print(f"PASS 4 MPI ranks, one acquisition, {len(digests)} reconstructions with 24 subsets each. Relative image error off {err(images[False]):.3%}, on {err(images[True]):.3%}.")

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:check(Path(tmp),Path(sys.argv[1]).resolve(),
            randoms='--randoms' in sys.argv,crystals='--without-crystals' not in sys.argv,poisson='--expected' not in sys.argv,
            rates='--rates' in sys.argv,processor='--processor' in sys.argv,scatter='--scatter' in sys.argv,relative='--relative' in sys.argv,geometric='--geometric' in sys.argv,blur='--psf' in sys.argv,energy='--energy' in sys.argv)
