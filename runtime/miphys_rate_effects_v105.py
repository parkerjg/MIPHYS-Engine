"""Grouped Poisson-load dead time and isolated-input-pulse pileup rejection.

This is a stationary-rate expectation model evaluated throughout radioactive
decay. It is NOT pulse-energy summation, an event clock, or scanner calibration.
The frozen primary pair survival belongs in forward, adjoint AND sensitivity.
"""
import csv, hashlib, json, math, shutil, time
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
import miphys_intrinsic_psf_v93 as psf
from miphys_progress_v150 import atomic
from miphys_scatter_pipeline_v94 import receipt, save_array

CONTRACT='miphys-grouped-rate-loss-v105'
DEFAULTS=dict(grouping='block',deadTimeMode='nonparalyzable',deadTimeNs=300.,
              pileupWindowNs=100.,electronicsTangential=5,electronicsAxial=5,
              coincidenceDeadTimeMode='nonparalyzable',coincidenceDeadTimeNs=0.,timeNodes=32)
MODES=('nonparalyzable','paralyzable')

def settings(raw=None):
    raw={} if raw is None else raw
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS): raise ValueError('Unknown dead-time/pileup setting')
    out={**DEFAULTS,**raw}
    if out['grouping'] not in ('crystal','mini-block','block','electronics'): raise ValueError('Invalid rate grouping')
    for key in ('deadTimeMode','coincidenceDeadTimeMode'):
        if out[key] not in MODES: raise ValueError('Invalid '+key)
    for key in ('deadTimeNs','pileupWindowNs','coincidenceDeadTimeNs'):
        v=out[key]
        if type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1e6: raise ValueError('Invalid '+key)
        out[key]=float(v)
    for key,lo,hi in [('electronicsTangential',1,1024),('electronicsAxial',1,1024),('timeNodes',8,256)]:
        if type(out[key]) is not int or not lo<=out[key]<=hi: raise ValueError('Invalid '+key)
    return out

def freeze(raw=None):
    return dict(contract=CONTRACT,settings=settings(raw),
        input='energy-accepted uncollided annihilation singles after residual readout',
        pileup='reject input pulses with another input pulse within +/- pileupWindowNs; no energy summation',
        order='dead time triggered before pileup veto; coincidence processor after pair formation',
        approximation='locally stationary Poisson group loads; independent groups and Poisson prompt processor',
        correction='fixed known-source primary survival and post-loss additive random expectation')

def validate(s):
    d=s.get('rateEffectsModel')
    if not d or d!=freeze(d.get('settings')): raise ValueError('Invalid frozen dead-time/pileup model')
    if not s.get('acquisitionPhysics',{}).get('rateEffects'): raise ValueError('Rate effects flag missing')
    from miphys_randoms_v104 import validate as singles_validate
    return singles_validate(s)

def dead_live(rate,tau,mode):
    r=np.asarray(rate,dtype=float)
    if not np.isfinite(r).all() or np.any(r<0) or tau<0 or mode not in MODES: raise ValueError('Invalid dead-time inputs')
    return 1/(1+r*tau) if mode=='nonparalyzable' else np.exp(-r*tau)

def survival(rate,tau,window,mode):
    """Joint probability, not a product of independent overlapping vetoes.

    Nonparalyzable dead time is triggered by accepted pulses even if subsequently
    vetoed by pileup. Isolation tests the ORIGINAL input stream. For a Poisson
    input the renewal residual-life calculation gives the expression below.
    """
    r=np.asarray(rate,dtype=float)
    if window<0: raise ValueError('Invalid pileup window')
    live=dead_live(r,tau,mode)
    if mode=='paralyzable': return np.exp(-r*(max(tau,window)+window))
    return live*(1+r*min(window,tau))*np.exp(-2*r*window)

def quadrature(model,n):
    lam=math.log(2)/model['nuclearData']['halfLifeSeconds'];t=model['settings']['durationSeconds']
    span=-math.expm1(-lam*t);x,w=np.polynomial.legendre.leggauss(n)
    q=1-span*(1-x)/2;w1=w/2;w2=w1*q/(1-span/2)
    return q,w1,w2,span/lam,span*(2-span)/(2*lam)

def grouping(ids,experiment,opt):
    seg=experiment['scanner']['geometry']['segmentation'];mode=opt['grouping']
    if mode in ('mini-block','block'):
        for k in ('crystalsPerMiniTangential','crystalsPerMiniAxial','miniBlocksTangential','miniBlocksAxial'):
            if type(seg.get(k)) is not int or seg[k]<1: raise ValueError('Rate grouping needs integer physical segmentation')
    if mode=='crystal':nt=nz=1
    elif mode=='mini-block':nt=seg['crystalsPerMiniTangential'];nz=seg['crystalsPerMiniAxial']
    elif mode=='block':nt=seg['miniBlocksTangential']*seg['crystalsPerMiniTangential'];nz=seg['miniBlocksAxial']*seg['crystalsPerMiniAxial']
    else:nt=opt['electronicsTangential'];nz=opt['electronicsAxial']
    names=[];lookup={};indices=[]
    for detector in ids:
        face,t,z=detector.split(':');key=(face,(int(t)-1)//nt,(int(z)-1)//nz)
        if key not in lookup:lookup[key]=len(names);names.append('%s:%d:%d'%key)
        indices.append(lookup[key])
    return np.asarray(indices,dtype=np.int32),names

@progress_io.stage('Electronics response')
@arrays.transaction
def acquisition(root,s,op,progress=lambda p:None):
    root=Path(root);k=validate(s);d=s['rateEffectsModel'];opt=d['settings']
    from miphys_intrinsic_pipeline_v93 import detector_model
    response=psf.Response.load(op.root,detector_model(s));measured=root/'detector-readout'
    singles=arrays.load(root/'randoms-v104/singles-start-cps.npy',allow_pickle=False)
    group,names=grouping(response.ids,s['experiment'],opt);loads=np.bincount(group,weights=singles,minlength=len(names))
    q,w1,w2,i1,i2=quadrature(s['countStatisticsModel'],opt['timeNodes'])
    live=survival(q[:,None]*loads[None,:],opt['deadTimeNs']*1e-9,opt['pileupWindowNs']*1e-9,opt['deadTimeMode'])
    processor=np.ones(len(q));prompt_before=np.zeros(len(q));yield_=s['countStatisticsModel']['nuclearData']['positronYield']
    original_bg=root/'randoms-v104/background';meta=psf.inventory(measured,response.model)
    # Existing per-face topology guarantees two distinct singles-processing groups
    # for every pair. Custom electronics tiles never bridge detector faces.
    required=sum(np.prod(x['shape'])*8 for x in meta['blocks'])*2
    if shutil.disk_usage(root).free<required*1.05: raise ValueError('Insufficient disk for saved rate survival and post-loss randoms')
    def curves(a):return live[:,group[response.groups[a]]]
    random_prompt=np.zeros(len(q))
    if opt['coincidenceDeadTimeNs']:
        for a,b,y in psf.iter_blocks(measured,verify=True):
            bg=arrays.load(original_bg/psf.block_name(a,b),allow_pickle=False);primary=np.maximum(np.asarray(y)-bg,0.)
            A,B=curves(a),curves(b)
            prompt_before+=yield_*q*np.einsum('ni,ij,nj->n',A,primary,B,optimize=True)
            random_prompt+=(k/i2)*q*q*np.einsum('ni,ij,nj->n',A,bg,B,optimize=True)
            progress(dict(stage='Rate effects: coincidence processor load',facePair=[a,b],updatedAt=time.time()))
        processor=dead_live(prompt_before+random_prompt,opt['coincidenceDeadTimeNs']*1e-9,opt['coincidenceDeadTimeMode'])
    folder=root/'rate-effects-v105';folder.mkdir(exist_ok=True)
    factors=folder/'primary-survival';background=folder/'random-background'
    factors.mkdir(exist_ok=True);background.mkdir(exist_ok=True)
    identity=hashlib.sha256(json.dumps(dict(model=d,randoms=psf.digest(root/'randoms-report.json'),
        requestModels=s['countStatisticsModel'],grouping=names,group=group.tolist(),implementation=psf.digest(Path(__file__))),sort_keys=True).encode()).hexdigest()
    matched = s.get('matchedRateVersion') == 1
    tables = None
    if matched:
        import miphys_rate_tables as rt
        nf=len(response.groups)
        local,ng=rt.local_layout(group,nf)
        if any(not np.array_equal(idx,np.arange(a*len(local),(a+1)*len(local))) for a,idx in enumerate(response.groups)):
            raise ValueError('Matched electronics require canonical detector order')
        target=folder/'matched'
        target.mkdir(exist_ok=True)
        np.save(target/'local.npy',local,allow_pickle=False)
        files={'local':rt.digest(target/'local.npy')}
        if opt['coincidenceDeadTimeNs']:
            # The global prompt processor must see the primary from the chosen readout.
            np.savez(target/'inputs.npz',live=live,q=q,w1=w1,w2=w2,randomPrompt=random_prompt)
            files['inputs']=rt.digest(target/'inputs.npz')
        else:
            tables=rt.new_tables(target,nf,ng,bool(s['acquisitionPhysics'].get('randoms')))
    fblocks=[];rblocks=[];blocks=[];before_true=before_random=after_true=after_random=0.;smallest=1.
    for j,(a,b,y) in enumerate(psf.iter_blocks(measured,verify=True)):
        name=psf.block_name(a,b);bg=arrays.load(original_bg/name,allow_pickle=False)
        primary=np.maximum(np.asarray(y)-bg,0.);A,B=curves(a),curves(b)
        if tables is None:
            F=np.clip((A.T*(w1*processor))@B,0,1);G=np.clip((A.T*(w2*processor))@B,0,1)
        else:
            rt.write_pair(tables,a,b,live[:,a*ng:(a+1)*ng],live[:,b*ng:(b+1)*ng],w1,w2)
            F=np.broadcast_to(rt.expand(tables['primary'],a,b,local),primary.shape)
            G=rt.expand(tables['random'],a,b,local) if 'random' in tables else 0.
        out_primary=primary*F;out_random=bg*G
        before_true+=float(primary.sum())*k;before_random+=float(bg.sum())*k
        after_true+=float(out_primary.sum())*k;after_random+=float(out_random.sum())*k;smallest=min(smallest,float(F.min()))
        save_array(factors/name,F);fblocks.append(receipt(factors,a,b))
        save_array(background/name,out_random);rblocks.append(receipt(background,a,b))
        del y
        save_array(measured/name,out_primary+out_random);blocks.append(receipt(measured,a,b))
        progress(dict(stage='Dead time and pileup: coupled pair expectations',facePairsDone=j+1,facePairsTotal=len(meta['blocks']),updatedAt=time.time()))
    for destination,items,units in [(factors,fblocks,'dimensionless primary survival'),(background,rblocks,'expected random counts / exposureSeconds')]:
        atomic(destination/'blocks.json',dict(contract=psf.CONTRACT,model=response.model,identity=identity,blocks=items,units=units))
    meta.update(blocks=blocks,inputSum=(after_true+after_random)/k,outputSum=(after_true+after_random)/k,rateEffectsIdentity=identity)
    atomic(measured/'blocks.json',meta)
    accepted=singles*i1*(w1@live)[group]
    for name,value in [('group-index.npy',group),('group-input-start-cps.npy',loads),('group-survival.npy',live),('decay-fraction.npy',q),('coincidence-live.npy',processor),('singles-accepted-counts.npy',accepted)]:save_array(folder/name,value)
    with (folder/'singles.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['detector_id','group_id','input_start_cps','input_expected_counts','accepted_expected_counts'])
        writer.writerows(zip(response.ids,[names[x] for x in group],singles,singles*i1,accepted))
    atomic(folder/'groups.json',dict(grouping=opt['grouping'],ids=names,scope='tiles within each face; distinct faces never share a singles processor'))
    arrays.commit()
    if matched:
        if tables is not None:
            files.update(rt.finish_tables(target,tables))
        projector=s['mergedProjectorV286']
        marker=dict(version=1,identity=identity,groupsPerFace=ng,faces=nf,positions=len(local),
                    files=files,model=d,geometrySha256=projector['geometryManifestSha256'],
                    responseSha256=projector.get('responseManifestSha256'),
                    maximumGroupInputCps=float(loads.max()),
                    acceptedExpectedSingles=float(accepted.sum()),inputExpectedSingles=float(singles.sum()*i1))
        atomic(target/'receipt.json',marker)
    inventory=[dict(file=str(p.relative_to(root)),bytes=arrays.size(p),sha256=psf.digest(p)) for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='inventory.json']
    atomic(folder/'inventory.json',dict(files=inventory));ip=folder/'inventory.json'
    report=dict(contract=CONTRACT,model=d,identity=identity,inventory=dict(file=str(ip.relative_to(root)),bytes=arrays.size(ip),sha256=psf.digest(ip)),
        groups=len(names),grouping=opt['grouping'],maximumGroupInputCps=float(loads.max()),
        maximumDeadTimeOccupancy=float(loads.max()*opt['deadTimeNs']*1e-9),maximumPileupOccupancy=float(loads.max()*opt['pileupWindowNs']*1e-9),
        inputExpectedSingles=float(singles.sum()*i1),acceptedExpectedSingles=float(accepted.sum()),
        primaryBefore=before_true,primaryAfter=after_true,randomBefore=before_random,randomAfter=after_random,
        promptsBefore=before_true+before_random,promptsAfter=after_true+after_random,
        minimumPrimarySurvival=smallest,minimumCoincidenceLive=float(processor.min()),
        timeQuadrature=dict(variable='exp(-lambda*t)',nodes=len(q),convergence='refine timeNodes independently; no automatic convergence claim'),
        limitations=['energy-accepted uncollided singles load only; pre-window triggers and scattered singles omitted',
          'independent Poisson group loads ignore annihilation-partner correlations',
          'stationary renewal formulas at each decay quadrature node; no scan-edge transient',
          'pileup rejects overlaps; no summed energy, pulse shape or timing migration',
          'coincidence processor uses a Poisson-rate approximation',
          'fixed known-source correction, not independently measured live time',
          'optional Poisson count noise omits dead-time-induced count covariance'])
    if s.get('scatterModel'):
        report['limitations'][0]='group loads include accepted uncollided and scattered singles; pre-window triggers omitted'
        report['correlatedBefore']=before_true;report['correlatedAfter']=after_true
    atomic(root/'rate-effects-report.json',report)
    audit=json.loads((root/'randoms-report.json').read_text());audit.update(rateEffectsIdentity=identity,
        primaryBeforeRateCounts=before_true,randomBeforeRateCounts=before_random,primaryExpectedCounts=after_true,
        randomExpectedCounts=after_random,randomEquivalentRateSum=after_random/k,
        randomFraction=after_random/(after_true+after_random) if after_true+after_random else 0.)
    if matched:audit['preLossRandomEquivalentRateSum']=before_random/k
    atomic(root/'randoms-report.json',audit)
    return report

def load(parent,expected_model):
    parent=Path(parent);s=json.loads((parent/'request.json').read_text());validate(s)
    report=json.loads((parent/'rate-effects-report.json').read_text())
    if report.get('contract')!=CONTRACT or report.get('model')!=s['rateEffectsModel']:raise ValueError('Rate model mismatch')
    entry=report['inventory'];ip=parent/entry['file']
    if entry['file']!='rate-effects-v105/inventory.json' or arrays.size(ip)!=entry['bytes'] or psf.digest(ip)!=entry['sha256']:raise ValueError('Rate inventory checksum mismatch')
    for item in json.loads(ip.read_text())['files']:
        p=(parent/item['file']).resolve()
        if not p.is_relative_to((parent/'rate-effects-v105').resolve()) or arrays.size(p)!=item['bytes'] or psf.digest(p)!=item['sha256']:raise ValueError('Rate component checksum mismatch')
    measured=psf.inventory(parent/'detector-readout',expected_model)
    if measured.get('rateEffectsIdentity')!=report['identity']:raise ValueError('Rate acquisition identity mismatch')
    result=[]
    for name in ('primary-survival','random-background'):
        folder=parent/'rate-effects-v105'/name;meta=psf.inventory(folder,expected_model)
        if meta.get('identity')!=report['identity'] or [(x['faces'],x['shape']) for x in meta['blocks']]!=[(x['faces'],x['shape']) for x in measured['blocks']]:raise ValueError('Rate topology/identity mismatch')
        for a,b,x in psf.iter_blocks(folder,verify=True):
            if name=='primary-survival' and np.any(x>1):raise ValueError('Invalid rate survival')
        result.append(lambda a,b,folder=folder:arrays.load(folder/psf.block_name(a,b),allow_pickle=False))
    return *result,report

def background(parent,expected_model):
    _,random,report=load(parent,expected_model)
    audit=json.loads((Path(parent)/'randoms-report.json').read_text())
    if audit.get('rateEffectsIdentity')!=report['identity']:raise ValueError('Post-loss randoms identity mismatch')
    return random,audit


def prepare_matched(root, s, op):
    """Freeze only electronics inputs. AB6 supplies the actual primary and scatter.

    Without a global coincidence processor the time-integrated survival depends
    only on singles. Otherwise rate_survival.prepare finishes the tables during
    acquisition with the matched prompt load, before count noise.
    """
    import miphys_rate_tables as rt
    from miphys_scatter_pipeline_v94 import response_model
    exposure = validate(s)
    model = s['rateEffectsModel']
    opt = model['settings']
    response = psf.Response.load(op.root, response_model(s))
    group, names = grouping(response.ids, s['experiment'], opt)
    nf = len(response.groups)
    local, ng = rt.local_layout(group, nf)
    if any(not np.array_equal(idx, np.arange(a*len(local), (a+1)*len(local)))
           for a, idx in enumerate(response.groups)):
        raise ValueError('Matched electronics require canonical detector order')
    singles = arrays.load(root/'randoms-v104/singles-start-cps.npy', allow_pickle=False)
    loads = np.bincount(group, weights=singles, minlength=len(names))
    q, w1, w2, i1, i2 = quadrature(s['countStatisticsModel'], opt['timeNodes'])
    live = survival(q[:, None]*loads[None, :], opt['deadTimeNs']*1e-9,
                    opt['pileupWindowNs']*1e-9, opt['deadTimeMode'])
    target = root/'rate-effects-v105/matched'
    target.mkdir(parents=True, exist_ok=True)
    np.save(target/'local.npy', local, allow_pickle=False)
    files = {'local': rt.digest(target/'local.npy')}
    randoms = bool(s['acquisitionPhysics'].get('randoms'))
    if opt['coincidenceDeadTimeNs']:
        prompt = np.zeros(len(q))
        if randoms:
            folder = root/'randoms-v104/background'
            for entry in json.loads((folder/'blocks.json').read_bytes())['blocks']:
                a, b = entry['faces']
                bg = arrays.load(folder/psf.block_name(a, b), allow_pickle=False)
                if hashlib.sha256(np.ascontiguousarray(bg, dtype='<f8')).hexdigest() != entry['dataSha256']:
                    raise ValueError('Randoms background changed before electronics preparation')
                left, right = live[:, a*ng+local], live[:, b*ng+local]
                prompt += (exposure/i2)*q*q*np.einsum('ni,ij,nj->n', left, bg, right, optimize=True)
        np.savez(target/'inputs.npz', live=live, q=q, w1=w1, w2=w2, randomPrompt=prompt)
        files['inputs'] = rt.digest(target/'inputs.npz')
    else:
        tables = rt.new_tables(target, nf, ng, randoms)
        for b in range(nf):
            for a in range(b):
                rt.write_pair(tables, a, b, live[:, a*ng:(a+1)*ng], live[:, b*ng:(b+1)*ng], w1, w2)
        files.update(rt.finish_tables(target, tables))
    identity = hashlib.sha256(json.dumps(dict(model=model, files=files,
        singles=psf.digest(root/'randoms-v104/singles-start-cps.npy'),
        requestModels=s['countStatisticsModel'], grouping=names, group=group.tolist(),
        implementation=psf.digest(Path(__file__))), sort_keys=True).encode()).hexdigest()
    projector = s['mergedProjectorV286']
    atomic(target/'receipt.json', dict(version=1, identity=identity, groupsPerFace=ng, faces=nf,
        positions=len(local), files=files, model=model, geometrySha256=projector['geometryManifestSha256'],
        responseSha256=projector.get('responseManifestSha256'), maximumGroupInputCps=float(loads.max()),
        acceptedExpectedSingles=float((singles*i1*(w1@live)[group]).sum()),
        inputExpectedSingles=float(singles.sum()*i1)))
