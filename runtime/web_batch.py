"""One web submission, one MPI lifetime. Stage records stay independently readable."""
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import io_audit
import miphys_ab6_inline as inline
import reqon_ab6_report as receipt
from acquire import acquire
from batch import barrier, report
from exchange import Wire
from frozen import load
from inputs import state
from plan import atomic, digest
from resident import require, Session
from run import solve

ROOT = Path(__file__).resolve().parent
KEYS = ('positronRange','nonCollinearity','attenuation','scatter','energyEfficiency',
        'detectorPsf','countStatistics','randoms','rateEffects','tof','crystalNormalization','empiricalDetector')


def acquisition_effects(st, doc, generated):
    """Check the sealed forward model independently of any reconstruction switches."""
    identity = doc['identity']
    detector = identity.get('detectorModels', {})
    physics = st['q']['acquisitionPhysics']
    # #3 belongs to the acquisition even if a replay deliberately omits AC.
    attenuation = doc.get('attenuation',bool(physics.get('attenuation')))
    if generated:require(attenuation == bool(st['attenuation']), 'Invalid #3 acquisition receipt')
    present = ('positronRange' in identity, 'nonCollinearity' in identity, attenuation,
               'scatter' in identity, 'energyEfficiency' in detector, 'detectorPsf' in detector,
               'physicalCounts' in doc, 'randoms' in identity, 'rateEffects' in identity,
               'timing' in identity, 'crystalVariation' in identity, bool(identity['responseSha']))
    for index, enabled in enumerate(present, 1):
        name = 'crystalVariation' if index == 11 else KEYS[index-1]
        require(bool(physics.get(name)) == enabled, f'Acquisition effect #{index} differs from sealed data')
    return [i for i, enabled in enumerate(present, 1) if enabled]


def broadcast(w, data):
    if w.rank:
        return json.loads(w.hear(0).tobytes())
    payload = json.dumps(data, allow_nan=False).encode()
    for worker in range(1,w.size):
        w.tell(payload,worker)
    return data


def run(w, config, progress, *, workspace=ROOT, trace=False):
    stages = config['stages']
    first = Path(stages[0]['folder'])
    from ram_scanner import setup,fan,immutable
    hm_meta = config.get("hm", {}).pop("_coordinator", None)
    if config.get('hm'):
        from miphys import monte_carlo
        if not w.rank:
            progress.update(stage='transport' if 'package' in config['hm'] else 'import', updated=time.time())
            atomic(workspace/'batch-status.json', progress)
        hm_meta = monte_carlo.start(w, config['hm'], hm_meta, Path(config['dataset']))
        if not w.rank:
            progress.update(stage='setup', listmodeSha256=hm_meta['sha256'], updated=time.time())
            atomic(workspace/'batch-status.json', progress)
    setup(w,config,workspace)
    if config.get('background') and config.get('dataset'):
        inline.finish_backgrounds(w,config)
    initial = json.loads(fan(w,None if w.rank else (first/'execution.json').read_bytes()))
    mode = config['strategy']
    scanning = config['acquire']
    require(mode in ('ultrafast','conventional','onfly') and initial['mode']==mode,'Invalid strategy')
    require(w.size==initial['nodes']*initial['ranksPerNode'],'Placement changed')
    readout = Path(initial['matchedReadout'])
    inline_source = config['inlineSource']
    acq = Path(broadcast(w,None if w.rank else load(first/'request.json')['acquisition'])).resolve()
    scanner = load(first/'scanner-plan.json')
    job = None
    temp = None
    lock = None
    if not w.rank:
        previous = None
        shared = []
        requests = []
        last_directional = -1
        for item in stages:
            folder = Path(item['folder'])
            for name,key in [('request.json','request'),('execution.json','execution'),('scanner-plan.json','scanner')]:
                require(digest(folder/name)==item[key], 'Staged input changed '+name)
            spec = load(folder/'execution.json')
            request = load(folder/'request.json')
            require(Path(request['acquisition']).resolve()==acq and spec['scannerRun']==str(folder)
                    and spec['scannerPlan']==str(folder/'scanner-plan.json')
                    and all(spec[k]==initial[k] for k in ('mode','nodes','ranksPerNode','threadsPerRank','matchedReadout','incidentPairs'))
                    and load(folder/'scanner-plan.json')==scanner,'Incompatible stage')
            if config['background']:
                inline.bind(folder)
            raw = (folder/'request.json').read_bytes()
            requests.append(hashlib.sha256(raw).hexdigest())
            request=json.loads(raw)
            if request['corrections'].get('empiricalDetector'):
                last_directional = len(requests)-1
            # A single decision for all MPI ranks. The scanner and acquisition
            # are fixed above. Additive terms and the image-space range
            # operator do not change the native projector or MPI routes.
            signature = {k:v for k,v in request.items() if k not in ('iterations','subsets')}
            signature['corrections'] = {k:v for k,v in request['corrections'].items()
                                        if k not in ('randoms','scatter','positronRange')}
            current = (signature, spec['ranks'])
            shared.append(mode == 'onfly' and previous == current)
            previous = current
        from otf_prepare import check_inputs
        if not load(acq/'request.json').get('ramPlan') and not (mode=='onfly' and config.get('replayScene')):
            check_inputs(scanner, mode, load(acq/'request.json'), acq)
        if scanning or config['generate']:
            lock = open(str(readout)+'.lock','a')
            fcntl.flock(lock,fcntl.LOCK_EX)
        generate = not (readout/'blocks.json').is_file()
        require(generate==scanning if scanning else not generate or config['generate'],'Expected the reviewed measurement')
        st = state(first,scanner,acquiring=generate,metadata_only=True)
        if not generate and not st["attenuation"]:
            for item in stages[1:]:
                folder = Path(item["folder"])
                if load(folder/"request.json")["corrections"].get("attenuation"):
                    st = state(folder,scanner,metadata_only=True)
                    break
        factors = st['attenuation'][0] if st['attenuation'] else None
        if generate:
            temp=tempfile.TemporaryDirectory(dir=readout.parent,prefix='.ab6-')
        job=dict(acquisition=str(acq),acquisitionSha=digest(acq/'request.json'),shared=shared,requests=requests,
                 lastDirectional=last_directional,
                 geometrySha=scanner['geometryManifestSha256'],responseSha=scanner['responseManifestSha256'],
                 shape=list(st['shape']),pairs=initial['incidentPairs'],nodes=initial['nodes'],rpn=initial['ranksPerNode'],
                 factorRoot=str(factors) if factors else None,factorSha=digest(factors/'manifest.json') if factors else None,
                 pending=str(Path(temp.name)/'readout') if generate else None)
        del st
    job=broadcast(w,job)
    operator_cache = {} if mode == 'onfly' and len(stages)>1 else None
    observation_cache = {} if not w.rank else None
    # Both WEBWORLD and file-driven acquisitions have one MPI lifetime.
    # Acquisition-only jobs release each block immediately after publication.
    handoff = observation_cache if scanning and len(stages)>1 else None
    session=Session(w.rank,job) if mode=='ultrafast' else None
    # A measured listmode ingest does not touch the coefficient store.
    # UltraFast starts its resident session on the first projection.
    def projects(label):
        return label != 'acquire' or not config.get('hm') or config['hm']['projectLoad']
    history=[]
    def start(label,index,folder):
        gc.collect()
        path=folder/'request.json'
        raw=fan(w,None if w.rank else path.read_bytes())
        require(hashlib.sha256(raw).hexdigest()==job['requests'][index], 'Bound stage request changed')
        immutable[path]=raw
        if not w.rank:
            require(digest(folder/'execution.json')==stages[index]['execution']
                    and digest(folder/'scanner-plan.json')==stages[index]['scanner'],
                    'Stage assignment or scanner changed')
            progress.update(index=index,stage=label,updated=time.time())
            atomic(workspace/'batch-status.json',progress)
            print(label,mode,flush=True)
        os.chdir(folder)
        barrier(w)
        if mode=='onfly':io_audit.begin()
        if session and projects(label):session.begin(label)
    def finish(label):
        if mode=='onfly':io_audit.finish(w,workspace,label)
        if session and projects(label):
            report(w,session,job,workspace,history,initial['ranks'])
            if not w.rank:
                for key in ('geometryLoads','angularLoads','pairLoads','tableLoads','attenuationLoads'):
                    require(sum(h[key] for h in history)<=w.size,'Resident block was reloaded '+key)
                progress['reuse']=[{k:v for k,v in row.items() if k!='processes'} for row in history]
        barrier(w)
    if job['pending']:
        start('acquire',0,first)
        pending=Path(job['pending'])
        if config.get('hm'):
            config['hm']['_coordinator'] = hm_meta
            del hm_meta
        acquire(SimpleNamespace(execution_plan=first/'execution.json',build=ROOT,out=pending,
                                inline=True,session=session,handoff=handoff,hm=config.get('hm'),
                                operator_cache=operator_cache if job['lastDirectional']>0 else None),w)
        finish('acquire')
        if not w.rank:
            from matched_readout import read_manifest
            st=state(first,scanner,acquiring=True,metadata_only=True)
            doc=read_manifest(pending,st,scanner)
            if 'effectSelection' in config:
                progress['acquisitionEffects']=acquisition_effects(st,doc,True)
                require(progress['acquisitionEffects']==config['effectSelection']['acquisition'],
                        'Acquisition differs from the selected effects')
            require(doc['positiveBins']>0 and doc['measuredSignal']>0,'Empty measurement')
            pending.rename(readout)
            temp.cleanup()
            receipt.readout('generated',st)
            del st,doc
            if scanning:
                inline.check(first,True)
                progress['done']=1
    if not w.rank:
        if lock:lock.close()
        progress['readoutSha256']=digest(readout/'blocks.json')
        if handoff is not None:
            require(handoff['generated_sha']==progress['readoutSha256'],'Generated readout changed')
    sha=broadcast(w,progress.get('readoutSha256'))
    measured=None
    # One validated observation set per batch on the coordinator. Stages
    # still validate their own sealed measurement and correction metadata.
    for i,item in enumerate(stages):
        if i==0 and scanning:continue
        folder=Path(item['folder'])
        label='recon-%02d'%(i+1-int(scanning))
        os.chdir(folder)
        if not w.rank:
            require(digest(readout/'blocks.json')==sha,'Measurement changed')
            if not (i==0 and job['pending']):
                st=state(folder,scanner,metadata_only=True)
                doc=receipt.readout('reused',st)
                if i==0 and 'effectSelection' in config:
                    progress['acquisitionEffects']=acquisition_effects(st,doc,False)
                    require(progress['acquisitionEffects']==config['effectSelection']['acquisition'],
                            'Readout differs from the selected acquisition')
                del st,doc
            if inline_source:inline.check(folder)
        start(label,i,folder)
        solve(SimpleNamespace(execution_plan=folder/'execution.json',build=ROOT,out=folder,
              mode=mode,fixture=None,trace=trace,session=session,readout=readout,
              observation_cache=observation_cache,readout_sha=sha,operator_cache=operator_cache,
              retain_setup=i+1<len(stages) and job['shared'][i+1]),w)
        finish(label)
        if operator_cache is not None and i>=job['lastDirectional']:
            operator_cache.pop('directionalEndpoints',None)
        if not w.rank:
            r=load(folder/'summary.json')
            recipe=load(folder/'request.json')
            require(r['requestSha']==job['requests'][i] and
                    r['executionPlanSha']==item['execution'],'Stage request or layout changed during execution')
            flags=recipe['corrections']
            iterations, subsets = recipe['iterations'], recipe['subsets']
            require(r['complete'] and r['completedUpdates']==iterations*subsets and r['mode']==mode and
                    r['iterations']==iterations and r['subsets']==subsets and
                    r['readoutSha']==sha and digest(readout/'blocks.json')==sha,'Incomplete reconstruction')
            measured=measured or r['measuredSha']
            require(r['measuredSha']==measured,'Detector data changed')
            if 'effectSelection' in config:
                expected = config['effectSelection']['corrections'][i-int(scanning)]
                applied = [k for k, name in enumerate(KEYS, 1) if k != 7 and flags.get(name)]
                require(applied == expected, 'Portable correction selection differs from AB6')
            require(r['empiricalDetectorCorrection']==bool(flags.get(KEYS[11])) and
                    r['attenuationCorrection']==bool(flags.get(KEYS[2])),'Correction mismatch')
            for k,name,key in ((1,'positronRange','correction'),(2,'nonCollinearity','correction'),
                    (4,'scatter','applied'),(5,'geometricDetector','energyEfficiency'),(6,'geometricDetector','detectorPsf'),
                    (8,'randoms','applied'),(9,'rateEffects','applied'),(10,'timing','applied'),(11,'crystalNormalization','applied')):
                require(bool(r.get(name,{}).get(key))==bool(flags.get(KEYS[k-1])),'Correction mismatch '+str(k))
            if scanner['responseManifestSha256'] and not flags.get('empiricalDetector'):
                require(r['auditPolicy']=='exclude-structural-zeros' and r['exclusionSha'],'Missing support audit')
            if mode=='onfly':
                require(all(u.get('fly') and all(not u[t]['geometryPayloadBytes'] and
                        not u[t]['coefficientReadBytes'] for t in ['setupIO','warmIO']) for u in r['workerReports']),
                        'On-the-fly projector check failed')
            require(digest(folder/f'iteration-{iterations:02d}.nii')==digest(folder/'reconstruction.nii'),'Missing final image')
            receipt.results()
            (folder/'complete').write_text('complete\n')
            progress['done']=i+1
        barrier(w)
    if not w.rank:
        progress.update(stage='complete',updated=time.time(),measuredSha=measured)
        atomic(workspace/'batch-status.json',progress)
    barrier(w)


if __name__=='__main__':
    w=Wire(ROOT/'wire.so')
    status=dict(index=0,stage='setup',done=0)
    try:
        spec=ROOT/'batch-web.json'
        require(digest(spec)==sys.argv[1],'Batch manifest changed')
        config=load(spec)
        status.update(batchId=config['batchId'],count=len(config['stages']),mode=config['strategy'])
        run(w,config,status)
    except BaseException as e:
        traceback.print_exc()
        if not w.rank:
            try:
                status.update(failed=True,error=str(e)[:500])
                atomic(ROOT/'batch-status.json',status)
            except Exception:pass
        w.lib.die()
        raise
    if w.lib.done():raise RuntimeError('MPI finalization failed')
