"""One web submission, one MPI lifetime. Stage records stay independently readable."""
import fcntl
import gc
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
    from ram_scanner import setup
    setup(w,config,workspace)
    if config.get('background') and config.get('dataset'):
        inline.finish_backgrounds(w,config)
    initial = load(first/'execution.json')
    mode = config['strategy']
    scanning = config['acquire']
    require(mode in ('ultrafast','conventional','onfly') and initial['mode']==mode,'Invalid strategy')
    require(w.size==initial['nodes']*initial['ranksPerNode'],'Placement changed')
    readout = Path(initial['matchedReadout'])
    inline_source = config['inlineSource']
    acq = Path(load(first/'request.json')['acquisition']).resolve()
    scanner = load(first/'scanner-plan.json')
    job = None
    temp = None
    lock = None
    if not w.rank:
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
        job=dict(acquisition=str(acq),acquisitionSha=digest(acq/'request.json'),
                 geometrySha=scanner['geometryManifestSha256'],responseSha=scanner['responseManifestSha256'],
                 shape=list(st['shape']),pairs=initial['incidentPairs'],nodes=initial['nodes'],rpn=initial['ranksPerNode'],
                 factorRoot=str(factors) if factors else None,factorSha=digest(factors/'manifest.json') if factors else None,
                 pending=str(Path(temp.name)/'readout') if generate else None)
        del st
    job=broadcast(w,job)
    session=Session(w.rank,job) if mode=='ultrafast' else None
    history=[]
    def start(label,index,folder):
        gc.collect()
        if not w.rank:
            progress.update(index=index,stage=label,updated=time.time())
            atomic(workspace/'batch-status.json',progress)
            print(label,mode,flush=True)
        os.chdir(folder)
        barrier(w)
        if mode=='onfly':io_audit.begin()
        if session:session.begin(label)
    def finish(label):
        if mode=='onfly':io_audit.finish(w,workspace,label)
        if session:
            report(w,session,job,workspace,history,initial['ranks'])
            if not w.rank:
                for key in ('geometryLoads','angularLoads','pairLoads','tableLoads','attenuationLoads'):
                    require(sum(h[key] for h in history)<=w.size,'Resident block was reloaded '+key)
                progress['reuse']=[{k:v for k,v in row.items() if k!='processes'} for row in history]
        barrier(w)
    if job['pending']:
        start('acquire',0,first)
        pending=Path(job['pending'])
        acquire(SimpleNamespace(execution_plan=first/'execution.json',build=ROOT,out=pending,inline=True,session=session),w)
        finish('acquire')
        if not w.rank:
            from matched_readout import read_manifest
            doc=read_manifest(pending,state(first,scanner,acquiring=True),scanner)
            require(doc['positiveBins']>0 and doc['measuredSignal']>0,'Empty measurement')
            pending.rename(readout)
            temp.cleanup()
            receipt.readout('generated',state(first,scanner,acquiring=True))
            if scanning:
                inline.check(first,True)
                progress['done']=1
    if not w.rank:
        if lock:lock.close()
        progress['readoutSha256']=digest(readout/'blocks.json')
    sha=broadcast(w,progress.get('readoutSha256'))
    measured=None
    # One validated observation set per batch on the coordinator. Stages
    # still validate their own sealed measurement and correction metadata.
    observation_cache = {} if not w.rank else None
    for i,item in enumerate(stages):
        if i==0 and scanning:continue
        folder=Path(item['folder'])
        label='recon-%02d'%(i+1-int(scanning))
        os.chdir(folder)
        if not w.rank:
            require(digest(readout/'blocks.json')==sha,'Measurement changed')
            if not (i==0 and job['pending']):receipt.readout('reused',state(folder,scanner))
            if inline_source:inline.check(folder)
        start(label,i,folder)
        solve(SimpleNamespace(execution_plan=folder/'execution.json',build=ROOT,out=folder,
              mode=mode,fixture=None,trace=trace,session=session,readout=readout,
              observation_cache=observation_cache,readout_sha=sha),w)
        finish(label)
        if not w.rank:
            r=load(folder/'summary.json')
            recipe=load(folder/'request.json')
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
