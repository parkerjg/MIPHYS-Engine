"""One MPI invocation. Standalone acquisition and solve functions remain callable."""
from collections import Counter
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import io_audit
from acquire import acquire
from exchange import Wire
from frozen import load
from inputs import state
from matched_readout import read_manifest
from plan import atomic,digest
from resident import require,Session
from run import solve


def barrier(w):
    if w.lib.stage_barrier():
        raise RuntimeError('MPI stage barrier failed')


def report(w,session,job,folder,history,assignments=None):
    barrier(w)
    local=session.finish()
    if w.rank:
        w.tell(json.dumps(local,allow_nan=False).encode(),0)
        return
    rows=[local]+[json.loads(w.hear(i).tobytes()) for i in range(1,w.size)]
    hosts=Counter()
    identities=[]
    if assignments is not None:
        from execution import assignment_end
        require(len(assignments)==w.size,'Unexpected rank count in resident plan')
    end=0
    for i,r in enumerate(rows):
        # A resident V2 plan may place whole saved chunks on their owner.
        # Validate each interval against the first stage, including old equal cuts.
        begin=end
        end=(job['pairs']*(i+1)//w.size if assignments is None else
             assignment_end(assignments[i],begin,job['pairs']))
        require((r['rank'],r['lo'],r['hi'])==(i,begin,end),'Invalid rank coverage')
        identities.append((r['host'],r['pid']))
        hosts[r['host']]+=r['peakRankGiB']
    require(end==job['pairs'],'Incomplete resident plan')
    require(len(set(identities))==w.size,'Duplicate MPI process')
    require(len(hosts)==job['nodes'] and set(Counter(h for h,p in identities).values())=={job['rpn']},
            'Unexpected MPI placement')
    if history:
        require(identities==history[0]['processes'],'MPI workers changed between stages')
    def total(key):return sum(r[key] for r in rows)
    fields=('geometryLoads','geometryBytes','angularLoads','angularBytes','angularBindings',
            'pairLoads','attenuationLoads','timingPackets','tableLoads','endpointPairsBuilt','scannerVectorBytes')
    rec={key:total(key) for key in fields}
    rec.update(stage=session.name,processes=identities,largestNodeSumRankPeaksGiB=max(hosts.values()),
               maxRankSeconds=max(r['seconds'] for r in rows))
    history.append(rec)
    atomic(folder/(session.name+'-ranks.json'),rows)
    print('Resident',session.name,'geometry bytes',rec['geometryBytes'],'angular bytes',rec['angularBytes'],
          'endpoint builds',rec['endpointPairsBuilt'],flush=True)


def execute(folder,w,build,controls,fly_only=False):
    from check import raw,volumes
    start=time.monotonic()
    job=load(folder/'batch.json')
    require(job['nodes']*job['rpn']==w.size,'Unexpected rank count')
    out=folder/('onfly' if fly_only else 'batch')
    acq=Path(job['acquisition'])
    history=[]
    recipes=job['recipes']
    if not w.rank:
        out.mkdir()
        for name,sha in load(folder/'pinned.json').items():
            require(digest(folder/name)==sha,'Plan changed '+name)
        require(digest(acq/'request.json')==job['acquisitionSha'] and digest(acq/'truth.npy')==job['truthSha'],
                'Acquisition snapshot changed')
        print('CASE',folder.name,'effects',job['effects'],'recipes',recipes,flush=True)
    barrier(w)
    def scan(dest,mode,session=None):
        pending=dest.with_name(dest.name+'.partial')
        stage=folder/'step00'
        if mode=='onfly':io_audit.begin()
        if session:session.begin('acquire')
        acquire(SimpleNamespace(execution_plan=stage/(mode+'.json'),build=build,out=pending,
                                inline=True,session=session),w)
        if mode=='onfly':io_audit.finish(w,dest.parent,dest.name)
        if session:report(w,session,job,out,history)
        else:barrier(w)
        if not w.rank:
            plan=load(folder/'scanner.json')
            doc=read_manifest(pending,state(stage,plan,acquiring=True),plan)
            require(doc['positiveBins']>0 and doc['measuredSignal']>0,'Empty measurement')
            pending.rename(dest)
        barrier(w)

    readout=out/'readout'
    def recon(dest,i,mode,session=None):
        if not w.rank:
            require(digest(readout/'blocks.json')==sha,'Readout changed')
        barrier(w)
        gc.collect()
        if mode=='onfly':io_audit.begin()
        if session:session.begin(dest.name)
        step=folder/('step%02d'%i)
        solve(SimpleNamespace(execution_plan=step/(mode+'.json'),build=build,mode=mode,
               fixture=None,trace=controls,session=session,out=dest,readout=readout),w)
        if mode=='onfly':io_audit.finish(w,dest.parent,dest.name)
        if session:report(w,session,job,out,history)
        else:barrier(w)
        if not w.rank:
            summary=load(dest/'summary.json')
            recipe=recipes[i-1]
            if mode=='onfly':
                require(len(summary['workerReports'])==w.size and all(
                    'fly' in r and r['setupIO']['geometryPayloadBytes']==0 and r['warmIO']['geometryPayloadBytes']==0
                    and r['setupIO']['coefficientReadBytes']==0 for r in summary['workerReports']),
                    'On-the-fly I/O or execution mismatch')
            require(summary['readoutSha']==sha and summary['complete'] and summary['mode']==mode
                and summary['completedUpdates']==24 and summary['empiricalDetectorCorrection']==(12 in recipe)
                and summary['attenuationCorrection']==(3 in recipe),'Recipe validation failed')
            for effect,report_name,key in ((1,'positronRange','correction'),(2,'nonCollinearity','correction'),
                    (4,'scatter','applied'),(5,'geometricDetector','energyEfficiency'),(6,'geometricDetector','detectorPsf'),
                    (8,'randoms','applied'),(9,'rateEffects','applied'),(10,'timing','applied'),(11,'crystalNormalization','applied')):
                require(bool(summary.get(report_name,{}).get(key))==(effect in recipe),'Wrong correction '+str(effect))
            if 12 in job['effects'] and 12 not in recipe:
                require(summary['auditPolicy']=='exclude-structural-zeros' and summary['exclusionSha'],'Missing support audit')
            atomic(dest/'complete.json',dict(summarySha=digest(dest/'summary.json'),readoutSha=sha,
                   measuredSha=summary['measuredSha'],images={n:digest(dest/n) for n in summary['images']}))
        barrier(w)

    if fly_only:
        scan(readout,'onfly')
        sha=digest(readout/'blocks.json')
        samples=set()
        for i,recipe in enumerate(recipes,1):
            dest=out/('recon-%02d'%i)
            recon(dest,i,'onfly')
            if not w.rank:samples.add(load(dest/'summary.json')['measuredSha'])
        if not w.rank:
            require(len(samples)==1 and digest(readout/'blocks.json')==sha,'Measured data changed')
            atomic(folder/'result.json',dict(case=folder.name,passed=True,controls=False,
                mode='onfly',effects=job['effects'],recipes=recipes,ranks=w.size,
                measuredSha=samples.pop(),readoutSha=sha,acquisitionSha=job['acquisitionSha'],
                sourceSha=digest(Path(__file__).with_name('SHA256SUMS')),elapsedSeconds=time.monotonic()-start))
            print('PASS CASE',folder.name,'matrix-free pipeline',len(recipes),'recipes',flush=True)
        barrier(w)
        return
    session=Session(w.rank,job)
    scan(readout,'ultrafast',session)
    sha=digest(readout/'blocks.json')
    measured=set()
    checks=[]
    for i,recipe in enumerate(recipes,1):
        dest=out/('recon-%02d'%i)
        recon(dest,i,'ultrafast',session)
        if not w.rank:
            measured.add(load(dest/'summary.json')['measuredSha'])
            if controls and recipes.index(recipe)<i-1:
                checks.append(dict(reference='repeat',step=i,**volumes(out/('recon-%02d'%(recipes.index(recipe)+1)),dest,recipe)))
    del session
    gc.collect()
    if not w.rank:
        total=lambda key:sum(h[key] for h in history)
        require(total('pairLoads')==w.size and total('geometryLoads') in (0,w.size)
            and total('angularLoads') in (0,w.size) and total('geometryLoads')+total('angularLoads')>=w.size,
            'Invalid resident geometry coverage')
        require(total('tableLoads')==(w.size if 12 in job['effects'] else 0),'Unexpected response reads')
        require(len(measured)==1,'Multiple measured inputs')
        elapsed=time.monotonic()-start
    barrier(w)
    if controls:
        for mode in ('ultrafast','conventional','onfly'):
            ctrl=folder/mode
            if not w.rank:ctrl.mkdir()
            barrier(w)
            scan(ctrl/'readout',mode)
            if not w.rank:checks.append(dict(reference=mode,step=0,**raw(readout,ctrl/'readout')))
            for i,recipe in enumerate(recipes,1):
                if recipes.index(recipe)!=i-1:continue
                dest=ctrl/('recon-%02d'%i)
                recon(dest,i,mode)
                if not w.rank:checks.append(dict(reference=mode,step=i,**volumes(out/dest.name,dest,recipe)))
            barrier(w)
    if not w.rank:
        require(sha==digest(readout/'blocks.json'),'Raw measurement changed')
        result=dict(case=folder.name,controls=controls,jobId=os.environ.get('SLURM_JOB_ID','local'),
            stages=[{k:v for k,v in h.items() if k!='processes'} for h in history],readoutSha=sha,
            measuredSha=measured.pop(),recipes=recipes,effects=job['effects'],ranks=w.size,pairs=job['pairs'],
            shape=job['shape'],acquisitionSha=job['acquisitionSha'],truthSha=job['truthSha'],
            sourceSha=digest(Path(__file__).with_name('SHA256SUMS')),geometrySha=job['geometrySha'],
            responseSha=job['responseSha'],elapsedSeconds=elapsed,comparisons=checks,
            passed=all(c['passed'] for c in checks))
        atomic(folder/'result.json',result)
        require(result['passed'],'Numerical disagreement in '+folder.name)
        print('PASS CASE',folder.name,'recipes',len(recipes),'readout',sha,flush=True)
    barrier(w)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--batch-only',action='store_true')
    group.add_argument('--onfly-only',action='store_true')
    args=p.parse_args()
    w=Wire(args.build/'wire.so')
    try:
        for folder in args.folders:execute(folder.resolve(strict=True),w,args.build,not (args.batch_only or args.onfly_only),args.onfly_only)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        w.lib.die()
        raise
    if w.lib.done():raise RuntimeError('MPI finalization failed')
