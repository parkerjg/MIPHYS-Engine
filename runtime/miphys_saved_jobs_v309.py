"""Disjoint file ownership and bounded process pools, shared by build and map prep.
Only one coordinator takes a lock. Workers never flock inside numerical loops.
"""
import concurrent.futures as cf, fcntl, importlib, json, multiprocessing as mp, os, signal, subprocess, sys, time, uuid
from pathlib import Path
from miphys_projector_v2 import save_json as atomic

def run_task(spec,index):
    with Path(spec['lease']).open('a+b') as lease:
        fcntl.flock(lease,fcntl.LOCK_SH)
        if json.loads(Path(spec['active']).read_text())['attempt']!=spec['attempt']:raise RuntimeError('Stale saved-geometry worker attempt')
        return getattr(importlib.import_module(spec['module']),spec['function'])(spec['state'],index)

def rank(path):
    spec=json.loads(Path(path).read_text());rank=int(os.environ.get('SLURM_PROCID','0'));n=spec['nodes'];root=Path(spec['work'])
    tasks=iter(range(rank,spec['tasks'],n));pool=cf.ProcessPoolExecutor(max_workers=spec['workers'],mp_context=mp.get_context('spawn'));running={};done=0
    def stop(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,stop)
    try:
        while True:
            while len(running)<spec['workers']:
                i=next(tasks,None)
                if i is None:break
                running[pool.submit(run_task,spec,i)]=i
            if not running:break
            finished,_=cf.wait(running,timeout=2,return_when=cf.FIRST_COMPLETED)
            for f in finished:f.result();running.pop(f);done+=1
            atomic(root/f'rank-{rank}.json',dict(done=done,updatedAt=time.time()))
    finally:
        for p in list((getattr(pool,'_processes',None) or {}).values()):
            if p.is_alive() and running:p.terminate()
        pool.shutdown(wait=True,cancel_futures=True)

def dispatch(module,function,state,tasks,work,workers=1,nodes=1,progress=None):
    work=Path(work)/('attempt-'+uuid.uuid4().hex);work.mkdir(parents=True)
    (work/'heartbeat').mkdir();state=dict(state,heartbeatDir=str(work/'heartbeat'))
    workers=max(1,int(workers));nodes=max(1,int(nodes));spec=dict(module=module,function=function,state=state,tasks=tasks,work=str(work),workers=workers,nodes=nodes)
    spec.update(lease=str(work.parent/'workers.lock'),active=str(work.parent/'active.json'),attempt=work.name)
    with Path(spec['lease']).open('a+b') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic(Path(spec['active']),dict(attempt=work.name))
    path=work/'context.json';atomic(path,spec)
    cmd=[sys.executable,str(Path(__file__).resolve()),'rank',str(path)]
    if nodes>1:
        if not os.environ.get('SLURM_JOB_ID'):raise ValueError('Multiple nodes require a Slurm allocation')
        cmd=['srun','--kill-on-bad-exit=1','--nodes='+str(nodes),'--ntasks='+str(nodes),'--ntasks-per-node=1','--cpus-per-task='+str(workers),'--cpu-bind=none',*cmd]
    process=subprocess.Popen(cmd,start_new_session=True);last=-1;previous=None;last_work=time.time();previous_done=-1
    try:
        while process.poll() is None:
            done=0
            for r in range(nodes):
                p=work/f'rank-{r}.json'
                if p.exists():done+=json.loads(p.read_text())['done']
            if progress:
                active=[]
                for hp in (work/'heartbeat').iterdir():
                    try:active.append(json.loads(hp.read_text()))
                    except (OSError,ValueError):pass
                recent=[h for h in active if time.time()-h['updatedAt']<30]
                paths=sum(h['pathsDone'] for h in active);cpu=sum(h['workerCpuSeconds'] for h in active);now=time.monotonic()
                rates={} if previous is None else dict(pathsPerSecond=max(0,(paths-previous[1])/(now-previous[0])),workerCpuCores=max(0,(cpu-previous[2])/(now-previous[0])))
                if previous is None or paths!=previous[1] or done!=previous_done:last_work=time.time()
                previous=(now,paths,cpu);previous_done=done
                progress(done,tasks,dict(lastWorkAt=last_work,activeWorkerHeartbeats=len(recent),pathsDone=paths,**rates,detail=f"{paths:,} paths evaluated; {len(recent)} worker heartbeats; "+(f"{rates['pathsPerSecond']:,.0f} paths/s, {rates['workerCpuCores']:.1f} CPU cores" if rates else 'rates warming up')))
            last=done
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:pass
        if process.returncode:raise RuntimeError('Saved-geometry worker failed; inspect the task error above. Completed blocks are retained.')
        if progress:progress(tasks,tasks,{})
    finally:
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()

if __name__=='__main__':rank(sys.argv[2])
