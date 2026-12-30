#!/usr/bin/env python3
"""Scanners-only step-2 preparation, chunk-parallel on the allocated nodes."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import concurrent.futures as cf
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import time
import miphys_native_bootstrap_v215 as bootstrap
bootstrap.restore()

BUILDER=None
OUT=None
LEASE=None

def initialize(root):
    global BUILDER,OUT,LEASE
    from miphys_response_v285 import load_inputs,ResponseBuilder
    root=Path(root);LEASE=(root/'response-workers.lock').open('a+b');fcntl.flock(LEASE,fcntl.LOCK_SH|fcntl.LOCK_NB)
    request=json.loads((root/'request.json').read_text())
    inputs=load_inputs(request);BUILDER=ResponseBuilder(inputs,root/'native-cache');OUT=root/'response'

def worker(index):
    from miphys_response_v285 import build_chunk
    return build_chunk(BUILDER,OUT,index)

def rank(root):
    from miphys_projector_v2 import save_json
    root=Path(root);lease=(root/'response-workers.lock').open('a+b');fcntl.flock(lease,fcntl.LOCK_SH|fcntl.LOCK_NB)
    request=json.loads((root/'request.json').read_text());context=json.loads((root/'response-context.json').read_text())
    r=int(os.environ.get('SLURM_PROCID','0'));nodes=request.get('nodes',1)
    if not 0<=r<nodes or (nodes>1 and int(os.environ.get('SLURM_NTASKS','0'))!=nodes):raise ValueError('Response rank allocation mismatch')
    indices=list(range(r,context['chunks'],nodes));records=[]
    def progress(stage,error=None):
        save_json(root/f'response-rank-{r}.json',dict(attempt=context['attempt'],rank=r,stage=stage,done=len(records),total=len(indices),error=error))
    progress('running')
    try:
        if indices:
            workers=min(context['workers'],len(indices))
            with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(str(root),)) as pool:
                # Only bounded pending tasks; every task is one independent geometry chunk.
                pending={};todo=iter(indices)
                for _ in range(workers):
                    index=next(todo,None)
                    if index is not None:pending[pool.submit(worker,index)]=index
                while pending:
                    ready,_=cf.wait(pending,return_when=cf.FIRST_COMPLETED)
                    for future in ready:
                        records.append(future.result());del pending[future];progress('running')
                        index=next(todo,None)
                        if index is not None:pending[pool.submit(worker,index)]=index
        save_json(root/f'response-receipts-{r}.json',dict(attempt=context['attempt'],records=records));progress('complete')
    except Exception as e:progress('failed',str(e));raise


def main(root=None,request=None):
    from miphys_projector_v2 import save_json,digest
    from miphys_response_v285 import load_inputs,finish,CONTRACT
    import uuid
    root=Path(root or Path.cwd()).resolve();request=request or json.loads((root/'request.json').read_text())
    with (root/'run.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (root/'response-workers.lock').open('a+b') as lease:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (root/'complete').unlink(missing_ok=True)
        out=root/'response';out.mkdir(exist_ok=True)
        inputs=load_inputs(request);nodes=int(request.get('nodes',1));workers=int(request.get('workers',1))
        # Native table plus transient parsed JSON and bounded pair workspace per spawned worker.
        # This is conservative admission, not a full-scanner speed/memory claim.
        per_worker=512*2**20+len(request['empiricalDetectorModel']['payload'].encode())*12
        allowed=int(float(request.get('memoryGbPerNode',8))*2**30*.65)//per_worker
        if allowed<1:raise MemoryError('Insufficient RAM for one response-table worker')
        workers=min(workers,allowed)
        if nodes>1 and (not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('SLURM_JOB_NUM_NODES','0'))!=nodes):raise ValueError('Requested nodes differ from Slurm allocation')
        attempt=uuid.uuid4().hex;context=dict(attempt=attempt,chunks=len(inputs['manifest']['chunks']),workers=workers,nodes=nodes,key=inputs['key'])
        save_json(root/'response-context.json',context)
        # Invalidate old completion before a retry; committed chunk receipts remain resumable.
        save_json(out/'manifest.json',dict(contract=CONTRACT,status='building',key=inputs['key'],identity=inputs['identity']))
        save_json(root/'progress.json',dict(stage='Preparing #12 pair response',done=0,total=context['chunks']))
        command=bootstrap.rank_command(Path(__file__).resolve(),['--rank',str(root)],nodes,workers,distributed=nodes>1,exclusive=False,cpu_bind=False)
        print('STEP 2: %d node(s), up to %d workers/node; no geometry rebuild; correlated FP64 response'% (nodes,workers),flush=True)
        proc=subprocess.Popen(command,cwd=root)
        try:
            while True:
                code=proc.poll();done=0
                for r in range(nodes):
                    path=root/f'response-rank-{r}.json'
                    if path.exists():
                        state=json.loads(path.read_text())
                        if state.get('attempt')==attempt:done+=state['done']
                save_json(root/'progress.json',dict(stage='Preparing #12 pair response',done=done,total=context['chunks'],workers=workers,nodes=nodes))
                print('STEP 2: %d/%d response chunks committed'%(done,context['chunks']),flush=True)
                if code is not None:
                    if code:raise RuntimeError('Response workers failed; completed chunks are retained for retry')
                    break
                time.sleep(3)
            receipts=[]
            for r in range(nodes):
                report=json.loads((root/f'response-receipts-{r}.json').read_text())
                if report['attempt']!=attempt:raise ValueError('Stale response rank receipt')
                receipts.extend(report['records'])
            # Reject source changes during preparation before committing completion.
            if digest(inputs['cache']/'manifest.json')!=request['geometryManifestSha256']:raise ValueError('Geometry changed during response preparation')
            summary=finish(inputs,out,receipts)
            summary['resources']=dict(nodes=nodes,workersPerNode=workers,estimatedBytesPerWorker=per_worker)
            save_json(root/'step2-verification.json',summary)
            save_json(root/'complete',dict(contract=CONTRACT,key=inputs['key'],manifestSha256=digest(out/'manifest.json'),reportSha256=digest(root/'step2-verification.json')))
            save_json(root/'progress.json',dict(stage='Step 2 PASS',done=context['chunks'],total=context['chunks']))
            print('STEP 2 PASS: %d incident pairs; %d response entries; %.3f GiB; simulation integration remains step 3'%(summary['inputPairs'],summary['entries'],summary['payloadBytes']/2**30),flush=True)
            return summary
        except BaseException:
            if proc.poll() is None:proc.terminate();proc.wait()
            (root/'complete').unlink(missing_ok=True)
            raise

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--rank':rank(Path(sys.argv[2]))
    else:main()
