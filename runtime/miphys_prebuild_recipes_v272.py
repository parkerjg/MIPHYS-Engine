"""Scanners preparation uses the same lazy recipe store as scientific jobs."""
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np

def worker(native,task):
    _,group,indices=task
    for completed,i in enumerate(indices,1):
        try:native.OP._cpu257.prebuild(native.OP.chunks[i])
        finally:native.OP._cpu257.report(native.ROOT)
        with native.COUNTS.get_lock():native.COUNTS[group]=completed
    return np.zeros(native.OP.shape)

def main(root,s):
    import run_cached_web as native
    import miphys_array_store_v150 as arrays
    from miphys_directional_cpu_v257 import prepare,attach
    root=Path(root);(root/'complete').unlink(missing_ok=True);native.init(root);op=native.OP
    report=prepare(root,s,op)
    if not report['enabled']:raise ValueError('Scanner recipe preparation requires the supported straight-ray directional MC model: '+report['reason'])
    attach(op,root)
    if s.get('prepareTofKernels',True):
        state=int(op.manifest.get('compactDirectional',{}).get('workerStateBytes',0))
        per_worker=max(2**30,state*12+384*2**20)+768*2**20
        memory=min(int(s['memoryGbPerNode']*2**30),int(os.environ.get('SLURM_MEM_PER_NODE',s['memoryGbPerNode']*1024))*2**20)
        cpus=min(s['workers'],int(os.environ.get('SLURM_CPUS_PER_TASK',s['workers'])))
        workers=min(cpus,max(1,(len(op.chunks)+s['nodes']-1)//s['nodes']),(int(memory*.7)-2*2**30)//per_worker)
        if workers<1:raise MemoryError('Insufficient node memory to prepare one recipe worker')
        native.atomic(root/'progress.json',dict(stage='Preparing reusable rays and TOF timing weights',chunksDone=0,chunksTotal=len(op.chunks),updatedAt=time.time()))
        native.atomic(root/'execution-resources.json',dict(contract='recipe-preparation-v272',workersPerNode=workers,requestedWorkersPerNode=s['workers'],estimatedBytesPerWorker=per_worker,nodes=s['nodes'],limitReason='CPU allocation, available chunks, and measured model size'))
        if s.get('nodes',1)>1:
            from miphys_acquisition_cluster_v1 import forward
            forward(root,s,op,workers,mode='recipe_prebuild')
        else:
            ctx=mp.get_context('spawn');gate=ctx.BoundedSemaphore(workers);counts=ctx.Array('q',workers)
            native.COUNTS=counts;native.ROOT=root
            with arrays.Collector(ctx) as collector,cf.ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=native.init,initargs=(str(root),gate,counts,collector.queue,collector.failed)) as pool:
                native.COLLECTOR=collector
                native.phase(pool,'recipe_prebuild',[list(range(j,len(op.chunks),workers)) for j in range(workers)])
        from miphys_tof_kernel_cache_v273 import summarize
        summarize(root,len(op.chunks),force=True)
        from miphys_prepared_cache_v274 import timing
        timing(s,json.loads((root/'tof-kernel-report-v273.json').read_text()),complete=True)
    if s.get('prepareSensitivity'):
        from miphys_sensitivity_preparation_v274 import launch
        launch(root,s)
    native.atomic(root/'preparation-report-v272.json',dict(contract='scanner-recipes-v272',state='complete',chunks=len(op.chunks),cacheFolder=report['cacheFolder'],tofKernelCache=report.get('tofKernelCache'),tofModel=s.get('tofModel'),prepareTofKernels=s.get('prepareTofKernels',True),prepareSensitivity=s.get('prepareSensitivity',False),sensitivitySubsets=s.get('sensitivitySubsets'),scope='Selected scanner caches prepared with the same builders used by scientific jobs. Sensitivity uses the native grid, matched detector response and selected frozen attenuation context.',updatedAt=time.time()))
    native.atomic(root/'progress.json',dict(stage='Selected scanner preparation complete',chunksDone=len(op.chunks),chunksTotal=len(op.chunks),updatedAt=time.time()))
    (root/'complete').write_text('complete\n')
