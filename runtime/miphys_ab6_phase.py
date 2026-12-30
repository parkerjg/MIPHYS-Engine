"""Run the common HD/HM AB6 forward and sensitivity phase on the allocation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import miphys_native_bootstrap_v215 as native
native.restore()
import numpy as np
import miphys_array_store_v150 as arrays
from miphys_ab6_shared import BUILD, read, digest
from miphys_compact_values_v301 import encode
from plan import atomic


def rank_main(attempt, wire):
    import run_cached_web as app
    root=attempt.parent
    spec=read(attempt/'plan.json')
    rank=wire.rank
    if wire.size!=spec['ranks'] or spec['request']!=digest(root/'request.json'):
        raise RuntimeError('AB6 rank count or frozen request changed')
    app.init(root)
    op=app.OP
    if not getattr(op,'shared_ab6',False) or op.manifest['key']!=spec['key']:
        raise RuntimeError('AB6 rank operator mismatch')
    if spec['kernel']!=digest(BUILD/'miphys_osem.so'):
        raise ValueError('AB6 library changed after launch')
    weighted=spec['weighted']
    if weighted:
        import miphys_intrinsic_psf_v93 as psf
        from miphys_intrinsic_pipeline_v93 import detector_model
        from miphys_energy_efficiency_v95 import pair_factors
        request=read(root/'request.json')
        response=psf.Response.load(op.root,detector_model(request))
    source=root/spec['source']
    x=np.empty(op.shape,dtype='<f8')
    if rank==0 and not weighted:
        a=arrays.load(source)
        if a.shape!=x.shape or not np.isfinite(a).all():raise ValueError('Invalid AB6 source')
        x[:]=a
    if not weighted:wire.image(x)
    total=np.zeros_like(x)
    shard='rank-'+str(rank)
    if not weighted:writer=arrays.Writer(attempt/'projection',shard,pack_bytes=32*2**20)
    owned=range(rank,len(op.chunks),wire.size)
    last=0.
    for count,i in enumerate(owned,1):
        c=op.chunks[i]
        if weighted:
            v=psf.extract(op,c,response,root/'primary-sensitivity-back-v289')
            eff=pair_factors(op,c,request)
            op.back_chunk(v if eff is None else v*eff,c,total)
        else:
            y=op.ab6_apply(c,image=x,out=total,sensitivity=True)
            if y.shape!=(c['pairs'],) or not np.isfinite(y).all() or np.any(y<0):
                raise ValueError('Invalid AB6 projected chunk')
            writer.save(f'{i:06d}.npy',encode(y))
        if time.monotonic()-last>5 or count==len(owned):
            atomic(attempt/(shard+'.json'),dict(rank=rank,done=count,assigned=len(owned)))
            last=time.monotonic()
    if not weighted:writer.close()
    if not np.isfinite(total).all() or np.any(total<0):raise ValueError('Invalid AB6 sensitivity')
    if rank:
        wire.transfer(total,0,True)
    else:
        for peer in range(1,wire.size):
            wire.transfer(x,peer,False)
            total+=x
        np.save(attempt/'sensitivity.npy',total,allow_pickle=False)


def forward(root,s,op,workers,local=None,weighted=False):
    import run_cached_web as app
    nodes=s['nodes']
    if local is None and (not os.getenv('SLURM_JOB_ID') or int(os.getenv('SLURM_JOB_NUM_NODES','0'))!=nodes):
        raise RuntimeError('AB6 requires the reviewed Slurm allocation')
    ranks_per_node=min(workers,len(op.chunks)//nodes)
    if ranks_per_node<1:raise ValueError('AB6 has fewer chunks than nodes')
    ranks=nodes*ranks_per_node
    name='ab6-weighted' if weighted else 'ab6-forward'
    stage='AB6 MPI detector-weighted sensitivity' if weighted else 'AB6 MPI forward and sensitivity'
    attempt=root/(name+'-'+uuid.uuid4().hex)
    attempt.mkdir()
    source=('detector-source.npy' if (s.get('detectorPsfModel') or {}).get('contract')=='miphys-detector-psf-v90'
            else 'photon-source.npy' if (s.get('nonCollinearityModel') or {}).get('contract') in
            ('miphys-material-gaussian-acollinearity-v82','miphys-material-gaussian-mixture-v84')
            else 'annihilation-source.npy' if s.get('positronRangeModel') else 'truth.npy')
    spec=dict(weighted=weighted,key=op.manifest['key'],request=digest(root/'request.json'),ranks=ranks,
              nodes=nodes,source=source,kernel=digest(BUILD/'miphys_osem.so'))
    atomic(attempt/'plan.json',spec)
    command=([local,'-n',str(ranks)] if local else
             ['srun','--exclusive','--kill-on-bad-exit=1','--mpi='+s['sharedAb6']['mpi'],
              '--nodes='+str(nodes),'--ntasks='+str(ranks),'--ntasks-per-node='+str(ranks_per_node),
              '--cpus-per-task=1','--distribution=block:block','--cpu-bind=cores'])
    command+=native.python_command(['-u',str(Path(__file__).resolve()),str(attempt)])
    print(f'HM10 {stage}: {ranks} ranks across {nodes} nodes',flush=True)
    start=time.monotonic()
    proc=subprocess.Popen(command,cwd=root,env=native.child_environment())
    try:
        while True:
            try:status=proc.wait(timeout=10)
            except subprocess.TimeoutExpired:status=None
            if status:raise RuntimeError(f'AB6 MPI phase failed ({status})')
            done=0
            for rank in range(ranks):
                p=attempt/f'rank-{rank}.json'
                if not p.exists() and status is None:continue
                r=read(p)
                size=len(range(rank,len(op.chunks),ranks))
                if r['rank']!=rank or r['assigned']!=size or not 0<=r['done']<=size:
                    raise ValueError('Invalid AB6 progress receipt')
                done+=r['done']
            progress=dict(stage=stage,chunksDone=done,chunksTotal=len(op.chunks),
                          nodes=nodes,actualWorkers=ranks,elapsedSec=time.monotonic()-start,updatedAt=time.time())
            app.atomic(root/'progress.json',progress)
            if root.name=='hm-expectation':app.atomic(root.parent/'progress.json',progress)
            print(f"{stage}: {done}/{len(op.chunks)} chunks",flush=True)
            if status==0:break
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    if done!=len(op.chunks):raise RuntimeError('Incomplete AB6 rank coverage')
    out=np.load(attempt/'sensitivity.npy',allow_pickle=False)
    if out.shape!=op.shape or not np.isfinite(out).all() or np.any(out<0):raise ValueError('Invalid reduced sensitivity')
    if weighted:
        atomic(root/'ab6-weighted.json',dict(spec,chunks=done,elapsedSeconds=time.monotonic()-start))
        return out
    folder=attempt/'projection'
    arrays.merge_shards(folder,[f'rank-{r}' for r in range(ranks)],[f'{i:06d}.npy' for i in range(done)])
    for f in folder.glob('*.npybin'):f.replace(root/'projection'/f.name)
    (folder/arrays.INDEX).replace(root/'projection'/arrays.INDEX)
    arrays.invalidate(root/'projection')
    atomic(root/'ab6-forward.json',dict(spec,chunks=done,elapsedSeconds=time.monotonic()-start))
    return out


if __name__=='__main__':
    from exchange import Wire
    import traceback
    wire=Wire(BUILD/'wire.so')
    try:rank_main(Path(sys.argv[1]),wire)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        wire.lib.die()
        raise
    if wire.lib.done():raise RuntimeError('AB6 MPI finalization failed')
