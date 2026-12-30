"""Attenuation-weighted native sensitivity, resumable and shared across recon grids.

With H=g*diag(a)*A and no additive correction, H.T(y/(H*x)) =
A.T(y/(A*x)). The existing positive-row numerator is therefore exact; the
denominator MUST be g*A.T(a), including every accepted zero-count row.
"""
import concurrent.futures as cf
import hashlib,json,os,time
from pathlib import Path
import numpy as np
from miphys_cached_projector import CachedProjector
import miphys_streaming_v61 as streaming
from cached_effects import attenuation_shapes,transmission

def model(acquisition):
    p=Path(acquisition)
    request=json.loads((p/'request.json').read_text())
    if request['kind']=='poisson':
        report=json.loads((p/'poisson-report.json').read_text())
        if report.get('effects',{}).get('attenuation') is not True:
            raise ValueError('This variant did not include attenuation; choose correction off')
        shapes=report.get('attenuators')
        if not shapes:raise ValueError('Missing frozen attenuation shapes')
        # Effects v1 normalized projections back to the original reference total.
        # Include that fixed gain in H, or recovered source amplitudes are wrong.
        gain=float(report['referenceProjectionSum'])/float(report['effectedProjectionSum'])
        note='Uses the exact variant attenuation and its fixed reference-total gain'
    elif request['kind']=='mc_import':
        provenance=json.loads((p/'provenance.json').read_text())
        shapes=attenuation_shapes(provenance['mc']);gain=1.
        note='MC frozen material geometry; transport flags are not certified. MC total matching leaves an arbitrary global activity scale; no absolute calibration.'
    else:raise ValueError('Attenuation correction requires an attenuated variant or an MC import')
    if not np.isfinite(gain) or gain<=0:raise ValueError('Invalid acquisition scale')
    return dict(shapes=shapes,gain=gain,note=note)

def atomic_npy(path,a):
    tmp=Path(str(path)+'.tmp')
    with tmp.open('wb') as f:np.save(f,a)
    tmp.replace(path)

def _init(gate,counts):
    global GATE,COUNTS
    GATE=gate;COUNTS=counts

def _group(cache,shapes,folder,group,indices,response='lengths'):
    op=CachedProjector(cache,response=response);folder=Path(folder);file=folder/f'{group:03d}.npz'
    total=np.zeros(op.shape);done=0
    if file.exists():
        with np.load(file,allow_pickle=False) as saved:
            done=int(saved['done']);total=saved['sensitivity']
        if not 0<=done<=len(indices) or total.shape!=op.shape or not np.all(np.isfinite(total)) or np.any(total<0):
            raise ValueError('Invalid attenuation sensitivity checkpoint')
    with np.load(op.root/'detectors.npz',allow_pickle=False) as det:centers=det['centers_mm']
    with COUNTS.get_lock():COUNTS[group]=done
    for position in range(done,len(indices)):
        c=op.chunks[indices[position]]
        from run_cached_web import pair_transmission
        a=pair_transmission(op,c,dict(shapes=shapes),centers,GATE)
        info=streaming.row_info(op,c,gate=GATE)
        for data in streaming.batches(c,info):
            with streaming.resident(op,data):op.back_chunk(a[data['rowIndices']],data['chunk'],total)
            del data
        done=position+1
        if done%32==0 or done==len(indices):
            tmp=Path(str(file)+'.tmp')
            with tmp.open('wb') as f:np.savez(f,done=done,sensitivity=total)
            tmp.replace(file)
        with COUNTS.get_lock():COUNTS[group]=done
    return total

def corrected_sensitivity(root,s,op,ctx,groups,gate,counts):
    from run_cached_web import atomic
    import fcntl
    m=model(s['acquisition'])
    payload=dict(contract='miphys-ac-sensitivity-v1',cacheKey=op.manifest['key'],
        response=op.response,configuration=op.manifest['configuration'],chunks=op.chunks,shapes=m['shapes'],
        implementation=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('cached_effects.py').read_bytes()+Path(__file__).with_name('miphys_cached_projector.py').read_bytes()).hexdigest())
    key=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    folder=op.root.parent/'attenuation-sensitivity-v1'/key;folder.mkdir(parents=True,exist_ok=True)
    native_file=folder/'sensitivity.npy';meta_file=folder/'complete.json';reused=False
    lock=(folder/'build.lock').open('a')
    try:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('This attenuation sensitivity is being built by another job; retry after that job completes')
        if native_file.exists() and meta_file.exists():
            meta=json.loads(meta_file.read_text())
            if meta.get('key')!=key:raise ValueError('Attenuation sensitivity key mismatch')
            native=np.load(native_file,allow_pickle=False);reused=True
        else:
            parts=folder/f'workers-{len(groups)}';parts.mkdir(exist_ok=True)
            atomic(Path(root)/'progress.json',dict(stage='Building full attenuation sensitivity (resumable)',chunksDone=0,chunksTotal=len(op.chunks)))
            native=np.zeros((op.nz,op.ny,op.nx))
            with counts.get_lock():
                for k in range(len(groups)):counts[k]=0
            if s.get('nodes',1)>1:
                from miphys_acquisition_cluster_v1 import forward
                native=forward(root,s,op,len(groups),mode='attenuation_sensitivity')
            else:
                with cf.ProcessPoolExecutor(max_workers=len(groups),mp_context=ctx,initializer=_init,initargs=(gate,counts)) as pool:
                    pending=[pool.submit(_group,str(op.root),m['shapes'],str(parts),k,v,op.response) for k,v in enumerate(groups)]
                    while pending:
                        ready,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
                        for f in ready:native+=f.result();pending.remove(f)
                        with counts.get_lock():done=sum(counts[:])
                        atomic(Path(root)/'progress.json',dict(stage='Building full attenuation sensitivity (resumable)',chunksDone=done,chunksTotal=len(op.chunks),updatedAt=time.time()))
                        print(f'Attenuation sensitivity: {done}/{len(op.chunks)} chunks',flush=True)
            atomic_npy(native_file,native)
            atomic(meta_file,dict(key=key,fullNative=True,zeroCountPairsIncluded=True))
        if native.shape!=(op.nz,op.ny,op.nx) or not np.all(np.isfinite(native)) or np.any(native<0):
            raise ValueError('Invalid full attenuation sensitivity')
    finally:lock.close()
    sens=native[op.start:op.stop].reshape(op.shape[0],op.factor,op.ny,op.nx).sum(axis=1)*m['gain']
    atomic(Path(root)/'attenuation-correction.json',dict(enabled=True,model='H = gain * diag(transmission) * A',
        sensitivityKey=key,sensitivityReused=reused,fullNative=True,zeroCountPairsIncluded=True,
        acquisitionGain=m['gain'],attenuators=m['shapes'],note=m['note'],
        numerator='Exact cancellation of positive pair transmission and gain in H.T(y/(H*x)); no predivision of measured data',
        otherCorrections='none'))
    return sens
