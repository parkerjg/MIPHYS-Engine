#!/usr/bin/env python3
"""Build a reusable material-angular weight cache from a frozen scanner request."""
import argparse
import json
from pathlib import Path
import os
import tempfile

from miphys_angular_weights import builder,cache_identity,native,section,shard,publish
from miphys_native_runtime_v212 import atomic,digest


def compare_sample(core,ci,first,stop,dest,m):
    """Compare the saved CSR with v313's factorized interval evaluation."""
    import numpy as np
    from time import perf_counter
    from scipy.sparse import csr_matrix
    from miphys_angular_redistribution_v313 import coordinates
    from miphys_attenuation_geometry_v309 import ptr
    raw=core.inner;c=raw.chunks[ci];n=c['pairs']
    pairs=coordinates(raw,c)[first:stop]
    off=raw._array(c,'indptr.bin','<u8',n+1)[first:stop+1]
    first_entry,last_entry=map(int,off[[0,-1]])
    vox=raw._array(c,'voxel.bin','<u4',c['entries'])[first_entry:last_entry]
    w=raw._array(c,'length_mm.bin','<f8',c['entries'])[first_entry:last_entry]
    off=off-first_entry
    base=csr_matrix((w,vox,off),shape=(len(pairs),m.shape[1]))
    plane=core.nx*core.ny;l=core.layout
    bits=np.zeros((core.n,(core.n+7)//8),'u1')
    groups=[]
    for index,task in core.tasks.get(ci,[]):
        begin=task['begin'];a,b=max(first,begin),min(stop,begin+task['count'])
        if a>=b:continue
        g=core.block_geometry(index)[a-begin:b-begin]
        p=np.ascontiguousarray(pairs[a-first:b-first])
        args=[ptr(core.xs),len(core.xs),ptr(core.zs),l['nz'],l['nt'],l['faces'],ptr(core.surface)]
        acceptance=[ptr(core.centres),ptr(core.rule),ptr(core.excluded),len(core.excluded)]
        if core.lib.support313(len(p),ptr(p),ptr(g),*args,core.max_angle,*acceptance,ptr(bits)):
            raise ValueError('Sample angular coordinates exceed the saved surface')
        for k,geo in enumerate(g):
            row=a-first+k;lo,hi=map(int,off[row:row+2]);v=vox[lo:hi]
            xyz=core.low+(np.column_stack((v%core.nx,v//core.nx%core.ny,v//plane))+.5)*core.step
            t=np.clip(geo[0]+xyz@geo[1:4],0.,1.)
            labels=core.labels[v]
            for label in np.unique(labels):
                if label==65535:continue
                ix=np.flatnonzero(labels==label);ix=ix[np.argsort(t[ix],kind='stable')]
                frac=t[ix];q=core.kernels[int(label)]
                groups.append(([*map(int,p[k]),ptr(geo),*args,ptr(q),len(q),*acceptance,ptr(frac),len(frac)],
                               v[ix],w[lo:hi][ix],np.column_stack((np.ones(len(ix)),frac,frac*frac)),geo,frac))
    pieces=[]
    for i in np.flatnonzero(bits.any(axis=1)):
        j=np.flatnonzero(np.unpackbits(bits[i],bitorder='little')[:core.n])
        pieces.append(np.uint64(i)*core.n+j.astype('<u8'))
    keys=np.concatenate(pieces) if pieces else np.empty(0,'<u8')
    del bits
    pos=np.searchsorted(keys,dest)
    if np.any(pos>=len(keys)) or not np.array_equal(keys[pos],dest):raise ValueError('Sample destination outside reference')
    rng=np.random.default_rng(313);x=rng.random(base.shape[1]);y=rng.random(len(keys))
    forward=np.zeros(len(keys));back=np.zeros_like(x)
    tick=perf_counter()
    for args,v,weights,powers,geo,frac in groups:
        buf=np.zeros((len(v)+1,3));np.cumsum((weights*x[v])[:,None]*powers,axis=0,out=buf[1:])
        if core.lib.angular313(0,*args,ptr(keys),len(keys),1,ptr(buf),ptr(forward))<0:raise ValueError('Reference forward failed')
    f_seconds=perf_counter()-tick
    tick=perf_counter()
    for args,v,weights,powers,geo,frac in groups:
        buf=np.zeros((len(v)+1,3))
        if core.lib.angular313(1,*args,ptr(keys),len(keys),1,ptr(y),ptr(buf))<0:raise ValueError('Reference transpose failed')
        np.cumsum(buf,axis=0,out=buf);np.add.at(back,v,weights*np.sum(buf[:-1]*powers,axis=1))
    b_seconds=perf_counter()-tick
    f=np.zeros_like(forward);f[pos]=m@x;b=m.T@y[pos]
    def compare(a,b):
        peak=float(np.max(np.abs(b),initial=0))
        error=float(np.max(np.abs(a-b),initial=0))
        if error>1e-10*peak+1e-15:raise ValueError(f'Cached angular sample differs from v313 by {error}, reference peak {peak}')
        return error
    # Count new (destination,voxel) cells relative to this sampled geometric operator.
    geometric_keys=pairs[:,0].astype('u8')*core.n+pairs[:,1]
    _,ii,jj=np.intersect1d(dest,geometric_keys,return_indices=True)
    support=base[jj].copy();support.eliminate_zeros();support.data[:]=1.
    shared=m[ii].multiply(support)
    adjoint=abs(float((m@x)@y[pos]-x@(m.T@y[pos])))
    timings={}
    for name,op,vec in [('geometricForward',base,x),('geometricTranspose',base.T,np.ones(len(pairs))),
                         ('cachedForward',m,x),('cachedTranspose',m.T,y[pos])]:
        times=[]
        for _ in range(6):
            tick=perf_counter();op@vec;times.append(perf_counter()-tick)
        timings[name+'Seconds']=float(np.median(times[1:]))
    return dict(forwardMaxAbsError=compare(f,forward),transposeMaxAbsError=compare(b,back),
                adjointAbsoluteError=adjoint,newDestinationVoxelEntries=int(m.nnz-shared.count_nonzero()),
                newDestinationVoxelMass=float(m.sum()-shared.sum()),factorizedForwardSeconds=f_seconds,
                factorizedTransposeSeconds=b_seconds,**timings)


def build(request,request_dir,mode,workers=1,rows=32,verify=False,nodes=1):
    root,identity=cache_identity(request,request['cache'])
    if nodes<1 or workers<1 or rows<1:raise ValueError('Choose positive workers and sample rows')
    if mode=='build' and (root/'manifest.json').is_file() and not verify:
        doc=json.loads((root/'manifest.json').read_text())
        if doc.get('identity')!=identity or doc.get('key')!=root.name:raise ValueError('Mismatched angular weight cache')
        return bind_acquisition(root,identity,doc,request_dir)
    core=builder(request)
    if mode=='sample':
        from miphys_angular_weights import read_span,matrices
        import numpy as np
        from time import perf_counter
        fn=native(core);samples=[]
        eligible=[i for i,c in enumerate(core.inner.chunks) if c['pairs'] and c['entries']]
        if not eligible:raise ValueError('Projector has no populated geometry chunks')
        chosen=np.unique(np.linspace(0,len(eligible)-1,min(5,len(eligible)),dtype=int))
        with tempfile.TemporaryDirectory(dir=request_dir) as tmp:
            for idx in chosen:
                ci=eligible[idx];c=core.inner.chunks[ci];begin=max(0,(c['pairs']-rows)//2);end=min(c['pairs'],begin+rows)
                folder=Path(tmp)/f'chunk-{ci:06d}';folder.mkdir()
                r=section(core,ci,begin,end,folder,fn)
                data=read_span(Path(tmp),ci,0,end-begin,dict(nominalPairs=end-begin,virtualRows=r['virtualRows'],entries=r['entries']))
                dest,m,_=matrices(data,len(core.labels),1.,1.,core.shape,0,1)
                r.update(compare_sample(core,ci,begin,end,dest,m))
                r.update(coalescedEntries=m.nnz,payloadBytes=sum(v['bytes'] for v in r.pop('files').values()))
                samples.append(r)
        result=dict(key=root.name,samples=samples,totalSampledEntries=sum(s['baseEntries'] for s in samples),
                    totalSampledBytes=sum(s['payloadBytes'] for s in samples))
        if result['totalSampledEntries']:
            result['estimatedFullPayloadGiB']=sum(c['entries'] for c in core.inner.chunks)*result['totalSampledBytes']/result['totalSampledEntries']/2**30
        return result
    if nodes>1:
        import subprocess
        from miphys_native_bootstrap_v215 import rank_command
        args=['build',str(request_dir),'--workers',str(workers),'--partitions',str(nodes)]
        if request.get('_weightBuildInputs'):
            geom,model=request['_weightBuildInputs']
            args.extend(['--geometry',geom,'--material-model',model])
        if verify:args.append('--verify')
        subprocess.run(rank_command(Path(__file__).resolve(),args,nodes,workers),check=True)
    else:build_shards(core,root,identity,workers,verify,0,1)
    doc=publish(root,identity,core)
    return bind_acquisition(root,identity,doc,request_dir)


def build_shards(core,root,identity,workers,verify,partition,total):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    global state
    indices=range(partition,len(core.inner.chunks),total)
    if not indices:return
    state=(root,identity,core,native(core),verify)
    if workers==1:
        for i in indices:
            entries=worker_shard(i)
            print(f'Angular weights: chunk {i}, {entries:,} entries',flush=True)
    else:
        # Linux compute nodes can share the frozen material field and kernels read-only.
        with ProcessPoolExecutor(max_workers=min(workers,len(indices)),mp_context=get_context('fork')) as pool:
            for i,entries in zip(indices,pool.map(worker_shard,indices)):
                print(f'Angular weights: chunk {i}, {entries:,} entries',flush=True)


def bind_acquisition(root,identity,doc,request_dir):
    receipt=dict(cacheKey=root.name,manifestSha256=digest(root/'manifest.json'),contract=identity['contract'],
                 materialMapSha256=identity['model']['materialMap']['sha256'],root=str(root))
    atomic(request_dir/'angular-weights.json',receipt)
    return dict(**receipt,entries=doc['entries'],payloadGiB=doc['payloadBytes']/2**30)


def worker_shard(i):
    root,ident,core,fn,verify=state
    return shard(root,ident,core,i,fn,verify)['entries']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('sample','build'))
    parser.add_argument('acquisition',type=Path,help='Directory containing the frozen v313 acquisition request.json')
    parser.add_argument('--geometry',type=Path,help='Standalone build: v2 weights directory')
    parser.add_argument('--material-model',type=Path,help='Standalone build: frozen nonCollinearityModel JSON')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--rows',type=int,default=32,help='Nominal LORs per sampled chunk')
    parser.add_argument('--verify',action='store_true',help='Rehash existing payloads during explicit build')
    parser.add_argument('--result',type=Path,help='Write a JSON copy of this result')
    parser.add_argument('--nodes',type=int,default=1,help='Nodes in this build allocation')
    parser.add_argument('--partitions',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    path=args.acquisition.resolve()
    if bool(args.geometry)!=bool(args.material_model):parser.error('Provide both --geometry and --material-model')
    if args.material_model:
        geom=args.geometry.resolve();source=args.material_model.resolve()
        model=json.loads(source.read_text());model=model.get('nonCollinearityModel',model)
        field=model['materialMap'];field['path']=str((source.parent/field['path']).resolve())
        path.mkdir(parents=True,exist_ok=True)
        req=dict(kind='acquisition',cache=str(geom),savedAngularVersion=313,
                 mergedProjectorV286=dict(geometryManifestSha256=digest(geom/'manifest.json')),
                 nonCollinearityModel=model,acquisitionPhysics=dict(nonCollinearity=True),
                 _weightBuildInputs=[str(geom),str(source)])
    else:
        req=json.loads((path/'request.json').read_text())
        if req['kind']!='acquisition':parser.error('Select an acquisition request')
    req['_applicationRootV286']=str(path/'merged-application-v286')
    if args.partitions:
        rank=int(os.environ['SLURM_PROCID'])
        if not 0<=rank<args.partitions:raise ValueError('Invalid build partition')
        build_shards(builder(req),*cache_identity(req,req['cache']),args.workers,args.verify,rank,args.partitions)
        raise SystemExit(0)
    result=build(req,path,args.mode,args.workers,args.rows,args.verify,args.nodes)
    if args.result:atomic(args.result,result)
    print(json.dumps(result,indent=2,allow_nan=False))
