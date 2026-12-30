"""Small, advisory inventory shared by Scanners and lazy scientific builders.

This is discovery metadata, never authority to skip payload verification.
No scratch tree walk or per-coefficient file listing.
"""
import fcntl,hashlib,json,os,time,uuid
from pathlib import Path
NAME='prepared-cache-inventory-v274.json'

def _publish(request,kind,key,**entry):
    base=Path(request['cache']).resolve();base.mkdir(parents=True,exist_ok=True)
    path=base/NAME
    with (base/(NAME+'.lock')).open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        doc=json.loads(path.read_text()) if path.exists() else dict(contract='prepared-cache-v274',entries=[])
        entries={e['id']:e for e in doc['entries']}
        ident=kind+':'+key
        old=entries.get(ident,{})
        # A waiting consumer must not overwrite the builder's progress.
        if entry.get('status')=='waiting' and old.get('status') in ('building','complete'):return
        item=dict(old,id=ident,kind=kind,key=key,**entry)
        provenance=entry.get('provenance')
        if provenance:
            aliases=[x for x in old.get('usedBy',[]) if x!=provenance]
            item['usedBy']=([provenance]+aliases)[:4]
        item['updatedAt']=time.time();item['jobId']=os.environ.get('SLURM_JOB_ID')
        if kind=='tof' and old.get('status')=='complete' and entry.get('status')=='available':item['status']='complete'
        entries[ident]=item
        doc['entries']=sorted(entries.values(),key=lambda e:e['updatedAt'],reverse=True)[:128]
        doc['updatedAt']=time.time();doc['advisory']=True
        while len(doc['entries'])>1 and len(json.dumps(doc).encode())>480000:doc['entries'].pop()
        tmp=path.with_name('.'+NAME+'.'+uuid.uuid4().hex)
        try:
            tmp.write_text(json.dumps(doc,allow_nan=False));os.replace(tmp,path)
        finally:tmp.unlink(missing_ok=True)

def publish(request,kind,key,**entry):
    try:_publish(request,kind,key,**entry)
    except (OSError,ValueError,KeyError,TypeError) as error:
        # Discovery must never turn a valid scientific result into a failed job.
        print('CACHE INVENTORY: could not update advisory record: '+str(error),flush=True)


def timing(request,report,complete=False):
    model=request.get('tofModel')
    if not model and request.get('acquisition'):
        model=json.loads((Path(request['acquisition'])/'request.json').read_text()).get('tofModel')
    if not model:return
    key=hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest()
    publish(request,'tof',key,status='complete' if complete else 'available',settings=model['settings'],
        detail=report.get('warning') or 'Saved physical timing kernels; matching chunks verified when used.',
        committedGiB=report.get('committedGiB'),budgetGiB=report.get('budgetGiB'))

def resources(request,op):
    from miphys_streaming_v61 import plan
    r=plan(request,op)
    if getattr(op,'_cpu257',None) is not None:
        # At most ceil(CPUs/processes) private images per process, bounded by
        # twice the allocated CPU count across the node. Reserve explicitly.
        image=max(int(__import__('numpy').prod(op.shape)),op.nx*op.ny*op.nz)*8
        extra=2*r['allocatedCpusPerNode']*image
        r['scalarTransposeThreadBytesPerNode']=extra
        r['workerBudgetBytesPerNode']-=extra;r['fixedBytesPerNode']+=extra
        r['workersPerNode']=min(r['workersPerNode'],r['workerBudgetBytesPerNode']//r['estimatedBytesPerWorker'])
        if r['workersPerNode']<1:raise MemoryError('Insufficient memory for threaded transpose buffers')
        r['readersPerNode']=min(r['readersPerNode'],r['workersPerNode'])
        r['nativeThreadsPerWorker']=r['allocatedCpusPerNode']//r['workersPerNode']
        r['nativeThreadsExtraWorkers']=r['allocatedCpusPerNode']%r['workersPerNode']
        r['cpuPolicy']='Memory-bounded processes; allocated CPUs also serve scalar transpose and TOF native work. Small ray groups stay serial.'
    return r


def sensitivity_location(request,op,identity):
    """Canonical H.T(1) for the reviewed straight-ray compact operator only.

    Timing changes flight-delay evaluation, not scalar coefficients/topology.
    Keep MC response, attenuation, acceptance, implementations and base manifest.
    Other operator families keep their previous conservative manifest identity.
    """
    d=op.manifest.get('directionalDetectorOperator',{})
    if not getattr(op,'factorized',False) or d.get('storage')!='directional-regenerated-f64-v142':return op.root/'intrinsic-subset-sensitivity-v93',identity
    physical={k:v for k,v in d.items() if k not in ('timing','recipeKey','responseCacheBytes')}
    scalar=hashlib.sha256(json.dumps(physical,sort_keys=True).encode()).hexdigest()
    return Path(request['cache']).resolve()/'intrinsic-subset-sensitivity-v274',{**identity,'photon':scalar,'photonIdentityContract':'straight-ray-full-timing-marginal-v274'}


_TIMING_SEEN={}
def record_timing_run(root):
    root=Path(root);report=root/'tof-kernel-report-v273.json';request=root/'request.json'
    if not report.exists() or not request.exists():return
    stamp=report.stat().st_mtime_ns
    if _TIMING_SEEN.get(str(root))==stamp:return
    timing(json.loads(request.read_text()),json.loads(report.read_text()))
    _TIMING_SEEN[str(root)]=stamp

# Exact reviewed source changes: v274 threading changes accumulation order only;
# Backend changes below are solely these cache-key compatibility calls.
# Every unknown source revision falls back to its real hash and cannot alias.
def cache_source_digest(path):
    path=Path(path);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    approved=_REVIEWED_CACHE_SOURCES.get(path.name)
    return approved[1] if approved and digest==approved[0] else digest

_REVIEWED_CACHE_SOURCES={'miphys_cpu_recipe_v257.cpp': ('a688215fb822706da5ba259a12e69921bca049a837fd61df8638ccf2889aec63', '1714f79a12872a6753b609915a367cf9133cd251285076269511b061a48e000a'), 'miphys_directional_cpu_v257.py': ('29272c3f11fe1e715a410b76f9da1578db81f2a759d32e1561fef8b1220bad8b', '02ba721db3f4f8b9a9a0cc8f723e286293c5efdbb60fa4a76c7426c586111360')}


def provenance(request):
    """Human-readable frozen inputs, deliberately excluded from physical cache identity."""
    source=request
    if request.get('acquisition'):
        source=json.loads((Path(request['acquisition'])/'request.json').read_text())
    explicit=source.get('cacheProvenanceV275')
    if explicit:return explicit
    doc=source.get('experiment') or {}
    if not doc:return None
    return dict(experimentId=doc.get('id'),experimentName=doc.get('name') or doc.get('metadata',{}).get('name') or 'Saved experiment',
        experimentRevision=doc.get('miphysWorkspaceRevision'),
        phantomName=doc.get('miphysSavedPhantom',{}).get('name') or doc.get('miphysDigitalPhantom',{}).get('summary',{}).get('preset',{}).get('name') or 'Saved experiment object')
