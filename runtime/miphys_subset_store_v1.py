"""Immutable per-run subset packets and transactional image checkpoints.
No coefficient conversion, pruning, or change to row/subset order.
"""
import hashlib,json,os,uuid
from pathlib import Path
import numpy as np

HEADER=4096

def identity(request):
    scientific={k:v for k,v in request.items() if k not in ('nodes','workers','memoryGbPerNode')}
    scientific['storeContract']='exact-subset-packets-v1'
    scientific['manifestDigest']=hashlib.sha256((Path(request['cache'])/'manifest.json').read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(scientific,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def packet(root,token,index,subset,build):
    folder=Path(root)/'subset-packets-v1'/token
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/('%06d-%02d.bin'%(index,subset))
    built=False;source_reads=0
    if not path.exists():
        data=build();source_reads=data['readBytes'];built=True
        arrays={**data['arrays'],'y':data['y']}
        if 'backgroundOverFactor' in data:arrays['backgroundOverFactor']=data['backgroundOverFactor']
        offset=HEADER;meta={'token':token,'index':index,'subset':subset,'chunk':data['chunk'],'arrays':{}}
        for name,a in arrays.items():
            a=np.ascontiguousarray(a);arrays[name]=a
            meta['arrays'][name]={'dtype':a.dtype.str,'shape':list(a.shape),'offset':offset,'bytes':a.nbytes,
                'sha256':hashlib.sha256(memoryview(a).cast('B')).hexdigest()}
            offset+=a.nbytes
        meta['bytes']=offset
        header=json.dumps(meta,separators=(',',':')).encode()
        if len(header)>HEADER-8:raise ValueError('Subset packet header overflow')
        temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
        try:
            with temp.open('wb') as f:
                f.write(len(header).to_bytes(8,'little'));f.write(header);f.write(b'\0'*(HEADER-8-len(header)))
                for a in arrays.values():a.tofile(f)
                f.flush();os.fsync(f.fileno())
            temp.replace(path)
        finally:
            if temp.exists():temp.unlink()
        del data,arrays
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 0<n<=HEADER-8:raise ValueError('Invalid subset packet header')
        meta=json.loads(f.read(n))
        if meta['token']!=token or meta['index']!=index or meta['subset']!=subset or os.fstat(f.fileno()).st_size!=meta['bytes']:
            raise ValueError('Subset packet identity/size mismatch')
    arrays={}
    for name,m in meta['arrays'].items():
        a=np.memmap(path,dtype=m['dtype'],mode='r',offset=m['offset'],shape=tuple(m['shape'])) if m['bytes'] else np.empty(m['shape'],dtype=m['dtype'])
        # Validate once per process; subsequent mapped reads use immutable files.
        key=(str(path),name)
        if key not in VERIFIED:
            h=hashlib.sha256()
            raw=memoryview(a).cast('B')
            for start in range(0,len(raw),8*1024**2):h.update(raw[start:start+8*1024**2])
            if h.hexdigest()!=m['sha256']:raise ValueError('Subset packet checksum mismatch')
            VERIFIED.add(key)
        arrays[name]=a
    result={'chunk':meta['chunk'],'y':arrays.pop('y'),'readBytes':source_reads}
    if 'backgroundOverFactor' in arrays:result['backgroundOverFactor']=arrays.pop('backgroundOverFactor')
    result['arrays']=arrays
    return result,built,meta['bytes']

VERIFIED=set()

def save_checkpoint(root,token,completed,image,sensitivity,records):
    root=Path(root);folder=root/'reconstruction-checkpoints-v1';folder.mkdir(exist_ok=True)
    generation=uuid.uuid4().hex;files={}
    for name,array in [('image',image),('sensitivity',sensitivity)]:
        if array is None:continue
        path=folder/(generation+'-'+name+'.npy')
        with path.open('wb') as f:np.save(f,array,allow_pickle=False);f.flush();os.fsync(f.fileno())
        files[name]={'name':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    pointer=folder/'current.json';old=json.loads(pointer.read_text()) if pointer.exists() else None
    temp=folder/'current.tmp'
    with temp.open('w') as f:
        json.dump(dict(token=token,completed=completed,files=files,records=records),f);f.flush();os.fsync(f.fileno())
    temp.replace(pointer)
    if old:
        for v in old['files'].values():(folder/v['name']).unlink(missing_ok=True)

def load_checkpoint(root,token):
    folder=Path(root)/'reconstruction-checkpoints-v1';pointer=folder/'current.json'
    if not pointer.exists():return None
    state=json.loads(pointer.read_text())
    if state['token']!=token:raise ValueError('Checkpoint scientific settings mismatch; refusing resume')
    for name,m in state['files'].items():
        path=folder/m['name']
        if path.parent!=folder or hashlib.sha256(path.read_bytes()).hexdigest()!=m['sha256']:raise ValueError('Checkpoint checksum mismatch')
        state[name]=np.load(path,allow_pickle=False)
        if not np.all(np.isfinite(state[name])) or np.any(state[name]<0):raise ValueError('Invalid checkpoint values')
    return state


# Sensitivity identities describe numerical dependencies, not submission/packing
# code. This reuses the v65/v93 stores; no new storage format or cache namespace.
def sensitivity_selection(op):
    return dict(start=op.start,stop=op.stop,factor=op.factor,shape=list(op.shape))


def physical_sensitivity(value):
    """Locations/provenance are not coefficients; content fingerprints remain."""
    if isinstance(value,dict):
        return {k:physical_sensitivity(v) for k,v in value.items()
                if k not in ('path','assetCache')}
    if isinstance(value,list):return [physical_sensitivity(v) for v in value]
    return value


def sensitivity_corrections(model):
    import copy
    value=physical_sensitivity(copy.deepcopy(model))
    # Additive data affect the numerator, never H.T(1).
    value.pop('background',None)
    for name in ('scatter','randoms'):
        value.get('selected',{}).pop(name,None)
    return value


def numerical_digest(path,symbols,source=None):
    """Hash executable numerical definitions and their local dependencies.

    Comments/docstrings, unrelated functions and packaging do not enter the key.
    Referenced constants and imports are included. Missing definitions fail closed.
    """
    import ast,copy
    tree=ast.parse(Path(path).read_text() if source is None else source);definitions={};imports=[]
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            definitions[node.name]=node
        elif isinstance(node,(ast.Assign,ast.AnnAssign)):
            targets=node.targets if isinstance(node,ast.Assign) else [node.target]
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name,ast.Name):definitions[name.id]=node
        elif isinstance(node,(ast.Import,ast.ImportFrom)):
            imports.append(node)
    class Clean(ast.NodeTransformer):
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):return None
            return self.generic_visit(node)
    pending=list(symbols);seen={}
    while pending:
        name=pending.pop()
        if name in seen:continue
        if name=='positive_worker.sensitivity':
            function=definitions['positive_worker'];body=next(n for n in function.body if isinstance(n,ast.Try)).body;loop=next(n for n in body if isinstance(n,ast.While))
            branch=next(n for n in loop.body if isinstance(n,ast.If) and 'isinstance(command' in ast.unparse(n.test))
            nodes=[n for n in body[:body.index(loop)] if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('subsets','offsets') for t in n.targets)]+[branch]
            node=ast.Module(body=nodes,type_ignores=[])
        else:
            parts=name.split('.');node=definitions.get(parts[0])
            for part in parts[1:]:
                node=next((n for n in getattr(node,'body',[]) if getattr(n,'name',None)==part),None)
            if node is None:raise ValueError('Missing sensitivity numerical definition: '+str(path)+':'+name)
        node=Clean().visit(copy.deepcopy(node));seen[name]=ast.dump(node,include_attributes=False)
        used={n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
        pending.extend(n for n in used if n in definitions and n not in seen and n!=name.split('.')[0])
    # Keep the bindings used by these definitions, not unrelated I/O imports.
    used=set()
    for name in seen:
        # The dumps include all Name nodes; extracting them is independent of line numbers.
        import re
        used.update(re.findall(r"Name\(id='([^']+)'",seen[name]))
    bindings=[]
    for node in imports:
        relevant=[a for a in node.names if (a.asname or (a.name.split('.')[0] if isinstance(node,ast.Import) else a.name)) in used]
        if relevant:
            node=copy.deepcopy(node);node.names=relevant;bindings.append(ast.dump(node,include_attributes=False))
    return hashlib.sha256(json.dumps([seen,bindings],sort_keys=True,separators=(',',':')).encode()).hexdigest()



def reviewed_subset_storage_source(path):
    """Canonicalize only the reviewed forward encoder, never sensitivity math."""
    import ast
    source=Path(path).read_text()
    node=next((n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='worker'),None)
    if node is None:return None
    body=ast.get_source_segment(source,node)
    if hashlib.sha256(body.encode()).hexdigest()!='6492490e896d94d3660276bfb39f5c076dfd8e192e6b29ab0e39664f9807dbb4':return None
    changed="        if mode=='intrinsic_forward':\n            if cmd.get('subsetLatentStorageVersion',0)==199:\n                if timing or cmd.get('empiricalSubset') or not op.manifest.get('directionalDetectorOperator'):\n                    raise ValueError('v199 requires non-TOF directional measured subsets')\n                from miphys_subset_latent_v199 import encode as encode_subset\n                values=encode_subset(values,p,response,i,cmd['subsets'],cmd['subset'])\n            native.save_projection((native.PROJECTION_ROOT or root/'intrinsic-latent')/('%06d.npy'%i),values)"
    if source.count(changed)!=1:return None
    prior=source.replace(changed,"        if mode=='intrinsic_forward':native.save_projection((native.PROJECTION_ROOT or root/'intrinsic-latent')/('%06d.npy'%i),values)")
    node=next(n for n in ast.parse(prior).body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    if hashlib.sha256(ast.get_source_segment(prior,node).encode()).hexdigest()!='ffa3c1a0e768bcf9ee6f115149e59d2b0c3bd4afe2715c19741626880977b4e5':
        raise ValueError('Reviewed storage compatibility reference mismatch')
    return prior

def sensitivity_runtime(family,model,op=None,code=None,subsets=None):
    code=Path(code or Path(__file__).parent)
    selected={
        'miphys_cached_projector.py':['CachedProjector.__init__','CachedProjector._array','CachedProjector.blocks','CachedProjector.back_chunk'],
        'miphys_streaming_v61.py':['row_info','batches','resident'],
        'cached_corrections.py':['transpose','reduce','has_blur'],
    }
    if family=='intrinsic':
        selected.update({
            'miphys_intrinsic_pipeline_v93.py':['worker'],
            'miphys_intrinsic_psf_v93.py':['subset','pairs','extract','axis_response','Response.load','Response.__init__','Response.apply','Response.split'],
        })
        if model.get('energyEfficiency'):selected['miphys_energy_efficiency_v95.py']=['pair_factors','Response']
        if model.get('selected',{}).get('crystalNormalization'):selected['miphys_crystals_v107.py']=['pair_factors','normalization','mask','mc_weights']
        if model.get('selected',{}).get('empiricalDetector'):
            selected['miphys_empirical_detector_v109.py']=['Response','SubsetWeights']
    else:selected['run_cached_web.py']=['positive_worker.sensitivity','pair_transmission']
    if model.get('range'):selected['miphys_positron_range_v69.py']=['operator','Displacement','MaterialDisplacement']
    if model.get('gaussian'):selected['miphys_gaussian_noncollinearity_v82.py']=['operator','MaterialGaussian']
    if model.get('detectorPsf'):selected['miphys_detector_psf_v90.py']=['operator','DetectorPSF']
    if any(model.get('blur',{}).values()):selected['cached_effects.py']=['blurred_source']
    if model.get('shapes'):selected['cached_effects.py']=sorted(set(selected.get('cached_effects.py',[])+['transmission']))
    if op is not None and getattr(op,'factorized',False):
        selected['miphys_directional_projector_v149.py']=['project','compact','compact_batches','bind']
        selected['miphys_directional_compact_v142.py']=['groups']
    result={name:numerical_digest(code/name,symbols) for name,symbols in selected.items()}
    if family=='intrinsic':
        name='miphys_intrinsic_pipeline_v93.py'
        reviewed=reviewed_subset_storage_source(code/name)
        if reviewed is not None:result[name]=numerical_digest(code/name,selected[name],source=reviewed)
    # v165 leaves n=1,2 assignment exactly unchanged. Canonicalize only the
    # reviewed selector, using this interpreter's AST format. Every other
    # numerical definition/dependency remains in the fingerprint.
    if family=='intrinsic' and subsets in (1,2):
        name='miphys_intrinsic_psf_v93.py'
        old_source=reviewed_legacy_subset_source(code/name)
        if old_source is not None:
            result[name]=numerical_digest(code/name,selected[name],source=old_source)
    if op is not None and getattr(op,'factorized',False):
        # Reviewed lossless storage change: preserve existing sensitivity keys
        # only for this exact projector/helper pair. Unknown helper edits or
        # numerical projector changes must invalidate rather than alias a cache.
        name='miphys_directional_projector_v149.py'
        if 'compact_runtime_cache' in (code/name).read_text():
            helper='miphys_directional_attenuation_v141.py'
            helper_sha=hashlib.sha256((code/helper).read_bytes()).hexdigest()
            projector_sha=hashlib.sha256((code/name).read_bytes()).hexdigest()
            if (projector_sha,helper_sha)==(_REVIEWED_PROJECTOR_V161_SHA256,_REVIEWED_ATTENUATION_V161_SHA256):
                # ast.dump changes between Python versions. Recreate the prior
                # fingerprint with this interpreter instead of substituting a
                # digest generated on the development machine. The reference
                # is parsed only; no projector or cache-building code is run.
                reference=_SENSITIVITY_PROJECTOR_V149_REFERENCE
                if hashlib.sha256(reference.encode()).hexdigest()!=_SENSITIVITY_PROJECTOR_V149_REFERENCE_SHA256:
                    raise ValueError('Sensitivity compatibility reference checksum mismatch')
                result[name]=numerical_digest(code/name,selected[name],source=reference)
            else:result[helper]=helper_sha
        result['miphys_directional_projector_v149.cpp']=hashlib.sha256((code/'miphys_directional_projector_v149.cpp').read_bytes()).hexdigest()
    # Pure numerical dependencies imported across module boundaries. Keep their
    # complete source fingerprints; no driver/readout packaging files enter here.
    dependencies=[]
    if model.get('range'):dependencies.append('miphys_range_library_v1.py')
    if model.get('selected',{}).get('rateEffects'):dependencies.append('miphys_rate_effects_v105.py')
    if op is not None and getattr(op,'factorized',False):
        dependencies.extend(('miphys_directional_cpu_v193.py', 'miphys_directional_projector_v193.cpp', 'miphys_directional_response_v193.cpp', 'miphys_directional_clip_v193.cpp'))
        dependencies.extend(('miphys_directional_packed_v140.py',
            'miphys_directional_detector_v111.py','miphys_directional_angular_v143.py',
            'miphys_directional_native_v146.py','miphys_directional_native_v146.cpp',
            'miphys_directional_response_cache_v146.py','miphys_siddon_part1.py',
            'miphys_voxel_attenuation_v68.py'))
    if op is not None and getattr(op,'_cpu253',None) is not None:
        dependencies.extend(('miphys_cpu_recipe_v253.cpp','miphys_cpu_recipe_encode_v253.cpp',
            'miphys_cpu_recipe_native_v253.py','miphys_directional_cpu_v253.py',
            'miphys_cpu_recipe_codec_v253.py','miphys_cpu_recipe_store_v253.py'))
    if op is not None and getattr(op,'_cpu257',None) is not None:
        dependencies.extend(('miphys_cpu_recipe_v257.cpp','miphys_cpu_recipe_native_v257.py',
            'miphys_directional_cpu_v257.py','miphys_cpu_recipe_encode_v253.cpp',
            'miphys_cpu_recipe_native_v253.py','miphys_cpu_recipe_codec_v253.py','miphys_cpu_recipe_store_v253.py'))
    from miphys_prepared_cache_v274 import cache_source_digest
    for name in dependencies:result[name]=cache_source_digest(code/name)
    return result


_SUBSET_V165_REFERENCE='''def subset(a,b,n):
    if n<=2:return (b*(b-1)//2+a)%n
    return ((a+b)//2)%n
'''
_SUBSET_LEGACY_REFERENCE='def subset(a,b,n):return (b*(b-1)//2+a)%n\n'

def reviewed_legacy_subset_source(path):
    """Numerical equivalence is restricted to the exact reviewed selector."""
    import ast
    path=Path(path);source=path.read_text()
    expected=numerical_digest(path,['subset'],source=_SUBSET_V165_REFERENCE)
    if numerical_digest(path,['subset'])!=expected:return None
    tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='subset')
    lines=source.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1])+_SUBSET_LEGACY_REFERENCE+''.join(lines[node.end_lineno:])


def sensitivity_coarsening_candidates(root,identity,model,op,code=None):
    """Exact unions only; no directory scan or coefficient reads.

    For modulo partitions, source_subset % target_count is the target subset.
    One subset is additionally the union of every reviewed angular subset.
    Identity checks retain geometry, selection, corrections, scale and runtime.
    """
    root=Path(root);code=Path(code or Path(__file__).parent)
    target=identity['subsets'];partition=identity['partition'];result=[]
    legacy='measured-unordered-face-pair-triangular-index-mod-S'
    angular='measured-face-midpoint-angular-interleave-v165'
    if partition not in (legacy,angular) or type(target) is not int or not 1<=target<=32:return result
    variants=[(partition,identity['implementation'])]
    if target==1 and reviewed_legacy_subset_source(code/'miphys_intrinsic_psf_v93.py') is not None:
        variants.append((angular,sensitivity_runtime('intrinsic',model,op,code,subsets=8)))
    for count in range(target*2,33,target):
        for source_partition,runtime in variants:
            if source_partition==angular and count<=2:continue
            source_identity={**identity,'subsets':count,'partition':source_partition,'implementation':runtime}
            key=hashlib.sha256(json.dumps(source_identity,sort_keys=True).encode()).hexdigest()
            directory=root/key;manifest=directory/'manifest.json'
            if not manifest.is_file() or manifest.stat().st_size>1024*1024:continue
            if json.loads(manifest.read_text())!=source_identity:continue
            result.append((directory,source_identity,target))
    return result


def load_coarsened_sensitivity(candidates,subset,shape):
    """Read verified maps once per contributing subset; never modify sources."""
    import fcntl
    import miphys_array_store_v150 as arrays
    for directory,identity,target in candidates:
        count=identity['subsets'];lock_path=directory/'build.lock'
        # A published cache always has a build lock. Do not create source files.
        if not lock_path.is_file():continue
        with lock_path.open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_SH)
            manifest=directory/'manifest.json'
            if not manifest.is_file() or json.loads(manifest.read_text())!=identity:continue
            if any(not arrays.exists(directory/('%02d.npy'%i)) or
                   not (directory/('%02d.json'%i)).is_file() for i in range(count)):continue
            value=None
            for i in range(subset,count,target):
                path=directory/('%02d.npy'%i)
                part=load_sensitivity_array(path,path.with_suffix('.json'),shape)
                if part is None:raise ValueError('Published sensitivity source became incomplete')
                if value is None:value=np.array(part,dtype=np.float64,copy=True)
                else:value+=part
            if value is None or not np.isfinite(value).all() or not value.any():
                raise ValueError('Invalid coarsened sensitivity; no map published')
            return value,dict(source=str(directory),sourceSubsets=count,targetSubsets=target,
                              sourceIndices=list(range(subset,count,target)),method='sum-verified-subset-maps')
    return None,None


def subset_coverage(sens,full):
    """One in-memory check after maps load; no monitoring or projector work."""
    support=full>0;items=[]
    for i,value in enumerate(sens):
        fraction=np.divide(value,full,out=np.zeros_like(full),where=support)
        items.append(dict(subset=i+1,zeroSensitivityVoxels=int(np.count_nonzero(support&(value==0))),
                          minimumFraction=float(fraction[support].min()) if support.any() else 0.,
                          maximumFraction=float(fraction.max())))
    return dict(contract='miphys-subset-coverage-v165',supportedVoxels=int(np.count_nonzero(support)),
                subsets=items,hasCoverageGaps=any(v['zeroSensitivityVoxels'] for v in items))


def compatible_sensitivity_runtime(runtime):
    return bool(runtime) and all(v in LEGACY_SENSITIVITY_NUMERICS.get(k,()) for k,v in runtime.items())


def load_sensitivity_array(path,receipt,shape):
    """One array read verifies both its receipt and numerical validity."""
    import io
    import miphys_array_store_v150 as arrays
    path,receipt=Path(path),Path(receipt)
    if not arrays.exists(path) or not receipt.is_file():return None
    meta=json.loads(receipt.read_text())
    # Sensitivity arrays are ordinary NPYs, outside packed output transactions.
    if path.is_file():
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=meta.get('sha256'):raise ValueError('Saved sensitivity checksum mismatch')
        value=np.load(io.BytesIO(raw),allow_pickle=False)
    else:
        if arrays.digest(path)!=meta.get('sha256'):raise ValueError('Saved sensitivity checksum mismatch')
        value=arrays.load(path,allow_pickle=False)
    if value.shape!=tuple(shape) or not np.isfinite(value).all() or np.any(value<0):raise ValueError('Invalid saved sensitivity array')
    return value


# Known v150/v151/v152 numerical implementations. Populated from the reviewed
# source snapshots; incompatible numerical edits disable legacy adoption.
LEGACY_SENSITIVITY_NUMERICS = {'cached_corrections.py': ['a05970ced424a63fdced03facfb6fd13be800035807c955af03b600cf4d6788c'], 'cached_effects.py': ['2a96e2f1cb49769badad9c67177740d693c3ac98389bf192b5ac9e3f19ae05f4', '6a2228bfa19159b84c635396292adac24f4b8cee6e8f4a2bf96879969d533dfb', 'eb2abe629d46d96b9822ecb806117b66d88313f995e016efd4f783f10d61daa8'], 'miphys_cached_projector.py': ['22a226ab1b72a754e28f2b83004cd8868198c18dbf986c4faace888fed1b2315'], 'miphys_crystals_v107.py': ['d1e0a35c14d07c160f258cefb91a47f9b573bd0f4b456a58397628893cc8547a'], 'miphys_detector_psf_v90.py': ['c1202a697e57a7bc5e28ce9ceb2bb09d7cb7f62d7056e17a4930761a84123f6c'], 'miphys_directional_angular_v143.py': ['7085874956194e48f57ea7712c430c93b9f52953b75b4d77cbfce7e5ca4b1a2d'], 'miphys_directional_compact_v142.py': ['520e75b10165dcb098a0b4ffb39e3c22d879b4158e67e23c99cb98476ce05f2d'], 'miphys_directional_detector_v111.py': ['52701ad92e2ba46ad60a4da7acd3525d63acdcb3528b5e7922aeeb274703fb40'], 'miphys_directional_native_v146.cpp': ['7b5fef73d6ff5f13774ba7aef19f94cb2378e85726ef7fe9a513a3634cbfdeb5'], 'miphys_directional_native_v146.py': ['7bf0d15760f66710dc12c4a51bb22cec57e1846d66c5aaddc7b8f0cb61ace318'], 'miphys_directional_packed_v140.py': ['5a075f3b018c8f8532b84f4fe239f25f92f2fa299090f88aeba24ecd00b356f1'], 'miphys_directional_projector_v149.cpp': ['84c207c4aa2386dd15838ddb7a73322831726692e6530c8f84572dd64212f863'], 'miphys_directional_projector_v149.py': ['630e91ddacbd6eeafe2a337e643988d994c9856d1ccdbdf886228833d189f3d8'], 'miphys_directional_response_cache_v146.py': ['27d747c1899df7dfc5046ebff15dc642129b66a99dca7cdef73ca6208915ee00'], 'miphys_empirical_detector_v109.py': ['83ceb0bbf6423baf8cb2c40badcb006bad6eb4a83e8f48b1df32516c31e77cbd'], 'miphys_energy_efficiency_v95.py': ['f9f2b1adc06df29f99e77a1c717412524b4b0bca094743cf2140d573da3e0eba'], 'miphys_gaussian_noncollinearity_v82.py': ['017fa3bd492818fca241338949fe89050a46d736f5616793a29f2441af1bc5c3'], 'miphys_intrinsic_pipeline_v93.py': ['348f675aa226f256b42913a54df707bf8b54316636360f1ae6391c04c4aa4354'], 'miphys_intrinsic_psf_v93.py': ['1125e036f8a056032baa5447aab07e36a7e5b50e85b90e8e4aa0c761b425d353'], 'miphys_positron_range_v69.py': ['8e27f13d3e38fa5ba8fd313ee007f8d3e0ca47aff842d60a28d47167348f32af'], 'miphys_range_library_v1.py': ['9f3326c4cdfdc8480c6e8c1a798bdb5e989fac79dd5580665715c532e8ffa796'], 'miphys_rate_effects_v105.py': ['41f223d39f8e724115de2188f843723f43b46d285038ad864fac1b194ea0913a'], 'miphys_siddon_part1.py': ['3a4ed47a4222f0f7ddda772a8ff7413207ba5dadbcbd84a28c566685be56b3c2'], 'miphys_streaming_v61.py': ['45f8ceea56121c597ef9ad08642cb30823e5ae46e609a0728dd71dd4d1ece651'], 'miphys_voxel_attenuation_v68.py': ['6d9555672fbab0481ab2d238dd29cd3e26e2fbbaa5080b059797f8a8e4396397'], 'run_cached_web.py': ['22ca7085de3e739c400ba373bb37664182db1d9b55b2e6f3ecdd56ebe338c2ef']}
LEGACY_INTRINSIC_IMPLEMENTATIONS = ('5209bc4315072825f361002226db32f73d8dc96ee3f40c23b77e95d1e0007ca7', 'e14c081efd624140d0a3171878205f9360650259d3a9e12c3aac59d04e662dc2', '404abce89c40c8e0cca507c695a0fd65056f30471e6ed6ea850a58bf44c55bfd')
LEGACY_SUBSET_RUNTIMES = ({'miphys_reconstruction_cluster_v1.py': '4afb50dc79862f5385d97aee8d782af3f88a58c70e06a8d98578aa92af27f9ca', 'run_cached_web.py': 'cf90a7cc8b93bc60e5e4a7809233ba012844aec9bf0ab47e0e3b5c08421e948a', 'miphys_cached_projector.py': '72f9f6eaf7640d358f866de5757ea483b466731cbe1c49e91f86e5ab5cdbb4ce', 'miphys_streaming_v61.py': '11a5d6ffc671d8e621a5161de3725ffa73c2de86136074b7e8b4aab8cb38c04e', 'miphys_positron_range_v69.py': '8c18369f5380e5a7c9c888ec4835cb7db81b878884b83a8758e8c188ec7ac494', 'miphys_range_library_v1.py': '9f3326c4cdfdc8480c6e8c1a798bdb5e989fac79dd5580665715c532e8ffa796', 'cached_corrections.py': '21ed7f1a4a7a7df9fd0b26467e2482bddc8efbbdf90ed7545c25faaae6a4ad82', 'cached_effects.py': '8d8bc0add81c96dde85743875fe52a5a35bf068fe813f9a03b1768db6f42a392', 'cached_attenuation.py': '637149051814d76ebadb008f9413924430a9704f017b38b0a33e29655694b02d', 'miphys_gaussian_noncollinearity_v82.py': '1d53b74f847a3c8c5aa4cbdf19fd532760043393bbe43dfed68faa20ac6bbc51', 'miphys_detector_psf_v90.py': 'f524e06b49a82a469b8d5f55c9ad7c8e3e10383a3ad864730b6e3a667403f4fc'}, {'miphys_reconstruction_cluster_v1.py': '4afb50dc79862f5385d97aee8d782af3f88a58c70e06a8d98578aa92af27f9ca', 'run_cached_web.py': '0942e69d3f173faa0fba70073d9c885264f6c7df1465c2215086f7f72434f5fa', 'miphys_cached_projector.py': '72f9f6eaf7640d358f866de5757ea483b466731cbe1c49e91f86e5ab5cdbb4ce', 'miphys_streaming_v61.py': '11a5d6ffc671d8e621a5161de3725ffa73c2de86136074b7e8b4aab8cb38c04e', 'miphys_positron_range_v69.py': '8c18369f5380e5a7c9c888ec4835cb7db81b878884b83a8758e8c188ec7ac494', 'miphys_range_library_v1.py': '9f3326c4cdfdc8480c6e8c1a798bdb5e989fac79dd5580665715c532e8ffa796', 'cached_corrections.py': '21ed7f1a4a7a7df9fd0b26467e2482bddc8efbbdf90ed7545c25faaae6a4ad82', 'cached_effects.py': '8d8bc0add81c96dde85743875fe52a5a35bf068fe813f9a03b1768db6f42a392', 'cached_attenuation.py': '637149051814d76ebadb008f9413924430a9704f017b38b0a33e29655694b02d', 'miphys_gaussian_noncollinearity_v82.py': '1d53b74f847a3c8c5aa4cbdf19fd532760043393bbe43dfed68faa20ac6bbc51', 'miphys_detector_psf_v90.py': 'f524e06b49a82a469b8d5f55c9ad7c8e3e10383a3ad864730b6e3a667403f4fc'})


# v163: exact reviewed source pair; reference is fingerprinted, never executed.
_REVIEWED_PROJECTOR_V161_SHA256 = 'b8646ac9f41e6e449117780abda545b6646a447fe87e175fc85016080edf1e6c'
_REVIEWED_ATTENUATION_V161_SHA256 = 'c0a78b781989d7be9c80bb33b97c534f3f6256a45715cc76a2d66f9474e96a6c'
_SENSITIVITY_PROJECTOR_V149_REFERENCE_SHA256 = '4965766235cad6fdda7dd901e438100342fb47651d4d9d281ebf1d6cb0789453'
_SENSITIVITY_PROJECTOR_V149_REFERENCE = '"""Compiled float64 directional FP/adjoint, with fused acquisition sensitivity.\n\nRetains the immutable v140--146 model, quadrature, caches and patient law.\nNo coefficient matrix, response pruning, quantization or fast-math is introduced.\n"""\nimport ctypes as C\nimport fcntl\nimport hashlib\nimport json\nimport math\nimport os\nfrom pathlib import Path\nimport shutil\nimport struct\nimport subprocess\nimport time\nimport numpy as np\n\nCONTRACT=\'miphys-directional-projector-v149\'\nLIBRARIES={}\nPREPARED={}\n\nclass Frame(C.Structure):\n    _fields_=[(n,C.c_int64) for n in \'rays detectors nx ny nz start stop factor bins begin end\'.split()]+[(n,C.c_double) for n in (\'scale\',\'sigma\')]+[(n,C.c_void_p) for n in \'lptr rptr lid rid lp rp blocks channels a b weight enter leave trans low high edges image values backvalues tofedges projection back active counts\'.split()]\n\ndef prepare(folder):\n    from miphys_attenuation_v66 import digest\n    from miphys_directional_cluster_v134 import atomic\n    folder=Path(folder)/\'native-projector-v149\'\n    if str(folder) in PREPARED:return PREPARED[str(folder)]\n    source=Path(__file__).with_suffix(\'.cpp\')\n    compiler=shutil.which(os.environ.get(\'CXX\',\'c++\')) or shutil.which(\'g++\')\n    if not compiler:raise RuntimeError(\'Directional projection requires a C++17 compiler; load the compiler module\')\n    flags=[\'-std=c++17\',\'-O3\',\'-fno-fast-math\',\'-ffp-contract=off\',\'-shared\',\'-fPIC\']\n    version=subprocess.check_output([compiler,\'--version\'],text=True,timeout=15).splitlines()[0]\n    key=hashlib.sha256(source.read_bytes()+json.dumps([version,flags]).encode()).hexdigest()\n    folder.mkdir(parents=True,exist_ok=True);target=folder/(key+\'.so\');receipt=target.with_suffix(\'.json\')\n    with (folder/\'build.lock\').open(\'a+b\') as lock:\n        fcntl.flock(lock,fcntl.LOCK_EX)\n        if receipt.exists():\n            if not target.exists() or digest(target)!=json.loads(receipt.read_text())[\'sha256\']:raise ValueError(\'Directional projector library checksum mismatch\')\n        else:\n            temp=target.with_suffix(\'.tmp-\'+str(os.getpid()))\n            try:\n                r=subprocess.run([compiler,*flags,str(source),\'-o\',str(temp)],capture_output=True,text=True,timeout=180)\n                if r.returncode:raise RuntimeError(\'Directional projector build failed: \'+r.stderr[-4000:])\n                temp.replace(target);atomic(receipt,dict(contract=CONTRACT,sha256=digest(target),sourceSha256=digest(source),compiler=version,flags=flags))\n            finally:temp.unlink(missing_ok=True)\n    PREPARED[str(folder)]=str(target)\n    return str(target)\n\ndef library(op):\n    if hasattr(op,\'_projector149_library\'):return op._projector149_library\n    if op.manifest.get(\'compactDirectional\'):\n        from miphys_directional_compact_v142 import load_state\n        folder=load_state(op)[\'base\']\n    else:folder=op.root\n    path=prepare(folder)\n    if path not in LIBRARIES:\n        lib=C.CDLL(path);lib.projector_frame_size.restype=C.c_size_t\n        if lib.projector_frame_size()!=C.sizeof(Frame):raise RuntimeError(\'Directional projector ABI mismatch\')\n        lib.projector_index.argtypes=[C.c_void_p,C.c_void_p,C.c_uint64,C.c_void_p,C.c_int];lib.projector_index.restype=C.c_void_p\n        lib.projector_index_free.argtypes=[C.c_void_p];lib.projector_index_free.restype=None\n        for name in (\'projector_active\',\'projector_batch\'):\n            f=getattr(lib,name);f.argtypes=[C.c_void_p,C.POINTER(Frame),C.c_void_p,C.c_int];f.restype=C.c_int\n        lib.projector_record.argtypes=[C.POINTER(Frame),C.c_int64,C.c_int64]+[C.c_void_p]*7+[C.c_int];lib.projector_record.restype=C.c_int\n        LIBRARIES[path]=lib\n    op._projector149_library=LIBRARIES[path];op._projector149_path=path\n    return LIBRARIES[path]\n\ndef bind(frame,refs,name,value,dtype=\'<f8\'):\n    if value is None:setattr(frame,name,None);return\n    a=np.ascontiguousarray(value,dtype=dtype);refs[name]=a;setattr(frame,name,a.ctypes.data)\n\ndef checked(status,error):\n    if status:raise ValueError(error.value.decode())\n\ndef skip_response(cache,indices,directions,entries):\n    """Seek past an unused prefix without interpolating/decompressing it.\n\nInput signatures and frame bounds remain checked. Only requested ray intervals\nare evaluated; skipped packets cannot contribute to this measured chunk.\n"""\n    cache.calls+=1\n    if cache.reader is None or cache.calls>cache.saved[\'calls\']:return\n    h=hashlib.sha256()\n    for a,dtype in ((indices,\'<u4\'),(directions,\'<f8\'),(entries,\'<f8\')):h.update(memoryview(np.ascontiguousarray(a,dtype=dtype)).cast(\'B\'))\n    header=cache.reader.read(40)\n    if len(header)!=40 or header[:32]!=h.digest():raise ValueError(\'Directional response cache input checksum mismatch\')\n    size=struct.unpack(\'<Q\',header[32:])[0];offset=cache.reader.tell()\n    if size>64*1024**2 or offset+size>cache.saved[\'bytes\']:raise ValueError(\'Invalid directional response cache frame\')\n    cache.reader.seek(offset+size)\n\ndef compact_batches(s,spec):\n    from miphys_directional_compact_v142 import groups\n    from miphys_directional_response_cache_v146 import session\n    ordinal=0;i=spec[\'incident\']\n    with session(s,i):\n        for batch in groups(s,i):\n            a,b,d,weights,ea,eb,jj,en,ex=batch;n=len(jj)\n            begin=max(0,spec[\'rayStart\']-ordinal);end=min(n,spec[\'rayStop\']-ordinal);ordinal+=n\n            if begin>=end:\n                if ordinal>=spec[\'rayStop\']:break\n                if s[\'use\']:\n                    cache=s[\'table\'].session\n                    skip_response(cache,np.full(n,i,dtype=\'<u4\'),-d,ea);skip_response(cache,jj,d,eb)\n                continue\n            if s[\'use\']:\n                left=s[\'table\'].many(np.full(n,i,dtype=\'<u4\'),-d,ea);right=s[\'table\'].many(jj,d,eb)\n            else:\n                ptr=np.arange(n+1,dtype=\'<u8\');left=(ptr,np.full(n,i,dtype=\'<u4\'),np.ones(n));right=(ptr,jj.astype(\'<u4\'),np.ones(n))\n            yield batch,left,right,begin,end\n            if ordinal>=spec[\'rayStop\']:break\n\ndef compact(op,chunk,lib,f,refs,error,metrics):\n    from miphys_directional_compact_v142 import load_state,pair_keys\n    s=load_state(op);spec=chunk[\'factorized\'];cfg=s[\'cfg\'];n=len(s[\'scanner\'][\'ids\'])\n    if not (0<=spec[\'incident\']<n-1 and 0<=spec[\'rayStart\']<spec[\'rayStop\']):raise ValueError(\'Invalid compact ray interval\')\n    if f.bins>1 and not s[\'timing\']:raise ValueError(\'Directional TOF requires path-specific timing\')\n    keys=pair_keys(op.root,chunk);selected=chunk.get(\'_selectedRows\');rows=None\n    if selected is not None:\n        selected=np.asarray(selected,dtype=np.int64)\n        if len(selected)!=chunk[\'pairs\'] or np.any(selected<0) or np.any(selected>=len(keys)) or np.any(selected[1:]<=selected[:-1]):raise ValueError(\'Invalid selected directional rows\')\n        if not len(selected):return\n        rows=np.full(len(keys),-1,dtype=\'<i8\');rows[selected]=np.arange(len(selected))\n    elif len(keys)!=chunk[\'pairs\']:raise ValueError(\'Directional pair count mismatch\')\n    index=lib.projector_index(keys.ctypes.data,None if rows is None else rows.ctypes.data,len(keys),error,len(error))\n    if not index:raise ValueError(error.value.decode())\n    low=np.asarray(cfg[\'centerMm\'])-np.asarray(cfg[\'fovMm\'])/2;high=low+cfg[\'fovMm\']\n    f.detectors=n\n    for name,value,dtype in [(\'blocks\',s[\'scanner\'][\'blocks\'],\'<i8\'),(\'channels\',s[\'channelWeights\'],\'<f8\'),(\'low\',low,\'<f8\'),(\'high\',high,\'<f8\'),(\'edges\',np.concatenate([np.linspace(low[j],high[j],int(cfg[\'grid\'][j])+1)[1:-1] for j in range(3)]),\'<f8\')]:bind(f,refs,name,value,dtype)\n    t=time.perf_counter();previous=dict(s.get(\'_responseMetrics\',{}))\n    try:\n        for batch,left,right,begin,end in compact_batches(s,spec):\n            metrics[\'generationSeconds\']+=time.perf_counter()-t\n            a,b,d,w,ea,eb,jj,en,ex=batch;f.rays=len(a);f.begin=begin;f.end=end\n            for name,value,dtype in [(\'lptr\',left[0],\'<u8\'),(\'lid\',left[1],\'<u4\'),(\'lp\',left[2],\'<f8\'),(\'rptr\',right[0],\'<u8\'),(\'rid\',right[1],\'<u4\'),(\'rp\',right[2],\'<f8\'),(\'a\',a,\'<f8\'),(\'b\',b,\'<f8\'),(\'weight\',w,\'<f8\'),(\'enter\',en,\'<f8\'),(\'leave\',ex,\'<f8\'),(\'active\',np.zeros(len(a),dtype=\'u1\'),\'u1\')]:bind(f,refs,name,value,dtype)\n            t=time.perf_counter();checked(lib.projector_active(index,C.byref(f),error,len(error)),error);metrics[\'nativeSeconds\']+=time.perf_counter()-t\n            ix=np.flatnonzero(refs[\'active\']);trans=np.ones(len(a))\n            t=time.perf_counter()\n            if len(ix) and \'transmission\' in s:trans[ix]=s[\'transmission\'](a[ix],b[ix])\n            if not np.isfinite(trans).all() or np.any(trans<0) or np.any(trans>1):raise ValueError(\'Invalid regenerated patient transmission\')\n            metrics[\'attenuationSeconds\']+=time.perf_counter()-t;bind(f,refs,\'trans\',trans)\n            t=time.perf_counter();checked(lib.projector_batch(index,C.byref(f),error,len(error)),error);metrics[\'nativeSeconds\']+=time.perf_counter()-t;t=time.perf_counter()\n    finally:\n        lib.projector_index_free(index)\n        current=s.get(\'_responseMetrics\',{})\n        for key in (\'cachedRays\',\'regeneratedRays\',\'cacheReadSeconds\',\'nativeSeconds\'):\n            metrics[\'response\'+key[0].upper()+key[1:]]=current.get(key,0)-previous.get(key,0)\n\ndef project(op,chunk,image=None,values=None,out=None,timing=None,backvalues=None,fused=False):\n    if (image is None)==(values is None):raise ValueError(\'Choose directional forward or transpose\')\n    if fused and image is None:raise ValueError(\'Fused projection requires an image\')\n    if backvalues is not None and not fused:raise ValueError(\'Sensitivity weights require fused projection\')\n    total=time.perf_counter();forward=image is not None;bins=timing[\'settings\'][\'binCount\']+2 if timing else 1;shape=(chunk[\'pairs\'],bins) if timing else (chunk[\'pairs\'],)\n    f=Frame(nx=op.nx,ny=op.ny,nz=op.nz,start=op.start,stop=op.stop,factor=op.factor,bins=bins,scale=op.coefficient_scale);refs={}\n    projection=np.zeros(shape) if forward else None\n    back=(np.zeros(op.shape) if out is None else out) if not forward or fused else None\n    if back is not None and (back.shape!=op.shape or back.dtype!=np.float64 or not back.flags.c_contiguous or not back.flags.writeable):raise ValueError(\'Directional output must be writable contiguous float64 with image shape\')\n    if forward and np.shape(image)!=op.shape:raise ValueError(\'Directional image shape mismatch\')\n    if not forward and np.shape(values)!=shape:raise ValueError(\'Directional projection shape mismatch\')\n    if backvalues is not None and np.shape(backvalues)!=shape:raise ValueError(\'Directional sensitivity weight shape mismatch\')\n    for name,value in [(\'image\',image),(\'values\',values),(\'backvalues\',backvalues),(\'projection\',projection),(\'back\',back)]:bind(f,refs,name,value)\n    bind(f,refs,\'counts\',np.zeros(3,dtype=\'<u8\'),\'<u8\')\n    if timing:\n        from miphys_tof_v106 import edges\n        bind(f,refs,\'tofedges\',edges(timing));f.sigma=timing[\'settings\'][\'timingFwhmPs\']/math.sqrt(8*math.log(2))\n    lib=library(op);error=C.create_string_buffer(1024)\n    metrics=dict(calls=1,fusedCalls=int(fused),generationSeconds=0.,nativeSeconds=0.,attenuationSeconds=0.)\n    if chunk[\'factorized\'][\'format\']==\'directional-regenerated-f64-v142\':compact(op,chunk,lib,f,refs,error,metrics)\n    else:\n        from miphys_directional_packed_v140 import records\n        t=time.perf_counter()\n        for row,p,reverse,col,w,delay in records(op,chunk):\n            metrics[\'generationSeconds\']+=time.perf_counter()-t\n            if timing and delay is None:raise ValueError(\'Directional TOF requires path-specific timing\')\n            arrays=[np.ascontiguousarray(v,dtype=dtype) if v is not None else None for v,dtype in zip((row,p,reverse,col,w,delay),(\'<i8\',\'<f8\',\'u1\',\'<i8\',\'<f8\',\'<f8\'))]\n            t=time.perf_counter();checked(lib.projector_record(C.byref(f),len(row),len(col),*[a.ctypes.data if a is not None else None for a in arrays],error,len(error)),error);metrics[\'nativeSeconds\']+=time.perf_counter()-t\n            refs[\'counts\']+=np.array([1,len(col),len(row)],dtype=\'<u8\');t=time.perf_counter()\n    metrics.update(zip((\'rays\',\'voxelSegments\',\'pairOutcomes\'),map(int,refs[\'counts\'])));metrics[\'elapsedWorkerSeconds\']=time.perf_counter()-total\n    accumulated=getattr(op,\'_projector149_metrics\',{})\n    for key,value in metrics.items():accumulated[key]=accumulated.get(key,0)+value\n    op._projector149_metrics=accumulated\n    return (projection,back) if fused else projection if forward else back\n\ndef report(op,root):\n    """One small cumulative file per worker, overwritten at chunk boundaries."""\n    if not hasattr(op,\'_projector149_metrics\'):return\n    from miphys_directional_cluster_v134 import atomic\n    folder=Path(root)/\'projection-profile-v149\';folder.mkdir(exist_ok=True)\n    import socket\n    atomic(folder/(\'%s-%s.json\'%(socket.gethostname(),os.getpid())),dict(contract=CONTRACT,backend=op._projector149_path,cacheKey=op.manifest.get(\'key\'),precision=\'float64; no fast-math\',updatedAt=time.time(),timingScope=\'cumulative worker seconds, not wall time\',**op._projector149_metrics))\n\n\ndef summarize(root):\n    profiles=[]\n    for path in sorted((Path(root)/\'projection-profile-v149\').glob(\'*.json\')):\n        value=json.loads(path.read_text())\n        if value.get(\'contract\')!=CONTRACT:raise ValueError(\'Unknown projector profile contract\')\n        profiles.append(value)\n    names=(\'calls\',\'fusedCalls\',\'rays\',\'voxelSegments\',\'pairOutcomes\',\'generationSeconds\',\'nativeSeconds\',\'attenuationSeconds\',\'responseCachedRays\',\'responseRegeneratedRays\',\'responseCacheReadSeconds\',\'responseNativeSeconds\',\'elapsedWorkerSeconds\')\n    return dict(contract=CONTRACT,workersReporting=len(profiles),lastUpdatedAt=max((v[\'updatedAt\'] for v in profiles),default=None),\n        scope=\'Completed chunk calls; cumulative worker seconds, not elapsed wall time. Response read/native timings are included within generationSeconds.\',\n        totals={name:sum(v.get(name,0) for v in profiles) for name in names})\n\nif __name__==\'__main__\':\n    import argparse\n    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument(\'--report\',type=Path,required=True,help=\'Saved run directory; summarize existing projection profiles without changing data\')\n    print(json.dumps(summarize(parser.parse_args().report),indent=2))\n'


# Reuse the existing per-run support report and packed-bit masks. A receipt is
# published last; absence, corruption or any identity change means recompute.
SUPPORT_RECEIPT='uncorrected-mc-support-complete.json'
SUPPORT_REPORT='uncorrected-mc-support.json'
SUPPORT_FOLDER='uncorrected-mc-support'
SUPPORT_CONTRACT='miphys-verified-support-results-v167'

def support_digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024**2),b''):h.update(part)
    return h.hexdigest()

def support_key(inputs):
    return hashlib.sha256(json.dumps(inputs,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def support_inputs(request,op,work_op,corrections,readout,audits,code=None):
    """Conservative identity for a full-volume uniform forward support check.

    Iterations, subset partition and scheduling do not participate. Frozen
    runtime bytes do: no implicit compatibility claim for different code.
    The ordinary readout/background verification still runs before this call.
    """
    parent=Path(request['acquisition']);code=Path(code) if code else Path(__file__).parent
    metadata={'request.json', 'detector-readout/blocks.json'}
    selected=request.get('corrections',{})
    if selected.get('scatter'):
        metadata.update(('scatter-report.json','scatter-v94/single/blocks.json','scatter-v94/double/blocks.json'))
    for effect,folder in (('randoms','randoms-v104'),('rateEffects','rate-effects-v105'),('tof','tof-v106')):
        if selected.get(effect) or (effect=='rateEffects' and (selected.get('randoms') or selected.get('scatter'))):
            metadata.update((folder+'/inventory.json',folder+'/bins.json'))
            metadata.update(str(p.relative_to(parent)) for p in (parent/folder).glob('*/blocks.json'))
    return dict(contract=SUPPORT_CONTRACT,acquisition=str(parent.resolve()),
        files={n:support_digest(parent/n) for n in sorted(metadata) if (parent/n).is_file()},
        readout=readout,corrections=corrections,selected=selected,audits=audits,
        selection=sensitivity_selection(op),shape=list(op.shape),response=op.response,
        coefficientScale=op.coefficient_scale,
        operator=support_digest(op.root/'manifest.json'),workOperator=support_digest(work_op.root/'manifest.json'),
        # Runtime lives in the run directory: exclude mutable progress/request
        # JSON and compiler products, whose presence changes while a job runs.
        runtime={p.name:support_digest(p) for p in sorted(code.iterdir())
                 if p.is_file() and (p.suffix in ('.py','.cpp','.cc') or
                     (p.suffix=='.json' and p.name.startswith('miphys_')))})

def _support_json(path):
    path=Path(path)
    if path.stat().st_size>64*1024**2:raise ValueError('Support receipt/report too large')
    return json.loads(path.read_text())

def _support_atomic(path,data):
    path=Path(path);temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    try:
        with temp.open('w') as stream:
            json.dump(data,stream,sort_keys=True,allow_nan=False)
            stream.flush();os.fsync(stream.fileno())
        temp.replace(path)
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:temp.unlink(missing_ok=True)

def _support_mask(path,expected):
    path=Path(path)
    if path.name not in expected or path.is_symlink():raise ValueError('Unexpected support mask')
    count=int(expected[path.name]);mask=np.load(path,allow_pickle=False)
    if not isinstance(mask,np.ndarray) or mask.dtype!=np.uint8 or mask.ndim!=1 or mask.size!=(count+7)//8:raise ValueError('Invalid support mask shape/type')
    if count%8 and int(mask[-1])&((1<<(8-count%8))-1):raise ValueError('Invalid support mask padding')
    excluded=int(np.count_nonzero(np.unpackbits(mask,count=count)))
    if not excluded:raise ValueError('Empty support exclusion mask')
    return dict(file=path.name,bytes=path.stat().st_size,sha256=support_digest(path),bins=count,excluded=excluded)

def _support_audit(audit,excluded):
    if not isinstance(audit,dict) or audit.get('contract')!='miphys-uncorrected-mc-support-v128' or audit.get('policy')!='exclude-structural-zeros':raise ValueError('Invalid support policy')
    if type(audit.get('positiveBinsExcluded')) is not int or audit['positiveBinsExcluded']!=excluded:raise ValueError('Support masks/report disagree')
    for name in ('measured','included','excluded','excludedFraction'):
        if not isinstance(audit.get(name),(int,float)) or not np.isfinite(audit[name]) or audit[name]<0:raise ValueError('Invalid support totals')
    if audit['excludedFraction']>1 or not np.isclose(audit['measured'],audit['included']+audit['excluded'],rtol=1e-10,atol=1e-12):raise ValueError('Inconsistent support totals')

def publish_support(root,inputs,expected):
    root=Path(root);folder=root/SUPPORT_FOLDER
    masks=[_support_mask(p,expected) for p in sorted(folder.iterdir())]
    audit=_support_json(root/SUPPORT_REPORT);_support_audit(audit,sum(m['excluded'] for m in masks))
    receipt=dict(contract=SUPPORT_CONTRACT,key=support_key(inputs),inputs=inputs,
                 reportSha256=support_digest(root/SUPPORT_REPORT),masks=masks)
    _support_atomic(root/SUPPORT_RECEIPT,receipt)
    return audit

def verify_support(root,key,expected):
    """Never accept legacy reports without a complete mask/checksum receipt."""
    root=Path(root)
    try:
        receipt=_support_json(root/SUPPORT_RECEIPT)
        if receipt['contract']!=SUPPORT_CONTRACT or receipt['key']!=key or support_key(receipt['inputs'])!=key:return None
        if support_digest(root/SUPPORT_REPORT)!=receipt['reportSha256']:return None
        masks=receipt['masks'];names=[m['file'] for m in masks]
        if len(names)!=len(set(names)) or set(names)!={p.name for p in (root/SUPPORT_FOLDER).iterdir()}:return None
        for record in masks:
            if record['file'] not in expected or _support_mask(root/SUPPORT_FOLDER/record['file'],expected)!=record:return None
        audit=_support_json(root/SUPPORT_REPORT);_support_audit(audit,sum(m['excluded'] for m in masks))
        return audit,receipt
    except (OSError,ValueError,KeyError,TypeError,OverflowError,EOFError):return None

def reuse_support(root,inputs,expected):
    """Own run first, then committed sibling runs; copy, verify, publish last.

    Call under the acquisition/key lock. No large request.json scans and no
    hard links into another run that could be removed or resumed independently.
    """
    import shutil
    root=Path(root);key=support_key(inputs)
    candidates=[root]+sorted((p for p in root.parent.iterdir() if p!=root and p.is_dir() and not p.is_symlink()),key=lambda p:p.name)
    for prior in candidates:
        checked=verify_support(prior,key,expected)
        if checked is None:continue
        audit,receipt=checked
        if prior==root:return audit,str(prior)
        staging=root/('.support-copy-'+uuid.uuid4().hex);staging.mkdir()
        try:
            (staging/SUPPORT_FOLDER).mkdir()
            for item in receipt['masks']:shutil.copyfile(prior/SUPPORT_FOLDER/item['file'],staging/SUPPORT_FOLDER/item['file'])
            shutil.copyfile(prior/SUPPORT_REPORT,staging/SUPPORT_REPORT)
            _support_atomic(staging/SUPPORT_RECEIPT,receipt)
            if verify_support(staging,key,expected) is None:continue
            (root/SUPPORT_RECEIPT).unlink(missing_ok=True)
            if (root/SUPPORT_FOLDER).exists():shutil.rmtree(root/SUPPORT_FOLDER)
            (staging/SUPPORT_FOLDER).replace(root/SUPPORT_FOLDER)
            (staging/SUPPORT_REPORT).replace(root/SUPPORT_REPORT)
            _support_atomic(root/SUPPORT_RECEIPT,receipt)
            return audit,str(prior)
        except (OSError,ValueError):continue
        finally:shutil.rmtree(staging,ignore_errors=True)
    return None
