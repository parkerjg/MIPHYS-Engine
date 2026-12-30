"""Explicit scanner and frozen-object intrinsic sensitivity preparation."""
import json,subprocess,sys,time
from pathlib import Path

def validate(s):
    if s.get('kind')!='reconstruction' or not s.get('sensitivityPreparationV274'):
        raise ValueError('Invalid sensitivity preparation request')
    corrections=s.get('corrections',{})
    if corrections.get('empiricalDetector') is not True or set(corrections)-{'empiricalDetector','attenuation'} or any(type(v) is not bool for v in corrections.values()):
        raise ValueError('Explicit preparation supports matched MC sensitivity with optional frozen attenuation')
    if corrections.get('attenuation'):
        source=json.loads((Path(s['acquisition'])/'request.json').read_text())
        if source.get('acquisitionPhysics',{}).get('attenuation') is not True:raise ValueError('Missing frozen attenuation context')
    if type(s.get('subsets')) is not int or not 1<=s['subsets']<=16:raise ValueError('Choose 1–16 sensitivity subsets')

def main(root,s):
    validate(s)
    import run_cached_web as native
    from miphys_directional_cpu_v257 import prepare,attach
    from miphys_intrinsic_pipeline_v93 import reconstruct
    from miphys_prepared_cache_v274 import resources
    root=Path(root);(root/'complete').unlink(missing_ok=True)
    native.init(root);op=native.OP
    prepare(root,s,op);attach(op,root)
    plan=resources(s,op);native.atomic(root/'execution-resources.json',plan)
    reconstruct(root,s,op,plan['workersPerNode'])
    (root/'complete').write_text('complete\n')

def launch(root,s):
    root=Path(root).resolve();folder=root/'sensitivity-preparation';folder.mkdir(exist_ok=True)
    parent=folder/'scanner-source';parent.mkdir(exist_ok=True)
    source={k:v for k,v in s.items() if k not in ('cpuRecipePreparationV272','prepareSensitivity','prepareTofKernels')}
    source['kind']='acquisition';source['acquisitionPhysics']={'empiricalDetector':True,'attenuation':bool(s.get('sensitivityCorrectionsV275',{}).get('attenuation'))}
    source.pop('tofModel',None)
    (parent/'request.json').write_text(json.dumps(source))
    request={k:s[k] for k in ('cache','selection','response','workers','nodes','memoryGbPerNode','cpuProjectorVersion','cpuRecipeCacheGiB','empiricalDetectorModel','scratchRoot') if k in s}
    request.update(kind='reconstruction',acquisition=str(parent),sensitivityPreparationV274=True,
        subsets=s['sensitivitySubsets'],iterations=1,corrections=s.get('sensitivityCorrectionsV275',{'empiricalDetector':True}))
    (folder/'request.json').write_text(json.dumps(request))
    import run_cached_web as native
    with subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('run_cached_web.py').resolve())],cwd=folder) as child:
        while child.poll() is None:
            progress=folder/'progress.json'
            if progress.exists():native.atomic(root/'progress.json',json.loads(progress.read_text()))
            time.sleep(1)
        if child.returncode:raise RuntimeError('Sensitivity preparation failed; completed subset maps are retained. See the preparation log.')
    if not (folder/'complete').exists():raise RuntimeError('Sensitivity preparation did not publish completion')
