"""Physical annihilation counts. Apply once, AFTER the full detector response.

The reconstructor uses y/k with the existing rate-domain H and scatter s.
This gives exactly the same MLEM/OSEM update as counts y, operator kH,
background ks and sensitivity k H.T 1. No measured-total normalization.
"""
import copy, hashlib, json, math
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io

CONTRACT='miphys-physical-counts-v96'
BATCH=65536
CATALOG=Path(__file__).with_name('miphys_count_isotopes_v96.json')

def digest(path):
    return arrays.digest(path)

def atomic(path,data):
    if progress_io.publish(path,data):return
    arrays.commit()
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False));arrays.replace(tmp,path)

def validate(d):
    if not isinstance(d,dict) or d.get('contract')!=CONTRACT:raise ValueError('Invalid physical count model')
    s=d['settings'];t=s['durationSeconds'];seed=s['seed']
    if type(t) not in (int,float) or not math.isfinite(t) or not 0<t<=31557600 or type(s['poisson']) is not bool or type(seed) is not int or not 0<=seed<=4294967295:raise ValueError('Invalid count settings')
    n=json.loads(CATALOG.read_text())['isotopes'].get(d['isotope'])
    if not n or n!=d['nuclearData'] or digest(CATALOG)!=d['catalogSha256']:raise ValueError('Frozen isotope catalog mismatch')
    k=n['positronYield']*(-math.expm1(-math.log(2)*t/n['halfLifeSeconds']))/(math.log(2)/n['halfLifeSeconds'])
    if not math.isfinite(k) or k<=0:raise ValueError('Acquisition duration is too small for count calibration')
    if not math.isclose(k,d['exposureSeconds'],rel_tol=2e-14,abs_tol=0):raise ValueError('Exposure calibration mismatch')
    q=d['source']
    if q.get('contract')!='miphys-count-source-v96' or q.get('inputUnits')!='Bq/mm3' or q.get('referenceTime')!='scan-start':raise ValueError('Invalid physical source units')
    return k

def rng(seed,identity):
    # Stable per-file streams; independent of process count and task schedule.
    key=int.from_bytes(hashlib.sha256(('miphys-v96|%d|%s'%(seed,identity)).encode()).digest()[:16],'little')
    return np.random.Generator(np.random.Philox(key=key))

def receipt(root,path):
    return dict(file=str(path.relative_to(root)),bytes=arrays.size(path),sha256=digest(path))

@progress_io.stage('Physical counts')
@arrays.transaction
def apply(root,s,op,progress=lambda p:None):
    root=Path(root);d=s.get('countStatisticsModel')
    if not d:
        if s.get('acquisitionPhysics',{}).get('countStatistics'):raise ValueError('Physical count model missing')
        return
    k=validate(d)
    if s.get('response')!='geometric-density-v1':raise ValueError('Counts require a geometric probability projector')
    truth=arrays.load(root/'truth.npy',mmap_mode='r');cfg=op.manifest['configuration']
    activity=float(truth.sum(dtype=np.float64))*math.prod(cfg['fovMm'])/math.prod(cfg['grid'])
    if not math.isclose(activity,d['source']['rasterActivityBq'],rel_tol=2e-6,abs_tol=1e-5):raise ValueError('Physical source activity mismatch')
    (root/'count-statistics.json').unlink(missing_ok=True)
    readout=arrays.exists(root/'detector-readout'/'blocks.json')
    folder=root/('detector-readout' if readout else 'projection')
    meta=json.loads((folder/'blocks.json').read_text()) if readout else None
    items=meta['blocks'] if readout else [dict(file='%06d.npy'%j) for j in range(len(op.chunks))]
    destination=root/'count-statistics-v96';expected=destination/'expected';measured=destination/('measured' if d['settings']['poisson'] else 'expected')
    expected.mkdir(parents=True,exist_ok=True);measured.mkdir(parents=True,exist_ok=True)
    total=0.;sampled=0 if d['settings']['poisson'] else 0.;rate_total=0.;files=[]
    outputs={str(expected):copy.deepcopy(meta),str(measured):copy.deepcopy(meta)} if readout else {}
    for j,item in enumerate(items):
        name=item['file']
        if Path(name).name!=name:raise ValueError('Invalid count file identity')
        path=folder/name;x=arrays.load(path,mmap_mode='r',allow_pickle=False)
        if readout and (arrays.size(path)!=item['bytes'] or digest(path)!=item['sha256']):raise ValueError('Readout checksum mismatch before counts')
        if not readout and x.shape!=(int(op.chunks[j]['pairs']),):raise ValueError('Projection shape mismatch')
        epath=expected/name;etmp=epath.with_name(name+'.tmp');e=np.empty(x.shape,dtype='<f8')
        mpath=measured/name;mtmp=mpath.with_name(name+'.tmp')
        y=np.empty(x.shape,dtype='<i8') if d['settings']['poisson'] else e
        rtmp=path.with_name(name+'.count-tmp');r=np.empty(x.shape,dtype='<f8') if d['settings']['poisson'] else None
        generator=rng(d['settings']['seed'],('faces:'+str(item['faces'])) if readout else 'chunk:'+name)
        for start in range(0,x.size,BATCH):
            stop=min(x.size,start+BATCH);v=np.asarray(x).reshape(-1)[start:stop];mean=v*k
            if not np.isfinite(mean).all() or np.any(mean<0) or np.any(mean>1e15):raise ValueError('Count means must be finite, nonnegative and <=1e15 per bin')
            total+=float(mean.sum());rate_total+=float(v.sum())
            if total>1e18:raise ValueError('Expected dataset exceeds 1e18 counts')
            e.reshape(-1)[start:stop]=mean
            if r is not None:
                sample=generator.poisson(mean);y.reshape(-1)[start:stop]=sample;r.reshape(-1)[start:stop]=sample/k;sampled+=int(sample.sum(dtype=np.int64))
            else:sampled+=float(mean.sum())
            progress(dict(stage='Physical counts · Poisson sampling' if r is not None else 'Physical counts · expected values',chunksDone=j,chunksTotal=len(items),binsDone=stop,binsTotal=x.size))
        arrays.save(epath,e)
        if r is not None:
            arrays.save(mpath,y);arrays.save(path,r)
        del e,y,r,x
        files.extend([receipt(root,epath),receipt(root,path)])
        if mpath!=epath:files.append(receipt(root,mpath))
        if readout:
            for outpath,outmeta in outputs.items():
                target=Path(outpath)/name;outmeta['blocks'][j].update(bytes=arrays.size(target),sha256=digest(target))
            item.update(bytes=arrays.size(path),sha256=digest(path))
    if readout:
        meta.update(inputSum=sampled/k,outputSum=sampled/k,units='measured counts / exposureSeconds')
        atomic(folder/'blocks.json',meta);files.append(receipt(root,folder/'blocks.json'))
        for outpath,outmeta in outputs.items():
            n=total if outpath==str(expected) else sampled
            outmeta.update(inputSum=n,outputSum=n,units='coincidence counts');atomic(Path(outpath)/'blocks.json',outmeta);files.append(receipt(root,Path(outpath)/'blocks.json'))
    description=json.loads((root/'projection'/'projection.json').read_text())
    units='detected coincidence counts' if d['settings']['poisson'] else 'expected coincidences'
    description.update(units='measured counts / exposureSeconds',displayUnits=units,countStatisticsModel=d)
    atomic(root/'projection'/'projection.json',description)
    report=dict(contract=CONTRACT,model=d,expectedCounts=total,measuredCounts=sampled,rateSum=rate_total,readout=readout,expectedDirectory=str(expected.relative_to(root)),measuredDirectory=str(measured.relative_to(root)),displayUnits=units,rng=dict(bitGenerator='Philox',numpyVersion=np.__version__,batchSize=BATCH,stream='sha256(seed, immutable face pair or projector chunk); first 128 bits little endian'),normalization='y / exposureSeconds; no normalization to sampled total',scope='annihilation coincidences; no randoms, dead time, pile-up or prompt-gamma transport')
    sc=None
    if arrays.exists(root/'scatter-report.json'):
        sc=json.loads((root/'scatter-report.json').read_text());report['expectedComponents']={key:sc[key]*k for key in ('primarySum','singleSum','doubleSum') if key in sc}
    if s.get('randomsModel'):
        rs=json.loads((root/'randoms-report.json').read_text())
        report['expectedComponents']={'primarySum':rs['primaryExpectedCounts'],'randomsSum':rs['randomExpectedCounts']}
        report['scope']='annihilation primary plus uncollided-singles randoms; no dead time, pileup or prompt-gamma transport'
    if s.get('rateEffectsModel'):
        report['rateEffects']=json.loads((root/'rate-effects-report.json').read_text())
        report['scope']='annihilation prompts with grouped Poisson-load dead time and isolated-pulse pileup rejection; optional uncollided randoms; no energy-summing pileup'
    if sc and sc.get('contract')=='miphys-coupled-scatter-histories-v123':
        from miphys_scatter_histories_v123 import Background
        sc=Background(root,meta['model'])
        accidental=rs['randomExpectedCounts'] if s.get('randomsModel') else 0.
        correlated=total-accidental
        single=sc.audit['singleSum']*k;double=sc.audit['doubleSum']*k
        if s.get('rateEffectsModel'):
            from miphys_rate_effects_v105 import load as load_rate
            survive,_,_=load_rate(root,meta['model'])
            single=double=0.
            for a,b in sc.paths:
                factor=survive(a,b)*k
                single+=float(np.sum(factor*sc.plane(a,b,order=1)))
                double+=float(np.sum(factor*sc.plane(a,b,order=2)))
        report['expectedComponents']=dict(primarySum=correlated-single-double,singleSum=single,doubleSum=double,randomsSum=accidental)
        report['scope']='primary and scattered coincidences with configured singles, randoms and electronics losses'
        if s.get('randomsModel'):
            rs.update(correlatedExpectedCounts=correlated,primaryExpectedCounts=correlated-single-double,
                      scatteredExpectedCounts=single+double)
            atomic(root/'randoms-report.json',rs)
        if s.get('rateEffectsModel'):
            rate_audit=report['rateEffects']
            rate_audit['primaryAfter']=correlated-single-double
            rate_audit['scatterAfter']=single+double
            rate_audit['scatterBefore']=(sc.audit['singleSum']+sc.audit['doubleSum'])*k
            rate_audit['primaryBefore']=rate_audit['correlatedBefore']-rate_audit['scatterBefore']
            rs['primaryBeforeRateCounts']=rate_audit['primaryBefore']
            atomic(root/'randoms-report.json',rs)
            atomic(root/'rate-effects-report.json',rate_audit)
    atomic(destination/'inventory.json',dict(files=files))
    report['inventory']=receipt(root,destination/'inventory.json')
    # This manifest commits the complete expectation, samples and rate inputs.
    atomic(root/'count-statistics.json',report)
    return report

def verify_reconstruction(root,s):
    if s.get('kind')!='reconstruction':return
    parent=Path(s['acquisition']);request=json.loads((parent/'request.json').read_text());d=request.get('countStatisticsModel')
    if request.get('mcAbsolute')=='miphys-mc-absolute-v346':
        if not request.get('mcNativeCountModelOnly') or s.get('countStatisticsModel'):raise ValueError('MC reference count model cannot calibrate MC data')
        return # Independent MC receipt is verified separately in run_cached_web.
    if not d:
        if s.get('countStatisticsModel'):raise ValueError('Unexpected count calibration')
        return
    if not arrays.exists(parent/'complete'):raise ValueError('Physical count acquisition is incomplete')
    validate(d)
    if s.get('countStatisticsModel')!=d:raise ValueError('Acquisition/reconstruction count calibration mismatch')
    report=json.loads((parent/'count-statistics.json').read_text())
    if report.get('model')!=d or report.get('contract')!=CONTRACT:raise ValueError('Count receipt model mismatch')
    inventory=report['inventory'];ip=parent/inventory['file']
    if inventory['file']!='count-statistics-v96/inventory.json' or digest(ip)!=inventory['sha256']:raise ValueError('Count inventory checksum mismatch')
    for f in json.loads(ip.read_text())['files']:
        path=(parent/f['file']).resolve()
        if not path.is_relative_to(parent.resolve()) or arrays.size(path)!=f['bytes'] or digest(path)!=f['sha256']:raise ValueError('Count dataset checksum mismatch')
    atomic(Path(root)/'count-statistics.json',dict(contract=CONTRACT,model=d,acquisition=str(parent),expectedCounts=report['expectedCounts'],measuredCounts=report['measuredCounts'],normalization=report['normalization']))
