#!/usr/bin/env python3
"""Compare physical native expectations with prepared Geant4 counts, without rescaling.

Run on a compute/interactive node with NumPy/SciPy available. Inputs are read-only.
The output is a diagnostic, not a certificate of matched transport physics.
"""
import argparse, hashlib, json, math, sqlite3, tempfile, zipfile
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io
from cached_mc_compare import detector_lookup, read_json_member
from miphys_count_statistics_v96 import validate as count_model, digest
import miphys_intrinsic_psf_v93 as psf

CONTRACT='miphys-absolute-detector-validation-v112'

def read(path):
    return json.loads(Path(path).read_text())

def child(root,name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Artifact path escapes its directory')
    return path

def add(db,keys,values,field):
    if field not in ('expected','observed'):raise ValueError('Invalid accumulator')
    db.executemany(f'INSERT INTO pairs (key,{field}) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET {field}={field}+excluded.{field}',((int(k),float(v)) for k,v in zip(keys,values)))

def reduce_pairs(db,centres,source_mm):
    n=len(centres);totals=dict(expected=0.,observed=0.,absoluteL1=0.,observedWithZeroExpectation=0.,sameDetectorObserved=0.,sameFaceObserved=0.)
    moments={k:np.zeros(5) for k in ('expected','observed')};edges=np.linspace(-40,40,161);profiles={k:np.zeros((2,160)) for k in moments};outside={k:np.zeros(2) for k in moments};rows=0
    cur=db.execute('SELECT key,expected,observed FROM pairs ORDER BY key')
    while True:
        batch=cur.fetchmany(65536)
        if not batch:break
        keys=np.asarray([r[0] for r in batch],dtype=np.int64);e=np.asarray([r[1] for r in batch]);o=np.asarray([r[2] for r in batch]);i,j=keys//n,keys%n;rows+=len(keys)
        if np.any(e<0) or np.any(o<0) or not np.isfinite(e).all() or not np.isfinite(o).all():raise ValueError('Invalid pair counts')
        totals['expected']+=float(e.sum());totals['observed']+=float(o.sum());totals['absoluteL1']+=float(np.abs(e-o).sum());totals['observedWithZeroExpectation']+=float(o[e==0].sum());totals['sameDetectorObserved']+=float(o[i==j].sum())
        a=centres[i];d=centres[j]-a;xy=np.sum(d[:,:2]**2,axis=1);ok=xy>1e-20
        t=np.divide(np.sum((np.asarray(source_mm)-a)[:,:2]*d[:,:2],axis=1),xy,out=np.zeros(len(xy)),where=ok)
        cross=d[:,0]*(source_mm[1]-a[:,1])-d[:,1]*(source_mm[0]-a[:,0]);radial=np.divide(cross,np.sqrt(xy),out=np.zeros(len(xy)),where=ok);axial=a[:,2]+t*d[:,2]-source_mm[2]
        for k,w in [('expected',e),('observed',o)]:
            v=w*ok;moments[k]+=np.array([v.sum(),np.dot(v,radial),np.dot(v,axial),np.dot(v,radial**2),np.dot(v,axial**2)])
            for axis,x in enumerate((radial,axial)):
                profiles[k][axis]+=np.histogram(x[ok],edges,weights=w[ok])[0];outside[k][axis]+=w[ok&((x<edges[0])|(x>edges[-1]))].sum()
    result={}
    for k,m in moments.items():
        result[k]={'countWithDefinedTransverseLOR':float(m[0]),'centroidMm':None,'sigmaMm':None}
        if m[0]>0:
            mean=m[1:3]/m[0];variance=np.maximum(0,m[3:5]/m[0]-mean**2);result[k].update(centroidMm=mean.tolist(),sigmaMm=np.sqrt(variance).tolist())
    totals.pop('sameFaceObserved')
    totals['observedExpectedRatio']=totals['observed']/totals['expected'] if totals['expected'] else None
    return {'pairSupportRows':rows,'counts':totals,'lorResiduals':result,'profiles':{'axes':['signed transverse distance','axial displacement at transverse closest approach'],'edgesMm':edges.tolist(),'expected':profiles['expected'].tolist(),'observed':profiles['observed'].tolist(),'outsideDisplayRange':{k:v.tolist() for k,v in outside.items()}},'sourceReferenceMm':list(source_mm)}

def compare(native,mc,prepared,out,source_mm=None,selection='true'):
    native=Path(native).resolve();mc=Path(mc).resolve();prepared=Path(prepared).resolve();out=Path(out).resolve()
    if arrays.exists(out):raise ValueError('Output already exists; use a new filename')
    if not (native/'complete').is_file():raise ValueError('Native acquisition is not finalized')
    request=read(native/'request.json');report=read(native/'count-statistics.json');model=request.get('countStatisticsModel');exposure=count_model(model)
    if request.get('kind')!='acquisition' or report.get('model')!=model:raise ValueError('Use an original physical-count acquisition')
    if request.get('tofModel'):raise ValueError('Use a non-TOF detector-validation acquisition')
    frozen=request.get('experiment',{});geometry=frozen.get('scanner',{}).get('geometry');cache=Path(request['cache']);expected=child(native,report['expectedDirectory'])
    if not report.get('readout') or not arrays.exists(expected/'blocks.json'):raise ValueError('Use saved physical detector-readout expectations (v111)')
    inventory=read(native/'count-statistics-v96/inventory.json');receipts={v['file']:v for v in inventory['files']}
    for path in [expected/'blocks.json',*[expected/x['file'] for x in psf.inventory(expected)['blocks']]]:
        relative=str(path.relative_to(native));receipt=receipts.get(relative)
        if not receipt or arrays.size(path)!=receipt['bytes'] or digest(path)!=receipt['sha256']:raise ValueError('Expected-count receipt changed: '+relative)
    with arrays.load(cache/'detectors.npz',allow_pickle=False) as det:centres=np.array(det['centers_mm']);ids=list(map(str,det['ids']))
    lookup,n=detector_lookup(cache/'detectors.npz',geometry);response=psf.Response(ids,centres,psf.inventory(expected)['model'])
    truth=arrays.load(native/'truth.npy',allow_pickle=False)
    cfg=read(cache/'manifest.json')['configuration'];shape=tuple(reversed(cfg['grid']))
    if truth.shape!=shape or not np.isfinite(truth).all() or np.any(truth<0) or truth.sum()<=0:raise ValueError('Invalid native source raster')
    native_activity=float(truth.sum())*math.prod(cfg['fovMm'])/math.prod(cfg['grid'])
    if not math.isclose(native_activity,model['source']['rasterActivityBq'],rel_tol=2e-6,abs_tol=1e-5):raise ValueError('Native source activity changed')
    if source_mm is None:
        source_mm=[]
        for axis in range(3):
            coordinates=cfg.get('centerMm',[0,0,0])[axis]-cfg['fovMm'][axis]/2+(np.arange(cfg['grid'][axis])+.5)*cfg['fovMm'][axis]/cfg['grid'][axis]
            marginal=truth.sum(axis=tuple(i for i in range(3) if i!=2-axis));source_mm.append(float(np.dot(coordinates,marginal)/truth.sum()))
    if len(source_mm)!=3 or not all(math.isfinite(x) for x in source_mm):raise ValueError('Invalid source reference')
    manifest=read(prepared/'manifest.json');mc_hash=digest(mc)
    if manifest.get('contract')!='miphys-prepared-coincidences-v1' or manifest.get('sourceSha256')!=mc_hash:raise ValueError('Prepared source checksum mismatch')
    with zipfile.ZipFile(mc) as z:
        experiment=read_json_member(z,'experiment.miphys.json');export=read_json_member(z,'manifest/export-manifest.json');summary=read_json_member(z,'output/run_summary.json');import_summary=read_json_member(z,'output/import_summary.json')
    if experiment.get('scanner',{}).get('geometry')!=geometry:raise ValueError('Scanner geometry differs; exact pair mapping is required')
    if manifest.get('experimentFingerprint')!=export.get('experimentFingerprint') or summary.get('experiment_fingerprint')!=export.get('experimentFingerprint'):raise ValueError('MC provenance mismatch')
    mc_decays=summary.get('events_requested')
    if type(mc_decays) is not int or mc_decays<1 or import_summary.get('eventsRequested')!=mc_decays:raise ValueError('MC source history accounting mismatch')
    if selection not in ('true','prompts'):raise ValueError('Choose true or prompts')
    accounting={'events':0,'selected':0,'excludedByClassification':0,'sameFaceSelected':0};classes={};seen=set()
    with tempfile.TemporaryDirectory(prefix='miphys-absolute-',dir=out.parent) as tmp:
        db=sqlite3.connect(str(Path(tmp)/'pairs.sqlite'));db.execute('CREATE TABLE pairs (key INTEGER PRIMARY KEY,expected REAL NOT NULL DEFAULT 0,observed REAL NOT NULL DEFAULT 0)')
        for a,b,values in psf.iter_blocks(expected,verify=True):
            if a>=len(response.groups) or b>=len(response.groups) or values.shape!=(len(response.groups[a]),len(response.groups[b])):raise ValueError('Readout inventory differs from detector geometry')
            for first in range(0,values.size,65536):
                v=np.asarray(values).reshape(-1)[first:first+65536];flat=np.arange(first,first+len(v));i=response.groups[a][flat//values.shape[1]];j=response.groups[b][flat%values.shape[1]];ok=v>0;add(db,np.minimum(i,j)[ok]*n+np.maximum(i,j)[ok],v[ok],'expected')
            db.commit()
        for part in manifest['parts']:
            name=part['file']
            if Path(name).name!=name or name in seen:raise ValueError('Invalid/duplicate prepared part')
            seen.add(name);path=prepared/name;h=hashlib.sha256();size=0;events=0;batch=[]
            with path.open('rb') as stream:
                for line in stream:
                    h.update(line);size+=len(line)
                    if not line.strip():continue
                    row=json.loads(line);events+=1;classification=str(row.get('classification','unknown'));classes[classification]=classes.get(classification,0)+1
                    if selection=='true' and classification=='unknown':raise ValueError('Unknown MC truth classification; cannot make a true-only comparison')
                    if selection=='true' and classification!='true':accounting['excludedByClassification']+=1;continue
                    pair=[]
                    for field in ('single_1','single_2'):
                        key=str(row.get(field,{}).get('detector_element_id'))
                        if key not in lookup:raise ValueError('Unknown detector ID; no position guessing permitted: '+key)
                        pair.append(lookup[key])
                    i,j=sorted(pair);batch.append(i*n+j);accounting['selected']+=1;accounting['sameFaceSelected']+=int(response.group[i]==response.group[j])
                    if len(batch)>=65536:keys,counts=np.unique(batch,return_counts=True);add(db,keys,counts,'observed');batch=[]
            if batch:keys,counts=np.unique(batch,return_counts=True);add(db,keys,counts,'observed')
            if h.hexdigest()!=part['sha256'] or size!=part['byteLength'] or events!=part['coincidences']:raise ValueError('Prepared part checksum/count mismatch')
            accounting['events']+=events;db.commit()
        if accounting['events']!=manifest['coincidences']:raise ValueError('Prepared total mismatch')
        metrics=reduce_pairs(db,centres,source_mm);db.close()
    if not math.isclose(metrics['counts']['expected'],report['expectedCounts'],rel_tol=1e-9,abs_tol=1e-7) or metrics['counts']['observed']!=accounting['selected']:raise ValueError('Absolute count accounting failed')
    native_decays=native_activity*exposure/model['nuclearData']['positronYield']
    checks={'scannerGeometry':'matched','sourceDefinition':'matched' if experiment.get('source')==frozen.get('source') else 'different','sourceDecays':'matched within one event' if abs(native_decays-mc_decays)<=1 else 'different','sourceRasterVsMCSampler':'requires review: the same source definition can rasterize differently','readout':'requires review of frozen native response and MC digitizer','nominalPairAcceptance':'requires review: native admission precedes migration; observed MC pairs are retained without post-migration cuts','physics':'requires review of requested toggles and actual transport implementation'}
    detector=request.get('empiricalDetectorModel') or {};payload=json.loads(detector.get('payload','{}'));detector_summary={k:payload.get(k) for k in ('mode','axes','readout','windowKeV','resolutionPercent','transport','referenceSurface','pairAcceptance')};detector_summary['sha256']=detector.get('sha256')
    result={'contract':CONTRACT,'complete':True,'status':'diagnosticOnly','normalization':{'expectedScale':1,'observedScale':1,'totalMatching':False},'selection':selection,'matchingChecks':checks,'exposure':{'nativeExpectedSourceDecays':native_decays,'mcSourceDecays':mc_decays,'nativeExpectedAnnihilations':native_activity*exposure},'accounting':accounting,'classes':classes,**metrics,'provenance':{'nativeRequestSha256':digest(native/'request.json'),'nativeCountInventorySha256':digest(native/'count-statistics-v96/inventory.json'),'nativeTruthSha256':digest(native/'truth.npy'),'detectorInventorySha256':digest(cache/'detectors.npz'),'mcSourceSha256':mc_hash,'preparedManifestSha256':digest(prepared/'manifest.json')},'settings':{'nativeDetector':detector_summary,'nativePhysics':request.get('acquisitionPhysics'),'nativeAcceptance':cfg,'mcDigitizer':import_summary.get('digitizer'),'mcSorter':manifest.get('sorterConfig'),'mcPhysics':export.get('physics'),'mcSource':experiment.get('source')},'interpretation':'Raw detected-count totals and exact detector-pair support are retained; no exposure, acquisition, slice or image total matching. Different exposures are reported, never corrected by scaling. LOR residual centroids and standard deviations are projection diagnostics, not reconstructed-image spatial resolution. Source/readout/acceptance/physics differences require review before drawing validation conclusions. Finite response-table uncertainty is not propagated; no statistical equivalence claim.'}
    raw=json.dumps(result,separators=(',',':'),allow_nan=False)+'\n'
    with out.open('x') as stream:stream.write(raw)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',required=True);p.add_argument('--mc',required=True);p.add_argument('--prepared',required=True);p.add_argument('--out',required=True);p.add_argument('--source-mm',type=float,nargs=3);p.add_argument('--selection',choices=['true','prompts'],default='true');a=p.parse_args()
    result=compare(a.native,a.mc,a.prepared,a.out,a.source_mm,a.selection)
    print(json.dumps({'file':a.out,'counts':result['counts'],'matchingChecks':result['matchingChecks']}))
if __name__=='__main__':main()
