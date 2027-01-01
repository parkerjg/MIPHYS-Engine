"""Read the selected scanner, acquisition and contiguous rank spans at setup."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from frozen import input_state
from forward import read_tables

from ram_scanner import read
def readjson(path):return json.loads(read(path))
def state(request,plan,acquiring=False,wire=None,metadata_only=False):
    request=Path(request).resolve()
    r=readjson(request/'request.json')
    st=input_state(argparse.Namespace(acquisition=r['acquisition'],reconstruction=request,geometry_only=False),request=r,acquiring=acquiring)
    if (str(st['base']),str(st['compact']) if st['compact'] else None,st['d']['geometryManifestSha256'],st['d'].get('responseManifestSha256'))!=(
        plan['geometry'],plan['compact'],plan['geometryManifestSha256'],plan['responseManifestSha256']):
        raise ValueError('Frozen plan differs from acquisition/reconstruction identity')
    st['direct']=plan.get('detectorOperator')=='geometric'
    if st['direct'] != (st['cm'] is None):
        raise ValueError('Plan and acquisition use different detector operators')
    if st['direct']:
        from geometric_detector import models, dimensions
        selected=models(st['q'])
        if dimensions(st['q'])!=plan['dimensions'] or selected!=plan['detectorModels']:
            raise ValueError('Plan and acquisition detector configuration differ')
        for effect in ('energyEfficiency','detectorPsf'):
            if r.get('corrections',{}).get(effect) and effect not in selected:
                raise ValueError('Unavailable acquisition correction: '+effect)
        crystal = st['q'].get('crystalModel') and (acquiring or r['corrections'].get('crystalNormalization'))
        # The metadata pass needs only operator identities and attenuation paths.
        energy = 'energyEfficiency' in selected and (acquiring or r['corrections'].get('energyEfficiency'))
        if not metadata_only and (crystal or energy):
            from detector_support import shared_weights
            st['energyWeights'] = shared_weights(wire, st, r, acquiring, bool(crystal))
    timed=bool(st['q']['acquisitionPhysics'].get('tof'))
    if timed or r.get('tofModel') or r.get('corrections',{}).get('tof'):
        from tof import validate_model
        validate_model(st,plan)
        st['timed']=acquiring or bool(r.get('corrections',{}).get('tof'))
    if r.get('countStatisticsModel') != st['q'].get('countStatisticsModel'):
        raise ValueError('Acquisition and reconstruction count models differ')
    has_range = bool(st['q'].get('acquisitionPhysics', {}).get('positronRange'))
    if has_range != bool(st['q'].get('positronRangeModel')):
        raise ValueError('Acquisition range setting differs from its frozen model')
    effects=r.get('corrections',{})
    if effects.get('positronRange') and not has_range:
        raise ValueError('Range correction requires a range-enabled acquisition')
    angular = st['q'].get('nonCollinearityModel')
    if bool(angular) != bool(st['q'].get('acquisitionPhysics', {}).get('nonCollinearity')):
        raise ValueError('Acquisition angular flag and model differ')
    if angular and st['q'].get('savedAngularVersion')==313:
        from angular_rows import configure
        configure(st,plan,acquiring)
    elif angular:
        from miphys_gaussian_noncollinearity_v82 import descriptor
        if descriptor(st['q']) is None:
            raise ValueError('This execution path requires saved material Gaussian non-collinearity')
    elif effects.get('nonCollinearity'):
        raise ValueError('Non-collinearity correction requires an angular acquisition')
    crystal = st['q'].get('crystalModel')
    if bool(crystal) != bool(st['q']['acquisitionPhysics'].get('crystalVariation')):
        raise ValueError('Crystal variation switch differs from its frozen model')
    if effects.get('crystalNormalization') and not crystal:
        raise ValueError('Measured normalization requires a crystal-variation acquisition')
    scatter=bool(st['q']['acquisitionPhysics'].get('scatter'))
    if scatter:
        m=st['q'].get('scatterModel',{})
        if (st['q'].get('matchedScatterVersion')!=1 or r.get('matchedScatterVersion')!=1 or
                not st['q']['acquisitionPhysics'].get('attenuation') or (not st['direct'] and m.get('settings',{}).get('mcEnergyApproximation')!=1)
                or m.get('contract')!='miphys-object-sss-dss-v94'):
            raise ValueError('Select an acquisition with saved matched object scatter')
    elif effects.get('scatter') or r.get('matchedScatterVersion'):
        raise ValueError('Scatter correction requires a scatter-enabled acquisition')
    randoms = bool(st['q']['acquisitionPhysics'].get('randoms'))
    if randoms and (st['q'].get('matchedRandomsVersion')!=1 or r.get('matchedRandomsVersion')!=1
                    or not st['q'].get('countStatisticsModel') or r.get('randomsModel')!=st['q'].get('randomsModel')):
        raise ValueError('Use a physical-count acquisition with a saved matched randoms background')
    if st['q'].get('crystalCalibration'):
        raise ValueError('Select the imaging acquisition in Reqon')
    rates=bool(st['q']['acquisitionPhysics'].get('rateEffects'))
    if rates and (st['q'].get('matchedRateVersion')!=1 or r.get('matchedRateVersion')!=1
            or not st['q'].get('countStatisticsModel') or not st['q'].get('randomsModel')
            or st['q'].get('rateEffectsModel',{}).get('contract')!='miphys-grouped-rate-loss-v105'
            or r.get('rateEffectsModel')!=st['q']['rateEffectsModel']):
        raise ValueError('Select a physical-count acquisition with frozen matched electronics losses')
    if not rates and (r.get('matchedRateVersion') or effects.get('rateEffects')):
        raise ValueError('Rate correction requires acquisition dead time and pileup')
    if not randoms and ((st['q'].get('randomsModel') and not rates) or effects.get('randoms') or r.get('matchedRandomsVersion')):
        raise ValueError('Random correction requires a randoms-enabled acquisition')
    unknown=[k for k,v in effects.items() if v and k not in ('empiricalDetector','attenuation','countStatistics','positronRange','nonCollinearity','crystalNormalization','randoms','rateEffects','scatter','tof')]
    if st['direct']:unknown=[k for k in unknown if k not in ('detectorPsf','energyEfficiency')]
    if unknown:raise ValueError('Selected correction requires additional operator support: '+', '.join(unknown))
    # A comparison changes only the reconstruction operator. Acquisition and
    # identity verification always use the original directional measurement.
    comparison = r.get('reportUnsupportedMcBins') is True
    if comparison and (st['direct'] or effects.get('empiricalDetector')):
        raise ValueError('An uncorrected comparison requires directional measurements and #12 correction off')
    st['directionalComparison'] = comparison and not acquiring
    if r.get('kind')!='reconstruction' or (bool(effects.get('empiricalDetector')) or comparison) != (not st['direct']) or st['m']['pairs']!=plan['incidentPairs']:
        raise ValueError('Selected detector response or LOR count differs from the frozen acquisition')
    if r.get('response')!='geometric-density-v1':raise ValueError('Expected geometric-density-v1')
    sys.path.append(str(request))
    return st

def owned(plan,rank,size):
    n=plan['incidentPairs']
    return n*rank//size,n*(rank+1)//size,segments_for_range(plan,n*rank//size,n*(rank+1)//size)

def segments_for_range(plan,lo,hi):
    segments=[]
    for p in plan['parts']:
        start=p['lo']
        for s in p['segments']:
            stop=start+s['rows'];a=max(lo,start);b=min(hi,stop)
            if a<b:segments.append((s,s['offset']+a-start,b-a,a-lo))
            start=stop
        if start!=p['hi']:raise ValueError('Invalid plan intervals')
    if sum(x[2] for x in segments)!=hi-lo:raise ValueError('Incomplete rank ownership')
    return segments

VECTOR_IO = dict(calls=0, bytes=0)

def vector(path,dtype,count,offset):
    from ram_scanner import vectors
    if str(path) in vectors:
        a=vectors[str(path)].reshape(-1)[offset:offset+count]
        if a.dtype!=np.dtype(dtype) or a.size!=count:raise ValueError('Invalid MPI vector range')
        return a
    with open(path,'rb') as f:
        f.seek(int(offset)*np.dtype(dtype).itemsize);a=np.fromfile(f,dtype,count=int(count))
    if a.size!=count:raise IOError('Short read: '+str(path))
    VECTOR_IO['calls']+=1
    VECTOR_IO['bytes']+=a.nbytes
    return a

def pair_data(segments,count):
    pairs=np.empty((count,2),'<u4')
    for s,start,n,off in segments:
        p=vector(s['path'],'<u4',2*n,2*start).reshape(n,2)
        if start==s['offset'] and n==s['rows'] and hashlib.sha256(p).hexdigest()!=s['sha256']:raise ValueError('Owned pair checksum mismatch')
        pairs[off:off+n]=p
    return pairs

def load_geometry(st,segments,op,load_attenuation=True,scalar_only=False):
    plane=st['shape'][1]*st['shape'][2];native_nz=st['m']['configuration']['grid'][2]
    tasks={}
    if load_attenuation and st['attenuation']:
        ar,am,table=st['attenuation']
        for i,t in enumerate(table):tasks.setdefault(t['chunk'],[]).append((i,t))
    entries=0;raw_bytes=0
    next_progress=time.monotonic()+60
    for s,start,count,offset in segments:
        ci=s['chunk'];c=st['m']['chunks'][ci];folder=st['base']/c['folder']
        if str(folder/'pairs.bin')!=s['path']:raise ValueError('Plan chunk disagrees with geometry')
        if load_attenuation and st['attenuation']:
            target=op.att[offset:offset+count];target.fill(np.nan)
            for i,task in tasks.get(ci,[]):
                a=task['begin'];b=a+task['count'];l=max(start,a);h=min(start+count,b)
                if l>=h:continue
                name='factors/%06d.f64'%i
                values=vector(ar/name,'<f8',h-l,l-a)
                if l==a and h==b and hashlib.sha256(values).hexdigest()!=am['files'][name]['sha256']:
                    raise ValueError('Attenuation checksum mismatch')
                if np.isfinite(target[l-start:h-start]).any():raise ValueError('Overlapping attenuation')
                target[l-start:h-start]=values
            if not np.isfinite(target).all() or np.any((target<0)|(target>1)):raise ValueError('Missing or invalid attenuation')
        if scalar_only:continue
        ptr=vector(folder/'indptr.bin','<u8',count+1,start)
        if np.any(ptr[1:]<ptr[:-1]) or ptr[-1]>c['entries']:raise ValueError('Bad CSR offsets')
        # Whole chunk digests use bytes already loaded for projection.
        check_payload = start==0 and count==c['pairs']
        if check_payload:
            digests=[hashlib.sha256(),hashlib.sha256()]
            if hashlib.sha256(ptr).hexdigest()!=c['files']['indptr.bin']['sha256']:
                raise ValueError('CSR offsets checksum mismatch')
        a=0
        while a<count:
            b=max(a+1,min(count,int(np.searchsorted(ptr,int(ptr[a])+4_000_000,side='right')-1)))
            p=ptr[a:b+1]-ptr[a];e=int(p[-1]);idx=int(ptr[a])
            v=vector(folder/'voxel.bin','<u4',e,idx);w=vector(folder/'geometric_probability.bin','<f8',e,idx)
            if check_payload:
                digests[0].update(v);digests[1].update(w)
            if np.any(v>=plane*native_nz) or not np.isfinite(w).all() or np.any((w<0)|(w>1)):raise ValueError('Invalid scanner coefficients')
            native_v=v
            keep=None
            if st['start'] or st['factor']!=1 or st['shape'][0]!=native_nz:
                z=v//plane;keep=(z>=st['start'])&(z<st['start']+st['shape'][0]*st['factor'])
                prefix=np.empty(e+1,'<u8');prefix[0]=0;np.cumsum(keep,dtype='u8',out=prefix[1:])
                p=prefix[p];v=((z[keep]-st['start'])//st['factor']*plane+v[keep]%plane).astype('<u4');w=w[keep]
            if getattr(op,'timing',None) is not None:
                native=native_v if keep is None else native_v[keep]
                packet=op.timing.packet(ci,start+a,op.pairs[offset+a:offset+b])
                op.time_slabs.append((offset+a,packet,native))
            w*=st['scale'];op.geometry_add(offset+a,p,v,w)
            entries+=len(w);raw_bytes+=12*e;a=b
        if time.monotonic()>=next_progress:
            print('Rank {} geometry read through chunk {}, {:.2f} GiB in this group'.format(
                os.environ.get('SLURM_PROCID','0'),ci,raw_bytes/2**30),flush=True)
            next_progress=time.monotonic()+60
        if check_payload:
            for name,h in zip(('voxel.bin','geometric_probability.bin'),digests):
                if h.hexdigest()!=c['files'][name]['sha256']:raise ValueError('Geometry checksum mismatch: '+name)

    return dict(selectedEntries=entries,rawGeometryPayloadBytes=raw_bytes,residentGeometryBytes=0 if scalar_only else op.k.geo_bytes(op.geo))
