# MIPHYS v145 lineage format from the v2.9.2 Geant4 project exporter.
"""Strict Geant4 interaction-truth parsing; bounded streaming of photon phase space."""
import hashlib, math
CONTRACT='miphys-g4-reference-v144'
HIT_FIELDS=['ref_truth','ref_root','ref_pair','ref_kind','ref_energy_keV','ref_birth_ns','ref_object_compton','ref_object_rayleigh','ref_detector_compton','ref_detector_rayleigh','ref_object_other']
ROW_FIELDS=['reference_contract','ref_truth','ref_root','ref_pair','ref_kind','ref_energy_keV','ref_object_scatter','ref_detector_scatter']
def parse_hit(row):
    if 'ref_truth' not in row:return None
    q={}
    for k in HIT_FIELDS:
        v=float(row[k]);q[k]=v
        if not math.isfinite(v):raise ValueError('Invalid truth field: '+k)
        if k not in ('ref_energy_keV','ref_birth_ns'):
            if v!=int(v):raise ValueError('Non-integer truth field: '+k)
            q[k]=int(v)
    if q['ref_truth'] not in (0,1) or q['ref_root']<0 or q['ref_pair']< -1 or q['ref_kind'] not in (0,1,2,3) or q['ref_energy_keV']<0 or any(q[k]<0 for k in HIT_FIELDS if k.endswith(('compton','rayleigh','other'))):raise ValueError('Invalid photon truth')
    if q['ref_truth']==1 and (q['ref_root']<1 or q['ref_kind']<1):raise ValueError('Incomplete photon lineage')
    return q
def aggregate(refs, contract=CONTRACT):
    if not refs or any(not r or r['ref_truth']!=1 for r in refs):return {'reference_contract':contract,'ref_truth':0}
    roots=sorted(set(r['ref_root'] for r in refs));pairs=set(r['ref_pair'] for r in refs);kinds=set(r['ref_kind'] for r in refs)
    return dict(reference_contract=contract,ref_truth=1 if len(roots)==len(pairs)==len(kinds)==1 else 2,ref_root='+'.join(map(str,roots)),ref_pair=next(iter(pairs)) if len(pairs)==1 else -1,ref_kind=next(iter(kinds)) if len(kinds)==1 else 0,ref_energy_keV=refs[0]['ref_energy_keV'] if len(roots)==1 else 0,ref_object_scatter=int(any(r['ref_object_compton']+r['ref_object_rayleigh']+r['ref_object_other']>0 for r in refs)),ref_detector_scatter=int(any(r['ref_detector_compton']+r['ref_detector_rayleigh']>0 for r in refs)))
def copy_stream(zout,inventory,name,source,receipt=None):
    h=hashlib.sha256();size=0
    with zout.open(name,'w',force_zip64=True) as dst:
        for data in iter(lambda:source.read(1024*1024),b''):
            h.update(data);size+=len(data);dst.write(data)
    result=dict(path=name,role='reference-photon-truth',byteLength=size,sha256=h.hexdigest())
    if receipt and (result['sha256']!=receipt['sha256'] or size!=receipt['byteLength']):raise ValueError('Photon truth checksum mismatch')
    inventory.append(result)
def receipt(export,run):
    r=export.get('geant4Effects') or export.get('referenceBenchmark')
    if r and (run.get('reference_contract')!=r.get('contract') or run.get('reference_history_unit')!=r['historyUnit']):raise ValueError('Geant4 execution receipt missing or mismatched')
    return r
