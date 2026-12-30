"""Application audit for the isolated, matrix-free path. See README for scope."""
import collections
import json
import os
from pathlib import Path
import sys
from plan import atomic

def stored(path):
    p=Path(path)
    if p.name in {'indptr.bin','voxel.bin','length_mm.bin','geometric_probability.bin','preview.npz','projection.npz'}:
        return True
    if 'angular-weights-v313' in p.parts and p.name!='manifest.json':return True
    if 'attenuation-geometry-v309' in p.parts and p.name not in {'plan.json','manifest.json','angular-layout-v313.json'}:
        return True
    return False

def kind(p):
    if p.name=='pairs.bin':return 'incidentPairIndices'
    if 'readout' in p.parts or 'readout.partial' in p.parts:return 'measurement'
    if 'compact-response' in p.parts:return 'detectorCalibration'
    if 'factors' in p.parts:return 'attenuation'
    if any(s.startswith(('random','scatter','rate-effects','singles')) for s in p.parts):return 'backgroundOrRates'
    if p.name in ('angular-distribution-v2.npz','detectors.npz','angular-layout-v313.json'):return 'scannerDescription'
    if p.suffix in ('.npy','.npz','.u16','.npybin'):return 'sourceCalibrationOrImage'
    return 'metadata'

active=None
def hook(event,args):
    if active is None or event!='open' or not isinstance(args[0],(str,bytes)):return
    name=os.fsdecode(args[0])
    if stored(name):
        active['denied']+=1
        raise PermissionError('On-the-fly attempted to open a stored projector payload: '+name)
    path=Path(name)
    if path.suffix in ('.so','.py','.pyc','.cpp','.c') or name.startswith(('/proc/','/sys/','/dev/')):return
    if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):return
    if not path.is_file():return
    key=kind(path)
    active['opens'][key]+=1
    if name not in active['seen']:
        active['bytes'][key]+=path.stat().st_size
        active['seen'].add(name)
sys.addaudithook(hook)

def begin():
    global active
    if active is not None:raise RuntimeError('Nested projection audit')
    active=dict(denied=0,opens=collections.Counter(),bytes=collections.Counter(),seen=set())

def finish(w,folder,name):
    global active
    data=active;active=None
    if data is None or data['denied']:raise RuntimeError('Missing or failed projection audit')
    row=dict(rank=w.rank,storedCoefficientOpens=data['denied'],fileOpens=data['opens'],
             distinctInputFileBytes=data['bytes'])
    if w.lib.stage_barrier():raise RuntimeError('Audit barrier failed')
    if w.rank:w.tell(json.dumps(row).encode(),0)
    else:
        rows=[row]+[json.loads(w.hear(i).tobytes()) for i in range(1,w.size)]
        atomic(folder/(name+'-io.json'),rows)
    if w.lib.stage_barrier():raise RuntimeError('Audit completion barrier failed')
