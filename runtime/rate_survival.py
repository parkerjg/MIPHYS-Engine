"""Frozen measured-channel survival for a matched AB6 acquisition."""
import json
from pathlib import Path

import numpy as np
import miphys_rate_tables as rt


def receipt(st,plan):
    path=st['acq']/'rate-effects-v105/matched/receipt.json'
    sha=rt.digest(path)
    m=json.loads(path.read_bytes())
    dim=plan['dimensions']
    if (sha!=st['r'].get('rateReceiptSha256') or m['version']!=1 or
            m['model']!=st['r'].get('rateEffectsModel') or
            m['geometrySha256']!=plan['geometryManifestSha256'] or
            m['responseSha256']!=plan['responseManifestSha256'] or
            m['faces']!=dim['faces'] or m['positions']!=dim['tangential']*dim['axial'] or
            not 1<=m['groupsPerFace']<=m['positions']):
        raise ValueError('The saved electronics losses differ from the selected acquisition')
    return dict(version=1,receiptSha256=sha),m


def checked(folder,name,hashes,shape,dtype,mapped=False):
    path=folder/(name+'.npy')
    if rt.digest(path)!=hashes[name]:
        raise ValueError('Electronics file changed: '+name)
    mapped = mapped and np.prod(shape)*dtype.itemsize > rt.RAM_TABLE_BYTES
    array=np.load(path,mmap_mode='r' if mapped else None,allow_pickle=False)
    if array.shape!=shape or array.dtype!=dtype or not array.flags.c_contiguous:
        raise ValueError('Invalid electronics table layout: '+name)
    return array


def prepare(st, readout, blocks, scatter=None):
    """Finalize the optional global coincidence processor from the matched, pre-noise prompts."""
    m=st['electronics']
    parent=st['acq']/'rate-effects-v105/matched'
    if 'inputs' not in m['files']:
        return {'location':'acquisition','files':{k:v for k,v in m['files'].items() if k in ('primary','random')},
                'minimumCoincidenceLive':1.}
    data=parent/'inputs.npz'
    if rt.digest(data)!=m['files']['inputs']:
        raise ValueError('Acquisition electronics inputs changed')
    local=checked(parent,'local',m['files'],(m['positions'],),np.dtype('<i4'))
    with np.load(data,allow_pickle=False) as f:
        live,q,w1,w2,load=(f[k] for k in ('live','q','w1','w2','randomPrompt'))
    nf,ng=m['faces'],m['groupsPerFace']
    if live.shape!=(len(q),nf*ng) or load.shape!=q.shape or not np.isfinite(live).all():
        raise ValueError('Invalid electronics live-fraction curves')
    nuclear=st['q']['countStatisticsModel']['nuclearData']
    keys=blocks.keys() if scatter is None else sorted(blocks.keys() | scatter.bins.keys())
    for a,b in keys:
        primary=blocks.get((a,b))
        if scatter is not None and (a,b) in scatter.bins:
            primary=np.zeros((scatter.pos,scatter.pos)) if primary is None else primary.copy()
            scatter.add((a,b),primary)
        # The random load after single-channel losses was integrated at acquisition.
        A=live[:,a*ng+local];B=live[:,b*ng+local]
        load+=nuclear['positronYield']*q*np.einsum('ni,ij,nj->n',A,primary,B,optimize=True)
    if not np.isfinite(load).all() or np.any(load<0):
        raise ValueError('Invalid matched coincidence processor load')
    opt=m['model']['settings'];occupancy=load*(opt['coincidenceDeadTimeNs']*1e-9)
    processor=1/(1+occupancy) if opt['coincidenceDeadTimeMode']=='nonparalyzable' else np.exp(-occupancy)
    folder=readout/'electronics'
    tables=rt.new_tables(folder,nf,ng,bool(st['q']['acquisitionPhysics'].get('randoms')))
    for b in range(nf):
        for a in range(b):
            rt.write_pair(tables,a,b,live[:,a*ng:(a+1)*ng],live[:,b*ng:(b+1)*ng],w1*processor,w2*processor)
    return dict(location='readout',files=rt.finish_tables(folder,tables),minimumCoincidenceLive=float(processor.min()))


class Tables:
    def __init__(self,st,readout,record,primary,random,acquiring=False):
        m=st['electronics']
        parent=st['acq']/'rate-effects-v105/matched'
        custom='inputs' in m['files']
        if record['location']!=('readout' if custom else 'acquisition'):
            raise ValueError('Electronics tables belong to a different processor model')
        self.folder=readout/'electronics' if custom else parent
        hashes=record['files']
        expected={'primary','random'} if st['q']['acquisitionPhysics'].get('randoms') else {'primary'}
        if set(hashes)!=expected or (not custom and any(m['files'][k]!=v for k,v in hashes.items())):
            raise ValueError('Invalid electronics table inventory')
        self.local=checked(parent,'local',m['files'],(m['positions'],),np.dtype('<i4'))
        self.width=m['groupsPerFace']
        if not np.array_equal(np.unique(self.local),np.arange(self.width)):
            raise ValueError('Invalid electronics group IDs')
        nf=m['faces'];shape=(nf*(nf-1)//2,self.width,self.width)
        self.primary=checked(self.folder,'primary',hashes,shape,np.dtype('<f8'),acquiring) if primary else None
        self.random=checked(self.folder,'random',hashes,shape,np.dtype('<f8'),True) if random else None
        for table in (self.primary,self.random):
            if table is not None and any(not np.isfinite(block).all() or np.any((block<0)|(block>1)) for block in table):
                raise ValueError('Invalid saved rate survival probability')

    def primary_block(self,key):
        return rt.expand(self.primary,*key,self.local)

    def random_block(self,key):
        return rt.expand(self.random,*key,self.local)


def sensitivity_tables(w, st, readout, tables):
    # Fan out compact tables from rank zero. For crystal-level tables larger
    # than the bounded MPI copies, keep the existing shared read-only mapping.
    from ram_scanner import share, fan
    info = share(w, None if w.rank else dict(file=str(tables.folder/'primary.npy'),
                 local=tables.local.tolist(), width=tables.width,
                 compact=tables.primary.nbytes <= rt.RAM_TABLE_BYTES))
    local=np.asarray(info['local'],dtype='<i4')
    nf=st['n']//len(local);width=info['width']
    shape=(nf*(nf-1)//2,width,width)
    if info['compact']:
        raw=fan(w,None if w.rank else tables.primary)
        table=np.frombuffer(raw,dtype='<f8').reshape(shape)
    elif w.rank:
        table=np.load(Path(info['file']),mmap_mode='r',allow_pickle=False)
    else:
        table=tables.primary
    if table.shape!=shape or table.dtype!=np.dtype('<f8') or not table.flags.c_contiguous:
        raise ValueError('Invalid shared primary survival table')
    return table,local,width
