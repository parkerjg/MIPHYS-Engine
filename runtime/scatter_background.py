"""Rank-zero adapter for the acquisition's saved v123 scatter histories."""
import hashlib
import json
import numpy as np
from matched_readout import block_name

CONTRACT='miphys-coupled-scatter-histories-v123'


def read_receipt(st,plan):
    parent=st['acq']
    audit=json.loads((parent/'scatter-report.json').read_bytes())
    scalar=audit.get('contract')=='miphys-object-sss-dss-v94' and plan.get('detectorOperator')=='geometric'
    raw=(parent/('scatter-v94/matched-inventory.json' if scalar else 'scatter-v123/inventory.json')).read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    if ((not scalar and audit.get('contract')!=CONTRACT) or audit.get('matchedScatterVersion')!=1 or
            sha!=audit['inventorySha256'] or sha!=st['r']['scatterInventorySha256'] or
            audit.get('geometrySha256')!=plan['geometryManifestSha256'] or
            audit.get('responseSha256')!=plan['responseManifestSha256']):
        raise ValueError('Saved scatter differs from the selected acquisition')
    inv=json.loads(raw)
    if inv['identity']!=audit['identity']:
        raise ValueError('Scatter inventory belongs to another acquisition')
    return dict(version=1,identity=audit['identity'],inventorySha256=sha),audit,inv


class SavedScatter:
    def __init__(self,st,plan,corrected=True):
        import miphys_array_store_v150 as arrays
        self.identity,self.audit,inv=st.get('scatterReceipt') or read_receipt(st,plan)
        self.corrected=corrected
        self.bins={}
        self.events={}
        model=st.get('q',{}).get('tofModel')
        if model:
            from miphys_tof_v106 import edges
            self.edges=edges(model);self.sigma=model['settings']['timingFwhmPs']/np.sqrt(8*np.log(2))
        dim=plan['dimensions'];self.pos=dim['tangential']*dim['axial']
        if self.audit['contract']!=CONTRACT:
            if model:raise ValueError('Scalar scatter has no timing distribution')
            folder=st['acq']/'scatter-v94'
            totals=np.zeros(2)
            for entry in inv['entries']:
                a,b=key=tuple(entry['faces'])
                if not 0<=a<b<dim['faces'] or key in self.bins or entry['file']!=block_name(a,b):
                    raise ValueError('Invalid scalar scatter face pair')
                combined=np.zeros((self.pos,self.pos))
                for i,name in enumerate(('single','double')):
                    values=arrays.load(folder/name/entry['file'],allow_pickle=False)
                    if (values.shape!=combined.shape or values.dtype!=np.dtype('<f8') or
                            hashlib.sha256(np.ascontiguousarray(values)).hexdigest()!=entry[name] or
                            np.any(values<0) or not np.isfinite(values).all()):
                        raise ValueError('Invalid saved scalar scatter block')
                    totals[i]+=values.sum()
                    combined+=values
                ids=np.flatnonzero(combined)
                self.bins[key]=(ids,combined.ravel()[ids])
            if not np.allclose(totals,[self.audit['singleSum'],self.audit['doubleSum']],rtol=2e-12,atol=0):
                raise ValueError('Saved scalar scatter totals differ from the acquisition')
            self.before=self.after=float(totals.sum())
            return
        folder=st['acq']/'scatter-v123/pairs'
        totals=np.zeros(2);samples=np.zeros(2,dtype=np.int64)
        try:
            for entry in inv['entries']:
                a,b=key=tuple(entry['faces'])
                if (not 0<=a<b<dim['faces'] or key in self.bins or entry['file']!=block_name(a,b)
                        or entry['shape']!=[self.pos,self.pos]):
                    raise ValueError('Invalid scatter detector-pair inventory')
                e=arrays.load(folder/entry['file'],allow_pickle=False)
                if (e.ndim!=1 or not e.flags.c_contiguous or e.dtype.names!=('first','second','order','dt','weight')
                        or hashlib.sha256(e).hexdigest()!=entry['dataSha256']):
                    raise ValueError('Saved scatter events changed on faces '+str(key))
                i,j,order,w=(e[k] for k in ('first','second','order','weight'))
                if (np.any((i<0)|(i>=self.pos)|(j<0)|(j>=self.pos)) or np.any((order!=1)&(order!=2))
                        or not np.isfinite(w).all() or np.any(w<0)):
                    raise ValueError('Invalid saved scatter event')
                for n in (1,2):
                    select=order==n
                    totals[n-1]+=w[select].sum()
                    samples[n-1]+=np.count_nonzero(select)
                # Combine repeated observations of a bin before applying the additive term.
                index,inv_bin=np.unique(i.astype(np.int64)*self.pos+j,return_inverse=True)
                if model:
                    if not np.isfinite(e['dt']).all():raise ValueError('Invalid scatter time')
                    self.events[key]=(inv_bin.copy(),e['dt'].copy(),w.copy(),index)
                sums=np.bincount(inv_bin,weights=w,minlength=len(index))
                positive=sums>0
                self.bins[key]=(index[positive],sums[positive])
        finally:
            arrays.invalidate(folder)
        if (not np.array_equal(samples,self.audit['acceptedSamplePairs']) or
                not np.allclose(totals,[self.audit['singleSum'],self.audit['doubleSum']],rtol=2e-12,atol=0)):
            raise ValueError('Scatter total differs from the acquisition')
        self.before=float(sum(v.sum() for _,v in self.bins.values()))
        self.after=self.before

    def apply_survival(self,rate):
        if rate is None:return
        self.after=0.
        for key,(idx,v) in self.bins.items():
            a,b=key
            groups=rate.local
            table=rate.primary[b*(b-1)//2+a]
            factors=table[groups[idx//self.pos],groups[idx%self.pos]]
            v*=factors
            if key in self.events:
                inv,dt,weights,all_index=self.events[key]
                weights*=table[groups[all_index//self.pos],groups[all_index%self.pos]][inv]
            self.after+=float(v.sum())

    def timed(self,t):
        from miphys_tof_v106 import bin_probability
        import copy
        plane=copy.copy(self)
        plane.bins={}
        for key,(inverse,dt,weights,index) in self.events.items():
            p=bin_probability(dt,self.edges[t],self.edges[t+1],self.sigma)
            v=np.bincount(inverse,weights=weights*p,minlength=len(index))
            active=v>0
            plane.bins[key]=index[active],v[active]
        return plane

    def add_timed(self,key,t,block):
        from miphys_tof_v106 import bin_probability
        if key in self.events:
            inv,dt,weights,idx=self.events[key]
            p=bin_probability(dt,self.edges[t],self.edges[t+1],self.sigma)
            v=np.bincount(inv,weights=weights*p,minlength=len(idx))
            block.reshape(-1)[idx]+=v

    def add(self,key,block):
        if key in self.bins:
            idx,v=self.bins[key]
            block.reshape(-1)[idx]+=v

    def unsupported(self,key,active,prediction):
        if key not in self.bins:return np.empty(0,dtype=np.intp)
        idx,v=self.bins[key]
        return idx[(v>0)&active.reshape(-1)[idx]&(prediction.reshape(-1)[idx]==0)]
