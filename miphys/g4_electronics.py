# MIPHYS detector electronics from the v2.9.2 Geant4 project exporter.
"""v347 ordinary PET electronics reference. Global clock, fixed assigned-channel map.
No proprietary electronics inference, pulse-energy summation, or fitted validation data.
"""
import csv, hashlib, io, json, math, sqlite3, tempfile
from pathlib import Path

CONTRACT = 'miphys-geant4-digitizer-v347'

def stable_map_hash(ids, eff, gain, enabled):
    import numpy as np
    return hashlib.sha256(('\n'.join(ids)+'\n').encode()+np.asarray(eff,dtype='<f8').tobytes()+np.asarray(gain,dtype='<f8').tobytes()+np.asarray(enabled,dtype='u1').tobytes()).hexdigest()

def crystal_map(doc, model):
    import numpy as np
    geom=doc['scanner']['geometry'];s=geom['segmentation'];nb=int(geom['ring']['blocks'])
    nt=int(s['miniBlocksTangential'])*int(s['crystalsPerMiniTangential']);nz=int(s['axialBlockRings'])*int(s['miniBlocksAxial'])*int(s['crystalsPerMiniAxial'])
    ids=[f'{b+1:02d}:{t+1}:{z+1}' for b in range(nb) for t in range(nt) for z in range(nz)]
    # Identical generator, draws, clipping and ordering to miphys_crystals_v107._state.
    rng=np.random.Generator(np.random.Philox(model['seed']));n=len(ids)
    eff=np.clip(model['efficiencyMean']*(1+model['efficiencySdPercent']/100*rng.standard_normal(n)),0,1)
    gain=np.clip(1+model['gainSdPercent']/100*rng.standard_normal(n),.5,1.5);enabled=np.ones(n,dtype=bool);lookup={v:i for i,v in enumerate(ids)}
    for name in model['disabledIds']:
        if name not in lookup:raise ValueError('Unknown disabled crystal '+name)
        enabled[lookup[name]]=False
    for row in model['overrides']:
        if row['id'] not in lookup:raise ValueError('Unknown crystal override '+row['id'])
        i=lookup[row['id']]
        if 'efficiency' in row:eff[i]=row['efficiency']
        if 'gain' in row:gain[i]=row['gain']
    enabled&=eff>0;eff*=enabled
    if not enabled.any():raise ValueError('Every crystal is disabled')
    return {key:(float(eff[i]),float(gain[i])) for i,key in enumerate(ids)},dict(contract=CONTRACT,crystals=n,mapSha256=stable_map_hash(ids,eff,gain,enabled),numpyVersion=np.__version__,settings=model,placement='Assigned crystal after physical readout aggregation; gain after energy smearing before threshold')

def native_key(row):
    return f"{int(row['detector_id']):02d}:{int(row['element_tangential'])}:{int(row['element_axial'])}"

def channel_uniform(seed,event,key):
    # Separate deterministic RNG domain: do not change existing energy/time random streams.
    return (int.from_bytes(hashlib.sha256(f'{seed}:{event}:{key}:miphys-g4-crystal-v347'.encode()).digest()[:8],'big')>>11)/2**53

def group_key(row, doc, settings):
    seg=doc['scanner']['geometry']['segmentation'];face,t,z=native_key(row).split(':');t,z=int(t)-1,int(z)-1
    mode=settings['grouping']
    if mode=='crystal':nt=nz=1
    elif mode=='mini-block':nt=seg['crystalsPerMiniTangential'];nz=seg['crystalsPerMiniAxial']
    elif mode=='block':nt=seg['miniBlocksTangential']*seg['crystalsPerMiniTangential'];nz=seg['miniBlocksAxial']*seg['crystalsPerMiniAxial']
    else:nt=settings['electronicsTangential'];nz=settings['electronicsAxial']
    return f'{face}:{t//nt}:{z//nz}'

def generic_key(row,scope):
    if scope=='system':return 'SYSTEM'
    if scope=='detector':return row['detector_id']
    return native_key(row)

class DeadTime:
    def __init__(self,mode,ns):self.mode=mode;self.tau=ns*1000.;self.busy={}
    def accept(self,k,t):
        if self.mode=='disabled' or not self.tau:return True
        if t<self.busy.get(k,-math.inf):
            if self.mode=='paralyzable':self.busy[k]=t+self.tau
            return False
        self.busy[k]=t+self.tau;return True

class ChronologicalSpool:
    """Disk-backed exact global ordering. Original chunks remain in the archive.
    SQLite window neighbours on original pulse stream implement symmetric isolation.
    Memory scales with channels and output chunk size, not history count.
    """
    def __init__(self,root,doc,model):
        self.temp=tempfile.TemporaryDirectory(prefix='digitizer-v347-',dir=root)
        self.db=sqlite3.connect(str(Path(self.temp.name)/'pulses.sqlite'))
        self.db.execute('PRAGMA temp_store=FILE');self.db.execute('PRAGMA cache_size=-32768')
        self.db.execute('CREATE TABLE pulses(t REAL NOT NULL, sid TEXT PRIMARY KEY, g TEXT NOT NULL, dead TEXT NOT NULL, row TEXT NOT NULL)')
        self.doc=doc;self.model=model;self.header=None;self.input=0
    def add(self,data,offset):
        r=csv.DictReader(io.StringIO(data.decode('utf-8')))
        if self.header is None:self.header=r.fieldnames
        if self.header!=r.fieldnames:raise ValueError('Different measured-single chunk schemas')
        rate=self.model.get('rate');generic=self.model.get('genericThroughput')
        batch=[]
        for row in r:
            t=float(row['timestamp_ps'])+offset
            if not math.isfinite(t):raise ValueError('Invalid pulse clock')
            row['timestamp_ps']=format(t,'.17g');row['truth_timestamp_ps']=format(float(row['truth_timestamp_ps'])+offset,'.17g')
            if rate:g=dead=group_key(row,self.doc,rate)
            else:g=generic_key(row,generic['pileup']['scope']);dead=generic_key(row,generic['deadTime']['scope'])
            batch.append((t,row['single_id'],g,dead,json.dumps(row,separators=(',',':'))))
        self.db.executemany('INSERT INTO pulses VALUES(?,?,?,?,?)',batch);self.db.commit();self.input+=len(batch)
    def emit(self,write,progress=lambda n:None,chunk_size=16384):
        rate=self.model.get('rate');generic=self.model.get('genericThroughput');chunks=[]
        if rate:
            gate=DeadTime(rate['deadTimeMode'],rate['deadTimeNs']);win=rate['pileupWindowNs']*1000
            # The native model's veto uses both neighbours of the ORIGINAL stream, even dead-time-rejected pulses.
            q='SELECT t,sid,g,dead,row,lag(t) OVER(PARTITION BY g ORDER BY t,sid),lead(t) OVER(PARTITION BY g ORDER BY t,sid) FROM pulses ORDER BY t,sid' if win else 'SELECT t,sid,g,dead,row,NULL,NULL FROM pulses ORDER BY t,sid'
        else:
            p=generic['pileup'];d=generic['deadTime'];gate=DeadTime(d['model'],d['durationNs']);win=p['windowNs']*1000 if p['mode']=='reject-later' else 0
            q='SELECT t,sid,g,dead,row,NULL,NULL FROM pulses ORDER BY t,sid'
        accepted=dead_count=pile_count=0;last={};rows=[]
        def flush():
            if not rows:return
            stream=io.StringIO(newline='');w=csv.DictWriter(stream,fieldnames=self.header,lineterminator='\n');w.writeheader();w.writerows(rows);data=stream.getvalue().encode()
            lo=min(int(r['backend_event_id'])+1 for r in rows);hi=max(int(r['backend_event_id'])+1 for r in rows)
            name=f'output/listmode_chunks/chronological_{len(chunks)+1:06d}.csv';write(name,data)
            chunks.append(dict(path=name,startDecayId=lo,lastDecayId=hi,decayCount=hi-lo+1,rowCount=len(rows),byteLength=len(data),sha256=hashlib.sha256(data).hexdigest(),timestampOffsetPs=0,chronological=True));rows.clear()
        for t,sid,g,dead,raw,prev,nxt in self.db.execute(q):
            if rate:
                live=gate.accept(dead,t)
                isolated=not win or (prev is None or t-prev>=win) and (nxt is None or nxt-t>=win)
                if not live:dead_count+=1;continue
                if not isolated:pile_count+=1;continue
            else:
                if win and t-last.get(g,-math.inf)<win:pile_count+=1;continue
                last[g]=t
                if not gate.accept(dead,t):dead_count+=1;continue
            accepted+=1;rows.append(json.loads(raw))
            if len(rows)>=chunk_size:flush();progress(accepted+dead_count+pile_count)
        flush()
        if accepted+dead_count+pile_count!=self.input:raise ValueError('Electronics pulse accounting mismatch')
        return chunks,dict(contract=CONTRACT,input=self.input,accepted=accepted,rejectedDeadTime=dead_count,rejectedPileup=pile_count,chronological=True,grouping=rate['grouping'] if rate else 'generic explicit scopes',pulseIntegration='reject only; no energy summation',coincidenceProcessorPending=bool(rate and rate['coincidenceDeadTimeNs']>0),model=self.model)
    def close(self):self.db.close();self.temp.cleanup()
