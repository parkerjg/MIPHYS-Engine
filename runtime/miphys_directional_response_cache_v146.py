"""Bounded lossless cache of endpoint distributions, never voxel-by-pair products.

Each incident crystal gets an equal share of the configured byte budget. Store
as many complete interpolation batches as fit; regenerate the remainder. No
scientific support or precision is dropped when the budget is exhausted.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time
import numpy as np
from miphys_directional_packed_v140 import frame_write,array_frames
from miphys_directional_cluster_v134 import atomic

DEFAULT_GIB=128
class Session:
    def __init__(self,state,incident):
        self.state=state;self.incident=incident;self.written_rays=0;self.disk_bytes=0;self.calls=0;self.hit_rays=0;self.miss_rays=0;self.stored_calls=0;self.stream=None;self.reader=None;self.saved=None;self.start=time.perf_counter();self.native_seconds=0;self.cache_seconds=0
        self.limit=max(0,int(state.get('responseCacheBytes',0))//max(1,len(state['scanner']['ids'])-1)-2048)
        self.directory=Path(state['folder'])/'response-cache-v146';self.path=self.directory/('crystal-%06d.bin'%incident);self.meta=self.path.with_suffix('.json');self.temp=self.path.with_suffix('.partial')
        if self.meta.exists():
            self.saved=json.loads(self.meta.read_text())
            if self.saved.get('identity')!=state['identity'] or self.saved.get('incident')!=incident:raise ValueError('Directional response cache identity mismatch')
            if not self.path.is_file() or self.path.stat().st_size!=self.saved['bytes']:raise ValueError('Directional response cache size mismatch')
            self.reader=self.path.open('rb');self.disk_bytes=self.saved['bytes']
        elif self.limit>24 and state.get('_building'):
            self.directory.mkdir(exist_ok=True);self.stream=self.temp.open('wb')
    def call(self,table,indices,directions,entries):
        count=len(indices);signature=b'';self.calls+=1
        if self.stream is not None or (self.reader is not None and self.calls<=self.saved['calls']):
            h=hashlib.sha256()
            for a in (indices,directions,entries):h.update(memoryview(a).cast('B'))
            signature=h.digest()
        if self.reader is not None and self.calls<=self.saved['calls']:
            start=time.perf_counter();header=self.reader.read(40)
            if len(header)!=40 or header[:32]!=signature:raise ValueError('Directional response cache input checksum mismatch')
            size=struct.unpack('<Q',header[32:])[0];offset=self.reader.tell()
            if size>64*1024**2 or offset+size>self.saved['bytes']:raise ValueError('Invalid directional response cache frame')
            arrays=list(array_frames(self.path,offset,size,self.saved['bytes'],handle=self.reader))
            if len(arrays)!=1 or set(arrays[0])!={'left_ptr','left_id','left_p'}:raise ValueError('Invalid directional response cache arrays')
            a=arrays[0];ptr,ids,p=a['left_ptr'],a['left_id'],a['left_p']
            if len(ptr)!=count+1 or ptr[0]!=0 or np.any(ptr[1:]<ptr[:-1]) or ptr[-1]!=len(ids) or len(ids)!=len(p) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1+2e-12) or np.any(ids>=len(table.c['ids'])):raise ValueError('Invalid cached endpoint distribution')
            self.reader.seek(offset+size);self.hit_rays+=count;self.cache_seconds+=time.perf_counter()-start
            return ptr,ids,p
        start=time.perf_counter();result=table._many(indices,directions,entries);self.native_seconds+=time.perf_counter()-start;self.miss_rays+=count
        if self.stream is not None:
            # Bounded single batch; compression and numeric arrays remain lossless.
            packet=io.BytesIO();frame_write(packet,dict(left_ptr=result[0],left_id=result[1],left_p=result[2]));raw=packet.getvalue()
            if self.stream.tell()+40+len(raw)<=self.limit:
                self.stream.write(signature+struct.pack('<Q',len(raw)));self.stream.write(raw);self.stored_calls+=1;self.written_rays+=count;self.disk_bytes=self.stream.tell()
            else:self.finish_writer()
        return result
    def finish_writer(self):
        if self.stream is None:return
        if not self.stored_calls:
            self.stream.close();self.stream=None;self.temp.unlink(missing_ok=True);return
        self.stream.flush();os.fsync(self.stream.fileno());size=self.stream.tell();self.stream.close();self.stream=None
        self.temp.replace(self.path)
        atomic(self.meta,dict(contract='miphys-directional-response-cache-v146',identity=self.state['identity'],incident=self.incident,bytes=size,calls=self.stored_calls,limit=self.limit))
    def close(self,success):
        if success:self.finish_writer()
        elif self.stream is not None:self.stream.close();self.stream=None;self.temp.unlink(missing_ok=True)
        if self.reader:self.reader.close()
        m=self.state.setdefault('_responseMetrics',{})
        for key,value in self.metrics().items():m[key]=m.get(key,0)+value
    def metrics(self):
        return dict(cachedRays=self.hit_rays,regeneratedRays=self.miss_rays,storedRays=self.written_rays,responseBytes=self.disk_bytes,nativeSeconds=self.native_seconds,cacheReadSeconds=self.cache_seconds)

@contextlib.contextmanager
def session(state,incident):
    table=state['table']
    if not hasattr(table,'_many'):
        yield;return
    cache=Session(state,incident);previous=getattr(table,'session',None);table.session=cache
    try:yield
    except BaseException:cache.close(False);raise
    else:cache.close(True)
    finally:table.session=previous


def metrics(state):
    result=dict(state.get('_responseMetrics',{}));active=getattr(state.get('table'),'session',None)
    if active:
        for key,value in active.metrics().items():result[key]=result.get(key,0)+value
    return result

def progress_values(state):
    m=metrics(state)
    return dict(responseBytes=m.get('responseBytes',0),responseHits=m.get('cachedRays',0),responseMisses=m.get('regeneratedRays',0),responseStored=m.get('storedRays',0))
