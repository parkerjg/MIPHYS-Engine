"""Exact factorized entrance-ray operator; one append-only packet per partition.

Store L (ray/voxel paths) and the two conditional endpoint distributions, never
their voxel-by-destination Cartesian product. No pruning or reduced precision.
Frames are bounded and independently checksummed. Pair vectors remain compatible
with the existing measured-face OSEM partition and detector-readout merge.
"""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import zlib
import numpy as np

FORMAT = 'directional-factorized-f64-v140'
SCANNER_FORMAT = 'directional-scanner-f64-v141'
FRAME_RAYS = 512
FRAME_BYTES = 4 * 1024**2
PAIR_LIMIT = 2_000_000
MAX_FRAME_BYTES = 64 * 1024**2


def frame_write(stream, arrays, reserve=lambda n:None):
    specs = {}; offset = 0; blocks = []
    for name, value in arrays.items():
        a = np.ascontiguousarray(value)
        raw = memoryview(a).cast('B')
        specs[name] = dict(dtype=a.dtype.str, count=a.size, offset=offset,
                           bytes=a.nbytes, sha256=hashlib.sha256(raw).hexdigest())
        offset += a.nbytes; blocks.append(raw)
    header = json.dumps(specs, separators=(',', ':')).encode()
    if offset > MAX_FRAME_BYTES: raise ValueError('Directional frame exceeds bounded buffer')
    raw=b''.join(blocks);compressed=zlib.compress(raw,1)
    packed=compressed if len(compressed)<len(raw) else raw
    reserve(24+len(header)+len(packed))
    stream.write(struct.pack('<QQQ',len(header),offset,len(packed) if packed is compressed else 0));stream.write(header);stream.write(packed)


def inflate(raw,size):
    try:
        decoder=zlib.decompressobj();data=decoder.decompress(raw,size+1)
        if len(data)!=size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError('Directional compressed frame size/checksum mismatch')
        return data
    except zlib.error as error:raise ValueError('Directional compressed frame checksum mismatch') from error


def array_frames(path, offset, length, file_bytes, gate=None, handle=None):
    """Bounded checksummed arrays shared by geometry and endpoint-only packets."""
    with (contextlib.nullcontext(handle) if handle is not None else Path(path).open('rb')) as f:
        if os.fstat(f.fileno()).st_size != file_bytes:
            raise ValueError('Directional packet size mismatch')
        f.seek(offset); end = offset + length
        while f.tell() < end:
            with gate or contextlib.nullcontext():
                prefix = f.read(24)
                if len(prefix) != 24: raise ValueError('Short directional frame header')
                hn, size, packed_size = struct.unpack('<QQQ', prefix)
                disk_size=packed_size or size
                if not 0 < hn <= 16384 or size > MAX_FRAME_BYTES or disk_size>MAX_FRAME_BYTES or f.tell()+hn+disk_size > end:
                    raise ValueError('Invalid directional frame size')
                layout = json.loads(f.read(hn)); raw = f.read(disk_size)
                if len(raw) != disk_size: raise ValueError('Short directional frame')
            if packed_size:raw=inflate(raw,size)
            arrays = {}; position = 0
            for name, item in layout.items():
                dtype = np.dtype(item['dtype']); count = item['count']; size_bytes = item['bytes']
                expected = '<u8' if name.endswith('ptr') else '<u4' if name in ('vox','left_id','right_id') else '<f8'
                if dtype != np.dtype(expected) or item['offset'] != position or count < 0 or size_bytes != count*dtype.itemsize:
                    raise ValueError('Invalid directional array layout')
                data = memoryview(raw)[position:position+size_bytes]
                if len(data) != size_bytes or hashlib.sha256(data).hexdigest() != item['sha256']:
                    raise ValueError('Directional frame checksum mismatch')
                arrays[name] = np.frombuffer(data, dtype=dtype); position += size_bytes
            if position != size: raise ValueError('Directional frame trailing bytes')
            yield arrays
        if f.tell() != end: raise ValueError('Directional frame boundary mismatch')


def frames(op, chunk):
    spec = chunk['factorized']; path = op.root / chunk['folder'] / 'rays.bin'
    for arrays in array_frames(path,spec['offset'],spec['bytes'],chunk['files']['rays.bin']['bytes'],getattr(op,'_directional_gate',None)):
        required = {'ptr','vox','weight','left_ptr','left_id','left_p','right_ptr','right_id','right_p'}
        if set(arrays) not in (required, required | {'delay'}):
            raise ValueError('Invalid directional frame arrays')
        count = len(arrays['ptr'])-1
        if count <= 0: raise ValueError('Empty directional frame')
        for prefix, field in [('', 'vox'), ('left_', 'left_id'), ('right_', 'right_id')]:
            ptr = arrays[prefix+'ptr']
            if len(ptr) != count+1 or ptr[0] != 0 or ptr[-1] != len(arrays[field]) or np.any(ptr[1:] <= ptr[:-1]):
                raise ValueError('Invalid directional path offsets')
        if len(arrays['weight']) != len(arrays['vox']) or ('delay' in arrays and len(arrays['delay']) != len(arrays['vox'])):
            raise ValueError('Invalid directional path lengths')
        for side in ('left','right'):
            if len(arrays[side+'_id']) != len(arrays[side+'_p']): raise ValueError('Invalid endpoint lengths')
        for name in ('weight','left_p','right_p'):
            if not np.isfinite(arrays[name]).all() or np.any(arrays[name] <= 0) or np.any(arrays[name] > 1+1e-10):
                raise ValueError('Invalid directional probability')
        if 'delay' in arrays and not np.isfinite(arrays['delay']).all(): raise ValueError('Invalid directional arrival time')
        yield arrays


def endpoint_frames(op, chunk):
    spec=chunk['factorized']
    if spec['format'] != SCANNER_FORMAT: raise ValueError('Scanner endpoint stream required')
    path=op.root/chunk['folder']/'entrances.bin'; total=0
    for arrays in array_frames(path,spec['entranceOffset'],spec['entranceBytes'],chunk['files']['entrances.bin']['bytes'],getattr(op,'_directional_gate',None)):
        if set(arrays) != {'entrance_a','entrance_b'}: raise ValueError('Invalid directional endpoint arrays')
        size=len(arrays['entrance_a'])
        if not size or size%3 or len(arrays['entrance_b'])!=size: raise ValueError('Invalid directional endpoint count')
        for name in arrays:
            if not np.isfinite(arrays[name]).all(): raise ValueError('Invalid directional entrance coordinates')
            arrays[name]=arrays[name].reshape(-1,3)
        total+=size//3
        yield arrays
    if total != spec['rays']: raise ValueError('Directional endpoint ray count mismatch')


def pair_keys(root, chunk):
    if chunk['factorized']['format'] in ('directional-regenerated-f64-v142','directional-regenerated-angular-f64-v143'):
        from miphys_directional_compact_v142 import pair_keys as compact_keys
        return compact_keys(root,chunk)
    spec = chunk['factorized']; path = Path(root) / chunk['folder'] / 'rays.bin'
    with path.open('rb') as f:
        if os.fstat(f.fileno()).st_size != chunk['files']['rays.bin']['bytes']: raise ValueError('Directional packet size mismatch')
        f.seek(spec['pairOffset']);raw=f.read(spec['pairBytes'])
        if len(raw)!=spec['pairBytes']:raise ValueError('Short directional pair index')
        keys=np.frombuffer(inflate(raw,spec['pairCount']*8),dtype='<u8')
    if len(keys) != spec['pairCount'] or hashlib.sha256(keys.tobytes()).hexdigest() != spec['pairSha256']:
        raise ValueError('Directional pair checksum mismatch')
    if len(keys)>1 and np.any(keys[1:]<=keys[:-1]): raise ValueError('Unordered directional pairs')
    return keys


def pairs(root, chunk):
    keys = pair_keys(root, chunk); n = chunk['factorized']['detectors']
    return np.column_stack((keys//n, keys%n)).astype('<u4')


class Writer:
    def __init__(self, folder, state, task):
        self.folder=Path(folder); self.state=state; self.task=list(task)
        self.path=self.folder/'rays.bin'; self.file=self.path.open('wb')
        self.chunks=[]; self.records=[]; self.buffer_bytes=0; self.frame_start=0
        self.keys=np.empty(0,dtype='<u8'); self.key_set=set()
        self.rays=0; self.path_entries=0; self.expanded_entries=0
        self.geometric=0.; self.detected=0.; self.maximum=0; self.chunk_rays=0
        self.n=len(state['scanner']['ids']); self.faces=state['scanner']['blocks']
        self.format=SCANNER_FORMAT if state.get('scannerReusable') else FORMAT
        self.entrance_file=(self.folder/'entrances.bin').open('wb') if self.format==SCANNER_FORMAT else None
        self.entrance_start=0

    def _union(self):
        self.keys=np.fromiter(self.key_set,dtype='<u8',count=len(self.key_set));self.keys.sort()

    def record(self, left, right, vox, weight, delay, entrance_a=None, entrance_b=None):
        weight=np.asarray(weight,dtype='<f8'); vox=np.asarray(vox,dtype='<u4')
        if any(np.ndim(v) for v in list(left.values())+list(right.values())):
            if self.format == SCANNER_FORMAT: raise ValueError('Material-angular rays require the separate coupled cache')
            # Full material-angular integration has voxel-dependent incidence.
            # Keep each sample's endpoint distributions; never average them.
            for k in range(len(vox)):
                self.record({i:float(np.broadcast_to(p,weight.shape)[k]) for i,p in left.items()},
                            {i:float(np.broadcast_to(p,weight.shape)[k]) for i,p in right.items()},
                            vox[k:k+1],weight[k:k+1],None if delay is None else delay[k:k+1])
            return
        if not np.isfinite(weight).all() or np.any(weight<0) or np.any(weight>1+1e-10):raise ValueError('Invalid ray probability')
        self.rays+=1; self.geometric+=float(weight.sum())
        active=weight>0
        if not active.any(): return
        vox=vox[active]; weight=weight[active]; delay=None if delay is None else np.asarray(delay,dtype='<f8')[active]
        def endpoint(items):
            ids=np.asarray(list(items),dtype='<u4'); p=np.asarray(list(items.values()),dtype='<f8')
            if self.state['channelWeights'] is not None: p=p*self.state['channelWeights'][ids]
            return ids[p>0],p[p>0]
        li,lp=endpoint(left); ri,rp=endpoint(right)
        self.maximum=max(self.maximum,len(li)*len(ri))
        if not len(li) or not len(ri): return
        keep=self.faces[li,None]!=self.faces[ri][None,:]
        if not keep.any(): return
        keys=(np.minimum(li[:,None],ri)*np.uint64(self.n)+np.maximum(li[:,None],ri))[keep].astype('<u8')
        self.key_set.update(keys.tolist())
        self.detected+=float(weight.sum())*float((lp[:,None]*rp)[keep].sum())
        self.path_entries+=len(vox); self.expanded_entries+=len(vox)*len(keys); self.chunk_rays+=1
        if self.format == SCANNER_FORMAT:
            if any(np.shape(e)!=(3,) or not np.isfinite(e).all() for e in (entrance_a,entrance_b)):
                raise ValueError('Reusable scanner rays require full entrance endpoints')
        self.records.append((vox,weight,delay,li,lp,ri,rp,entrance_a,entrance_b))
        self.buffer_bytes+=vox.nbytes+weight.nbytes+(0 if delay is None else delay.nbytes)+li.nbytes+lp.nbytes+ri.nbytes+rp.nbytes+24
        if self.format == SCANNER_FORMAT: self.buffer_bytes+=48
        if len(self.records)>=FRAME_RAYS or self.buffer_bytes>=FRAME_BYTES: self.flush()
        if len(self.key_set)>=PAIR_LIMIT:self.finish_chunk()

    def flush(self):
        if not self.records:return
        def cat(index,dtype):return np.concatenate([r[index] for r in self.records]).astype(dtype,copy=False)
        def ptr(index):return np.r_[0,np.cumsum([len(r[index]) for r in self.records],dtype=np.uint64)].astype('<u8')
        arrays=dict(ptr=ptr(0),vox=cat(0,'<u4'),weight=cat(1,'<f8'),left_ptr=ptr(3),left_id=cat(3,'<u4'),left_p=cat(4,'<f8'),right_ptr=ptr(5),right_id=cat(5,'<u4'),right_p=cat(6,'<f8'))
        if self.state['timing']:arrays['delay']=cat(2,'<f8')
        from miphys_directional_storage_v140 import reserve
        frame_write(self.file,arrays,lambda n:reserve(self.state,n))
        if self.entrance_file is not None:
            frame_write(self.entrance_file,dict(entrance_a=cat(7,'<f8'),entrance_b=cat(8,'<f8')),lambda n:reserve(self.state,n))
        self.records=[]; self.buffer_bytes=0

    def finish_chunk(self):
        self.flush(); self._union()
        if not self.chunk_rays:return
        end=self.file.tell(); key_offset=end
        from miphys_directional_storage_v140 import reserve
        packed=zlib.compress(self.keys.tobytes(),1)
        reserve(self.state,len(packed))
        self.file.write(packed)
        spec=dict(format=self.format,offset=self.frame_start,bytes=end-self.frame_start,pairOffset=key_offset,
                  pairCount=len(self.keys),pairBytes=len(packed),pairSha256=hashlib.sha256(self.keys.tobytes()).hexdigest(),detectors=self.n,
                  rays=self.chunk_rays,anchorFaces=np.unique(self.faces[(self.keys//self.n).astype(np.int64)]).astype(int).tolist())
        if self.entrance_file is not None:
            spec.update(entranceOffset=self.entrance_start,entranceBytes=self.entrance_file.tell()-self.entrance_start)
            self.entrance_start=self.entrance_file.tell()
        self.chunks.append(dict(folder=self.folder.name,pairs=len(self.keys),entries=self.expanded_entries,
                                factorized=spec,files={}))
        self.frame_start=self.file.tell(); self.keys=np.empty(0,dtype='<u8'); self.key_set.clear(); self.chunk_rays=0; self.expanded_entries=0

    def finish(self):
        self.finish_chunk(); self.file.flush(); os.fsync(self.file.fileno()); self.file.close()
        from miphys_attenuation_v66 import digest
        info=dict(bytes=self.path.stat().st_size,sha256=digest(self.path))
        files={'rays.bin':info}
        if self.entrance_file is not None:
            self.entrance_file.flush();os.fsync(self.entrance_file.fileno());self.entrance_file.close()
            path=self.folder/'entrances.bin';files[path.name]=dict(bytes=path.stat().st_size,sha256=digest(path))
        for c in self.chunks:c['files']=files
        return dict(partition=self.task,chunks=self.chunks,rays=self.rays,geometricMass=self.geometric,
                    detectedMass=self.detected,maximumPairOutcomes=self.maximum,pathEntries=self.path_entries,
                    storage=self.format,storedBytes=sum(v['bytes'] for v in files.values()))

    def stored_bytes(self):
        return self.file.tell()+(self.entrance_file.tell() if self.entrance_file is not None else 0)

    def close(self):
        if not self.file.closed:self.file.close()
        if self.entrance_file is not None and not self.entrance_file.closed:self.entrance_file.close()


def records(op,chunk):
    if chunk['factorized']['format'] in ('directional-regenerated-f64-v142','directional-regenerated-angular-f64-v143'):
        from miphys_directional_compact_v142 import records as compact_records
        yield from compact_records(op,chunk)
        return
    with getattr(op,'_directional_gate',None) or contextlib.nullcontext():keys=pair_keys(op.root,chunk)
    n=chunk['factorized']['detectors']
    selected=chunk.get('_selectedRows')
    # Topology is immutable and loaded once per worker.
    if not hasattr(op,'_directional_faces'):
        with np.load(op.root/'detectors.npz',allow_pickle=False) as d:
            # Native IDs are face:t:z; avoid assumptions about crystals per face.
            op._directional_faces=np.array([int(str(v).split(':')[0]) for v in d['ids']])
    faces=op._directional_faces; plane=op.nx*op.ny
    from miphys_directional_attenuation_v141 import weighted_frames
    for a in weighted_frames(op,chunk):
        for k in range(len(a['ptr'])-1):
            start,stop=map(int,a['ptr'][k:k+2]); v=a['vox'][start:stop].astype(np.int64); z=v//plane
            if np.any(v>=op.nx*op.ny*op.nz):raise ValueError('Invalid directional voxel index')
            keep=(z>=op.start)&(z<op.stop)
            if not keep.any():continue
            v=v[keep];z=z[keep];col=((z-op.start)//op.factor)*plane+v%plane
            weight=a['weight'][start:stop][keep]*op.coefficient_scale
            if 'transmission' in a: weight=weight*a['transmission'][k]
            delay=a['delay'][start:stop][keep] if 'delay' in a else None
            ls,le=map(int,a['left_ptr'][k:k+2]);rs,re=map(int,a['right_ptr'][k:k+2])
            li=a['left_id'][ls:le];ri=a['right_id'][rs:re]
            if np.any(li>=n) or np.any(ri>=n):raise ValueError('Invalid directional detector index')
            mask=faces[li,None]!=faces[ri][None,:]
            key=(np.minimum(li[:,None],ri)*np.uint64(n)+np.maximum(li[:,None],ri))[mask]
            probability=(a['left_p'][ls:le,None]*a['right_p'][None,rs:re])[mask]
            reverse=np.broadcast_to(li[:,None]>ri,mask.shape)[mask]
            rows=np.searchsorted(keys,key)
            if np.any(rows>=len(keys)) or np.any(keys[rows]!=key):raise ValueError('Directional pair missing from packet index')
            if selected is not None:
                ix=np.searchsorted(selected,rows);valid=ix<len(selected)
                valid[valid]&=selected[ix[valid]]==rows[valid]
                rows=ix[valid];probability=probability[valid];reverse=reverse[valid]
            if len(rows):yield rows,probability,reverse,col,weight,delay


def project(op,chunk,image=None,values=None,out=None,timing=None):
    if (image is None)==(values is None):raise ValueError('Choose directional forward or transpose')
    forward=image is not None; nbin=timing['settings']['binCount']+2 if timing else None
    if forward:
        if np.shape(image)!=op.shape:raise ValueError('Directional image shape mismatch')
        x=np.asarray(image,dtype=float).ravel();result=np.zeros((chunk['pairs'],nbin) if timing else chunk['pairs'])
    else:
        values=np.asarray(values,dtype=float)
        if values.shape!=((chunk['pairs'],nbin) if timing else (chunk['pairs'],)):raise ValueError('Directional projection shape mismatch')
        result=np.zeros(op.shape) if out is None else out
        if result.shape!=op.shape or not result.flags.c_contiguous:raise ValueError('Directional output shape mismatch')
    for row,p,reverse,col,w,delay in records(op,chunk):
        if timing:
            if delay is None:raise ValueError('Directional TOF requires path-specific timing')
            from miphys_tof_v106 import kernel
            q=kernel(delay,timing)
            if forward:
                value=(w*x[col])@q
                np.add.at(result,row,p[:,None]*np.where(reverse[:,None],value[::-1],value))
            else:
                v=np.where(reverse[:,None],values[row,::-1],values[row])
                np.add.at(result.ravel(),col,w*(q@(p@v)))
        elif forward:
            np.add.at(result,row,p*float(w@x[col]))
        else:
            np.add.at(result.ravel(),col,w*float(p@values[row]))
    return result


def expanded_blocks(op,chunk,timing=False):
    """Bounded diagnostic/oracle access; never used by the production FP/BP."""
    for row,p,reverse,col,w,delay in records(op,chunk):
        step=max(1,min(256,op.block//max(1,len(col))))
        for start in range(0,len(row),step):
            stop=min(len(row),start+step)
            rr=np.repeat(row[start:stop],len(col));cc=np.tile(col,stop-start)
            ww=(p[start:stop,None]*w).ravel()
            if timing:
                if delay is None:raise ValueError('Directional timing absent')
                yield rr,cc,ww,(np.where(reverse[start:stop],-1.,1.)[:,None]*delay).ravel()
            else:yield rr,cc,ww
