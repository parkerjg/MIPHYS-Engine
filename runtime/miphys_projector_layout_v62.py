"""Reusable exact subset geometry. No counts, corrections, crop or iteration state.

One bounded sequential pass prepares every subset. Local row modulo is rotated
by the manifest's cumulative pair offset at use, preserving the existing global
OSEM assignment exactly. SHA256 blocks are verified on the same reads used by
FP/BP, before any result can be committed. All raw float64 coefficients retained.
"""
import fcntl, hashlib, json, os, shutil, uuid
from pathlib import Path
import numpy as np
import miphys_streaming_v61 as stream

CONTRACT = 'projector-subset-layout-v62'
BLOCK = 262144
VERIFIED_BLOCKS = set()  # Immutable layout blocks, verified once per worker process.


def signature(chunk, coefficient, subsets, fallback=''):
    if type(subsets) is not int or not 1 <= subsets <= 32:
        raise ValueError('Invalid layout subset count')
    names = ('indptr.bin', 'voxel.bin', coefficient)
    files = {n: chunk.get('files', {}).get(n) for n in names}
    identity = dict(contract=CONTRACT, subsets=subsets, coefficient=coefficient,
                    pairs=int(chunk['pairs']), entries=int(chunk['entries']), files=files,
                    fallback=fallback if not all(files.values()) else '')
    token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return token, identity


class Writer:
    def __init__(self, path, dtype):
        self.f = path.open('wb'); self.dtype=np.dtype(dtype)
        self.pending=bytearray(); self.hashes=[]; self.count=0
    def write(self, a):
        a=np.ascontiguousarray(a, dtype=self.dtype); raw=memoryview(a).cast('B')
        self.f.write(raw); stream.IO_WRITE_BYTES += len(raw); self.count += len(a)
        self.pending.extend(raw); size=BLOCK*self.dtype.itemsize
        while len(self.pending)>=size:
            self.hashes.append(hashlib.sha256(self.pending[:size]).hexdigest())
            del self.pending[:size]
    def finish(self):
        if self.pending:self.hashes.append(hashlib.sha256(self.pending).hexdigest())
        self.pending.clear(); self.f.flush(); os.fsync(self.f.fileno()); self.f.close()
        return dict(dtype=self.dtype.str, count=self.count, blockEntries=BLOCK, hashes=self.hashes)
    def close(self):
        if not self.f.closed:self.f.close()


def ensure(folder, chunk, coefficient, subsets, fallback='', gate=None):
    """Atomic per-chunk layout, safe under concurrent runs and restart."""
    folder=Path(folder); token, identity=signature(chunk, coefficient, subsets, fallback)
    parent=folder/'reconstruction-layout-v62'; parent.mkdir(exist_ok=True)
    target=parent/token
    if (target/'complete.json').is_file():return target, False
    with (parent/(token+'.lock')).open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (target/'complete.json').is_file():return target, False
        # Only remnants belonging to this exact identity, protected by its lock.
        for stale in parent.glob(token+'.tmp-*'):shutil.rmtree(stale)
        temp=parent/(token+'.tmp-'+uuid.uuid4().hex);temp.mkdir()
        writers=[]
        try:
            pairs=identity['pairs']; entries=identity['entries']
            ptr=stream.read_array(folder/'indptr.bin','<u8',pairs+1,gate=gate)
            if (folder/'indptr.bin').stat().st_size != ptr.nbytes or ptr[0]!=0 or ptr[-1]!=entries or np.any(ptr[1:]<ptr[:-1]):
                raise ValueError('Invalid projector row offsets')
            expected=chunk.get('files',{}).get('indptr.bin',{}).get('sha256')
            if expected and hashlib.sha256(ptr.tobytes()).hexdigest()!=expected:raise ValueError('Source pointer checksum mismatch')
            metadata=dict(identity=identity, subsets=[])
            for s in range(subsets):
                rows=np.arange(s,pairs,subsets,dtype=np.int64)
                compact=np.zeros(len(rows)+1,dtype='<u8')
                np.cumsum(ptr[rows+1]-ptr[rows],out=compact[1:])
                p=temp/('%02d-ptr.bin'%s);compact.tofile(p)
                stream.IO_WRITE_BYTES+=compact.nbytes
                with p.open('rb') as f:os.fsync(f.fileno())
                metadata['subsets'].append(dict(pairs=len(rows),entries=int(compact[-1]),ptrSha256=hashlib.sha256(compact.tobytes()).hexdigest()))
                writers.append((Writer(temp/('%02d-voxel.bin'%s),'<u4'),Writer(temp/('%02d-weight.bin'%s),'<f8')))
            with (folder/'voxel.bin').open('rb') as vf, (folder/coefficient).open('rb') as wf:
                if os.fstat(vf.fileno()).st_size!=entries*4 or os.fstat(wf.fileno()).st_size!=entries*8:raise ValueError('Invalid source coefficient file size')
                vh=hashlib.sha256(); wh=hashlib.sha256()
                for start in range(0,entries,BLOCK):
                    n=min(BLOCK,entries-start)
                    with stream.guarded(gate):
                        vox=np.fromfile(vf,dtype='<u4',count=n);w=np.fromfile(wf,dtype='<f8',count=n)
                    if len(vox)!=n or len(w)!=n:raise ValueError('Short source read')
                    stream.IO_READ_BYTES+=n*12;vh.update(vox.tobytes());wh.update(w.tobytes())
                    if not np.all(np.isfinite(w)) or np.any(w<0):raise ValueError('Invalid source coefficients')
                    assignment=(np.searchsorted(ptr,np.arange(start,start+n,dtype=np.uint64),side='right')-1)%subsets
                    with stream.guarded(gate):
                        for s,(vw,ww) in enumerate(writers):
                            mask=assignment==s;vw.write(vox[mask]);ww.write(w[mask])
                for name,h in [('voxel.bin',vh),(coefficient,wh)]:
                    expected=chunk.get('files',{}).get(name,{}).get('sha256')
                    if expected and h.hexdigest()!=expected:raise ValueError('Source coefficient checksum mismatch: '+name)
            for s,(vw,ww) in enumerate(writers):
                with stream.guarded(gate):
                    metadata['subsets'][s].update(voxel=vw.finish(),weight=ww.finish())
                if vw.count!=metadata['subsets'][s]['entries'] or ww.count!=vw.count:raise ValueError('Incomplete prepared geometry')
            with (temp/'complete.json').open('w') as f:
                json.dump(metadata,f,separators=(',',':'));f.flush();os.fsync(f.fileno())
            temp.rename(target)
            return target, True
        finally:
            for pair in writers:
                for writer in pair:writer.close()
            if temp.exists():shutil.rmtree(temp)


class VerifiedSlice(stream.FileSlice):
    """One verified block retained per stream; no full-array mappings."""
    def __init__(self,path,spec,gate=None,owner=None,start=0,count=None):
        super().__init__(path,spec['dtype'],spec['count'] if count is None else count,gate=gate)
        self.spec=spec;self.base=start;self.owner=owner;self.cached_index=None;self.cached=None
    def __getitem__(self,key):
        if not isinstance(key,slice) or key.step not in (None,1):raise ValueError('Expected contiguous slice')
        a,b,_=key.indices(self.count);a+=self.base;b+=self.base
        owner=self.owner or self;out=np.empty(max(0,b-a),dtype=self.dtype);pos=0
        while a<b:
            block=a//BLOCK
            if owner.cached_index!=block:
                n=min(BLOCK,self.spec['count']-block*BLOCK)
                # Read and validate precisely the buffer used by computation.
                data=stream.FileSlice.__getitem__(owner,slice(block*BLOCK,block*BLOCK+n))
                key=(str(self.path),block,self.spec['hashes'][block])
                if key not in VERIFIED_BLOCKS:
                    if hashlib.sha256(memoryview(data).cast('B')).hexdigest()!=self.spec['hashes'][block]:raise ValueError('Prepared geometry checksum mismatch')
                    VERIFIED_BLOCKS.add(key)
                owner.cached=data;owner.cached_index=block
            stop=min(b,(block+1)*BLOCK);n=stop-a
            out[pos:pos+n]=owner.cached[a% BLOCK:a% BLOCK+n];pos+=n;a=stop
        return out
    def subslice(self,start,count):
        return VerifiedSlice(self.path,self.spec,self.gate,self.owner or self,self.base+start,count)
    def close(self):
        super().close();self.cached=None;self.cached_index=None


def records(op, chunk, subsets, subset, offset, measured, background=None, gate=None):
    fallback=hashlib.sha256(json.dumps(op.manifest,sort_keys=True).encode()).hexdigest()
    folder,built=ensure(op.root/chunk['folder'],chunk,op.coefficient_file,subsets,fallback,gate)
    token,identity=signature(chunk,op.coefficient_file,subsets,fallback)
    meta=json.loads((folder/'complete.json').read_text())
    if meta['identity']!=identity or len(meta['subsets'])!=subsets:raise ValueError('Prepared geometry identity mismatch')
    local=(subset-int(offset))%subsets;s=meta['subsets'][local]
    original=np.arange(local,int(chunk['pairs']),subsets,dtype=np.int64)
    y=np.asarray(measured)
    if y.shape!=(int(chunk['pairs']),) or not np.all(np.isfinite(y)) or np.any(y<0):raise ValueError('Invalid measured projection')
    if s['pairs']!=len(original):raise ValueError('Invalid layout row count')
    ptrpath=folder/('%02d-ptr.bin'%local)
    ptr=stream.read_array(ptrpath,'<u8',len(original)+1,gate=gate)
    if ptrpath.stat().st_size!=ptr.nbytes or hashlib.sha256(ptr.tobytes()).hexdigest()!=s['ptrSha256'] or ptr[0]!=0 or ptr[-1]!=s['entries'] or np.any(ptr[1:]<ptr[:-1]):raise ValueError('Invalid prepared pointers/checksum')
    selected=np.flatnonzero(y[original]>0);compact=np.zeros(len(selected)+1,dtype='<u8')
    np.cumsum(ptr[selected+1]-ptr[selected],out=compact[1:])
    files={}
    for key,label,dtype in [('voxel.bin','voxel','<u4'),('length_mm.bin','weight','<f8')]:
        spec=s[label];path=folder/('%02d-%s.bin'%(local,label))
        if spec['dtype']!=dtype or spec['count']!=s['entries'] or spec['blockEntries']!=BLOCK or len(spec['hashes'])!=(s['entries']+BLOCK-1)//BLOCK or path.stat().st_size!=s['entries']*np.dtype(dtype).itemsize:raise ValueError('Invalid prepared coefficient layout')
        files[key]=VerifiedSlice(path,spec,gate)
    info=dict(ptr=ptr,compact=compact,rows=selected,y=y[original[selected]].astype('<f8'),files=files)
    if background is not None:info['background']=background(original[selected])
    c=dict(chunk,pairs=len(original),entries=int(s['entries']))
    stats=dict(layoutsBuilt=int(built),layoutCacheHits=int(not built),packetsBuilt=0,diskCacheHits=int(not built),
               activePairs=len(selected),selectedEntries=int(compact[-1]))
    return stream.batches(c,info),stats
