"""Persistent, checksummed FP64 endpoint-mean blocks (no pickle/mmap).
One atomically published file per fixed ordinal interval, independent of threads.
Each complete block is atomically published under the scanner identity.
"""
import hashlib, json, os, struct, uuid
from pathlib import Path
from plan import digest,atomic
ROOT=Path(__file__).resolve().parent
BLOCK=524288
MAGIC=b'MIP3HPSF'
FLAGS=['-std=c++17','-O3','-march=native','-funroll-loops','-fno-fast-math','-ffp-contract=off','-fPIC','-shared','-fopenmp']
class IntegrityError(ValueError):pass

def jsonbytes(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def arrayhash(a):return hashlib.sha256(memoryview(a).cast('B')).hexdigest()
def identity(plan):
    # The current experiment fixes 16 ordinal partitions. Worker count is not
    # part of the identity; future rank layouts must read these same intervals.
    return dict(contract='miphys-v350-directional-endpoint-means-9x9-cache-v1',geometryManifestSha256=plan['geometryManifestSha256'],responseManifestSha256=plan['responseManifestSha256'],dimensions=plan['dimensions'],incidentPairs=plan['incidentPairs'],ordinalPartitions=plan['nodes'],blockRows=BLOCK,coefficientDtype='<f8',samplesPerPair=16,stencil=[9,9],renormalized=False,endpointProduct='independent means',kernelSha256=digest(ROOT/'directional_9x9.cpp'),lookupSha256=digest(ROOT/'miphys_directional_native_v146.cpp'),compilerFlags=FLAGS)
def intervals(part,block=BLOCK):
    for lo in range(part['lo'],part['hi'],block):yield lo,min(lo+block,part['hi'])
def filename(lo,hi):return 'lor-{:012d}-{:012d}.psf'.format(lo,hi)
def cache_dir(root,plan):return Path(root).resolve()/hashlib.sha256(jsonbytes(identity(plan))).hexdigest()
def check_path(root,plan,runtime,out):
    p=Path(root).resolve()
    for q in (Path(plan['geometry']).resolve(),Path(plan['compact']).resolve().parent,Path(runtime).resolve(),Path(out).resolve()):
        if p==q or q in p.parents or p in q.parents:raise ValueError('Cache root overlaps production input or report directory: '+str(p))
    return p
def _stats(v,rows):
    import numpy as np
    s=np.asarray(v,dtype=np.float64)
    if s.shape!=(8,) or not np.isfinite(s).all() or (s<0).any() or s[7]!=rows or s[1]>s[0]*(1+1e-12):raise IntegrityError('Invalid PSF block statistics')
    return s

def read_header(f):
    h=f.read(16)
    if len(h)!=16 or h[:8]!=MAGIC:raise IntegrityError('Invalid cache magic')
    n=struct.unpack('<Q',h[8:])[0]
    if not 0<n<=65536:raise IntegrityError('Invalid cache header length')
    try:meta=json.loads(f.read(n).decode('utf-8'))
    except (ValueError,UnicodeError) as exc:raise IntegrityError('Invalid cache header') from exc
    if not isinstance(meta,dict):raise IntegrityError('Invalid cache header fields')
    return meta


def sample_block_row(folder, lo, hi, ordinal, left, right):
    """Read two actual cache rows for comparison to the independent oracle."""
    if not lo <= ordinal < hi or left.shape != (1,81) or right.shape != (1,81):
        raise ValueError('Invalid cache row request')
    path = folder / filename(lo, hi)
    stride = 81*8
    side_bytes = (hi-lo)*stride
    with path.open('rb') as f:
        meta = read_header(f)
        for k,v in dict(key=folder.name, lo=lo, hi=hi, payloadBytes=2*side_bytes).items():
            if meta.get(k) != v:
                raise IntegrityError('Cache sample identity mismatch: '+str(path))
        data_start = f.tell()
        if os.fstat(f.fileno()).st_size != data_start + 2*side_bytes:
            raise IntegrityError('Cache sample block length mismatch')
        for side, target in enumerate((left, right)):
            f.seek(data_start + side*side_bytes + (ordinal-lo)*stride)
            if f.readinto(memoryview(target).cast('B')) != stride:
                raise IntegrityError('Short coefficient sample read')
    return dict(file=str(path), block=[lo,hi], row=ordinal-lo, producerSha256=meta['binarySha256'],
                leftPayloadSha256=meta['waSha256'], rightPayloadSha256=meta['wbSha256'])


def read_block(path,lo,hi,pairs,wa,wb,key):
    with Path(path).open('rb') as f:
        meta=read_header(f)
        if not isinstance(meta,dict) or any(meta.get(k)!=v for k,v in dict(key=key,lo=lo,hi=hi,pairSha256=arrayhash(pairs),payloadBytes=wa.nbytes+wb.nbytes).items()):raise IntegrityError('Cache identity or pair hash mismatch')
        if not isinstance(meta.get('binarySha256'),str) or len(meta['binarySha256'])!=64:raise IntegrityError('Missing cache producer provenance')
        try:stats=_stats(meta.get('stats'),hi-lo)
        except (TypeError,ValueError) as exc:raise IntegrityError('Invalid cache statistics') from exc
        if hashlib.sha256(jsonbytes(meta['stats'])).hexdigest()!=meta.get('statsSha256'):raise IntegrityError('Cache statistics checksum mismatch')
        for a,k in ((wa,'waSha256'),(wb,'wbSha256')):
            v=memoryview(a).cast('B');sha=hashlib.sha256()
            for i in range(0,len(v),8*2**20):
                block=v[i:i+8*2**20];off=0
                while off<len(block):
                    got=f.readinto(block[off:])
                    if not got:raise IntegrityError('Truncated cache payload')
                    off+=got
                sha.update(block)
            if sha.hexdigest()!=meta.get(k):raise IntegrityError('PSF payload checksum mismatch')
        if f.read(1):raise IntegrityError('Unexpected trailing cache bytes')
    return stats,meta['binarySha256']

def write_block(path,lo,hi,pairs,wa,wb,key,stats,binary_sha):
    path=Path(path);stats=_stats(stats,hi-lo).tolist();meta=dict(key=key,lo=lo,hi=hi,pairSha256=arrayhash(pairs),payloadBytes=wa.nbytes+wb.nbytes,waSha256=arrayhash(wa),wbSha256=arrayhash(wb),stats=stats,statsSha256=hashlib.sha256(jsonbytes(stats)).hexdigest(),binarySha256=binary_sha);h=jsonbytes(meta)
    temp=path.with_name(path.name+'.pending-'+uuid.uuid4().hex)
    try:
        with temp.open('xb') as f:
            f.write(MAGIC+struct.pack('<Q',len(h))+h)
            for a in (wa,wb):
                v=memoryview(a).cast('B')
                for i in range(0,len(v),8*2**20):f.write(v[i:i+8*2**20])
            f.flush();os.fsync(f.fileno())
        os.replace(str(temp),str(path))
        # The file is fully written and synced before atomic publication.
        # Sync the containing directory as well; failures are not ignored.
        fd=os.open(str(path.parent),os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if temp.exists():temp.unlink()


def existing_cache(root,plan,runtime,out):
    """Read-only preflight. No lease or pending cleanup; committed blocks only."""
    root=check_path(root,plan,runtime,out);p=cache_dir(root,plan)
    if not p.is_dir() or json.loads((p/'identity.json').read_text())!=identity(plan):raise IntegrityError('Existing cache identity mismatch: '+str(p))
    blocks=0;missing=[]
    for part in plan['parts']:
        for lo,hi in intervals(part):
            f=p/filename(lo,hi);n=(hi-lo)*81*2*8;blocks+=1
            if not f.is_file() or not n<f.stat().st_size<=n+65536:missing.append(f.name)
    atomic(Path(out)/'cache-plan.json',dict(path=str(p),identity=identity(plan),readOnly=True,blocks=blocks,missing=missing,totalPayloadBytes=plan['incidentPairs']*81*2*8))
    if missing:raise IntegrityError('Existing cache incomplete: {} missing or size-invalid blocks'.format(len(missing)))
    print('Read-only cache: {} | {} blocks present; every payload checksum verified during rank load'.format(p,blocks),flush=True)
    return p
