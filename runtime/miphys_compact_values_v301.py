"""Lossless compression of compact-consumer projection vectors (not weights)."""
import hashlib,io,struct,zlib
import numpy as np
MAGIC=b'MIPH301V';HEADER=struct.Struct('<8sQ32s');LIMIT=16*2**30

def encode(value):
    value=np.asarray(value)
    if value.dtype.hasobject:raise ValueError('Numeric compact projection required')
    f=io.BytesIO();np.save(f,value,allow_pickle=False);raw=f.getvalue()
    if len(raw)>LIMIT:raise MemoryError('Compact projection vector exceeds bounded codec limit')
    payload=zlib.compress(raw,1)
    return np.frombuffer(HEADER.pack(MAGIC,len(raw),hashlib.sha256(raw).digest())+payload,dtype='u1')

def decode(value):
    if not isinstance(value,np.ndarray) or value.dtype!=np.dtype('u1') or value.ndim!=1 or value.size<8 or value[:8].tobytes()!=MAGIC:return value
    if value.size<HEADER.size:raise ValueError('Truncated compact projection')
    _,size,sha=HEADER.unpack(value[:HEADER.size].tobytes())
    if size>LIMIT:raise ValueError('Compact projection exceeds codec limit')
    d=zlib.decompressobj();raw=d.decompress(memoryview(value)[HEADER.size:],size+1)
    if len(raw)!=size or not d.eof or d.unused_data or d.unconsumed_tail or hashlib.sha256(raw).digest()!=sha:raise ValueError('Compact projection checksum/length mismatch')
    return np.load(io.BytesIO(raw),allow_pickle=False)
