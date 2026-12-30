import hashlib,json,struct,time,zlib
import numpy as np
ARRAY_CAP=128_000_000
BLOCK_CAP=256_000_000
GEOMETRY=("a","b","weight","enter","leave","trans")

def legacy_pack(arrays):
    start=time.perf_counter();meta={};data=[];offset=0;raw_bytes=0
    for name,value in arrays.items():
        a=np.ascontiguousarray(value);raw=memoryview(a).cast('B').tobytes();raw_bytes+=len(raw)
        if len(raw)>ARRAY_CAP or raw_bytes>BLOCK_CAP:raise MemoryError('Recipe block exceeds its RAM bound')
        # Byte shuffle is a reversible permutation, not quantization.
        shuffled=np.frombuffer(raw,dtype='u1').reshape(-1,a.dtype.itemsize).T.copy().tobytes()
        payload=zlib.compress(shuffled,1)
        meta[name]=dict(dtype=a.dtype.str,shape=list(a.shape),rawBytes=len(raw),offset=offset,bytes=len(payload),sha256=hashlib.sha256(raw).hexdigest())
        offset+=len(payload);data.append(payload)
    header=json.dumps(dict(contract='compact-recipe-v230',arrays=meta),separators=(',',':')).encode()
    blob=struct.pack('<Q',len(header))+header+b''.join(data)
    return blob,dict(seconds=time.perf_counter()-start,rawBytes=raw_bytes,packedBytes=len(blob),
        bytesByArray={n:{'raw':m['rawBytes'],'packed':m['bytes']} for n,m in meta.items()})


def legacy_unpack(blob):
    if len(blob)<8 or len(blob)>BLOCK_CAP:raise ValueError('Invalid packed block length')
    size=struct.unpack('<Q',blob[:8])[0]
    if size>65536 or size>len(blob)-8:raise ValueError('Invalid recipe header')
    meta=json.loads(blob[8:8+size]);base=8+size;arrays={};total=0
    if meta.get('contract')!='compact-recipe-v230' or set(meta['arrays'])!=set(GEOMETRY)|{'ltag','lcoord','rtag','rcoord'}:raise ValueError('Invalid recipe contract/arrays')
    for name,m in meta['arrays'].items():
        dt=np.dtype(m['dtype']);shape=m['shape']
        if dt.str not in ('<f8','<u8') or not 1<=len(shape)<=2 or any(type(n)!=int or n<0 for n in shape):raise ValueError('Invalid recipe array type/shape')
        count=1
        for n in shape:count*=n
        total+=m['rawBytes']
        if count*dt.itemsize!=m['rawBytes'] or not 0<=m['rawBytes']<=ARRAY_CAP or total>BLOCK_CAP:raise ValueError('Invalid decompression bound')
        offset,length=m['offset'],m['bytes']
        if type(offset)!=int or type(length)!=int or offset<0 or length<0 or base+offset+length>len(blob):raise ValueError('Invalid compressed array span')
        obj=zlib.decompressobj();raw=obj.decompress(blob[base+offset:base+offset+length],m['rawBytes']+1)
        if len(raw)!=m['rawBytes'] or not obj.eof or obj.unused_data or obj.unconsumed_tail:raise ValueError('Invalid compressed array')
        raw=np.frombuffer(raw,dtype='u1').reshape(dt.itemsize,-1).T.copy().tobytes()
        if hashlib.sha256(raw).hexdigest()!=m['sha256']:raise ValueError('Recipe checksum mismatch')
        arrays[name]=np.frombuffer(raw,dtype=dt).reshape(shape)
    return arrays


"""Lossless lane/XOR predictor experiment. Always falls back to the smaller legacy frame."""
import hashlib,json,struct,time,zlib
import numpy as np

LANES={'a':3,'b':3,'lcoord':2,'rcoord':2}

def pack(arrays):
    start=time.perf_counter();legacy,old=legacy_pack(arrays)
    n=struct.unpack('<Q',legacy[:8])[0];metadata=json.loads(legacy[8:8+n]);base=8+n
    meta={};pieces=[];offset=0;candidate_counts={}
    for name,value in arrays.items():
        a=np.ascontiguousarray(value);m=metadata['arrays'][name];old_payload=legacy[base+m['offset']:base+m['offset']+m['bytes']]
        lanes=LANES.get(name,1)
        if a.size%lanes:raise ValueError('Invalid component lanes')
        words=a.view('<u8').reshape(-1,lanes).T.copy()
        predicted=words.copy();predicted[:,1:]=np.bitwise_xor(words[:,1:],words[:,:-1])
        shuffled=predicted.ravel().view('u1').reshape(-1,8).T.copy().tobytes()
        candidate=zlib.compress(shuffled,1);candidate_counts[name]=len(candidate)
        payload=candidate if len(candidate)<len(old_payload) else old_payload
        codec='lane-xor' if len(candidate)<len(old_payload) else 'shuffle'
        meta[name]={**m,'offset':offset,'bytes':len(payload),'codec':codec,'lanes':lanes};pieces.append(payload);offset+=len(payload)
    header=json.dumps(dict(contract='compact-recipe-v234',arrays=meta),separators=(',',':')).encode()
    new=struct.pack('<Q',len(header))+header+b''.join(pieces)
    if len(new)>=len(legacy):blob=legacy;selected=metadata['arrays'];contract='compact-recipe-v230'
    else:blob=new;selected=meta;contract='compact-recipe-v234'
    return blob,dict(seconds=time.perf_counter()-start,rawBytes=old['rawBytes'],packedBytes=len(blob),baselinePackedBytes=len(legacy),baselinePackingSeconds=old['seconds'],selectedFormat=contract,
        bytesByArray={name:dict(raw=m['rawBytes'],packed=m['bytes'],legacyPacked=metadata['arrays'][name]['bytes'],xorCandidate=candidate_counts[name],codec=m.get('codec','shuffle')) for name,m in selected.items()},
        scope='Tries original byte-shuffle/zlib and reversible per-component uint64 XOR followed by byte-shuffle/zlib. Selects smaller array payloads, then falls back to the entire legacy frame unless total bytes including metadata improve. Both encoding trials included in packing time. No floating-point arithmetic or quantization.')

def unpack(blob):
    if not 8<=len(blob)<=BLOCK_CAP:raise ValueError('Invalid packed block length')
    n=struct.unpack('<Q',blob[:8])[0]
    if not 0<n<=65536 or n>len(blob)-8:raise ValueError('Invalid recipe header')
    doc=json.loads(blob[8:8+n]);base=8+n
    if doc.get('contract')=='compact-recipe-v230':return legacy_unpack(blob)
    if doc.get('contract')!='compact-recipe-v234' or set(doc['arrays'])!=set(GEOMETRY)|{'ltag','lcoord','rtag','rcoord'}:raise ValueError('Invalid recipe contract/arrays')
    result={};total=0
    for name,m in doc['arrays'].items():
        dt=np.dtype(m['dtype']);shape=m['shape'];lanes=m.get('lanes');codec=m.get('codec')
        if dt.str not in ('<f8','<u8') or not 1<=len(shape)<=2 or any(type(x)!=int or x<0 for x in shape):raise ValueError('Invalid recipe type/shape')
        count=1
        for x in shape:count*=x
        rawsize=m['rawBytes'];total+=rawsize
        if count*8!=rawsize or not 0<=rawsize<=ARRAY_CAP or total>BLOCK_CAP:raise ValueError('Invalid decompression bound')
        if lanes!=LANES.get(name,1) or count%lanes or codec not in ('shuffle','lane-xor'):raise ValueError('Invalid lossless predictor')
        offset,length=m['offset'],m['bytes']
        if type(offset)!=int or type(length)!=int or offset<0 or length<0 or base+offset+length>len(blob):raise ValueError('Invalid compressed span')
        obj=zlib.decompressobj();data=obj.decompress(blob[base+offset:base+offset+length],rawsize+1)
        if len(data)!=rawsize or not obj.eof or obj.unused_data or obj.unconsumed_tail:raise ValueError('Invalid compressed array')
        words=np.frombuffer(data,dtype='u1').reshape(8,-1).T.copy().reshape(-1).view('<u8')
        if codec=='lane-xor':words=np.bitwise_xor.accumulate(words.reshape(lanes,-1),axis=1).T.copy().reshape(-1)
        raw=words.tobytes()
        if hashlib.sha256(raw).hexdigest()!=m['sha256']:raise ValueError('Recipe checksum mismatch')
        result[name]=np.frombuffer(raw,dtype=dt).reshape(shape)
    return result
