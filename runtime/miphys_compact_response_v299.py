"""Shared detector tables for R(Gx), with bounded in-memory R / R.T evaluation.
No incident-pair response matrix is stored. Acquisition wiring is a separate release.
"""
import ctypes as C
import hashlib,json,os,shutil,time
from pathlib import Path
import numpy as np
from miphys_projector_v2 import digest
from miphys_response_v285 import ResponseBuilder
from miphys_directional_native_v146 import FastTable

CONTRACT='miphys-compact-response-v299'
BUDGET=512*2**20
MIN_FREE=2*2**30
DTYPES={'polar':'<f8','azimuth':'<f8','table_ptr':'<u8','offsets':'<i4','probabilities':'<f8','face_normals':'<f8','crystal_size':'<f8','blocks':'<i8','nodes':'<f8','normals':'<f8','weights':'<f8'}

def write_bytes(path,raw):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Includes existing files plus the temporary replacement. No growth by pair count.
    used=sum(p.stat().st_size for p in path.parent.iterdir() if p.is_file())
    if used+len(raw)>BUDGET:raise RuntimeError('Compact response exceeds 512 MiB artifact budget; stopped before writing')
    if shutil.disk_usage(path.parent).free<MIN_FREE+len(raw):raise RuntimeError('Less than 2 GiB free for compact response; stopped before writing')
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def write_json(path,value):write_bytes(path,(json.dumps(value,allow_nan=False,indent=2)+'\n').encode())

def export_tables(inputs,builder,folder):
    import io
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);t=builder.table
    arrays=dict(polar=t.p,azimuth=t.a,table_ptr=t.ptr,offsets=t.delta,probabilities=t.prob,face_normals=t.normals,
      crystal_size=inputs['geometry']['crystalSizeMm'],blocks=builder.blocks,nodes=inputs['nodes'],normals=inputs['normals'],weights=inputs['weights'])
    estimate=sum(np.asarray(v,dtype=DTYPES[k]).nbytes+4096 for k,v in arrays.items())+2**20
    if estimate>BUDGET:raise RuntimeError('Compact response exceeds 512 MiB artifact budget')
    files={}
    for name,value in arrays.items():
        a=np.ascontiguousarray(value,dtype=DTYPES[name]);buffer=io.BytesIO();np.save(buffer,a,allow_pickle=False)
        filename=name+'.npy';write_bytes(folder/filename,buffer.getvalue())
        files[filename]=dict(bytes=buffer.tell(),sha256=hashlib.sha256(buffer.getbuffer()).hexdigest(),dtype=DTYPES[name],shape=list(a.shape))
    core=dict(contract=CONTRACT,identity=inputs['identity'],geometryKey=inputs['manifest']['key'],
      dimensions=dict(faces=t.nf,tangential=t.nt,axial=t.nz,entryGrid=t.grid),files=files,
      formula='R[m,p] = sum_s w_s P(mA|pA,s) P(mB|pB,s)',coefficientDtype='float64-le',samplesPerPair=16,
      runtimeSha256=digest(Path(__file__)),pairCount=sum(ch['pairs'] for ch in inputs['manifest']['chunks']),
      expandedPayloadBytesWritten=0,productionReady=False)
    core['key']=hashlib.sha256(json.dumps(core,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write_json(folder/'manifest.json',core);return core

def load_tables(folder):
    folder=Path(folder);m=json.loads((folder/'manifest.json').read_text())
    if m.get('contract')!=CONTRACT or m.get('productionReady') is not False:raise ValueError('Unsupported compact response contract')
    core={k:v for k,v in m.items() if k!='key'}
    if hashlib.sha256(json.dumps(core,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=m.get('key'):raise ValueError('Compact identity checksum mismatch')
    if m.get('runtimeSha256')!=digest(Path(__file__)):raise ValueError('Compact response runtime changed; prepare again')
    if set(m['files'])!={name+'.npy' for name in DTYPES}:raise ValueError('Unexpected compact table files')
    if sum(f['bytes'] for f in m['files'].values())>BUDGET:raise ValueError('Compact table size limit exceeded')
    a={}
    for name,dt in DTYPES.items():
        p=folder/(name+'.npy');f=m['files'][p.name]
        import io
        if p.is_symlink():raise ValueError('Unexpected table symlink')
        raw=p.read_bytes()
        if len(raw)!=f['bytes'] or hashlib.sha256(raw).hexdigest()!=f['sha256']:raise ValueError('Compact table checksum/size mismatch: '+name)
        v=np.load(io.BytesIO(raw),allow_pickle=False)
        if v.dtype!=np.dtype(dt) or list(v.shape)!=f['shape'] or not v.flags.c_contiguous:raise ValueError('Compact array layout mismatch')
        if v.dtype.kind=='f' and not np.isfinite(v).all():raise ValueError('Nonfinite compact table')
        a[name]=v
    d=m['dimensions'];nf,nt,nz,g=(d[k] for k in ('faces','tangential','axial','entryGrid'))
    if any(type(x)is not int or x<1 for x in (nf,nt,nz,g)) or g>5:raise ValueError('Invalid compact dimensions')
    n=nf*nt*nz;p=a['polar'];az=a['azimuth'];ptr=a['table_ptr'];pr=a['probabilities'];off=a['offsets']
    if p.ndim!=1 or az.ndim!=1 or len(p)<2 or p[0]!=0 or p[-1]>75 or np.any(np.diff(p)<=0) or len(az)<3 or az[0]<0 or az[-1]>=360 or np.any(np.diff(az)<=0) or np.max(np.diff(np.r_[az,az[0]+360]))>180:raise ValueError('Invalid compact angular axes')
    cells=nt*nz*g*g*(1+(len(p)-1)*len(az))
    if ptr.shape!=(cells+1,) or pr.ndim!=1 or ptr[0]!=0 or ptr[-1]!=len(pr) or np.any(ptr[1:]<ptr[:-1]) or np.any(np.diff(ptr)>256) or off.shape!=(len(pr),3):raise ValueError('Invalid compact CSR')
    if np.any(pr<=0) or np.any(pr>1):raise ValueError('Invalid compact probabilities')
    if a['blocks'].shape!=(n,) or not np.array_equal(a['blocks'],np.repeat(np.arange(nf),nt*nz)):raise ValueError('Compact detector order mismatch')
    if a['face_normals'].shape!=(nf,3) or a['nodes'].shape!=(n,4,3) or a['normals'].shape!=(n,3) or a['crystal_size'].shape!=(3,) or np.any(a['crystal_size']<=0):raise ValueError('Invalid compact geometry arrays')
    if not np.array_equal(a['normals'],a['face_normals'][a['blocks']]) or not np.array_equal(a['weights'],np.full(16,1/16)):raise ValueError('Compact quadrature mismatch')
    # Check every source cell, including cells outside the sampled projector rows.
    angles=1+(len(p)-1)*len(az)
    for cell in range(cells):
        start,end=int(ptr[cell]),int(ptr[cell+1]);o=off[start:end];pos=cell//(g*g*angles);t,z=divmod(pos,nz)
        if pr[start:end].sum()>1+1e-12 or np.any(o[:,0]<0) or np.any(o[:,0]>=nf) or np.any(t+o[:,1]<0) or np.any(t+o[:,1]>=nt) or np.any(z+o[:,2]<0) or np.any(z+o[:,2]>=nz):raise ValueError('Invalid compact cell mass/offsets')
        if len(np.unique(o,axis=0))!=len(o):raise ValueError('Duplicate compact outcomes')
    return m,a

class CompactResponse(ResponseBuilder):
    """Reconstruct endpoint interpolation on demand; pair outcomes live only in RAM."""
    def __init__(self,folder,native_cache):
        from miphys_native_runtime_v212 import prepare_spec
        self.manifest,a=load_tables(folder);d=self.manifest['dimensions'];t=FastTable.__new__(FastTable)
        t.nf=d['faces'];t.nt=d['tangential'];t.nz=d['axial'];t.grid=d['entryGrid']
        t.p=a['polar'];t.a=a['azimuth'];t.ptr=a['table_ptr'];t.delta=a['offsets'];t.prob=a['probabilities'];t.normals=a['face_normals'];t.size=np.ascontiguousarray(a['crystal_size'][:2]);t.blocks=a['blocks'];t.maximum=max(1,4*int(np.max(np.diff(t.ptr))))
        self.lookup_lib=C.CDLL(prepare_spec(native_cache,'response'));t.fn=self.lookup_lib.directional_lookup
        t.fn.argtypes=[C.c_int]*8+[C.c_void_p]*14+[C.c_int];t.fn.restype=C.c_int
        self.table=t;self.blocks=a['blocks'];self.inputs=dict(nodes=a['nodes'],normals=a['normals'],weights=a['weights'])
        self.lib=C.CDLL(prepare_spec(native_cache,'pair-response285'));self.fn=self.lib.fold285
        self.fn.argtypes=[C.c_int,C.c_int,C.c_uint64,C.c_uint64]+[C.c_void_p]*14+[C.c_int];self.fn.restype=C.c_int
        self.entry=np.array([(u,v) for u in (-1,1) for v in (-1,1)])*t.size/(2*np.sqrt(3));self.capacity=1_000_000

    def apply(self,pairs,values,measured_keys,transpose=False):
        """Bounded reference consumer for integration tests; no response disk cache.
        Caller supplies the measured domain; this does not discover a global domain.
        """
        pairs=np.asarray(pairs,dtype='<u4').reshape(-1,2);keys=np.asarray(measured_keys,dtype='<u8');v=np.asarray(values,dtype='<f8')
        if keys.ndim!=1 or np.any(keys[1:]<=keys[:-1]) or v.shape!=((len(keys) if transpose else len(pairs)),) or not np.isfinite(v).all():raise ValueError('Invalid response domain/vector')
        out=np.zeros(len(pairs) if transpose else len(keys),dtype='<f8')
        for first,data in self.batches(pairs):
            dest=data['measured_pair_keys.bin'];where=np.searchsorted(keys,dest)
            if np.any(where>=len(keys)) or not np.array_equal(keys[where],dest):raise ValueError('Measured routing omits response destinations')
            rows=np.repeat(np.arange(len(data['accepted.bin'])),np.diff(data['indptr.bin']).astype(int))+first
            np.add.at(out,rows if transpose else where,data['probability.bin']*v[where if transpose else rows])
        return out

def verify(root):
    root=Path(root);folder=root/'compact-response';marker=json.loads((folder/'complete.json').read_text());report=json.loads((folder/'verification.json').read_text());m,a=load_tables(folder)
    if marker.get('contract')!=CONTRACT or marker.get('manifestSha256')!=digest(folder/'manifest.json') or marker.get('reportSha256')!=digest(folder/'verification.json'):raise ValueError('Compact completion checksum mismatch')
    if report.get('key')!=m['key'] or report.get('identity')!=m['identity'] or report.get('prepared') is not True or report.get('productionReady') is not False:raise ValueError('Compact completion identity mismatch')
    request=json.loads((root/'request.json').read_text())
    if request.get('compactResponseV299') is not True or m['identity']['geometryManifestSha256']!=request['geometryManifestSha256'] or m['identity']['modelSha256']!=request['empiricalDetectorModel']['sha256']:raise ValueError('Compact frozen source mismatch')
    if digest(Path(request['cache'])/'manifest.json')!=m['identity']['geometryManifestSha256']:raise ValueError('Source projector changed')
    return dict(prepared=True,productionReady=False,report=report)
