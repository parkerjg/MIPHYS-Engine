#!/usr/bin/env python3
"""Use a full-axial native cache without ray tracing. Arrays are Z,Y,X activity density.
Forward/backprojection keep detector pairs separate. Thick-voxel lengths are SUMS.
Axial selection starts at a native plane boundary; missing volume is assumed zero.
CLI: python miphys_cached_projector.py --help
"""
import argparse,json,math
from contextlib import contextmanager
from pathlib import Path
import numpy as np

class CachedProjector:
    def __init__(self,cache,slice_mm=None,start_native=0,slices=None,block_entries=1000000,response='lengths',allow_merged_v2=False):
        self.root=Path(cache);self.manifest=json.loads((self.root/'manifest.json').read_text())
        if self.manifest.get('status')!='complete':raise ValueError('Only complete caches can be used')
        c=self.manifest['configuration']
        if c.get('projectorVersion')==2 and not allow_merged_v2:raise ValueError('Projector v2 step 1 is verified geometry; use the v2 post-projection response pipeline after steps 2 and 3')
        if c.get('projectorVersion')==2 and response!='geometric-density-v1':raise ValueError('V2 coefficients are probabilities, not lengths')
        if response not in ('lengths','geometric-density-v1'):raise ValueError('Unknown projector response')
        angular=self.manifest.get('nonCollinearityOperator')
        if angular and response!='geometric-density-v1':raise ValueError('Angular coefficients are probabilities, not chord lengths')
        self.response=response;self.coefficient_file='length_mm.bin';self.coefficient_scale=1.
        if response=='geometric-density-v1':
            model=self.manifest.get('geometricResponse',{})
            geometry=self.manifest['configuration'].get('detectorGeometry','center-ray')
            contracts={'center-ray':'miphys-center-ray-geometric-probability-v1','finite-face-gauss2':'miphys-finite-face-geometric-probability-v1'}
            if c.get('endpointPsf') is not None:
                from miphys_endpoint_psf_v92 import metadata
                expected=metadata(c['endpointPsf'])
                if geometry!='finite-face-gauss2' or (not angular and model!=expected) or any(model.get(k)!=expected[k] for k in ('endpointResponse','raysPerPair','quadrature')):raise ValueError('Endpoint response metadata mismatch')
                contracts['finite-face-gauss2']='miphys-endpoint-psf-geometric-probability-v92'
            if angular:
                if angular.get('contract')!='miphys-material-acollinearity-v75' or angular.get('pairOrder')!='all-scanner-admitted-i-j-v75':raise ValueError('Unknown material angular operator')
                contracts={k:'miphys-angular-geometric-probability-v75' for k in contracts}
            if self.manifest.get('directionalDetectorOperator'):
                contracts[geometry]='miphys-directional-projector-v111'
            if c.get('projectorVersion')==2:contracts[geometry]='miphys-merged-geometric-probability-v2'
            if geometry not in contracts or model.get('contract')!=contracts[geometry] or model.get('file')!='geometric_probability.bin':raise ValueError('Geometric probability projector required; model/configuration mismatch')
            if c.get('projectorVersion')!=2 and not self.manifest.get('directionalDetectorOperator') and geometry=='finite-face-gauss2' and c.get('endpointPsf') is None and (model.get('raysPerPair')!=16 or model.get('normalizedRayWeight')!=0.0625):raise ValueError('Invalid finite-detector quadrature metadata')
            self.coefficient_file='geometric_probability.bin'
            self.coefficient_scale=float(np.prod(np.asarray(c['fovMm'])/np.asarray(c['grid'])))
            if not math.isfinite(self.coefficient_scale) or self.coefficient_scale<=0:raise ValueError('Invalid voxel volume')
        if c.get('cachePolicy')!='full-axial-native-v2':raise ValueError('Requires a full-axial native v2 cache; legacy partial coverage is not silently reused')
        self.native=float(c['nativeSliceMm']);thickness=self.native if slice_mm is None else float(slice_mm)
        ratio=thickness/self.native
        if not math.isfinite(ratio) or ratio<1 or not math.isclose(ratio,round(ratio),rel_tol=0,abs_tol=1e-8):raise ValueError('Slice thickness must be a positive integer multiple of native thickness. Build another cache for a finer spacing.')
        self.factor=round(ratio);self.nx,self.ny,self.nz=map(int,c['grid'])
        if isinstance(start_native,bool) or int(start_native)!=start_native or not 0<=start_native<self.nz:raise ValueError('Invalid first native plane')
        self.start=int(start_native);remaining=self.nz-self.start
        if slices is None:
            if remaining%self.factor:raise ValueError('Full coverage is not divisible by thickness. Specify slices explicitly; edge planes must not be silently dropped.')
            slices=remaining//self.factor
        if isinstance(slices,bool) or int(slices)!=slices or slices<1 or self.start+int(slices)*self.factor>self.nz:raise ValueError('Requested slices exceed the cache axial coverage')
        self.shape=(int(slices),self.ny,self.nx);self.stop=self.start+self.shape[0]*self.factor
        self.block=int(block_entries)
        if self.block<1:raise ValueError('block_entries must be positive')
        self.chunks=self.manifest['chunks']
        storage=self.manifest.get('directionalDetectorOperator',{}).get('storage')
        self.factorized=storage in ('directional-factorized-f64-v140','directional-scanner-f64-v141','directional-regenerated-f64-v142','directional-regenerated-angular-f64-v143')
        if self.factorized and (response!='geometric-density-v1' or any(c.get('factorized',{}).get('format')!=storage for c in self.chunks)):
            raise ValueError('Invalid packed directional cache')
        if self.manifest.get('directionalPatientAttenuation') and storage not in ('directional-regenerated-f64-v142','directional-regenerated-angular-f64-v143') and (storage!='directional-scanner-f64-v141' or any('patientTransmission' not in c for c in self.chunks)):
            raise ValueError('Incomplete directional patient attenuation cache')
        if storage in ('directional-regenerated-f64-v142','directional-regenerated-angular-f64-v143'):
            from miphys_directional_compact_v142 import load_state
            load_state(self)
        self.origin=float(c['axialOriginMm'])+self.start*self.native
        self.slice_mm=thickness
    @staticmethod
    def chunk_bytes(chunk):
        if 'factorized' in chunk:return chunk['factorized']['bytes']+chunk['factorized']['pairCount']*8
        return 12*int(chunk['entries'])+8*(int(chunk['pairs'])+1)
    @contextmanager
    def resident_chunk(self,chunk):
        """Sequential reads once; both projector passes reuse these exact arrays."""
        if self.factorized:
            yield
            return
        arrays={}
        for name,dtype,count in [('indptr.bin','<u8',int(chunk['pairs'])+1),
                                 ('voxel.bin','<u4',int(chunk['entries'])),
                                 ('length_mm.bin','<f8',int(chunk['entries']))]:
            path=self.root/chunk['folder']/(self.coefficient_file if name=='length_mm.bin' else name)
            with path.open('rb') as f:
                import os
                if os.fstat(f.fileno()).st_size!=count*np.dtype(dtype).itemsize:
                    raise ValueError('Corrupt cache file: '+str(path))
                arrays[name]=np.fromfile(f,dtype=dtype,count=count)
                if len(arrays[name])!=count:raise ValueError('Short cache read: '+str(path))
        self._resident=(chunk['folder'],arrays)
        try:yield
        finally:self._resident=None
    def positive_chunk(self, chunk, measured):
        """Read exact rows with y>0; retain full native voxel indices and float64 weights."""
        y=np.asarray(measured)
        if y.shape!=(int(chunk['pairs']),) or not np.all(np.isfinite(y)) or np.any(y<0):
            raise ValueError('Projection must contain finite nonnegative counts in cache pair order')
        selected=np.flatnonzero(y>0)
        if self.factorized:
            return dict(chunk=dict(chunk,pairs=len(selected),_selectedRows=selected),arrays={},y=y[selected].astype(float),readBytes=0)
        compact=dict(chunk,pairs=len(selected),entries=0)
        arrays={'indptr.bin':np.zeros(len(selected)+1,dtype='<u8'),
                'voxel.bin':np.empty(0,dtype='<u4'),'length_mm.bin':np.empty(0,dtype='<f8')}
        data={'chunk':compact,'arrays':arrays,'y':y[selected].astype(float),'readBytes':0}
        if not len(selected):return data
        import os
        def read_array(name,dtype,count):
            path=self.root/chunk['folder']/(self.coefficient_file if name=='length_mm.bin' else name)
            with path.open('rb') as f:
                if os.fstat(f.fileno()).st_size!=count*np.dtype(dtype).itemsize:raise ValueError('Corrupt cache file: '+str(path))
                a=np.fromfile(f,dtype=dtype,count=count)
                if len(a)!=count:raise ValueError('Short cache read: '+str(path))
                return a
        ptr=read_array('indptr.bin','<u8',int(chunk['pairs'])+1)
        if ptr[0]!=0 or ptr[-1]!=int(chunk['entries']) or np.any(ptr[1:]<ptr[:-1]):
            raise ValueError('Invalid cache row offsets')
        starts=ptr[selected];ends=ptr[selected+1];sizes=ends-starts
        offsets=np.zeros(len(selected)+1,dtype='<u8');np.cumsum(sizes,out=offsets[1:])
        count=int(offsets[-1]);compact['entries']=count;arrays['indptr.bin']=offsets
        arrays['voxel.bin']=np.empty(count,dtype='<u4');arrays['length_mm.bin']=np.empty(count,dtype='<f8')
        # Merge nearby reads, limiting over-read and avoiding thousands of tiny seeks.
        spans=[];active=np.flatnonzero(sizes)
        for row in active:
            first,last=int(starts[row]),int(ends[row])
            if spans and first-spans[-1][1]<=4096 and last-spans[-1][0]<=524288:
                spans[-1][1]=last;spans[-1][2].append(int(row))
            else:spans.append([first,last,[int(row)]])
        data['readBytes']=ptr.nbytes
        for name,dtype in [('voxel.bin','<u4'),('length_mm.bin','<f8')]:
            path=self.root/chunk['folder']/(self.coefficient_file if name=='length_mm.bin' else name);itemsize=np.dtype(dtype).itemsize
            with path.open('rb') as f:
                if os.fstat(f.fileno()).st_size!=int(chunk['entries'])*itemsize:raise ValueError('Corrupt cache file: '+str(path))
                for first,last,rows in spans:
                    f.seek(first*itemsize);block=np.fromfile(f,dtype=dtype,count=last-first)
                    if len(block)!=last-first:raise ValueError('Short cache read: '+str(path))
                    data['readBytes']+=block.nbytes
                    for row in rows:
                        arrays[name][int(offsets[row]):int(offsets[row+1])]=block[int(starts[row])-first:int(ends[row])-first]
        if np.any(arrays['voxel.bin']>=self.nx*self.ny*self.nz) or not np.all(np.isfinite(arrays['length_mm.bin'])) or np.any(arrays['length_mm.bin']<0):
            raise ValueError('Invalid selected geometry entries')
        return data
    @staticmethod
    def positive_bytes(data):
        return sum(a.nbytes for a in data['arrays'].values())+data['y'].nbytes+data.get('backgroundOverFactor',np.empty(0)).nbytes
    def positive_back_update(self, image, data, out):
        if not len(data['y']):return
        self._resident=(data['chunk']['folder'],data['arrays'])
        try:
            pred=self.forward_chunk(image,data['chunk'])
            pred=pred+data.get('backgroundOverFactor',0.)
            if np.any(pred<=0):raise ValueError('Positive data outside selected reconstruction support; reconstruct full coverage')
            self.back_chunk(data['y']/pred,data['chunk'],out)
        finally:self._resident=None
    def _array(self,chunk,name,dtype,count):
        resident=getattr(self,'_resident',None)
        if resident is not None and resident[0]==chunk['folder']:
            return resident[1][name]
        p=self.root/chunk['folder']/(self.coefficient_file if name=='length_mm.bin' else name)
        # The reader validates sizes, the builder/resumer also validates SHA256.
        if p.stat().st_size!=count*np.dtype(dtype).itemsize:raise ValueError('Corrupt cache file: '+str(p))
        return np.memmap(p,dtype=dtype,mode='r',shape=(count,)) if count else np.empty(0,dtype=dtype)
    def blocks(self,chunk):
        if self.factorized:
            from miphys_directional_packed_v140 import expanded_blocks
            yield from expanded_blocks(self,chunk)
            return
        n=int(chunk['entries']);ptr=self._array(chunk,'indptr.bin','<u8',int(chunk['pairs'])+1)
        vox=self._array(chunk,'voxel.bin','<u4',n);length=self._array(chunk,'length_mm.bin','<f8',n)
        if ptr[0]!=0 or ptr[-1]!=n:raise ValueError('Invalid cache row offsets')
        plane=self.nx*self.ny
        for first in range(0,n,self.block):
            last=min(n,first+self.block);v=np.asarray(vox[first:last],dtype=np.int64)
            if np.any(v<0) or np.any(v>=self.nx*self.ny*self.nz):raise ValueError('Invalid projector voxel index')
            z=v//plane
            raw_weights=np.asarray(length[first:last])
            if not np.all(np.isfinite(raw_weights)) or np.any(raw_weights<0) or (self.response!='lengths' and np.any(raw_weights>1)):raise ValueError('Invalid projector coefficient')
            keep=(z>=self.start)&(z<self.stop)
            if not keep.any():continue
            rows=np.searchsorted(ptr,np.arange(first,last,dtype=np.uint64),side='right')-1
            coarse=((z[keep]-self.start)//self.factor)*plane+v[keep]%plane
            w=raw_weights[keep]
            yield rows[keep],coarse,w*self.coefficient_scale
    def forward_chunk(self,image,chunk):
        if self.factorized:
            from miphys_directional_projector_v149 import project
            return project(self,chunk,image=image)
        x=np.asarray(image,dtype=float)
        if x.shape!=self.shape:raise ValueError('Image must have shape Z,Y,X '+str(self.shape))
        out=np.zeros(int(chunk['pairs']),dtype=float);x=x.ravel()
        for row,col,w in self.blocks(chunk):np.add.at(out,row,w*x[col])
        return out
    def back_chunk(self,values,chunk,out=None):
        if self.factorized:
            from miphys_directional_projector_v149 import project
            return project(self,chunk,values=values,out=out)
        y=np.asarray(values,dtype=float)
        if y.shape!=(int(chunk['pairs']),):raise ValueError('Projection row count does not match cache')
        if out is None:out=np.zeros(self.shape,dtype=float)
        if out.shape!=self.shape or not out.flags.c_contiguous:raise ValueError('Backprojection output shape/layout mismatch')
        for row,col,w in self.blocks(chunk):np.add.at(out.ravel(),col,w*y[row])
        return out
    def forward_sensitivity_chunk(self,image,chunk,weights=None,out=None):
        """Same Hx and H.T weights, sharing one exact directional traversal."""
        if self.factorized:
            from miphys_directional_projector_v149 import project
            return project(self,chunk,image=image,backvalues=weights,out=out,fused=True)
        projected=self.forward_chunk(image,chunk)
        sensitivity=self.back_chunk(np.ones(int(chunk['pairs'])) if weights is None else weights,chunk,out)
        return projected,sensitivity
    def sensitivity(self):
        out=np.zeros(self.shape)
        for chunk in self.chunks:self.back_chunk(np.ones(int(chunk['pairs'])),chunk,out)
        return out
    def description(self):
        return dict(contract='miphys-cached-projection-v2',cacheKey=self.manifest['key'],detectorGeometry=self.manifest['configuration'].get('detectorGeometry','center-ray'),geometricResponseContract=self.manifest.get('geometricResponse',{}).get('contract'),imageShapeZYX=list(self.shape),nativeSliceMm=self.native,sliceMm=self.slice_mm,startNative=self.start,zLowMm=self.origin,response=self.response,inputUnits='source density per mm3' if self.response!='lengths' else 'legacy source values',units='geometrically accepted source amount (ideal detectors; exposure not applied)' if self.response!='lengths' else 'activity-density times mm',pairOrder='manifest chunks, then packed measured-pair index' if self.factorized else 'manifest chunks, then pairs.bin rows')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--response',choices=['lengths','geometric-density-v1'],default='lengths');p.add_argument('--cache',type=Path);p.add_argument('--recipe',type=Path,help='Downloaded cached-recon-grid.json');p.add_argument('--slice-mm',type=float)
    p.add_argument('--start-native',type=int,default=0,help='Zero-based first native plane; aligned axial crop')
    p.add_argument('--slices',type=int,help='Number of reconstruction slices, each --slice-mm thick')
    p.add_argument('--operation',choices=['inspect','forward','back','sensitivity','reconstruct'],default='inspect')
    p.add_argument('--input',type=Path,help='Forward: ZYX .npy; back/reconstruct: projection directory')
    p.add_argument('--out',type=Path);p.add_argument('--iterations',type=int,default=3)
    a=p.parse_args()
    if a.recipe:
        d=json.loads(a.recipe.read_text())
        if d.get('contract')!='miphys-cached-recon-grid-v2':p.error('Invalid reconstruction grid recipe')
        a.cache=a.cache or Path(d['cache']);a.slice_mm=d['sliceMm'];a.start_native=d['startNative'];a.slices=d['slices']
    if a.cache is None:p.error('--cache or --recipe required')
    op=CachedProjector(a.cache,a.slice_mm,a.start_native,a.slices,response=a.response)
    if a.recipe and (not math.isclose(op.native,d['nativeSliceMm'],abs_tol=1e-10) or list(op.shape)!=d['imageShapeZYX'] or not math.isclose(op.origin,d['zLowMm'],abs_tol=1e-8)):p.error('Recipe and cache grid do not match')
    print(json.dumps(op.description(),indent=2))
    if a.operation=='inspect':return
    if a.out is None:p.error('--out required')
    if a.operation in ('forward','back','reconstruct') and a.input is None:p.error('--input required')
    if a.operation=='forward':
        image=np.load(a.input,allow_pickle=False);a.out.mkdir(parents=True,exist_ok=True)
        for i,c in enumerate(op.chunks):np.save(a.out/f'{i:06d}.npy',op.forward_chunk(image,c))
        (a.out/'projection.json').write_text(json.dumps(op.description(),indent=2));return
    if a.operation=='sensitivity':result=op.sensitivity()
    else:
        meta=json.loads((a.input/'projection.json').read_text())
        if meta.get('cacheKey')!=op.manifest['key']:raise ValueError('Projection data belongs to a different cache')
        if a.operation=='back':
            result=np.zeros(op.shape)
            for i,c in enumerate(op.chunks):op.back_chunk(np.load(a.input/f'{i:06d}.npy',mmap_mode='r',allow_pickle=False),c,result)
        else:
            if a.iterations<1:p.error('--iterations must be positive')
            # Geometry-only MLEM demonstration. No attenuation, randoms or scatter.
            sens=op.sensitivity();result=np.where(sens>0,1.,0.)
            for iteration in range(a.iterations):
                correction=np.zeros(op.shape)
                for i,c in enumerate(op.chunks):
                    y=np.load(a.input/f'{i:06d}.npy',allow_pickle=False)
                    if not np.all(np.isfinite(y)) or np.any(y<0):raise ValueError('MLEM data must be finite and nonnegative')
                    predicted=op.forward_chunk(result,c)
                    if np.any((y>0)&(predicted<=0)):raise ValueError('Positive data outside reconstruction support: expand selected coverage')
                    ratio=np.divide(y,predicted,out=np.zeros_like(predicted),where=predicted>0)
                    op.back_chunk(ratio,c,correction)
                result*=np.divide(correction,sens,out=np.zeros_like(sens),where=sens>0)
                print(f'MLEM iteration {iteration+1}/{a.iterations}',flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True);np.save(a.out,result)
if __name__=='__main__':main()
