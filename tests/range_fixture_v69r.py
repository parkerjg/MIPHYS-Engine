import hashlib,json
from pathlib import Path
import numpy as np
from miphys_positron_range_v69 import CONTRACT,BASIS,BOUNDARY,KernelLibrary,freeze

def range_model(folder,cache,isotope='f18',mixed=False):
 folder=Path(folder);cfg=json.loads((Path(cache)/'manifest.json').read_text())['configuration']
 labels=np.zeros(tuple(cfg['grid'][::-1]),dtype='<u2')
 if mixed:labels[:,:,:labels.shape[2]//2]=1
 path=folder/'range-materials.u16';labels.tofile(path)
 materials=[dict(label=0,catalogMaterial='water')]
 if mixed:materials.append(dict(label=1,catalogMaterial='lung_icrp_0p30'))
 return freeze(dict(contract=CONTRACT,isotope=isotope,boundary=BOUNDARY,basis=BASIS,
  interfaceModel='source-material-local-kernel',catalogSha256=KernelLibrary().catalog_sha256,
  materialMap=dict(dims=cfg['grid'],grid={k:cfg[k] for k in ('grid','fovMm','centerMm')},
   sha256=hashlib.sha256(path.read_bytes()).hexdigest(),path=str(path)),materials=materials,
  assetCache=str(Path(cache)/'range-kernels-v69r')))
