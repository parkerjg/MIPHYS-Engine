"""Adapters for the geometric v2 projector and its existing #5 and #6 models."""
from pathlib import Path
import json
import numpy as np
from plan import digest

OPERATOR = dict(name='v2 geometric LORs', efficiency='v95 paired entrance-face samples',
                detectorPsf='v93 detector-face response')


def dimensions(request):
    geometry = request['experiment']['scanner']['geometry']
    seg = geometry['segmentation']
    if geometry['type'] != 'ring' or seg['mode'] != 'physical-crystals':
        raise ValueError('Eight angular subsets require a physical-crystal ring')
    return dict(faces=geometry['ring']['blocks'],
                tangential=seg['miniBlocksTangential'] * seg['crystalsPerMiniTangential'],
                axial=seg['axialBlockRings'] * seg['miniBlocksAxial'] * seg['crystalsPerMiniAxial'])


def models(request):
    physics = request['acquisitionPhysics']
    if physics.get('empiricalDetector') or request.get('empiricalDetectorModel'):
        raise ValueError('Geometric readout requires #12 off during acquisition')
    result = {}
    for effect, key, contract in [('energyEfficiency', 'energyEfficiencyModel', 'miphys-energy-efficiency-v95'),
                                  ('detectorPsf', 'detectorPsfModel', 'miphys-intrinsic-detector-psf-v93')]:
        model = request.get(key)
        if bool(physics.get(effect)) != bool(model) or (model and model.get('contract') != contract):
            raise ValueError('Acquisition setting and saved model disagree for '+effect)
        if model:
            result[effect] = {k:v for k,v in model.items() if k != 'path'}
    return result


class EnergyWeights:
    def __init__(self, st):
        from miphys_energy_efficiency_v95 import frozen
        self.response = frozen(json.dumps(st['q']['energyEfficiencyModel'], sort_keys=True))
        angular = st['m']['angularDistribution']
        path = st['base']/'angular-distribution-v2.npz'
        if angular['file'] != path.name or digest(path) != angular['sha256']:
            raise ValueError('Saved entrance-face samples changed')
        with np.load(path, allow_pickle=False) as f:
            self.nodes = f['nodes_mm']
            self.normals = f['outward_normals']
        if self.nodes.shape != (st['n'],4,3) or self.normals.shape != (st['n'],3):
            raise ValueError('Saved entrance-face geometry has incompatible dimensions')

    def fill(self, pairs, out):
        from miphys_projector_v2 import angular_samples
        for start in range(0, len(pairs), 1024):
            p = pairs[start:start+1024]
            a,b,w = angular_samples(self.nodes, self.normals, p)
            pa = self.response.probability(511.,a,self.normals[p[:,0,None]])
            pb = self.response.probability(511.,b,self.normals[p[:,1,None]])
            out[start:start+len(p)] = np.sum(w*pa*pb, axis=1)


def face_response(st):
    from miphys_intrinsic_psf_v93 import Response, descriptor, validate_subset_geometry
    psf = Response.load(st['base'], descriptor(st['q']))
    dim = dimensions(st['q'])
    pos = dim['tangential']*dim['axial']
    if len(psf.groups)!=dim['faces'] or any(
            not np.array_equal(g,np.arange(i*pos,(i+1)*pos)) for i,g in enumerate(psf.groups)):
        raise ValueError('Saved detector IDs differ from the geometric LOR ordering')
    validate_subset_geometry(psf,8)
    return psf


def route_support(response, observed):
    # A zero-count bin has zero ratio, but its incident neighbours can feed counts elsewhere.
    patterns = [m.astype(bool).T.tocsr() for m in response.matrices]
    return {(a,b):patterns[b].dot(patterns[a].dot(y>0).T).T for (a,b),y in observed.items()}


def original_support(folder, manifest):
    support = {}
    from matched_readout import block_name
    for block in manifest['blocks']:
        key = tuple(block['faces'])
        path = Path(folder)/('ideal-support-'+block_name(*key))
        bits = np.load(path,allow_pickle=False)
        pos = manifest['identity']['dimensions']['tangential']*manifest['identity']['dimensions']['axial']
        if bits.dtype!=np.uint8 or bits.shape!=((pos*pos+7)//8,) or digest(path)!=block['idealSupportSha256']:
            raise ValueError('Invalid ideal-bin support on faces '+str(key))
        support[key] = np.unpackbits(bits,count=pos*pos).reshape(pos,pos).view(bool)
    return support
