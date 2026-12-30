"""Bind v107 crystal endpoints and measured-channel losses to geometric AB6 rows."""
from types import SimpleNamespace

import numpy as np


class CrystalWeights:
    def __init__(self, st, request, acquiring):
        from miphys_crystals_v107 import endpoint
        from miphys_projector_v2 import angular_samples
        from plan import digest
        self.samples = angular_samples
        self.response = endpoint(SimpleNamespace(root=st['base']), request, ideal=not acquiring)
        path = st['base']/'angular-distribution-v2.npz'
        meta = st['m']['angularDistribution']
        if path.name != meta['file'] or digest(path) != meta['sha256']:
            raise ValueError('Crystal endpoint angular geometry differs from this projector')
        with np.load(path, allow_pickle=False) as geometry:
            self.nodes = geometry['nodes_mm']
            self.normals = geometry['outward_normals']

    def fill(self, pairs, out):
        for offset in range(0, len(pairs), 1024):
            p = pairs[offset:offset+1024]
            a,b,w = self.samples(self.nodes,self.normals,p)
            i,j = p[:,0,None],p[:,1,None]
            f = np.sum(w*self.response.probability(i,a,self.normals[i])
                       *self.response.probability(j,b,self.normals[j]),axis=1)
            out[offset:offset+len(p)] = f


def fill_direct_weights(st,pairs,out):
    weights=st.get('energyWeights')
    if weights is not None:
        weights.fill(pairs,out)
    channels=st.get('crystalChannels')
    if channels is not None:
        out *= channels[pairs[:,0]]*channels[pairs[:,1]]


def measured_mask(st):
    if not st.get('direct') or not st['q'].get('crystalModel'):
        return None
    if 'crystalChannels' in st:
        return st['crystalChannels'] > 0
    return st['energyWeights'].response.enabled


def sensitivity_mass(op, psf, enabled, rate):
    # Select each owned row from S.T(mask * primary survival). The nominal
    # endpoint response is already in op.mass. One face pair is expanded at a time.
    pos = op.pos
    faces = op.pairs//pos
    codes = np.minimum(faces[:,0],faces[:,1])*op.nf + np.maximum(faces[:,0],faces[:,1])
    order = np.argsort(codes,kind='stable')
    for rows in np.split(order,np.flatnonzero(np.diff(codes[order]))+1):
        if not len(rows):continue
        a,b = divmod(int(codes[rows[0]]),op.nf)
        i,j = op.pairs[rows].T % pos
        reverse = faces[rows,0] != a
        u,v = np.where(reverse,j,i),np.where(reverse,i,j)
        sub = (a+b)//2%8
        if psf is None:
            if enabled is not None:
                op.mass[sub,rows] *= enabled[a*pos+u] & enabled[b*pos+v]
            if rate is not None:
                table,groups,_ = rate
                op.mass[sub,rows] *= table[b*(b-1)//2+a,groups[u],groups[v]]
        else:
            if rate is None:
                left = psf.matrices[a].T @ enabled[a*pos:(a+1)*pos]
                right = psf.matrices[b].T @ enabled[b*pos:(b+1)*pos]
                op.mass[sub,rows] *= left[u]*right[v]
            else:
                table,groups,_ = rate
                block = table[b*(b-1)//2+a][np.ix_(groups,groups)]
                if enabled is not None:
                    block *= enabled[a*pos:(a+1)*pos,None]
                    block *= enabled[None,b*pos:(b+1)*pos]
                op.mass[sub,rows] *= psf.apply(a,b,block,transpose=True)[u,v]
