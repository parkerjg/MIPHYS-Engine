"""Bit-packed pre-PSF bin support, one indexed stream per standalone acquisition."""
import hashlib
import io
from pathlib import Path

import numpy as np

import miphys_array_store_v150 as arrays
from matched_readout import block_name


class SupportWriter:
    def __init__(self, folder, packed):
        self.folder = folder
        self.writer = arrays.Writer(folder/'psf-support', pack_bytes=16*2**20) if packed else None

    def save(self, name, bits):
        if self.writer is not None:
            return self.writer.save(name, bits)['sha256']
        path = self.folder/name
        np.save(path, bits, allow_pickle=False)
        return arrays.digest(path)

    def close(self):
        if self.writer is not None:
            self.writer.close()


def timed_support(folder, key):
    name = 'tof-ideal-support-%04d-%04d.npy' % key
    support = Path(folder)/'psf-support'
    if arrays.exists(support/name):
        return arrays.load(support/name, allow_pickle=False)
    return np.load(Path(folder)/name, allow_pickle=False)


def original_support(folder, manifest):
    if 'psfSupportIndexSha256' not in manifest:
        from geometric_detector import original_support as legacy_support
        return legacy_support(folder, manifest)
    support = {}
    root = Path(folder)/'psf-support'
    if arrays.digest(root/arrays.INDEX) != manifest['psfSupportIndexSha256']:
        raise ValueError('Detector PSF support index changed')
    dims = manifest['identity']['dimensions']
    length = (dims['tangential']*dims['axial'])**2
    for block in manifest['blocks']:
        key = tuple(block['faces'])
        path = root/('ideal-support-'+block_name(*key))
        bits = arrays.load(path, allow_pickle=False)
        if (bits.dtype != np.uint8 or bits.shape != ((length+7)//8,)
                or arrays.digest(path) != block['idealSupportSha256']):
            raise ValueError('Invalid ideal-bin support on faces '+str(key))
        pos = dims['tangential']*dims['axial']
        support[key] = np.unpackbits(bits, count=length).reshape(pos, pos).view(bool)
    return support


def shared_weights(wire, st, r, acquiring, crystals):
    """Bind the original AB6 weight functions to rank 0's numeric tables.

    The input tables are identical on every rank. Only the coordinator opens
    the source files. Workers retain their own LOR ranges and evaluate the
    original operators. No detector-pair coefficient table is transferred.
    """
    from combined_detector import CrystalWeights
    from geometric_detector import EnergyWeights
    from ram_scanner import fan

    if wire is None or not wire.rank:
        if crystals:
            weights = CrystalWeights(st, st['q'] if acquiring else r, acquiring)
        else:
            weights = EnergyWeights(st)
        if wire is None or wire.size == 1:
            return weights
        response = weights.response
        arrays_out = dict(nodes=weights.nodes, normals=weights.normals)
        if crystals:
            arrays_out.update(eff=response.eff, gain=response.gain, enabled=response.enabled)
            if response.tables is None:
                arrays_out.update(photopeak=response.photopeak)
            else:
                arrays_out.update(tables=response.tables)
        else:
            arrays_out.update(values=response.values)
        stream = io.BytesIO()
        np.savez(stream, **arrays_out)
    checksum = fan(wire, None if wire.rank else hashlib.sha256(stream.getbuffer()).digest())
    raw = fan(wire, None if wire.rank else stream.getvalue())
    if hashlib.sha256(raw).digest() != checksum:
        raise ValueError('MPI detector response broadcast mismatch')
    if not wire.rank:
        return weights

    # Rehydrate only validated numeric state, never a pickled object. Calling
    # the normal file-loading constructors here would reopen scratch per MPI rank.
    import miphys_energy_efficiency_v95 as energy
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        if crystals:
            from miphys_crystals_v107 import Endpoint
            from miphys_projector_v2 import angular_samples
            weights = CrystalWeights.__new__(CrystalWeights)
            weights.samples = angular_samples
            response = Endpoint.__new__(Endpoint)
            response.eff, response.gain, response.enabled = data['eff'], data['gain'], data['enabled']
            response.cosines, response.azimuths = energy.COSINES, energy.AZIMUTHS
            response.tables = data['tables'] if 'tables' in data.files else None
            if response.tables is None:
                response.photopeak = data['photopeak']
        else:
            weights = EnergyWeights.__new__(EnergyWeights)
            response = energy.Response.__new__(energy.Response)
            response.values = data['values']
            response.interpolator = energy.RegularGridInterpolator(
                (energy.ENERGIES, energy.COSINES, energy.AZIMUTHS), response.values, bounds_error=True)
        weights.nodes, weights.normals = data['nodes'], data['normals']
        weights.response = response
    return weights


def shared_psf(wire, st):
    """Sensitivity needs the PSF on each rank when channel survival varies."""
    from geometric_detector import face_response
    from miphys_intrinsic_psf_v93 import Response, descriptor
    from ram_scanner import fan

    if not wire.rank:
        response = face_response(st)
        buf = io.BytesIO()
        np.savez(buf, ids=np.asarray(response.ids), centres=response.centres)
    checksum = fan(wire, None if wire.rank else hashlib.sha256(buf.getbuffer()).digest())
    raw = fan(wire, None if wire.rank else buf.getvalue())
    if hashlib.sha256(raw).digest() != checksum:
        raise ValueError('MPI detector geometry broadcast mismatch')
    if not wire.rank:
        return response
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        return Response(d['ids'], d['centres'], descriptor(st['q']))
