"""Experimental lossless subset records. Opt-in; float64 values and row order unchanged.

The ordinary array-store checksum protects the serialized record. An inner digest
also makes direct/loose NPY reads fail closed. No nonzero threshold or quantization.
"""
import hashlib
import struct
import numpy as np

MAGIC = b'MIPHS199'
HEADER = struct.Struct('<8sIIQQQ32s32s32s')

def routing(pairs, response, subsets, selected):
    import miphys_intrinsic_psf_v93 as psf
    if not isinstance(subsets, int) or not isinstance(selected, int) or not 0 <= selected < subsets:
        raise ValueError('Explicit valid subset identity required')
    a, b, _, _ = response.split(pairs)
    return psf.subset(a, b, subsets) == selected

def identities(pairs, mask):
    return (hashlib.sha256(np.asarray(pairs, dtype='<u4').tobytes()).digest(),
            hashlib.sha256(np.packbits(mask, bitorder='little').tobytes()).digest())

def encode(values, pairs, response, chunk_index, subsets, selected):
    values = np.asarray(values)
    if values.dtype != np.dtype('<f8') or values.shape != (len(pairs),):
        raise ValueError('v199 currently supports scalar float64 latent predictions only')
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Invalid latent prediction')
    mask = routing(pairs, response, subsets, selected)
    # Preserve even the sign bit of zeros: omitted rows must be canonical +0.
    if np.any(values[~mask].view('<u8')):
        raise ValueError('Nonzero/noncanonical rows outside the active subset')
    payload = values[mask].tobytes(order='C')
    ph, mh = identities(pairs, mask)
    prefix = HEADER.pack(MAGIC, subsets, selected, chunk_index, len(pairs), int(mask.sum()), ph, mh, b'\0'*32)
    digest = hashlib.sha256(prefix[:-32] + payload).digest()
    return np.frombuffer(prefix[:-32] + digest + payload, dtype='u1')

def decode(record, pairs, response, chunk_index, subsets, selected):
    record = np.asarray(record)
    if record.dtype != np.dtype('u1'):
        # Backward compatibility: old records take their original path, unchanged.
        return record
    if record.ndim != 1 or record.size < HEADER.size:
        raise ValueError('Truncated subset latent record')
    raw = memoryview(np.ascontiguousarray(record))
    magic, ns, sub, chunk, full, kept, ph, mh, digest = HEADER.unpack(raw[:HEADER.size])
    if (magic, ns, sub, chunk, full) != (MAGIC, subsets, selected, chunk_index, len(pairs)):
        raise ValueError('Subset latent chunk/subset/row identity mismatch')
    if kept > full or len(raw) != HEADER.size + kept*8:
        raise ValueError('Subset latent payload length mismatch')
    h = hashlib.sha256(raw[:HEADER.size-32]); h.update(raw[HEADER.size:])
    if h.digest() != digest:
        raise ValueError('Subset latent payload checksum mismatch')
    mask = routing(pairs, response, subsets, selected)
    if int(mask.sum()) != kept or identities(pairs, mask) != (ph, mh):
        raise ValueError('Subset latent pair ordering/mask mismatch')
    values = np.frombuffer(raw[HEADER.size:], dtype='<f8')
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Invalid subset latent prediction')
    restored = np.zeros(full, dtype='<f8'); restored[mask] = values
    return restored
