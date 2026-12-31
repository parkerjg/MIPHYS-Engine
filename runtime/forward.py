"""Directional stencil and frozen compact input tables."""
import ctypes as C
import hashlib
import io
import json
from pathlib import Path

import numpy as np

P, I, U = C.c_void_p, C.c_int, C.c_uint64
TYPES = dict(nodes="<f8", polar="<f8", azimuth="<f8", face_normals="<f8",
             crystal_size="<f8", table_ptr="<u8", offsets="<i4", probabilities="<f8")
def addr(a):
    return P(a.ctypes.data)


def neighbors(nf, nt, nz):
    d = np.arange(nf*nt*nz, dtype=np.int32)
    result = np.empty((len(d), 81), np.int32)
    for i in range(81):
        z = d % nz + i % 9 - 4
        result[:, i] = np.where((z >= 0) & (z < nz),
                                ((d//nz + i//9 - 4) % (nf*nt))*nz + z, -1)
    return result


def read_tables(plan,manifest=None):
    if plan.get("detectorOperator")=="geometric":return None
    from ram_scanner import table_cache
    if plan['responseManifestSha256'] in table_cache:return table_cache[plan['responseManifestSha256']]
    folder = Path(plan["compact"])
    if manifest is None:
        raw = (folder/"manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != plan["responseManifestSha256"]:
            raise ValueError("Compact manifest changed")
        manifest = json.loads(raw)
    if manifest["dimensions"] != plan["dimensions"]:
        raise ValueError("Dimension mismatch")
    tables = {}
    for key, dtype in TYPES.items():
        filename = key + ".npy"
        info = manifest["files"][filename]
        raw = (folder/filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError("Compact table changed: "+filename)
        a = np.load(io.BytesIO(raw), allow_pickle=False)
        if a.dtype != np.dtype(dtype) or not a.flags.c_contiguous or list(a.shape) != info["shape"]:
            raise ValueError("Invalid table layout: "+key)
        tables[key] = a
    return tables


