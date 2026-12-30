"""Reqon-compatible NIfTI-1 using native scanner coordinates and positive axes."""
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
import numpy as np


def export(out, a, cfg, selection):
    out = Path(out)
    nx, ny, native_nz = map(int, cfg['grid'])
    nz = int(selection['slices'])
    dz = float(selection['slice_mm'])
    native = float(cfg['nativeSliceMm'])
    start = int(selection['start_native'])
    dx, dy = float(cfg['fovMm'][0])/nx, float(cfg['fovMm'][1])/ny
    if a.shape != (nz, ny, nx) or max(nx,ny,nz)>32767:
        raise ValueError('Invalid or oversized reconstruction grid')
    if not all(np.isfinite(v) and v > 0 for v in (dx, dy, dz, native)) or start < 0 or start+nz*dz/native > native_nz+1e-8:
        raise ValueError('Invalid reconstruction geometry')
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite reconstruction values')
    # NIfTI stores X fastest, matching the existing C-order Z,Y,X array.
    # Keep native Y order so even the positive-axis-only importer accepts it.
    h = bytearray(352)
    struct.pack_into('<i', h, 0, 348)
    struct.pack_into('<8h', h, 40, 3, nx, ny, nz, 1, 1, 1, 1)
    struct.pack_into('<hh', h, 70, 64, 64)
    struct.pack_into('<8f', h, 76, 1, dx, dy, dz, 1, 1, 1, 1)
    struct.pack_into('<3f', h, 108, 352, 1, 0)
    h[123] = 2  # millimetres
    struct.pack_into('<h', h, 254, 1)
    x0 = float(cfg['centerMm'][0])-nx*dx/2+dx/2
    y0 = float(cfg['centerMm'][1])-ny*dy/2+dy/2
    z0 = float(cfg['axialOriginMm'])+start*native+dz/2
    if not all(np.isfinite(v) for v in (x0, y0, z0)):
        raise ValueError('Invalid volume origin')
    struct.pack_into('<12f', h, 280, dx, 0, 0, x0, 0, dy, 0, y0, 0, 0, dz, z0)
    h[344:348] = b'n+1\0'
    tmp = out.with_name(out.name + ".tmp-"+str(os.getpid()))
    try:
        with open(tmp, 'wb') as f:
            f.write(h)
            for plane in a:
                f.write(np.asarray(plane, dtype='<f8').tobytes(order='C'))
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


