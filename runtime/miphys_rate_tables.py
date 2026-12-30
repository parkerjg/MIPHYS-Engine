"""Time-integrated survival for pairs of electronics groups on distinct detector faces."""
import hashlib
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def local_layout(group, faces):
    group = group.reshape(faces, -1)
    local = group[0].astype('<i4')
    width = int(local.max()) + 1
    if not np.array_equal(np.unique(local), np.arange(width)) or not np.array_equal(
            group, np.arange(faces)[:, None] * width + local):
        raise ValueError('Electronics groups must follow the saved detector order on every face')
    return local, width


def pair_index(a,b):
    return b*(b-1)//2+a


def new_tables(folder, faces, width, randoms):
    folder.mkdir(parents=True, exist_ok=True)
    shape=(faces*(faces-1)//2, width, width)
    names=['primary','random'] if randoms else ['primary']
    return {name:np.lib.format.open_memmap(folder/(name+'.npy'), mode='w+', dtype='<f8', shape=shape)
            for name in names}


def write_pair(tables, a, b, left, right, weights, random_weights):
    key=pair_index(a,b)
    for name,table in tables.items():
        out=table[key]
        np.matmul(left.T * (weights if name=='primary' else random_weights), right, out=out)
        np.clip(out,0.,1.,out=out)


def finish_tables(folder,tables):
    for table in tables.values():
        table.flush()
    return {name:digest(folder/(name+'.npy')) for name in tables}


def expand(table, a, b, local):
    block=table[pair_index(a,b)]
    if len(block)==1:
        return block[0,0]
    if len(block)==len(local):
        return block
    return block[np.ix_(local,local)]
