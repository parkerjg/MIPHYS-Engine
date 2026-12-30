"""Quota-aware preflight and a shared, bounded directional-cache byte budget."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time

# v307: node-local allowances for transport writes. The global ledger still
# charges every granted byte (including unused credit); it is never bypassed.
NODE_GRANT_BYTES = 256 * 1024**2


def node_reserve(state, count):
    """One shared-memory transaction per write; Lustre only on allowance refill.

    node = [credit, granted, charged, refill_count, global_wait_ns]. A rank and
    its spawned workers share this array. Lost credit after a crash remains
    charged for the attempt, which is conservative. Existing writer leases
    prevent a new attempt from resetting the ledger under live old workers.
    The limit retains its existing cumulative-write semantics, not live usage.
    """
    node = state['_nodeStorage307']
    with node.get_lock():
        if node[0] < count:
            needed = count - node[0]
            grant_size = state.get('_storageGrant307', NODE_GRANT_BYTES)
            path = Path(state['folder']) / 'storage-budget.bin'
            with path.open('r+b', buffering=0) as f:
                started = time.monotonic_ns()
                fcntl.flock(f, fcntl.LOCK_EX)
                node[4] += time.monotonic_ns() - started
                raw = f.read(8)
                if len(raw) != 8:
                    raise ValueError('Invalid directional storage budget')
                used = struct.unpack('<Q', raw)[0]
                remaining = state['_storageBudget'] - used
                if remaining < needed:
                    raise OSError('Transport cumulative-write budget exhausted; completed partitions remain reusable')
                grant = min(remaining, max(needed, grant_size))
                f.seek(0)
                if f.write(struct.pack('<Q', used + grant)) != 8:
                    raise OSError('Short transport budget write')
                node[0] += grant
                node[1] += grant
                node[3] += 1
        node[0] -= count
        node[2] += count


def parse_quota(output):
    for line in output.splitlines():
        words=line.split()
        # Lustre prints eight numeric/expiry columns, sometimes below the mount.
        if len(words)>=8:
            tail=words[-8:]
            try:
                used,soft,hard=int(tail[0].strip('[]*')),int(tail[1]),int(tail[2])
                files,isoft,ihard=int(tail[4].strip('[]*')),int(tail[5]),int(tail[6])
            except ValueError:continue
            return dict(usedBytes=used*1024,hardBytes=hard*1024,usedFiles=files,hardFiles=ihard,
                        softBytes=soft*1024,softFiles=isoft)
    raise ValueError('Unrecognized Lustre quota output')


def preflight(folder,tasks,detectors,request,extra_entries=0):
    folder=Path(folder); free=shutil.disk_usage(folder).free
    info=dict(filesystemFreeBytes=free,requiredFreeEntries=3*len(tasks)+2*detectors+1024+extra_entries,
              format='directional-factorized-f64-v140',quotaCheck='not available')
    available=free
    if shutil.which('lfs'):
        p=subprocess.run(['lfs','quota','-u',str(os.getuid()),str(folder)],capture_output=True,text=True,timeout=15)
        if p.returncode==0:
            quota=parse_quota(p.stdout);info['userQuota']=quota;info['quotaCheck']='user quota read'
            if quota['hardFiles'] and quota['hardFiles']-quota['usedFiles']<info['requiredFreeEntries']:
                raise OSError('Insufficient file-count quota for directional cache and projection output; remove the failed derived cache before retrying')
            if quota['softFiles'] and quota['usedFiles']>=quota['softFiles']:
                raise OSError('Directional build refused: user file soft quota exceeded')
            if quota['hardBytes']:available=min(available,max(0,quota['hardBytes']-quota['usedBytes']))
            if quota['softBytes']:available=min(available,max(0,quota['softBytes']-quota['usedBytes']))
        else:info['quotaCheck']='lfs query unavailable: '+p.stderr.strip()[:300]
    stat=os.statvfs(folder)
    if stat.f_files and stat.f_favail<info['requiredFreeEntries']:
        raise OSError('Insufficient filesystem entries for directional cache')
    # Leave room for projections, readout arrays and checkpoints. This is a hard
    # guard on this cache, not a forecast of the scientific operator's size.
    requested=request.get('directionalCacheMaxBytes',int(available*.75))
    if type(requested) is not int or requested<=0:raise ValueError('Invalid directional cache byte budget')
    budget=min(requested,int(available*.75))
    if budget<1024**2:raise OSError('Insufficient storage headroom for directional cache')
    info['cacheByteBudget']=budget
    return info


def reserve(state,count):
    if not state.get('_storageBudget'):return
    if type(count) is not int or count < 0:raise ValueError('Invalid storage reservation size')
    if not count:return
    if state.get('_nodeStorage307') is not None:
        return node_reserve(state, count)
    path=Path(state['folder'])/'storage-budget.bin'
    with path.open('r+b',buffering=0) as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        raw=f.read(8)
        if len(raw)!=8:raise ValueError('Invalid directional storage budget')
        used=struct.unpack('<Q',raw)[0]
        if used+count>state['_storageBudget']:
            raise OSError('Directional cache reached its %.3f GiB storage budget; stopped before further expansion. Completed partitions remain reusable.'%(state['_storageBudget']/2**30))
        f.seek(0);f.write(struct.pack('<Q',used+count))
