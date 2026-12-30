"""Bounded, immutable recipe bundles; shared admission across website runs.

Only this directory is owned by the cache. Never evict scientific inputs. One
bundle per physical chunk replaces a file per ray/block. A denied admission
streams the exact recipes without saving them; it never approximates physics.
"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import time
import uuid

CONTRACT='miphys-cpu-recipe-store-v253'
CEILING=500_000_000_000
CACHE_MAX=350_000_000_000
RESERVE=100_000_000_000
HEADER=65536
BUNDLE_MAX=256_000_000
MAGIC=b'MIPHC253'
PREFIX=struct.Struct('<8sQ32s')

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def token(value):return hashlib.sha256(canonical(value)).hexdigest()

def atomic(path,value):
    path=Path(path);temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    try:
        with temp.open('xb') as f:f.write(canonical(value));f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:temp.unlink(missing_ok=True)

@contextlib.contextmanager
def lock(path):
    with Path(path).open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield

def inventory(root,exclude,deadline=300):
    """Logical bytes, no symlink traversal. Stop rather than invent free quota."""
    total=files=0;started=time.monotonic();root=Path(root).resolve();exclude=Path(exclude).resolve()
    def scan_error(error):raise error
    for folder,dirs,names in os.walk(root,followlinks=False,onerror=scan_error):
        if time.monotonic()-started>deadline:raise TimeoutError('Scratch inventory exceeded five minutes; no cache space admitted')
        dirs[:]=[d for d in dirs if not (Path(folder)/d).is_symlink() and (Path(folder)/d).resolve()!=exclude]
        for name in names:
            if time.monotonic()-started>deadline:raise TimeoutError('Scratch inventory exceeded five minutes; no cache space admitted')
            p=Path(folder)/name
            try:
                st=p.lstat()
                if not p.is_symlink():total+=st.st_size;files+=1
            except FileNotFoundError:pass  # Another job may finish during inventory.
    if time.monotonic()-started>deadline:raise TimeoutError('Scratch inventory exceeded five minutes; no cache space admitted')
    return dict(bytes=total,files=files,seconds=time.monotonic()-started,
                scope='Point-in-time logical bytes outside the managed recipe directory; symlinks are not followed. Other software can subsequently change this footprint.')

def admission(root,folder,owner):
    """Deny optional disk recipes, not scientific computation, on unknown space.

    Only inventory failures are recoverable here. Invalid ledgers, corrupt
    bundles and scientific input failures still propagate normally.
    """
    try:footprint=inventory(root,folder)
    except (TimeoutError,OSError) as error:
        return dict(cacheMode='streaming',cacheWarning=str(error),
                    budget=dict(limitBytes=0,otherScratch=None,inventoryComplete=False))
    if footprint['bytes']+RESERVE>=CEILING:
        return dict(cacheMode='streaming',
                    cacheWarning='Existing MIPHYS scratch plus the 100 GB work reserve leaves no room under the 500 GB recipe-admission ceiling.',
                    budget=dict(limitBytes=0,otherScratch=footprint,inventoryComplete=True))
    store=Store(folder,owner)
    try:budget=store.initialize(footprint)
    finally:store.close()
    if budget['committedBytes']>budget['limitBytes']:
        return dict(cacheMode='streaming',cacheWarning='Existing recipe bundles exceed the remaining recipe-admission budget.',
                    budget={**budget,'limitBytes':0,'inventoryComplete':True})
    return dict(cacheMode='managed',cacheWarning=None,budget={**budget,'inventoryComplete':True})

class StreamingStore:
    """Exact bounded generation with no recipe-directory reads or writes."""
    def close(self):pass
    def records(self,identity,rays,factory,metrics):
        metrics['cacheBypasses']=metrics.get('cacheBypasses',0)+1
        count=0
        for arrays in factory():
            count+=len(arrays['weight'])
            yield arrays
        if count!=rays:raise ValueError('Recipe interval lost or duplicated physical rays')

def open_store(doc):
    mode=doc.get('cacheMode','managed')
    if mode=='streaming':return ReadOnlyStore(doc.get('cacheFolder'))
    if mode=='managed':return Store(doc['cacheFolder'],doc['owner'])
    raise ValueError('Unknown recipe cache mode')

class ReadOnlyStore(StreamingStore):
    """Read validated immutable bundles even when no new space was admitted."""
    def __init__(self,folder):self.folder=Path(folder) if folder else None
    def records(self,identity,rays,factory,metrics):
        key=token(identity)
        path=self.folder/'bundles'/key[:2]/(key+'.bin') if self.folder else None
        if path is not None and path.exists():
            metrics['cacheHits']=metrics.get('cacheHits',0)+1
            yield from Store.read(self,path,identity,rays,metrics)
        else:yield from super().records(identity,rays,factory,metrics)


class Store:
    def __init__(self,folder,owner):
        self.folder=Path(folder);self.owner=owner
        if len(owner)!=64 or any(c not in '0123456789abcdef' for c in owner):raise ValueError('Invalid recipe lease identity')
        self.folder.mkdir(parents=True,exist_ok=True)
        self.lease=(self.folder/('lease-'+owner)).open('a+b');fcntl.flock(self.lease,fcntl.LOCK_SH)
        self.state=self.folder/'budget.json';self.guard=self.folder/'budget.lock'
        for name in ('bundles','pending','locks'):(self.folder/name).mkdir(exist_ok=True)

    def close(self):
        if self.lease:self.lease.close();self.lease=None

    def _read(self):
        d=json.loads(self.state.read_text())
        if d.get('contract')!=CONTRACT or not 0<=d['limitBytes']<=CACHE_MAX or d['committedBytes']<0:raise ValueError('Invalid recipe budget ledger')
        return d

    def initialize(self,other,limit=None):
        explicit=limit is not None
        limit=max(0,min(CACHE_MAX,CEILING-other['bytes']-RESERVE)) if limit is None else int(limit)
        if not 0<=limit<=CACHE_MAX:raise ValueError('Invalid explicit recipe cache budget')
        with lock(self.guard):
            if self.state.exists():d=self._read()
            else:d=dict(contract=CONTRACT,committedBytes=0,reservations={})
            d.update(limitBytes=limit,otherScratch=other,ceilingBytes=CACHE_MAX if explicit else CEILING,reserveBytes=10*2**30 if explicit else RESERVE,updatedAt=time.time())
            # Reservations are recovered only after every process holding that
            # run's lease has exited. A killed writer cannot make bytes invisible.
            for key,r in list(d['reservations'].items()):
                if r['owner']==self.owner:continue
                with (self.folder/('lease-'+r['owner'])).open('a+b') as lease:
                    try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    final=self.path(key);pending=self.folder/'pending'/key
                    if final.exists():d['committedBytes']+=final.stat().st_size
                    pending.unlink(missing_ok=True);del d['reservations'][key]
            atomic(self.state,d)
        return {k:v for k,v in d.items() if k!='reservations'}

    def path(self,key):
        if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):raise ValueError('Invalid recipe key')
        return self.folder/'bundles'/key[:2]/(key+'.bin')

    def reserve(self,key,bound):
        if not HEADER<bound<=BUNDLE_MAX:return False
        with lock(self.guard):
            d=self._read();used=d['committedBytes']+sum(r['bytes'] for r in d['reservations'].values())
            if key in d['reservations']:return False
            if used+bound>d['limitBytes'] or shutil.disk_usage(self.folder).free<bound+2_000_000_000:return False
            d['reservations'][key]=dict(bytes=bound,owner=self.owner);atomic(self.state,d)
        return True

    def release(self,key,size=0):
        with lock(self.guard):
            d=self._read();r=d['reservations'].get(key)
            if not r or r['owner']!=self.owner or not 0<=size<=r['bytes']:raise ValueError('Recipe reservation ownership/size changed')
            d['committedBytes']+=size;del d['reservations'][key];atomic(self.state,d)

    def records(self,identity,rays,factory,metrics):
        """Consume all records before commit. Lock collisions affect speed only."""
        key=token(identity);path=self.path(key);bound=HEADER+int(rays)*160+65536
        # Published bundles are immutable: reads never serialize on a writer lock.
        if path.exists():
            metrics['cacheHits']=metrics.get('cacheHits',0)+1
            yield from self.read(path,identity,rays,metrics);return
        # Fixed 256 lock files, not a new lock inode for every ray or frame.
        with lock(self.folder/'locks'/key[:2]):
            if path.exists():
                metrics['cacheHits']=metrics.get('cacheHits',0)+1
                yield from self.read(path,identity,rays,metrics);return
            if not self.reserve(key,bound):
                metrics['cacheBypasses']=metrics.get('cacheBypasses',0)+1
                yield from factory();return
            pending=self.folder/'pending'/key;published=False;rows=[];count=0;position=HEADER
            try:
                from miphys_cpu_recipe_codec_v253 import pack
                with pending.open('xb') as f:
                    f.truncate(HEADER);f.seek(HEADER)
                    for arrays in factory():
                        tick=time.perf_counter();blob,_=pack(arrays);n=len(arrays['weight'])
                        if position+len(blob)>bound:raise MemoryError('Recipe bundle exceeded its reserved byte bound')
                        rows.append([position,len(blob),n,hashlib.sha256(blob).hexdigest()]);f.write(blob);position+=len(blob);count+=n
                        metrics['packingSeconds']=metrics.get('packingSeconds',0.)+time.perf_counter()-tick
                        yield arrays
                    if count!=rays:raise ValueError('Recipe interval lost or duplicated physical rays')
                    doc=canonical(dict(contract=CONTRACT,identity=identity,rays=rays,bytes=position,records=rows))
                    if len(doc)+PREFIX.size>HEADER:raise ValueError('Recipe bundle index exceeds header bound')
                    f.seek(0);f.write(PREFIX.pack(MAGIC,len(doc),hashlib.sha256(doc).digest()));f.write(doc);f.flush();os.fsync(f.fileno())
                path.parent.mkdir(exist_ok=True);os.replace(pending,path);published=True
                self.release(key,position)
                metrics['cacheBuilds']=metrics.get('cacheBuilds',0)+1;metrics['cacheWrittenBytes']=metrics.get('cacheWrittenBytes',0)+position
            except BaseException:
                # If rename succeeded, keep the reservation: recovery will account
                # for the committed file even if the ledger update was interrupted.
                if not published:pending.unlink(missing_ok=True);self.release(key)
                raise

    def read(self,path,identity,rays,metrics):
        from miphys_cpu_recipe_codec_v253 import unpack
        with Path(path).open('rb') as f:
            prefix=f.read(PREFIX.size)
            if len(prefix)!=PREFIX.size:raise ValueError('Truncated recipe header')
            magic,size,digest=PREFIX.unpack(prefix)
            if magic!=MAGIC or not 0<size<=HEADER-PREFIX.size:raise ValueError('Invalid recipe header')
            raw=f.read(size)
            if hashlib.sha256(raw).digest()!=digest:raise ValueError('Recipe index checksum mismatch')
            d=json.loads(raw)
            if d.get('contract')!=CONTRACT or d['identity']!=identity or d['rays']!=rays or os.fstat(f.fileno()).st_size!=d['bytes']:raise ValueError('Recipe identity/length mismatch')
            offset=HEADER;count=0
            for position,length,n,sha in d['records']:
                if position!=offset or not 0<length<=8_000_000 or not 1<=n<=4096 or position+length>d['bytes']:raise ValueError('Invalid recipe record bounds')
                tick=time.perf_counter();f.seek(position);blob=f.read(length)
                if len(blob)!=length or hashlib.sha256(blob).hexdigest()!=sha:raise ValueError('Recipe payload checksum mismatch')
                arrays=unpack(blob)
                if len(arrays['weight'])!=n:raise ValueError('Recipe ray count mismatch')
                metrics['cacheReadSeconds']=metrics.get('cacheReadSeconds',0.)+time.perf_counter()-tick
                metrics['cacheReadBytes']=metrics.get('cacheReadBytes',0)+length
                yield arrays;offset+=length;count+=n
            if offset!=d['bytes'] or count!=rays:raise ValueError('Incomplete recipe interval')


def explicit_admission(folder,owner,gib=None):
    """A user-visible cache budget, independent of unrelated scratch trees."""
    if gib is not None and (type(gib) is not int or not 0<=gib<=325):raise ValueError('CPU recipe cache must be 0–325 GiB')
    store=Store(folder,owner)
    try:
        free=shutil.disk_usage(folder).free
        saved=store._read() if store.state.exists() else {}
        previous=saved.get('committedBytes',0)
        if gib is None:gib=max(64,(saved.get('limitBytes',0)+2**30-1)//2**30)
        limit=max(0,min(CACHE_MAX,gib*2**30,previous+free-10*2**30))
        budget=store.initialize(dict(bytes=None,scope='Explicit managed-cache budget; unrelated scratch is not scanned'),limit=limit)
    finally:store.close()
    return dict(cacheMode='managed' if limit else 'streaming',cacheWarning=None if limit else 'Cache writing disabled; existing entries remain readable',budget=budget)
