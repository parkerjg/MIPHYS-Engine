"""Compact inspection of saved pair values. Never changes the acquisition/operator.

Midpoint-z SSRB display: sums oblique pairs into midpoint axial bins. This is
not an exact 3D sinogram, a reconstructed image, or a reconstruction input.
Only pairs.bin and projection/*.npy are read; no projector coefficients.
"""
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import miphys_array_store_v150 as arrays
import miphys_progress_v150 as progress_io

CONTRACT = 'miphys-source-display-v72'

def atomic(path, obj):
    if progress_io.publish(path,obj):return
    arrays.commit()
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, allow_nan=False))
    arrays.replace(temp,path)

def coordinates(a, b):
    delta = b - a
    angle = np.arctan2(delta[:, 0], -delta[:, 1]) % np.pi
    radial = np.cos(angle) * a[:, 0] + np.sin(angle) * a[:, 1]
    z = (a[:, 2] + b[:, 2]) / 2
    return angle, radial, z

def build(root, cache=None, progress=None):
    root = Path(root)
    request = json.loads((root / 'request.json').read_text())
    cache = Path(cache or request.get('resolvedPhotonOperator',{}).get('path') or request['cache'])
    manifest = json.loads((cache / 'manifest.json').read_text())
    config = manifest['configuration']
    centers = arrays.load(cache / 'detectors.npz', allow_pickle=False)['centers_mm']
    if centers.ndim != 2 or centers.shape[1] != 3 or not np.isfinite(centers).all():
        raise ValueError('Invalid saved detector coordinates')
    # Full detector midpoint extent, including oblique LORs outside image z.
    z0, z1 = float(centers[:, 2].min()), float(centers[:, 2].max())
    native = float(config.get('nativeSliceMm', 1))
    z0 -= native / 2
    z1 += native / 2
    nz, na, nr = min(128, max(8, int(np.ceil((z1-z0)/native)))), 180, 128
    span = float(np.hypot(*config['fovMm'][:2])/2)
    # Transverse source coverage plus allowance for finite detector faces.
    display_span = span + float(np.hypot(*config.get('centerMm', [0, 0])[:2])) + 10
    geometry = dict(shape=[nz, na, nr], fovMm=2*display_span, zMinMm=z0, dzMm=(z1-z0)/nz)
    values = np.zeros((nz, na, nr), dtype='<f8')
    hist = np.zeros((180, 128)); hits = np.zeros_like(hist)
    audit = dict(rows=0, inputSum=0., displayedSum=0., outsideSum=0., outsideRows=0)
    chunks = manifest['chunks']; folder = root / 'projection'
    folder.mkdir(exist_ok=True)
    started = time.monotonic()
    inline = request.get('inlineAb6Version')=='experiment-ab6-inline-v2' and request['kind']=='acquisition'
    if inline:
        count_report=None
        record=json.loads((root/'ab6-measurement.json').read_bytes())
        measured=Path(record['readout'])
        raw=(measured/'blocks.json').read_bytes()
        if (measured.parent.resolve()!=root.resolve() or record['readoutSha256']!=hashlib.sha256(raw).hexdigest()
                or record['acquisitionRequestSha']!=hashlib.sha256((root/'request.json').read_bytes()).hexdigest()):
            raise ValueError('Changed AB6 acquisition or detector measurement')
        ab6=json.loads(raw)
        dims=ab6['identity']['dimensions']
        pos=dims['tangential']*dims['axial']
        chunks=ab6['blocks']
        atomic(folder/'projection.json',dict(response=request['response'],readoutSha256=record['readoutSha256'],
             displayUnits='coincidence counts' if 'physicalCounts' in ab6 else 'projection weight'))
    elif request.get('kind')=='mc_import' and request.get('mcAbsolute')=='miphys-mc-absolute-v346':
        count_report=json.loads((root/'import-report.json').read_text())
    else:count_report=json.loads((root/'count-statistics.json').read_text()) if request.get('countStatisticsModel') else None
    datafolder=root/count_report['measuredDirectory'] if count_report else folder
    def inputs():
        if inline:
            for item in chunks:
                a,b=item['faces']
                if not 0<=a<b<dims['faces'] or item['file']!=f'{a:04d}-{b:04d}.npy':
                    raise ValueError('Invalid AB6 display block')
                block=np.load(measured/item['file'],mmap_mode='r',allow_pickle=False)
                if block.shape!=(pos,pos) or hashlib.sha256(memoryview(block).cast('B')).hexdigest()!=item['dataSha256']:
                    raise ValueError('Invalid AB6 block checksum')
                flat=block.reshape(-1)
                for off in range(0,len(flat),100000):
                    y=flat[off:off+100000]
                    live=np.flatnonzero(y)
                    if live.size:
                        indices=live+off
                        yield np.column_stack((a*pos+indices//pos,b*pos+indices%pos)),y[live]
        elif arrays.exists(root/'detector-readout'/'blocks.json'):
            from miphys_intrinsic_psf_v93 import Response,display_rows
            saved=json.loads((root/'detector-readout'/'blocks.json').read_text())
            response=Response.load(cache,saved['model'])
            yield from display_rows(datafolder if count_report else root/'detector-readout',response)
        else:
            for j,chunk in enumerate(chunks):
                if 'factorized' in chunk:
                    from miphys_directional_packed_v140 import pairs as packed_pairs
                    pairs=packed_pairs(cache,chunk)
                else:pairs=np.fromfile(cache/chunk['folder']/'pairs.bin',dtype='<u4').reshape(-1,2)
                y=arrays.load(datafolder/('%06d.npy'%j),mmap_mode='r',allow_pickle=False)
                if y.shape!=(int(chunk['pairs']),) or len(y)!=len(pairs):raise ValueError('Saved pair/value length mismatch')
                yield pairs,y
    for i, (pairs,y) in enumerate(inputs()):
        # Bounded blocks keep memory independent of chunk/pair population.
        for start in range(0, len(y), 100000):
            p = pairs[start:start+100000]; v = y[start:start+100000]
            if not np.isfinite(v).all() or np.any(v < 0) or np.any(p >= len(centers)):
                raise ValueError('Invalid saved projection values or detector IDs')
            angle, radial, z = coordinates(centers[p[:, 0]], centers[p[:, 1]])
            a = np.minimum((angle/np.pi*na).astype(int), na-1)
            r = np.floor((radial+display_span)/(2*display_span)*nr).astype(int)
            zz = np.floor((z-z0)/geometry['dzMm']).astype(int)
            ok = (r >= 0) & (r < nr) & (zz >= 0) & (zz < nz)
            np.add.at(values, (zz[ok], a[ok], r[ok]), v[ok])
            audit['rows'] += len(v); audit['inputSum'] += float(v.sum())
            audit['outsideSum'] += float(v[~ok].sum()); audit['outsideRows'] += int((~ok).sum())
            # Preserve the previous PNG's summed/mean-per-pair quantities.
            col = np.floor((radial+span)/(2*span)*128).astype(int)
            inside = (col >= 0) & (col < 128)
            np.add.at(hist, (a[inside], col[inside]), v[inside])
            np.add.at(hits, (a[inside], col[inside]), 1)
        if i % 16 == 0 or i+1 == len(chunks):
            p = dict(stage='Preparing rotating projection view', chunksDone=i+1,
                     chunksTotal=None if arrays.exists(root/'detector-readout') else len(chunks), elapsedSeconds=time.monotonic()-started, updatedAt=time.time())
            atomic(folder / 'display-progress-v72.json', p)
            if progress: progress(p)
    if inline and not np.isclose(audit['inputSum'],ab6['measuredSignal'],rtol=1e-10,atol=1e-10):
        raise ValueError('Display differs from the measured AB6 total')
    audit['displayedSum'] = float(values.sum())
    if not np.isclose(audit['inputSum'], audit['displayedSum']+audit['outsideSum'], rtol=1e-10, atol=1e-10):
        raise ValueError('Projection display count audit failed')
    target = folder / 'display-v72.f64'; temp = target.with_suffix('.tmp')
    values.tofile(temp); arrays.replace(temp,target)
    description = json.loads((folder / 'projection.json').read_text())
    meta = dict(contract=CONTRACT, dtype='float64-le', geometry=geometry, audit=audit,
                file=target.name, byteLength=arrays.size(target),
                sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                acquisitionId=root.name, cacheKey=manifest.get('key'),
                units=description.get('displayUnits', description.get('units', 'saved projection units')),
                response=description.get('response', request.get('response')),
                mode='midpoint-z SSRB display; oblique pairs summed, no correction or normalization',
                createdAt=time.time())
    # Manifest is the commit marker, always written after the complete binary.
    atomic(folder / 'display-v72.json', meta)
    atomic(folder / 'display-progress-v72.json', dict(stage='complete', chunksDone=len(chunks), chunksTotal=len(chunks), updatedAt=time.time()))
    return hist, hits, span

if __name__ == '__main__':
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    try:
        build(root)
    except Exception as exc:
        atomic(root/'projection'/'display-progress-v72.json', dict(stage='failed', error=str(exc), updatedAt=time.time()))
        raise
