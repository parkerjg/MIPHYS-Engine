"""One ordered listmode archive from MIPHYS Geant4 project v2.9.2 shards.

A source clock is global, including histories with no hits. Rate effects run
once across all shards before sorting. Truth records remain separate from
the measured detector columns.
"""
from contextlib import ExitStack
import hashlib
import gzip
import json
import math
import os
import zipfile

from .g4_clock import interval
from .g4_electronics import ChronologicalSpool
from .g4_readout import KIND, VERSION, write_entry, now_iso
from .g4_truth import copy_stream

_COUNTERS = ('rawHitRows', 'rawTracks', 'depositionClusters', 'collapsedStepRows',
             'readoutGroups', 'eventsWithHits', 'eventsWithSingles', 'thresholdRejected',
             'measuredSingles', 'chunks')


class _Writer:
    """Stream the output digest as ZIP bytes are emitted. No shared reread."""
    def __init__(self, out):
        self.stream = out
        self.hash = hashlib.sha256()

    def write(self, data):
        self.hash.update(data)
        return self.stream.write(data)

    def flush(self):
        self.stream.flush()


def _json(value):
    return (json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n').encode()


def merge(path, scratch, read, meta, parts):
    exp, export = meta['experiment'], meta['export']
    clock = export['sourceClockV346b']
    timed = clock['contract'] == 'miphys-ac3-timed-v1'
    digitizer = export.get('digitizerV347') or {}
    totals = dict.fromkeys(_COUNTERS, 0)
    elapsed, seeds, inventory, chunks, pre = [], [], [], [], []
    crystal = electronics = spool = None
    rejected = events = 0
    duration = 0.0
    with ExitStack() as stack:
        if digitizer.get('rate'):
            spool = ChronologicalSpool(scratch, exp, digitizer)
            stack.callback(spool.close)
        output = _Writer(stack.enter_context(path.open('xb')))
        z = stack.enter_context(zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED, compresslevel=1))
        def add(name, data, role):
            write_entry(z, inventory, name, data, role)

        def encoded_chunk(name, encoded, size, sha):
            name += '.gz'
            z.writestr(name, encoded, compress_type=zipfile.ZIP_STORED)
            inventory.append(dict(path=name, role='gzip-measured-listmode-chunk',
                                  byteLength=len(encoded), sha256=hashlib.sha256(encoded).hexdigest(),
                                  decodedByteLength=size, decodedSha256=sha))
            return name

        add('experiment.miphys.json', read('experiment.miphys.json'), 'experiment-specification')
        add('manifest/export-manifest.json', read('manifest/export-manifest.json'), 'export-manifest')
        for name in sorted(meta['files']):
            if name.startswith('config/') and name.endswith('.json'):
                add(name, read(name), 'config')

        for i, shard, part in parts:
            run, summary = shard['run'], shard['summary']
            n = run['events_requested']
            if (i != len(elapsed) or events != run['event_id_offset']
                    or summary['eventIdOffset'] != events or summary['eventsRequested'] != n
                    or summary['sourceClockV346b'] != clock
                    or summary['historyRng'] != export['historyRng']
                    or summary['rawHitRows'] != run['detector_hit_rows']
                    or summary['chunks'] != len(shard['chunks'])
                    or summary['measuredSingles'] != sum(c['rowCount'] for c in shard['chunks'])):
                raise ValueError(f'Geant4 shard {i} receipt or interval differs from plan')
            if digitizer.get('crystal'):
                receipt = summary['crystalMapV347']
                if (receipt['settings'] != digitizer['crystal']
                        or (crystal is not None and receipt != crystal)):
                    raise ValueError('Geant4 crystal map differs between shards')
                crystal = receipt
                rejected += summary['crystalRejectedV347']
            duration_ns = summary['sourceDurationNs']
            if not math.isfinite(duration_ns) or duration_ns <= 0:
                raise ValueError(f'Invalid Geant4 shard {i} duration')
            if timed:
                lo, hi, _ = interval(clock, export['acquisition']['seed'], meta['shards'], events, n)
                if (summary['ac3StartNs'] != lo or summary['ac3EndNs'] != hi
                        or duration_ns != hi - lo or abs(duration - lo) > .01):
                    raise ValueError('Timed Geant4 shard boundaries disagree')
                duration = lo
            offset = duration * 1000.0
            with part.open('output/photon_truth.csv') as stream:
                copy_stream(z, inventory, f'output/reference_truth/shard_{i:05d}.csv',
                            stream, shard['truth'])
            for j, chunk in enumerate(shard['chunks'], 1):
                encoded = part.read(chunk['path'])
                if hashlib.sha256(encoded).hexdigest() != chunk.pop('encodedSha256'):
                    raise ValueError(f'Failed Geant4 shard {i} chunk {j} integrity check')
                filename = f'shard_{i:05d}_{j:06d}.csv'
                if spool:
                    data = gzip.decompress(encoded)
                    if (len(data) != chunk['byteLength']
                            or hashlib.sha256(data).hexdigest() != chunk['sha256']):
                        raise ValueError('Pre-electronics chunk checksum mismatch')
                    spool.add(data, offset)
                    name = 'output/pre_electronics/' + filename
                    add(name, data, 'pre-electronics-singles')
                    pre.append(dict(chunk, path=name, timestampOffsetPs=offset, shard=i))
                else:
                    name = encoded_chunk('output/listmode_chunks/' + filename, encoded,
                                         chunk['byteLength'], chunk['sha256'])
                    chunks.append(dict(chunk, path=name, timestampOffsetPs=offset, shard=i,
                                       encoding='gzip-csv-exact-v1'))
            for key in _COUNTERS:
                totals[key] += summary[key]
            elapsed.append(run['elapsed_seconds'])
            seeds.append(run['rng_seed'])
            events += n
            duration += duration_ns

        if events != meta['events'] or len(seeds) != meta['shards']:
            raise ValueError('Incomplete Geant4 coverage')
        if timed:
            duration = clock['durationSeconds'] * 1e9
        if spool:
            print(f'HM global readout electronics for {spool.input} singles', flush=True)
            def emit(name, data):
                encoded_chunk(name, gzip.compress(data, compresslevel=1, mtime=0),
                              len(data), hashlib.sha256(data).hexdigest())
            chunks, electronics = spool.emit(emit)
            for c in chunks:
                c.update(path=c['path'] + '.gz', encoding='gzip-csv-exact-v1')
            if electronics['input'] != totals['measuredSingles']:
                raise ValueError('Pre-electronics pulse count mismatch')
            totals.update(measuredSingles=electronics['accepted'], chunks=len(chunks))
        if (sum(c['rowCount'] for c in chunks) != totals['measuredSingles']
                or len(chunks) != totals['chunks']):
            raise ValueError('Geant4 final singles counts disagree')
        effects = export['geant4Effects']
        run = dict(experiment_id=exp['id'], experiment_fingerprint=export['experimentFingerprint'],
                   geant4_target_version=export['targets']['geant4'], pssource_target_version='',
                   rng_seed=export['acquisition']['seed'], events_requested=events,
                   elapsed_seconds=max(elapsed), aggregate_cpu_seconds=sum(elapsed),
                   detector_hit_rows=totals['rawHitRows'], reference_contract=effects['contract'],
                   reference_history_unit=effects['historyUnit'],
                   hpc=dict(scheduler='slurm' if os.getenv('SLURM_JOB_ID') else 'local',
                            actual_seeds=seeds, job_count=len(seeds), max_shard_seconds=max(elapsed),
                            sum_shard_seconds=sum(elapsed)))
        add('output/run_summary.json', _json(run), 'run-summary')
        source = dict(kind='miphys-geant4-hpc-shards', version='1.0.0', fileName='parallel Geant4 shards')
        identity = dict(kind=KIND, version=VERSION, createdAt=now_iso(), digitizer=summary['digitizer'])
        result = dict(identity, sourceResultBundle=source, eventsRequested=events, eventIdOffset=0,
                      eventIdEnd=events, sourceDurationNs=duration, timestampOrigin='experiment-start',
                      historyRng=export['historyRng'], sourceClockV346b=clock, geant4Effects=effects,
                      timeNormalization=('AC3 conditional exponential source' if timed else
                                         'Poisson source with global history IDs and shard offsets'), **totals)
        if crystal:
            result.update(crystalMapV347=crystal, crystalRejectedV347=rejected)
        if electronics:
            result.update(electronicsV347=electronics, eventsWithSinglesStage='before global electronics')
        add('output/import_summary.json', _json(result), 'import-summary')
        counts = dict(eventsRequested=events, rawHitRows=totals['rawHitRows'],
                      measuredSingles=totals['measuredSingles'])
        manifest = dict(identity, experimentId=exp['id'], experimentFingerprint=export['experimentFingerprint'],
                        targets=export['targets'], sourceResults=source, counts=counts,
                        inventory=inventory, chunks=chunks)
        if electronics:
            manifest.update(preElectronicsChunks=pre, electronicsV347=electronics)
        manifest.update(version='2.0.0', encoding='gzip-csv-exact-v1',
                        sourceContract='miphys-measured-listmode/1.0.0',
                        losslessScope='Exact decoded CSV bytes of each v1 measured-single chunk. Raw Geant4 hits are outside this contract.')
        z.writestr('results/listmode-manifest.json', _json(manifest))
    return dict(counts, sourceDurationNs=duration, listmodeSha256=output.hash.hexdigest(),
                listmodeBytes=path.stat().st_size)
