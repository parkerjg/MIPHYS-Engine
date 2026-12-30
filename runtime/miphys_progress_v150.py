"""Every progress event, appended to one open journal; bounded tail reads.

No callbacks are dropped or rate-limited. Durability is synchronized at completion, not by replacing a file for each
numeric batch. Each event is written immediately to the open journal.
"""
import atexit
import json
import os
from pathlib import Path
import threading
import time

NAME = 'progress-v150.jsonl'

def journal_name(path):
    return 'display-progress-v150.jsonl' if Path(path).name=='display-progress-v72.json' else NAME
_states = {}
_lock = threading.RLock()


def publish(path, value):
    path = Path(path)
    if path.name not in ('progress.json','display-progress-v72.json'):
        return False
    folder = path.parent.absolute(); key = (os.getpid(), str(folder))
    with _lock:
        state = _states.get(key)
        if state is None:
            folder.mkdir(parents=True, exist_ok=True)
            stream = (folder / journal_name(path)).open('ab', buffering=0)
            state = dict(stream=stream, stage=None, since=time.monotonic(), cpu=time.process_time(), stages=[], steps=[], events=0)
            _states[key] = state
        now = time.monotonic(); stage = value.get('stage', state['stage'])
        if state['stage'] != stage:
            if state['stage'] is not None:
                state['stages'].append(dict(stage=state['stage'], wallSeconds=now-state['since'], cpuSeconds=time.process_time()-state['cpu']))
            state.update(stage=stage, since=now, cpu=time.process_time())
        event = dict(value); event.setdefault('updatedAt', time.time()); event['stageElapsedSeconds']=now-state['since']
        raw = (json.dumps(event, allow_nan=False, separators=(',', ':')) + '\n').encode()
        if len(raw) > 65536:
            raise ValueError('Progress event exceeds bounded status-reader limit')
        remaining=memoryview(raw)
        while remaining:
            written=state['stream'].write(remaining)
            if not written:raise OSError('Short progress journal write')
            remaining=remaining[written:]
        state['events'] += 1
        if 'stepStatus' in event:state['steps'].append(dict(stage=stage,status=event['stepStatus'],wallSeconds=event['stepWallSeconds'],cpuSeconds=event['stepCpuSeconds']))
        if stage in ('complete', 'failed'):
            os.fsync(state['stream'].fileno())
            report = dict(contract='miphys-stage-timings-v150', scope='coordinator wall and CPU seconds; worker time is separate', progressEvents=state['events'], stages=state['stages'], steps=state['steps'])
            temp = folder / 'stage-timings-v150.json.tmp'
            temp.write_text(json.dumps(report, indent=2)); temp.replace(folder / 'stage-timings-v150.json')
            path.write_text(json.dumps(event))
    return True


def read(path):
    path = Path(path)
    with _lock:
        try:
            with (path.parent / journal_name(path)).open('rb') as stream:
                stream.seek(0, 2); length = stream.tell()
                stream.seek(max(0, length-131072)); data = stream.read()
            lines = data.split(b'\n')[:-1]
            for line in reversed(lines):
                try: return json.loads(line)
                except (ValueError, UnicodeDecodeError): continue
        except FileNotFoundError:
            pass
    return json.loads(path.read_text())


def close():
    for state in _states.values():
        if not state['stream'].closed:
            state['stream'].close()

atexit.register(close)


def atomic(path, value):
    """Commit data before scientific manifests; journal progress without replacement."""
    if publish(path, value):
        return
    import miphys_array_store_v150 as arrays
    from miphys_attenuation_v66 import atomic as original_atomic
    arrays.commit()
    original_atomic(path, value)


def stage(label):
    """Time the entire postprocessing entry point, including its storage commit."""
    import functools
    def decorate(function):
        @functools.wraps(function)
        def wrapped(root, *args, **kwargs):
            if label=='Physical counts' and args and not args[0].get('countStatisticsModel'):
                return function(root,*args,**kwargs)
            folder=Path(root);start=time.monotonic();cpu=time.process_time()
            publish(folder/'progress.json',dict(stage=label))
            try:
                result=function(root,*args,**kwargs)
            except BaseException:
                status='failed';raise
            else:
                status='complete';return result
            finally:
                publish(folder/'progress.json',dict(stage=label,stepStatus=locals().get('status','failed'),stepWallSeconds=time.monotonic()-start,stepCpuSeconds=time.process_time()-cpu))
        return wrapped
    return decorate
