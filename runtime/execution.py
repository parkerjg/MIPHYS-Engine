"""Read the execution decisions supplied by the caller."""
import hashlib
import json
from pathlib import Path

MODES = ('conventional', 'ultrafast', 'compare', 'onfly')


def assignment_end(assignment, start, limit):
    """Check monotone, contiguous ownership without expanding other ranks."""
    if not isinstance(assignment, dict) or type(assignment.get('retainEndpoints')) is not bool:
        raise ValueError('Invalid rank or retainEndpoints flag')
    if ('cuts' in assignment) == ('cutRuns' in assignment):
        raise ValueError('Expected exactly one boundary representation')
    if 'cuts' in assignment:
        cuts = assignment['cuts']
        if (not isinstance(cuts, list) or len(cuts) < 2 or any(type(n) is not int for n in cuts)
                or cuts[0] != start or cuts[-1] > limit
                or any(a >= b for a, b in zip(cuts, cuts[1:]))):
            raise ValueError('Invalid LOR boundaries')
        return cuts[-1]
    runs = assignment['cutRuns']
    if (not isinstance(runs, list) or len(runs) < 3 or len(runs) % 2 != 1
            or type(runs[0]) is not int or runs[0] != start):
        raise ValueError('Invalid compressed LOR boundaries')
    end = start
    for i in range(1, len(runs), 2):
        width, count = runs[i], runs[i+1]
        if (type(width) is not int or type(count) is not int or not 1 <= width <= 2147483647
                or count < 1 or count > (limit - end) // width):
            raise ValueError('Invalid group width or count')
        end += width * count
    return end


def local_assignment(settings):
    """Only expand the validated intervals owned by this MPI rank."""
    assignment = settings['assignment']
    runs = assignment.pop('cutRuns', None)
    if runs is not None:
        cuts = [runs[0]]
        for i in range(1, len(runs), 2):
            width, count = runs[i], runs[i+1]
            begin = cuts[-1]
            cuts.extend(range(begin + width, begin + width * count + 1, width))
        assignment['cuts'] = cuts
    return settings


def load_plan(path):
    raw = Path(path).read_bytes()
    plan = json.loads(raw)
    if plan['mode'] not in MODES:
        raise ValueError('Select conventional, ultrafast, compare or onfly')
    for key in ('nodes', 'ranksPerNode', 'threadsPerRank', 'incidentPairs'):
        if type(plan[key]) is not int or plan[key] < 1:
            raise ValueError(f'Expected a positive integer for {key}')
    if len(plan['ranks']) != plan['nodes'] * plan['ranksPerNode']:
        raise ValueError('Provide one LOR range per requested rank')
    end = 0
    for rank, assignment in enumerate(plan['ranks']):
        try:
            end = assignment_end(assignment, end, plan['incidentPairs'])
        except ValueError as error:
            raise ValueError(f'Invalid LOR boundaries at rank {rank}: {error}') from error
    if end != plan['incidentPairs']:
        raise ValueError('Rank ranges must cover all incident LORs exactly once')
    if type(plan.get('keepLastGroup', False)) is not bool:
        raise ValueError('keepLastGroup must be a boolean')
    for key in ('scannerRun', 'scannerPlan'):
        if not Path(plan[key]).is_absolute():
            raise ValueError(f'{key} must be an absolute path')
    if plan.get('supportAudit'):
        raise ValueError('The historical exclusion list belongs to the old readout. AB6 uses matched 9x9 measurements.')
    for key in ('matchedReadout', 'coefficientCache'):
        if plan.get(key) is not None and not Path(plan[key]).is_absolute():
            raise ValueError(f'{key} must be an absolute path if selected')
    return plan, hashlib.sha256(raw).hexdigest()


def comparison_plan_sha(plan):
    settings = {key: value for key, value in plan.items() if key != 'mode'}
    canonical = json.dumps(settings, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def rank_assignment(path, wire, requested_mode):
    if wire.rank:
        return local_assignment(json.loads(wire.hear(0).tobytes()))
    plan, sha = load_plan(path)
    comparison_sha = comparison_plan_sha(plan)
    ranks = plan.pop('ranks')
    if len(ranks) != wire.size:
        raise ValueError(f'Plan has {len(ranks)} ranks, MPI launched {wire.size}')
    mode = requested_mode if requested_mode is not None else plan['mode']
    if (mode=='onfly' or plan['mode']=='onfly') and (mode!=plan['mode'] or plan['threadsPerRank']!=1
            or plan.get('keepLastGroup') or any(not a['retainEndpoints'] for a in ranks)):
        raise ValueError('On-the-fly requires a dedicated reconstruction plan, retained endpoints and one thread per rank')
    if mode != 'acquisition' and (mode not in ('conventional', 'ultrafast', 'onfly') or plan['mode'] not in (mode, 'compare')):
        raise ValueError('Launch one reconstruction mode selected by the execution plan')
    common = dict(plan, mode=mode, executionPlanSha=sha)
    for peer in range(1, wire.size):
        wire.tell(json.dumps(dict(common, assignment=ranks[peer])).encode(), peer)
    return local_assignment(dict(common, assignment=ranks[0], comparisonPlanSha=comparison_sha))
