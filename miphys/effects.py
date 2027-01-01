"""Scientific choices are independent of transport, execution and storage."""
import json
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_suffix('.json').read_bytes())
EFFECTS = CATALOG['effects']
ACQUISITION = {e['acquisition'] for e in EFFECTS}
CORRECTION = {e['correction']: e['acquisition'] for e in EFFECTS if e['correction']}
OPTIONAL = ACQUISITION - {'countStatistics', 'randoms', 'attenuation', 'empiricalDetector'}


def validate(physics, recipes):
    unknown = {k for k, v in physics.items() if v} - ACQUISITION
    if unknown:
        raise ValueError(f'Unknown acquisition effects {sorted(unknown)}')
    for e in EFFECTS:
        name = e['acquisition']
        if physics.get(name):
            for other in e.get('requires', ()):
                if not physics.get(other):
                    raise ValueError(f'{name} requires {other}')
            for other in e.get('excludes', ()):
                if physics.get(other):
                    raise ValueError(f'{name} would duplicate {other}')
    for i, recipe in enumerate(recipes, 1):
        for key, active in recipe['corrections'].items():
            if key not in CORRECTION:
                raise ValueError(f'Unknown correction {key}')
            if active and not physics.get(CORRECTION[key]):
                raise ValueError(f'Reconstruction {i} requests {key} absent from the acquisition')


def selection(physics, recipes):
    """Portable record shared by planners and result checks, independent of backend."""
    validate(physics, recipes)
    return dict(schema=CATALOG['schema'],
                acquisition=[e['id'] for e in EFFECTS if physics.get(e['acquisition'])],
                corrections=[[e['id'] for e in EFFECTS if e['correction'] and
                              r['corrections'].get(e['correction'])] for r in recipes])


def forward(physics):
    return {k: k != 'crystalNormalization' and bool(physics.get(v)) for k, v in CORRECTION.items()}


def operators():
    # Lazy import keeps the portable catalog usable without MPI or SciPy.
    from . import source_models, detector_models, backgrounds, timing
    return source_models, detector_models, backgrounds, timing
