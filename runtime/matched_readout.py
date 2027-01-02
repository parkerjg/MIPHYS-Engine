"""AB6 detector face blocks produced by the native reconstruction forward projector."""
from pathlib import Path
import hashlib
import json
import numpy as np
from plan import digest

OPERATOR = dict(name='Step 3 independent endpoint means, 9x9', samples=16,
                formula='mean(P_A) * mean(P_B)', tangentialHalfWidth=4, axialHalfWidth=4,
                renormalized=False, forwardKernel='response_forward', transposeKernel='response_back')
CONTRACT = 'miphys-br200-matched-9x9-readout-v1'
COUNTS_CONTRACT = 'miphys-br200-matched-9x9-counts-v2'


def count_model(request):
    model = request.get('countStatisticsModel')
    if bool(request.get('acquisitionPhysics', {}).get('countStatistics')) != (model is not None):
        raise ValueError('Physical counts flag does not match the frozen acquisition model')
    if model is not None:
        from miphys_count_statistics_v96 import validate
        validate(model)
    return model


def identity(st, plan):
    src = Path(__file__).parent
    # The reporting process has the staged reconstruction request only.
    model = count_model(st['q']) if 'q' in st else st.get('r', {}).get('countStatisticsModel')
    metadata = dict(contract=CONTRACT, operator=OPERATOR,
                acquisition=str(st['acq']), acquisitionRequestSha=digest(st['acq']/'request.json'),
                geometrySha=plan['geometryManifestSha256'], responseSha=plan['responseManifestSha256'],
                dimensions=plan['dimensions'], incidentLORs=plan['incidentPairs'])
    if plan.get('detectorOperator')=='geometric':
        from geometric_detector import OPERATOR as GEOMETRIC
        models=plan['detectorModels']
        files=['geometric_detector.py','geometry.cpp']
        if 'detectorPsf' in models:
            files.append('miphys_intrinsic_psf_v93.py')
            metadata['detectorGeometrySha256']=digest(Path(plan['geometry'])/'detectors.npz')
        crystal=st['q']['acquisitionPhysics'].get('crystalVariation') if 'q' in st else st.get('r',{}).get('acquisitionCrystalVariation')
        if crystal:files.extend(['combined_detector.py','miphys_crystals_v107.py','miphys_projector_v2.py'])
        if 'energyEfficiency' in models:files.extend(['miphys_projector_v2.py','miphys_energy_efficiency_v95.py'])
        implementation={}
        for name in files:
            # Website staging places its frozen dependencies alongside the AB6 runtime.
            path=src/name if (src/name).is_file() else src.parent/name
            implementation[name]=digest(path)
        metadata.update(contract='miphys-ab6-geometric-readout-v1',operator=GEOMETRIC,
                        detectorModels=models,responseImplementation=implementation)
    else:
        metadata['responseImplementation']={name:digest(src/name) for name in (
            'response.cpp','directional_9x9.cpp','miphys_directional_native_v146.cpp')}
    if (st['q'].get('acquisitionPhysics', {}).get('positronRange') if 'q' in st
            else st.get('r', {}).get('acquisitionPositronRange')):
        from range_image import range_receipt
        receipt = range_receipt(st)
        st['rangeReceipt'] = receipt
        metadata['positronRange'] = dict(modelSha256=receipt['model']['modelSha256'],
            isotope=receipt['model']['isotope'], materialMapSha256=receipt['model']['materialMapSha256'],
            kernelSha256={label: item['sha256'] for label, item in receipt['kernels'].items()})
    if 'angularInventory' in st or ('q' not in st and st.get('r',{}).get('savedAngularVersion')==313):
        metadata['nonCollinearity']=plan['angularWeights']
    elif (st['q'].get('acquisitionPhysics', {}).get('nonCollinearity') if 'q' in st
            else st.get('r', {}).get('acquisitionGaussianNonCollinearity')):
        from angular_image import angular_receipt
        st['angularReceipt'], metadata['nonCollinearity'] = angular_receipt(st)
    if (st['q']['acquisitionPhysics'].get('crystalVariation') if 'q' in st
            else st.get('r',{}).get('acquisitionCrystalVariation')):
        metadata['crystalVariation'] = 'entrance-and-assigned-mask-v107' if plan.get('detectorOperator')=='geometric' else 'assigned-channel-v107'
    if (st['q']['acquisitionPhysics'].get('randoms') if 'q' in st else st.get('r',{}).get('matchedRandomsVersion')==1):
        from random_background import read_receipt
        st['randomsReceipt'] = read_receipt(st, plan)
        metadata['randoms'] = st['randomsReceipt'][0]
    if st.get('r',{}).get('matchedScatterVersion')==1:
        from scatter_background import read_receipt
        st['scatterReceipt']=read_receipt(st,plan)
        metadata['scatter']=st['scatterReceipt'][0]
    if st.get('r',{}).get('matchedRateVersion')==1:
        from rate_survival import receipt as rate_receipt
        metadata['rateEffects'],st['electronics']=rate_receipt(st,plan)
    if 'timing' in plan:
        metadata['timing']=plan['timing']
        metadata['timingImplementation']={}
        for name in ('tof_apply.cpp','miphys_saved_timing_v311.cpp','tof.py'):
            path=src/name if (src/name).is_file() else src.parent/name
            metadata['timingImplementation'][name]=digest(path)
        if plan['timing']['model']!=st.get('q',st.get('r',{})).get('tofModel'):
            raise ValueError('Saved TOF readout model differs')
    if model is not None:
        metadata.update(contract='miphys-ab6-geometric-counts-v1' if plan.get('detectorOperator')=='geometric' else COUNTS_CONTRACT, countStatisticsModel=model)
    hm = st.get('q',{}).get('monteCarlo')
    if hm:
        metadata.update(contract='miphys-hm-counts-v1', monteCarlo=hm)
    return metadata


def block_name(a, b):
    return f'{a:04d}-{b:04d}.npy'


def read_manifest(folder, st, plan):
    manifest = json.loads((folder/'blocks.json').read_text())
    if 'arrayIndexSha256' in manifest:
        from miphys_array_store_v150 import INDEX
        if digest(folder / INDEX) != manifest['arrayIndexSha256']:
            raise ValueError('Measurement array index changed')
    expected = identity(st, plan)
    if 'timingIndexSha256' in manifest:
        if digest(folder/'timing'/'arrays-v150.json') != manifest['timingIndexSha256']:
            raise ValueError('Timing index changed')
    elif 'timingImplementation' in expected:
        # Only the pre-packed v311 Python serializer is compatible. The native
        # kernel hashes and the complete frozen model still have to match.
        previous = '0e4eb9715110d31db0ee2bb3df5c0b386e3b52303363a761adc08d53494ce507'
        if manifest['identity']['timingImplementation']['tof.py'] == previous:
            expected['timingImplementation']['tof.py'] = previous
    model = expected.get('countStatisticsModel')
    if manifest.get('contract') != expected['contract'] or manifest.get('identity') != expected:
        raise ValueError(f'{folder} is not the matched acquisition for this reconstruction')
    if manifest.get('complete') is not True or not manifest['blocks']:
        raise ValueError(f'Incomplete matched readout: {folder}')
    if 'monteCarlo' in expected:
        from miphys.monte_carlo import validate_readout
        validate_readout(manifest)
    elif model is not None:
        stats = manifest['physicalCounts']
        settings = model['settings']
        if (stats['poisson'] is not settings['poisson'] or stats['seed'] != settings['seed']
                or stats['durationSeconds'] != settings['durationSeconds'] or stats['isotope'] != model['isotope']
                or stats['exposureSeconds'] != model['exposureSeconds'] or stats['units'] != 'coincidence counts'
                or stats['measuredCounts'] != manifest['measuredSignal']
                or not np.isfinite(stats['expectedCounts']) or stats['expectedCounts'] <= 0
                or (not model['settings']['poisson'] and stats['expectedCounts'] != stats['measuredCounts'])):
            raise ValueError('Invalid physical count totals')
    if 'scatter' in expected:
        scatter=manifest.get('scatter',{})
        pre=scatter.get('before',float('nan'));post=scatter.get('after',float('nan'))
        if (not np.isfinite(pre) or not 0<=post<=pre*(1+1e-12) or
                not np.isclose(pre,st['scatterReceipt'][1]['singleSum']+st['scatterReceipt'][1]['doubleSum'],rtol=2e-12,atol=0)):
            raise ValueError('Invalid matched scatter expectation')
    if 'rateEffects' in expected and 'monteCarlo' not in expected:
        record=manifest.get('rateEffects',{})
        for component in ('primary','random'):
            before=record.get(component+'BeforeCounts',float('nan'))
            after=record.get(component+'AfterCounts',float('nan'))
            if not (np.isfinite(before) and np.isfinite(after) and 0<=after<=before*(1+1e-12)):
                raise ValueError('Invalid saved '+component+' electronics counts')
        if (not 0<=record.get('minimumCoincidenceLive',float('nan'))<=1 or
                not np.isclose(record['primaryAfterCounts']+record['randomAfterCounts']+manifest.get('scatter',{}).get('after',0)*stats['exposureSeconds'],
                               stats['expectedCounts'],rtol=1e-10,atol=0)):
            raise ValueError('Saved electronics and prompt totals disagree')
    return manifest


def observations(folder, manifest, timing=None, generated=None):
    dims = manifest['identity']['dimensions']
    pos = dims['tangential'] * dims['axial']
    observed = {}
    positive = 0
    model = manifest['identity'].get('countStatisticsModel')
    sampled = 'monteCarlo' in manifest or (model is not None and model['settings']['poisson'])
    dtype = np.dtype('<i8' if sampled else '<f8')
    signal = 0
    if generated is not None and 'arrayIndexSha256' in manifest:
        # The index is already SHA-checked by read_manifest. Check published
        # extents without an immediate full readback of the new count stream.
        from miphys_array_store_v150 import INDEX
        index=json.loads((folder/INDEX).read_bytes())['arrays']
        extents={}
        for item in manifest['blocks']:
            entry=index[item['file']]
            pack=entry['pack']
            if Path(pack).name!=pack or entry['bytes']<=0 or entry['offset']<0:
                raise ValueError('Invalid generated readout extent')
            extents[pack]=max(extents.get(pack,0),entry['offset']+entry['bytes'])
        if any((folder/name).stat().st_size!=size for name,size in extents.items()):
            raise ValueError('Truncated generated readout')
    elif generated is not None:
        # WEBWORLD extents were checked on write. Check the published names
        # with one directory listing, then verify every count digest in RAM.
        import os
        if not {item['file'] for item in manifest['blocks']}.issubset(os.listdir(folder)):
            raise ValueError('Missing generated detector block')
    for item in manifest['blocks']:
        a,b = item['faces']
        if (not 0 <= a < b < dims['faces'] or (a,b) in observed
                or item['file'] != block_name(a,b)):
            raise ValueError('Invalid matched detector block identity')
        path = folder/item['file']
        # Verify the original count bytes before converting in place to rates.
        if generated is not None:
            y=generated.pop((a,b))
        elif 'arrayIndexSha256' in manifest:
            from miphys_array_store_v150 import load
            y = load(path, allow_pickle=False)
        else:
            y = np.load(path, allow_pickle=False)
        if (y.dtype != dtype or y.shape != (pos,pos) or not y.flags.c_contiguous
                or hashlib.sha256(memoryview(y).cast('B')).hexdigest() != item['dataSha256']):
            raise ValueError(f'Invalid matched detector block: {path}')
        if timing is not None:timing.read(item,y)
        positive += int(np.count_nonzero(y))
        signal += int(y.sum(dtype=np.int64)) if sampled else float(y.sum())
        if model is not None:
            if np.any(y < 0) or not np.isfinite(y).all():
                raise ValueError(f'Invalid detector counts: {path}')
            rates = y.view('<f8')
            np.divide(y, manifest['physicalCounts']['exposureSeconds'], out=rates)
            if not np.isfinite(rates).all():
                raise ValueError(f'Count normalization produced nonfinite rates: {path}')
            y = rates
        observed[a,b] = y
    if generated or positive != manifest['positiveBins'] or signal != manifest['measuredSignal']:
        raise ValueError('Matched detector block inventory differs from its acquisition totals')
    return observed
