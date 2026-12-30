"""Production selection and small receipts for the validated v199 wire format.

This module changes storage only. No layout preflight or numerical approximation.
Unsupported configurations keep the ordinary float64 records.
"""
import json
from pathlib import Path
import miphys_array_store_v150 as arrays

CONTRACT = 'miphys-subset-latent-storage-v211'
REPORT = 'subset-latent-storage-v211.json'


def policy(request, source, op, *, use_blur=False, timing=None, empirical=None):
    version = request.get('subsetLatentStorageVersion', 0)
    if type(version) is not int or version not in (0, 199):
        raise ValueError('Unknown subset latent storage version')
    corrections = request.get('corrections', {})
    physics = source.get('acquisitionPhysics', {})
    checks = [
        (version == 199, 'Legacy storage requested'),
        (request.get('kind') == 'reconstruction' and source.get('kind') == 'acquisition', 'Saved acquisition reconstruction required'),
        (type(request.get('subsets')) is int and 2 <= request['subsets'] <= 8, 'Supported OSEM subset count is 2 through 8'),
        (bool(corrections.get('empiricalDetector')) and bool(source.get('empiricalDetectorModel')), 'Saved #12 correction must be enabled'),
        (bool(op.manifest.get('directionalDetectorOperator')), 'Directional operator required'),
        (bool(op.chunks) and all(isinstance(c.get('factorized'), dict) and c['factorized'].get('format') == 'directional-regenerated-f64-v142' for c in op.chunks), 'Operator storage outside the validated scope'),
        (not use_blur and not timing and empirical is None, 'Scalar directional predictions required'),
        (not any(v for k, v in corrections.items() if k not in ('empiricalDetector', 'attenuation')), 'Additional corrections use legacy storage'),
        (not any(v for k, v in physics.items() if k not in ('empiricalDetector', 'attenuation', 'countStatistics')), 'Additional acquisition effects use legacy storage'),
        (not request.get('reportUnsupportedMcBins'), 'Unsupported-bin audit uses legacy storage'),
    ]
    reason = next((reason for ok, reason in checks if not ok), 'Validated directional OSEM subset storage')
    active = all(ok for ok, _ in checks)
    return dict(contract=CONTRACT, requestedVersion=version, effectiveVersion=199 if active else 0,
                format='MIPHS199' if active else 'float64-npy', reason=reason,
                precision='float64', selectedZerosRetained=True, quantization=False,
                subsets=request.get('subsets', 1))


def receipt(root, selected):
    path = Path(root) / REPORT
    previous = json.loads(path.read_text()) if path.exists() else {}
    forwards = previous.get('forwardPasses', []) if previous.get('contract') == CONTRACT and previous.get('effectiveVersion') == selected['effectiveVersion'] else []
    report = dict(selected, forwardPasses=forwards)
    if forwards:
        report['maxSerializedRecordBytes'] = max(r['serializedRecordBytes'] for r in forwards)
    return report


def record_forward(report, root, op, iteration, subset):
    """Inspect committed index metadata; never scan/read the latent payload."""
    arrays.commit()
    folder = Path(root) / 'intrinsic-latent'
    serialized = sum(arrays.size(folder / ('%06d.npy' % i)) for i in range(len(op.chunks)))
    row = dict(iteration=iteration, subset=subset, chunks=len(op.chunks),
               serializedRecordBytes=serialized,
               denseFloat64PayloadBytes=sum(int(c['pairs']) * 8 for c in op.chunks))
    # A resumed, uncommitted subset can be recomputed; replace its attempt receipt.
    report['forwardPasses'] = [r for r in report['forwardPasses'] if (r['iteration'], r['subset']) != (iteration, subset)] + [row]
    report['maxSerializedRecordBytes'] = max(r['serializedRecordBytes'] for r in report['forwardPasses'])
    return report
