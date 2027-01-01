"""MIPHYS OSEM update copied from the reference pipeline."""
import numpy as np

def subset_schedule(iterations, subsets):
    """Combine interleaved native angular bins before each EM image update."""
    if type(iterations) is not int or iterations < 1:
        raise ValueError('iterations must be a positive integer')
    if type(subsets) is not int or subsets not in (1, 2, 4, 8):
        raise ValueError('subsets must be 1 (MLEM), 2, 4 or 8')
    return tuple(tuple(range(index, 8, subsets)) for index in range(subsets))


def subset_image_update(image,numerator,sensitivity,*,preserve_positive):
    """OSEM with a half step only at the zero boundary (v160).

    A subset with no positive observations through a voxel can have numerator=0
    even when another subset needs that voxel. An exact multiplicative zero is
    irreversible. For multi-subset OSEM, move halfway toward that zero instead.
    This is a coordinate-wise generalized-EM step: for numerator=0 the subset
    surrogate is -sensitivity*x, so the decrease still improves that surrogate.
    It is not an activity/prediction floor and does not change measured data.
    Normal finite positive updates retain the original operation order exactly.

    Exponent scaling recovers representable x*n/s when the intermediate n/s
    underflows or overflows. True product underflow uses the same boundary rule;
    true overflow and invalid inputs remain errors. No global OSEM convergence
    or protection from every possible forward-projection underflow is implied.
    """
    image=np.asarray(image);numerator=np.asarray(numerator);sensitivity=np.asarray(sensitivity)
    if any(a.shape!=image.shape or a.dtype!=np.dtype('float64') for a in (image,numerator,sensitivity)):
        raise ValueError('OSEM update requires matching float64 image, numerator and sensitivity')
    if any(not np.isfinite(a).all() or np.any(a<0) for a in (image,numerator,sensitivity)):
        raise ValueError('Invalid OSEM update input; no image update committed')
    observed=sensitivity>0
    with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
        factor=np.divide(numerator,sensitivity,out=np.ones_like(image),where=observed)
        result=image*factor
    # A zero image times an overflowing intermediate ratio is still zero.
    result[image==0]=0.
    repair=(image>0)&(numerator>0)&observed&((factor==0)|~np.isfinite(factor)|(result==0)|~np.isfinite(result))
    repaired=int(np.count_nonzero(repair))
    if repaired:
        x,xe=np.frexp(image[repair]);n,ne=np.frexp(numerator[repair]);s,se=np.frexp(sensitivity[repair])
        with np.errstate(over='ignore',under='ignore'):
            result[repair]=np.ldexp((x*n)/s,xe+ne-se)
    boundary=(image>0)&observed&(result==0) if preserve_positive else np.zeros(image.shape,dtype=bool)
    guarded=int(np.count_nonzero(boundary));retained=0
    if guarded:
        old=image[boundary]
        with np.errstate(under='ignore'):half=old*.5
        at_limit=half==0;retained=int(np.count_nonzero(at_limit))
        half[at_limit]=old[at_limit]
        result[boundary]=half
    if not np.isfinite(result).all() or np.any(result<0):
        raise ValueError('Invalid intrinsic OSEM result; no image update committed')
    return result,dict(contract='miphys-osem-boundary-update-v160',guardedVoxels=guarded,
        zeroNumeratorVoxels=int(np.count_nonzero(boundary&(numerator==0))),
        productUnderflowVoxels=int(np.count_nonzero(boundary&(numerator>0))),
        rescaledProducts=repaired,retainedAtFloat64Limit=retained)
