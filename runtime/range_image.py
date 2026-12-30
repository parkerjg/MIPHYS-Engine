"""Apply the acquisition's frozen native-grid source operators to selected AB6 volumes."""
import json
from time import perf_counter

import numpy as np


def range_receipt(st):
    from miphys_positron_range_v69 import descriptor, summary

    receipt = json.loads((st['acq'] / 'positron-range.json').read_bytes())
    if 'q' in st:
        model = descriptor(st['q'])
        if model is None or not model.get('kernels'):
            raise ValueError('The acquisition lacks frozen positron-range kernels')
        if receipt['model'] != summary(model):
            raise ValueError('Positron range receipt and frozen acquisition model differ')
    return receipt


def annihilation_source(st, truth, receipt):
    from miphys_array_store_v150 import load

    path = st['acq'] / 'annihilation-source.npy'
    x = np.ascontiguousarray(load(path, allow_pickle=False), dtype='<f8')
    if (x.shape != tuple(st['shape']) or not np.isfinite(x).all() or (x < 0).any()
            or not np.isclose(truth.sum(), receipt['sourceSum'], rtol=2e-12, atol=0.)
            or not np.isclose(x.sum(), receipt['annihilationSum'], rtol=2e-12, atol=0.)):
        raise ValueError('Saved annihilation source differs from the frozen range receipt')
    return x.reshape(-1)


class SelectedImageModel:
    """Expand the selected image once and apply the native source operators in order."""

    def __init__(self, st, range_report=None, angular=False):
        self.shape = st['shape']
        self.factor = st['factor']
        self.native_shape = tuple(st['m']['configuration']['grid'][::-1])
        self.slab = slice(st['start'], st['start'] + self.shape[0] * self.factor)
        self.full = tuple(self.shape) == self.native_shape
        self.operators = []
        self.seconds = {}
        if range_report is not None:
            from miphys_positron_range_v69 import operator
            displacement = operator(st['m']['configuration'], st['q']['positronRangeModel'])
            if {k: v['sha256'] for k, v in range_report['kernels'].items()} != {
                    k: v['sha256'] for k, v in displacement.reports.items()}:
                raise ValueError('Range stencil differs from acquisition')
            for component in displacement.components.values():
                component.kernel = np.array(component.kernel, copy=True)
            self.operators.append(('range', displacement))
        if angular:
            from miphys_gaussian_noncollinearity_v82 import operator
            gaussian = operator(st['m']['configuration'], st['q']['nonCollinearityModel'])
            saved = st['angularReceipt']['discretization']
            if gaussian.reports.keys() != saved.keys():
                raise ValueError('Angular voxel materials differ from acquisition')
            for label, report in gaussian.reports.items():
                axes = saved[label].get('componentAxisLengthsZYX')
                mass = saved[label].get('retainedStencilMass', -1.)
                if (axes != report['componentAxisLengthsZYX'] or not np.isclose(
                        mass, report['retainedStencilMass'], rtol=2e-13, atol=1e-15)):
                    raise ValueError('Angular voxel kernels differ from acquisition')
            self.operators.append(('angular', gaussian))

    def forward(self, x):
        native = x.reshape(self.shape)
        if not self.full:
            native = np.zeros(self.native_shape)
            native[self.slab].reshape(self.shape[0], self.factor, *self.shape[1:])[:] = x.reshape(self.shape)[:, None]
        for key, model in self.operators:
            start = perf_counter()
            native = model.forward(native)
            self.seconds[key+'ForwardSeconds'] = perf_counter() - start
        return np.ascontiguousarray(native).reshape(-1)

    def transpose(self, values):
        native = values.reshape(self.native_shape)
        for key, model in reversed(self.operators):
            start = perf_counter()
            native = model.transpose(native)
            self.seconds[key+'TransposeSeconds'] = perf_counter() - start
        if not self.full:
            native = native[self.slab].reshape(self.shape[0], self.factor, *self.shape[1:]).sum(axis=1)
        return np.ascontiguousarray(native).reshape(-1)


class SelectedRange(SelectedImageModel):
    """Compatibility for the range-only wrapper."""

    def __init__(self, st, receipt):
        super().__init__(st, range_report=receipt)
        self.op = self.operators[0][1]
