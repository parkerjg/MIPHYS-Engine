"""One catalog for the public commands and execution checks."""
import unittest

import numpy as np

from miphys import effects, _local_modules

_local_modules()
from tof import TimedBackground
from web_batch import KEYS


class Catalog(unittest.TestCase):
    def test_ids_and_ab6(self):
        rows = effects.EFFECTS
        self.assertEqual([e['id'] for e in rows], list(range(1, 13)))
        self.assertEqual(len(effects.ACQUISITION), 12)
        self.assertEqual(len(effects.CORRECTION), 11)
        self.assertEqual(tuple(e['correction'] or e['acquisition'] for e in rows), KEYS)

    def test_common_choices(self):
        all_on = {k: True for k in effects.ACQUISITION}
        for drop in (['empiricalDetector'], ['energyEfficiency', 'detectorPsf']):
            flags = {k: k not in drop for k in all_on}
            corrected = {name: flags[k] for name, k in effects.CORRECTION.items()}
            sel = effects.selection(flags, [dict(corrections={}), dict(corrections=corrected)])
            self.assertEqual(sel['corrections'], [[], [i for i in sel['acquisition'] if i != 7]])
            self.assertIn(11, sel['corrections'][1])
            self.assertFalse(effects.forward(flags)['crystalNormalization'])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            effects.selection(all_on, [])
        for flags, corrections in ((dict(scatter=True), {}), ({}, dict(tof=True)),
                                   ({}, dict(crystalNormalization=True)), ({}, dict(unknown=True))):
            with self.assertRaises(ValueError):
                effects.selection(flags, [dict(corrections=corrections)])

    def test_shared_randoms(self):
        key = (0, 1)
        rates = {key: np.array([[10., 0.]])}
        bins = [TimedBackground(rates, fraction, True) for fraction in (.125, .25, .625)]
        self.assertTrue(all(x.blocks is rates for x in bins))
        np.testing.assert_array_equal(sum(x[key] for x in bins), rates[key])
        mask = {key: rates[key] > 0}
        self.assertFalse(TimedBackground(mask, 0., False)[key].any())
        self.assertIs(TimedBackground(mask, .1, False)[key], mask[key])

if __name__ == '__main__':
    unittest.main()
