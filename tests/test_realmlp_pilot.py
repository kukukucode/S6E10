import unittest

import numpy as np
import pandas as pd

from s6e10.audit import CATEGORICAL, NUMERIC
from s6e10.realmlp_pilot import check_prediction, fit_preprocessor, partitions, transform


class RealMLPPilotTests(unittest.TestCase):
    def test_held_changes_do_not_change_fit_state_or_values(self):
        fit = pd.DataFrame({c:[1., np.nan, 3., 7.] for c in NUMERIC})
        for c in CATEGORICAL:
            fit[c] = ['a','b',None,'a']
        state = fit_preprocessor(fit)
        before, _ = transform(fit, state)
        held = fit.iloc[:2].copy()
        held.loc[:, NUMERIC] = 100000.
        held.loc[:, CATEGORICAL] = 'held_only'
        transformed, cats = transform(held, state)
        self.assertTrue((transformed[cats].astype(str) == '0').all().all())
        pd.testing.assert_frame_equal(before, transform(fit, state)[0])
        self.assertEqual(state, fit_preprocessor(fit))
        self.assertEqual(before['n0'].tolist(), [1.,3.,3.,7.])
        self.assertEqual(before['m0'].tolist(), [0.,1.,0.,0.])

    def test_all_missing_and_infinite_predictors(self):
        fit = pd.DataFrame({c:[np.nan,np.nan] for c in NUMERIC})
        for c in CATEGORICAL:
            fit[c] = [None,None]
        state = fit_preprocessor(fit)
        values, cats = transform(fit, state)
        self.assertTrue(np.isfinite(values.drop(columns=cats)).all().all())
        fit.loc[0, NUMERIC[0]] = np.inf
        with self.assertRaises(ValueError):
            fit_preprocessor(fit)
        with self.assertRaises(ValueError):
            transform(fit, state)

    def test_split_excludes_all_held_and_sealed(self):
        y = np.tile([0,1], 500)
        split = partitions(y)
        self.assertEqual(sum(len(split[k]) for k in ('fit','inner_valid','outer_held','sealed')), len(y))
        groups = [set(split[k]) for k in ('fit','inner_valid','outer_held','sealed')]
        for i, a in enumerate(groups):
            for b in groups[i+1:]:
                self.assertFalse(a & b)
        self.assertEqual(set(split['development']), set.union(*groups[:3]))

    def test_bad_probabilities_abort(self):
        check_prediction([[.2,.8],[.5,.5]],2)
        for pred in ([[0.,np.nan]], [[.8,.8]], [[-.1,1.1]], [0.5]):
            with self.assertRaises(ValueError):
                check_prediction(pred,1)
