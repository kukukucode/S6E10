import unittest

import numpy as np

from s6e10 import ensemble_order_poc as experiment


class EnsembleOrderTests(unittest.TestCase):
    def test_average_ties_constant_and_float64_precision(self):
        np.testing.assert_array_equal(experiment.midrank([2,2,5,9]),[.25,.25,.625,.875])
        np.testing.assert_array_equal(experiment.midrank(np.ones((5,4))),np.full((5,4),.5))
        np.testing.assert_array_equal(experiment.midrank([.5,np.nextafter(.5,1)]),[.25,.75])
        for bad in [[],[0,np.nan],[np.inf,1]]:
            with self.assertRaises(ValueError):experiment.midrank(bad)

    def test_two_rank_orders_and_no_cat_formula(self):
        lgb=np.array([[.1,.9,.4],[.8,.2,.5],[.3,.1,.8],[.2,.7,.4],[.7,.3,.4]])
        cat=np.full((5,3),.3)
        nn=np.array([[.9,.1,.3],[.4,.8,.5],[.1,.7,.4],[.2,.5,.6],[.8,.2,.1]])
        out=experiment.recipes(lgb,cat,nn)
        self.assertEqual(tuple(out),experiment.NAMES)
        np.testing.assert_array_equal(out['no_cat75'],(.25*lgb+.75*nn).mean(0))
        core=.75*lgb+.25*cat
        np.testing.assert_array_equal(out['rank_average75'],
            .25*experiment.midrank(core.mean(0))+.75*experiment.midrank(nn.mean(0)))
        self.assertFalse(np.array_equal(out['rank_average75'],out['rank_member75']))
        with self.assertRaises(ValueError):experiment.recipes(lgb[:4],cat,nn)

    def test_no_cat_is_invariant_to_cat_changes(self):
        lgb=np.tile([.2,.8],(5,1));nn=np.tile([.6,.4],(5,1))
        first=experiment.recipes(lgb,np.zeros((5,2)),nn)
        other=experiment.recipes(lgb,np.ones((5,2)),nn)
        np.testing.assert_array_equal(first['no_cat75'],other['no_cat75'])
        self.assertFalse(np.array_equal(first['p75'],other['p75']))

    def test_empty_one_class_scores_undefined(self):
        for y in [np.array([],dtype=int),np.array([1,1])]:
            out=experiment.scores(y,{k:np.ones(len(y)) for k in experiment.NAMES})
            self.assertTrue(all(v is None for v in out['auc'].values()))
            self.assertTrue(all(v is None for v in out['contrasts'].values()))
