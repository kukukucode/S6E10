"""Meaningful tie, endpoint and representation boundaries for submission blends."""
import unittest
import numpy as np
from s6e10.tabm_more_poc import RECIPES, mix_members


class MorePoCTests(unittest.TestCase):
    def test_pure_network_endpoint_ignores_core(self):
        nn = np.array([[.1, .7, .9], [.3, .5, .8]])
        np.testing.assert_array_equal(mix_members(np.zeros_like(nn), nn, RECIPES[2]), nn.mean(0))
        np.testing.assert_array_equal(mix_members(np.ones_like(nn), nn, RECIPES[2]), nn.mean(0))

    def test_rank_ties_and_monotone_component_invariance(self):
        core = np.array([[.1, .1, .5, .9]])
        nn = np.array([[.2, .8, .8, .9]])
        np.testing.assert_array_equal(mix_members(core, nn, RECIPES[3]), [.15625, .4375, .53125, .875])
        np.testing.assert_array_equal(mix_members(core, nn, RECIPES[3]),
                                      mix_members(core**2, nn**3, RECIPES[3]))

    def test_logit_extremes_finite_and_rank_differs_from_probability(self):
        core = np.array([[0., 1., 0., 1.]])
        nn = np.array([[0., 1., 1., 0.]])
        actual = mix_members(core, nn, RECIPES[4])
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(((actual > 0) & (actual < 1)).all())
        self.assertLess(actual[3], actual[2])
        self.assertFalse(np.array_equal(actual, mix_members(core, nn, RECIPES[3])))

    def test_invalid_inputs_and_unfrozen_recipes_rejected(self):
        for core, nn in [(np.array([[np.nan]]), np.array([[.1]])),
                         (np.array([[.1]]), np.array([[1.1]])),
                         (np.ones((2, 2)), np.ones((1, 2))),
                         (np.array([]), np.array([]))]:
            with self.assertRaises(ValueError):
                mix_members(core, nn, RECIPES[0])
        with self.assertRaises(ValueError):
            mix_members(np.array([[.5]]), np.array([[.5]]), ('new', 'probability', .9))
