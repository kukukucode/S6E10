"""Cross-environment audit regression for the actual recorded one-ULP drift."""
import copy
import unittest

from s6e10.tabm_blend_poc import portable_selection


class PortableSelectionTests(unittest.TestCase):
    def setUp(self):
        self.saved = dict(selected='control', auc=dict(control=.960104567066727,
            diversified=.960081826216871), delta=-2.2740849855984457e-05,
            min_gain=.00005, dependencies={'member': 'immutable-hash'})
        self.recomputed = copy.deepcopy(self.saved)
        self.recomputed['auc'] = dict(control=.9601045670667271, diversified=.9600818262168711)

    def test_recorded_one_ulp_drift_without_mutating_lock(self):
        snapshot = copy.deepcopy(self.saved)
        self.assertEqual(portable_selection(self.saved, self.recomputed), self.saved)
        self.assertEqual(snapshot, self.saved)

    def test_changed_decision_delta_threshold_or_dependency_rejected(self):
        for field, value in [('selected', 'diversified'), ('delta', 0),
                             ('min_gain', .00005+1e-16), ('dependencies', {'member': 'changed'})]:
            with self.subTest(field=field):
                bad = copy.deepcopy(self.recomputed)
                bad[field] = value
                with self.assertRaises(ValueError):
                    portable_selection(self.saved, bad)

    def test_material_auc_drift_and_invalid_scalars_rejected(self):
        for value in (.960104567066727+1e-13, float('nan'), float('inf'), -1., 2., True):
            with self.subTest(value=value):
                bad = copy.deepcopy(self.recomputed)
                bad['auc']['control'] = value
                with self.assertRaises(ValueError):
                    portable_selection(self.saved, bad)

    def test_missing_or_extra_lock_fields_rejected(self):
        for extra in (False, True):
            bad = copy.deepcopy(self.recomputed)
            if extra:
                bad['extra'] = True
            else:
                del bad['dependencies']
            with self.assertRaises(ValueError):
                portable_selection(self.saved, bad)
