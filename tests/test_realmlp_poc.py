import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10.realmlp_poc import baseline_prediction, fit_member, fixed_blend, member_splits
from s6e10.audit import fingerprint


class RealMLPPoCTests(unittest.TestCase):
    def test_calibration_members_all_exclude_common_h_and_sealed(self):
        split,members = member_splits(np.tile([0,1],500))
        for fit in members['calibration']:
            self.assertFalse(np.intersect1d(fit,split['sealed']).size)
            self.assertFalse(np.intersect1d(fit,split['outer_held']).size)
        self.assertTrue(set.union(*(set(a) for a in members['final'])) == set(range(1000)))
        self.assertTrue(any(np.intersect1d(a,split['sealed']).size for a in members['final']))

    def test_fixed_blend_requires_five_complete_valid_members(self):
        base = np.array([.1,.5,.9])
        members = np.tile([.8,.3,.2],(5,1))
        np.testing.assert_allclose(fixed_blend(base,members),.9*base+.1*members.mean(axis=0))
        with self.assertRaises(ValueError):
            fixed_blend(base,members[:4])
        members[0,0] = np.nan
        with self.assertRaises(ValueError):
            fixed_blend(base,members)

    def test_baseline_content_and_id_order_are_both_locked(self):
        sample = pd.DataFrame({'id':[4,7],'satisfaction':[0.,0.]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'submission.csv'
            pd.DataFrame({'id':[4,7],'satisfaction':[.2,.8]}).to_csv(path,index=False)
            with patch('s6e10.realmlp_poc.BASELINE_SHA',fingerprint(path)):
                np.testing.assert_allclose(baseline_prediction(path,sample),[.2,.8])
                with self.assertRaises(ValueError):
                    baseline_prediction(path,sample.iloc[::-1])
            with self.assertRaises(ValueError):
                baseline_prediction(path,sample)

    def test_partial_member_stops_before_model_import_or_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'member'
            folder.mkdir()
            (folder/'manifest.json').write_text('{}')
            (folder/'model.pkl').write_bytes(b'interrupted')
            with patch('s6e10.realmlp_poc.preflight',side_effect=AssertionError('must not fit')):
                with self.assertRaisesRegex(ValueError,'Partial member'):
                    fit_member(None,None,None,None,folder,{},900,True,audit_only=True)
