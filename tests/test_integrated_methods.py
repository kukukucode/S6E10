import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10 import integrated_methods as joint
from s6e10.audit import CATEGORICAL, NUMERIC


def frame(n=160):
    rng = np.random.default_rng(942)
    f = pd.DataFrame({c:rng.integers(1,6,n) for c in NUMERIC})
    for c in CATEGORICAL:f[c] = np.where(np.arange(n)%2,'a','b')
    f['id'] = np.arange(n)
    return f


class IntegratedMethodsTests(unittest.TestCase):
    def test_all_calibration_fits_exclude_exact59_h_and_sealed(self):
        ctx = dict(arrays=dict(selection=np.array([7]), sealed=np.array([8])),
                   splits=dict(calibration=[(np.array([0,1]),np.array([9]))], final=[(np.array([7,8]),np.array([10]))]))
        np.testing.assert_array_equal(joint.rows(ctx,'calibration',0)[0],[0,1])
        np.testing.assert_array_equal(joint.rows(ctx,'final',0)[0],[7,8])
        ctx['splits']['calibration'][0] = (np.array([0,7]), np.array([9]))
        with self.assertRaisesRegex(ValueError,'H/sealed'):joint.rows(ctx,'calibration',0)

    def test_held_labels_do_not_change_either_family_features(self):
        f=frame();y=pd.Series(np.arange(len(f))%2);fit=np.arange(120);query=np.arange(120,160)
        source=np.linspace(.1,.9,len(f),dtype=np.float32)
        for family in ('lgb','cat'):
            ctx=dict(frames=f,labels=y.copy())
            a,b=joint.features(ctx,family,fit,query,42,source)
            ctx['labels'].iloc[query]=1-ctx['labels'].iloc[query]
            c,d=joint.features(ctx,family,fit,query,42,source)
            pd.testing.assert_frame_equal(a,c);pd.testing.assert_frame_equal(b,d)
            self.assertEqual(a.shape[1],27 if family=='lgb' else 61)

    def test_fixed_five_member_formula_and_missing_member_rejection(self):
        a=np.full((5,3),.2);b=np.full((5,3),.8);c=np.full((5,3),.6)
        np.testing.assert_allclose(joint.combine(a,b,c),.475)
        with self.assertRaises(ValueError):joint.combine(a[:4],b,c)
        c[4,0]=np.nan
        with self.assertRaises(ValueError):joint.combine(a,b,c)

    def test_later_partial_cache_is_never_implicitly_refitted(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'final_4_cat_42';folder.mkdir();(folder/'identity.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Partial/corrupt'):
                joint.check_folder(folder,{'identity.json','summary.json','model.cbm','predictions.npz'},{})

    def test_fixed_member_does_not_receive_validation_labels(self):
        from s6e10.models import BaselineConfig
        f=frame();ctx=dict(frames=f,labels=pd.Series(np.arange(len(f))%2),
            arrays=dict(selection=np.array([140]),sealed=np.array([141])),
            splits=dict(final=[(np.arange(120),np.arange(120,160))]))
        seen={}
        def fit(x,y,cfg,variant,**kwargs):
            seen.update(kwargs)
            raise RuntimeError('stop before fixture fit')
        with tempfile.TemporaryDirectory() as d, patch.object(joint.saved.producer.base,'fit_lgb',side_effect=fit):
            ident=dict(feature_seed=42,rounds=7)
            with self.assertRaisesRegex(RuntimeError,'stop before'):
                joint.create_task(Path(d),ident,ctx,BaselineConfig(),'final',0,'lgb',42,np.zeros(len(f),np.float32))
        self.assertEqual(seen,dict(rounds=7))
