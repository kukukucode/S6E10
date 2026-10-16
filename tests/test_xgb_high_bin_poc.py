import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import xgboost as xgb

from s6e10 import xgb_high_bin_poc as experiment


class HighBinTests(unittest.TestCase):
    def test_only_histogram_resolution_changes_between_recipes(self):
        control=experiment.parameters(256)
        challenger=experiment.parameters(4096)
        self.assertEqual({k:v for k,v in control.items() if k!='max_bin'},
                         {k:v for k,v in challenger.items() if k!='max_bin'})
        self.assertEqual(control['device'],'cpu')
        self.assertNotIn('early_stopping_rounds',experiment.parameters(4096,37))
        for b,r in [(255,None),(4096,0),(4096,2001),(4096,1.5)]:
            with self.assertRaises(ValueError):experiment.parameters(b,r)

    def test_h_and_sealed_cannot_enter_tuning_or_calibration_fit(self):
        ctx=dict(frames=pd.DataFrame({'id':range(12)}),labels=pd.Series([0,1]*6),
            arrays={'selection':np.array([6,7]),'sealed':np.array([8,9]),
                    'tune_fit':np.array([0,1]),'tune_valid':np.array([2,3])},
            splits={'calibration':[(np.array([0,1,2,3]),np.array([10,11]))],
                    'final':[(np.array([0,1,6,7,8,9]),np.array([10,11]))]})
        experiment.identity('frozen',ctx,'tune',0,256)
        experiment.identity('frozen',ctx,'final',0,4096,17,'lock')
        with self.assertRaises(ValueError):experiment.identity('frozen',ctx,'final',0,256,17,'lock')
        with self.assertRaises(ValueError):experiment.identity('frozen',ctx,'final',0,4096,17)
        for forbidden in (6,8):
            ctx['arrays']['tune_valid']=np.array([2,forbidden])
            with self.assertRaises(ValueError):experiment.task_rows(ctx,'tune',0)
            ctx['splits']['calibration']=[(np.array([0,1,forbidden]),np.array([10,11]))]
            with self.assertRaises(ValueError):experiment.task_rows(ctx,'calibration',0)

    def test_saved_tuning_predictions_use_best_round_and_detect_corruption(self):
        xf=pd.DataFrame({'numeric':np.linspace(-1,1,400),
                         'category':pd.Categorical(['a','b']*200)})
        y=(xf.numeric>0).astype(int)
        with tempfile.TemporaryDirectory() as tmp,patch.object(experiment,'MAX_ROUNDS',8),patch.object(experiment,'PATIENCE',2):
            ident=dict(phase='tune',parameters=experiment.parameters(4096),rounds=None)
            folder=Path(tmp)/'fit'
            p,meta=experiment.create_fit(folder,ident,xf,xf,y,y)
            self.assertLess(meta['rounds'],meta['evaluated_rounds'])
            self.assertFalse(meta['hit_round_cap'])
            model=xgb.XGBClassifier();model.load_model(folder/'model.ubj')
            matrix,_=experiment.diversity.xgb_input(xf)
            expected=model.predict_proba(matrix,iteration_range=(0,meta['rounds']))[:,1].astype(np.float64)
            np.testing.assert_array_equal(p,expected)
            broken=folder/'predictions.npz';raw=broken.read_bytes();broken.write_bytes(raw+b'x')
            with self.assertRaisesRegex(ValueError,'bytes'):experiment.checked_fit(folder,ident,len(xf))
            broken.write_bytes(raw)
            (folder/'summary.json').unlink()
            with self.assertRaisesRegex(ValueError,'Partial'):experiment.checked_fit(folder,ident,len(xf))

    def test_cap_is_reported_without_expanding_or_discarding_candidate(self):
        xf=pd.DataFrame({'x':np.arange(100,dtype=float)})
        y=np.tile([0,1],50)
        with tempfile.TemporaryDirectory() as tmp,patch.object(experiment,'MAX_ROUNDS',3),patch.object(experiment,'PATIENCE',20):
            ident=dict(phase='tune',parameters=experiment.parameters(256),rounds=None)
            p,meta=experiment.create_fit(Path(tmp)/'fit',ident,xf,xf,y,y)
            self.assertTrue(meta['hit_round_cap'])
            self.assertEqual(meta['evaluated_rounds'],3)
            locked=experiment.derive_lock({b:(p,dict(meta,identity=dict(ident,max_bin=b))) for b in experiment.BINS})
            self.assertTrue(all(1<=r<=3 for r in locked['rounds'].values()))

    def test_member_fit_never_receives_validation_labels(self):
        xf=pd.DataFrame({'x':np.arange(100,dtype=float)})
        y=np.tile([0,1],50)
        ident=dict(phase='final',parameters=experiment.parameters(4096,3),rounds=3)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'Only tune'):
                experiment.create_fit(Path(tmp)/'wrong',ident,xf,xf,y,y)
            p,meta=experiment.create_fit(Path(tmp)/'ok',ident,xf,xf,y)
            self.assertIsNone(meta['auc'])
            self.assertIsNone(meta['evaluated_rounds'])
            self.assertEqual(meta['rounds'],3)

    def test_group_missing_or_one_class_auc_is_undefined(self):
        y=np.array([0,1,1,0])
        predictions={k:np.array([.1,.8,.7,.3]) for k in
                     ('baseline59','xgb256','xgb4096','blend256','blend4096')}
        groups=pd.DataFrame({g:['a','b','b',None] for g in experiment.shared.GROUPS})
        result=experiment.diagnostic(y,predictions,groups)
        self.assertTrue(all(v==0 for v in result['overall']['contrasts'].values()))
        self.assertTrue(all(e['auc']['blend4096'] is None for entries in result['groups'].values() for e in entries))

    def test_plan_rejects_changed_bins_weight_source_and_runtime(self):
        plan=dict(experiment=experiment.EXPERIMENT,bins=list(experiment.BINS),max_rounds=2000,patience=100,
            xgb_weight=.1,n_members=5,new_xgb_fits=17,submission_bins=[4096],
            source_sha256=experiment.source_fingerprint(),producer_source_sha256=experiment.shared.saved.producer.source_fingerprint(),
            execution_versions=experiment.versions(),parameters={str(b):experiment.parameters(b) for b in experiment.BINS})
        experiment.validate_plan(plan)
        for key,value in [('bins',[4096]),('xgb_weight',.25),('source_sha256','wrong'),
                          ('execution_versions',{}),('submission_bins',[256,4096])]:
            with self.subTest(key=key),self.assertRaises(ValueError):experiment.validate_plan(dict(plan,**{key:value}))
