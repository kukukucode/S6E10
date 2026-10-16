import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10 import rating_summary_poc as experiment
from s6e10.artifacts import write_json
from s6e10.audit import RATINGS
from s6e10.models import BaselineConfig


class RatingSummaryTests(unittest.TestCase):
    def test_zero_missing_singleton_and_unfiltered_counts(self):
        raw = np.array([[0]*13, [np.nan]*13, [5]+[np.nan]*12,
                        [0, 1, 2, 3, 4, 5]+[np.nan]*7], dtype=float)
        frame = pd.DataFrame(raw, columns=RATINGS, index=[8, 4, 6, 2])
        snapshot = frame.copy(deep=True)
        features = experiment.rating_summaries(frame)
        self.assertEqual(set(features), set(experiment.CELLS)-{'baseline'})
        for mode in ('include0', 'exclude0'):
            b = features['b_'+mode]
            self.assertEqual(b.loc[8, 'rs_zero'], 13)
            self.assertEqual(b.loc[4, ['rs_low','rs_high','rs_zero']].tolist(), [0,0,0])
            self.assertEqual(b.loc[6, 'rs_std'], 0)
            self.assertEqual(b.loc[2, ['rs_low','rs_high','rs_zero']].tolist(), [2,2,1])
            self.assertTrue(features['a_'+mode].loc[4].isna().all())
            self.assertTrue(all(dtype == np.float32 for dtype in features['ab_'+mode].dtypes))
        self.assertEqual(features['a_include0'].loc[8].tolist(), [0,0,0])
        self.assertTrue(features['a_exclude0'].loc[8].isna().all())
        self.assertTrue(np.isnan(features['b_exclude0'].loc[8, 'rs_std']))
        self.assertEqual(features['a_include0'].loc[2].tolist(), [2.5,0,5])
        self.assertEqual(features['a_exclude0'].loc[2].tolist(), [3,1,5])
        self.assertAlmostEqual(features['b_exclude0'].loc[2, 'rs_std'], np.sqrt(2), places=6)
        pd.testing.assert_frame_equal(frame, snapshot)

    def test_invalid_rating_values_fail(self):
        for bad in [-1, 6, .5, np.inf, -np.inf]:
            frame = pd.DataFrame(0., index=range(2), columns=RATINGS)
            frame.iloc[0, 0] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                experiment.rating_summaries(frame)

    def test_append_aligns_by_declared_positions_preserves_categories_and_raws(self):
        common = pd.DataFrame({'f00':pd.Categorical(['a','b']), 'f01':[4.,2.]}, index=[9,1])
        extra = pd.DataFrame({'rs_mean':[1.,2.,3.,4.]}, index=[30,20,10,0])
        result = experiment.append_summary(common, extra, np.array([3,1]))
        pd.testing.assert_frame_equal(result[common.columns], common)
        self.assertEqual(result.rs_mean.tolist(), [4.,2.])
        self.assertEqual(result.index.tolist(), [9,1])

    def test_mixture_and_csv_order_roundtrip(self):
        lgb = np.arange(20).reshape(5,4)/20
        cat = np.full((5,4), .2)
        nn = np.full((5,4), .8)
        p = experiment.mix(lgb, cat, nn)
        np.testing.assert_array_equal(p, (.5*(.75*lgb+.25*cat)+.5*nn).mean(0))
        sample = pd.DataFrame({'id':[91,3,17,8], 'satisfaction':0.})
        raw = experiment.csv_bytes(sample, p)
        self.assertTrue(raw.startswith(b'id,satisfaction\n91,'))
        for bad in [np.full(4,np.nan), np.full(4,1.1), np.zeros(3)]:
            with self.assertRaises(ValueError): experiment.csv_bytes(sample, bad)
        with self.assertRaises(ValueError): experiment.mix(lgb[:4], cat, nn)

    def test_calibration_label_boundary_and_seed_identity(self):
        frame = pd.DataFrame({'id':range(10)})
        ctx = dict(frames=frame, labels=pd.Series([0,1]*5),
            arrays=dict(selection=np.array([6]), sealed=np.array([7])),
            splits={'calibration':[(np.array([0,1,2,3]),np.array([8,9]))],
                    'final':[(np.array([0,1,6,7]),np.array([8,9]))]})
        identity = experiment.task_identity('frozen',ctx,BaselineConfig(),'calibration',0,2026,'baseline')
        self.assertEqual(identity['feature_seed'],2026)
        self.assertEqual(identity['rounds'],349)
        experiment.task_identity('frozen',ctx,BaselineConfig(),'final',0,2026,'baseline')
        for forbidden in [6,7]:
            ctx['splits']['calibration']=[(np.array([0,1,forbidden]),np.array([8,9]))]
            with self.assertRaises(ValueError):
                experiment.task_identity('frozen',ctx,BaselineConfig(),'calibration',0,2026,'baseline')

    def test_fit_audit_detects_byte_corruption_and_partial_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'fit'
            xf = pd.DataFrame({'f00':np.arange(40), 'f01':np.tile([0,1],20)})
            identity = dict(rounds=2, parameters=dict(n_estimators=2, num_leaves=2,
                min_child_samples=2, n_jobs=1, verbosity=-1))
            prediction, meta = experiment.create_fit(folder, identity, xf, xf.iloc[:5], np.tile([0,1],20))
            self.assertEqual(len(prediction),5)
            broken = folder/'predictions.npz'
            original = broken.read_bytes()
            broken.write_bytes(original+b'x')
            with self.assertRaisesRegex(ValueError,'bytes'):
                experiment.checked_fit(folder,identity,5)
            broken.write_bytes(original)
            bad_identity = dict(identity, rounds=3)
            with self.assertRaisesRegex(ValueError,'identity'):
                experiment.checked_fit(folder,bad_identity,5)
            (folder/'summary.json').unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                experiment.checked_fit(folder,identity,5)

    def test_group_one_class_and_missing_are_descriptive_not_zero_auc(self):
        y = np.array([0,1,1,0])
        p = {cell:np.array([.2,.8,.7,.3]) for cell in experiment.CELLS}
        groups = pd.DataFrame({g:['single','other','other',None] for g in experiment.GROUPS})
        result = experiment.metrics(y,p,groups)
        self.assertEqual(result['overall']['auc']['baseline'],1.)
        for entries in result['groups'].values():
            self.assertEqual(len(entries),3)
            self.assertTrue(all(e['auc']['baseline'] is None for e in entries))
            self.assertTrue(any(e['value'] is None for e in entries))

    def test_plan_cannot_change_cells_rounds_runtime_or_source(self):
        plan = dict(experiment=experiment.EXPERIMENT,cells=list(experiment.CELLS),rounds=experiment.ROUNDS,
            source_sha256=experiment.source_fingerprint(),producer_source_sha256=experiment.saved.producer.source_fingerprint(),
            nn_weight=.5,n_members=5,new_lgb_fits=210,diagnostic_weights=[.5,.75],groups=list(experiment.GROUPS),
            execution_versions=experiment.runtime_versions())
        experiment.validate_plan(plan)
        for key,value in [('cells',['baseline']),('rounds',{'42':1}),('nn_weight',.75),
                          ('source_sha256','wrong'),('execution_versions',{})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                experiment.validate_plan(dict(plan,**{key:value}))
