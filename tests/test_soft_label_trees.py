import copy
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10 import soft_label_trees as m
from test_train import training_fixture


def fixture(root):
    train, test, sample = training_fixture()
    data, hashes = root/'data', {}
    data.mkdir()
    for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
        path = data/f'{name}.csv'
        frame.to_csv(path, index=False)
        hashes[name] = m.fingerprint(path)
    split = m.base.layout(train.satisfaction.astype('int8'))
    plan = dict(experiment=m.EXPERIMENT, source_sha256=m.source_fingerprint(), recipe=m.RECIPE,
        dependencies=m.DEPENDENCIES, models=list(m.MODELS), candidates=list(m.CANDIDATES),
        maximum_submissions=4, model_fits=60, test_predictors_used_for_fit=True, input_sha256=hashes,
        split_sha256={k: m.base.array_hash(v) for k, v in split.items()})
    return data, train, test, split, plan


class SoftLabelTests(unittest.TestCase):
    def test_logit_combination_clips_and_differs_from_probability_mean(self):
        a = np.array([.1, 0., .8])
        b = np.array([.4, 1., .9])
        c = np.array([.2, .5, .7])
        stacked = np.clip(np.stack([a,b,c]), 1e-6, 1-1e-6)
        expected = 1/(1+np.exp(-np.mean(np.log(stacked/(1-stacked)), axis=0)))
        np.testing.assert_allclose(m.pseudo_targets([a,b,c]), expected, atol=1e-15, rtol=0)
        self.assertGreater(abs(expected[0]-(a[0]+b[0]+c[0])/3), .01)
        with self.assertRaisesRegex(ValueError, 'Three teacher'):
            m.pseudo_targets([a,b])
        with self.assertRaisesRegex(ValueError, 'Invalid probability'):
            m.pseudo_targets([a,b,np.full(3,2.)])

    def test_query_labels_and_unseen_predictors_cannot_change_fit_features(self):
        train, test, _ = training_fixture()
        fit, query = train.iloc[:150], train.iloc[150:].copy()
        y = fit.satisfaction.astype('int8')
        xf, _, _, state = m.feature_matrices(fit, query, test, y)
        query.satisfaction = 1-query.satisfaction
        changed = test.copy()
        changed['Class'] = 'test-only'
        changed['Flight Distance'] = 999999
        nf, _, nt, ns = m.feature_matrices(fit, query, changed, y)
        np.testing.assert_array_equal(xf, nf)
        self.assertEqual(state, ns)
        class_col = list(m.CATEGORICAL).index('Class') + 17
        # Determine the categorical column using the frozen source feature order.
        from s6e10.audit import FEATURES
        class_col = list(FEATURES).index('Class')
        np.testing.assert_array_equal(nt[:, class_col], -1)
        np.testing.assert_array_equal(nt[:, 25], 0)

    def test_frozen_plan_and_partial_output_stop_before_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, split, plan = fixture(root)
            bad = copy.deepcopy(plan)
            bad['recipe'] = dict(plan['recipe'], pseudo_weight=1.)
            output = root/'partial'
            output.mkdir()
            (output/'partial').write_text('x')
            with patch.object(m, 'fit_model', side_effect=AssertionError('must not train')):
                with self.assertRaisesRegex(ValueError, 'Frozen77'):
                    m.run(data,None,root/'bad',bad,test_only_cpu=True)
                with self.assertRaisesRegex(ValueError, 'Existing/partial'):
                    m.run(data,None,output,plan,test_only_cpu=True)
                with self.assertRaisesRegex(ValueError, 'fixture boundary'):
                    m.run(data,None,root/'wrong',plan,fixture_tasks=['final_0'])
            for i in range(5):
                self.assertFalse(np.intersect1d(split[f'calibration_{i}'], split['historical_h']).size)
                self.assertFalse(np.intersect1d(split[f'calibration_{i}'], split['sealed']).size)

    def test_actual_twelve_tree_fits_pseudo_weights_and_four_fixed_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, train, test, split, plan = fixture(root)
            bh, bt = np.full(len(split['historical_h']), .4), np.full(len(test), .4)
            real, calls = m.fit_model, []
            def guarded(name, xf, labels, query, categorical, folder, deadline, **kwargs):
                scope = folder.parent.name
                true_y = train.satisfaction.iloc[split[scope]].to_numpy(float)
                n = len(true_y)
                if name.startswith('student'):
                    self.assertEqual(len(xf), n+len(test))
                    np.testing.assert_array_equal(labels[:n], true_y)
                    np.testing.assert_array_equal(kwargs['weights'][:n], 1.)
                    np.testing.assert_array_equal(kwargs['weights'][n:], .5)
                    with np.load(folder.parent/'pseudo_labels.npz') as a:
                        np.testing.assert_array_equal(labels[n:], a['soft_targets'])
                        np.testing.assert_array_equal(a['soft_targets'], m.pseudo_targets(list(a['teacher_test'])))
                        np.testing.assert_array_equal(a['test_ids'], test.id)
                else:
                    np.testing.assert_array_equal(labels, true_y)
                    self.assertEqual(len(xf), n)
                calls.append((scope,name))
                return real(name,xf,labels,query,categorical,folder,deadline,**kwargs)
            with patch.object(m, 'fit_model', side_effect=guarded):
                result = m.run(data,None,root/'output',plan,test_only_cpu=True,
                    fixture_baseline=(bh,bt),fixture_tasks=['calibration_0','final_0'])
            self.assertEqual(len(calls),12)
            self.assertEqual(result['model_fits'],12)
            self.assertTrue(result['test_predictors_used_for_fit'])
            self.assertEqual(len(list((root/'output').glob('*/*/complete.json'))),12)
            self.assertFalse(result['sealed_evaluated'])
            with np.load(root/'output/predictions.npz') as a:
                for candidate in m.CANDIDATES:
                    path = root/'output'/result['submissions'][candidate]['file']
                    frame = pd.read_csv(path)
                    np.testing.assert_array_equal(frame.id,test.id)
                    np.testing.assert_allclose(frame.satisfaction,a[f'{candidate}_blend_test'],atol=1e-15,rtol=0)
                expected = .9*bt+.1*(a['student_xgb_final']+a['student_cat_final'])/2
                np.testing.assert_array_equal(a['equal_students_blend_test'],expected)
            for file,pin in result['artifact_sha256'].items():
                self.assertEqual(m.fingerprint(root/'output'/file),pin)

    def test_replay_failure_stops_before_complete_marker(self):
        train,test,_ = training_fixture()
        xf,xq,_,state = m.feature_matrices(train, test, test, train.satisfaction.astype('int8'))
        real, calls = m.predict, []
        def broken(*args):
            p = real(*args)
            calls.append(1)
            return p if len(calls)==1 else np.zeros_like(p)
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,'predict',side_effect=broken):
            path=Path(tmp)/'model'
            with self.assertRaisesRegex(ValueError,'serialized CPU replay failed'):
                m.fit_model('teacher_xgb',xf,train.satisfaction.astype(float),xq,state['categorical_indices'],
                            path,time.perf_counter()+60,test_only_cpu=True)
            self.assertFalse((path/'complete.json').exists())
