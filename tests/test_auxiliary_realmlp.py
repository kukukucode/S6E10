import copy
import importlib.util
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10 import auxiliary_realmlp as m
from test_train import training_fixture

HAS_MODEL = all(importlib.util.find_spec(n) is not None for n in ('torch', 'pytabkit'))
if os.environ.get('REQUIRE_AUX_REALMLP_CPU_TEST') == '1' and not HAS_MODEL:
    raise RuntimeError('Required auxiliary RealMLP CPU integration dependencies missing')


def fixture(root):
    train, test, sample = training_fixture()
    split = m.partitions(train.satisfaction.astype('int8'))
    train.loc[split['query'], 'Class'] = 'query-only-class'
    data, hashes = root/'data', {}
    data.mkdir()
    for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
        path = data/f'{name}.csv'
        frame.to_csv(path, index=False)
        hashes[name] = m.fingerprint(path)
    plan = dict(experiment=m.EXPERIMENT, source_sha256=m.source_fingerprint(),
        recipe=m.RECIPE, dependencies=m.DEPENDENCIES, auxiliary_targets=list(m.TARGETS),
        auxiliary_columns=list(m.AUX_COLUMNS), auxiliary_tasks=48, realmlp_fits=2,
        replay_atol=1e-5, replay_rtol=0, input_sha256=hashes,
        split_sha256={k:m.ah(v) for k,v in split.items()})
    return data, train, split, plan


class AuxiliaryBoundaryTests(unittest.TestCase):
    def test_query_and_target_never_expand_donor_input_dictionary(self):
        train, _, _ = training_fixture()
        donor, held = train.iloc[:90].copy(), train.iloc[90:100].copy()
        state = m.fit_aux_preprocessor(donor, 'Inflight wifi service')
        saved = copy.deepcopy(state)
        held['Gender'] = 'held-only'
        held['Age'] = 1e8
        x = m.transform_aux(held, state)
        self.assertTrue((x[:, state['features'].index('Gender')] == 0).all())
        before = m.transform_aux(donor, state)
        donor['satisfaction'] = ~donor.satisfaction
        donor['id'] += 1000000
        donor['Inflight wifi service'] = 999
        np.testing.assert_array_equal(before, m.transform_aux(donor, state))
        self.assertEqual(state, saved)
        self.assertNotIn(state['target'], state['features'])
        self.assertNotIn('satisfaction', state['features'])
        self.assertNotIn('id', state['features'])

    def test_unseen_auxiliary_target_and_average_before_log(self):
        train, _, _ = training_fixture()
        state = m.fit_aux_preprocessor(train.iloc[:50], 'Inflight wifi service')
        held = train.iloc[50:52].copy()
        held.iloc[0, held.columns.get_loc(state['target'])] = 999
        p = np.full((2, len(state['target_vocabulary'])), 1/len(state['target_vocabulary']), np.float32)
        actual, expected, unknown = m.observed_features(held, state, p)
        self.assertEqual(unknown, 1)
        self.assertEqual(actual[0], 0)
        np.testing.assert_allclose(expected, np.mean(state['target_vocabulary']))
        a = np.full((2, 16), .5, np.float32)
        e = np.full((2, 13), 3, np.float32)
        a[0, 0] = 0
        out = m.finish_features(a, e)
        self.assertEqual(out.shape, (2, 30))
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[:, -1], np.log(np.clip(a, 1e-6, 1)).sum(1), rtol=0, atol=0)

    def test_nested_fit_boundaries_cover_training_once(self):
        train, _, _ = training_fixture()
        split = m.partitions(train.satisfaction.astype('int8'))
        blocked = np.r_[split['query'], split['historical_h'], split['sealed']]
        self.assertEqual(np.intersect1d(split['fit'], blocked).size, 0)
        assignments = np.zeros(len(split['fit']), dtype=int)
        for tr, va in m.aux_folds(len(split['fit'])):
            self.assertEqual(np.intersect1d(tr, va).size, 0)
            self.assertEqual(len(tr)+len(va), len(split['fit']))
            self.assertEqual(np.intersect1d(split['fit'][tr], blocked).size, 0)
            assignments[va] += 1
        np.testing.assert_array_equal(assignments, 1)

    def test_degenerate_fold_nonfinite_and_bad_proba_stop(self):
        train, _, _ = training_fixture()
        fit = train.iloc[:50].copy()
        fit['Class'] = 'one-class'
        with self.assertRaisesRegex(ValueError, 'Single-class'):
            m.fit_aux_preprocessor(fit, 'Class')
        state = m.fit_aux_preprocessor(fit, 'Seat comfort')
        fit['Age'] = fit['Age'].astype(float)
        fit.loc[fit.index[0], 'Age'] = np.inf
        with self.assertRaises(ValueError):
            m.transform_aux(fit, state)
        with self.assertRaises(ValueError):
            m.proba_matrix(np.full((2, 3), .9), 2, 3)
        with self.assertRaisesRegex(RuntimeError, 'budget'):
            m.check_budget(time.perf_counter()-1)

    def test_existing_output_bad_plan_and_input_pin_stop_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, plan = fixture(root)
            partial = root/'partial'
            partial.mkdir()
            (partial/'model.ubj').write_bytes(b'partial')
            with patch.object(m, 'preflight', side_effect=AssertionError('must not fit')):
                with self.assertRaisesRegex(ValueError, 'Existing/partial'):
                    m.run(data, partial, plan, test_only_cpu=True)
                bad = copy.deepcopy(plan)
                bad['recipe'] = dict(m.RECIPE, budget_seconds=1)
                with self.assertRaisesRegex(ValueError, 'Frozen75'):
                    m.run(data, root/'badplan', bad, test_only_cpu=True)
                bad = copy.deepcopy(plan)
                bad['input_sha256']['train'] = 'bad'
                with self.assertRaisesRegex(ValueError, 'Input hashes'):
                    m.run(data, root/'badhash', bad, test_only_cpu=True)

    def test_notebook_plan_and_previous_recipe_unchanged(self):
        from build_notebooks import ROOT, build_auxiliary_realmlp_pilot
        plan = json.loads((ROOT/'reports/plans/auxiliary_realmlp_resource_pilot_plan_v1.json').read_text())
        m.validate_plan(plan)
        old = json.loads((ROOT/'reports/plans/realmlp_short_recipe_plan_v1.json').read_text())
        self.assertEqual(m.base.source_fingerprint(), old['source_sha256'])
        self.assertEqual(plan['auxiliary_tasks'], 48)
        self.assertFalse(plan['auc_evaluated'])
        self.assertFalse(plan['pilot_weight_reuse_allowed'])
        nb = build_auxiliary_realmlp_pilot()
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                compile(''.join(c['source']), c['id'], 'exec')
                self.assertIsNone(c['execution_count'])
                self.assertEqual(c['outputs'], [])


@unittest.skipUnless(HAS_MODEL, 'RealMLP optional CPU integration environment required')
class AuxiliaryIntegrationTests(unittest.TestCase):
    def test_actual_48_auxiliary_models_and_two_synthetic_neural_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, train, split, plan = fixture(root)
            real_aux, real_nn, calls, neural_labels = m.fit_aux_task, m.fit_nn, [], []
            def guarded_aux(fit, query, target, *args, **kwargs):
                k = len(calls) % 3
                expected_tr, va = m.aux_folds(len(split['fit']))[k]
                np.testing.assert_array_equal(fit.index, expected_tr)
                self.assertEqual(set(fit.columns), set(m.FEATURES))
                self.assertEqual(len(query), len(va)+len(split['query']))
                calls.append(target)
                return real_aux(fit, query, target, *args, **kwargs)
            def guarded_nn(x, fit_y, query, cats, *args, **kwargs):
                np.testing.assert_array_equal(fit_y, train.satisfaction.iloc[split['fit']].astype(int))
                self.assertEqual(len(x), len(split['fit']))
                self.assertEqual(len(query), len(split['query']))
                neural_labels.append(np.asarray(fit_y).copy())
                return real_nn(x, fit_y, query, cats, *args, **kwargs)
            with patch.object(m, 'fit_aux_task', side_effect=guarded_aux), patch.object(m, 'fit_nn', side_effect=guarded_nn):
                result = m.run(data, root/'output', plan, test_only_cpu=True)
            self.assertEqual(len(calls), 48)
            self.assertEqual(len(neural_labels), 2)
            self.assertEqual(result['status'], 'complete')
            self.assertIsNone(result['auc'])
            self.assertFalse(result['sealed_evaluated'])
            self.assertFalse(result['submission_written'])
            self.assertEqual(len(result['control']['input_columns']), 38)
            self.assertEqual(len(result['augmented']['input_columns']), 68)
            self.assertEqual(len(list((root/'output').glob('aux_*/model.ubj'))), 48)
            with np.load(root/'output/auxiliary_features.npz', allow_pickle=False) as a:
                self.assertTrue(np.isfinite(a['fit']).all())
                self.assertTrue(np.isfinite(a['query']).all())
                class_idx = m.TARGETS.index('Class')
                np.testing.assert_array_equal(a['query'][:, class_idx], 0)
            for key, pin in result['artifact_sha256'].items():
                self.assertEqual(m.fingerprint(root/'output'/key), pin)
            self.assertFalse(list((root/'output').rglob('*.csv')))
            self.assertFalse((root/'output/failure.json').exists())

    def test_auxiliary_replay_failure_prevents_neural_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, plan = fixture(root)
            real, calls = m.predict_aux, []
            def broken(*args, **kwargs):
                p = real(*args, **kwargs)
                calls.append(1)
                return p if len(calls) == 1 else np.roll(p, 1, axis=1)
            with patch.object(m, 'predict_aux', side_effect=broken), patch.object(m, 'fit_nn', side_effect=AssertionError('must not fit NN')):
                with self.assertRaisesRegex(ValueError, 'Auxiliary serialized replay'):
                    m.run(data, root/'output', plan, test_only_cpu=True)
            self.assertTrue((root/'output/failure.json').exists())
            self.assertFalse((root/'output/resource_summary.json').exists())
            self.assertFalse((root/'output/predictions.npz').exists())

    def test_neural_replay_failure_prevents_completion(self):
        train, _, _ = training_fixture()
        state = m.base.fit_preprocessor(train.iloc[:90])
        x, cats = m.base.transform(train.iloc[:90], state)
        query, _ = m.base.transform(train.iloc[90:95], state)
        with tempfile.TemporaryDirectory() as tmp, patch.object(m, 'saved_nn_prediction', return_value=np.zeros(5)):
            with self.assertRaisesRegex(ValueError, 'RealMLP serialized CPU replay'):
                m.fit_nn(x, train.satisfaction.iloc[:90].astype(int), query, cats,
                         Path(tmp)/'nn', time.perf_counter()+100, test_only_cpu=True)
            self.assertFalse((Path(tmp)/'nn/complete.json').exists())


if __name__ == '__main__':
    unittest.main()
