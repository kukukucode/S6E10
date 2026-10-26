import copy
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from s6e10 import qft_assessment as m
from test_train import training_fixture

HAS_MODEL = all(importlib.util.find_spec(n) is not None for n in ('torch', 'transformers'))
if os.environ.get('REQUIRE_QFT_CPU_TEST') == '1' and not HAS_MODEL:
    raise RuntimeError('Required QFT CPU integration dependencies missing')


def fixture(root):
    train, test, sample = training_fixture()
    data = root/'data'
    data.mkdir()
    pins = {}
    for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
        path = data/f'{name}.csv'
        frame.to_csv(path, index=False)
        pins[name] = m.fingerprint(path)
    split = m.layout(train.satisfaction.astype('int8'))
    plan = dict(experiment=m.EXPERIMENT, source_sha256=m.source_fingerprint(),
        recipe=m.RECIPE, dependencies=m.DEPENDENCIES, input_sha256=pins,
        split_sha256={k:m.core.ah(v) for k,v in split.items()}, qft_weight=m.WEIGHT,
        replay_atol=m.REPLAY_ATOL, baseline_npz_sha256=m.BASELINE_NPZ_SHA,
        baseline_h_sha256=m.BASELINE_H_SHA)
    control = np.linspace(.1, .9, len(split['historical_h']))
    return data, train, split, plan, control


class QFTAssessmentBoundaryTests(unittest.TestCase):
    def test_full_pool_excludes_h_and_sealed_and_preserves_h(self):
        train, _, _ = training_fixture()
        split = m.layout(train.satisfaction.astype('int8'))
        old = m.core.partitions(train.satisfaction.astype('int8'))
        np.testing.assert_array_equal(split['historical_h'], old['historical_h'])
        np.testing.assert_array_equal(split['sealed'], old['sealed'])
        self.assertEqual(len(split['fit']), 384)
        all_rows = np.concatenate(list(split.values()))
        np.testing.assert_array_equal(np.sort(all_rows), np.arange(len(train)))
        self.assertEqual(len(np.unique(all_rows)), len(train))
        state = m.core.fit_preprocessor(train.iloc[split['fit']])
        changed = train.copy()
        held = np.r_[split['historical_h'], split['sealed']]
        changed.loc[held, 'Gender'] = 'held-only'
        changed.loc[held, 'Age'] = 1e8
        self.assertEqual(state, m.core.fit_preprocessor(changed.iloc[split['fit']]))

    def test_plan_notebook_clean_and_stage73_unchanged(self):
        from build_notebooks import ROOT, build_qft_assessment
        plan = json.loads((ROOT/'reports/plans/qft_single_fit_assessment_plan_v1.json').read_text())
        m.validate_plan(plan)
        old = json.loads((ROOT/'reports/plans/qft_resource_pilot_plan_v1.json').read_text())
        self.assertEqual(m.core.source_fingerprint(), old['source_sha256'])
        nb = build_qft_assessment()
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                compile(''.join(c['source']), c['id'], 'exec')
                self.assertIsNone(c['execution_count'])
                self.assertEqual(c['outputs'], [])
        self.assertEqual(plan['fit_count'], 1)
        self.assertEqual(plan['public_access_budget'], 0)
        self.assertFalse(plan['submission_written'])
        self.assertEqual(plan['execution_owner'], 'user')

    def test_corrupt_control_plan_and_partial_output_stop_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, plan, control = fixture(root)
            broken = root/'control.npz'
            broken.write_bytes(b'bad')
            with patch.object(m, 'train_pipeline', side_effect=AssertionError('must not train')):
                with self.assertRaisesRegex(ValueError, 'artifact hash'):
                    m.run(data, broken, root/'output', plan, test_only_cpu=True)
                bad_plan = copy.deepcopy(plan)
                bad_plan['qft_weight'] = .2
                with self.assertRaisesRegex(ValueError, 'Frozen74'):
                    m.run(data, broken, root/'output', bad_plan, test_only_cpu=True, fixture_baseline=control)
                output = root/'partial'
                output.mkdir()
                (output/'manifest.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'Existing/partial'):
                    m.run(data, broken, output, plan, test_only_cpu=True, fixture_baseline=control)
            self.assertFalse((root/'output').exists())


@unittest.skipUnless(HAS_MODEL, 'QFT optional CPU integration environment required')
class QFTAssessmentModelTests(unittest.TestCase):
    def test_actual_synthetic_fit_full_h_replay_and_fixed_formula(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, train, split, plan, control = fixture(root)
            fit_labels = []
            real_train = m.train_pipeline
            def guarded_train(encoded, fit_y, state, output, **kwargs):
                fit_labels.append(np.asarray(fit_y).copy())
                self.assertEqual(len(encoded['codes']), len(split['fit']))
                self.assertEqual(state, m.core.fit_preprocessor(train.iloc[split['fit']]))
                return real_train(encoded, fit_y, state, output, **kwargs)
            with patch.object(m, 'train_pipeline', side_effect=guarded_train):
                result = m.run(data, None, root/'output', plan, test_only_cpu=True, fixture_baseline=control)
            np.testing.assert_array_equal(fit_labels[0], train.satisfaction.iloc[split['fit']])
            self.assertEqual(len(fit_labels), 1)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual([h['phase'] for h in result['metrics']['history']], ['rtd']*3+['supervised']*2)
            with np.load(root/'output/predictions.npz', allow_pickle=False) as a:
                np.testing.assert_allclose(a['fixed10pct'], .9*control+.1*a['qft_prediction'].astype(np.float64), atol=0, rtol=0)
                np.testing.assert_allclose(a['qft_prediction'], a['replay'], atol=1e-5, rtol=0)
                expected = roc_auc_score(train.satisfaction.iloc[split['historical_h']], a['fixed10pct'])
                self.assertEqual(expected, result['historical_h_auc']['fixed10pct'])
                self.assertEqual(set(a.files), {'qft_prediction','replay','baseline_h','fixed10pct','h_indices','h_ids'})
            for n, pin in result['artifact_sha256'].items():
                self.assertEqual(m.fingerprint(root/'output'/n), pin)
            self.assertFalse(result['five_model_deployment_evaluated'])
            self.assertFalse((root/'output/submission.csv').exists())
            self.assertFalse(result['sealed_evaluated'])

    def test_replay_failure_prevents_auc_and_records_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, plan, control = fixture(root)
            real_predict, calls = m.core.predict, []
            def broken_replay(*args, **kwargs):
                pred, seconds = real_predict(*args, **kwargs)
                calls.append(1)
                if len(calls) == 2:
                    pred = np.clip(pred+.01, 0, 1)
                return pred, seconds
            with patch.object(m.core, 'predict', side_effect=broken_replay), patch.object(m, 'roc_auc_score', side_effect=AssertionError('must not score')):
                with self.assertRaisesRegex(ValueError, 'replay differs'):
                    m.run(data, None, root/'output', plan, test_only_cpu=True, fixture_baseline=control)
            self.assertEqual(json.loads((root/'output/failure.json').read_text())['status'], 'failed')
            self.assertFalse((root/'output/assessment_summary.json').exists())
            self.assertFalse((root/'output/predictions.npz').exists())


if __name__ == '__main__':
    unittest.main()
