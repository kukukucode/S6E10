import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from s6e10 import realmlp_short_recipe as m
from s6e10.audit import fingerprint
from test_train import training_fixture


class ShortRecipeTests(unittest.TestCase):
    def test_fit_only_numeric_twins_and_unknown_categories(self):
        train, test, _ = training_fixture()
        state = m.fit_preprocessor(train)
        saved = copy.deepcopy(state)
        test['Age'] = 100000
        test['Gender'] = 'held-only'
        test['Arrival Delay in Minutes'] = np.nan
        x, cats = m.transform(test, state)
        self.assertEqual(x.shape, (20, 38))
        self.assertEqual(len(cats), 21)
        age = list(m.NUMERIC).index('Age')
        self.assertTrue((x[f'n{age}_cat'].astype(int) == 0).all())
        gender = list(m.CATEGORICAL).index('Gender')
        self.assertTrue((x[f'c{gender}'].astype(int) == 0).all())
        delay = list(m.NUMERIC).index('Arrival Delay in Minutes')
        self.assertTrue((x[f'n{delay}'] == 0).all())
        self.assertEqual(state, saved)
        self.assertNotIn('id', x)
        self.assertNotIn('satisfaction', x)

    def test_exact_deployment_h_is_excluded_before_preprocessing(self):
        train, _, _ = training_fixture()
        arrays = m.layout(train.satisfaction.astype(int))
        blocked = np.r_[arrays['historical_h'], arrays['sealed']]
        changed = train.copy()
        changed.loc[blocked, 'Gender'] = 'must-not-enter-vocabulary'
        changed.loc[blocked, 'Age'] = 999999
        for i in range(5):
            fit = arrays[f'calibration_{i}']
            self.assertEqual(len(np.intersect1d(fit, blocked)), 0)
            self.assertEqual(m.fit_preprocessor(train.iloc[fit]), m.fit_preprocessor(changed.iloc[fit]))
        self.assertEqual(set(np.concatenate([arrays[f'final_{i}'] for i in range(5)])), set(range(len(train))))

    def test_baseline_uses_only_pinned59_controls_and_exact_h_ids(self):
        _, test, sample = training_fixture()
        h = np.arange(12)
        bh, bt = np.linspace(.1, .9, 12), np.linspace(.2, .8, len(test))
        csvpin = hashlib.sha256(sample.assign(satisfaction=bt).to_csv(index=False, lineterminator='\n').encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'predictions.npz'
            np.savez(path, selection_indices=h, test_ids=sample.id, calibration_control=bh, final_control=bt,
                calibration_candidate=np.zeros(12), final_candidate=np.ones(len(test)))
            with patch.object(m, 'BASELINE_NPZ_SHA', fingerprint(path)), patch.object(m, 'BASELINE_CSV_SHA', csvpin):
                a, b = m.baseline(path, sample, h)
                np.testing.assert_array_equal(a, bh); np.testing.assert_array_equal(b, bt)
                with self.assertRaises(AssertionError):
                    m.baseline(path, sample, h[::-1])

    def test_later_partial_cache_stops_before_any_missing_fit(self):
        train, test, sample = training_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data = root/'data'; data.mkdir()
            hashes = {}
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                path = data/f'{name}.csv'; frame.to_csv(path, index=False); hashes[name] = fingerprint(path)
            plan = dict(recipe=m.RECIPE, source_sha256=m.source_fingerprint(), input_sha256=hashes)
            h = m.layout(train.satisfaction.astype(int))['historical_h']
            base = (np.full(len(h), .5), np.full(len(test), .5))
            output = root/'run'
            with patch.object(m, 'preflight', return_value=(None, None, {})), patch.object(m, 'fit_member', side_effect=RuntimeError('first missing fit')):
                with self.assertRaisesRegex(RuntimeError, 'first missing fit'):
                    m.run(data, None, output, plan, test_only_cpu=True, fixture_baseline=base)
            (output/'final_4').mkdir(); (output/'final_4'/'model.pkl').write_bytes(b'partial')
            with patch.object(m, 'preflight', return_value=(None, None, {})), patch.object(m, 'fit_member', side_effect=AssertionError('must not fit')):
                with self.assertRaisesRegex(ValueError, 'Partial/corrupt member'):
                    m.run(data, None, output, plan, test_only_cpu=True, fixture_baseline=base)
            self.assertFalse((output/'submission.csv').exists())

    def test_notebook_embeds_frozen_sources_and_full_ten_fit_run(self):
        from build_notebooks import ROOT, build_realmlp_short_recipe
        notebook = build_realmlp_short_recipe()
        self.assertEqual([c['id'] for c in notebook['cells']], ['intro', 'dependencies', 'source', 'preflight', 'realmlp72'])
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), cell['id'], 'exec')
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])
        plan = json.loads((ROOT/'reports/plans/realmlp_short_recipe_plan_v1.json').read_text())
        self.assertEqual(plan['source_sha256'], m.source_fingerprint())
        self.assertEqual(plan['recipe'], m.RECIPE)
        self.assertEqual(plan['total_internal_networks'], 80)
        self.assertFalse(plan['source_replay'])
        self.assertFalse(plan['automatic_submission'])
        self.assertEqual(m.RECIPE['n_ens'], 8)
        self.assertEqual(m.RECIPE['lr_sched'], 'lin_cos_log_15')
        self.assertEqual(m.RECIPE['n_epochs'], 6)


if __name__ == '__main__':
    unittest.main()
