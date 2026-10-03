import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from s6e10.diversity import choose_weight, fit_xgb, run_diversity, xgb_input
from s6e10.features import raw_features
from s6e10.models import BaselineConfig
from s6e10.nested import SelectionProtocol, sealed_split
from test_train import training_fixture


class DiversityTests(unittest.TestCase):
    def test_native_categories_keep_unknown_as_missing_across_pandas_versions(self):
        train, test, _ = training_fixture()
        valid = train.iloc[:4].copy()
        valid['Gender'] = 'unseen'
        fit, valid, _ = raw_features(train, valid, test)
        matrix, types = xgb_input(valid)
        from s6e10.audit import FEATURES
        pos = FEATURES.index('Gender')
        self.assertEqual(types[pos], 'c')
        self.assertTrue(np.isnan(matrix[:, pos]).all())
        self.assertTrue(np.isfinite(xgb_input(fit)[0][:, pos]).all())

    def test_small_gain_falls_back_and_selection_has_no_outer_inputs(self):
        y = np.array([0, 1, 0, 1])
        lgb = np.array([.2, .3, .4, .8])
        xgb = np.array([.1, .7, .2, .9])
        self.assertEqual(choose_weight(y, lgb, lgb, .00005)[0], 0)
        weight, scores = choose_weight(y, lgb, xgb, .00005)
        self.assertGreater(weight, 0)
        self.assertGreater(scores[str(weight)], scores['0.0'])
        self.assertEqual(choose_weight(y, lgb, xgb, 1)[0], 0)

    def test_fixed_fit_has_no_eval_set_or_early_stopping(self):
        train, _, _ = training_fixture()
        with patch('s6e10.diversity.xgb.XGBClassifier') as factory:
            factory.return_value.classes_ = np.array([0, 1])
            fit_xgb(train[['Age']], train['satisfaction'].astype(int), BaselineConfig(), rounds=17)
        self.assertEqual(factory.call_args.kwargs['n_estimators'], 17)
        self.assertEqual(factory.call_args.kwargs['device'], 'cpu')
        self.assertNotIn('early_stopping_rounds', factory.call_args.kwargs)
        self.assertEqual(factory.return_value.fit.call_args.kwargs, {})
        with self.assertRaisesRegex(ValueError, 'validation labels'):
            fit_xgb(train[['Age']], train['satisfaction'], BaselineConfig(),
                    train[['Age']], train['satisfaction'], rounds=17)

    def test_partial_resume_full_crossfit_and_identity_checks(self):
        train, test, sample = training_fixture()
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data = root / 'data'
            data.mkdir()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            output = root / 'run'
            partial = run_diversity(data, output, config, folds=[0])
            self.assertEqual(partial['status'], 'partial')
            self.assertIsNone(partial['blend_nested_oof_auc'])
            with patch('s6e10.diversity.fit_xgb', side_effect=AssertionError('Unexpected retraining')):
                run_diversity(data, output, config, folds=[0])
            complete = run_diversity(data, output, config, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertFalse(complete['sealed_evaluated'])
            self.assertFalse(list(output.glob('*.csv')))
            with np.load(output / 'predictions.npz', allow_pickle=False) as a:
                self.assertEqual(roc_auc_score(a['y'], a['blend_oof']), complete['blend_nested_oof_auc'])
                development, sealed = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
                np.testing.assert_array_equal(a['ids'], train.iloc[development]['id'])
                self.assertFalse(np.intersect1d(a['ids'], train.iloc[sealed]['id']).size)
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_diversity(data, output, config, SelectionProtocol(min_inner_gain=.01))
            lock = output / 'lock_0.json'
            changed = json.loads(lock.read_text())
            changed['xgb_weight'] = .125
            lock.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'lock changed'):
                run_diversity(data, output, config, folds=[0])

    def test_round_cap_stops_before_outer_fit(self):
        train, test, sample = training_fixture()
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=1, early_stopping=1, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            data = Path(tmp) / 'data'
            data.mkdir()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            with patch('s6e10.diversity.fit_fixed', side_effect=AssertionError('Outer must not fit')):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_diversity(data, Path(tmp) / 'run', config, folds=[0])


if __name__ == '__main__':
    unittest.main()
