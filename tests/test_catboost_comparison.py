import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from s6e10.catboost_comparison import (base_inner_prediction, cat_pool, fit_cat,
                                      import_base_cache, run_cat_comparison)
from s6e10.diversity import run_diversity
from s6e10.features import raw_features
from s6e10.models import BaselineConfig
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture
from test_train import training_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)


class CatBoostComparisonTests(unittest.TestCase):
    def test_pool_keeps_fold_local_categories_and_numeric_missing(self):
        train, test, _ = training_fixture()
        valid = train.iloc[:10].copy()
        valid['Gender'] = 'unseen'
        valid['Age'] = np.nan
        xf, xv, _ = raw_features(train, valid, test)
        pool = cat_pool(xv)
        self.assertEqual(pool.num_row(), 10)
        self.assertEqual(len(pool.get_cat_feature_indices()), 4)
        model = fit_cat(xf, train['satisfaction'].astype(int), CONFIG, rounds=5)
        from s6e10.catboost_comparison import cat_predict
        self.assertTrue(np.isfinite(cat_predict(model, xv)).all())

    def test_fixed_fit_does_not_receive_validation_labels(self):
        train, test, _ = training_fixture()
        xf, _, _ = raw_features(train, train.iloc[:0], test)
        with patch('s6e10.catboost_comparison.cb.CatBoostClassifier') as factory:
            factory.return_value.classes_ = np.array([0, 1])
            fit_cat(xf, train['satisfaction'].astype(int), CONFIG, rounds=17)
        self.assertEqual(factory.call_args.kwargs['task_type'], 'CPU')
        self.assertEqual(factory.call_args.kwargs['counter_calc_method'], 'SkipTest')
        self.assertEqual(factory.call_args.kwargs['max_ctr_complexity'], 1)
        self.assertEqual(factory.call_args.kwargs['iterations'], 17)
        self.assertNotIn('eval_set', factory.return_value.fit.call_args.kwargs)
        self.assertNotIn('early_stopping_rounds', factory.return_value.fit.call_args.kwargs)
        with self.assertRaisesRegex(ValueError, 'validation labels'):
            fit_cat(xf, train['satisfaction'], CONFIG, xf, train['satisfaction'], rounds=17)

    def test_reuse_partial_resume_full_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            prior = root / 'prior05'
            run_diversity(data, prior, CONFIG, folds=[0])
            output = root / 'run'
            with (patch('s6e10.diversity.fit_xgb', side_effect=AssertionError('Do not refit base')),
                  patch('s6e10.catboost_comparison.fit_cat', wraps=fit_cat) as fits):
                pilot = run_cat_comparison(data, output, CONFIG, folds=[0], prior_base=prior)
            development, _ = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            dev_y = train['satisfaction'].astype(int).iloc[development].reset_index(drop=True)
            splits, _ = make_splits(dev_y, 2, SelectionProtocol().outer_seed)
            inner_fit, inner_valid = inner_split(splits[0][0], dev_y, 0, SelectionProtocol())
            np.testing.assert_array_equal(fits.call_args_list[0].args[0].index, inner_fit)
            np.testing.assert_array_equal(fits.call_args_list[0].args[3].index, inner_valid)
            np.testing.assert_array_equal(fits.call_args_list[1].args[0].index, splits[0][0])
            self.assertFalse(np.intersect1d(inner_valid, splits[0][1]).size)
            self.assertNotIn('xvalid', fits.call_args_list[1].kwargs)
            self.assertEqual(pilot['status'], 'partial')
            self.assertIsNone(pilot['combined_nested_oof_auc'])
            with patch('s6e10.catboost_comparison.fit_cat', side_effect=AssertionError('No Cat refit')):
                resumed = run_cat_comparison(data, output, CONFIG, folds=[0])
            self.assertEqual(pilot['folds'], resumed['folds'])
            complete = run_cat_comparison(data, output, CONFIG, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertFalse(complete['sealed_evaluated'])
            self.assertFalse(list(output.rglob('*.csv')))
            development, sealed = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            with np.load(output / 'predictions.npz') as a:
                np.testing.assert_array_equal(a['ids'], train.iloc[development]['id'])
                self.assertFalse(np.intersect1d(a['ids'], train.iloc[sealed]['id']).size)
                self.assertEqual(complete['combined_nested_oof_auc'], roc_auc_score(a['y'], a['combined_oof']))
            lock = json.loads((output / 'lock_0.json').read_text())
            self.assertFalse(lock['outer_labels_used'])
            self.assertFalse(lock['sealed_labels_used'])
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_cat_comparison(data, output, CONFIG, SelectionProtocol(min_inner_gain=.01))
            (output / 'base' / 'inner_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'Base cache changed'):
                run_cat_comparison(data, output, CONFIG, folds=[0])

    def test_inner_cap_stops_cat_outer_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            real_fit = fit_cat
            def capped(*args, **kwargs):
                if kwargs.get('rounds') is not None:
                    raise AssertionError('CatBoost outer must not fit')
                model = real_fit(*args, **kwargs)
                model.get_evals_result = lambda: {'validation': {'AUC': [0.5] * CONFIG.max_rounds}}
                return model
            with patch('s6e10.catboost_comparison.fit_cat', side_effect=capped):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_cat_comparison(data, root / 'run', CONFIG, folds=[0])
            self.assertFalse((root / 'run' / 'fold_0.json').exists())

    def test_final_predictions_cannot_be_imported_as_nested_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prior = root / 'prior'
            prior.mkdir()
            (prior / 'manifest.json').write_text(json.dumps({'experiment': 'final'}))
            with self.assertRaisesRegex(ValueError, 'Only stage05'):
                import_base_cache(prior, root / 'base')

    def test_inner_base_requires_matching_indices_and_selection(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            base = root / 'base'
            result = run_diversity(data, base, CONFIG, folds=[0])
            y = train['satisfaction'].astype(int)
            development, _ = sealed_split(y, SelectionProtocol())
            y = y.iloc[development].reset_index(drop=True)
            splits, _ = make_splits(y, 2, SelectionProtocol().outer_seed)
            _, valid = inner_split(splits[0][0], y, 0, SelectionProtocol())
            with self.assertRaisesRegex(ValueError, 'indices differ'):
                base_inner_prediction(base, 0, valid[::-1], y.iloc[valid], result['folds'][0], SelectionProtocol())
            wrong = dict(result['folds'][0], inner_auc={str(w): 0.0 for w in (0., .25, .5, .75, 1.)})
            with self.assertRaisesRegex(ValueError, 'disagree'):
                base_inner_prediction(base, 0, valid, y.iloc[valid], wrong, SelectionProtocol())


if __name__ == '__main__':
    unittest.main()
