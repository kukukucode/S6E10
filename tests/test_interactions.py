import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from s6e10.audit import FEATURES
from s6e10.diversity import run_diversity
from s6e10.features import raw_features
from s6e10.interaction_comparison import run_interactions, select_variant
from s6e10.interaction_features import PAIRS, interaction_features
from s6e10.models import BaselineConfig, fit_baseline
from s6e10.nested import SelectionProtocol, fit_fixed, inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture
from test_train import training_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)


class InteractionTests(unittest.TestCase):
    def test_crosses_are_fold_local_and_do_not_use_labels_ids_or_modify_raw(self):
        train, test, _ = training_fixture()
        fit = train.iloc[:2].copy()
        valid = train.iloc[:3].copy()
        for context, rating in PAIRS:
            fit[context] = ['a', 'b']
            fit[rating] = [0, 2]
            valid[context] = ['a', 'a', 'unseen']
            valid[rating] = [0, 2, 0]
        original = fit.copy(deep=True)
        xf, xv, xt = interaction_features(fit, valid, test, 'passenger_interactions')
        pd.testing.assert_frame_equal(fit, original)
        self.assertEqual(xf.shape[1], len(FEATURES) + 4)
        for i in range(len(FEATURES), len(FEATURES) + 4):
            column = f'f{i:02d}'
            self.assertIsInstance(xf[column].dtype, pd.CategoricalDtype)
            self.assertEqual(list(xf[column].cat.categories), [0., 8.])
            self.assertFalse(xv[column].iloc[:1].isna().any())
            self.assertTrue(xv[column].iloc[1:].isna().all())
        raw = raw_features(fit, valid, test)
        for a, b in zip((xf, xv, xt), raw):
            pd.testing.assert_frame_equal(a.iloc[:, :len(FEATURES)], b)
        changed = fit.copy()
        changed['id'] = changed['id'] + 10000
        changed['satisfaction'] = ~changed['satisfaction']
        other = interaction_features(changed, valid, test, 'passenger_interactions')
        for a, b in zip((xf, xv, xt), other):
            pd.testing.assert_frame_equal(a, b)
        for a, b in zip(interaction_features(fit, valid, test, 'raw'), raw):
            pd.testing.assert_frame_equal(a, b)

    def test_missing_ratings_remain_missing(self):
        train, test, _ = training_fixture()
        valid = train.iloc[:3].copy()
        valid['Online boarding'] = [np.nan, 7., 1.5]
        _, xv, _ = interaction_features(train, valid, test, 'passenger_interactions')
        self.assertTrue(xv[f'f{len(FEATURES):02d}'].isna().all())

    def test_fixed_selection_fallback_and_round_cap(self):
        inner = {name: {'auc': .8, 'best_iteration': 20, 'hit_round_cap': False}
                 for name in ('raw', 'passenger_interactions')}
        self.assertEqual(select_variant(inner, SelectionProtocol()), ('raw', 20))
        inner['passenger_interactions'].update(auc=.80004, best_iteration=25)
        self.assertEqual(select_variant(inner, SelectionProtocol()), ('raw', 20))
        inner['passenger_interactions']['auc'] = .8002
        self.assertEqual(select_variant(inner, SelectionProtocol()), ('passenger_interactions', 25))
        inner['raw']['hit_round_cap'] = True
        with self.assertRaisesRegex(ValueError, 'round cap'):
            select_variant(inner, SelectionProtocol())

    def test_partial_resume_complete_raw_baseline_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            output = root / 'run'
            with patch('s6e10.interaction_comparison.fit_baseline', wraps=fit_baseline) as fits:
                pilot = run_interactions(data, output, CONFIG, folds=[0])
            development, sealed = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            dev_y = train['satisfaction'].astype(int).iloc[development].reset_index(drop=True)
            splits, _ = make_splits(dev_y, 2, SelectionProtocol().outer_seed)
            inner_fit, inner_valid = inner_split(splits[0][0], dev_y, 0, SelectionProtocol())
            for call in fits.call_args_list:
                np.testing.assert_array_equal(call.args[0].index, inner_fit)
                np.testing.assert_array_equal(call.args[2].index, inner_valid)
                self.assertFalse(np.intersect1d(call.args[2].index, splits[0][1]).size)
            self.assertEqual(pilot['status'], 'partial')
            self.assertIsNone(pilot['pooled_delta'])
            old = run_diversity(data, root / 'base05', CONFIG, folds=[0])
            self.assertEqual(pilot['folds'][0]['raw_auc'], old['folds'][0]['lgb_auc'])
            with (patch('s6e10.interaction_comparison.fit_baseline', side_effect=AssertionError('No refit')),
                  patch('s6e10.interaction_comparison.fit_fixed', side_effect=AssertionError('No refit'))):
                resumed = run_interactions(data, output, CONFIG, folds=[0])
            self.assertEqual(pilot['folds'], resumed['folds'])
            complete = run_interactions(data, output, CONFIG, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertFalse(complete['sealed_evaluated'])
            self.assertFalse(list(output.rglob('*.csv')))
            with np.load(output / 'predictions.npz') as a:
                np.testing.assert_array_equal(a['ids'], train.iloc[development]['id'])
                self.assertFalse(np.intersect1d(a['ids'], train.iloc[sealed]['id']).size)
                self.assertEqual(complete['selected_nested_oof_auc'], roc_auc_score(a['y'], a['selected_oof']))
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_interactions(data, output, CONFIG, SelectionProtocol(min_inner_gain=.01))
            lock = output / 'lock_0.json'
            original = lock.read_text()
            lock.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'lock changed'):
                run_interactions(data, output, CONFIG, folds=[0])
            lock.write_text(original)
            (output / 'inner_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'inner predictions'):
                run_interactions(data, output, CONFIG, folds=[0])

    def test_interaction_outer_branch_is_fixed_and_lock_precedes_fitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            output = root / 'run'
            def select(inner, protocol):
                return 'passenger_interactions', inner['passenger_interactions']['best_iteration']
            def fixed(*args, **kwargs):
                lock = json.loads((output / 'lock_0.json').read_text())
                self.assertFalse(lock['outer_labels_used'])
                self.assertFalse(lock['sealed_labels_used'])
                self.assertFalse(kwargs)
                self.assertEqual(len(args), 4)
                return fit_fixed(*args)
            with (patch('s6e10.interaction_comparison.select_variant', side_effect=select),
                  patch('s6e10.interaction_comparison.fit_fixed', side_effect=fixed) as fits):
                run_interactions(data, output, CONFIG, folds=[0])
            self.assertEqual(len(fits.call_args_list), 2)
            self.assertEqual(fits.call_args_list[1].args[0].shape[1], len(FEATURES) + 4)

    def test_cap_stops_before_outer_fit(self):
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=1, early_stopping=1, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            with patch('s6e10.interaction_comparison.fit_fixed', side_effect=AssertionError('No outer fit')):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_interactions(data, root / 'cap', config, folds=[0])
            self.assertFalse((root / 'cap' / 'lock_0.json').exists())


if __name__ == '__main__':
    unittest.main()
