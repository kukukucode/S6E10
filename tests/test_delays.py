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
from s6e10.delay_comparison import run_delays
from s6e10.delay_features import delay_features
from s6e10.feature_comparison import select_variant
from s6e10.features import raw_features
from s6e10.interaction_comparison import run_interactions
from s6e10.models import BaselineConfig, fit_baseline
from s6e10.nested import SelectionProtocol, fit_fixed, inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture
from test_train import training_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)


class DelayTests(unittest.TestCase):
    def test_row_local_delay_values_missingness_and_unchanged_raw(self):
        train, test, _ = training_fixture()
        fit = train.iloc[:4].copy()
        fit['Departure Delay in Minutes'] = [0., 10., np.nan, 6.]
        fit['Arrival Delay in Minutes'] = [0., 5., 8., np.nan]
        original = fit.copy(deep=True)
        frames = delay_features(fit, train.iloc[4:8], test, 'delay_structure')
        pd.testing.assert_frame_equal(fit, original)
        matrix = frames[0].iloc[:, len(FEATURES):].to_numpy()
        np.testing.assert_allclose(matrix, [[0., 0., 0., 0.], [-5., 1., 1., 0.],
                                           [np.nan, np.nan, 1., 0.], [np.nan, 1., np.nan, 1.]],
                                   equal_nan=True)
        for frame, raw in zip(frames, raw_features(fit, train.iloc[4:8], test)):
            pd.testing.assert_frame_equal(frame.iloc[:, :len(FEATURES)], raw)
        changed = fit.copy()
        changed['id'] += 10000
        changed['satisfaction'] = ~changed['satisfaction']
        for a, b in zip(frames, delay_features(changed, train.iloc[4:8], test, 'delay_structure')):
            pd.testing.assert_frame_equal(a, b)

    def test_raw_identity_and_invalid_variant(self):
        train, test, _ = training_fixture()
        for a, b in zip(delay_features(train, train.iloc[:4], test, 'raw'), raw_features(train, train.iloc[:4], test)):
            pd.testing.assert_frame_equal(a, b)
        with self.assertRaisesRegex(ValueError, 'Unknown delay'):
            delay_features(train, train.iloc[:4], test, 'unexpected')

    def test_fixed_selection_rule_and_candidate_validation(self):
        variants = ('raw', 'delay_structure')
        inner = {v: {'auc': .8, 'best_iteration': 20, 'hit_round_cap': False} for v in variants}
        self.assertEqual(select_variant(inner, variants, SelectionProtocol()), ('raw', 20))
        inner['delay_structure'].update(auc=.80004, best_iteration=25)
        self.assertEqual(select_variant(inner, variants, SelectionProtocol()), ('raw', 20))
        inner['delay_structure']['auc'] = .8002
        self.assertEqual(select_variant(inner, variants, SelectionProtocol()), ('delay_structure', 25))
        inner['raw']['hit_round_cap'] = True
        with self.assertRaisesRegex(ValueError, 'round cap'):
            select_variant(inner, variants, SelectionProtocol())
        with self.assertRaisesRegex(ValueError, 'frozen raw/feature pair'):
            select_variant(inner, ('raw', 'another'), SelectionProtocol())

    def test_inner_scope_baseline_equivalence_resume_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            output = root / 'run'
            with patch('s6e10.feature_comparison.fit_baseline', wraps=fit_baseline) as fits:
                pilot = run_delays(data, output, CONFIG, folds=[0])
            development, sealed = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            y = train['satisfaction'].astype(int).iloc[development].reset_index(drop=True)
            splits, _ = make_splits(y, 2, SelectionProtocol().outer_seed)
            fit, valid = inner_split(splits[0][0], y, 0, SelectionProtocol())
            for call in fits.call_args_list:
                np.testing.assert_array_equal(call.args[0].index, fit)
                np.testing.assert_array_equal(call.args[2].index, valid)
                self.assertFalse(np.intersect1d(call.args[2].index, splits[0][1]).size)
            old = run_interactions(data, root / 'old09', CONFIG, folds=[0])
            self.assertEqual(pilot['folds'][0]['raw_auc'], old['folds'][0]['raw_auc'])
            self.assertEqual(pilot['status'], 'partial')
            self.assertIsNone(pilot['pooled_delta'])
            with (patch('s6e10.feature_comparison.fit_baseline', side_effect=AssertionError('No refit')),
                  patch('s6e10.feature_comparison.fit_fixed', side_effect=AssertionError('No refit'))):
                resumed = run_delays(data, output, CONFIG, folds=[0])
            self.assertEqual(pilot['folds'], resumed['folds'])
            complete = run_delays(data, output, CONFIG, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertFalse(complete['sealed_evaluated'])
            self.assertFalse(list(output.rglob('*.csv')))
            with np.load(output / 'predictions.npz') as a:
                np.testing.assert_array_equal(a['ids'], train.iloc[development]['id'])
                self.assertFalse(np.intersect1d(a['ids'], train.iloc[sealed]['id']).size)
                self.assertEqual(complete['selected_nested_oof_auc'], roc_auc_score(a['y'], a['selected_oof']))
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_delays(data, output, CONFIG, SelectionProtocol(min_inner_gain=.01))
            with patch('s6e10.delay_comparison.source_fingerprint', return_value='changed'):
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    run_delays(data, output, CONFIG, folds=[0])
            lock = output / 'lock_0.json'
            original = lock.read_text()
            lock.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'lock changed'):
                run_delays(data, output, CONFIG, folds=[0])
            lock.write_text(original)
            (output / 'inner_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'inner predictions'):
                run_delays(data, output, CONFIG, folds=[0])

    def test_selected_delay_outer_fit_has_committed_lock_and_fixed_rounds(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            output = root / 'run'
            def select(inner, variants, protocol):
                return 'delay_structure', inner['delay_structure']['best_iteration']
            def fixed(*args, **kwargs):
                lock = json.loads((output / 'lock_0.json').read_text())
                self.assertFalse(lock['outer_labels_used'])
                self.assertFalse(lock['sealed_labels_used'])
                self.assertFalse(lock['leaderboard_used'])
                self.assertFalse(kwargs)
                self.assertEqual(len(args), 4)
                return fit_fixed(*args)
            with (patch('s6e10.feature_comparison.select_variant', side_effect=select),
                  patch('s6e10.feature_comparison.fit_fixed', side_effect=fixed) as fits):
                run_delays(data, output, CONFIG, folds=[0])
            self.assertEqual(len(fits.call_args_list), 2)
            self.assertEqual(fits.call_args_list[1].args[0].shape[1], len(FEATURES) + 4)

    def test_cap_stops_before_outer_and_remaining_candidate(self):
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=1, early_stopping=1, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            with (patch('s6e10.feature_comparison.fit_fixed', side_effect=AssertionError('No outer fit')),
                  patch('s6e10.feature_comparison.fit_baseline', wraps=fit_baseline) as fits):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_delays(data, root / 'cap', config, folds=[0])
            self.assertEqual(len(fits.call_args_list), 1)
            self.assertFalse((root / 'cap' / 'lock_0.json').exists())


if __name__ == '__main__':
    unittest.main()
