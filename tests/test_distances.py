import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10.audit import FEATURES
from s6e10.distance_comparison import run_distances
from s6e10.distance_features import distance_features
from s6e10.features import raw_features
from s6e10.models import BaselineConfig, fit_baseline
from s6e10.nested import SelectionProtocol, fit_fixed, inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture
from test_train import training_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
CATEGORY, FREQUENCY = (f'f{i:02d}' for i in range(len(FEATURES), len(FEATURES) + 2))


class DistanceTests(unittest.TestCase):
    def test_fit_only_vocabulary_frequency_missing_and_unknown(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:4].copy(), train.iloc[4:8].copy()
        fit['Flight Distance'] = [10., 10., 20., np.nan]
        valid['Flight Distance'] = [10., 30., np.nan, 20.]
        test['Flight Distance'] = 30.
        original = fit.copy(deep=True)
        xf, xv, xt = distance_features(fit, valid, test, 'distance_representation')
        pd.testing.assert_frame_equal(fit, original)
        self.assertEqual(xf[CATEGORY].cat.categories.tolist(), [10., 20.])
        self.assertTrue(xv[CATEGORY].isna().iloc[1:3].all())
        self.assertTrue(xt[CATEGORY].isna().all())
        np.testing.assert_allclose(xf[FREQUENCY], [.5, .5, .25, np.nan], equal_nan=True)
        np.testing.assert_allclose(xv[FREQUENCY], [.5, 0., np.nan, .25], equal_nan=True)
        self.assertTrue(xt[FREQUENCY].eq(0).all())
        for frame, raw in zip((xf, xv, xt), raw_features(fit, valid, test)):
            pd.testing.assert_frame_equal(frame.iloc[:, :len(FEATURES)], raw)
        valid['Flight Distance'] = 999.
        test['Flight Distance'] = 999.
        pd.testing.assert_frame_equal(xf, distance_features(fit, valid, test, 'distance_representation')[0])

    def test_labels_ids_and_rounding_do_not_change_features(self):
        train, test, _ = training_fixture()
        fit = train.iloc[:4].copy()
        fit['Flight Distance'] = [10.1, 10.2, 10.1, 20.]
        before = distance_features(fit, train.iloc[4:8], test, 'distance_representation')
        fit['id'] += 10000
        fit['satisfaction'] = ~fit['satisfaction']
        after = distance_features(fit, train.iloc[4:8], test, 'distance_representation')
        self.assertEqual(before[0][CATEGORY].cat.categories.tolist(), [10.1, 10.2, 20.])
        for a, b in zip(before, after):
            pd.testing.assert_frame_equal(a, b)
        fit['Flight Distance'] = np.nan
        empty_vocab = distance_features(fit, train.iloc[4:8], test.iloc[:0], 'distance_representation')
        self.assertTrue(empty_vocab[0][FREQUENCY].isna().all())
        self.assertTrue(empty_vocab[1][CATEGORY].isna().all())
        self.assertTrue(empty_vocab[1][FREQUENCY].eq(0).all())
        self.assertEqual(len(empty_vocab[2]), 0)

    def test_raw_identity_and_invalid_variant(self):
        train, test, _ = training_fixture()
        for a, b in zip(distance_features(train, train.iloc[:4], test, 'raw'), raw_features(train, train.iloc[:4], test)):
            pd.testing.assert_frame_equal(a, b)
        with self.assertRaisesRegex(ValueError, 'Unknown distance'):
            distance_features(train, train.iloc[:4], test, 'unexpected')

    def test_inner_scope_resume_and_identity_guards(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            output = root / 'run'
            with patch('s6e10.feature_comparison.fit_baseline', wraps=fit_baseline) as fits:
                pilot = run_distances(data, output, CONFIG, folds=[0])
            development, sealed = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            y = train['satisfaction'].astype(int).iloc[development].reset_index(drop=True)
            splits, _ = make_splits(y, 2, SelectionProtocol().outer_seed)
            fit, valid = inner_split(splits[0][0], y, 0, SelectionProtocol())
            for call in fits.call_args_list:
                np.testing.assert_array_equal(call.args[0].index, fit)
                np.testing.assert_array_equal(call.args[2].index, valid)
            expected = sorted(train.iloc[development].iloc[fit]['Flight Distance'].unique())
            self.assertEqual(fits.call_args_list[1].args[0][CATEGORY].cat.categories.tolist(), expected)
            self.assertEqual(pilot['status'], 'partial')
            with (patch('s6e10.feature_comparison.fit_baseline', side_effect=AssertionError('No refit')),
                  patch('s6e10.feature_comparison.fit_fixed', side_effect=AssertionError('No refit'))):
                resumed = run_distances(data, output, CONFIG, folds=[0])
            self.assertEqual(pilot['folds'], resumed['folds'])
            complete = run_distances(data, output, CONFIG, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertFalse(complete['sealed_evaluated'])
            self.assertFalse(list(output.rglob('*.csv')))
            with np.load(output / 'predictions.npz') as a:
                np.testing.assert_array_equal(a['ids'], train.iloc[development]['id'])
                self.assertFalse(np.intersect1d(a['ids'], train.iloc[sealed]['id']).size)
            with patch('s6e10.distance_comparison.source_fingerprint', return_value='changed'):
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    run_distances(data, output, CONFIG, folds=[0])
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_distances(data, output, CONFIG, SelectionProtocol(min_inner_gain=.01))
            lock = output / 'lock_0.json'
            original = lock.read_text()
            lock.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'lock changed'):
                run_distances(data, output, CONFIG, folds=[0])
            lock.write_text(original)
            (output / 'inner_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'inner predictions'):
                run_distances(data, output, CONFIG, folds=[0])

    def test_selected_outer_vocabulary_is_fit_only_and_lock_precedes_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            output = root / 'run'
            development, _ = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            dev = train.iloc[development].reset_index(drop=True)
            splits, _ = make_splits(dev['satisfaction'].astype(int), 2, SelectionProtocol().outer_seed)
            expected = sorted(dev.iloc[splits[0][0]]['Flight Distance'].unique())
            def select(inner, variants, protocol):
                return 'distance_representation', inner['distance_representation']['best_iteration']
            def fixed(*args, **kwargs):
                lock = json.loads((output / 'lock_0.json').read_text())
                self.assertFalse(lock['outer_labels_used'])
                self.assertFalse(lock['sealed_labels_used'])
                self.assertFalse(kwargs)
                self.assertEqual(len(args), 4)
                if CATEGORY in args[0]:
                    self.assertEqual(args[0][CATEGORY].cat.categories.tolist(), expected)
                return fit_fixed(*args)
            with (patch('s6e10.feature_comparison.select_variant', side_effect=select),
                  patch('s6e10.feature_comparison.fit_fixed', side_effect=fixed) as fits):
                run_distances(data, output, CONFIG, folds=[0])
            self.assertEqual(len(fits.call_args_list), 2)
            self.assertEqual(fits.call_args_list[1].args[0].shape[1], len(FEATURES) + 2)


if __name__ == '__main__':
    unittest.main()
