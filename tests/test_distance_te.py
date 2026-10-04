import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from s6e10.audit import FEATURES
from s6e10.distance_te_comparison import run_distance_te
from s6e10.distance_te_features import (TE_COLUMN, TE_FOLDS, distance_te_features,
                                       smoothed_encoding)
from s6e10.features import raw_features
from s6e10.models import BaselineConfig
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture
from test_train import training_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)


class DistanceTETests(unittest.TestCase):
    def test_smoothed_values_missing_unseen_and_empty(self):
        encoded = smoothed_encoding([10., 10., np.nan, np.nan], [1, 1, 0, 0], [10., np.nan, 999.])
        np.testing.assert_allclose(encoded, [52 / 102, 50 / 102, .5])
        self.assertEqual(encoded.dtype, np.float32)
        self.assertEqual(smoothed_encoding([10.], [1], []).shape, (0,))

    def test_entire_held_partition_labels_excluded_including_prior(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:50].copy(), train.iloc[50:60].copy()
        fit['Flight Distance'] = np.arange(len(fit))
        y = fit['satisfaction'].astype(int).to_numpy()
        baseline = distance_te_features(fit, valid, test, 'distance_target_encoding', y, 42)
        for learn, held in KFold(TE_FOLDS, shuffle=True, random_state=42).split(fit):
            # Unique distances fall back to the complementary partition's prior.
            np.testing.assert_allclose(baseline[0][TE_COLUMN].iloc[held], y[learn].mean())
            changed = y.copy()
            changed[held] = 1 - changed[held]
            altered = distance_te_features(fit, valid, test, 'distance_target_encoding', changed, 42)
            np.testing.assert_array_equal(baseline[0][TE_COLUMN].iloc[held], altered[0][TE_COLUMN].iloc[held])
        for a, b in zip(baseline, distance_te_features(fit, valid, test, 'distance_target_encoding', y, 42)):
            pd.testing.assert_frame_equal(a, b)

    def test_validation_test_targets_support_and_indices_cannot_change_training_te(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:50].copy(), train.iloc[50:60].copy()
        y = fit['satisfaction'].astype(int).to_numpy()
        original = fit.copy(deep=True)
        baseline = distance_te_features(fit, valid, test, 'distance_target_encoding', y, 43)
        pd.testing.assert_frame_equal(fit, original)
        for frame, raw in zip(baseline, raw_features(fit, valid, test)):
            pd.testing.assert_frame_equal(frame.iloc[:, :len(FEATURES)], raw)
        expected = smoothed_encoding(fit['Flight Distance'], y, valid['Flight Distance'])
        np.testing.assert_array_equal(baseline[1][TE_COLUMN], expected)
        fit['satisfaction'] = ~fit['satisfaction']
        valid['satisfaction'] = ~valid['satisfaction']
        valid['Flight Distance'] = 100000.
        test['Flight Distance'] = 100000.
        altered = distance_te_features(fit, valid, test, 'distance_target_encoding', y, 43)
        pd.testing.assert_frame_equal(baseline[0], altered[0])
        np.testing.assert_allclose(altered[1][TE_COLUMN], y.mean())
        np.testing.assert_allclose(altered[2][TE_COLUMN], y.mean())
        fit.index = np.arange(1000, 1050)
        reindexed = distance_te_features(fit, valid, test, 'distance_target_encoding', y, 43)
        np.testing.assert_array_equal(baseline[0][TE_COLUMN], reindexed[0][TE_COLUMN])

    def test_raw_identity_and_invalid_labels(self):
        train, test, _ = training_fixture()
        fit = train.iloc[:20]
        for a, b in zip(distance_te_features(fit, train.iloc[20:30], test, 'raw', None, 42),
                        raw_features(fit, train.iloc[20:30], test)):
            pd.testing.assert_frame_equal(a, b)
        for labels in ([1] * 19, [np.nan] * 20, [2] * 20):
            with self.assertRaisesRegex(ValueError, 'aligned binary'):
                distance_te_features(fit, train.iloc[20:30], test, 'distance_target_encoding', labels, 42)
        with self.assertRaisesRegex(ValueError, 'Unknown distance TE'):
            distance_te_features(fit, train.iloc[20:30], test, 'unexpected', None, 42)

    def test_nested_label_boundaries_lock_before_outer_resume_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            output = root / 'run'
            protocol = SelectionProtocol()
            development, sealed = sealed_split(train['satisfaction'].astype(int), protocol)
            dev = train.iloc[development].reset_index(drop=True)
            y = dev['satisfaction'].astype(int)
            splits, _ = make_splits(y, CONFIG.n_splits, protocol.outer_seed)
            fit, valid = inner_split(splits[0][0], y, 0, protocol)
            def features(f, v, t, variant, fit_y, seed):
                is_inner = np.array_equal(f.index, fit)
                expected_fit, expected_valid = (fit, valid) if is_inner else splits[0]
                np.testing.assert_array_equal(f.index, expected_fit)
                np.testing.assert_array_equal(v.index, expected_valid)
                np.testing.assert_array_equal(fit_y, y.iloc[expected_fit])
                self.assertFalse(np.intersect1d(f.index, v.index).size)
                self.assertEqual(seed, CONFIG.seed)
                self.assertEqual(len(t), 0)
                if not is_inner:
                    lock = json.loads((output / 'lock_0.json').read_text())
                    self.assertFalse(lock['outer_labels_used'])
                    self.assertEqual(lock['selected_variant'], 'distance_target_encoding')
                return distance_te_features(f, v, t, variant, fit_y, seed)
            def select(inner, variants, protocol):
                return variants[1], inner[variants[1]]['best_iteration']
            with (patch('s6e10.distance_te_comparison.distance_te_features', side_effect=features) as calls,
                  patch('s6e10.distance_te_comparison.select_variant', side_effect=select)):
                pilot = run_distance_te(data, output, CONFIG, folds=[0])
            self.assertEqual(calls.call_count, 4)
            self.assertEqual(pilot['status'], 'partial')
            with (patch('s6e10.distance_te_comparison.fit_baseline', side_effect=AssertionError('No refit')),
                  patch('s6e10.distance_te_comparison.fit_fixed', side_effect=AssertionError('No refit'))):
                resumed = run_distance_te(data, output, CONFIG, folds=[0])
            self.assertEqual(pilot['folds'], resumed['folds'])
            complete = run_distance_te(data, output, CONFIG, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertFalse(complete['sealed_evaluated'])
            self.assertFalse(list(output.rglob('*.csv')))
            with np.load(output / 'predictions.npz', allow_pickle=False) as a:
                self.assertFalse(np.intersect1d(a['ids'], train.iloc[sealed]['id']).size)
                self.assertTrue(np.isfinite(a['selected_oof']).all())
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['feature_definition']['smoothing'], 100.)
            self.assertFalse(manifest['ensemble_weights_changed'])
            with patch('s6e10.distance_te_comparison.source_fingerprint', return_value='changed'):
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    run_distance_te(data, output, CONFIG, folds=[0])
            (output / 'inner_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'inner predictions'):
                run_distance_te(data, output, CONFIG, folds=[0])


if __name__ == '__main__':
    unittest.main()
