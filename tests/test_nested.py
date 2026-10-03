import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from s6e10.audit import FEATURES, RATINGS
from s6e10.features import raw_features
from s6e10.models import BaselineConfig
from s6e10.nested import (SelectionProtocol, fit_fixed, inner_split,
                          run_nested, sealed_split, select_candidate)
from s6e10.rating_features import VARIANTS, rating_features
from s6e10.split import make_splits
from test_train import training_fixture


class NestedTests(unittest.TestCase):
    def test_rating_transforms_are_fold_local_and_preserve_inputs(self):
        train, test, _ = training_fixture()
        train.loc[:4, RATINGS[0]] = [0, 1, 2, 3, 4]
        fit, valid = train.iloc[1:5].copy(), train.iloc[:1].copy()
        test.loc[test.index[0], RATINGS[0]] = 0
        col = f'f{FEATURES.index(RATINGS[0]):02d}'
        raw = rating_features(fit, valid, test, 'raw')
        for a, b in zip(raw, raw_features(fit, valid, test)):
            self.assertTrue(a.equals(b))
        cats = rating_features(fit, valid, test, 'rating_categories')
        self.assertEqual(list(cats[0][col].cat.categories), [1, 2, 3, 4])
        self.assertTrue(cats[1][col].isna().all())
        flags = rating_features(fit, valid, test, 'rating_zero_missing_flags')
        self.assertTrue(flags[1][col].isna().all())
        self.assertEqual(flags[1][f'f{len(FEATURES):02d}'].tolist(), [1])
        self.assertEqual(flags[0].shape[1], len(FEATURES) + len(RATINGS))
        self.assertEqual(valid[RATINGS[0]].tolist(), [0])

    def test_selection_uses_only_inner_scores_with_fixed_fallback(self):
        protocol = SelectionProtocol()
        inner = {v: {'auc': .8, 'best_iteration': 50, 'hit_round_cap': False} for v in VARIANTS}
        self.assertEqual(select_candidate(inner, protocol), ('raw', 50))
        inner['rating_categories']['auc'] = .80004
        self.assertEqual(select_candidate(inner, protocol), ('raw', 50))
        inner['rating_categories'].update(auc=.8002, best_iteration=75)
        self.assertEqual(select_candidate(inner, protocol), ('rating_categories', 75))
        inner['raw']['hit_round_cap'] = True
        with self.assertRaisesRegex(ValueError, 'round cap'):
            select_candidate(inner, protocol)

    def test_inner_indices_exclude_outer_validation_and_fixed_fit_has_no_eval_set(self):
        train, _, _ = training_fixture()
        y = train['satisfaction'].astype(int)
        protocol = SelectionProtocol()
        splits, _ = make_splits(y, 5, protocol.outer_seed)
        for fold, (outer_fit, outer_valid) in enumerate(splits):
            fit, valid = inner_split(outer_fit, y, fold, protocol)
            self.assertEqual(len(np.intersect1d(fit, valid)), 0)
            self.assertEqual(len(np.intersect1d(np.union1d(fit, valid), outer_valid)), 0)
            np.testing.assert_array_equal(np.union1d(fit, valid), np.sort(outer_fit))
        with patch('s6e10.nested.lgb.LGBMClassifier') as factory:
            factory.return_value.classes_ = np.array([0, 1])
            fit_fixed(train[FEATURES], y, BaselineConfig(), 37)
        self.assertEqual(factory.call_args.kwargs['n_estimators'], 37)
        self.assertEqual(factory.return_value.fit.call_args.kwargs, {})
        self.assertEqual(len(factory.return_value.fit.call_args.args), 2)

    def test_nested_partial_resume_complete_and_frozen_manifest(self):
        train, test, sample = training_fixture()
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=30, early_stopping=3, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data = root / 'data'
            data.mkdir()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            output = root / 'run'
            partial = run_nested(data, output, config, folds=[0])
            self.assertIsNone(partial['selected_nested_oof_auc'])
            with patch('s6e10.nested.fit_baseline', side_effect=AssertionError('Unexpected retraining')):
                run_nested(data, output, config, folds=[0])
            complete = run_nested(data, output, config, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertFalse(list(output.glob('*.csv')))
            with np.load(output / 'predictions.npz', allow_pickle=False) as arrays:
                self.assertEqual(roc_auc_score(arrays['y'], arrays['selected_oof']), complete['selected_nested_oof_auc'])
                development, sealed = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
                np.testing.assert_array_equal(arrays['ids'], train.iloc[development]['id'])
                self.assertEqual(len(np.intersect1d(arrays['ids'], train.iloc[sealed]['id'])), 0)
            self.assertFalse(complete['sealed_evaluated'])
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_nested(data, output, config, SelectionProtocol(min_inner_gain=.01))
            (output / 'fold_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'Corrupt'):
                run_nested(data, output, config)


if __name__ == '__main__':
    unittest.main()
