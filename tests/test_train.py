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

from s6e10.audit import CATEGORICAL, FEATURES, NUMERIC
from s6e10.features import raw_features
from s6e10.models import BaselineConfig
from s6e10.split import make_splits
from s6e10.train import run_training


def training_fixture():
    rng = np.random.default_rng(42)
    train = pd.DataFrame({c: rng.integers(1, 6, 600) for c in NUMERIC})
    train['Age'] = rng.integers(7, 85, 600)
    for c in CATEGORICAL:
        train[c] = rng.choice(['a', 'b'], 600)
    train['id'] = np.arange(600)
    train['satisfaction'] = train['Age'] > 42
    test = train.drop(columns='satisfaction').iloc[:20].copy()
    test['id'] = np.arange(600, 620)
    sample = pd.DataFrame({'id': test['id'], 'satisfaction': 0.5})
    return train, test, sample


class TrainingTests(unittest.TestCase):
    def test_fold_local_categories_and_id_exclusion(self):
        train, test, _ = training_fixture()
        valid = train.iloc[:10].copy()
        valid['Gender'] = 'unseen'
        test['Gender'] = 'unseen'
        fit, va, te = raw_features(train, valid, test)
        self.assertEqual(fit.shape[1], len(FEATURES))
        name = f'f{FEATURES.index("Gender"):02d}'
        self.assertTrue(va[name].isna().all())
        self.assertTrue(te[name].isna().all())
        self.assertEqual(list(fit[name].cat.categories), ['a', 'b'])

    def test_stratified_splits_cover_once_and_are_reproducible(self):
        train, _, _ = training_fixture()
        first, ids = make_splits(train['satisfaction'].astype(int))
        second, other_ids = make_splits(train['satisfaction'].astype(int))
        np.testing.assert_array_equal(ids, other_ids)
        self.assertEqual(len(np.concatenate([va for _, va in first])), len(train))
        for (tr, va), (tr2, va2) in zip(first, second):
            self.assertEqual(len(np.intersect1d(tr, va)), 0)
            np.testing.assert_array_equal(va, va2)

    def test_partial_resume_full_oof_and_cache_safety(self):
        train, test, sample = training_fixture()
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=30, early_stopping=3, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data = root / 'data'
            data.mkdir()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            output, submission = root / 'run', root / 'submission.csv'
            partial = run_training(data, output, config, folds=[0], submission=submission)
            self.assertEqual(partial['status'], 'partial')
            self.assertIsNone(partial['pooled_oof_auc'])
            self.assertFalse(submission.exists())
            full = run_training(data, output, config, folds=[1], submission=submission)
            self.assertEqual(full['status'], 'complete')
            self.assertGreater(full['pooled_oof_auc'], 0.9)
            with np.load(output / 'predictions.npz', allow_pickle=False) as arrays:
                self.assertEqual(full['pooled_oof_auc'], roc_auc_score(arrays['y'], arrays['oof']))
                np.testing.assert_array_equal(arrays['ids'], train['id'])
                np.testing.assert_array_equal(arrays['test_ids'], test['id'])
                self.assertEqual(arrays['oof'].dtype, np.float64)
            exported = pd.read_csv(submission)
            np.testing.assert_array_equal(exported['id'], test['id'])
            with patch('s6e10.train.fit_baseline', side_effect=AssertionError('Unexpected retraining')):
                run_training(data, output, config)
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_training(data, output, BaselineConfig(n_splits=2, threads=1, max_rounds=31, early_stopping=3))
            (output / 'fold_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'Corrupt'):
                run_training(data, output, config)


if __name__ == '__main__':
    unittest.main()
