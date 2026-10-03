import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10.audit import fingerprint
from s6e10.diversity_finalize import run_finalize
from s6e10.models import BaselineConfig, fit_baseline
from s6e10.nested import SelectionProtocol, sealed_split
from test_train import training_fixture


def write_fixture(root):
    data = root / 'data'
    data.mkdir()
    train, test, sample = training_fixture()
    for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
        frame.to_csv(data / f'{name}.csv', index=False)
    hashes = {name: fingerprint(data / f'{name}.csv') for name in ('train', 'test', 'sample_submission')}
    return data, train, test, hashes


class BlendFinalizeTests(unittest.TestCase):
    def test_lock_excludes_sealed_final_csv_rows_and_exact_resume(self):
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, test, hashes = write_fixture(root)
            output, submission = root / 'run', root / 'submission.csv'
            development, sealed = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            with patch('s6e10.diversity_finalize.fit_baseline', wraps=fit_baseline) as inner_fit:
                summary = run_finalize(data, output, submission, config, expected_hashes=hashes)
            fit_args = inner_fit.call_args.args
            for frame in (fit_args[0], fit_args[2]):
                self.assertFalse(np.intersect1d(frame.index, sealed).size)
                self.assertTrue(np.isin(frame.index, development).all())
            lock = json.loads((output / 'selection.json').read_text())
            self.assertFalse(lock['outer_scores_used'])
            self.assertFalse(lock['sealed_scores_used'])
            self.assertFalse(lock['leaderboard_used'])
            self.assertEqual(summary['status'], 'complete')
            self.assertIsNone(summary['final_oof_auc'])
            self.assertFalse(summary['sealed_evaluated'])
            result = pd.read_csv(submission)
            np.testing.assert_array_equal(result['id'], test['id'])
            self.assertTrue(result['satisfaction'].between(0, 1).all())
            self.assertEqual(list(result.columns), ['id', 'satisfaction'])
            with (patch('s6e10.diversity_finalize.fit_baseline', side_effect=AssertionError('No retraining')),
                  patch('s6e10.diversity_finalize.fit_fixed', side_effect=AssertionError('No retraining')),
                  patch('s6e10.diversity_finalize.fit_xgb', side_effect=AssertionError('No retraining'))):
                resumed = run_finalize(data, output, submission, config, expected_hashes=hashes)
            self.assertEqual(summary['submission_sha256'], resumed['submission_sha256'])

    def test_wrong_input_identity_and_cap_fail_before_final_fit(self):
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=1, early_stopping=1, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            with patch('s6e10.diversity_finalize.fit_fixed', side_effect=AssertionError('Must not final fit')):
                with self.assertRaisesRegex(ValueError, 'compared dataset'):
                    run_finalize(data, root / 'wrong', root / 'submission.csv', config,
                                 expected_hashes=dict(hashes, train='wrong'))
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_finalize(data, root / 'cap', root / 'submission.csv', config)
            self.assertFalse((root / 'submission.csv').exists())

    def test_changed_lock_and_corrupt_prediction_are_rejected(self):
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            output, submission = root / 'run', root / 'submission.csv'
            run_finalize(data, output, submission, config)
            lock_path = output / 'selection.json'
            original = lock_path.read_text()
            lock = json.loads(original)
            lock['lgb_rounds'] += 1
            lock_path.write_text(json.dumps(lock))
            with self.assertRaises(ValueError):
                run_finalize(data, output, submission, config)
            lock_path.write_text(original)
            (output / 'final_fold_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'cache identity'):
                run_finalize(data, output, submission, config)


if __name__ == '__main__':
    unittest.main()
