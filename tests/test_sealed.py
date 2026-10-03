import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from s6e10.artifacts import write_json
from s6e10.models import BaselineConfig
from s6e10.nested import run_nested
from s6e10.sealed import audit_sealed, finalize, lock_selection
from test_train import training_fixture


class SealedTests(unittest.TestCase):
    def test_lock_audit_finalize_order_and_identity_guards(self):
        train, test, sample = training_fixture()
        config = BaselineConfig(n_splits=2, threads=1, max_rounds=30, early_stopping=3, log_period=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data = root / 'data'
            data.mkdir()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            output = root / 'run'
            run_nested(data, output, config, folds=[0])
            with self.assertRaisesRegex(ValueError, 'Complete development'):
                lock_selection(data, output)
            run_nested(data, output, config, folds=[1])
            lock = lock_selection(data, output)
            self.assertEqual(lock['selection_scope'], 'development inner validation only')
            self.assertFalse(lock['outer_scores_used'] or lock['sealed_scores_used'] or lock['leaderboard_used'])
            with self.assertRaisesRegex(ValueError, 'completed audit'):
                finalize(data, output, root / 'submission.csv')
            result = audit_sealed(data, output)
            with patch('s6e10.sealed.fit_fixed', side_effect=AssertionError('Unexpected refitting')):
                self.assertEqual(audit_sealed(data, output), result)
                self.assertEqual(lock_selection(data, output), lock)
            submission = root / 'submission.csv'
            finalize(data, output, submission)
            exported = pd.read_csv(submission)
            self.assertTrue(exported['id'].equals(test['id']))
            self.assertTrue(exported['satisfaction'].between(0, 1).all())
            with patch('s6e10.sealed.fit_fixed', side_effect=AssertionError('Unexpected refitting')):
                finalize(data, output, submission)
            changed = dict(lock, rounds=lock['rounds'] + 1)
            write_json(output / 'selection.json', changed)
            with self.assertRaisesRegex(ValueError, 'frozen selection rule'):
                audit_sealed(data, output)
            write_json(output / 'selection.json', lock)
            train.loc[0, 'Age'] += 1
            train.to_csv(data / 'train.csv', index=False)
            with self.assertRaisesRegex(ValueError, 'data/code identity'):
                audit_sealed(data, output)


if __name__ == '__main__':
    unittest.main()
