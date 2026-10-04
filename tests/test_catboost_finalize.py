import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10.catboost_comparison import fit_cat
from s6e10.catboost_finalize import run_cat_finalize
from s6e10.diversity_finalize import run_finalize
from s6e10.models import fit_baseline
from s6e10.nested import SelectionProtocol, sealed_split
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture


class CatBoostFinalizeTests(unittest.TestCase):
    def test_inner_scope_csv_order_baseline_identity_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, test, hashes = write_fixture(root)
            output, submission = root / 'run', root / 'submission.csv'
            development, sealed = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            with (patch('s6e10.catboost_finalize.fit_baseline', wraps=fit_baseline) as inner,
                  patch('s6e10.catboost_finalize.fit_cat', wraps=fit_cat) as cat_fits):
                result = run_cat_finalize(data, output, submission, CONFIG, expected_hashes=hashes)
            for frame in (inner.call_args.args[0], inner.call_args.args[2],
                          cat_fits.call_args_list[0].args[0], cat_fits.call_args_list[0].args[3]):
                self.assertTrue(np.isin(frame.index, development).all())
                self.assertFalse(np.intersect1d(frame.index, sealed).size)
            lock = json.loads((output / 'selection.json').read_text())
            self.assertFalse(lock['outer_scores_used'])
            self.assertFalse(lock['sealed_scores_used'])
            self.assertFalse(lock['leaderboard_used'])
            self.assertFalse(result['sealed_evaluated'])
            self.assertIsNone(result['final_oof_auc'])
            self.assertAlmostEqual(sum(result['family_weights'].values()), 1.)
            for path in (submission, root / 'submission_base.csv'):
                frame = pd.read_csv(path)
                np.testing.assert_array_equal(frame['id'], test['id'])
                self.assertEqual(list(frame.columns), ['id', 'satisfaction'])
                self.assertTrue(frame['satisfaction'].between(0, 1).all())
            old = run_finalize(data, root / 'old06', root / 'old06.csv', CONFIG)
            self.assertEqual(result['base_submission_sha256'], old['submission_sha256'])
            with (patch('s6e10.catboost_finalize.fit_baseline', side_effect=AssertionError('No refit')),
                  patch('s6e10.catboost_finalize.fit_fixed', side_effect=AssertionError('No refit')),
                  patch('s6e10.catboost_finalize.fit_xgb', side_effect=AssertionError('No refit')),
                  patch('s6e10.catboost_finalize.fit_cat', side_effect=AssertionError('No refit'))):
                resumed = run_cat_finalize(data, output, submission, CONFIG, expected_hashes=hashes)
            self.assertEqual(result['submission_sha256'], resumed['submission_sha256'])

    def test_zero_weight_skips_cat_final_fits_and_positive_weight_uses_locked_rounds(self):
        from s6e10.diversity import choose_weight
        for weight in (0., .25):
            with self.subTest(weight=weight), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(tmp)
                data, _, _, _ = write_fixture(root)
                # Exercise both final-fit branches without relying on a fixture's
                # accidental AUC optimum. The checked rule receives the same override.
                def select(y, first, second, threshold):
                    _, scores = choose_weight(y, first, second, threshold)
                    return weight, scores
                def spy_fit(*args, **kwargs):
                    if kwargs.get('rounds') is not None:
                        lock = json.loads((root / 'run' / 'selection.json').read_text())
                        self.assertEqual(kwargs['rounds'], lock['cat_rounds'])
                        self.assertEqual(set(kwargs), {'rounds'})
                        self.assertTrue((root / 'run' / 'finalization_state.json').is_file())
                    return fit_cat(*args, **kwargs)
                with (patch('s6e10.catboost_finalize.choose_weight', side_effect=select),
                      patch('s6e10.catboost_finalize.fit_cat', side_effect=spy_fit) as fits):
                    result = run_cat_finalize(data, root / 'run', root / 'submission.csv', CONFIG)
                self.assertEqual(len(fits.call_args_list), 1 + (CONFIG.n_splits if weight > 0 else 0))
                self.assertEqual(result['submissions_identical'], weight == 0)
                self.assertTrue(all(m['cat_fitted'] == (weight > 0) for m in result['folds']))

    def test_hash_mismatch_and_cat_cap_fail_before_final_fits(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            def cap(*args, **kwargs):
                model = fit_cat(*args, **kwargs)
                model.get_evals_result = lambda: {'validation': {'AUC': [0.5] * CONFIG.max_rounds}}
                return model
            with patch('s6e10.catboost_finalize.fit_fixed', side_effect=AssertionError('No final fit')):
                with self.assertRaisesRegex(ValueError, 'compared dataset'):
                    run_cat_finalize(data, root / 'wrong', root / 'submission.csv', CONFIG,
                                     expected_hashes=dict(hashes, train='wrong'))
                with patch('s6e10.catboost_finalize.fit_cat', side_effect=cap):
                    with self.assertRaisesRegex(ValueError, 'round cap'):
                        run_cat_finalize(data, root / 'cap', root / 'submission.csv', CONFIG)
            self.assertFalse((root / 'submission.csv').exists())
            self.assertFalse((root / 'cap' / 'selection.json').exists())

    def test_changed_lock_predictions_and_config_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            output, submission = root / 'run', root / 'submission.csv'
            run_cat_finalize(data, output, submission, CONFIG)
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_cat_finalize(data, output, submission, CONFIG, SelectionProtocol(min_inner_gain=.01))
            path = output / 'selection.json'
            original = path.read_text()
            lock = json.loads(original)
            lock['cat_rounds'] += 1
            path.write_text(json.dumps(lock))
            with self.assertRaises(ValueError):
                run_cat_finalize(data, output, submission, CONFIG)
            path.write_text(original)
            binary = output / 'selection_predictions.npz'
            saved = binary.read_bytes()
            binary.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'Corrupt inner'):
                run_cat_finalize(data, output, submission, CONFIG)
            binary.write_bytes(saved)
            (output / 'final_fold_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'cache identity'):
                run_cat_finalize(data, output, submission, CONFIG)


if __name__ == '__main__':
    unittest.main()
