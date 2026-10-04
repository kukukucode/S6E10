import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10.audit import fingerprint
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.diagnostics import (BASE_EXPERIMENT, CAT_EXPERIMENT, find_oof_run,
                                check_base_blend, check_inner_auc, load_checked_oof, make_diagnostics, producer_sources,
                                run_diagnostics, score_predictions)
from s6e10.diversity import choose_weight, source_fingerprint
from s6e10.models import BaselineConfig
from s6e10.oof_outputs import inspect_oof_output, inventory_oof_outputs, print_oof_handoff
from test_diversity_finalize import write_fixture
from test_train import training_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)


def write_document(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, _, _, _ = write_fixture(cls.root)
        cls.prior = cls.root / 'producer'
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data, cls.prior, CONFIG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mixed_dtype_blending_preserves_producer_ties_and_rejects_wrong_auc(self):
        from sklearn.metrics import roc_auc_score
        y = np.array([0, 1, 0, 1])
        xgb = np.array([.11, .21, .31, .39], dtype=np.float32)
        lgb = 1.2 - 3 * xgb.astype(np.float64)
        _, scores = choose_weight(y, lgb, xgb, .00005)
        # Near-ties change when multiplication moves from float32 to float64.
        promoted = np.column_stack((lgb, xgb))
        promoted_auc = roc_auc_score(y, .25 * promoted[:, 0] + .75 * promoted[:, 1])
        self.assertNotEqual(scores['0.75'], promoted_auc)
        check_inner_auc(y, lgb, xgb, scores, fold=2)
        with self.assertRaisesRegex(ValueError, 'fold=2, weight=0.75'):
            check_inner_auc(y, lgb, xgb, dict(scores, **{'0.75': promoted_auc}), fold=2)
        with self.assertRaisesRegex(ValueError, 'Invalid or incomplete'):
            check_inner_auc(y, lgb, np.full(len(y), np.nan, dtype=np.float32), scores, fold=2)

    def test_oof_loader_keeps_each_saved_inner_prediction_dtype(self):
        with patch('s6e10.diagnostics.check_inner_auc', wraps=check_inner_auc) as checker:
            load_checked_oof(self.data, self.prior)
        self.assertEqual(checker.call_count, CONFIG.n_splits)
        for call in checker.call_args_list:
            self.assertEqual(call.args[1].dtype, np.dtype('float64'))
            self.assertEqual(call.args[2].dtype, np.dtype('float32'))

    def test_outer_stacked_blend_recovers_dtypes_and_rejects_changed_values(self):
        xgb = np.array([.11, .21, .31, .39], dtype=np.float32)
        lgb = 1.2 - 3 * xgb.astype(np.float64)
        pred = np.column_stack((lgb, xgb, .25 * lgb + .75 * xgb))
        check_base_blend(pred, .75, lgb.dtype, xgb.dtype)
        changed = pred.copy()
        changed[:, 2] = .25 * pred[:, 0] + .75 * pred[:, 1]
        with self.assertRaisesRegex(ValueError, 'base blend differs'):
            check_base_blend(changed, .75, lgb.dtype, xgb.dtype)
        changed = pred.copy()
        changed[0, 1] += 1e-12
        with self.assertRaisesRegex(ValueError, 'producer dtypes'):
            check_base_blend(changed, .75, lgb.dtype, xgb.dtype)

    def test_source_identity_no_training_readonly_and_aggregate_only(self):
        self.assertEqual(producer_sources()[BASE_EXPERIMENT], source_fingerprint())
        self.assertEqual(producer_sources()[CAT_EXPERIMENT], json.loads((self.prior / 'manifest.json').read_text())['source_sha256'])
        before = {p.relative_to(self.prior).as_posix(): fingerprint(p) for p in self.prior.rglob('*') if p.is_file()}
        with (tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()),
              patch('s6e10.models.fit_baseline', side_effect=AssertionError('No training')),
              patch('s6e10.nested.fit_fixed', side_effect=AssertionError('No training')),
              patch('s6e10.catboost_comparison.fit_cat', side_effect=AssertionError('No training')),
              patch('s6e10.diversity.fit_xgb', side_effect=AssertionError('No training'))):
            output = Path(tmp) / 'diagnostic'
            report = run_diagnostics(self.data, self.prior, output)
            again = run_diagnostics(self.data, self.prior, output)
            self.assertEqual(report['overall'], again['overall'])
            self.assertEqual(len(report['overall']), 5)
            self.assertEqual(report['reference_model'], 'combined')
            for key in ('training_performed', 'selection_performed', 'sealed_evaluated',
                        'submission_written', 'row_level_output_written'):
                self.assertFalse(report[key])
            self.assertEqual(sorted(p.name for p in output.iterdir()), ['manifest.json', 'summary.json'])
            for row in report['groups']:
                self.assertIsNone(row['auc'])  # Synthetic groups are below the frozen display size.
        after = {p.relative_to(self.prior).as_posix(): fingerprint(p) for p in self.prior.rglob('*') if p.is_file()}
        self.assertEqual(before, after)
        _, _, _, _, models, _, _ = load_checked_oof(self.data, self.prior / 'base')
        self.assertEqual(models, ('lgb', 'xgb', 'base_blend'))

    def test_detection_priority_ambiguity_missing_and_finalize_rejection(self):
        self.assertEqual(find_oof_run(roots=[self.root]), self.prior.resolve())
        self.assertEqual(find_oof_run(override=self.prior), self.prior)
        self.assertEqual(find_oof_run(override=self.prior / 'base'), self.prior / 'base')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, 'Do not retrain'):
                find_oof_run(roots=[root])
            (root / 'manifest.json').write_text('{broken')
            self.assertEqual(find_oof_run(roots=[root, self.root]), self.prior.resolve())
            write_document(root / 'manifest.json', ['unrelated metadata'])
            self.assertEqual(find_oof_run(roots=[root, self.root]), self.prior.resolve())
            write_document(root / 'manifest.json', {'experiment': 'cpu_catboost_finalize_v1'})
            with self.assertRaisesRegex(ValueError, 'not finalize/test'):
                find_oof_run(override=root)
            shutil.copytree(self.prior, root, dirs_exist_ok=True)
            with self.assertRaisesRegex(ValueError, 'Multiple OOF runs'):
                find_oof_run(roots=[root, self.root])

    def test_preflight_skips_partial_and_lists_missing_files_before_data_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'partial_cat'
            shutil.copytree(self.prior, run)
            summary = json.loads((run / 'summary.json').read_text())
            summary.update(status='partial', completed_folds=1)
            write_document(run / 'summary.json', summary)
            # A complete base is reusable even when the CatBoost stage is partial.
            self.assertEqual(find_oof_run(roots=[root]), (run / 'base').resolve())
            with patch('s6e10.diagnostics.load_data', side_effect=AssertionError('No data load')):
                with self.assertRaisesRegex(ValueError, 'is partial'):
                    load_checked_oof(self.data, run)
            with self.assertRaisesRegex(ValueError, 'is partial'):
                find_oof_run(override=run)
            (run / 'base' / 'predictions.npz').unlink()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                with self.assertRaisesRegex(FileNotFoundError, '保存版のOutputタブ'):
                    find_oof_run(roots=[root], report=True)
            self.assertIn('predictions.npz', output.getvalue())
            self.assertIn('1/2 folds', output.getvalue())
            self.assertIn(str(run.resolve()), output.getvalue())
            self.assertTrue(all(not x['files_complete'] for x in inventory_oof_outputs([root])))

    def test_handoff_does_not_claim_saved_kaggle_version_and_does_not_write(self):
        before = {p: fingerprint(p) for p in self.prior.rglob('*') if p.is_file()}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            item = print_oof_handoff(self.prior)
        self.assertTrue(item['files_complete'])
        self.assertIn('保存済みKaggle Versionの存在は未確認', output.getvalue())
        self.assertIn('Add Input', output.getvalue())
        self.assertEqual(before, {p: fingerprint(p) for p in self.prior.rglob('*') if p.is_file()})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'manifest.json').write_text('{broken')
            self.assertFalse(inspect_oof_output(root)['files_complete'])
            write_document(root / 'manifest.json', {'experiment': CAT_EXPERIMENT})
            self.assertFalse(inspect_oof_output(root)['files_complete'])

    def test_data_and_source_identity_fail_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            frame = pd.read_csv(data / 'train.csv')
            frame.loc[0, 'Age'] += 1
            frame.to_csv(data / 'train.csv', index=False)
            with self.assertRaisesRegex(ValueError, 'data hash differs'):
                run_diagnostics(data, self.prior, root / 'output')
            self.assertFalse((root / 'output').exists())
            with patch('s6e10.diagnostics.producer_sources', return_value={CAT_EXPERIMENT: 'changed'}):
                with self.assertRaisesRegex(ValueError, 'producer source differs'):
                    load_checked_oof(self.data, self.prior)

    def test_partial_and_corrupt_fold_lock_or_indices_are_rejected(self):
        for kind in ('partial', 'prediction', 'lock', 'indices', 'split'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = root / 'producer'
                shutil.copytree(self.prior, run)
                if kind == 'partial':
                    summary = json.loads((run / 'summary.json').read_text())
                    summary['status'] = 'partial'
                    write_document(run / 'summary.json', summary)
                    error = 'is partial'
                elif kind == 'prediction':
                    (run / 'fold_0.npz').write_bytes(b'broken')
                    error = 'hash mismatch'
                elif kind == 'lock':
                    (run / 'lock_0.json').write_text('{}')
                    error = 'hash mismatch'
                else:
                    binary = run / ('fold_0.npz' if kind == 'indices' else 'split.npz')
                    with np.load(binary) as a:
                        arrays = {k: a[k].copy() for k in a.files}
                    key = 'valid_indices' if kind == 'indices' else 'sealed'
                    arrays[key] = arrays[key][::-1]
                    np.savez(binary, **arrays)
                    if kind == 'indices':
                        meta = json.loads((run / 'fold_0.json').read_text())
                        meta['prediction_sha256'] = fingerprint(binary)
                        write_document(run / 'fold_0.json', meta)
                    error = 'indices differ' if kind == 'indices' else 'split sealed differs'
                with self.assertRaisesRegex(ValueError, error):
                    run_diagnostics(self.data, run, root / 'output')
                self.assertFalse((root / 'output').exists())

    def test_aggregate_labels_and_changed_base_artifacts_are_rejected(self):
        for kind in ('labels', 'base_inner', 'blend'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp) / 'producer'
                shutil.copytree(self.prior, run)
                if kind == 'labels':
                    binary = run / 'predictions.npz'
                    with np.load(binary) as a:
                        arrays = {k: a[k].copy() for k in a.files}
                    arrays['y'] = 1 - arrays['y']
                    np.savez(binary, **arrays)
                    error = 'Aggregate OOF'
                elif kind == 'base_inner':
                    binary = run / 'base' / 'inner_0.npz'
                    with np.load(binary) as a:
                        arrays = {k: a[k].copy() for k in a.files}
                    arrays['lgb_pred'] = 1 - arrays['lgb_pred']
                    np.savez(binary, **arrays)
                    error = 'inner predictions disagree|artifact hash mismatch'
                else:
                    binary = run / 'fold_0.npz'
                    with np.load(binary) as a:
                        arrays = {k: a[k].copy() for k in a.files}
                    arrays['predictions'][:, 2] = .123
                    np.savez(binary, **arrays)
                    meta = json.loads((run / 'fold_0.json').read_text())
                    meta['prediction_sha256'] = fingerprint(binary)
                    write_document(run / 'fold_0.json', meta)
                    error = 'blend differs'
                with self.assertRaisesRegex(ValueError, error):
                    load_checked_oof(self.data, run)

    def test_fixed_metrics_correlations_and_small_group_suppression(self):
        train, _, _ = training_fixture()
        rows = pd.concat([train] * 5, ignore_index=True)
        y = rows['satisfaction'].astype(int).to_numpy()
        rows['Class'] = 'large'
        rows.loc[:9, 'Class'] = 'tiny'
        rows.loc[10:19, 'Arrival Delay in Minutes'] = np.nan
        pred = np.column_stack((np.where(y, .8, .2), np.where(y, .7, .3), np.full(len(y), .5)))
        report = make_diagnostics(rows, y, np.arange(len(y)) % 2, pred, ('first', 'second', 'constant'))
        self.assertAlmostEqual(report['overall'][0]['auc'], 1.)
        self.assertAlmostEqual(report['overall'][0]['brier'], .04)
        self.assertAlmostEqual(report['overall'][0]['log_loss'], -np.log(.8))
        self.assertAlmostEqual(report['prediction_pearson']['first']['second'], 1.)
        self.assertIsNone(report['prediction_pearson']['constant']['first'])
        self.assertAlmostEqual(report['prediction_spearman']['first']['second'], 1.)
        large = [r for r in report['groups'] if r['feature'] == 'Class' and r['group'] == 'large']
        self.assertTrue(all(r['metrics_available'] for r in large))
        first = next(r for r in large if r['model'] == 'first')
        self.assertAlmostEqual(first['brier_delta_vs_reference'], .04 - .25)
        tiny = [r for r in report['groups'] if r['group'] in ('tiny', 'missing')]
        self.assertTrue(all(r['auc'] is None and not r['metrics_available'] for r in tiny))
        self.assertIsNone(score_predictions(np.array([1, 1]), np.array([.4, .6]))['auc'])
        json.dumps(report, allow_nan=False)

    def test_output_cannot_overwrite_input_and_diagnostic_identity_is_fixed(self):
        with self.assertRaisesRegex(ValueError, 'separate from source'):
            run_diagnostics(self.data, self.prior, self.prior / 'diagnostic')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / 'diagnostic'
            run_diagnostics(self.data, self.prior, output)
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_diagnostics(self.data, self.prior / 'base', output)


if __name__ == '__main__':
    unittest.main()
