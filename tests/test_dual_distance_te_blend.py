import builtins
import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from build_notebooks import build_dual_distance_te_blend
from s6e10.audit import fingerprint
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.diagnostics import load_checked_oof
from s6e10.distance_te_blend import load_checked_te, replace_lgb, run_distance_te_blend
from s6e10.distance_te_comparison import run_distance_te
from s6e10.dual_distance_te_blend import (find_dual_blend_inputs, find_xgb_te_run,
    load_checked_xgb_te, run_dual_distance_te_blend, xgb_te_producer_source)
from s6e10.models import BaselineConfig
from s6e10.xgb_distance_te_comparison import run_xgb_distance_te, source_fingerprint
from test_distance_te_blend import read, write
from test_diversity_finalize import write_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)


class DualDistanceTEBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, _, _, _ = write_fixture(cls.root)
        cls.reference, cls.lgb, cls.xgb = (cls.root / name for name in ('reference', 'lgb', 'xgb'))
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data, cls.reference, CONFIG)
            run_distance_te(cls.data, cls.lgb, CONFIG)
            run_xgb_distance_te(cls.data, cls.xgb, CONFIG, prior_run=cls.reference)
        cls.checked = load_checked_oof(cls.data, cls.reference)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_source_unique_complete_discovery_and_missing_outputs(self):
        self.assertEqual(xgb_te_producer_source(), source_fingerprint())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(find_dual_blend_inputs(roots=[self.root]), (self.reference, self.lgb, self.xgb))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, 'No automatic training'):
                find_xgb_te_run([root])
            shutil.copytree(self.xgb, root / 'a')
            shutil.copytree(self.xgb, root / 'b')
            with self.assertRaisesRegex(ValueError, 'Multiple complete'):
                find_xgb_te_run([root])
            document = read(root / 'b' / 'summary.json')
            document['status'] = 'partial'
            write(root / 'b' / 'summary.json', document)
            self.assertEqual(find_xgb_te_run([root]), root / 'a')
            with self.assertRaisesRegex(ValueError, 'Complete stage16'):
                find_xgb_te_run(override=root / 'b')
            (root / 'a' / 'inner_0.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete stage16'):
                find_xgb_te_run(override=root / 'a')

    def test_three_blends_frozen_before_scoring_no_training_and_exact_resume(self):
        rows, y, fold_id, pred, _, _, identity = self.checked
        lgb, *_ = load_checked_te(self.lgb, self.reference, rows, y, fold_id, pred)
        checked_xgb = load_checked_xgb_te(self.xgb, self.reference, rows, y, fold_id, pred, identity)
        xgb, dtypes, *_ = checked_xgb
        expected = np.empty(len(y))
        for fold in range(CONFIG.n_splits):
            wx = read(self.reference / 'base' / f'lock_{fold}.json')['xgb_weight']
            wc = read(self.reference / f'lock_{fold}.json')['cat_weight']
            mask = fold_id == fold
            expected[mask] = replace_lgb(lgb[mask], xgb[mask], pred[mask, 3], dtypes[fold], wx, wc)
        before = {str(p): fingerprint(p) for folder in (self.reference, self.lgb, self.xgb)
                  for p in folder.rglob('*') if p.is_file()}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root, output = Path(tmp), Path(tmp) / 'dual'
            old = run_distance_te_blend(self.data, self.reference, self.lgb, root / 'single')
            def score(labels, predictions):
                self.assertTrue((output / 'lock.json').is_file())
                return roc_auc_score(labels, predictions)
            with (patch('s6e10.distance_te_comparison.fit_baseline', side_effect=AssertionError('No training')),
                  patch('s6e10.diversity.fit_xgb', side_effect=AssertionError('No training')),
                  patch('s6e10.catboost_comparison.fit_cat', side_effect=AssertionError('No training')),
                  patch('s6e10.dual_distance_te_blend.roc_auc_score', side_effect=score)):
                # Inner validation is permitted before locking; only outer scores require the new lock.
                with patch('s6e10.dual_distance_te_blend.load_checked_xgb_te', return_value=checked_xgb):
                    result = run_dual_distance_te_blend(self.data, self.reference, self.lgb, self.xgb, output)
                    resumed = run_dual_distance_te_blend(self.data, self.reference, self.lgb, self.xgb, output)
            self.assertEqual(result['reference_nested_oof_auc'], old['reference_nested_oof_auc'])
            self.assertEqual(result['lgb_only_nested_oof_auc'], old['replacement_nested_oof_auc'])
            self.assertEqual(result['replacement_nested_oof_auc'], roc_auc_score(y, expected))
            self.assertEqual(result['folds'], resumed['folds'])
            for fold, block in enumerate(result['folds']):
                self.assertEqual(block['xgb_weight'], read(self.reference / 'base' / f'lock_{fold}.json')['xgb_weight'])
                self.assertEqual(block['cat_weight'], read(self.reference / f'lock_{fold}.json')['cat_weight'])
                self.assertAlmostEqual(sum(block['family_weights'].values()), 1.)
            self.assertTrue(all(result[k] is False for k in ('training_performed', 'weight_search_performed',
                'selection_performed', 'sealed_evaluated', 'submission_written', 'row_level_output_written')))
            self.assertEqual({p.name for p in output.iterdir()}, {'manifest.json', 'lock.json', 'summary.json'})
        self.assertEqual(before, {str(p): fingerprint(p) for folder in (self.reference, self.lgb, self.xgb)
                                 for p in folder.rglob('*') if p.is_file()})

    def test_xgb_data_sources_runtime_reference_and_prediction_tampering_stop(self):
        rows, y, fold_id, pred, _, _, identity = self.checked
        for kind in ('source', 'data', 'protocol', 'runtime', 'reference', 'split',
                     'inner', 'aggregate', 'raw_inner', 'raw_outer', 'decision', 'dtype'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp) / 'xgb'
                shutil.copytree(self.xgb, run)
                manifest = read(run / 'manifest.json')
                if kind in ('source', 'data', 'protocol', 'runtime', 'reference', 'split'):
                    if kind == 'source': manifest['source_sha256'] = 'wrong'
                    elif kind == 'data': manifest['input_sha256']['train'] = 'wrong'
                    elif kind == 'protocol': manifest['protocol']['inner_seed'] += 1
                    elif kind == 'runtime': manifest['versions']['xgboost'] = 'wrong'
                    elif kind == 'reference': manifest['raw_reference_artifact_sha256'] = {'unexpected': 'wrong'}
                    else: manifest['split_sha256'] = 'wrong'
                    write(run / 'manifest.json', manifest)
                elif kind == 'inner':
                    (run / 'inner_0.npz').write_bytes(b'corrupt')
                elif kind == 'decision':
                    lock = read(run / 'lock_0.json')
                    lock['selected_rounds'] += 1
                    write(run / 'lock_0.json', lock)
                    meta = read(run / 'fold_0.json')
                    meta.update(lock, lock_sha256=fingerprint(run / 'lock_0.json'))
                    write(run / 'fold_0.json', meta)
                else:
                    filename = 'predictions.npz' if kind == 'aggregate' else (
                               'inner_0.npz' if kind == 'raw_inner' else 'fold_0.npz')
                    path = run / filename
                    with np.load(path) as a: values = {k: a[k].copy() for k in a.files}
                    if kind == 'aggregate': values['selected_oof'][0] += 1e-6
                    elif kind == 'raw_inner': values['raw'][0] += 1e-6
                    elif kind == 'raw_outer': values['raw_pred'][0] += 1e-6
                    else: values['selected_pred'] = values['selected_pred'].astype(np.float64)
                    np.savez(path, **values)
                    if kind == 'raw_inner':
                        lock = read(run / 'lock_0.json')
                        lock['inner_prediction_sha256'] = fingerprint(path)
                        write(run / 'lock_0.json', lock)
                        meta = read(run / 'fold_0.json')
                        meta.update(lock, lock_sha256=fingerprint(run / 'lock_0.json'))
                        write(run / 'fold_0.json', meta)
                    elif kind != 'aggregate':
                        meta = read(run / 'fold_0.json')
                        meta['prediction_sha256'] = fingerprint(path)
                        write(run / 'fold_0.json', meta)
                with self.assertRaises(ValueError):
                    load_checked_xgb_te(run, self.reference, rows, y, fold_id, pred, identity)

    def test_output_separate_and_manifest_rejects_changed_artifacts(self):
        for output in (self.reference, self.lgb / 'report', self.xgb, self.data, self.root):
            with self.assertRaisesRegex(ValueError, 'separate from source'):
                run_dual_distance_te_blend(self.data, self.reference, self.lgb, self.xgb, output)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output, run = Path(tmp) / 'out', Path(tmp) / 'xgb'
            shutil.copytree(self.xgb, run)
            run_dual_distance_te_blend(self.data, self.reference, self.lgb, run, output)
            document = read(run / 'summary.json')
            document['extra'] = 'artifact changed'
            write(run / 'summary.json', document)
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_dual_distance_te_blend(self.data, self.reference, self.lgb, run, output)

    def test_standalone_notebook_no_training_imports_or_row_outputs(self):
        saved_modules = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
        saved_path, original_import = sys.path[:], builtins.__import__
        def without_training(name, *args, **kwargs):
            if name.split('.')[0] in ('lightgbm', 'xgboost', 'catboost'):
                raise AssertionError(f'No training-library import allowed: {name}')
            return original_import(name, *args, **kwargs)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                with patch('builtins.__import__', side_effect=without_training):
                    for c in build_dual_distance_te_blend()['cells']:
                        if c['cell_type'] != 'code': continue
                        code = ''.join(c['source'])
                        if c['id'] == 'source':
                            # Redirect package installation, preserving every hashed producer byte.
                            code = '\n'.join(line.replace('/kaggle/working', root.as_posix())
                                if line.startswith(('PACKAGE = ', "if '/kaggle/working'")) else line
                                for line in code.splitlines())
                        else:
                            code = code.replace('/kaggle/working', root.as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=self.data, REFERENCE_RUN=self.reference,
                                             LGB_TE_RUN=self.lgb, XGB_TE_RUN=self.xgb)
                self.assertEqual(namespace['summary']['status'], 'complete')
                for name in ('models', 'train', 'nested', 'diversity', 'catboost_comparison',
                             'xgb_distance_te_comparison', 'distance_te_comparison', 'feature_comparison'):
                    self.assertNotIn(f's6e10.{name}', sys.modules)
                self.assertFalse(list(root.rglob('*.csv')))
                self.assertFalse(list(root.rglob('*.npz')))
                self.assertEqual(namespace['DATA'], self.data)
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'): del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
