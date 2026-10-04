import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from build_notebooks import build_distance_te_blend
from s6e10.audit import fingerprint
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.diagnostics import load_checked_oof
from s6e10.distance_te_blend import (find_blend_inputs, find_te_run, load_checked_te,
                                     replace_lgb, run_distance_te_blend, te_producer_source)
from s6e10.distance_te_comparison import run_distance_te, source_fingerprint
from s6e10.models import BaselineConfig
from test_diversity_finalize import write_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


class DistanceTEBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, _, _, _ = write_fixture(cls.root)
        cls.reference, cls.te = cls.root / 'reference', cls.root / 'te'
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data, cls.reference, CONFIG)
            run_distance_te(cls.data, cls.te, CONFIG)
        cls.checked = load_checked_oof(cls.data, cls.reference)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_source_identity_and_complete_unique_discovery(self):
        self.assertEqual(te_producer_source(), source_fingerprint())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(find_blend_inputs(roots=[self.root]), (self.reference, self.te))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, 'Do not rerun training'):
                find_te_run([root])
            shutil.copytree(self.te, root / 'a')
            shutil.copytree(self.te, root / 'b')
            with self.assertRaisesRegex(ValueError, 'Multiple complete'):
                find_te_run([root])
            summary = read(root / 'b' / 'summary.json')
            summary['status'] = 'partial'
            write(root / 'b' / 'summary.json', summary)
            self.assertEqual(find_te_run([root]), root / 'a')
            with self.assertRaisesRegex(ValueError, 'Complete stage14'):
                find_te_run(override=root / 'b')
            (root / 'a' / 'inner_0.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete stage14'):
                find_te_run(override=root / 'a')

    def test_replacement_preserves_original_xgb_dtype_near_ties(self):
        xgb = np.array([.11, .21, .31, .39], dtype=np.float32)
        lgb = 1.2 - 3*xgb.astype(np.float64)
        cat = np.full(4, .5)
        result = replace_lgb(lgb, xgb.astype(np.float64), cat, xgb.dtype, .75, .25)
        expected = .75*(.25*lgb + .75*xgb) + .25*cat
        np.testing.assert_array_equal(result, expected)
        promoted = .75*(.25*lgb + .75*xgb.astype(np.float64)) + .25*cat
        self.assertFalse(np.array_equal(result, promoted))

    def test_checked_identity_frozen_weights_no_training_or_row_output(self):
        before = {str(p): fingerprint(p) for folder in (self.reference, self.te)
                  for p in folder.rglob('*') if p.is_file()}
        rows, y, fold_id, pred, *_ = self.checked
        selected, locks, _, _ = load_checked_te(self.te, self.reference, rows, y, fold_id, pred)
        replacement = np.empty(len(y))
        for fold in range(CONFIG.n_splits):
            wx = read(self.reference / 'base' / f'lock_{fold}.json')['xgb_weight']
            wc = read(self.reference / f'lock_{fold}.json')['cat_weight']
            mask = fold_id == fold
            with np.load(self.reference / 'base' / f'inner_{fold}.npz') as a:
                xgb = pred[mask, 1].astype(a['xgb_pred'].dtype)
            replacement[mask] = (1-wc)*((1-wx)*selected[mask] + wx*xgb) + wc*pred[mask, 3]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / 'output'
            def score(labels, predictions):
                if len(labels) == int((fold_id == 0).sum()):
                    self.assertTrue((output / 'lock.json').is_file())
                return roc_auc_score(labels, predictions)
            with (patch('s6e10.distance_te_comparison.fit_baseline', side_effect=AssertionError('No training')),
                  patch('s6e10.diversity.fit_xgb', side_effect=AssertionError('No training')),
                  patch('s6e10.catboost_comparison.fit_cat', side_effect=AssertionError('No training')),
                  patch('s6e10.distance_te_blend.roc_auc_score', side_effect=score)):
                result = run_distance_te_blend(self.data, self.reference, self.te, output)
                resumed = run_distance_te_blend(self.data, self.reference, self.te, output)
            self.assertEqual(result['replacement_nested_oof_auc'], roc_auc_score(y, replacement))
            self.assertEqual(result['reference_nested_oof_auc'], roc_auc_score(y, pred[:, 4]))
            self.assertEqual(result['folds'], resumed['folds'])
            for fold, block in enumerate(result['folds']):
                self.assertEqual(block['xgb_weight'], read(self.reference / 'base' / f'lock_{fold}.json')['xgb_weight'])
                self.assertEqual(block['cat_weight'], read(self.reference / f'lock_{fold}.json')['cat_weight'])
                self.assertAlmostEqual(sum(block['family_weights'].values()), 1.)
                self.assertEqual(block['lgb_variant'], locks[fold]['selected_variant'])
            self.assertTrue(all(not result[k] for k in ('training_performed', 'weight_search_performed',
                               'selection_performed', 'sealed_evaluated', 'submission_written', 'row_level_output_written')))
            self.assertEqual({p.name for p in output.iterdir()}, {'manifest.json', 'lock.json', 'summary.json'})
        self.assertEqual(before, {str(p): fingerprint(p) for folder in (self.reference, self.te)
                                 for p in folder.rglob('*') if p.is_file()})

    def test_tampered_source_protocol_versions_inner_and_aggregate_fail(self):
        rows, y, fold_id, pred, *_ = self.checked
        for kind in ('source', 'protocol', 'versions', 'inner', 'aggregate', 'raw_outer', 'raw_inner'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp) / 'te'
                shutil.copytree(self.te, run)
                manifest = read(run / 'manifest.json')
                if kind in ('source', 'protocol', 'versions'):
                    if kind == 'source':
                        manifest['source_sha256'] = 'different'
                    elif kind == 'protocol':
                        manifest['protocol']['inner_seed'] += 1
                    else:
                        manifest['versions']['numpy'] = 'different'
                    write(run / 'manifest.json', manifest)
                elif kind == 'inner':
                    (run / 'inner_0.npz').write_bytes(b'corrupt')
                elif kind == 'aggregate':
                    path = run / 'predictions.npz'
                    with np.load(path) as a:
                        values = {k: a[k].copy() for k in a.files}
                    values['selected_oof'][0] = 1 - values['selected_oof'][0]
                    np.savez(path, **values)
                elif kind == 'raw_outer':
                    path = run / 'fold_0.npz'
                    with np.load(path) as a:
                        values = {k: a[k].copy() for k in a.files}
                    values['raw_pred'][0] += 1e-6
                    np.savez(path, **values)
                    meta = read(run / 'fold_0.json')
                    meta['prediction_sha256'] = fingerprint(path)
                    write(run / 'fold_0.json', meta)
                else:
                    path = run / 'inner_0.npz'
                    with np.load(path) as a:
                        values = {k: a[k].copy() for k in a.files}
                    values['raw'][0] += 1e-8
                    np.savez(path, **values)
                    lock = read(run / 'lock_0.json')
                    lock['inner_prediction_sha256'] = fingerprint(path)
                    write(run / 'lock_0.json', lock)
                    meta = read(run / 'fold_0.json')
                    meta.update(lock, lock_sha256=fingerprint(run / 'lock_0.json'))
                    write(run / 'fold_0.json', meta)
                with self.assertRaises(ValueError):
                    load_checked_te(run, self.reference, rows, y, fold_id, pred)

    def test_output_does_not_overlap_sources_and_changed_data_rejected(self):
        for output in (self.reference, self.reference / 'report', self.te, self.data, self.root):
            with self.assertRaisesRegex(ValueError, 'separate from source'):
                run_distance_te_blend(self.data, self.reference, self.te, output)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'data'
            shutil.copytree(self.data, data)
            with (data / 'train.csv').open('a') as stream:
                stream.write('\n')
            with self.assertRaises(ValueError):
                run_distance_te_blend(data, self.reference, self.te, Path(tmp) / 'output')

    def test_standalone_notebook_executes_without_training_imports(self):
        saved_modules = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
        saved_path = sys.path[:]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                for c in build_distance_te_blend()['cells']:
                    if c['cell_type'] != 'code':
                        continue
                    code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code, c['id'], 'exec'), namespace)
                    if c['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=self.data, REFERENCE_RUN=self.reference, TE_RUN=self.te)
                self.assertEqual(namespace['summary']['status'], 'complete')
                for name in ('models', 'train', 'nested', 'diversity', 'catboost_comparison',
                             'distance_te_comparison', 'distance_te_features', 'feature_comparison'):
                    self.assertNotIn(f's6e10.{name}', sys.modules)
                self.assertFalse(list(root.rglob('*.csv')))
                self.assertFalse(list(root.rglob('*.npz')))
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
