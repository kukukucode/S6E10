import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from build_notebooks import build_cat_distance_te
from s6e10.audit import FEATURES, fingerprint
from s6e10.catboost_comparison import cat_pool, fit_cat, run_cat_comparison
from s6e10.cat_distance_te_comparison import find_raw_reference, run_cat_distance_te
from s6e10.distance_te_features import TE_COLUMN, distance_te_features
from s6e10.models import BaselineConfig
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
MODULE = 's6e10.cat_distance_te_comparison'


def force_te(info, names, protocol):
    return names[1], info[names[1]]['best_iteration']


class CatDistanceTETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, cls.train, _, _ = write_fixture(cls.root)
        cls.reference = cls.root / 'reference'
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data, cls.reference, CONFIG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_te_is_numeric_preserves_native_categorical_and_class_polarity(self):
        fit, valid = self.train.iloc[:450], self.train.iloc[450:]
        xf, xv, _ = distance_te_features(fit, valid, valid.iloc[:0],
                                        'distance_target_encoding', fit['satisfaction'].astype(int), 42)
        self.assertEqual(xf[TE_COLUMN].dtype, np.float32)
        pool = cat_pool(xf, fit['satisfaction'].astype(int))
        self.assertEqual(pool.num_col(), len(FEATURES)+1)
        self.assertNotIn(len(FEATURES), pool.get_cat_feature_indices())
        self.assertTrue(pool.get_cat_feature_indices())
        model = fit_cat(xf, fit['satisfaction'].astype(int), CONFIG, rounds=10)
        from s6e10.catboost_comparison import cat_predict
        p = cat_predict(model, xv)
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(p.dtype, np.float64)
        self.assertGreater(p[valid['satisfaction']].mean(), p[~valid['satisfaction']].mean())

    def test_discovery_is_optional_complete_cat_only_and_ambiguity_explicit_invalid_stop(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            self.assertIsNone(find_raw_reference(roots=(root,)))
            one = root/'one'
            shutil.copytree(self.reference, one)
            self.assertEqual(find_raw_reference(roots=(root,)), one.resolve())
            self.assertEqual(find_raw_reference(override=one), one)
            shutil.copytree(self.reference, root/'two')
            with self.assertRaisesRegex(ValueError, 'Multiple'):
                find_raw_reference(roots=(root,))
            for invalid in (root/'missing', one/'base'):
                with self.assertRaisesRegex(ValueError, 'complete stage07/13'):
                    find_raw_reference(override=invalid)
            summary = json.loads((one/'summary.json').read_text())
            summary['status'] = 'partial'
            (one/'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'complete stage07/13'):
                find_raw_reference(override=one)

    def test_reuses_only_outer_raw_matches_fresh_control_and_exact_resume(self):
        before = {str(p.relative_to(self.reference)): fingerprint(p)
                  for p in self.reference.rglob('*') if p.is_file()}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            output, fresh = root/'cached', root/'fresh'
            calls = []
            def fitting(xf, *args, **kwargs):
                calls.append((TE_COLUMN in xf, kwargs.get('rounds')))
                if kwargs.get('rounds') is not None:
                    self.assertIn(TE_COLUMN, xf)  # raw outer must come from cache
                return fit_cat(xf, *args, **kwargs)
            with (patch(MODULE+'.select_variant', side_effect=force_te),
                  patch('s6e10.diversity.fit_xgb', side_effect=AssertionError('No XGB fitting')),
                  patch('s6e10.models.fit_baseline', side_effect=AssertionError('No LGB fitting'))):
                with patch(MODULE+'.fit_cat', side_effect=fitting):
                    cached = run_cat_distance_te(self.data, output, CONFIG, prior_run=self.reference)
                self.assertEqual(len(calls), CONFIG.n_splits*3)
                self.assertEqual(sum(not te for te, _ in calls), CONFIG.n_splits)
                uncached = run_cat_distance_te(self.data, fresh, CONFIG)
                with np.load(output/'predictions.npz') as a, np.load(fresh/'predictions.npz') as b:
                    for key in a.files:
                        np.testing.assert_array_equal(a[key], b[key])
                with patch(MODULE+'.fit_cat', side_effect=AssertionError('No refitting')):
                    resumed = run_cat_distance_te(self.data, output, CONFIG, prior_run=self.reference)
                self.assertEqual(cached['folds'], resumed['folds'])
                self.assertTrue(cached['raw_outer_reference_reused'])
                self.assertFalse(cached['raw_inner_reference_reused'])
                self.assertFalse(uncached['raw_outer_reference_reused'])
                self.assertFalse(list(root.rglob('*.csv')))
                self.assertFalse(cached['sealed_evaluated'])
        self.assertEqual(before, {str(p.relative_to(self.reference)): fingerprint(p)
                                  for p in self.reference.rglob('*') if p.is_file()})

    def test_label_boundaries_inner_predictions_saved_and_lock_precedes_fixed_outer(self):
        protocol = SelectionProtocol()
        development, sealed = sealed_split(self.train['satisfaction'].astype(int), protocol)
        y = self.train['satisfaction'].iloc[development].astype(int).reset_index(drop=True)
        splits, _ = make_splits(y, CONFIG.n_splits, protocol.outer_seed)
        fit, valid = inner_split(splits[0][0], y, 0, protocol)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'run'
            def checked_fit(xf, yf, config, xv=None, yv=None, rounds=None):
                expected_fit = fit if rounds is None else splits[0][0]
                np.testing.assert_array_equal(xf.index, expected_fit)
                np.testing.assert_array_equal(yf, y.iloc[expected_fit])
                if rounds is None:
                    np.testing.assert_array_equal(xv.index, valid)
                    np.testing.assert_array_equal(yv, y.iloc[valid])
                else:
                    self.assertIsNone(xv)
                    self.assertIsNone(yv)
                    lock = json.loads((output/'lock_0.json').read_text())
                    self.assertEqual(rounds, lock['selected_rounds'])
                    self.assertFalse(lock['outer_labels_used'])
                    self.assertFalse(lock['sealed_labels_used'])
                return fit_cat(xf, yf, config, xv, yv, rounds)
            with (patch(MODULE+'.fit_cat', side_effect=checked_fit),
                  patch(MODULE+'.select_variant', side_effect=force_te)):
                pilot = run_cat_distance_te(self.data, output, CONFIG, folds=[0], prior_run=self.reference)
            self.assertEqual(pilot['status'], 'partial')
            self.assertIsNone(pilot['pooled_delta'])
            with np.load(output/'predictions.npz') as a:
                self.assertFalse(np.intersect1d(a['ids'], self.train.iloc[sealed]['id']).size)
            with np.load(output/'inner_0.npz') as a:
                self.assertEqual(set(a.files), {'fit_indices', 'valid_indices', 'raw', 'distance_target_encoding'})
                np.testing.assert_array_equal(a['fit_indices'], fit)
                np.testing.assert_array_equal(a['valid_indices'], valid)

    def test_reference_corruption_runtime_rounds_cap_and_overlap_stop(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            ref = root/'reference'
            shutil.copytree(self.reference, ref)
            with patch(MODULE+'.fit_cat', side_effect=AssertionError('No fitting')):
                with self.assertRaisesRegex(ValueError, 'identity differs'):
                    run_cat_distance_te(self.data, root/'changed', replace(CONFIG, seed=43), prior_run=ref)
                with self.assertRaisesRegex(ValueError, 'separate'):
                    run_cat_distance_te(self.data, ref/'overwrite', CONFIG, prior_run=ref)
                (ref/'fold_0.npz').write_bytes(b'corrupt')
                with self.assertRaises(ValueError):
                    run_cat_distance_te(self.data, root/'corrupt', CONFIG, prior_run=ref)
            calls = []
            def changed_rounds(*args, **kwargs):
                calls.append(TE_COLUMN in args[0])
                model = fit_cat(*args, **kwargs)
                original = model.get_best_iteration()
                model.get_best_iteration = lambda: original+1
                return model
            with patch(MODULE+'.fit_cat', side_effect=changed_rounds):
                with self.assertRaisesRegex(ValueError, 'Refitted raw'):
                    run_cat_distance_te(self.data, root/'control', CONFIG, prior_run=self.reference)
            self.assertEqual(calls, [False])
            def cap(*args, **kwargs):
                self.assertIsNone(kwargs.get('rounds'))
                model = fit_cat(*args, **kwargs)
                model.get_evals_result = lambda: {'validation': {'AUC': [0.5]*CONFIG.max_rounds}}
                return model
            with patch(MODULE+'.fit_cat', side_effect=cap):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_cat_distance_te(self.data, root/'cap', CONFIG)
            self.assertFalse((root/'cap'/'fold_0.npz').exists())

    def test_inner_hash_selection_data_source_and_config_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'run'
            run_cat_distance_te(self.data, output, CONFIG)
            with patch(MODULE+'.fit_cat', side_effect=AssertionError('No refitting')):
                with patch(MODULE+'.source_fingerprint', return_value='changed'):
                    with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                        run_cat_distance_te(self.data, output, CONFIG)
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    run_cat_distance_te(self.data, output, CONFIG, SelectionProtocol(min_inner_gain=.1))
                lock_path = output/'lock_0.json'
                saved = lock_path.read_bytes()
                lock = json.loads(saved)
                lock['selected_rounds'] += 1
                lock_path.write_text(json.dumps(lock))
                with self.assertRaisesRegex(ValueError, 'lock changed'):
                    run_cat_distance_te(self.data, output, CONFIG)
                # A repaired checksum still cannot change the frozen decision.
                meta_path = output/'fold_0.json'
                meta = json.loads(meta_path.read_text())
                meta.update(lock, lock_sha256=fingerprint(lock_path))
                meta_path.write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, 'frozen inner rule'):
                    run_cat_distance_te(self.data, output, CONFIG)
                lock_path.write_bytes(saved)
                meta.update(json.loads(saved), lock_sha256=fingerprint(lock_path))
                meta_path.write_text(json.dumps(meta))
                (output/'inner_0.npz').write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'inner predictions'):
                    run_cat_distance_te(self.data, output, CONFIG)

    def test_notebook_clean_competition_only_pilot_no_submission(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            notebook = build_cat_distance_te()
            saved = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                for key in saved:
                    del sys.modules[key]
                for cell in notebook['cells']:
                    if cell['cell_type'] != 'code':
                        continue
                    code = ''.join(cell['source']).replace('/kaggle/working', root.as_posix())
                    # Discovery should search this isolated session, not a host's Kaggle folder.
                    if cell['id'] == 'cat_distance_te':
                        code = code.replace('find_raw_reference(override=REFERENCE_RUN)',
                            f'find_raw_reference(roots=({str(root)!r},), override=REFERENCE_RUN)')
                    exec(compile(code, cell['id'], 'exec'), namespace)
                    if cell['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=data, EXPECTED_INPUT_SHA256=hashes, THREADS=1,
                                         MAX_ROUNDS=60, EARLY_STOPPING=3)
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertFalse(namespace['summary']['raw_outer_reference_reused'])
                self.assertFalse(list(root.glob('submission*.csv')))
                self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'none')
                self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved)
                sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
