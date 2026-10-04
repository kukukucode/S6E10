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

from build_notebooks import build_xgb_distance_te

from s6e10.audit import FEATURES, fingerprint
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.distance_te_features import distance_te_features
from s6e10.diversity import fit_xgb, run_diversity, xgb_input, xgb_predict
from s6e10.models import BaselineConfig
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from s6e10.xgb_distance_te_comparison import run_xgb_distance_te
from test_diversity_finalize import write_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)


class XGBDistanceTETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, cls.train, _, _ = write_fixture(cls.root)
        cls.reference = cls.root / 'reference'
        with contextlib.redirect_stdout(io.StringIO()):
            run_diversity(cls.data, cls.reference, CONFIG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_numeric_te_native_categories_and_prediction_polarity(self):
        fit, valid = self.train.iloc[:450], self.train.iloc[450:]
        xf, xv, _ = distance_te_features(fit, valid, valid.iloc[:0],
                                         'distance_target_encoding', fit['satisfaction'].astype(int), 42)
        matrix, kinds = xgb_input(xf)
        self.assertEqual(matrix.shape[1], len(FEATURES) + 1)
        self.assertEqual(kinds[-1], 'q')
        self.assertIn('c', kinds)
        model = fit_xgb(xf, fit['satisfaction'].astype(int), CONFIG, rounds=10)
        pred = xgb_predict(model, xv)
        self.assertEqual(pred.dtype, np.float32)
        self.assertTrue(np.isfinite(pred).all())
        self.assertGreater(pred[valid['satisfaction']].mean(), pred[~valid['satisfaction']].mean())

    def test_fit_labels_exclude_validation_sealed_and_lock_precedes_fixed_outer_fit(self):
        protocol = SelectionProtocol()
        development, sealed = sealed_split(self.train['satisfaction'].astype(int), protocol)
        dev_y = self.train['satisfaction'].iloc[development].astype(int).reset_index(drop=True)
        splits, _ = make_splits(dev_y, CONFIG.n_splits, protocol.outer_seed)
        inner_fit, inner_valid = inner_split(splits[0][0], dev_y, 0, protocol)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / 'output'
            def checked_fit(xf, yf, config, xv=None, yv=None, rounds=None):
                is_inner = rounds is None
                expected_fit, expected_valid = (inner_fit, inner_valid) if is_inner else splits[0]
                np.testing.assert_array_equal(xf.index, expected_fit)
                np.testing.assert_array_equal(yf, dev_y.iloc[expected_fit])
                if is_inner:
                    np.testing.assert_array_equal(xv.index, expected_valid)
                    np.testing.assert_array_equal(yv, dev_y.iloc[expected_valid])
                else:
                    self.assertIsNone(xv)
                    self.assertIsNone(yv)
                    lock = json.loads((output / 'lock_0.json').read_text())
                    self.assertEqual(rounds, lock['inner'][lock['selected_variant']]['best_iteration'])
                    self.assertFalse(lock['outer_labels_used'])
                return fit_xgb(xf, yf, config, xv, yv, rounds)
            with (patch('s6e10.xgb_distance_te_comparison.fit_xgb', side_effect=checked_fit),
                  patch('s6e10.xgb_distance_te_comparison.select_variant',
                        side_effect=lambda info, names, protocol: (names[1], info[names[1]]['best_iteration']))):
                pilot = run_xgb_distance_te(self.data, output, CONFIG, folds=[0], prior_run=self.reference)
            self.assertEqual(pilot['status'], 'partial')
            self.assertTrue(pilot['raw_reference_reused'])
            self.assertFalse(pilot['sealed_evaluated'])
            self.assertFalse(list(output.rglob('*.csv')))
            with np.load(output / 'predictions.npz') as a:
                self.assertFalse(np.intersect1d(a['ids'], self.train.iloc[sealed]['id']).size)
            with np.load(output / 'inner_0.npz') as a:
                self.assertEqual(a['raw'].dtype, np.float32)
                self.assertEqual(a['distance_target_encoding'].dtype, np.float32)

    def test_raw_reference_skips_all_raw_fits_and_matches_fresh_control(self):
        before = {p.name: fingerprint(p) for p in self.reference.iterdir() if p.is_file()}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output, fresh = Path(tmp) / 'cached', Path(tmp) / 'fresh'
            def only_te(xf, *args, **kwargs):
                self.assertEqual(len(xf.columns), len(FEATURES) + 1)
                return fit_xgb(xf, *args, **kwargs)
            with patch('s6e10.xgb_distance_te_comparison.fit_xgb', side_effect=only_te):
                cached = run_xgb_distance_te(self.data, output, CONFIG, prior_run=self.reference)
            uncached = run_xgb_distance_te(self.data, fresh, CONFIG)
            self.assertTrue(cached['raw_reference_reused'])
            self.assertFalse(uncached['raw_reference_reused'])
            with np.load(output / 'predictions.npz') as a, np.load(fresh / 'predictions.npz') as b:
                for key in ('ids', 'y', 'fold_id', 'raw_oof', 'selected_oof'):
                    np.testing.assert_array_equal(a[key], b[key])
            for fold in range(CONFIG.n_splits):
                with np.load(output / f'inner_{fold}.npz') as a, np.load(fresh / f'inner_{fold}.npz') as b:
                    np.testing.assert_array_equal(a['raw'], b['raw'])
            with patch('s6e10.xgb_distance_te_comparison.fit_xgb', side_effect=AssertionError('No refitting')):
                resumed = run_xgb_distance_te(self.data, output, CONFIG, prior_run=self.reference)
                self.assertEqual(cached['folds'], resumed['folds'])
                with self.assertRaisesRegex(ValueError, 'reference config/runtime'):
                    run_xgb_distance_te(self.data, output, replace(CONFIG, seed=43), prior_run=self.reference)
                with patch('s6e10.xgb_distance_te_comparison.source_fingerprint', return_value='changed'):
                    with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                        run_xgb_distance_te(self.data, output, CONFIG, prior_run=self.reference)
                (output / 'inner_0.npz').write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'inner predictions'):
                    run_xgb_distance_te(self.data, output, CONFIG, prior_run=self.reference)
        self.assertEqual(before, {p.name: fingerprint(p) for p in self.reference.iterdir() if p.is_file()})

    def test_explicit_corrupt_or_partial_reference_stops_without_training(self):
        for kind in ('inner', 'partial', 'runtime', 'rounds'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                run, output = Path(tmp) / 'reference', Path(tmp) / 'output'
                shutil.copytree(self.reference, run)
                if kind == 'inner':
                    (run / 'inner_0.npz').write_bytes(b'corrupt')
                elif kind == 'rounds':
                    path = run / 'lock_0.json'
                    lock = json.loads(path.read_text())
                    lock['xgb_evaluated_rounds'] = CONFIG.max_rounds
                    path.write_text(json.dumps(lock), encoding='utf-8')
                    meta_path = run / 'fold_0.json'
                    meta = json.loads(meta_path.read_text())
                    meta.update(lock, lock_sha256=fingerprint(path))
                    meta_path.write_text(json.dumps(meta), encoding='utf-8')
                else:
                    path = run / ('summary.json' if kind == 'partial' else 'manifest.json')
                    document = json.loads(path.read_text())
                    if kind == 'partial':
                        document['status'] = 'partial'
                    else:
                        document['versions']['xgboost'] = 'different'
                    path.write_text(json.dumps(document), encoding='utf-8')
                with patch('s6e10.xgb_distance_te_comparison.fit_xgb', side_effect=AssertionError('Must not train')):
                    with self.assertRaises(ValueError):
                        run_xgb_distance_te(self.data, output, CONFIG, prior_run=run)
                self.assertFalse(output.exists())

    def test_complete_catboost_output_uses_its_nested_base_without_raw_refits(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            prior, output = Path(tmp) / 'cat_reference', Path(tmp) / 'output'
            run_cat_comparison(self.data, prior, CONFIG)
            def only_te(xf, *args, **kwargs):
                self.assertEqual(len(xf.columns), len(FEATURES) + 1)
                return fit_xgb(xf, *args, **kwargs)
            with patch('s6e10.xgb_distance_te_comparison.fit_xgb', side_effect=only_te):
                result = run_xgb_distance_te(self.data, output, CONFIG, folds=[0], prior_run=prior)
            self.assertTrue(result['raw_reference_reused'])
            with np.load(output / 'fold_0.npz') as a, np.load(prior / 'base' / 'fold_0.npz') as b:
                np.testing.assert_array_equal(a['raw_pred'], b['predictions'][:, 1])

    def test_round_cap_stops_before_outer_fit_and_no_source_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / 'output'
            def inner_only(xf, yf, config, xv=None, yv=None, rounds=None):
                self.assertIsNone(rounds)
                return fit_xgb(xf, yf, config, xv, yv, rounds)
            with patch('s6e10.xgb_distance_te_comparison.fit_xgb', side_effect=inner_only):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_xgb_distance_te(self.data, output, replace(CONFIG, max_rounds=1), folds=[0])
            self.assertFalse((output / 'lock_0.json').exists())
            self.assertFalse((output / 'fold_0.npz').exists())
            for source in (self.data, self.data / 'report', self.reference, self.reference / 'report'):
                with self.assertRaisesRegex(ValueError, 'separate from'):
                    run_xgb_distance_te(self.data, source, CONFIG, prior_run=self.reference)

    def test_standalone_notebook_checks_and_reuses_explicit_prior_output(self):
        saved = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
        saved_path = sys.path[:]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                for cell in build_xgb_distance_te()['cells']:
                    if cell['cell_type'] != 'code':
                        continue
                    code = ''.join(cell['source']).replace('/kaggle/working', root.as_posix())
                    if cell['id'] == 'xgb_distance_te':
                        code = code.replace('config = BaselineConfig(', 'config = BaselineConfig(n_splits=2, log_period=0, ')
                    exec(compile(code, cell['id'], 'exec'), namespace)
                    if cell['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=self.data, REFERENCE_RUN=self.reference,
                                         THREADS=1, MAX_ROUNDS=60, EARLY_STOPPING=3)
                        namespace['EXPECTED_INPUT_SHA256'] = {
                            name: fingerprint(self.data / f'{name}.csv')
                            for name in ('train', 'test', 'sample_submission')}
                self.assertTrue(namespace['summary']['raw_reference_reused'])
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertFalse((root / 'submission.csv').exists())
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved)
                sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
