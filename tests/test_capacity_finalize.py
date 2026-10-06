import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd

from build_notebooks import build_capacity_finalize
from s6e10 import capacity_finalize as stage
from s6e10.artifacts import write_json
from s6e10.catboost_comparison import fit_cat
from s6e10.diversity import choose_weight, fit_xgb
from s6e10.frequency_finalize import run_frequency_finalize
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture


MODULE = 's6e10.capacity_finalize'


def force_capacity(base, predictions, pred, metric, yvalid, config, protocol):
    result = ORIGINAL_DERIVE(base, predictions, pred, metric, yvalid, config, protocol)
    result['lgb_num_leaves'] = 63
    result['variants']['lgb'] = stage.CHALLENGER
    result['rounds']['lgb'] = metric['best_iteration']
    return result


ORIGINAL_DERIVE = stage.derive_lock


def force_weight(y, a, b, threshold):
    _, scores = choose_weight(y, a, b, threshold)
    return .5, scores


class CapacityFinalizeTests(unittest.TestCase):
    def test_stage28_identity_reuses_inner_and_all_final_predictions_without_refitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            protocol = SelectionProtocol(min_inner_gain=1.)
            prior = root/'prior'
            old = run_frequency_finalize(data, prior, root/'old.csv', CONFIG, protocol, hashes)
            y = train['satisfaction'].astype(int)
            dev, sealed = sealed_split(y, protocol)
            from s6e10.split import make_splits
            _, folds = make_splits(y, CONFIG.n_splits, CONFIG.seed)
            self.assertEqual(stage.baseline_manifest(hashes, train, dev, sealed, folds, CONFIG, protocol),
                             stage.read_json(prior/'manifest.json'))
            with (patch('s6e10.frequency_finalize.lock_selection', side_effect=AssertionError('No baseline fitting')),
                  patch(MODULE+'.fit_fixed', side_effect=AssertionError('No final fitting')),
                  patch(MODULE+'.fit_xgb', side_effect=AssertionError('No XGB fitting')),
                  patch(MODULE+'.fit_cat', side_effect=AssertionError('No Cat fitting'))):
                result = stage.run_capacity_finalize(data, root/'run', root/'new.csv', CONFIG, protocol,
                                                     hashes, prior)
            self.assertTrue(result['stage28_inner_reused'])
            self.assertTrue(result['baseline_procedure_identical'])
            self.assertTrue(result['same_as_reported_stage28_csv'])
            self.assertTrue(all(m['prior_blend_reused'] for m in result['folds']))
            self.assertEqual(old['submission_sha256'], result['submission_sha256'])
            self.assertEqual((root/'old.csv').read_bytes(), (root/'new.csv').read_bytes())
            with patch(MODULE+'.lgb.LGBMClassifier', side_effect=AssertionError('No resume fitting')):
                resumed = stage.run_capacity_finalize(data, root/'run', root/'new.csv', CONFIG, protocol,
                                                      hashes, prior)
            self.assertEqual(result['submission_sha256'], resumed['submission_sha256'])

    def test_inner_only_strict_threshold_and_frozen_coarse_weights(self):
        protocol = SelectionProtocol(min_inner_gain=.125)
        base = dict(variants=dict(lgb='raw', xgb='raw', cat='raw'),
                    rounds=dict(lgb=10, xgb=20, cat=30),
                    candidates={'lgb': {'raw': {'auc': .75}}})
        predictions = {f'{f}_raw': np.array([.1, .8, .2, .7]) for f in ('lgb', 'xgb', 'cat')}
        pred = np.array([.2, .6, .1, .9])
        predictions['lgb_'+stage.CHALLENGER] = pred
        metric = dict(auc=.875, best_iteration=40, evaluated_rounds=45, hit_round_cap=False)
        labels = pd.Series([0, 1, 0, 1])
        rejected = stage.derive_lock(base, predictions, pred, metric, labels, CONFIG, protocol)
        self.assertEqual(rejected['lgb_num_leaves'], 31)
        self.assertEqual(rejected['variants']['lgb'], 'raw')
        metric['auc'] = .876
        selected = stage.derive_lock(base, predictions, pred, metric, labels, CONFIG, protocol)
        self.assertEqual(selected['lgb_num_leaves'], 63)
        self.assertEqual(selected['rounds']['lgb'], 40)
        self.assertEqual(selected['variants']['lgb'], stage.CHALLENGER)
        self.assertIn(selected['xgb_weight'], stage.WEIGHTS)
        self.assertIn(selected['cat_weight'], stage.WEIGHTS)
        self.assertFalse(any(selected[k] for k in ('outer_scores_used', 'sealed_scores_used', 'leaderboard_used')))

    def test_changed_capacity_fixed_fits_exclude_validation_labels_and_checkpoint_each_family(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, test, hashes = write_fixture(root)
            y = train['satisfaction'].astype(int)
            dev, sealed = sealed_split(y, SelectionProtocol())
            inner_fit, inner_valid = inner_split(dev, y, CONFIG.n_splits, SelectionProtocol())
            original_features = stage.baseline.build_features
            original_model = lgb.LGBMClassifier
            final_lgb = []
            output = root/'run'

            def features(fit, valid, test_frame, variant, labels, seed):
                np.testing.assert_array_equal(labels, y.iloc[fit.index])
                if len(valid):
                    np.testing.assert_array_equal(fit.index, inner_fit)
                    np.testing.assert_array_equal(valid.index, inner_valid)
                    self.assertFalse(np.intersect1d(fit.index, sealed).size)
                    self.assertFalse(np.intersect1d(valid.index, sealed).size)
                else:
                    self.assertTrue((output/'finalization_state.json').is_file())
                return original_features(fit, valid, test_frame, variant, labels, seed)

            class Model(original_model):
                def fit(model, x, labels, **kwargs):
                    if model.get_params()['num_leaves'] == 63 and not kwargs:
                        lock = stage.read_json(output/'selection.json')
                        self.assertEqual(model.get_params()['n_estimators'], lock['rounds']['lgb'])
                        final_lgb.append(x.index.to_numpy())
                    return super(Model, model).fit(x, labels, **kwargs)

            def fixed_spy(real):
                def call(*args, **kwargs):
                    if kwargs.get('rounds') is not None:
                        self.assertEqual(len(args), 3)
                        self.assertEqual(set(kwargs), {'rounds'})
                        self.assertTrue((output/'finalization_state.json').is_file())
                        np.testing.assert_array_equal(args[1], y.iloc[args[0].index])
                    return real(*args, **kwargs)
                return call

            with (patch(MODULE+'.derive_lock', side_effect=force_capacity),
                  patch(MODULE+'.choose_weight', side_effect=force_weight),
                  patch('s6e10.frequency_finalize.build_features', side_effect=features),
                  patch(MODULE+'.lgb.LGBMClassifier', Model),
                  patch(MODULE+'.fit_xgb', side_effect=fixed_spy(fit_xgb)),
                  patch(MODULE+'.fit_cat', side_effect=fixed_spy(fit_cat))):
                result = stage.run_capacity_finalize(data, output, root/'submission.csv', CONFIG,
                                                     expected_hashes=hashes)
            self.assertEqual(len(final_lgb), CONFIG.n_splits)
            self.assertFalse(result['baseline_procedure_identical'])
            self.assertEqual(len(list(output.glob('final_lgb_*.npz'))), CONFIG.n_splits)
            self.assertEqual(len(list(output.glob('final_xgb_*.npz'))), CONFIG.n_splits)
            self.assertEqual(len(list(output.glob('final_cat_*.npz'))), CONFIG.n_splits)
            frame = pd.read_csv(root/'submission.csv')
            np.testing.assert_array_equal(frame['id'], test['id'])
            self.assertTrue(frame['satisfaction'].between(0, 1).all())
            self.assertEqual(list(output.glob('*.csv')), [])
            self.assertFalse(result['sealed_evaluated'])
            self.assertIsNone(result['final_oof_auc'])

    def test_interrupted_final_fit_reuses_completed_families_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            output = root/'run'
            with (patch(MODULE+'.derive_lock', side_effect=force_capacity),
                  patch(MODULE+'.choose_weight', side_effect=force_weight)):
                with patch(MODULE+'.fit_cat', side_effect=RuntimeError('Interrupted')):
                    with self.assertRaisesRegex(RuntimeError, 'Interrupted'):
                        stage.run_capacity_finalize(data, output, root/'submission.csv', CONFIG)
                self.assertTrue((output/'final_lgb_0.json').is_file())
                self.assertTrue((output/'final_xgb_0.json').is_file())
                self.assertFalse((root/'submission.csv').exists())
                binary = output/'final_xgb_0.npz'
                saved = binary.read_bytes()
                binary.write_bytes(b'corrupt')
                with patch(MODULE+'.fit_cat', side_effect=AssertionError('Stop before fitting')):
                    with self.assertRaisesRegex(ValueError, 'Family prediction cache'):
                        stage.run_capacity_finalize(data, output, root/'submission.csv', CONFIG)
                binary.write_bytes(saved)
                with patch(MODULE+'.fit_xgb', wraps=fit_xgb) as fitting:
                    result = stage.run_capacity_finalize(data, output, root/'submission.csv', CONFIG)
                self.assertEqual(fitting.call_count, CONFIG.n_splits-1)
                self.assertEqual(result['status'], 'complete')
                # Even a complete blended cache cannot hide a broken family checkpoint.
                meta_path = output/f'final_xgb_{CONFIG.n_splits-1}.json'
                original_meta = meta_path.read_bytes()
                meta = stage.read_json(meta_path)
                meta['rounds'] += 1
                write_json(meta_path, meta)
                with patch(MODULE+'.fit_cat', side_effect=AssertionError('No fitting')):
                    with self.assertRaisesRegex(ValueError, 'Family prediction cache'):
                        stage.run_capacity_finalize(data, output, root/'submission.csv', CONFIG)
                meta_path.write_bytes(original_meta)
                lock_path = output/'selection.json'
                lock = stage.read_json(lock_path)
                lock['lgb_num_leaves'] = 31
                write_json(lock_path, lock)
                with self.assertRaisesRegex(ValueError, 'frozen inner rule'):
                    stage.run_capacity_finalize(data, output, root/'submission.csv', CONFIG)

    def test_wrong_reference_runtime_data_and_overlapping_paths_stop_before_fitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            prior = root/'prior'
            run_frequency_finalize(data, prior, root/'old.csv', CONFIG)
            manifest = stage.read_json(prior/'manifest.json')
            manifest['versions']['python'] = 'different'
            write_json(prior/'manifest.json', manifest)
            with patch(MODULE+'.lgb.LGBMClassifier', side_effect=AssertionError('No fitting')):
                with self.assertRaisesRegex(ValueError, 'runtime'):
                    stage.run_capacity_finalize(data, root/'run', root/'new.csv', CONFIG, baseline_run=prior)
                with self.assertRaisesRegex(ValueError, 'compared dataset'):
                    stage.run_capacity_finalize(data, root/'other', root/'new.csv', CONFIG,
                                                expected_hashes=dict(hashes, train='wrong'))
                with self.assertRaisesRegex(ValueError, 'separate'):
                    stage.run_capacity_finalize(data, root/'run', data/'new.csv', CONFIG)
                with self.assertRaisesRegex(ValueError, 'separate'):
                    stage.run_capacity_finalize(data, prior, root/'new.csv', CONFIG, baseline_run=prior)
            self.assertFalse((root/'new.csv').exists())

    def test_round_cap_never_writes_selection_or_submission(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            prior = root/'prior'
            run_frequency_finalize(data, prior, root/'old.csv', CONFIG)
            original = lgb.LGBMClassifier

            class Capped(original):
                def fit(model, *args, **kwargs):
                    result = super(Capped, model).fit(*args, **kwargs)
                    model.evals_result_['validation']['auc'] = [0.5]*CONFIG.max_rounds
                    return result
            with patch(MODULE+'.lgb.LGBMClassifier', Capped):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    stage.run_capacity_finalize(data, root/'run', root/'new.csv', CONFIG, baseline_run=prior)
            self.assertFalse((root/'new.csv').exists())
            self.assertFalse((root/'run'/'selection.json').exists())

    def test_discovery_unique_explicit_missing_and_ambiguous_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(stage.find_baseline_run(roots=(root,)))
            self.assertEqual(stage.find_baseline_run(root/'explicit', (root,)), root/'explicit')
            for name in ('one', 'two'):
                folder = root/name
                folder.mkdir()
                write_json(folder/'manifest.json', {'experiment': 'cpu_distance_frequency_finalize_v1'})
                if name == 'one':
                    self.assertEqual(stage.find_baseline_run(roots=(root,)), folder)
            with self.assertRaisesRegex(ValueError, 'Multiple stage28'):
                stage.find_baseline_run(roots=(root,))

    def test_notebook_clean_competition_only_execution_and_one_csv(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, test, hashes = write_fixture(root)
            notebook = build_capacity_finalize()
            saved_modules = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__'}
            try:
                for key in saved_modules:
                    del sys.modules[key]
                for cell in notebook['cells']:
                    if cell['cell_type'] != 'code':
                        continue
                    code = ''.join(cell['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code, cell['id'], 'exec'), namespace)
                    if cell['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=data, THREADS=1, MAX_ROUNDS=60, EARLY_STOPPING=3,
                                         EXPECTED_INPUT_SHA256=hashes)
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertEqual(namespace['summary']['submission_rows'], len(test))
                self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'none')
                self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
                self.assertEqual([p.name for p in root.glob('submission*.csv')], ['submission.csv'])
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path
