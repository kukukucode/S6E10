import contextlib
import io
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from build_notebooks import build_seed_finalize
from s6e10 import seed_finalize as stage
from s6e10.artifacts import write_json
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture

MODULE = 's6e10.seed_finalize'


class SeedFinalizeTests(unittest.TestCase):
    def run_stage(self, root, data, **kwargs):
        return stage.run_seed_finalize(data, root/'run', root/'submission.csv', CONFIG, **kwargs)

    def test_fit_boundaries_exact_equal_average_and_training_free_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, test, hashes = write_fixture(root)
            y = train['satisfaction'].astype(int)
            protocol = SelectionProtocol()
            dev, sealed = sealed_split(y, protocol)
            inner_fit, inner_valid = inner_split(dev, y, CONFIG.n_splits, protocol)
            splits, _ = make_splits(y, CONFIG.n_splits, CONFIG.seed)
            features, outer_fit, choose = stage.frames, stage.fit_outer, stage.choose_weight
            calls, seen_weights, fixed_cat = [], [], []

            def frames(family, variant, fit, valid, query, labels, seed):
                np.testing.assert_array_equal(labels, y.iloc[fit.index])
                if len(valid):
                    np.testing.assert_array_equal(fit.index, inner_fit)
                    np.testing.assert_array_equal(valid.index, inner_valid)
                    self.assertFalse(np.intersect1d(fit.index, sealed).size)
                    self.assertFalse(np.intersect1d(valid.index, sealed).size)
                else:
                    self.assertTrue((root/'run'/'selection.json').is_file())
                    self.assertTrue((root/'run'/'finalization_state.json').is_file())
                    matches = [f for f, (indices, _) in enumerate(splits) if np.array_equal(indices, fit.index)]
                    self.assertEqual(len(matches), 1)
                    self.assertIn(seed-matches[0], stage.SEEDS if family == 'lgb' else (42,))
                calls.append((family, seed, len(valid)))
                return features(family, variant, fit, valid, query, labels, seed)

            def select(labels, lgb, cat, threshold):
                np.testing.assert_array_equal(labels, y.iloc[inner_valid])
                with np.load(root/'run'/'inner_lgb_42.npz') as a, np.load(root/'run'/'inner_lgb_2026.npz') as b, np.load(root/'run'/'inner_lgb_3407.npz') as c:
                    np.testing.assert_array_equal(lgb, np.column_stack([x['pred'] for x in (a, b, c)]).mean(axis=1))
                seen_weights.append(lgb.copy())
                return .25, choose(labels, lgb, cat, threshold)[1]

            def outer(xf, labels, config, rounds, variant):
                lock = stage.read_json(root/'run'/'selection.json')
                self.assertEqual(rounds, lock['rounds']['lgb'][str(config.seed)])
                real = outer_fit(xf, labels, config, rounds, variant)
                self.assertEqual(real.evals_result_, {})
                p = np.linspace(.1, .6, len(test)) + stage.SEEDS.index(config.seed)*.1
                return SimpleNamespace(predict_proba=lambda x: np.column_stack([1-p, p]))

            cat_fit = stage.fit_cat
            def cat(*args, **kwargs):
                if 'rounds' in kwargs:
                    self.assertEqual(len(args), 3)
                    fixed_cat.append(kwargs['rounds'])
                    model = cat_fit(*args, **kwargs)
                    self.assertNotIn('validation', model.get_evals_result())
                    return model
                return cat_fit(*args, **kwargs)

            with (patch(MODULE+'.frames', side_effect=frames), patch(MODULE+'.choose_weight', side_effect=select),
                  patch(MODULE+'.fit_outer', side_effect=outer), patch(MODULE+'.fit_cat', side_effect=cat)):
                summary = self.run_stage(root, data, expected_hashes=hashes)
                with (patch(MODULE+'.fit_inner', side_effect=AssertionError('No inner fit')),
                      patch(MODULE+'.fit_outer', side_effect=AssertionError('No final fit')),
                      patch(MODULE+'.fit_cat', side_effect=AssertionError('No Cat fit'))):
                    resumed = self.run_stage(root, data)
            self.assertEqual([s for f, s, n in calls if f == 'lgb' and n], [s+CONFIG.n_splits for s in stage.SEEDS])
            self.assertEqual(len(fixed_cat), CONFIG.n_splits)
            self.assertEqual(summary['submission_sha256'], resumed['submission_sha256'])
            result = pd.read_csv(root/'submission.csv')
            np.testing.assert_array_equal(result['id'], test['id'])
            predictions = []
            for fold in range(CONFIG.n_splits):
                lgb = []
                for s in stage.SEEDS:
                    with np.load(root/'run'/f'final_{fold}_lgb_{s}.npz') as a:
                        lgb.append(a['pred'])
                with np.load(root/'run'/f"final_{fold}_cat_{summary['variants']['cat']}.npz") as a:
                    predictions.append(.75*np.column_stack(lgb).mean(axis=1)+.25*a['pred'])
            np.testing.assert_allclose(result['satisfaction'], np.mean(predictions, axis=0), atol=1e-15)
            self.assertEqual(len(list(root.rglob('submission*.csv'))), 1)
            self.assertFalse(summary['sealed_evaluated'])
            self.assertIsNone(summary['final_oof_auc'])
            self.assertEqual(summary['seed_weights'], [1/3]*3)
            self.assertTrue(seen_weights)

    def test_fixed_seeds_cat_threshold_and_weight_fit_on_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root/'manifest.json', {})
            y = pd.Series([0, 1, 0, 1])
            inner = {}
            predictions = [np.array([.1, .9, .2, .8]), np.array([.9, .1, .8, .2]), np.array([.2, .7, .4, .6])]
            for i, (f, k, _, _) in enumerate(stage.CANDIDATES):
                inner[f, k] = (predictions[i % 3], dict(auc=.5+i*.125, best_iteration=10+i))
                write_json(root/f'inner_{f}_{k}.json', {})
            with patch(MODULE+'.choose_weight', wraps=stage.choose_weight) as choose:
                lock = stage.derive_lock(root, inner, y, SelectionProtocol(min_inner_gain=.125))
            np.testing.assert_array_equal(choose.call_args.args[1], np.column_stack(predictions).mean(axis=1))
            self.assertEqual(lock['seeds'], list(stage.SEEDS))
            self.assertEqual(lock['rounds']['lgb'], dict(zip(map(str, stage.SEEDS), [10, 11, 12])))
            self.assertEqual(lock['variants']['cat'], 'raw')
            lock = stage.derive_lock(root, inner, y, SelectionProtocol(min_inner_gain=.124))
            self.assertEqual(lock['variants']['cat'], 'distance_target_encoding')
            self.assertIn(lock['cat_weight'], stage.WEIGHTS)
            self.assertFalse(lock['seed_selection'] or lock['outer_scores_used'] or lock['sealed_scores_used'] or lock['leaderboard_used'])

    def test_inner_interruption_reuses_completed_seed_only(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            real, seeds = stage.fit_inner, []
            def interrupted(*args):
                seeds.append(args[4].seed)
                if args[4].seed == stage.SEEDS[1]:
                    raise RuntimeError('Interrupted inner')
                return real(*args)
            with patch(MODULE+'.fit_inner', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'Interrupted inner'):
                    self.run_stage(root, data)
            self.assertTrue((root/'run'/'inner_lgb_42.json').is_file())
            self.assertFalse((root/'run'/'selection.json').exists())
            with patch(MODULE+'.fit_inner', wraps=real) as fit:
                self.run_stage(root, data)
            self.assertEqual([c.args[4].seed for c in fit.call_args_list], list(stage.SEEDS[1:]))

    def test_partial_final_resume_and_later_corruption_stop_before_fitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            real = stage.fit_outer
            def interrupted(*args):
                if args[2].seed == stage.SEEDS[1]:
                    raise RuntimeError('Interrupted final')
                return real(*args)
            with patch(MODULE+'.choose_weight', return_value=(0., {})):
                with patch(MODULE+'.fit_outer', side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'Interrupted final'):
                        self.run_stage(root, data)
                self.assertTrue((root/'run'/'final_0_lgb_42.json').is_file())
                self.assertFalse((root/'submission.csv').exists())
                with patch(MODULE+'.fit_inner', side_effect=AssertionError('No inner refit')), patch(MODULE+'.fit_outer', wraps=real) as fitting:
                    self.run_stage(root, data)
                self.assertEqual(fitting.call_count, CONFIG.n_splits*3-1)
                (root/'run'/'final_0_lgb_42.json').unlink()
                (root/'run'/f'final_{CONFIG.n_splits-1}_lgb_3407.npz').write_bytes(b'corrupt')
                with patch(MODULE+'.fit_outer', side_effect=AssertionError('No fit before verification')):
                    with self.assertRaisesRegex(ValueError, 'cache identity'):
                        self.run_stage(root, data)

    def test_identity_and_selection_changes_stop_without_fitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            with patch(MODULE+'.fit_inner', side_effect=AssertionError('No training')):
                with self.assertRaisesRegex(ValueError, 'Competition data'):
                    self.run_stage(root, data, expected_hashes={})
                with self.assertRaisesRegex(ValueError, 'seed42'):
                    stage.run_seed_finalize(data, root/'run', root/'submission.csv', replace(CONFIG, seed=2026))
                with self.assertRaisesRegex(ValueError, 'separate'):
                    stage.run_seed_finalize(data, data/'run', root/'submission.csv', CONFIG)
            self.run_stage(root, data)
            selection = root/'run'/'selection.json'
            saved = selection.read_bytes()
            lock = stage.read_json(selection)
            lock['seed_weights'] = [1., 0., 0.]
            write_json(selection, lock)
            with patch(MODULE+'.fit_outer', side_effect=AssertionError('No training')):
                with self.assertRaisesRegex(ValueError, 'frozen inner rule'):
                    self.run_stage(root, data)
            selection.write_bytes(saved)
            (root/'run'/'inner_lgb_3407.npz').write_bytes(b'corrupt')
            with patch(MODULE+'.fit_inner', side_effect=AssertionError('No refitting')):
                with self.assertRaisesRegex(ValueError, 'cache identity'):
                    self.run_stage(root, data)
            manifest = root/'run'/'manifest.json'
            m = stage.read_json(manifest)
            m['versions']['python'] = 'changed'
            write_json(manifest, m)
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                self.run_stage(root, data)

    def test_zero_weight_families_are_not_fitted_finally(self):
        for weight in (0., 1.):
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(tmp)
                data, _, _, _ = write_fixture(root)
                cat = stage.fit_cat
                def cat_spy(*args, **kwargs):
                    if weight == 0. and 'rounds' in kwargs:
                        raise AssertionError('Zero-weight Cat fitted finally')
                    return cat(*args, **kwargs)
                with (patch(MODULE+'.choose_weight', return_value=(weight, {})), patch(MODULE+'.fit_cat', side_effect=cat_spy),
                      patch(MODULE+'.fit_outer', wraps=stage.fit_outer) as lgb):
                    summary = self.run_stage(root, data)
                self.assertEqual(lgb.call_count, CONFIG.n_splits*3 if weight == 0. else 0)
                self.assertEqual(summary['family_weights']['cat'], weight)
                self.assertTrue((root/'submission.csv').is_file())

    def test_round_cap_stops_before_selection_or_csv(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            real = stage.fit_inner
            def capped(*args):
                model = real(*args)
                model.evals_result_['validation']['auc'] = [.5]*CONFIG.max_rounds
                return model
            with patch(MODULE+'.fit_inner', side_effect=capped), patch(MODULE+'.fit_outer', side_effect=AssertionError('No final fits')):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    self.run_stage(root, data)
            self.assertFalse((root/'run'/'selection.json').exists())
            self.assertFalse((root/'submission.csv').exists())

    def test_standalone_notebook_with_competition_input_only(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, test, hashes = write_fixture(root)
            saved_modules = {k:v for k,v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
            saved_path, ns = sys.path[:], {'__name__': '__main__'}
            notebook = build_seed_finalize()
            try:
                for k in saved_modules:
                    del sys.modules[k]
                for c in notebook['cells']:
                    if c['cell_type'] != 'code':
                        continue
                    code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code, c['id'], 'exec'), ns)
                    if c['id'] == 'settings':
                        ns.update(DATA_OVERRIDE=data, EXPECTED_INPUT_SHA256=hashes, THREADS=1, MAX_ROUNDS=60, EARLY_STOPPING=3)
                self.assertEqual(ns['summary']['status'], 'complete')
                self.assertEqual(ns['summary']['submission_rows'], len(test))
                self.assertEqual(ns['summary']['seeds'], list(stage.SEEDS))
                self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
                self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'none')
            finally:
                for k in list(sys.modules):
                    if k == 's6e10' or k.startswith('s6e10.'):
                        del sys.modules[k]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path
