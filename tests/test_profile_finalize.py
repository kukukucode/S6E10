import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from build_notebooks import build_profile_finalize
from s6e10.audit import fingerprint
from s6e10.artifacts import write_npz
from s6e10.catboost_comparison import fit_cat
from s6e10.distance_te_features import TE_COLUMN, distance_te_features
from s6e10.profile_finalize import build_features, checked_selection, run_profile_finalize, select_family
from s6e10.distance_profiles import PROFILE_COLUMNS
from s6e10.diversity import choose_weight, fit_xgb
from s6e10.feature_comparison import select_variant
from s6e10.models import fit_baseline
from s6e10.nested import SelectionProtocol, fit_fixed, inner_split, sealed_split
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture


MODULE = 's6e10.profile_finalize'


class ProfileFinalizeTests(unittest.TestCase):
    def test_inner_excludes_sealed_fixed_fits_use_lock_and_single_submission_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, test, hashes = write_fixture(root)
            output, submission = root / 'run', root / 'submission.csv'
            y = train['satisfaction'].astype(int)
            dev, sealed = sealed_split(y, SelectionProtocol())
            fit, valid = inner_split(dev, y, CONFIG.n_splits, SelectionProtocol())
            events = []

            def features(fit_frame, valid_frame, test_frame, variant, labels, seed):
                if len(valid_frame):
                    np.testing.assert_array_equal(fit_frame.index, fit)
                    np.testing.assert_array_equal(valid_frame.index, valid)
                    np.testing.assert_array_equal(labels, y.iloc[fit])
                    self.assertFalse(np.intersect1d(fit_frame.index, sealed).size)
                    self.assertFalse(np.intersect1d(valid_frame.index, sealed).size)
                else:
                    events.append('final_features')
                    self.assertTrue((output / 'finalization_state.json').is_file())
                    self.assertEqual(seed, CONFIG.seed + (len(events)-1)//2)
                    np.testing.assert_array_equal(labels, y.iloc[fit_frame.index])
                return build_features(fit_frame, valid_frame, test_frame, variant, labels, seed)

            # Force both representations/positive family branches while retaining
            # real model fits. The cache checker receives the identical frozen rule.
            def select(info, family, protocol):
                name = 'distance_profiles' if family == 'lgb' else 'distance_target_encoding'
                return name, info[name]['best_iteration']

            def weight(labels, first, second, threshold):
                np.testing.assert_array_equal(labels, y.iloc[valid])
                _, scores = choose_weight(labels, first, second, threshold)
                return .5, scores

            def fixed_spy(family, real):
                def call(*args, **kwargs):
                    rounds = kwargs.get('rounds') if family != 'lgb' else args[3]
                    if rounds is not None:
                        lock = json.loads((output / 'selection.json').read_text())
                        self.assertEqual(rounds, lock['rounds'][family])
                        self.assertEqual(set(kwargs), {'rounds'} if family != 'lgb' else set())
                        self.assertEqual(len(args), 3 if family != 'lgb' else 4)
                        self.assertIn(TE_COLUMN, args[0])
                        self.assertEqual(set(PROFILE_COLUMNS).issubset(args[0]), family == 'lgb')
                        self.assertTrue((output / 'finalization_state.json').is_file())
                    return real(*args, **kwargs)
                return call

            with (patch(MODULE+'.build_features', side_effect=features),
                  patch(MODULE+'.select_family', side_effect=select),
                  patch(MODULE+'.choose_weight', side_effect=weight),
                  patch(MODULE+'.fit_fixed', side_effect=fixed_spy('lgb', fit_fixed)),
                  patch(MODULE+'.fit_xgb', side_effect=fixed_spy('xgb', fit_xgb)),
                  patch(MODULE+'.fit_cat', side_effect=fixed_spy('cat', fit_cat))):
                result = run_profile_finalize(data, output, submission, CONFIG, expected_hashes=hashes)
                lock = json.loads((output / 'selection.json').read_text())
                self.assertEqual(result['variants'], dict(lgb='distance_profiles',
                    xgb='distance_target_encoding', cat='distance_target_encoding'))
                self.assertEqual(result['family_weights'], dict(lgb=.25, xgb=.25, cat=.5))
                for key in ('outer_scores_used', 'sealed_scores_used', 'leaderboard_used'):
                    self.assertFalse(lock[key])
                self.assertEqual(len(events), 2*CONFIG.n_splits)  # LGB profiles plus shared XGB/Cat TE frames
                with (patch(MODULE+'.fit_baseline', side_effect=AssertionError('No refit')),
                      patch(MODULE+'.fit_fixed', side_effect=AssertionError('No refit')),
                      patch(MODULE+'.fit_xgb', side_effect=AssertionError('No refit')),
                      patch(MODULE+'.fit_cat', side_effect=AssertionError('No refit'))):
                    resumed = run_profile_finalize(data, output, submission, CONFIG, expected_hashes=hashes)
                self.assertEqual(result['submission_sha256'], resumed['submission_sha256'])
            frame = pd.read_csv(submission)
            np.testing.assert_array_equal(frame['id'], test['id'])
            self.assertEqual(list(frame.columns), ['id', 'satisfaction'])
            self.assertTrue(frame['satisfaction'].between(0, 1).all())
            self.assertEqual(list(root.glob('submission*.csv')), [submission])
            self.assertEqual(list(output.glob('*.csv')), [])
            self.assertFalse(result['sealed_evaluated'])
            self.assertIsNone(result['final_oof_auc'])
            self.assertIsNone(result['public_lb'])

    def test_raw_fallback_zero_weights_skip_final_xgb_cat_and_cap_stops_all_final_fits(self):
        def weight(labels, first, second, threshold):
            _, scores = choose_weight(labels, first, second, threshold)
            return 0., scores
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            protocol = SelectionProtocol(min_inner_gain=1.)
            with (patch(MODULE+'.choose_weight', side_effect=weight),
                  patch(MODULE+'.fit_xgb', wraps=fit_xgb) as xgb,
                  patch(MODULE+'.fit_cat', wraps=fit_cat) as cat):
                result = run_profile_finalize(data, root/'run', root/'submission.csv', CONFIG, protocol)
            self.assertEqual(result['variants'], dict(lgb='raw', xgb='raw', cat='raw'))
            self.assertEqual(result['family_weights'], dict(lgb=1., xgb=0., cat=0.))
            self.assertEqual(xgb.call_count, 2)
            self.assertEqual(cat.call_count, 2)
            self.assertTrue(all(f['fitted_families'] == ['lgb'] for f in result['folds']))
            def capped(*args, **kwargs):
                model = fit_baseline(*args, **kwargs)
                model.evals_result_['validation']['auc'] = [0.5] * CONFIG.max_rounds
                return model
            with (patch(MODULE+'.fit_baseline', side_effect=capped),
                  patch(MODULE+'.fit_fixed', side_effect=AssertionError('No final fits'))):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_profile_finalize(data, root/'cap', root/'never.csv', CONFIG)
            self.assertFalse((root/'never.csv').exists())
            self.assertFalse((root/'cap'/'selection.json').exists())

    def test_changed_hash_config_lock_inner_prediction_final_cache_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            output, submission = root/'run', root/'submission.csv'
            with patch(MODULE+'.fit_baseline', side_effect=AssertionError('No fitting')):
                with self.assertRaisesRegex(ValueError, 'compared dataset'):
                    run_profile_finalize(data, root/'wrong', submission, CONFIG,
                        expected_hashes=dict(hashes, train='wrong'))
                for out, csv in ((data, submission), (output, data/'overwrite.csv'),
                                 (output, output/'selection.json')):
                    with self.assertRaisesRegex(ValueError, 'separate'):
                        run_profile_finalize(data, out, csv, CONFIG)
            run_profile_finalize(data, output, submission, CONFIG)
            original_csv = submission.read_bytes()
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_profile_finalize(data, output, submission, CONFIG, SelectionProtocol(min_inner_gain=.1))
            path = output/'selection.json'
            original = path.read_bytes()
            for change in ('variant', 'rounds', 'scope', 'weight', 'inner_score', 'cat_variant', 'cat_te_score', 'profile_score', 'profile_rounds'):
                lock = json.loads(original)
                if change == 'variant':
                    lock['variants']['lgb'] = 'invalid'
                elif change == 'rounds':
                    lock['rounds']['lgb'] += 1
                elif change == 'scope':
                    lock['sealed_scores_used'] = True
                elif change == 'weight':
                    lock['xgb_weight'] = .123
                elif change == 'profile_score':
                    lock['candidates']['lgb']['distance_profiles']['auc'] = .1
                elif change == 'profile_rounds':
                    lock['candidates']['lgb']['distance_profiles']['best_iteration'] = CONFIG.max_rounds
                elif change == 'cat_variant':
                    lock['variants']['cat'] = 'invalid'
                elif change == 'cat_te_score':
                    lock['candidates']['cat']['distance_target_encoding']['auc'] = .1
                else:
                    lock['candidates']['xgb']['raw']['auc'] = .1
                path.write_text(json.dumps(lock), encoding='utf-8')
                with self.subTest(change=change), self.assertRaises(ValueError):
                    run_profile_finalize(data, output, submission, CONFIG)
                path.write_bytes(original)
            binary = output/'selection_predictions.npz'
            saved = binary.read_bytes()
            binary.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'Corrupt inner'):
                run_profile_finalize(data, output, submission, CONFIG)
            binary.write_bytes(saved)
            with np.load(binary, allow_pickle=False) as a:
                arrays = {k: a[k].copy() for k in a.files}
            arrays['fit_indices'][0] = -1
            write_npz(binary, **arrays)
            lock = json.loads(original)
            lock['prediction_sha256'] = fingerprint(binary)
            path.write_text(json.dumps(lock), encoding='utf-8')
            dev, _ = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            fit, valid = inner_split(dev, train['satisfaction'].astype(int), CONFIG.n_splits, SelectionProtocol())
            with self.assertRaisesRegex(ValueError, 'partition'):
                checked_selection(output, train['satisfaction'].astype(int), fit, valid, CONFIG, SelectionProtocol())
            binary.write_bytes(saved)
            path.write_bytes(original)
            (output/'final_fold_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'cache identity'):
                run_profile_finalize(data, output, submission, CONFIG)
            self.assertEqual(original_csv, submission.read_bytes())

    def test_notebook_clean_execution_competition_only(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, test, hashes = write_fixture(root)
            notebook = build_profile_finalize()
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


    def test_profile_rule_keeps_exact_baseline_for_small_gain_and_rejects_wrong_family(self):
        protocol = SelectionProtocol(min_inner_gain=.001)
        def item(auc, rounds):
            return dict(auc=auc, best_iteration=rounds, hit_round_cap=False)
        info = dict(raw=item(.8, 10), distance_target_encoding=item(.8005, 20),
                    distance_profiles=item(.8009, 30))
        self.assertEqual(select_family(info, 'lgb', protocol), ('raw', 10))
        info['distance_target_encoding']['auc'] = .81
        info['distance_profiles']['auc'] = .8105
        self.assertEqual(select_family(info, 'lgb', protocol), ('distance_target_encoding', 20))
        info['distance_profiles']['auc'] = .82
        self.assertEqual(select_family(info, 'lgb', protocol), ('distance_profiles', 30))
        for family in ('xgb', 'cat'):
            with self.assertRaisesRegex(ValueError, 'candidate set'):
                select_family(info, family, protocol)
        for invalid in (float('nan'), float('inf')):
            info['distance_profiles']['auc'] = invalid
            with self.assertRaisesRegex(ValueError, 'invalid'):
                select_family(info, 'lgb', protocol)

    def test_baseline_fallback_is_byte_identical_to_stage22_and_profiles_ignore_nonfit_rows(self):
        from s6e10.cat_te_finalize import run_cat_te_finalize
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, test, hashes = write_fixture(root)
            protocol = SelectionProtocol(min_inner_gain=1.)
            old = run_cat_te_finalize(data, root/'old', root/'old.csv', CONFIG, protocol, hashes)
            new = run_profile_finalize(data, root/'new', root/'new.csv', CONFIG, protocol, hashes)
            self.assertEqual(old['submission_sha256'], new['submission_sha256'])
            self.assertEqual(old['rounds'], new['rounds'])
            self.assertEqual(old['family_weights'], new['family_weights'])
            fit, valid = train.iloc[:60], train.iloc[60:80].copy()
            labels = fit['satisfaction'].astype(int)
            frames = build_features(fit, valid, test, 'distance_profiles', labels, CONFIG.seed)
            changed = valid.copy()
            changed['Age'] = 99999
            altered_test = test.copy()
            altered_test['Class'] = 'fake'
            other = build_features(fit, changed, altered_test, 'distance_profiles', labels, CONFIG.seed)
            for frame, original in zip(other, frames):
                pd.testing.assert_frame_equal(frame[list(PROFILE_COLUMNS)], original[list(PROFILE_COLUMNS)])
            pd.testing.assert_frame_equal(frames[0], other[0])


if __name__ == '__main__':
    unittest.main()
