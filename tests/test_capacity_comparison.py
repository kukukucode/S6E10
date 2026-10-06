import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from build_notebooks import build_capacity
from s6e10.artifacts import write_npz
from s6e10.audit import fingerprint
from s6e10.capacity_comparison import (EXPERIMENT, VARIANTS, build_fixed_pair, capacity_parameters,
                                       fit_inner, fit_outer, run_capacity_comparison)
from s6e10.distance_frequency import FREQUENCY_COLUMN
from s6e10.models import fit_baseline, model_parameters
from s6e10.nested import SelectionProtocol, fit_fixed, inner_split, sealed_split
from s6e10.paired_lgb import select_pair
from s6e10.paired_lgb_models import run_model_pair
from s6e10.split import make_splits
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture
from test_train import training_fixture

MODULE = 's6e10.paired_lgb_models'


class CapacityComparisonTests(unittest.TestCase):
    def test_parameters_differ_only_in_leaves_and_31_matches_existing_fits(self):
        p31, p63 = [capacity_parameters(CONFIG, name) for name in VARIANTS]
        self.assertEqual(p31, model_parameters(CONFIG))
        self.assertEqual([key for key in p31 if p31[key] != p63[key]], ['num_leaves'])
        self.assertEqual(p63['num_leaves'], 63)
        train, test, _ = training_fixture()
        labels = train['satisfaction'].astype(int)
        xf, xv, _ = build_fixed_pair(train.iloc[:80], train.iloc[80:], test,
                                     labels.iloc[:80], CONFIG.seed)[VARIANTS[0]]
        with contextlib.redirect_stdout(io.StringIO()):
            old = fit_baseline(xf, labels.iloc[:80], xv, labels.iloc[80:], CONFIG)
            reference = fit_inner(xf, labels.iloc[:80], xv, labels.iloc[80:], CONFIG, VARIANTS[0])
            candidate = fit_inner(xf, labels.iloc[:80], xv, labels.iloc[80:], CONFIG, VARIANTS[1])
        self.assertEqual(old.best_iteration_, reference.best_iteration_)
        np.testing.assert_array_equal(old.predict_proba(xv), reference.predict_proba(xv))
        self.assertEqual(candidate.get_params()['num_leaves'], 63)
        old = fit_fixed(xf, labels.iloc[:80], CONFIG, 3)
        current = fit_outer(xf, labels.iloc[:80], CONFIG, 3, VARIANTS[0])
        np.testing.assert_array_equal(old.predict_proba(xv), current.predict_proba(xv))
        large = fit_outer(xf, labels.iloc[:80], CONFIG, 3, VARIANTS[1])
        self.assertEqual(large.get_params()['n_estimators'], 3)
        self.assertEqual(large.get_params()['num_leaves'], 63)
        self.assertEqual(large.evals_result_, {})
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            capacity_parameters(CONFIG, 'leaves127')
        with self.assertRaisesRegex(ValueError, 'iteration'):
            fit_outer(xf, labels.iloc[:80], CONFIG, 0, VARIANTS[1])

    def test_shared_feature_frames_ignore_heldout_labels_and_counts(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:60].copy(), train.iloc[60:].copy()
        fit['Flight Distance'] = 100
        valid['Flight Distance'] = 100
        test['Flight Distance'] = 999
        labels = fit['satisfaction'].astype(int)
        pair = build_fixed_pair(fit, valid, test, labels, CONFIG.seed)
        self.assertIs(pair[VARIANTS[0]], pair[VARIANTS[1]])
        valid['satisfaction'] = 1-valid['satisfaction']
        altered = build_fixed_pair(fit, pd.concat([valid]*2), pd.concat([test]*3), labels, CONFIG.seed)
        pd.testing.assert_frame_equal(pair[VARIANTS[0]][0], altered[VARIANTS[0]][0])
        np.testing.assert_allclose(pair[VARIANTS[0]][0][FREQUENCY_COLUMN], np.log1p(len(fit)))
        self.assertTrue((altered[VARIANTS[0]][2][FREQUENCY_COLUMN] == 0).all())

    def test_inner_selection_fallback_invalid_scores_and_cap(self):
        inner = {name: dict(auc=.7, best_iteration=i+1, hit_round_cap=False)
                 for i, name in enumerate(VARIANTS)}
        protocol = SelectionProtocol()
        for value in (.69, .7, .70001):
            inner[VARIANTS[1]]['auc'] = value
            self.assertEqual(select_pair(inner, protocol, EXPERIMENT), (VARIANTS[0], 1))
        inner[VARIANTS[1]]['auc'] = .71
        self.assertEqual(select_pair(inner, protocol, EXPERIMENT), (VARIANTS[1], 2))
        for invalid in (float('nan'), float('inf')):
            inner[VARIANTS[1]]['auc'] = invalid
            with self.assertRaisesRegex(ValueError, 'invalid'):
                select_pair(inner, protocol, EXPERIMENT)
        inner[VARIANTS[1]].update(auc=.71, hit_round_cap=True)
        with self.assertRaisesRegex(ValueError, 'round cap'):
            select_pair(inner, protocol, EXPERIMENT)

    def test_nested_boundaries_lock_before_fixed_fits_and_pilot_full_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            output, protocol = root/'run', SelectionProtocol()
            dev, sealed = sealed_split(train['satisfaction'].astype(int), protocol)
            development = train.iloc[dev].reset_index(drop=True)
            y = development['satisfaction'].astype(int)
            splits, _ = make_splits(y, CONFIG.n_splits, protocol.outer_seed)
            inner_fit, inner_valid = inner_split(splits[0][0], y, 0, protocol)
            builds, inners, outers = [], [], []
            def features(f, v, t, labels, seed):
                expected = (inner_fit, inner_valid) if not builds else splits[0]
                np.testing.assert_array_equal(f.index, expected[0])
                np.testing.assert_array_equal(v.index, expected[1])
                np.testing.assert_array_equal(labels, y.iloc[expected[0]])
                self.assertFalse(np.intersect1d(f['id'], train.iloc[sealed]['id']).size)
                self.assertFalse(np.intersect1d(v['id'], train.iloc[sealed]['id']).size)
                self.assertEqual(seed, CONFIG.seed)
                self.assertEqual(len(t), 0)
                pair = build_fixed_pair(f, v, t, labels, seed)
                builds.append(pair)
                return pair
            def inner(xf, yf, xv, yv, config, name):
                self.assertIs(xf, builds[0][VARIANTS[0]][0])
                self.assertIs(xv, builds[0][VARIANTS[0]][1])
                np.testing.assert_array_equal(yv, y.iloc[inner_valid])
                inners.append(name)
                return fit_inner(xf, yf, xv, yv, config, name)
            def outer(xf, yf, config, rounds, name):
                lock = json.loads((output/'lock_0.json').read_text(encoding='utf-8'))
                self.assertEqual(rounds, lock['inner'][name]['best_iteration'])
                self.assertFalse(lock['outer_labels_used'])
                self.assertFalse(lock['sealed_labels_used'])
                np.testing.assert_array_equal(yf, y.iloc[splits[0][0]])
                outers.append(name)
                return fit_outer(xf, yf, config, rounds, name)
            def selected(info, protocol, experiment):
                return VARIANTS[1], info[VARIANTS[1]]['best_iteration']
            experiment = replace(EXPERIMENT, build_features=features, fit_inner=inner, fit_outer=outer)
            with (patch(MODULE+'.select_pair', side_effect=selected),
                  patch('s6e10.paired_lgb.select_pair', side_effect=selected)):
                pilot = run_model_pair(data, output, experiment, CONFIG, folds=[0], expected_hashes=hashes)
                self.assertEqual(pilot['status'], 'partial')
                self.assertEqual(inners, list(VARIANTS))
                self.assertEqual(outers, list(VARIANTS))
                nofit = replace(experiment, fit_inner=lambda *a: self.fail('Refit'),
                                fit_outer=lambda *a: self.fail('Refit'))
                resumed = run_model_pair(data, output, nofit, CONFIG, folds=[0])
                self.assertEqual(pilot['folds'], resumed['folds'])
                complete = run_capacity_comparison(data, output, CONFIG, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertFalse(complete['sealed_evaluated'])
            self.assertFalse(complete['submission_written'])
            self.assertFalse(list(output.glob('*.csv')))
            manifest = json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['model_parameters']['leaves31']['num_leaves'], 31)
            self.assertEqual(manifest['model_parameters']['leaves63']['num_leaves'], 63)
            with np.load(output/'predictions.npz', allow_pickle=False) as a:
                self.assertTrue(np.isfinite(a['selected_oof']).all())
                self.assertFalse(np.intersect1d(a['ids'], train.iloc[sealed]['id']).size)

    def test_identity_overlap_cap_and_tampering_stop_before_refitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            never = replace(EXPERIMENT, fit_inner=lambda *a: self.fail('Fit began'))
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                run_model_pair(data, root/'bad', never, CONFIG, expected_hashes=dict(hashes, train='bad'))
            for out in (data, data/'overwrite', root):
                with self.assertRaisesRegex(ValueError, 'separate'):
                    run_capacity_comparison(data, out, CONFIG)
            for folds in ([], [0, 0], [2], [True]):
                with self.assertRaisesRegex(ValueError, 'valid folds'):
                    run_capacity_comparison(data, root/'badfolds', CONFIG, folds=folds)
            def capped(*args):
                model = fit_inner(*args)
                model.evals_result_['validation']['auc'] = [.5]*CONFIG.max_rounds
                return model
            cap = replace(EXPERIMENT, fit_inner=capped, fit_outer=lambda *a: self.fail('Outer fit'))
            with self.assertRaisesRegex(ValueError, 'round cap'):
                run_model_pair(data, root/'cap', cap, CONFIG, folds=[0])
            self.assertFalse((root/'cap'/'lock_0.json').exists())
            output = root/'run'
            run_capacity_comparison(data, output, CONFIG, folds=[0])
            changed = replace(never, source_fingerprint=lambda: 'changed')
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_model_pair(data, output, changed, CONFIG, folds=[0])
            changed = replace(never, model_parameters=lambda c, n: dict(capacity_parameters(c, n), num_leaves=127))
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                run_model_pair(data, output, changed, CONFIG, folds=[0])
            lock_path, meta_path = output/'lock_0.json', output/'fold_0.json'
            original_lock, original_meta = lock_path.read_bytes(), meta_path.read_bytes()
            for key, value in (('selected_variant', 'leaves127'), ('selected_rounds', 999),
                               ('outer_labels_used', True), ('sealed_labels_used', True)):
                lock, meta = json.loads(original_lock), json.loads(original_meta)
                lock[key] = value
                lock_path.write_text(json.dumps(lock), encoding='utf-8')
                meta['lock_sha256'] = fingerprint(lock_path)
                meta_path.write_text(json.dumps(meta), encoding='utf-8')
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'rule/scope'):
                    run_model_pair(data, output, never, CONFIG, folds=[0])
                lock_path.write_bytes(original_lock)
                meta_path.write_bytes(original_meta)
            inner = output/'inner_0.npz'
            saved = inner.read_bytes()
            inner.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'inner predictions'):
                run_model_pair(data, output, never, CONFIG, folds=[0])
            inner.write_bytes(saved)
            with np.load(inner, allow_pickle=False) as a:
                arrays = {key: a[key].copy() for key in a.files}
            arrays['fit_indices'][0] = -1
            write_npz(inner, **arrays)
            lock, meta = json.loads(original_lock), json.loads(original_meta)
            lock['inner_prediction_sha256'] = fingerprint(inner)
            lock_path.write_text(json.dumps(lock), encoding='utf-8')
            meta['lock_sha256'] = fingerprint(lock_path)
            meta_path.write_text(json.dumps(meta), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'inner partition'):
                run_model_pair(data, output, never, CONFIG, folds=[0])
            inner.write_bytes(saved)
            lock_path.write_bytes(original_lock)
            meta_path.write_bytes(original_meta)
            (output/'fold_0.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'outer predictions'):
                run_model_pair(data, output, never, CONFIG, folds=[0])

    def test_rejected_candidate_outer_predictions_are_identical(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            result = run_capacity_comparison(data, root/'run', CONFIG, SelectionProtocol(min_inner_gain=1.), folds=[0])
            self.assertEqual(result['folds'][0]['selected_variant'], VARIANTS[0])
            self.assertEqual(result['folds'][0]['delta'], 0.)
            with np.load(root/'run'/'fold_0.npz', allow_pickle=False) as a:
                np.testing.assert_array_equal(a['reference_pred'], a['selected_pred'])

    def test_standalone_notebook_pilot_then_all_folds_without_other_models(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            nb = build_capacity()
            self.assertIn('FOLDS = None', ''.join(nb['cells'][1]['source']))
            saved = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda v: None}
            try:
                for key in saved:
                    del sys.modules[key]
                for cell in nb['cells']:
                    if cell['cell_type'] != 'code':
                        continue
                    code = ''.join(cell['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code, cell['id'], 'exec'), namespace)
                    if cell['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=data, THREADS=1, MAX_ROUNDS=60, FOLDS=[0],
                                         EARLY_STOPPING=3, EXPECTED_INPUT_SHA256=hashes)
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertEqual(namespace['summary']['completed_folds'], 1)
                namespace['FOLDS'] = None
                code = ''.join(nb['cells'][-1]['source']).replace('/kaggle/working', root.as_posix())
                exec(compile(code, 'capacity', 'exec'), namespace)
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertEqual(namespace['summary']['completed_folds'], 5)
                self.assertFalse(namespace['summary']['submission_written'])
                for name in ('diversity', 'catboost_comparison'):
                    self.assertNotIn('s6e10.'+name, sys.modules)
                self.assertEqual(nb['metadata']['kaggle']['accelerator'], 'none')
                self.assertFalse(nb['metadata']['kaggle']['isInternetEnabled'])
                self.assertFalse(list(root.glob('submission*.csv')))
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved)
                sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
