import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from build_notebooks import build_seed_average
from s6e10.artifacts import write_json, write_npz
from s6e10.audit import fingerprint
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.seed_comparison import SEEDS, _frames, fit_inner, fit_outer, run_seed_comparison
from s6e10.split import make_splits
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture

MODULE = 's6e10.seed_comparison'


class SeedComparisonTests(unittest.TestCase):
    def test_shared_partitions_fit_local_labels_lock_before_outer_and_exact_average(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            output, protocol = root/'run', SelectionProtocol()
            dev, sealed = sealed_split(train['satisfaction'].astype(int), protocol)
            development = train.iloc[dev].reset_index(drop=True)
            y = development['satisfaction'].astype(int)
            splits, _ = make_splits(y, CONFIG.n_splits, protocol.outer_seed)
            inner_indices = inner_split(splits[0][0], y, 0, protocol)
            calls = []
            def frames(t, test, labels, fit, valid, seed):
                expected = inner_indices if len(calls) < 3 else splits[0]
                np.testing.assert_array_equal(fit, expected[0])
                np.testing.assert_array_equal(valid, expected[1])
                self.assertEqual(seed, SEEDS[len(calls) % 3])
                self.assertFalse(np.intersect1d(t.iloc[fit]['id'], train.iloc[sealed]['id']).size)
                self.assertFalse(np.intersect1d(t.iloc[valid]['id'], train.iloc[sealed]['id']).size)
                calls.append(seed)
                return _frames(t, test, labels, fit, valid, seed)
            def inner(xf, yf, xv, yv, config, variant):
                np.testing.assert_array_equal(yf, y.iloc[inner_indices[0]])
                np.testing.assert_array_equal(yv, y.iloc[inner_indices[1]])
                self.assertEqual(config.seed, calls[-1])
                self.assertEqual(variant, 'leaves63')
                return fit_inner(xf, yf, xv, yv, config, variant)
            def outer(xf, yf, config, rounds, variant):
                lock = json.loads((output/'lock_0.json').read_text())
                self.assertEqual(set(lock['inner']), set(map(str, SEEDS)))
                self.assertEqual(rounds, lock['inner'][str(config.seed)]['rounds'])
                self.assertFalse(lock['outer_labels_used'])
                np.testing.assert_array_equal(yf, y.iloc[splits[0][0]])
                model = fit_outer(xf, yf, config, rounds, variant)
                self.assertEqual(model.evals_result_, {})
                # Distinct predictions exercise arithmetic even on the tiny fixture.
                def probabilities(x):
                    p = np.linspace(.1, .7, len(x)) + SEEDS.index(config.seed)*.05
                    return np.column_stack([1-p, p])
                return SimpleNamespace(predict_proba=probabilities)
            with (patch(MODULE+'._frames', side_effect=frames), patch(MODULE+'.fit_inner', side_effect=inner),
                  patch(MODULE+'.fit_outer', side_effect=outer)):
                summary = run_seed_comparison(data, output, CONFIG, folds=[0], expected_hashes=hashes)
            self.assertEqual(calls, list(SEEDS)*2)
            self.assertEqual(summary['status'], 'partial')
            with np.load(output/'predictions.npz', allow_pickle=False) as a:
                np.testing.assert_array_equal(a['seeds'], SEEDS)
                np.testing.assert_array_equal(a['reference_oof'], a['seed_oof'][:, 0])
                np.testing.assert_array_equal(a['average_oof'], a['seed_oof'].mean(axis=1))
                np.testing.assert_array_equal(a['ids'], development['id'])
                selected = a['fold_id'] == 0
                expected = roc_auc_score(a['y'][selected], a['average_oof'][selected])
                self.assertEqual(summary['folds'][0]['average_auc'], expected)
                self.assertTrue(np.isnan(a['average_oof'][~selected]).all())
            self.assertFalse(summary['sealed_evaluated'])
            self.assertFalse(summary['submission_written'])
            self.assertFalse(list(output.glob('*.csv')))

    def test_pilot_full_resume_is_reproducible_without_refitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            pilot = run_seed_comparison(data, root/'run', CONFIG, folds=[0], expected_hashes=hashes)
            with patch(MODULE+'.fit_inner', side_effect=AssertionError('Refit')), patch(MODULE+'.fit_outer', side_effect=AssertionError('Refit')):
                again = run_seed_comparison(data, root/'run', CONFIG, folds=[0])
            self.assertEqual(pilot['folds'], again['folds'])
            complete = run_seed_comparison(data, root/'run', CONFIG, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertEqual(complete['completed_folds'], 2)
            fresh = run_seed_comparison(data, root/'fresh', CONFIG)
            for key in ('reference_nested_oof_auc', 'average_nested_oof_auc', 'pooled_delta'):
                self.assertEqual(complete[key], fresh[key])
            with np.load(root/'run'/'predictions.npz') as a, np.load(root/'fresh'/'predictions.npz') as b:
                np.testing.assert_array_equal(a['seed_oof'], b['seed_oof'])

    def test_interrupted_outer_resumes_without_inner_or_completed_seed_refits(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            output = root/'run'
            def interrupted(*args):
                if args[2].seed == SEEDS[1]:
                    raise RuntimeError('Interrupted')
                return fit_outer(*args)
            with patch(MODULE+'.fit_outer', side_effect=interrupted), self.assertRaisesRegex(RuntimeError, 'Interrupted'):
                run_seed_comparison(data, output, CONFIG, folds=[0])
            self.assertTrue((output/'lock_0.json').is_file())
            def remaining(*args):
                self.assertNotEqual(args[2].seed, SEEDS[0])
                return fit_outer(*args)
            with (patch(MODULE+'.fit_inner', side_effect=AssertionError('Inner refit')),
                  patch(MODULE+'.fit_outer', side_effect=remaining) as fits):
                result = run_seed_comparison(data, output, CONFIG, folds=[0])
            self.assertEqual(fits.call_count, 2)
            self.assertEqual(result['completed_folds'], 1)

    def test_invalid_inputs_identity_and_later_cache_fail_before_fits(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            with patch(MODULE+'.fit_inner', side_effect=AssertionError('Fit began')):
                for folds in ([], [0, 0], [2], [True]):
                    with self.assertRaisesRegex(ValueError, 'valid folds'):
                        run_seed_comparison(data, root/'bad', CONFIG, folds=folds)
                for output in (data, data/'overwrite', root):
                    with self.assertRaisesRegex(ValueError, 'separate'):
                        run_seed_comparison(data, output, CONFIG)
                with self.assertRaisesRegex(ValueError, 'hash differs'):
                    run_seed_comparison(data, root/'bad', CONFIG, expected_hashes=dict(hashes, train='bad'))
                with self.assertRaisesRegex(ValueError, 'Frozen seed42'):
                    run_seed_comparison(data, root/'bad', replace(CONFIG, seed=2026))
            output = root/'run'
            run_seed_comparison(data, output, CONFIG, folds=[1])
            with patch(MODULE+'.fit_inner', side_effect=AssertionError('Fit began')):
                for target, changed in (('source_fingerprint', lambda: 'changed'), ('runtime_versions', lambda: {})):
                    with patch(MODULE+'.'+target, side_effect=changed), self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                        run_seed_comparison(data, output, CONFIG)
                binary = output/'fold_1_seed_3407.npz'
                binary.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'Corrupt seed outer'):
                    run_seed_comparison(data, output, CONFIG, folds=[0])

    def test_lock_partition_and_prediction_corruption_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            output = root/'run'
            run_seed_comparison(data, output, CONFIG, folds=[0])
            lock_path = output/'lock_0.json'
            saved = lock_path.read_bytes()
            with patch(MODULE+'.fit_inner', side_effect=AssertionError('Fit began')):
                for key, value in (('weights', [1., 0., 0.]), ('seeds', [42]), ('outer_labels_used', True)):
                    lock = json.loads(saved)
                    lock[key] = value
                    write_json(lock_path, lock)
                    with self.assertRaisesRegex(ValueError, 'rule/scope'):
                        run_seed_comparison(data, output, CONFIG, folds=[0])
                lock_path.write_bytes(saved)
                binary = output/'inner_0.npz'
                with np.load(binary) as arrays:
                    content = {k: arrays[k].copy() for k in arrays.files}
                content['fit_indices'][0] = -1
                write_npz(binary, **content)
                lock = json.loads(saved)
                lock['inner_prediction_sha256'] = fingerprint(binary)
                write_json(lock_path, lock)
                with self.assertRaisesRegex(ValueError, 'inner partition'):
                    run_seed_comparison(data, output, CONFIG, folds=[0])

    def test_round_cap_prevents_any_outer_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            def capped(*args):
                model = fit_inner(*args)
                model.evals_result_['validation']['auc'] = [.5]*CONFIG.max_rounds
                return model
            with (patch(MODULE+'.fit_inner', side_effect=capped),
                  patch(MODULE+'.fit_outer', side_effect=AssertionError('Outer fit')),
                  self.assertRaisesRegex(ValueError, 'round cap')):
                run_seed_comparison(data, root/'run', CONFIG, folds=[0])
            self.assertFalse((root/'run'/'lock_0.json').exists())

    def test_standalone_notebook_executes_in_clean_namespace_and_has_no_other_models(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            nb = build_seed_average()
            self.assertIn('FOLDS = None', ''.join(nb['cells'][1]['source']))
            self.assertEqual(nb['metadata']['kaggle']['accelerator'], 'none')
            self.assertFalse(nb['metadata']['kaggle']['isInternetEnabled'])
            saved = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda x: None}
            try:
                for key in saved:
                    del sys.modules[key]
                for cell in nb['cells']:
                    if cell['cell_type'] != 'code':
                        continue
                    code = ''.join(cell['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code, cell['id'], 'exec'), namespace)
                    if cell['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=data, THREADS=1, MAX_ROUNDS=60,
                                         EARLY_STOPPING=3, EXPECTED_INPUT_SHA256=hashes, FOLDS=[0])
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertEqual(namespace['summary']['seeds'], list(SEEDS))
                for name in ('diversity', 'catboost_comparison', 'capacity_finalize'):
                    self.assertNotIn('s6e10.'+name, sys.modules)
                self.assertFalse(list(root.glob('submission*.csv')))
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved)
                sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
