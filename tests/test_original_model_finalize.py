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

from build_notebooks import build_original_model_finalize
from s6e10 import original_model_finalize as stage
from s6e10.artifacts import write_json
from s6e10.audit import fingerprint
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture
from test_original_model import write_original

MODULE = 's6e10.original_model_finalize'


class OriginalFinalizeTests(unittest.TestCase):
    def run_stage(self, root, data, original, sha, **kwargs):
        return stage.run_original_model_finalize(data, original, root/'run', root/'submission.csv',
            CONFIG, expected_original=sha, **kwargs)

    def test_fit_boundaries_single_csv_and_resume_without_any_training(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, test, hashes = write_fixture(root)
            original, sha = write_original(root, train)
            y = train['satisfaction'].astype(int)
            dev, sealed = sealed_split(y, SelectionProtocol())
            inner_fit, inner_valid = inner_split(dev, y, CONFIG.n_splits, SelectionProtocol())
            source_fit, real_frames = stage.fit_source_model, stage.frames
            final_rows = []

            def features(family, variant, fit, valid, query, labels, seed, source):
                np.testing.assert_array_equal(labels, y.iloc[fit.index])
                if len(valid):
                    np.testing.assert_array_equal(fit.index, inner_fit)
                    np.testing.assert_array_equal(valid.index, inner_valid)
                    self.assertFalse(np.intersect1d(fit.index, sealed).size)
                    self.assertFalse(np.intersect1d(valid.index, sealed).size)
                else:
                    self.assertTrue((root/'run'/'selection.json').is_file())
                    self.assertTrue((root/'run'/'finalization_state.json').is_file())
                    final_rows.extend(fit.index)
                return real_frames(family, variant, fit, valid, query, labels, seed, source)

            def source_spy(retained, labels, threads, provenance):
                np.testing.assert_array_equal(labels, 1-y)
                self.assertEqual(provenance['input_sha256'], hashes)
                self.assertFalse(provenance['competition_labels_used'])
                return source_fit(retained, labels, threads, provenance)

            with patch(MODULE+'.frames', side_effect=features), patch(MODULE+'.fit_source_model', side_effect=source_spy) as fitting:
                summary = self.run_stage(root, data, original, sha, expected_hashes=hashes)
            self.assertEqual(fitting.call_count, 1)
            self.assertEqual(set(final_rows), set(range(len(train))))
            self.assertFalse(summary['sealed_evaluated'])
            self.assertIsNone(summary['final_oof_auc'])
            frame = pd.read_csv(root/'submission.csv')
            np.testing.assert_array_equal(frame['id'], test['id'])
            self.assertTrue(frame['satisfaction'].between(0, 1).all())
            self.assertEqual(len(list(root.rglob('submission*.csv'))), 1)
            with (patch(MODULE+'.purge_source', side_effect=AssertionError('No purge')),
                  patch(MODULE+'.fit_source_model', side_effect=AssertionError('No source fit')),
                  patch(MODULE+'.fit_inner', side_effect=AssertionError('No inner fit')),
                  patch(MODULE+'.fit_outer', side_effect=AssertionError('No final fit')),
                  patch(MODULE+'.fit_cat', side_effect=AssertionError('No Cat fit'))):
                resumed = self.run_stage(root, data, original, sha)
            self.assertEqual(summary['submission_sha256'], resumed['submission_sha256'])

    def test_inner_threshold_ties_and_coarse_weight_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root/'manifest.json', {})
            write_json(root/'source.json', {})
            p = np.array([.1, .9, .2, .8])
            inner = {}
            for f, pair in stage.CANDIDATES.items():
                for i, v in enumerate(pair):
                    inner[f, v] = (p, dict(auc=.75+i*.125, best_iteration=10+i))
                    write_json(root/f'inner_{f}_{v}.json', {})
            labels = pd.Series([0, 1, 0, 1])
            lock = stage.derive_lock(root, inner, labels, CONFIG, SelectionProtocol(min_inner_gain=.125))
            self.assertEqual(lock['variants'], {f: pair[0] for f, pair in stage.CANDIDATES.items()})
            lock = stage.derive_lock(root, inner, labels, CONFIG, SelectionProtocol(min_inner_gain=.124))
            self.assertEqual(lock['variants'], {f: pair[1] for f, pair in stage.CANDIDATES.items()})
            self.assertIn(lock['cat_weight'], stage.WEIGHTS)
            self.assertFalse(lock['outer_scores_used'] or lock['sealed_scores_used'] or lock['leaderboard_used'])

    def test_partial_final_resume_and_corrupt_later_checkpoint_stop_before_fitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            original, sha = write_original(root, train)
            real = stage.fit_outer
            with patch(MODULE+'.fit_outer') as fitting:
                calls = []
                def interrupted(*args):
                    calls.append(1)
                    if len(calls) == 2:
                        raise RuntimeError('Interrupted')
                    return real(*args)
                fitting.side_effect = interrupted
                with self.assertRaisesRegex(RuntimeError, 'Interrupted'):
                    self.run_stage(root, data, original, sha)
            self.assertTrue((root/'run'/'final_lgb_0.json').is_file())
            self.assertFalse((root/'submission.csv').exists())
            with patch(MODULE+'.fit_outer', wraps=real) as fitting:
                self.run_stage(root, data, original, sha)
            self.assertEqual(fitting.call_count, CONFIG.n_splits-1)
            (root/'run'/'final_lgb_0.json').unlink()
            later = root/'run'/f'final_lgb_{CONFIG.n_splits-1}.npz'
            later.write_bytes(b'corrupt')
            with patch(MODULE+'.fit_outer', side_effect=AssertionError('No fit before validation')):
                with self.assertRaisesRegex(ValueError, 'cache identity'):
                    self.run_stage(root, data, original, sha)

    def test_data_source_runtime_lock_and_source_corruption_stop(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            original, sha = write_original(root, train)
            with patch(MODULE+'.fit_source_model', side_effect=AssertionError('No training')):
                with self.assertRaisesRegex(ValueError, 'hash differs'):
                    self.run_stage(root, data, original, 'wrong')
                with self.assertRaisesRegex(ValueError, 'Competition data'):
                    self.run_stage(root, data, original, sha, expected_hashes={})
                with self.assertRaisesRegex(ValueError, 'separate'):
                    stage.run_original_model_finalize(data, original, data/'run', root/'x.csv', CONFIG, expected_original=sha)
            self.run_stage(root, data, original, sha)
            lock_path = root/'run'/'selection.json'
            saved = lock_path.read_bytes()
            lock = stage.read_json(lock_path)
            lock['rounds']['lgb'] += 1
            write_json(lock_path, lock)
            with patch(MODULE+'.fit_outer', side_effect=AssertionError('No fit')):
                with self.assertRaisesRegex(ValueError, 'frozen inner rule'):
                    self.run_stage(root, data, original, sha)
            lock_path.write_bytes(saved)
            (root/'run'/'source_predictions.npz').write_bytes(b'corrupt')
            with patch(MODULE+'.fit_source_model', side_effect=AssertionError('No refit')):
                with self.assertRaisesRegex(ValueError, 'Source cache'):
                    self.run_stage(root, data, original, sha)
            manifest_path = root/'run'/'manifest.json'
            manifest = stage.read_json(manifest_path)
            manifest['versions']['python'] = 'different'
            write_json(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                self.run_stage(root, data, original, sha)

    def test_notebook_clean_execution_with_only_competition_and_original_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, test, hashes = write_fixture(root)
            original, sha = write_original(root, train)
            notebook = build_original_model_finalize()
            saved = {k:v for k,v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            ns = {'__name__': '__main__'}
            try:
                for k in saved:
                    del sys.modules[k]
                for c in notebook['cells']:
                    if c['cell_type'] != 'code':
                        continue
                    code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code, c['id'], 'exec'), ns)
                    if c['id'] == 'settings':
                        ns.update(DATA_OVERRIDE=data, ORIGINAL_OVERRIDE=original, EXPECTED_ORIGINAL_SHA256=sha,
                            EXPECTED_INPUT_SHA256=hashes, THREADS=1, MAX_ROUNDS=60, EARLY_STOPPING=3)
                self.assertEqual(ns['summary']['status'], 'complete')
                self.assertEqual(ns['summary']['submission_rows'], len(test))
                self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
                self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'none')
            finally:
                for k in list(sys.modules):
                    if k == 's6e10' or k.startswith('s6e10.'):
                        del sys.modules[k]
                sys.modules.update(saved)
                sys.path[:] = saved_path

    def test_inner_interruption_reuses_source_and_finished_candidate(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            original, sha = write_original(root, train)
            real = stage.fit_inner
            calls = []
            def interrupted(*args):
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError('Interrupted inner')
                return real(*args)
            with patch(MODULE+'.fit_inner', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'Interrupted inner'):
                    self.run_stage(root, data, original, sha)
            self.assertTrue((root/'run'/'source.json').is_file())
            self.assertTrue((root/'run'/f'inner_lgb_{stage.VARIANTS[0]}.json').is_file())
            with patch(MODULE+'.fit_source_model', side_effect=AssertionError('No refit')), patch(MODULE+'.fit_inner', wraps=real) as fitting:
                self.run_stage(root, data, original, sha)
            self.assertEqual(fitting.call_count, 1)

    def test_round_cap_stops_before_lock_and_final_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, _ = write_fixture(root)
            original, sha = write_original(root, train)
            real = stage.fit_inner
            def capped(*args):
                model = real(*args)
                model.evals_result_['validation']['auc'] = [.5]*CONFIG.max_rounds
                return model
            with patch(MODULE+'.fit_inner', side_effect=capped), patch(MODULE+'.fit_outer', side_effect=AssertionError('No final fitting')):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    self.run_stage(root, data, original, sha)
            self.assertFalse((root/'run'/'selection.json').exists())
            self.assertFalse((root/'submission.csv').exists())
