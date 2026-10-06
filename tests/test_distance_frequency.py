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

from build_notebooks import build_distance_frequency
from s6e10.audit import fingerprint
from s6e10.artifacts import write_npz
from s6e10.distance_frequency import FREQUENCY_COLUMN, VARIANTS, build_frequency_pair
from s6e10.distance_profiles import build_profile_pair
from s6e10.frequency_comparison import EXPERIMENT, run_frequency_comparison
from s6e10.models import BaselineConfig, fit_baseline
from s6e10.nested import SelectionProtocol, fit_fixed, inner_split, sealed_split
from s6e10.paired_lgb import run_pair, select_pair
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture
from test_train import training_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
MODULE = 's6e10.paired_lgb'


class DistanceFrequencyTests(unittest.TestCase):
    def test_known_counts_missing_unknown_empty_and_unchanged_baseline(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:6].copy(), train.iloc[6:10].copy()
        fit['Flight Distance'] = [10., 10., 20., np.nan, np.nan, 30.]
        valid['Flight Distance'] = [10., np.nan, 30., 999.]
        y = fit['satisfaction'].astype(int)
        pair = build_frequency_pair(fit, valid, test.iloc[:0], y, 42)
        baseline = build_profile_pair(fit, valid, test.iloc[:0], y, 42)[VARIANTS[0]]
        for a, b, c in zip(pair[VARIANTS[0]], pair[VARIANTS[1]], baseline):
            pd.testing.assert_frame_equal(a, c)
            pd.testing.assert_frame_equal(a, b.drop(columns=FREQUENCY_COLUMN))
            self.assertEqual(str(b[FREQUENCY_COLUMN].dtype), 'float32')
        np.testing.assert_array_equal(pair[VARIANTS[1]][0][FREQUENCY_COLUMN],
                                      np.log1p([2, 2, 1, 2, 2, 1]).astype(np.float32))
        np.testing.assert_array_equal(pair[VARIANTS[1]][1][FREQUENCY_COLUMN],
                                      np.log1p([2, 2, 1, 0]).astype(np.float32))
        self.assertEqual(len(pair[VARIANTS[1]][2]), 0)

    def test_frequency_ignores_targets_heldout_statistics_and_row_index(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:50].copy(), train.iloc[50:60].copy()
        valid['Flight Distance'] = 99999.
        test['Flight Distance'] = 99999.
        y = fit['satisfaction'].astype(int)
        before = build_frequency_pair(fit, valid, test, y, 43)
        self.assertTrue((before[VARIANTS[1]][1][FREQUENCY_COLUMN] == 0).all())
        self.assertTrue((before[VARIANTS[1]][2][FREQUENCY_COLUMN] == 0).all())
        for frame in (fit, valid, test):
            frame['satisfaction'] = -1
            frame['id'] = -1
        fit.index = np.arange(1000, 1050)
        valid['Age'], test['Age'] = 9999, 9999
        after = build_frequency_pair(fit, valid, test, 1-y, 43)
        for a, b in zip(before[VARIANTS[1]], after[VARIANTS[1]]):
            np.testing.assert_array_equal(a[FREQUENCY_COLUMN], b[FREQUENCY_COLUMN])
        # Replicating held-out rows never increases fit or held-out support.
        repeated = build_frequency_pair(fit, pd.concat([valid]*4), pd.concat([test]*2), y, 43)
        np.testing.assert_array_equal(repeated[VARIANTS[1]][0][FREQUENCY_COLUMN],
                                      after[VARIANTS[1]][0][FREQUENCY_COLUMN])
        self.assertTrue((repeated[VARIANTS[1]][1][FREQUENCY_COLUMN] == 0).all())

    def test_frozen_baseline_fallback_and_invalid_selection(self):
        inner = {n: dict(auc=.7, best_iteration=i+1, hit_round_cap=False) for i, n in enumerate(VARIANTS)}
        protocol = SelectionProtocol()
        self.assertEqual(select_pair(inner, protocol, EXPERIMENT), (VARIANTS[0], 1))
        inner[VARIANTS[1]]['auc'] = .70001
        self.assertEqual(select_pair(inner, protocol, EXPERIMENT), (VARIANTS[0], 1))
        inner[VARIANTS[1]]['auc'] = .71
        self.assertEqual(select_pair(inner, protocol, EXPERIMENT), (VARIANTS[1], 2))
        for invalid in (float('nan'), float('inf')):
            inner[VARIANTS[1]]['auc'] = invalid
            with self.assertRaisesRegex(ValueError, 'invalid'):
                select_pair(inner, protocol, EXPERIMENT)
        with self.assertRaisesRegex(ValueError, 'frozen representation pair'):
            select_pair({}, protocol, EXPERIMENT)

    def test_fit_boundaries_locks_fixed_rounds_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            output, protocol = root/'run', SelectionProtocol()
            dev, sealed = sealed_split(train['satisfaction'].astype(int), protocol)
            development = train.iloc[dev].reset_index(drop=True)
            y = development['satisfaction'].astype(int)
            splits, _ = make_splits(y, CONFIG.n_splits, protocol.outer_seed)
            fit, valid = inner_split(splits[0][0], y, 0, protocol)
            calls = []
            def features(f, v, t, labels, seed):
                expected = (fit, valid) if not calls else splits[0]
                np.testing.assert_array_equal(f.index, expected[0])
                np.testing.assert_array_equal(v.index, expected[1])
                np.testing.assert_array_equal(labels, y.iloc[expected[0]])
                self.assertFalse(np.intersect1d(f['id'], train.iloc[sealed]['id']).size)
                self.assertFalse(np.intersect1d(f.index, v.index).size)
                self.assertEqual(seed, CONFIG.seed)
                self.assertEqual(len(t), 0)
                calls.append(expected)
                return build_frequency_pair(f, v, t, labels, seed)
            def selected(inner, protocol, experiment):
                return VARIANTS[1], inner[VARIANTS[1]]['best_iteration']
            def fixed(*args):
                lock = json.loads((output/'lock_0.json').read_text(encoding='utf-8'))
                self.assertFalse(lock['outer_labels_used'])
                self.assertFalse(lock['sealed_labels_used'])
                self.assertEqual(lock['selected_variant'], VARIANTS[1])
                name = VARIANTS[1] if FREQUENCY_COLUMN in args[0] else VARIANTS[0]
                self.assertEqual(len(args), 4)
                self.assertEqual(args[3], lock['inner'][name]['best_iteration'])
                return fit_fixed(*args)
            experiment = replace(EXPERIMENT, build_features=features)
            with (patch(MODULE+'.select_pair', side_effect=selected),
                  patch(MODULE+'.fit_fixed', side_effect=fixed) as fixed_mock):
                pilot = run_pair(data, output, experiment, CONFIG, folds=[0], expected_hashes=hashes)
                self.assertEqual(len(calls), 2)
                self.assertEqual(fixed_mock.call_count, 2)
                with (patch(MODULE+'.fit_baseline', side_effect=AssertionError('No refit')),
                      patch(MODULE+'.fit_fixed', side_effect=AssertionError('No refit'))):
                    resumed = run_pair(data, output, experiment, CONFIG, folds=[0])
                self.assertEqual(pilot['folds'], resumed['folds'])
            with patch(MODULE+'.select_pair', side_effect=selected):
                complete = run_frequency_comparison(data, output, CONFIG, folds=[1])
            self.assertEqual(complete['status'], 'complete')
            self.assertFalse(complete['sealed_evaluated'])
            self.assertFalse(complete['submission_written'])
            self.assertFalse(list(output.glob('*.csv')))
            with np.load(output/'predictions.npz', allow_pickle=False) as a:
                self.assertTrue(np.isfinite(a['selected_oof']).all())
                self.assertFalse(np.intersect1d(a['ids'], train.iloc[sealed]['id']).size)

    def test_bad_identity_overlap_and_round_cap_stop_before_outer_fitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            with patch(MODULE+'.fit_baseline', side_effect=AssertionError('No fitting')):
                with self.assertRaisesRegex(ValueError, 'hash differs'):
                    run_frequency_comparison(data, root/'wrong', CONFIG, expected_hashes=dict(hashes, train='bad'))
                for output in (data, data/'overwrite', root):
                    with self.assertRaisesRegex(ValueError, 'separate'):
                        run_frequency_comparison(data, output, CONFIG)
                for folds in ([], [0, 0], [2], [True]):
                    with self.assertRaisesRegex(ValueError, 'valid folds'):
                        run_frequency_comparison(data, root/'invalid', CONFIG, folds=folds)
            def capped(*args):
                model = fit_baseline(*args)
                model.evals_result_['validation']['auc'] = [.5]*CONFIG.max_rounds
                return model
            with (patch(MODULE+'.fit_baseline', side_effect=capped),
                  patch(MODULE+'.fit_fixed', side_effect=AssertionError('No outer fitting'))):
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_frequency_comparison(data, root/'cap', CONFIG, folds=[0])
            self.assertFalse((root/'cap'/'lock_0.json').exists())

    def test_cache_source_scope_partition_and_prediction_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            output = root/'run'
            run_frequency_comparison(data, output, CONFIG, folds=[0])
            paths = [output/n for n in ('lock_0.json', 'fold_0.json', 'inner_0.npz', 'fold_0.npz')]
            originals = [p.read_bytes() for p in paths]
            lock_path, meta_path, inner_path, binary = paths
            with patch(MODULE+'.fit_baseline', side_effect=AssertionError('No fitting')):
                changed = replace(EXPERIMENT, source_fingerprint=lambda: 'changed')
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    run_pair(data, output, changed, CONFIG, folds=[0])
                for key, value in (('selected_variant', 'invalid'), ('selected_rounds', 999),
                                   ('outer_labels_used', True), ('sealed_labels_used', True)):
                    lock, meta = json.loads(originals[0]), json.loads(originals[1])
                    lock[key] = value
                    lock_path.write_text(json.dumps(lock), encoding='utf-8')
                    meta['lock_sha256'] = fingerprint(lock_path)
                    meta_path.write_text(json.dumps(meta), encoding='utf-8')
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'rule/scope'):
                        run_frequency_comparison(data, output, CONFIG, folds=[0])
                    lock_path.write_bytes(originals[0]); meta_path.write_bytes(originals[1])
                inner_path.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'inner predictions'):
                    run_frequency_comparison(data, output, CONFIG, folds=[0])
                inner_path.write_bytes(originals[2])
                with np.load(inner_path, allow_pickle=False) as a:
                    arrays = {k: a[k].copy() for k in a.files}
                arrays['fit_indices'][0] = -1
                write_npz(inner_path, **arrays)
                lock, meta = json.loads(originals[0]), json.loads(originals[1])
                lock['inner_prediction_sha256'] = fingerprint(inner_path)
                lock_path.write_text(json.dumps(lock), encoding='utf-8')
                meta['lock_sha256'] = fingerprint(lock_path)
                meta_path.write_text(json.dumps(meta), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'inner partition'):
                    run_frequency_comparison(data, output, CONFIG, folds=[0])
                lock_path.write_bytes(originals[0]); meta_path.write_bytes(originals[1]); inner_path.write_bytes(originals[2])
                binary.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'outer predictions'):
                    run_frequency_comparison(data, output, CONFIG, folds=[0])

    def test_baseline_fallback_matches_existing_profile_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            from s6e10.profile_comparison import run_profile_comparison
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            protocol = SelectionProtocol(min_inner_gain=1.)
            reference = run_profile_comparison(data, root/'profiles', CONFIG, protocol, folds=[0])
            current = run_frequency_comparison(data, root/'frequency', CONFIG, protocol, folds=[0])
            # Even when stage23 selects TE, its saved inner profile candidate is
            # the unchanged baseline for this experiment.
            old = reference['folds'][0]['inner']['distance_profiles']
            new = current['folds'][0]['inner']['distance_profiles']
            self.assertEqual(old, new)
            with np.load(root/'frequency'/'fold_0.npz', allow_pickle=False) as a:
                np.testing.assert_array_equal(a['reference_pred'], a['selected_pred'])

    def test_embedded_notebook_complete_default_no_prior_inputs_or_submission(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            nb = build_distance_frequency()
            self.assertIn('FOLDS = None', ''.join(nb['cells'][1]['source']))
            saved = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                for name in saved:
                    del sys.modules[name]
                for cell in nb['cells']:
                    if cell['cell_type'] != 'code':
                        continue
                    code = ''.join(cell['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code, cell['id'], 'exec'), namespace)
                    if cell['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=data, THREADS=1, MAX_ROUNDS=60,
                                         EARLY_STOPPING=3, EXPECTED_INPUT_SHA256=hashes)
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertEqual(namespace['summary']['completed_folds'], 5)
                self.assertFalse(namespace['summary']['submission_written'])
                self.assertEqual(nb['metadata']['kaggle']['accelerator'], 'none')
                self.assertFalse(nb['metadata']['kaggle']['isInternetEnabled'])
                self.assertFalse(list(root.glob('submission*.csv')))
            finally:
                for name in list(sys.modules):
                    if name == 's6e10' or name.startswith('s6e10.'):
                        del sys.modules[name]
                sys.modules.update(saved)
                sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
