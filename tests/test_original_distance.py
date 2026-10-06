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

from build_notebooks import build_original_prior
from s6e10.audit import FEATURES, fingerprint
from s6e10.original_comparison import (inner_fit, outer_fit, parameters,
                                      run_original_comparison)
from s6e10.original_distance import (SOURCE_COLUMNS, VARIANTS, build_original_pair,
                                    purged_distance_statistics, source_matches)
from s6e10.original_audit import row_keys
from test_audit import fixture
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture


def write_original(root, train):
    original = train.iloc[:40].drop(columns='id').copy()
    # Three predictor differences from every competition row; no source rows are joined.
    original['Age'] += 1000
    original['Gender'] = 'external'
    original['Customer Type'] = 'external'
    path = root / 'original.csv'
    original.to_csv(path, index=False)
    return path, fingerprint(path)


class OriginalDistanceTests(unittest.TestCase):
    def test_all_field_purge_ignores_competition_labels_and_unknown_groups_use_prior(self):
        source_keys = row_keys(np.array([[1,2],[1,2],[3,4]], dtype=np.int32))
        query_keys = row_keys(np.array([[3,4],[7,8]], dtype=np.int32))
        np.testing.assert_array_equal(source_matches(source_keys, query_keys), [False,False,True])
        np.testing.assert_array_equal(source_matches(source_keys, source_keys[:1]), [True,True,False])
        self.assertFalse(source_matches(source_keys, query_keys[:0]).any())
        query, _, _ = fixture()
        original = query.drop(columns='id').copy()
        original.loc[1, 'Gender'] = 'external'
        original.loc[[2, 3], 'Gender'] = 'external'
        original.loc[[2, 3], 'Age'] += 1000
        stats = purged_distance_statistics(original, query, progress=None)
        self.assertEqual(stats.provenance['exact_excluded_original_rows'], 1)
        self.assertEqual(stats.provenance['extra_one_field_excluded_original_rows'], 1)
        self.assertEqual(stats.provenance['retained_original_rows'], 2)
        self.assertEqual(stats.prior, .5)
        self.assertAlmostEqual(stats.means.loc[3], 50/101)
        self.assertAlmostEqual(stats.means.loc[4], 51/101)
        query['satisfaction'] = 'must not be read'
        changed = purged_distance_statistics(original, query.iloc[::-1], progress=None)
        self.assertEqual(stats.provenance, changed.provenance)
        with self.assertRaisesRegex(ValueError, 'no binary source signal'):
            purged_distance_statistics(original, original[FEATURES], progress=None)

    def test_heldout_labels_cannot_change_source_or_fit_features_and_shared_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, train, test, _ = write_fixture(root)
            source, _ = write_original(root, train)
            original = pd.read_csv(source)
            statistics = purged_distance_statistics(original, train, test, progress=None)
            fit, valid = train.iloc[:300], train.iloc[300:].copy()
            labels = fit['satisfaction'].astype(int)
            pair = build_original_pair(fit, valid, test, labels, 42, statistics)
            valid['satisfaction'] = 'unread'
            changed_test = test.copy()
            changed_test['Flight Distance'] = 99999
            other = build_original_pair(fit, valid, changed_test, labels, 42, statistics)
            for name in VARIANTS:
                pd.testing.assert_frame_equal(pair[name][0], other[name][0])
            for ref, extra in zip(pair[VARIANTS[0]], pair[VARIANTS[1]]):
                pd.testing.assert_frame_equal(ref, extra[ref.columns])
                self.assertEqual(list(extra.columns[-2:]), list(SOURCE_COLUMNS))
            np.testing.assert_array_equal(other[VARIANTS[1]][2][SOURCE_COLUMNS[1]], 0)
            np.testing.assert_allclose(other[VARIANTS[1]][2][SOURCE_COLUMNS[0]], statistics.prior)
            self.assertEqual(parameters(CONFIG, VARIANTS[0]), parameters(CONFIG, VARIANTS[1]))
            self.assertEqual(parameters(CONFIG, VARIANTS[0])['num_leaves'], 63)
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                parameters(CONFIG, 'other')

    def test_nested_lock_before_outer_fits_resume_identity_and_no_csv(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            original, sha = write_original(root, train)
            output = root / 'run'
            config = replace(CONFIG, max_rounds=150, early_stopping=3)
            events = []
            def fixed(xf, yf, cfg, rounds, variant):
                fold = len(events)//2
                self.assertTrue((output / f'lock_{fold}.json').is_file())
                self.assertTrue((output / f'inner_{fold}.npz').is_file())
                events.append(variant)
                return outer_fit(xf, yf, cfg, rounds, variant)
            with patch('s6e10.original_comparison.outer_fit', side_effect=fixed):
                pilot = run_original_comparison(data, original, output, config, folds=[0],
                                               expected_hashes=hashes, expected_original=sha, progress=None)
            self.assertEqual(pilot['status'], 'partial')
            with patch('s6e10.original_comparison.inner_fit', wraps=inner_fit) as fits:
                result = run_original_comparison(data, original, output, config,
                                                expected_hashes=hashes, expected_original=sha, progress=None)
                self.assertEqual(fits.call_count, 2)
            self.assertEqual(result['status'], 'complete')
            self.assertFalse(result['sealed_evaluated'])
            self.assertFalse(result['submission_written'])
            self.assertFalse(list(root.rglob('submission*.csv')))
            self.assertFalse(list(output.glob('*.csv')))
            manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['feature_definition']['source_provenance']['original_sha256'], sha)
            self.assertEqual(manifest['feature_definition']['source_provenance']['input_sha256'], hashes)
            self.assertEqual(manifest['model_parameters'][VARIANTS[0]], manifest['model_parameters'][VARIANTS[1]])
            self.assertEqual(result['original_source_summary_sha256'], fingerprint(output/'original_source_summary.json'))
            with patch('s6e10.original_comparison.inner_fit') as fits:
                again = run_original_comparison(data, original, output, config,
                                               expected_hashes=hashes, expected_original=sha, progress=None)
                fits.assert_not_called()
            self.assertEqual(again['selected_nested_oof_auc'], result['selected_nested_oof_auc'])
            with patch('s6e10.original_comparison.inner_fit') as fits:
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    run_original_comparison(data, original, output, replace(config, seed=2026),
                                            expected_hashes=hashes, expected_original=sha, progress=None)
                fits.assert_not_called()

    def test_bad_source_data_output_and_round_cap_stop_before_final_fitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            original, sha = write_original(root, train)
            with patch('s6e10.original_comparison.run_model_pair') as run:
                for args, kwargs in [((data, original, root/'run'), {'expected_original': '0'*64}),
                                     ((data, original, root/'run'), {'expected_original': sha, 'expected_hashes': {}}),
                                     ((data, original, data/'run'), {'expected_original': sha})]:
                    with self.assertRaises(ValueError):
                        run_original_comparison(*args, **kwargs, progress=None)
                run.assert_not_called()
            with patch('s6e10.original_comparison.outer_fit') as final:
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_original_comparison(data, original, root/'cap', replace(CONFIG, max_rounds=1),
                                            expected_hashes=hashes, expected_original=sha, progress=None)
                final.assert_not_called()
            self.assertFalse((root/'cap'/'lock_0.json').exists())

    def test_notebook_runs_standalone_pilot_with_pinned_source_and_no_csv(self):
        saved_modules = {k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        saved_path = sys.path[:]
        try:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(tmp)
                data, train, _, hashes = write_fixture(root)
                original, sha = write_original(root, train)
                namespace = {'__name__':'__main__', 'display':lambda _:None}
                for c in build_original_prior()['cells']:
                    if c['cell_type'] != 'code':
                        continue
                    code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code,c['id'],'exec'),namespace)
                    if c['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=data, ORIGINAL_OVERRIDE=original,
                            EXPECTED_INPUT_SHA256=hashes, EXPECTED_ORIGINAL_SHA256=sha,
                            THREADS=1, MAX_ROUNDS=150, EARLY_STOPPING=3, FOLDS=[0])
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertEqual(namespace['summary']['completed_folds'], 1)
                self.assertFalse(list(namespace['RUN'].glob('*.csv')))
        finally:
            for key in list(sys.modules):
                if key=='s6e10' or key.startswith('s6e10.'):
                    del sys.modules[key]
            sys.modules.update(saved_modules)
            sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
