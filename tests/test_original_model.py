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

from build_notebooks import build_original_model
from s6e10.audit import FEATURES, fingerprint
from s6e10.original_distance import purged_distance_statistics
from s6e10.original_model import (SOURCE_COLUMN, VARIANTS, build_probability_pair,
                                  fit_source_model, purge_source, source_parameters)
from s6e10.original_model_comparison import (inner_fit, outer_fit, parameters,
                                             run_original_model_comparison)
from test_audit import fixture
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture


def write_original(root, train):
    original = train.drop(columns='id').copy()
    for field in ('Gender', 'Customer Type', 'Type of Travel'):
        original[field] = 'external'
    # Source targets are deliberately different, so the tests can detect label substitution.
    original['satisfaction'] = 1-original['satisfaction'].astype(int)
    path = root/'original.csv'
    original.to_csv(path, index=False)
    return path, fingerprint(path)


class OriginalModelTests(unittest.TestCase):
    def test_purge_matches_stage35_and_never_reads_competition_labels(self):
        query, _, _ = fixture()
        original = query.drop(columns='id').copy()
        original.loc[1:, 'Gender'] = 'external'
        original.loc[2:, 'Age'] += 1000
        retained, labels, provenance = purge_source(original, query, progress=None)
        old = purged_distance_statistics(original, query, progress=None)
        for key, value in provenance.items():
            self.assertEqual(old.provenance[key], value)
        self.assertEqual(list(retained.index), [2,3])
        np.testing.assert_array_equal(labels, [0,1])
        query['satisfaction'] = 'never read'
        other, other_labels, other_provenance = purge_source(original, query.iloc[::-1], progress=None)
        pd.testing.assert_frame_equal(retained, other)
        pd.testing.assert_series_equal(labels, other_labels)
        self.assertEqual(provenance, other_provenance)
        with self.assertRaisesRegex(ValueError, 'no binary source signal'):
            purge_source(original, original[FEATURES], progress=None)

    def test_fixed_source_recipe_vocab_and_probability_feature_label_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, train, test, _ = write_fixture(root)
            path, _ = write_original(root, train)
            retained, labels, provenance = purge_source(pd.read_csv(path), train, test, progress=None)
            with patch('s6e10.original_model.lgb.LGBMClassifier.fit', autospec=True,
                       wraps=None) as fitting:
                # Inspect the exact call without depending on booster internals.
                class Model:
                    classes_ = np.array([0,1])
                    class Booster:
                        def model_to_string(self): return 'fixed-source-model'
                    booster_ = Booster()
                    def fit(self, x, y):
                        fitting(self, x, y)
                    def predict_proba(self, x):
                        return np.tile([.6,.4], (len(x),1))
                with patch('s6e10.original_model.lgb.LGBMClassifier', return_value=Model()) as constructor:
                    source = fit_source_model(retained, labels, 1, provenance)
                constructor.assert_called_once_with(**source_parameters(1))
                self.assertEqual(fitting.call_count, 1)
                self.assertEqual(fitting.call_args.kwargs, {})
                pd.testing.assert_series_equal(fitting.call_args.args[2], labels)
            self.assertEqual(source.provenance['fixed_rounds'], 500)
            self.assertEqual(source.provenance['model_parameters']['random_state'], 42)
            self.assertFalse(source.provenance['early_stopping'])
            self.assertFalse(source.provenance['validation_scoring'])
            actual = fit_source_model(retained, labels, 1, provenance)
            self.assertGreater(float(np.std(actual.predict(train))), .1)
            self.assertLess(float(np.corrcoef(actual.predict(train), train['satisfaction'])[0,1]), -.9)
            changed_labels = train.copy()
            changed_labels['satisfaction'] = 'never read'
            np.testing.assert_array_equal(actual.predict(train), actual.predict(changed_labels))
            self.assertEqual(source.transform(train)['f17'].cat.categories.tolist(), ['external'])
            self.assertTrue(source.transform(train)['f17'].isna().all())
            self.assertEqual(source.predict(train.iloc[:0]).shape, (0,))
            fit, valid = train.iloc[:300], train.iloc[300:].copy()
            fit_y = fit['satisfaction'].astype(int)
            pair = build_probability_pair(fit, valid, test, fit_y, 42, source)
            valid['satisfaction'] = 'never read'
            changed = build_probability_pair(fit, valid, test, 1-fit_y, 42, source)
            for baseline, augmented, flipped in zip(pair[VARIANTS[0]], pair[VARIANTS[1]], changed[VARIANTS[1]]):
                pd.testing.assert_frame_equal(baseline, augmented[baseline.columns])
                np.testing.assert_array_equal(augmented[SOURCE_COLUMN], flipped[SOURCE_COLUMN])
                self.assertEqual(list(augmented.columns[-1:]), [SOURCE_COLUMN])
            self.assertEqual(parameters(CONFIG, VARIANTS[0]), parameters(CONFIG, VARIANTS[1]))
            self.assertEqual(parameters(CONFIG, VARIANTS[0])['num_leaves'], 63)
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                parameters(CONFIG, 'other')

    def test_nested_lock_resume_source_identity_sealed_exclusion_and_no_csv(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            original, sha = write_original(root, train)
            output = root/'run'
            config = replace(CONFIG, max_rounds=150, early_stopping=3)
            calls = []
            def fixed(xf, yf, cfg, rounds, variant):
                self.assertTrue((output/'lock_0.json').is_file())
                self.assertTrue((output/'inner_0.npz').is_file())
                calls.append(variant)
                return outer_fit(xf, yf, cfg, rounds, variant)
            kwargs = dict(expected_hashes=hashes, expected_original=sha, progress=None)
            with patch('s6e10.original_model_comparison.outer_fit', side_effect=fixed), \
                 patch('s6e10.original_model_comparison.fit_source_model', wraps=fit_source_model) as source:
                pilot = run_original_model_comparison(data, original, output, config, folds=[0], **kwargs)
                source.assert_called_once()
            self.assertEqual(pilot['status'], 'partial')
            self.assertTrue(calls)
            with patch('s6e10.original_model_comparison.inner_fit', wraps=inner_fit) as fitting:
                result = run_original_model_comparison(data, original, output, config, **kwargs)
                self.assertEqual(fitting.call_count, 2)
            self.assertEqual(result['status'], 'complete')
            manifest = json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['feature_definition']['source_provenance']['original_sha256'], sha)
            self.assertEqual(manifest['feature_definition']['source_provenance']['input_sha256'], hashes)
            self.assertEqual(manifest['model_parameters'][VARIANTS[0]], manifest['model_parameters'][VARIANTS[1]])
            self.assertEqual(result['original_source_summary_sha256'], fingerprint(output/'original_model_summary.json'))
            with np.load(output/'split.npz') as split, np.load(output/'predictions.npz') as pred:
                self.assertEqual(len(pred['y']), len(split['development']))
                self.assertFalse(np.isin(pred['ids'], split['ids'][split['sealed']]).any())
            with patch('s6e10.original_model_comparison.inner_fit') as fitting:
                cached = run_original_model_comparison(data, original, output, config, **kwargs)
                fitting.assert_not_called()
            self.assertEqual(result['selected_nested_oof_auc'], cached['selected_nested_oof_auc'])
            self.assertFalse(result['sealed_evaluated'])
            self.assertFalse(result['submission_written'])
            self.assertFalse(list(output.glob('*.csv')))

    def test_bad_inputs_resume_and_round_cap_stop_before_inappropriate_fits(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            original, sha = write_original(root, train)
            kwargs = dict(expected_hashes=hashes, expected_original=sha, progress=None)
            orphan = root/'orphan'
            orphan.mkdir()
            (orphan/'old.txt').write_text('orphan')
            with patch('s6e10.original_model_comparison.fit_source_model') as source:
                for output, extra in [(data/'run', {}), (root/'run', {'expected_original':'0'*64}),
                                      (root/'run', {'expected_hashes':{}}), (orphan, {}),
                                      (root/'run', {'folds':[99]})]:
                    with self.assertRaises(ValueError):
                        run_original_model_comparison(data, original, output, CONFIG, **(kwargs|extra))
                source.assert_not_called()
            config = replace(CONFIG, max_rounds=150, early_stopping=3)
            output = root/'run'
            run_original_model_comparison(data, original, output, config, folds=[0], **kwargs)
            with patch('s6e10.original_model_comparison.fit_source_model') as source:
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    run_original_model_comparison(data, original, output, replace(config, seed=2026), **kwargs)
                source.assert_not_called()
            with patch('s6e10.original_model_comparison.outer_fit') as outer:
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_original_model_comparison(data, original, root/'cap', replace(config, max_rounds=1), **kwargs)
                outer.assert_not_called()
            self.assertFalse((root/'cap'/'lock_0.json').exists())

    def test_standalone_notebook_pilot_needs_only_competition_and_original(self):
        saved = {k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        saved_path = sys.path[:]
        try:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(tmp)
                data, train, _, hashes = write_fixture(root)
                original, sha = write_original(root, train)
                namespace = {'__name__':'__main__', 'display':lambda _:None}
                notebook = build_original_model()
                for c in notebook['cells']:
                    if c['cell_type'] != 'code': continue
                    exec(compile(''.join(c['source']).replace('/kaggle/working', root.as_posix()),c['id'],'exec'),namespace)
                    if c['id']=='settings':
                        self.assertIsNone(namespace['FOLDS'])
                        namespace.update(DATA_OVERRIDE=data, ORIGINAL_OVERRIDE=original,
                            EXPECTED_INPUT_SHA256=hashes, EXPECTED_ORIGINAL_SHA256=sha,
                            THREADS=1, MAX_ROUNDS=150, EARLY_STOPPING=3, FOLDS=[0])
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertEqual(namespace['summary']['completed_folds'], 1)
                self.assertFalse(list(namespace['RUN'].glob('*.csv')))
                self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'none')
                self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
        finally:
            for key in list(sys.modules):
                if key=='s6e10' or key.startswith('s6e10.'): del sys.modules[key]
            sys.modules.update(saved)
            sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
