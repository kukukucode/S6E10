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

from build_notebooks import build_compound
from s6e10.compound_comparison import inner_fit, outer_fit, parameters, run_compound_comparison
from s6e10.compound_distance import COMPOUND_COLUMNS, KEY_FIELDS, VARIANTS, build_compound_pair, conditional_encoding
from s6e10.nested import SelectionProtocol, sealed_split
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture
from test_train import training_fixture


class CompoundDistanceTests(unittest.TestCase):
    def test_hierarchical_means_missing_and_unseen_fallback_without_key_collisions(self):
        fit = pd.DataFrame({'Flight Distance': [1.,1.,2.,2.,np.nan,np.nan],
                            'Class': ['a','b','a','b',None,'<MISSING>']})
        y = np.array([1,0,0,0,1,0])
        values = pd.DataFrame({'Flight Distance': [1.,1.,1.,99.,np.nan,np.nan,np.nan],
                               'Class': ['a','b','unknown','a',None,'<MISSING>','unknown']}, index=[7]*7)
        encoded = conditional_encoding(fit, y, values, 'Class')
        p1 = (1 + 100*y.mean())/102
        pn = (1 + 100*y.mean())/102
        expected = [(1+100*p1)/101, 100*p1/101, p1, y.mean(),
                    (1+100*pn)/101, 100*pn/101, pn]
        np.testing.assert_allclose(encoded, expected, rtol=1e-7)
        self.assertEqual(conditional_encoding(fit, y, values.iloc[:0], 'Class').shape, (0,))
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            conditional_encoding(fit, y, values, 'Gender')

    def test_own_label_exclusion_including_parent_and_prior_and_heldout_isolation(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:100].copy(), train.iloc[100:150].copy()
        fit['Flight Distance'] = np.arange(100) % 3
        fit['Class'] = np.where(np.arange(100)%2, 'a|b', 'a')
        fit['Type of Travel'] = np.where(np.arange(100)%2, 'c', 'b|c')
        y = fit['satisfaction'].astype(int).to_numpy()
        pair = build_compound_pair(fit, valid, test, y, 42)
        for row in (0, 37, 99):
            flipped = y.copy()
            flipped[row] = 1-flipped[row]
            changed = build_compound_pair(fit, valid, test, flipped, 42)
            np.testing.assert_array_equal(pair[VARIANTS[1]][0].iloc[row][list(COMPOUND_COLUMNS)].to_numpy(),
                changed[VARIANTS[1]][0].iloc[row][list(COMPOUND_COLUMNS)].to_numpy())
        valid['satisfaction'] = 'never read'
        other_test = test.copy()
        other_test['Flight Distance'] = 99999
        other = build_compound_pair(fit, valid, other_test, y, 42)
        for name in VARIANTS:
            pd.testing.assert_frame_equal(pair[name][0], other[name][0])
            pd.testing.assert_frame_equal(pair[name][1], other[name][1])
        for ref, extra in zip(pair[VARIANTS[0]], pair[VARIANTS[1]]):
            pd.testing.assert_frame_equal(ref, extra[ref.columns])
            self.assertEqual(list(extra.columns[-2:]), list(COMPOUND_COLUMNS))
        self.assertEqual(parameters(CONFIG, VARIANTS[0]), parameters(CONFIG, VARIANTS[1]))
        self.assertEqual(parameters(CONFIG, VARIANTS[0])['num_leaves'], 63)
        with self.assertRaisesRegex(ValueError, 'aligned'):
            build_compound_pair(fit, valid, test, y[:-1], 42)

    def test_nested_lock_before_outer_fit_sealed_exclusion_and_checked_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, train, _, hashes = write_fixture(root)
            output = root/'run'
            config = replace(CONFIG, max_rounds=150)
            _, sealed = sealed_split(train['satisfaction'].astype(int), SelectionProtocol())
            sealed_ids = set(train.iloc[sealed]['id'])
            from s6e10.compound_distance import build_compound_pair as original_build
            def checked_features(fit, valid, test, y, seed):
                self.assertFalse(set(fit['id']) & sealed_ids)
                self.assertFalse(set(valid['id']) & sealed_ids)
                return original_build(fit, valid, test, y, seed)
            def fixed(xf, yf, cfg, rounds, variant):
                self.assertTrue((output/'lock_0.json').is_file())
                self.assertTrue((output/'inner_0.npz').is_file())
                return outer_fit(xf, yf, cfg, rounds, variant)
            with patch('s6e10.compound_comparison.outer_fit', side_effect=fixed), \
                 patch('s6e10.compound_comparison.build_compound_pair', side_effect=checked_features):
                pilot = run_compound_comparison(data, output, config, folds=[0], expected_hashes=hashes)
            self.assertEqual(pilot['status'], 'partial')
            with patch('s6e10.compound_comparison.inner_fit', wraps=inner_fit) as fits:
                result = run_compound_comparison(data, output, config, expected_hashes=hashes)
                self.assertEqual(fits.call_count, 2)
            self.assertEqual(result['status'], 'complete')
            with patch('s6e10.compound_comparison.inner_fit') as fits:
                again = run_compound_comparison(data, output, config, expected_hashes=hashes)
                fits.assert_not_called()
            self.assertEqual(again['selected_nested_oof_auc'], result['selected_nested_oof_auc'])
            self.assertFalse(result['sealed_evaluated'])
            self.assertFalse(result['submission_written'])
            self.assertFalse(list(output.glob('*.csv')))
            manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['feature_definition']['compound_keys'], [['Flight Distance', f] for f in KEY_FIELDS])
            self.assertEqual(manifest['model_parameters'][VARIANTS[0]], manifest['model_parameters'][VARIANTS[1]])
            with patch('s6e10.compound_comparison.inner_fit') as fits:
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    run_compound_comparison(data, output, replace(config, seed=2026), expected_hashes=hashes)
                fits.assert_not_called()

    def test_bad_identity_output_or_round_cap_stops_before_outer_fits(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            with patch('s6e10.compound_comparison.inner_fit') as fitting:
                for output, hashes in ((root/'bad', {}), (data/'run', None)):
                    with self.assertRaises(ValueError):
                        run_compound_comparison(data, output, CONFIG, expected_hashes=hashes)
                fitting.assert_not_called()
            with patch('s6e10.compound_comparison.outer_fit') as final:
                with self.assertRaisesRegex(ValueError, 'round cap'):
                    run_compound_comparison(data, root/'cap', replace(CONFIG, max_rounds=1))
                final.assert_not_called()
            self.assertFalse((root/'cap'/'lock_0.json').exists())

    def test_notebook_standalone_cpu_pilot_and_no_external_input_or_csv(self):
        saved_modules = {k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        saved_path = sys.path[:]
        try:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(tmp)
                data, _, _, hashes = write_fixture(root)
                namespace = {'__name__':'__main__', 'display':lambda _:None}
                for c in build_compound()['cells']:
                    if c['cell_type'] != 'code':
                        continue
                    code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code,c['id'],'exec'),namespace)
                    if c['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=data, EXPECTED_INPUT_SHA256=hashes,
                            THREADS=1, MAX_ROUNDS=150, EARLY_STOPPING=3)
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertEqual(namespace['summary']['completed_folds'], 1)
                self.assertFalse(list(namespace['RUN'].glob('*.csv')))
                self.assertNotIn('ORIGINAL_OVERRIDE', namespace)
        finally:
            for key in list(sys.modules):
                if key=='s6e10' or key.startswith('s6e10.'):
                    del sys.modules[key]
            sys.modules.update(saved_modules)
            sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
