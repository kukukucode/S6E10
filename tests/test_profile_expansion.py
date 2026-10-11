import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from build_notebooks import build_profile_expansion_comparison
from s6e10 import profile_expansion_comparison as stage
from s6e10 import regularization_comparison as reference_stage
from s6e10.artifacts import write_json
from s6e10.models import BaselineConfig
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from s6e10.expanded_profiles import ADDED_COLUMNS, FEATURE_RECIPE, PROFILE_INPUTS, build_expanded_pair
from s6e10.distance_frequency import build_frequency_pair
from s6e10.seed_comparison import REPRESENTATION
from test_diversity_finalize import write_fixture
from test_train import training_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
MODULE = 's6e10.profile_expansion_comparison'


class ProfileExpansionTests(unittest.TestCase):
    def test_fit_only_mean_population_std_residual_known_answers(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:6].copy(), train.iloc[6:10].copy()
        fit['Flight Distance'] = [10.,10.,20.,np.nan,np.nan,30.]
        valid['Flight Distance'] = [10.,np.nan,30.,999.]
        name = PROFILE_INPUTS[0]
        fit[name] = [0.,2.,4.,6.,np.nan,np.nan]
        valid[name] = [5.,8.,9.,np.nan]
        pair = build_expanded_pair(fit,valid,test.iloc[:0],fit.satisfaction.astype(int),42)
        expected = np.array([[1.,1.,4.],[6.,0.,2.],[3.,np.sqrt(5.),6.],
                             [3.,np.sqrt(5.),np.nan]],dtype=np.float32)
        np.testing.assert_array_equal(pair['profiles'][1][list(ADDED_COLUMNS[:3])],expected)
        self.assertEqual(len(ADDED_COLUMNS),45)
        self.assertEqual(pair['profiles'][2].shape,(0,pair['control'][2].shape[1]+45))
        self.assertTrue(all(pair['profiles'][1][c].dtype == np.float32 for c in ADDED_COLUMNS))
        for baseline, expanded in zip(pair['control'],pair['profiles']):
            pd.testing.assert_frame_equal(baseline,expanded.iloc[:,:baseline.shape[1]])
        reference = build_frequency_pair(fit,valid,test.iloc[:0],fit.satisfaction.astype(int),42)[REPRESENTATION]
        for baseline, wanted in zip(pair['control'],reference):
            pd.testing.assert_frame_equal(baseline,wanted)
        fit[name] = np.nan
        missing = build_expanded_pair(fit,valid,test.iloc[:0],fit.satisfaction.astype(int),42)
        self.assertTrue(missing['profiles'][1][list(ADDED_COLUMNS[:3])].isna().all().all())

    def test_held_predictors_targets_ids_never_enter_group_statistics(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:50].copy(),train.iloc[50:60].copy()
        y = fit.satisfaction.astype(int)
        pair = build_expanded_pair(fit,valid,test,y,42)
        original = fit.copy(deep=True)
        for frame in (valid,test):
            frame[list(PROFILE_INPUTS)] = 10000.
        for frame in (fit,valid,test):
            frame['id'] = -1
            frame['satisfaction'] = False
        changed = build_expanded_pair(fit,valid,test,1-y,42)
        # Changing labels affects TE, never the predictor-only appended block.
        np.testing.assert_array_equal(pair['profiles'][0][list(ADDED_COLUMNS)],changed['profiles'][0][list(ADDED_COLUMNS)])
        mapped = list(ADDED_COLUMNS[0::3])+list(ADDED_COLUMNS[1::3])
        for before,after in zip(pair['profiles'],changed['profiles']):
            np.testing.assert_array_equal(before[mapped],after[mapped])
        fit.index = np.arange(1000,1050)
        reindexed = build_expanded_pair(fit,valid,test,y,42)
        np.testing.assert_array_equal(changed['profiles'][0][list(ADDED_COLUMNS)],reindexed['profiles'][0][list(ADDED_COLUMNS)])
        pd.testing.assert_frame_equal(fit.drop(columns=['id','satisfaction']).reset_index(drop=True),
                                     original.drop(columns=['id','satisfaction']).reset_index(drop=True))

    def test_feature_recipe_is_bound_to_manifest(self):
        manifest = stage.read(self.result/'manifest.json')
        self.assertEqual(manifest['feature_recipe'],FEATURE_RECIPE)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'run'; shutil.copytree(self.result,output)
            manifest['feature_recipe']['std'] = 'sample ddof1'
            write_json(output/'manifest.json',manifest)
            with patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fitting')),self.assertRaises(ValueError):
                stage.run_profile_expansion_comparison(self.data,output,CONFIG,reference_run=self.reference)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, cls.train, _, cls.hashes = write_fixture(cls.root)
        cls.reference = cls.root/'reference45'
        cls.result = cls.root/'result50'
        with contextlib.redirect_stdout(io.StringIO()):
            reference_stage.run_regularization_comparison(cls.data, cls.reference, CONFIG)
            original = stage.fit_lgb
            with patch(MODULE+'.fit_lgb', wraps=original) as fits:
                cls.summary = stage.run_profile_expansion_comparison(cls.data, cls.result, CONFIG, reference_run=cls.reference)
                cls.fit_variants = [call.args[3] for call in fits.call_args_list]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_parameters_identical_and_control_is_not_refitted(self):
        control = stage.profile_parameters(CONFIG, 'control')
        challenger = stage.profile_parameters(CONFIG, 'profiles')
        self.assertEqual(control, challenger)
        self.assertEqual(control['learning_rate'], .05)
        self.assertEqual(control, reference_stage.regularization_parameters(CONFIG, 'control'))
        self.assertEqual(control['device_type'], 'cpu')
        self.assertEqual(self.fit_variants, ['profiles']*12)
        for fold in range(CONFIG.n_splits):
            for phase in ('inner', 'outer'):
                for seed in stage.SEEDS:
                    name = f'{phase}_{fold}_lgb_control_seed{seed}.npz'
                    with np.load(self.result/name) as new, np.load(self.reference/name) as old:
                        for key in old.files:
                            np.testing.assert_array_equal(new[key], old[key])

    def test_equal_seed_mean_selected_column_and_pooled_score_replay(self):
        with np.load(self.result/'predictions.npz') as q:
            self.assertEqual(list(q['columns']), ['control', 'profiles', 'selected'])
            for fold in range(CONFIG.n_splits):
                predictions = q['predictions'][q['fold_id'] == fold]
                for column, variant in enumerate(stage.VARIANTS):
                    values = []
                    for seed in stage.SEEDS:
                        with np.load(self.result/f'outer_{fold}_lgb_{variant}_seed{seed}.npz') as p:
                            values.append(p['pred'])
                    np.testing.assert_array_equal(predictions[:, column], np.column_stack(values).mean(axis=1))
                lock = stage.read(self.result/f'lock_{fold}.json')
                np.testing.assert_array_equal(predictions[:, 2], predictions[:, stage.VARIANTS.index(lock['selected_variant'])])
            self.assertEqual(self.summary['pooled_auc']['selected'], roc_auc_score(q['y'], q['predictions'][:, 2]))

    def test_selection_uses_strict_inner_threshold(self):
        inner = {('lgb', f'{v}_seed{s}'): (np.array([0., 1.]), {'rounds': 7}) for v in stage.VARIANTS for s in stage.SEEDS}
        for scores, wanted in (([.8, .8], 'control'), ([.8, .80005], 'control'), ([.8, .81], 'profiles')):
            with patch(MODULE+'.roc_auc_score', side_effect=scores):
                lock = stage.derive_lock(self.result, 0, inner, np.array([0, 1]), SelectionProtocol(min_inner_gain=.0001))
            self.assertEqual(lock['selected_variant'], wanted)
            self.assertFalse(lock['outer_labels_used'] or lock['sealed_labels_used'] or lock['leaderboard_used'])

    def test_fit_boundaries_lock_order_and_standalone_no_reference(self):
        full_y = self.train.satisfaction.astype(int)
        dev, sealed = sealed_split(full_y, SelectionProtocol())
        y = full_y.iloc[dev].reset_index(drop=True)
        splits, _ = make_splits(y, CONFIG.n_splits, SelectionProtocol().outer_seed)
        fi, vi = inner_split(splits[0][0], y, 0, SelectionProtocol())
        original_fit, original_frames = stage.fit_lgb, stage.frames
        seen = []
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'run'
            def frames(family, key, train, test, labels, fit, valid, seed):
                self.assertTrue(set(train.id).isdisjoint(self.train.id.iloc[sealed]))
                self.assertTrue(set(fit).isdisjoint(valid))
                return original_frames(family, key, train, test, labels, fit, valid, seed)
            def fit(xf, yf, *args, **kwargs):
                outer = kwargs['rounds'] is not None
                seen.append(outer)
                self.assertEqual((output/'lock_0.json').exists(), outer)
                np.testing.assert_array_equal(yf, y.iloc[splits[0][0] if outer else fi])
                if outer:
                    self.assertIsNone(kwargs['xvalid']); self.assertIsNone(kwargs['yvalid'])
                else:
                    np.testing.assert_array_equal(kwargs['yvalid'], y.iloc[vi])
                return original_fit(xf, yf, *args, **kwargs)
            with patch(MODULE+'.frames', side_effect=frames), patch(MODULE+'.fit_lgb', side_effect=fit):
                result = stage.run_profile_expansion_comparison(self.data, output, CONFIG, folds=[0])
            self.assertEqual(seen, [False]*6+[True]*6)
            self.assertEqual(result['status'], 'partial')
            self.assertIsNone(result['pooled_auc'])

    def test_resume_replays_without_any_fitting(self):
        with contextlib.redirect_stdout(io.StringIO()), patch(MODULE+'.fit_lgb', side_effect=AssertionError('No fitting')):
            result = stage.run_profile_expansion_comparison(self.data, self.result, CONFIG, reference_run=self.reference)
        self.assertEqual(result['pooled_auc'], self.summary['pooled_auc'])
        self.assertEqual(result['folds'], self.summary['folds'])

    def test_reference_identity_and_late_corruption_stop_before_fitting(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for case in ('runtime', 'late', 'missing', 'config'):
                with self.subTest(case=case):
                    source = Path(tmp)/case
                    shutil.copytree(self.reference, source)
                    config = CONFIG
                    if case == 'runtime':
                        path = source/'manifest.json'; manifest = stage.read(path)
                        manifest['versions']['python'] = 'different'
                        write_json(path, manifest)
                    elif case == 'late':
                        (source/'outer_1_lgb_lambda5_seed3407.npz').write_bytes(b'corrupt')
                    elif case == 'missing':
                        (source/'outer_1_lgb_control_seed42.json').unlink()
                    else:
                        config = BaselineConfig(n_splits=2, threads=2, max_rounds=60, early_stopping=3, log_period=0)
                    with patch(MODULE+'.fit_lgb', side_effect=AssertionError('No fitting')), self.assertRaises((ValueError, FileNotFoundError)):
                        stage.run_profile_expansion_comparison(self.data, Path(tmp)/('output-'+case), config, reference_run=source)
                    self.assertFalse((Path(tmp)/('output-'+case)).exists())

    def test_later_run_corruption_checked_before_missing_candidate_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'run'; shutil.copytree(self.result, output)
            for p in output.iterdir():
                if p.name.startswith(('inner_0_', 'outer_0_', 'lock_0')) or p.stem in ('summary', 'predictions'):
                    p.unlink()
            (output/'outer_1_lgb_profiles_seed42.npz').write_bytes(b'corrupt')
            with patch(MODULE+'.fit_lgb', side_effect=AssertionError('No fitting')), self.assertRaises(ValueError):
                stage.run_profile_expansion_comparison(self.data, output, CONFIG, reference_run=self.reference)

    def test_embedded_notebook_runs_with_exact_source_without_reference(self):
        notebook = build_profile_expansion_comparison()
        self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'none')
        self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
        self.assertIn('FOLDS = None', ''.join(notebook['cells'][1]['source']))
        for c in notebook['cells']:
            if c['cell_type'] == 'code':
                compile(''.join(c['source']), c['id'], 'exec')
        self.assertIn(Path(stage.__file__).read_text(encoding='utf-8').__repr__(), ''.join(notebook['cells'][2]['source']))
        with tempfile.TemporaryDirectory() as tmp:
            working = Path(tmp)/'working'
            settings = ''.join(notebook['cells'][1]['source']).replace('/kaggle/working', working.as_posix())
            settings += f'\nDATA_OVERRIDE = {str(self.data)!r}\nFOLDS = [0]\nTHREADS = 1\nMAX_ROUNDS = 60\nEARLY_STOPPING = 3\nEXPECTED_INPUT_SHA256 = {self.hashes!r}\n'
            source = ''.join(notebook['cells'][2]['source']).replace('/kaggle/working', working.as_posix())
            program = '\n'.join(('display = lambda value: None', settings, source,
                                 ''.join(notebook['cells'][3]['source']), ''.join(notebook['cells'][4]['source'])))
            script = Path(tmp)/'run.py'; script.write_text(program, encoding='utf-8')
            result = subprocess.run([sys.executable, str(script)], cwd=tmp, capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr[-2500:])
            summary = json.loads((working/'s6e10_cpu_lgb_profile_expansion_v1/summary.json').read_text())
            self.assertEqual(summary['status'], 'partial')
            manifest = json.loads((working/'s6e10_cpu_lgb_profile_expansion_v1/manifest.json').read_text())
            self.assertEqual(manifest['source_sha256'], stage.source_fingerprint())


if __name__ == '__main__':
    unittest.main()
