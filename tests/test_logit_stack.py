import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from build_notebooks import build_stack_comparison
from s6e10 import stack_comparison as stage
from s6e10.artifacts import write_json, write_npz
from s6e10.audit import fingerprint
from s6e10.logit_stack import CS, StackProtocol, fit_stack, logits, stack_predict
from s6e10.models import BaselineConfig
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
STACK = StackProtocol(meta_folds=2)
MODULE = 's6e10.stack_comparison'


class MetaLearnerTests(unittest.TestCase):
    def test_clip_scaler_training_scope_polarity_and_fixed_grid(self):
        pred = np.array([[0, .2, .3], [1, .8, .7], [.1, .3, .4], [.9, .7, .6]])
        y = np.array([0, 1, 0, 1])
        model = fit_stack(pred, y, CS[0])
        np.testing.assert_allclose(model[0].mean_, logits(pred).mean(axis=0))
        before = model[0].mean_.copy()
        query = np.tile([1, 1, 1], (100, 1))
        self.assertTrue(np.isfinite(stack_predict(model, query)).all())
        np.testing.assert_array_equal(model[0].mean_, before)
        p = stack_predict(model, pred)
        self.assertGreater(p[y == 1].mean(), p[y == 0].mean())
        for invalid in (np.ones((4, 2)), np.full((4, 3), np.nan), np.full((4, 3), 1.1)):
            with self.assertRaises(ValueError):
                logits(invalid)
        with self.assertRaises(ValueError):
            fit_stack(pred, y, 100)
        with self.assertRaises(ValueError):
            fit_stack(pred, np.zeros(4), CS[0])
        with self.assertRaises(ValueError):
            StackProtocol(meta_folds=1)

    def test_C_tie_prefers_strongest_regularization_and_threshold_prefers_control(self):
        p = np.column_stack(([.2, .8, .3, .7],)*3)
        y = pd.Series([0, 1, 0, 1])
        lock = stage.derive_lock(p, y, p, y, {}, SelectionProtocol())
        self.assertEqual(lock['C'], CS[0])
        self.assertEqual(lock['selected'], 'coarse_blend')
        self.assertEqual(lock['coarse_view'], stage.VIEWS[0])
        self.assertFalse(lock['outer_labels_used'] or lock['sealed_labels_used'])

    def test_gpu_configuration_and_missing_gpu_fail_without_fallback(self):
        cpu = stage.stack_cat_parameters(CONFIG, 'CPU')
        gpu = stage.stack_cat_parameters(CONFIG, 'GPU')
        self.assertEqual(cpu['task_type'], 'CPU')
        self.assertEqual(gpu['task_type'], 'GPU')
        self.assertEqual(gpu['devices'], '0')
        self.assertEqual(gpu['border_count'], 128)
        self.assertEqual(gpu['simple_ctr'], ['Borders'])
        self.assertNotIn('counter_calc_method', gpu)
        self.assertNotIn('random_strength', gpu)
        with patch('catboost.utils.get_gpu_device_count', return_value=0), self.assertRaisesRegex(RuntimeError, 'no CPU fallback'):
            stage.compute_preflight(CONFIG, 'GPU')
        with self.assertRaises(ValueError):
            stage.stack_cat_parameters(CONFIG, 'auto')


class StackComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, cls.train, _, cls.hashes = write_fixture(cls.root)
        cls.reference = cls.root/'reference'
        with contextlib.redirect_stdout(io.StringIO()):
            cls.summary = stage.run_stack_comparison(cls.data, cls.reference, CONFIG, stack=STACK,
                                                      cat_device='CPU', expected_hashes=cls.hashes)
        cls.dev, cls.sealed = sealed_split(cls.train.satisfaction.astype(int), SelectionProtocol())
        cls.y = cls.train.satisfaction.iloc[cls.dev].astype(int).reset_index(drop=True)
        cls.splits, _ = make_splits(cls.y, CONFIG.n_splits, SelectionProtocol().outer_seed)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_stage(self, output, **kwargs):
        return stage.run_stack_comparison(self.data, output, CONFIG, stack=STACK, cat_device='CPU', **kwargs)

    def test_complete_alignment_pooled_metrics_sealed_exclusion_and_exact_resume(self):
        self.assertEqual(self.summary['status'], 'complete')
        self.assertIsNone(self.summary['partial_auc'])
        self.assertFalse(self.summary['sealed_evaluated'] or self.summary['submission_written'])
        with np.load(self.reference/'predictions.npz') as a:
            np.testing.assert_array_equal(a['ids'], self.train.id.iloc[self.dev])
            np.testing.assert_array_equal(a['y'], self.y)
            self.assertFalse(np.intersect1d(a['ids'], self.train.id.iloc[self.sealed]).size)
            self.assertTrue(np.isfinite(a['predictions']).all())
            for f, m in enumerate(self.summary['folds']):
                lock = stage.read(self.reference/f'lock_{f}.json')
                if lock['selected'] == 'coarse_blend':
                    np.testing.assert_array_equal(a['predictions'][a['fold_id'] == f, 0], a['predictions'][a['fold_id'] == f, 2])
                self.assertEqual(m['C'], lock['C'])
        self.assertFalse(list(self.reference.glob('*.csv')))
        with (contextlib.redirect_stdout(io.StringIO()), patch(MODULE+'.fit_inner', side_effect=AssertionError('No fit')),
              patch(MODULE+'.fit_outer', side_effect=AssertionError('No fit')), patch(MODULE+'.fit_cat', side_effect=AssertionError('No fit'))):
            resumed = self.run_stage(self.reference)
        self.assertEqual(self.summary['pooled_auc'], resumed['pooled_auc'])

    def test_plan_nests_round_selection_and_preprocessing_excludes_every_meta_held_row(self):
        for f, (outer_fit, outer_valid) in enumerate(self.splits):
            inner_fit, inner_valid = inner_split(outer_fit, self.y, f, SelectionProtocol())
            for scope, indices in ((0, inner_fit), (1, outer_fit)):
                nodes, held = stage.crossfit_plan(indices, self.y, f, scope, SelectionProtocol(), STACK)
                for k, (learn, valid) in enumerate(held):
                    group = nodes[k*10:(k+1)*10]
                    for tune, fixed in zip(group[::2], group[1::2]):
                        self.assertFalse(np.intersect1d(tune['fit'], valid).size)
                        self.assertFalse(np.intersect1d(tune['valid'], valid).size)
                        np.testing.assert_array_equal(np.sort(np.r_[tune['fit'], tune['valid']]), learn)
                        np.testing.assert_array_equal(fixed['fit'], learn)
                        self.assertFalse(np.intersect1d(np.r_[tune['fit'], tune['valid']], outer_valid).size)
                        if scope == 0:
                            self.assertFalse(np.intersect1d(np.r_[tune['fit'], tune['valid']], inner_valid).size)
                other_held = stage.meta_splits(indices, f, scope, STACK)
                for (a, b), (c, d) in zip(held, other_held):
                    np.testing.assert_array_equal(a, c); np.testing.assert_array_equal(b, d)
            lock = stage.read(self.reference/f'lock_{f}.json')
            nodes, _ = stage.crossfit_plan(inner_fit, self.y, f, 0, SelectionProtocol(), STACK)
            for family, key, _ in stage.MODELS:
                values = [stage.read(self.reference/(n['stem']+'.json'))['rounds'] for n in nodes
                          if n['tuning'] and n['family'] == family and n['candidate'] == key]
                self.assertEqual(lock['rounds'][f'{family}_{key}'], int(np.median(values)))

    def test_changed_meta_held_labels_leave_local_rounds_TE_and_predictions_identical(self):
        inner_fit, _ = inner_split(self.splits[0][0], self.y, 0, SelectionProtocol())
        nodes, held = stage.crossfit_plan(inner_fit, self.y, 0, 0, SelectionProtocol(), STACK)
        tune, fixed = nodes[8:10]  # Actual Cat cross features and actual CPU fits.
        changed = self.y.copy(); changed.iloc[held[0][1]] = 1-changed.iloc[held[0][1]]
        train = self.train.iloc[self.dev].reset_index(drop=True)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            results = []
            for name, labels in (('original', self.y), ('changed', changed)):
                output = Path(tmp)/name; output.mkdir()
                write_json(output/'manifest.json', {})
                state = {}
                state[tune['stem']] = stage.execute_node(output, tune, state, None, train, train.iloc[:0], labels, CONFIG, 'CPU', False)
                rounds = state[tune['stem']][1]['rounds']
                pred = stage.execute_node(output, fixed, state, rounds, train, train.iloc[:0], labels, CONFIG, 'CPU', False)[0]
                results.append((rounds, pred))
            self.assertEqual(results[0][0], results[1][0])
            np.testing.assert_array_equal(results[0][1], results[1][1])

    def test_meta_LR_receives_inner_fit_or_outer_fit_labels_only_on_replay(self):
        real = stage.fit_stack
        calls = []
        inner_fit, _ = inner_split(self.splits[0][0], self.y, 0, SelectionProtocol())
        def checked(pred, labels, C):
            calls.append(labels.index.to_numpy())
            return real(pred, labels, C)
        with patch(MODULE+'.fit_stack', side_effect=checked):
            stage.fold_walk(self.reference, 0, self.splits[0], self.train.iloc[self.dev].reset_index(drop=True),
                            self.train.iloc[:0], self.y, CONFIG, SelectionProtocol(), STACK, 'CPU', True)
        self.assertEqual(len(calls), len(CS)+1)
        for indices in calls[:-1]:
            np.testing.assert_array_equal(indices, inner_fit)
        np.testing.assert_array_equal(calls[-1], self.splits[0][0])

    def test_corruption_missing_lock_partition_runtime_and_later_fold_stop_before_new_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for case in ('corrupt', 'half', 'complete_missing', 'lock', 'partition', 'runtime', 'later', 'split', 'summary'):
                output = Path(tmp)/case; shutil.copytree(self.reference, output)
                binary = output/'meta0_1_0_cat_numeric_ratings_crosses.npz'
                if case in ('corrupt', 'later'):
                    binary.write_bytes(b'corrupt')
                    if case == 'later':
                        for p in list(output.iterdir()):
                            if p.stem.startswith(('meta0_0_', 'meta1_0_', 'inner_0_', 'outer_0_', 'lock_0', 'fold_0')):
                                p.unlink()
                        (output/'summary.json').unlink()
                elif case == 'half':
                    binary.with_suffix('.json').unlink()
                elif case == 'complete_missing':
                    binary.unlink(); binary.with_suffix('.json').unlink()
                elif case == 'lock':
                    m = stage.read(output/'lock_1.json'); m['C'] = CS[-1] if m['C'] != CS[-1] else CS[0]
                    write_json(output/'lock_1.json', m)
                elif case == 'runtime':
                    m = stage.read(output/'manifest.json'); m['versions']['python'] = 'changed'
                    write_json(output/'manifest.json', m)
                elif case == 'split':
                    (output/'split.npz').unlink()
                elif case == 'summary':
                    m = stage.read(output/'summary.json'); m['folds'][1]['C'] = -1
                    write_json(output/'summary.json', m)
                else:
                    with np.load(binary) as a: content = {k:a[k] for k in a.files}
                    content['fit_indices'][0] = -1
                    write_npz(binary, **content)
                    m = stage.read(binary.with_suffix('.json')); m['prediction_sha256'] = fingerprint(binary)
                    write_json(binary.with_suffix('.json'), m)
                with (patch(MODULE+'.fit_inner', side_effect=AssertionError('No fit')),
                      patch(MODULE+'.fit_outer', side_effect=AssertionError('No fit')),
                      patch(MODULE+'.fit_cat', side_effect=AssertionError('No fit')), self.assertRaises(ValueError)):
                    self.run_stage(output, folds=[0])

    def test_round_cap_input_hash_and_overlap_fail_before_outer_work(self):
        capped = SimpleNamespace(best_iteration_=1, evals_result_={'validation':{'auc':[.5]*CONFIG.max_rounds}},
                                 predict_proba=lambda x:np.tile([.5, .5], (len(x), 1)))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with (patch(MODULE+'.fit_inner', return_value=capped),
                  patch(MODULE+'.fit_outer', side_effect=AssertionError('No fixed fitting')),
                  patch(MODULE+'.fit_cat', side_effect=AssertionError('No Cat')), self.assertRaisesRegex(ValueError, 'round cap')):
                self.run_stage(root/'cap', folds=[0])
            self.assertFalse((root/'cap'/'lock_0.json').exists())
            with self.assertRaisesRegex(ValueError, 'Competition data'):
                self.run_stage(root/'wrong', expected_hashes={})
            with self.assertRaisesRegex(ValueError, 'separate'):
                self.run_stage(self.data/'run')

    def test_resume_only_missing_fixed_model_and_partial_summary(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'run'; shutil.copytree(self.reference, output)
            for p in list(output.iterdir()):
                if p.stem.startswith(('meta0_1_', 'meta1_1_', 'inner_1_', 'outer_1_', 'lock_1', 'fold_1')) or p.stem in ('summary', 'predictions'):
                    p.unlink()
            for suffix in ('.json', '.npz'):
                (output/('outer_0_cat_numeric_ratings_crosses'+suffix)).unlink()
                (output/('fold_0'+suffix)).unlink()
            with (patch(MODULE+'.fit_inner', side_effect=AssertionError('No tuning')),
                  patch(MODULE+'.fit_outer', side_effect=AssertionError('No LGB')),
                  patch(MODULE+'.fit_cat', wraps=stage.fit_cat) as cat):
                result = self.run_stage(output, folds=[0])
            self.assertEqual(cat.call_count, 1)
            self.assertIsNotNone(cat.call_args.args[-1])
            self.assertEqual(result['status'], 'partial')
            self.assertIsNone(result['pooled_auc'])
            self.assertIsNone(result['stack_delta'])

    def test_saved_input_resume_copies_exact_compatible_cache_without_training(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'copied'
            with (patch(MODULE+'.fit_inner', side_effect=AssertionError('No fit')),
                  patch(MODULE+'.fit_outer', side_effect=AssertionError('No fit')),
                  patch(MODULE+'.fit_cat', side_effect=AssertionError('No fit'))):
                result = self.run_stage(output, resume_run=self.reference)
            self.assertEqual(result['pooled_auc'], self.summary['pooled_auc'])
            with self.assertRaisesRegex(ValueError, 'empty'):
                self.run_stage(output, resume_run=self.reference)
            with patch(MODULE+'.compute_preflight', return_value={'cat_device':'GPU'}), self.assertRaisesRegex(ValueError, 'Resume manifest'):
                self.run_stage(Path(tmp)/'wrong-device', resume_run=self.reference)

    def test_portable_notebook_clean_namespace_cpu_execution_without_prior_outputs(self):
        notebook = build_stack_comparison()
        self.assertIn("CAT_DEVICE = 'GPU'", ''.join(notebook['cells'][1]['source']))
        self.assertTrue(notebook['metadata']['kaggle']['isGpuEnabled'])
        self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
        saved = {k:v for k,v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
        old_path = sys.path[:]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            ns = {'__name__':'__main__', 'display':lambda x:None}
            try:
                for k in saved: del sys.modules[k]
                for c in notebook['cells']:
                    if c['cell_type'] != 'code': continue
                    exec(compile(''.join(c['source']).replace('/kaggle/working', root.as_posix()), c['id'], 'exec'), ns)
                    if c['id'] == 'settings':
                        ns.update(DATA_OVERRIDE=data, EXPECTED_INPUT_SHA256=hashes, CAT_DEVICE='CPU',
                                  THREADS=1, MAX_ROUNDS=60, EARLY_STOPPING=3)
                self.assertEqual(ns['summary']['status'], 'partial')
                self.assertFalse(ns['summary']['sealed_evaluated'] or ns['summary']['submission_written'])
                self.assertFalse(list(root.glob('submission*.csv')))
            finally:
                for k in list(sys.modules):
                    if k == 's6e10' or k.startswith('s6e10.'): del sys.modules[k]
                sys.modules.update(saved); sys.path[:] = old_path
