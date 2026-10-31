import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from build_notebooks import (ARCHIVE_NOTEBOOK_ROOT, NOTEBOOK_ROOT, build, build_blend_finalize, build_catboost, build_cat_finalize, build_delays, build_diagnostics, build_distances, build_diversity, build_interactions,
                             build_distance_te, build_xgb_distance_te, build_nested, build_sealed, build_training)
from test_audit import fixture


class NotebookTests(unittest.TestCase):
    def test_diagnostics_preflight_stops_missing_output_without_training(self):
        from test_diversity_finalize import write_fixture
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            notebook = build_diagnostics()
            code_ids = [c['id'] for c in notebook['cells'] if c['cell_type'] == 'code']
            self.assertLess(code_ids.index('preflight'), code_ids.index('diagnostics'))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    for c in notebook['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                        if c['id'] == 'preflight':
                            with self.assertRaisesRegex(FileNotFoundError, '保存版のOutputタブ'):
                                exec(compile(code, c['id'], 'exec'), namespace)
                            break
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=data, OOF_RUN=root / 'missing_output')
                self.assertNotIn('summary', namespace)
                self.assertFalse(namespace['OUTPUT'].exists())
                for name in ('models', 'train', 'nested', 'diversity', 'catboost_comparison'):
                    self.assertNotIn(f's6e10.{name}', sys.modules)
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path

    def test_notebook_directory_and_readme_links(self):
        import re
        from build_notebooks import ROOT
        self.assertEqual(NOTEBOOK_ROOT, ROOT / 'notebooks')
        self.assertEqual(ARCHIVE_NOTEBOOK_ROOT, NOTEBOOK_ROOT / 'archive')
        self.assertEqual({p.name for p in NOTEBOOK_ROOT.glob('*.ipynb')}, {
            '58_CPU_TabM_Seed_Ensemble_Core.ipynb',
            '59_GPU_TabM_Seed_Selection_Finalize.ipynb',
            '66_GPU_RealMLP_Resource_Pilot.ipynb',
            '67_GPU_RealMLP_Fixed_Submission_PoC.ipynb',
            '69_GPU_Integrated_Methods.ipynb',
            '70_GPU_TabR_Resource_Pilot.ipynb',
            '71_GPU_TabR_Performance_Finalize.ipynb',
            '72_GPU_RealMLP_Short_Recipe_PoC.ipynb',
            '73_GPU_QFT_Resource_Pilot.ipynb',
            '74_GPU_QFT_Single_Model_Assessment.ipynb',
            '75_GPU_Auxiliary_RealMLP_Resource_Pilot.ipynb',
            '76_GPU_Priority_RealMLP_Batch.ipynb',
            '77_GPU_Soft_Label_Trees.ipynb',
            '78_CPU_Priority_Batch_Artifact_Audit.ipynb',
            '79_GPU_TabICLv2_Resource_Pilot.ipynb',
            '80_GPU_TabICLv2_Fixed_Submission.ipynb',
            '81_GPU_Deep_Regularized_XGB.ipynb',
            '82_CPU_Audited_Submission_Files.ipynb',
        })
        archived = list(ARCHIVE_NOTEBOOK_ROOT.glob('*.ipynb'))
        self.assertEqual(sorted(int(p.name.split('_', 1)[0]) for p in archived), list(range(1, 58)))
        self.assertEqual(len(list(NOTEBOOK_ROOT.rglob('*.ipynb'))), 75)
        self.assertFalse(list(ROOT.glob('*.ipynb')))
        for target in re.findall(r'\]\((notebooks/[^)]+)\)', (ROOT / 'README.md').read_text(encoding='utf-8')):
            self.assertTrue((ROOT / target).is_file(), target)

    def test_standalone_tabr_performance_notebook_frozen_bundle(self):
        #71 is an authored standalone notebook; its embedded source is canonical.
        import ast
        import hashlib
        import json
        notebook = json.loads((NOTEBOOK_ROOT / '71_GPU_TabR_Performance_Finalize.ipynb').read_text(encoding='utf-8'))
        cells = {c['id']: c for c in notebook['cells']}
        for c in notebook['cells']:
            if c['cell_type'] == 'code':
                compile(''.join(c['source']), c['id'], 'exec')
                self.assertIsNone(c['execution_count'])
                self.assertEqual(c['outputs'], [])
        self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
        self.assertTrue(notebook['metadata']['kaggle']['isGpuEnabled'])
        modules = {}
        for node in ast.parse(''.join(cells['source']['source'])).body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if isinstance(call.func, ast.Attribute) and call.func.attr == 'write_text':
                    target = call.func.value
                    if isinstance(target, ast.BinOp) and isinstance(target.right, ast.Constant):
                        name = target.right.value
                        if name != '__init__.py': modules[name] = ast.literal_eval(call.args[0])
        self.assertEqual(list(modules), ['audit.py', 'artifacts.py', 'data.py', 'tabr_model.py', 'tabr_pilot.py', 'performance.py'])
        h = hashlib.sha256()
        for name, source in modules.items():
            compile(source, name, 'exec')
            h.update(name.encode()); h.update(source.encode())
        preflight = ast.parse(''.join(cells['preflight']['source']))
        plan = ast.literal_eval(next(n.value for n in preflight.body if isinstance(n, ast.Assign)
                                    and any(isinstance(t, ast.Name) and t.id == 'PLAN' for t in n.targets)))
        self.assertEqual(h.hexdigest(), plan['source_sha256'])
        self.assertEqual(plan['recipe']['tabr_weight'], .1)
        self.assertEqual(plan['recipe']['memory_rows'], 16384)
        self.assertFalse(plan['automatic_submission'])

    def test_diagnostics_notebook_clean_execution_without_training_imports(self):
        from test_diversity_finalize import write_fixture
        from s6e10.catboost_comparison import run_cat_comparison
        from s6e10.models import BaselineConfig

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, _ = write_fixture(root)
            prior = root / 'input' / 'comparison'
            config = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
            with contextlib.redirect_stdout(io.StringIO()):
                run_cat_comparison(data, prior, config)
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                for key in saved_modules:
                    del sys.modules[key]
                with contextlib.redirect_stdout(io.StringIO()):
                    for c in build_diagnostics()['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=data, OOF_RUN=prior)
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertEqual(len(namespace['summary']['overall']), 5)
                self.assertFalse(namespace['summary']['training_performed'])
                for name in ('models', 'train', 'nested', 'diversity', 'catboost_comparison'):
                    self.assertNotIn(f's6e10.{name}', sys.modules)
                self.assertFalse((root / 'submission.csv').exists())
                self.assertEqual(build_diagnostics()['metadata']['kaggle']['accelerator'], 'none')
                self.assertFalse(build_diagnostics()['metadata']['kaggle']['isInternetEnabled'])
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path

    def test_interactions_notebook_clean_execution(self):
        self.check_feature_notebook(build_interactions)

    def test_delays_notebook_clean_execution(self):
        self.check_feature_notebook(build_delays)

    def test_distances_notebook_clean_execution(self):
        self.check_feature_notebook(build_distances)

    def test_distance_te_notebook_clean_execution(self):
        self.check_feature_notebook(build_distance_te)

    def test_xgb_distance_te_notebook_clean_execution(self):
        self.check_feature_notebook(build_xgb_distance_te)

    def test_distance_te_preflight_rejects_missing_or_changed_input_before_training(self):
        from test_diversity_finalize import write_fixture
        for missing, builder in ((m, b) for m in (False, True) for b in (build_distance_te, build_xgb_distance_te)):
            with self.subTest(missing=missing, builder=builder.__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data, _, _, hashes = write_fixture(root)
                saved = {k: v for k, v in sys.modules.items()
                         if k == 's6e10' or k.startswith('s6e10.')}
                saved_path = sys.path[:]
                namespace = {'__name__': '__main__'}
                try:
                    for key in saved:
                        del sys.modules[key]
                    for c in builder()['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                        if c['id'] == 'preflight':
                            error = FileNotFoundError if missing else ValueError
                            with self.assertRaises(error):
                                exec(compile(code, c['id'], 'exec'), namespace)
                            break
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=root / 'missing' if missing else data,
                                             EXPECTED_INPUT_SHA256=dict(hashes, train='changed'))
                    self.assertNotIn('summary', namespace)
                    self.assertFalse(namespace['RUN'].exists())
                    for name in ('models', 'nested', 'distance_te_comparison', 'xgb_distance_te_comparison'):
                        self.assertNotIn(f's6e10.{name}', sys.modules)
                finally:
                    for key in list(sys.modules):
                        if key == 's6e10' or key.startswith('s6e10.'):
                            del sys.modules[key]
                    sys.modules.update(saved)
                    sys.path[:] = saved_path

    def check_feature_notebook(self, builder):
        from test_train import training_fixture

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'input' / 'competition'
            data.mkdir(parents=True)
            train, test, sample = training_fixture()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                for key in saved_modules:
                    del sys.modules[key]
                with contextlib.redirect_stdout(io.StringIO()):
                    for c in builder()['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=data, THREADS=1, MAX_ROUNDS=60, EARLY_STOPPING=3)
                            if 'EXPECTED_INPUT_SHA256' in namespace:
                                from s6e10.audit import fingerprint
                                namespace['EXPECTED_INPUT_SHA256'] = {
                                    name: fingerprint(data / f'{name}.csv')
                                    for name in ('train', 'test', 'sample_submission')}
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertFalse((root / 'submission.csv').exists())
                self.assertFalse(namespace['summary']['sealed_evaluated'])
                self.assertEqual(builder()['metadata']['kaggle']['accelerator'], 'none')
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path

    def test_catboost_finalize_notebook_needs_only_competition_input(self):
        from test_train import training_fixture
        from s6e10.audit import fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'input' / 'competition'
            data.mkdir(parents=True)
            train, test, sample = training_fixture()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            hashes = {name: fingerprint(data / f'{name}.csv') for name in ('train', 'test', 'sample_submission')}
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__'}
            try:
                for key in saved_modules:
                    del sys.modules[key]
                with contextlib.redirect_stdout(io.StringIO()):
                    for c in build_cat_finalize()['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=data, THREADS=1, MAX_ROUNDS=60,
                                             EARLY_STOPPING=3, EXPECTED_INPUT_SHA256=hashes)
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertTrue((root / 'submission.csv').is_file())
                self.assertTrue((root / 'submission_base.csv').is_file())
                self.assertFalse(namespace['summary']['sealed_evaluated'])
                self.assertNotIn('FOLDS', namespace)
                self.assertNotIn('PRIOR_BASE_RUN', namespace)
                self.assertEqual(build_cat_finalize()['metadata']['kaggle']['accelerator'], 'none')
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path

    def test_catboost_notebook_clean_execution_without_prior_output(self):
        from test_train import training_fixture

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'input' / 'competition'
            data.mkdir(parents=True)
            train, test, sample = training_fixture()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                for key in saved_modules:
                    del sys.modules[key]
                with contextlib.redirect_stdout(io.StringIO()):
                    for c in build_catboost()['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=data, THREADS=1, MAX_ROUNDS=60, EARLY_STOPPING=3)
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertIsNone(namespace['prior'])
                self.assertFalse((root / 'submission.csv').exists())
                self.assertFalse(namespace['summary']['sealed_evaluated'])
                self.assertEqual(build_catboost()['metadata']['kaggle']['accelerator'], 'none')
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path

    def test_blend_finalize_notebook_needs_only_competition_input(self):
        from test_train import training_fixture
        from s6e10.audit import fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'input' / 'competition'
            data.mkdir(parents=True)
            train, test, sample = training_fixture()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            hashes = {name: fingerprint(data / f'{name}.csv') for name in ('train', 'test', 'sample_submission')}
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__'}
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    for c in build_blend_finalize()['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=data, THREADS=1, MAX_ROUNDS=60,
                                             EARLY_STOPPING=3, EXPECTED_INPUT_SHA256=hashes)
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertTrue((root / 'submission.csv').is_file())
                self.assertFalse(namespace['summary']['sealed_evaluated'])
                self.assertFalse('FOLDS' in namespace)
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path

    def test_diversity_notebook_clean_execution(self):
        from test_train import training_fixture

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'input' / 'competition'
            data.mkdir(parents=True)
            train, test, sample = training_fixture()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    for c in build_diversity()['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=data, THREADS=1, MAX_ROUNDS=60, EARLY_STOPPING=3)
                self.assertEqual(namespace['summary']['status'], 'partial')
                self.assertFalse((root / 'submission.csv').exists())
                self.assertFalse(namespace['summary']['sealed_evaluated'])
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path

    def test_nested_to_sealed_notebooks_execute_with_prior_output_input(self):
        from test_train import training_fixture

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'input' / 'competition'
            data.mkdir(parents=True)
            train, test, sample = training_fixture()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    for i, notebook in enumerate((build_nested(), build_sealed())):
                        stage_root = root if i == 0 else root / 'next_session'
                        if i == 1:
                            next_data = stage_root / 'input' / 'competition'
                            next_data.mkdir(parents=True)
                            for p in data.glob('*.csv'):
                                shutil.copy2(p, next_data / p.name)
                            shutil.copytree(namespace['RUN'], stage_root / 'input' / 'prior_output')
                        for c in notebook['cells']:
                            if c['cell_type'] != 'code':
                                continue
                            code = ''.join(c['source']).replace('/kaggle/working', stage_root.as_posix())
                            # Preserve embedded module defaults so source hashes survive session changes.
                            if c['id'] != 'source':
                                code = code.replace('/kaggle/input', (stage_root / 'input').as_posix())
                            exec(compile(code, c['id'], 'exec'), namespace)
                            if c['id'] == 'settings':
                                namespace.update(FOLDS=None, THREADS=1, MAX_ROUNDS=30, EARLY_STOPPING=3)
                                namespace['DATA_OVERRIDE'] = stage_root / 'input' / 'competition'
                        if 'summary' in namespace and 'reference' not in namespace:
                            self.assertFalse(namespace['summary']['sealed_evaluated'])
                            self.assertFalse((root / 'submission.csv').exists())
                self.assertTrue((root / 'next_session' / 'submission.csv').is_file())
                self.assertFalse(namespace['selection']['sealed_scores_used'])
                self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'none')
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path

    def test_embedded_notebook_runs_without_repository_imports(self):
        notebook = build()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'input' / 'competition'
            data.mkdir(parents=True)
            train, test, sample = fixture()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            # Isolate imports so this tests the emitted code, not the local package.
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            for key in saved_modules:
                del sys.modules[key]
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__'}
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    for c in notebook['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source'])
                        code = code.replace('/kaggle/working', root.as_posix())
                        code = code.replace('/kaggle/input', (root / 'input').as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                self.assertTrue((root / 's6e10_audit' / 'audit.json').is_file())
                self.assertEqual(namespace['report']['target']['positive_rate'], 0.5)
                self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'none')
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path

    def test_training_notebook_clean_execution_exports_only_complete_run(self):
        from test_train import training_fixture

        notebook = build_training()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'input' / 'competition'
            data.mkdir(parents=True)
            train, test, sample = training_fixture()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            saved_modules = {k: v for k, v in sys.modules.items()
                             if k == 's6e10' or k.startswith('s6e10.')}
            for key in saved_modules:
                del sys.modules[key]
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__', 'display': lambda value: None}
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    for c in notebook['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source'])
                        code = code.replace('/kaggle/working', root.as_posix())
                        code = code.replace('/kaggle/input', (root / 'input').as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(THREADS=1, MAX_ROUNDS=30, EARLY_STOPPING=3)
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertTrue((root / 'submission.csv').is_file())
                self.assertEqual(namespace['summary']['device'], 'cpu')
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved_modules)
                sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
