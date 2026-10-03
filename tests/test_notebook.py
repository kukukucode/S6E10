import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

from build_notebooks import build, build_training
from test_audit import fixture


class NotebookTests(unittest.TestCase):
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
