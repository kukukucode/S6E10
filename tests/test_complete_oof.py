import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

from build_notebooks import build_complete_oof, build_diagnostics
from test_diversity_finalize import write_fixture


class CompleteOOFTests(unittest.TestCase):
    @contextlib.contextmanager
    def isolated_package(self):
        saved = {k: v for k, v in sys.modules.items()
                 if k == 's6e10' or k.startswith('s6e10.')}
        saved_path = sys.path[:]
        try:
            for key in saved:
                del sys.modules[key]
            yield
        finally:
            for key in list(sys.modules):
                if key == 's6e10' or key.startswith('s6e10.'):
                    del sys.modules[key]
            sys.modules.update(saved)
            sys.path[:] = saved_path

    def execute(self, root, data, hashes, stop_at_preflight=False):
        namespace = {'__name__': '__main__', 'display': lambda value: None}
        for c in build_complete_oof()['cells']:
            if c['cell_type'] != 'code':
                continue
            code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
            exec(compile(code, c['id'], 'exec'), namespace)
            if c['id'] == 'settings':
                self.assertIsNone(namespace['FOLDS'])
                self.assertEqual((namespace['THREADS'], namespace['MAX_ROUNDS'], namespace['EARLY_STOPPING']),
                                 (4, 5000, 100))
                self.assertNotIn('PRIOR_BASE_RUN', namespace)
                if data is not None:
                    namespace.update(DATA_OVERRIDE=data)
                if hashes is not None:
                    namespace.update(EXPECTED_INPUT_SHA256=hashes)
                namespace.update(THREADS=1, MAX_ROUNDS=60, EARLY_STOPPING=3)
            if stop_at_preflight and c['id'] == 'preflight':
                break
        return namespace

    def test_full_five_fold_output_passes_diagnostics_without_prior_or_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            # A broken old same-session base must never be imported by this entry point.
            old = root / 's6e10_cpu_diversity_v1'
            old.mkdir()
            (old / 'manifest.json').write_text('{}')
            with self.isolated_package(), contextlib.redirect_stdout(io.StringIO()):
                namespace = self.execute(root, data, hashes)
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertEqual(namespace['summary']['completed_folds'], 5)
                self.assertTrue(namespace['handoff']['files_complete'])
                self.assertFalse(namespace['summary']['sealed_evaluated'])
                self.assertTrue(all((namespace['RUN'] / f'fold_{f}.npz').is_file() for f in range(5)))
                prior = namespace['RUN']
                # Run the real next Notebook, including all provenance verification.
                for c in build_diagnostics()['cells']:
                    if c['cell_type'] != 'code':
                        continue
                    code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                    exec(compile(code, c['id'], 'exec'), namespace)
                    if c['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=data, OOF_RUN=prior)
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertFalse(namespace['summary']['training_performed'])
                self.assertEqual(len(namespace['summary']['overall']), 5)
                self.assertFalse(list(root.rglob('submission*.csv')))
            self.assertEqual(build_complete_oof()['metadata']['kaggle']['accelerator'], 'none')
            self.assertFalse(build_complete_oof()['metadata']['kaggle']['isInternetEnabled'])

    def test_wrong_hash_stops_before_training_modules_are_imported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _, hashes = write_fixture(root)
            with self.isolated_package(), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'No training started'):
                    self.execute(root, data, dict(hashes, train='wrong'))
                for name in ('models', 'diversity', 'catboost_comparison'):
                    self.assertNotIn(f's6e10.{name}', sys.modules)
                self.assertFalse((root / 's6e10_cpu_catboost_complete_v1').exists())

    def test_missing_competition_input_stops_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.isolated_package(), contextlib.redirect_stdout(io.StringIO()):
                # Explicit empty folder avoids accidentally discovering real Kaggle inputs.
                with self.assertRaises(FileNotFoundError):
                    self.execute(root, root / 'missing', None)
                self.assertNotIn('s6e10.catboost_comparison', sys.modules)
                self.assertFalse((root / 's6e10_cpu_catboost_complete_v1').exists())


if __name__ == '__main__':
    unittest.main()
