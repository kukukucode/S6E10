import contextlib
import io
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from build_notebooks import build_recover_te_oof
from s6e10.audit import fingerprint
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.cat_te_blend import run_cat_te_blend
from s6e10.distance_te_comparison import run_distance_te
from s6e10.models import BaselineConfig
from s6e10.recover_te_oof import prepare_recovery, run_recovery
from test_diversity_finalize import write_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3)
MODULE = 's6e10.recover_te_oof'


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, _, _, cls.hashes = write_fixture(cls.root)
        cls.reference = cls.root/'stage13'
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data, cls.reference, CONFIG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_missing_invalid_reference_and_overlapping_outputs_do_not_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with (patch(MODULE+'.xgb.run_xgb_distance_te', side_effect=AssertionError('No XGB fit')),
                  patch(MODULE+'.cat.run_cat_distance_te', side_effect=AssertionError('No Cat fit'))):
                for ref, error in ((None, FileNotFoundError), (root/'missing', ValueError)):
                    with self.assertRaises(error):
                        run_recovery(self.data, ref, root/'xgb', root/'cat', CONFIG)
                with self.assertRaisesRegex(ValueError, 'identity differs'):
                    run_recovery(self.data, self.reference, root/'xgb', root/'cat', replace(CONFIG, seed=43))
                with self.assertRaisesRegex(ValueError, 'separate'):
                    run_recovery(self.data, self.reference, root/'nested', root/'nested'/'cat', CONFIG)
                with self.assertRaisesRegex(ValueError, 'valid folds'):
                    run_recovery(self.data, self.reference, root/'xgb', root/'cat', CONFIG, folds=[9])
            self.assertFalse(list(root.iterdir()))

    def test_cat_preflight_failure_precedes_any_xgb_training(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with (patch(MODULE+'.cat.load_raw_reference', side_effect=ValueError('Cat mismatch')),
                  patch(MODULE+'.xgb.run_xgb_distance_te', side_effect=AssertionError('No XGB fit'))):
                with self.assertRaisesRegex(ValueError, 'Cat mismatch'):
                    run_recovery(self.data, self.reference, root/'xgb', root/'cat', CONFIG)
            self.assertFalse(list(root.iterdir()))

    def test_recovery_consumable_by_stage20_raw_reuse_exact_resume_no_lgb_or_csv(self):
        before = {p.relative_to(self.reference): fingerprint(p) for p in self.reference.rglob('*') if p.is_file()}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            xout, cout = root/'stage16', root/'stage19'
            with (patch('s6e10.diversity.fit_baseline', side_effect=AssertionError('No LGB fit')),
                  patch('s6e10.models.fit_baseline', side_effect=AssertionError('No LGB fit'))):
                summary = run_recovery(self.data, self.reference, xout, cout, CONFIG)
            self.assertEqual(summary['status'], 'complete')
            self.assertTrue(summary['xgb']['raw_reference_reused'])
            self.assertTrue(summary['cat']['raw_outer_reference_reused'])
            self.assertFalse(summary['cat']['raw_inner_reference_reused'])
            with (patch('s6e10.xgb_distance_te_comparison.fit_xgb', side_effect=AssertionError('No refitting')),
                  patch('s6e10.cat_distance_te_comparison.fit_cat', side_effect=AssertionError('No refitting'))):
                resumed = run_recovery(self.data, self.reference, xout, cout, CONFIG)
            for name in ('xgb', 'cat'):
                self.assertEqual(summary[name]['folds'], resumed[name]['folds'])
            lout = root/'stage14'
            run_distance_te(self.data, lout, CONFIG)
            result = run_cat_te_blend(self.data, self.reference, lout, xout, cout, root/'stage20')
            self.assertEqual(len(result['folds']), CONFIG.n_splits)
            self.assertFalse(list(root.rglob('*.csv')))
            self.assertFalse(summary['sealed_evaluated'])
        self.assertEqual(before, {p.relative_to(self.reference): fingerprint(p)
                                 for p in self.reference.rglob('*') if p.is_file()})

    def test_self_contained_notebook_clean_session_full_folds_and_saved_output_instruction(self):
        notebook = build_recover_te_oof()
        self.assertIn('Save Version → Save & Run All', ''.join(notebook['cells'][0]['source']))
        self.assertIn('FOLDS = None', ''.join(notebook['cells'][1]['source']))
        self.assertEqual(notebook['metadata']['kaggle']['accelerator'], 'none')
        self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            saved = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
            saved_path = sys.path[:]
            namespace = {'__name__': '__main__'}
            try:
                for key in saved:
                    del sys.modules[key]
                for cell in notebook['cells']:
                    if cell['cell_type'] != 'code':
                        continue
                    code = ''.join(cell['source'])
                    if cell['id'] == 'source':
                        # Keep embedded producer text byte-identical for checked source hashes.
                        code = code.replace("PACKAGE = Path('/kaggle/working/s6e10')",
                            f'PACKAGE = Path({str(root/"s6e10")!r})')
                        code = code.replace("if '/kaggle/working' not in sys.path: sys.path.insert(0, '/kaggle/working')",
                            f'sys.path.insert(0, {str(root)!r})')
                    exec(compile(code, cell['id'], 'exec'), namespace)
                    if cell['id'] == 'settings':
                        namespace.update(DATA_OVERRIDE=self.data, REFERENCE_RUN=self.reference,
                            EXPECTED_INPUT_SHA256=self.hashes, N_SPLITS=2, THREADS=1, MAX_ROUNDS=60,
                            EARLY_STOPPING=3, XGB_RUN=root/'stage16', CAT_RUN=root/'stage19')
                self.assertEqual(namespace['summary']['status'], 'complete')
                self.assertFalse(list(root.rglob('*.csv')))
                self.assertTrue((root/'stage16'/'predictions.npz').is_file())
                self.assertTrue((root/'stage19'/'predictions.npz').is_file())
            finally:
                for key in list(sys.modules):
                    if key == 's6e10' or key.startswith('s6e10.'):
                        del sys.modules[key]
                sys.modules.update(saved)
                sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
