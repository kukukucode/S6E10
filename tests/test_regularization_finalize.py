import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from build_notebooks import build_regularization_finalize
from s6e10 import regularization_finalize as stage
from s6e10.artifacts import write_json, write_npz
from s6e10.models import BaselineConfig
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture

CONFIG=BaselineConfig(n_splits=2,threads=1,max_rounds=60,early_stopping=3,log_period=0)
MODULE='s6e10.regularization_finalize'


class RegularizationFinalizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.data,cls.train,cls.test,cls.hashes=write_fixture(cls.root)
        cls.output=cls.root/'run';cls.submission=cls.root/'submission.csv'
        cls.calls=[]
        real=stage.features
        def features(*a,**kw):cls.calls.append((a[0],a[1],a[5].copy(),a[6].copy(),kw.copy()));return real(*a,**kw)
        with contextlib.redirect_stdout(io.StringIO()),patch(MODULE+'.features',side_effect=features):
            cls.summary=stage.run_regularization_finalize(cls.data,cls.output,cls.submission,CONFIG,cat_device='CPU',expected_hashes=cls.hashes)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_global_inner_excludes_sealed_final_fixed_folds_and_csv_mean(self):
        y=self.train.satisfaction.astype(int);dev,sealed=sealed_split(y,SelectionProtocol())
        fit,valid=inner_split(dev,y,CONFIG.n_splits,SelectionProtocol())
        self.assertEqual(len(self.calls[:11]),11)
        for _,_,f,v,kw in self.calls[:11]:
            np.testing.assert_array_equal(f,fit);np.testing.assert_array_equal(v,valid)
            self.assertFalse(np.intersect1d(np.union1d(f,v),sealed).size)
            self.assertFalse(kw.get('final',False))
        splits,_=make_splits(y,CONFIG.n_splits,42)
        lock=stage.read(self.output/'selection.json');active=stage.final_models(lock)
        for i,(_,_,f,v,kw) in enumerate(self.calls[11:]):
            expected=splits[i//len(active)];np.testing.assert_array_equal(f,expected[0]);np.testing.assert_array_equal(v,expected[1])
            self.assertTrue(kw['final']);self.assertFalse(np.intersect1d(f,v).size)
        for key in ('outer_labels_used','sealed_labels_used','leaderboard_used'):self.assertFalse(lock[key])
        self.assertEqual(len(lock['rounds']),11)
        self.assertEqual(self.summary['status'],'complete')
        self.assertFalse(self.summary['sealed_evaluated']);self.assertIsNone(self.summary['final_oof_auc']);self.assertIsNone(self.summary['public_lb'])
        with np.load(self.output/'predictions.npz') as a:
            np.testing.assert_array_equal(a['predictions'],a['fold_predictions'].mean(axis=0))
            frame=pd.read_csv(self.submission,float_precision='round_trip')
            np.testing.assert_array_equal(frame.id,self.test.id);np.testing.assert_array_equal(frame.satisfaction,a['predictions'])
        m=stage.read(self.output/'manifest.json')
        self.assertEqual(m['lgb_parameters']['child300']['42']['min_child_samples'],300)
        self.assertEqual(m['lgb_parameters']['lambda5']['42']['reg_lambda'],5.)

    def test_complete_resume_never_refits_or_overwrites_csv(self):
        original=self.submission.read_bytes()
        with contextlib.redirect_stdout(io.StringIO()),patch(MODULE+'.fit_lgb',side_effect=AssertionError('No refit')),patch(MODULE+'.fit_cat',side_effect=AssertionError('No refit')):
            summary=stage.run_regularization_finalize(self.data,self.output,self.submission,CONFIG,cat_device='CPU')
        self.assertEqual(summary['submission_sha256'],self.summary['submission_sha256']);self.assertEqual(self.submission.read_bytes(),original)

    def test_partial_then_full_uses_only_fixed_rounds_without_validation(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            run=Path(tmp)/'run';csv=Path(tmp)/'submission.csv'
            summary=stage.run_regularization_finalize(self.data,run,csv,CONFIG,cat_device='CPU',folds=[0])
            self.assertEqual(summary['status'],'partial');self.assertFalse(csv.exists())
            def lgb(*args,**kw):
                self.assertEqual(set(kw),{'rounds'});self.assertTrue((run/'selection.json').is_file());return stage.fit_lgb_original(*args,**kw)
            def cat(*args,**kw):
                self.assertEqual(set(kw),{'rounds'});return stage.fit_cat_original(*args,**kw)
            with patch.object(stage,'fit_lgb_original',stage.fit_lgb,create=True),patch.object(stage,'fit_cat_original',stage.fit_cat,create=True),patch(MODULE+'.fit_lgb',side_effect=lgb),patch(MODULE+'.fit_cat',side_effect=cat):
                complete=stage.run_regularization_finalize(self.data,run,csv,CONFIG,cat_device='CPU')
            self.assertEqual(complete['status'],'complete');self.assertTrue(csv.exists())

    def test_all_final_cache_audited_before_missing_fit(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            run=Path(tmp)/'run';shutil.copytree(self.output,run)
            (run/'final_summary.json').unlink();(run/'predictions.npz').unlink()
            active=stage.final_models(stage.read(run/'selection.json'));f,k,_=active[0]
            for suffix in ('.json','.npz'):(run/f'final_0_{f}_{k}{suffix}').unlink()
            (run/f'final_1_{f}_{k}.npz').write_bytes(b'corrupt')
            with patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fit')),patch(MODULE+'.fit_cat',side_effect=AssertionError('No fit')):
                with self.assertRaises(ValueError):stage.run_regularization_finalize(self.data,run,Path(tmp)/'submission.csv',CONFIG,cat_device='CPU',folds=[0])

    def test_missing_inner_lock_summary_half_pair_and_csv_tamper_stop(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for case in ('inner','lock','summary','half','csv','ids','source','extra','missing_csv'):
                with self.subTest(case=case):
                    base=Path(tmp)/case;run=base/'run';csv=base/'submission.csv';shutil.copytree(self.output,run);shutil.copy2(self.submission,csv)
                    active=stage.final_models(stage.read(run/'selection.json'));f,k,_=active[0]
                    if case=='inner':
                        for suffix in ('.json','.npz'):(run/f'inner_lgb_control_seed42{suffix}').unlink()
                    elif case=='lock':(run/'selection.json').unlink()
                    elif case=='summary':
                        p=run/'final_summary.json';m=stage.read(p);m['cat_weight']=.123;write_json(p,m)
                    elif case=='half':(run/f'final_1_{f}_{k}.json').unlink()
                    elif case=='csv':csv.write_text('id,satisfaction\n0,0\n')
                    elif case=='missing_csv':csv.unlink()
                    elif case=='ids':
                        p=run/f'final_1_{f}_{k}.npz'
                        with np.load(p) as a:arrays={key:a[key].copy() for key in a.files}
                        arrays['test_ids']=arrays['test_ids'][::-1];write_npz(p,**arrays)
                        m=stage.read(p.with_suffix('.json'));m['prediction_sha256']=stage.fingerprint(p);write_json(p.with_suffix('.json'),m)
                    elif case=='source':
                        p=run/'manifest.json';m=stage.read(p);m['source_sha256']='changed';write_json(p,m)
                    else:(run/'unexpected.txt').write_text('x')
                    with patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fit')),patch(MODULE+'.fit_cat',side_effect=AssertionError('No fit')):
                        with self.assertRaises(ValueError):stage.run_regularization_finalize(self.data,run,csv,CONFIG,cat_device='CPU')

    def test_cap_wrong_hash_gpu_unavailable_and_zero_weight(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fit')):
            with self.assertRaisesRegex(ValueError,'hashes'):stage.run_regularization_finalize(self.data,Path(tmp)/'wrong',Path(tmp)/'a.csv',CONFIG,expected_hashes=dict(self.hashes,train='x'))
            with patch(MODULE+'.compute_preflight',side_effect=RuntimeError('GPU unavailable')):
                with self.assertRaisesRegex(RuntimeError,'GPU unavailable'):stage.run_regularization_finalize(self.data,Path(tmp)/'gpu',Path(tmp)/'a.csv',CONFIG)
        self.assertEqual(len(stage.final_models(dict(cat_weight=0,selected_variant='lambda5'))),3)
        self.assertEqual(stage.final_models(dict(cat_weight=1,view='numeric_ratings')),(('cat','numeric_ratings',42),))
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),patch(MODULE+'.fit_cat',side_effect=AssertionError('No final fit')):
            cap=BaselineConfig(n_splits=2,threads=1,max_rounds=1,early_stopping=1,log_period=0)
            with self.assertRaisesRegex(ValueError,'round cap'):stage.run_regularization_finalize(self.data,Path(tmp)/'cap',Path(tmp)/'a.csv',cap,cat_device='CPU')

    def test_notebook_gpu_offline_clean_compilation_and_fullfold_switch(self):
        n=build_regularization_finalize()
        self.assertEqual(n['metadata']['kaggle']['accelerator'],'gpu')
        self.assertFalse(n['metadata']['kaggle']['isInternetEnabled'])
        for c in n['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
        self.assertIn('FOLDS = [0]',''.join(n['cells'][1]['source']))
        self.assertIn('run_regularization_finalize(DATA, RUN, SUBMISSION',''.join(n['cells'][4]['source']))
        self.assertNotIn('find_run(',' '.join(n['cells'][3]['source']))

    def test_embedded_package_clean_execution_and_partial_csv_policy(self):
        saved={k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        paths=sys.path[:]
        try:
            with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
                root=Path(tmp);ns={'__name__':'__main__','display':lambda x:None}
                for c in build_regularization_finalize()['cells']:
                    if c['cell_type']!='code':continue
                    code=''.join(c['source']).replace('/kaggle/working',root.as_posix())
                    if c['id']=='regularization-finalize':code=code.replace('BaselineConfig(threads=', 'BaselineConfig(n_splits=2, log_period=0, threads=')
                    exec(compile(code,c['id'],'exec'),ns)
                    if c['id']=='settings':ns.update(DATA_OVERRIDE=self.data,EXPECTED_INPUT_SHA256=self.hashes,CAT_DEVICE='CPU',THREADS=1,MAX_ROUNDS=60,EARLY_STOPPING=3)
                self.assertEqual(ns['summary']['status'],'partial')
                self.assertFalse(ns['SUBMISSION'].exists())
                self.assertTrue(Path(sys.modules['s6e10.regularization_finalize'].__file__).resolve().is_relative_to(root.resolve()))
        finally:
            for k in list(sys.modules):
                if k=='s6e10' or k.startswith('s6e10.'):del sys.modules[k]
            sys.modules.update(saved);sys.path[:]=paths


if __name__=='__main__':unittest.main()
