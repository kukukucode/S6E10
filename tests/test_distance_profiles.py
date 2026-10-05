import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from build_notebooks import build_distance_profiles
from s6e10.audit import FEATURES, fingerprint
from s6e10.artifacts import write_npz
from s6e10.distance_profiles import PROFILE_COLUMNS, VARIANTS, build_profile_pair
from s6e10.distance_te_features import TE_COLUMN, distance_te_features
from s6e10.models import BaselineConfig, fit_baseline
from s6e10.nested import SelectionProtocol, fit_fixed, inner_split, sealed_split
from s6e10.profile_comparison import run_profile_comparison, select_profile
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture
from test_train import training_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
MODULE = 's6e10.profile_comparison'


class DistanceProfileTests(unittest.TestCase):
    def test_fit_means_known_answers_missing_unseen_and_empty(self):
        train, test, _ = training_fixture()
        fit, valid = train.iloc[:6].copy(), train.iloc[6:10].copy()
        fit['Flight Distance'] = [10.,10.,20.,np.nan,np.nan,30.]
        fit['Age'] = [20.,40.,60.,50.,np.nan,80.]
        fit['Class'] = ['Business','Eco','Business',None,'Business',None]
        fit['Type of Travel'] = ['Business travel','Personal','Personal','Business travel',None,None]
        valid['Flight Distance'] = [10.,np.nan,30.,999.]
        pair = build_profile_pair(fit, valid, test.iloc[:0], fit['satisfaction'].astype(int),42)
        expected = np.array([[30.,.5,.5], [50.,1.,1.], [80.,.75,.5], [50.,.75,.5]],dtype=np.float32)
        np.testing.assert_array_equal(pair[VARIANTS[1]][1][list(PROFILE_COLUMNS)],expected)
        self.assertEqual(pair[VARIANTS[1]][2].shape,(0,len(FEATURES)+4))
        self.assertTrue(all(str(pair[VARIANTS[1]][1][c].dtype)=='float32' for c in PROFILE_COLUMNS))
        fit['Age'] = np.nan
        fit['Class'] = None
        fit['Type of Travel'] = None
        missing = build_profile_pair(fit, valid, test.iloc[:0], fit['satisfaction'].astype(int),42)
        self.assertTrue(missing[VARIANTS[1]][1][list(PROFILE_COLUMNS)].isna().all().all())

    def test_validation_test_and_targets_cannot_change_profiles_or_baseline(self):
        train,test,_ = training_fixture()
        fit,valid = train.iloc[:50].copy(),train.iloc[50:60].copy()
        y = fit['satisfaction'].astype(int)
        original = fit.copy(deep=True)
        with patch('s6e10.distance_profiles.distance_te_features',wraps=distance_te_features) as te:
            pair = build_profile_pair(fit,valid,test,y,43)
        self.assertEqual(te.call_count,1)
        reference = distance_te_features(fit,valid,test,VARIANTS[0],y,43)
        for a,b,c in zip(pair[VARIANTS[0]],pair[VARIANTS[1]],reference):
            pd.testing.assert_frame_equal(a,c)
            pd.testing.assert_frame_equal(a,b.iloc[:,:len(FEATURES)+1])
            np.testing.assert_array_equal(a[TE_COLUMN],b[TE_COLUMN])
        pd.testing.assert_frame_equal(fit,original)
        # Profile statistics never aggregate held-out attributes, labels or ids.
        for frame in (fit,valid,test):
            frame['satisfaction'] = True
            frame['id'] = -1
        valid['Age'],test['Age'] = 9999,9999
        valid['Class'],test['Class'] = 'unseen','unseen'
        valid['Type of Travel'],test['Type of Travel'] = None,None
        changed = build_profile_pair(fit,valid,test,y,43)
        for before,after in zip(pair[VARIANTS[1]],changed[VARIANTS[1]]):
            pd.testing.assert_frame_equal(before[list(PROFILE_COLUMNS)],after[list(PROFILE_COLUMNS)])
        fit.index = np.arange(1000,1050)
        reindexed = build_profile_pair(fit,valid,test,y,43)
        np.testing.assert_array_equal(changed[VARIANTS[1]][0][list(PROFILE_COLUMNS)],
                                      reindexed[VARIANTS[1]][0][list(PROFILE_COLUMNS)])

    def test_selection_frozen_baseline_fallback_gain_and_invalid_candidates(self):
        info = {name:dict(auc=.7,best_iteration=i+1,hit_round_cap=False) for i,name in enumerate(VARIANTS)}
        self.assertEqual(select_profile(info,SelectionProtocol()),(VARIANTS[0],1))
        info[VARIANTS[1]]['auc'] = .70001
        self.assertEqual(select_profile(info,SelectionProtocol()),(VARIANTS[0],1))
        info[VARIANTS[1]]['auc'] = .71
        self.assertEqual(select_profile(info,SelectionProtocol()),(VARIANTS[1],2))
        info[VARIANTS[1]]['hit_round_cap'] = True
        with self.assertRaisesRegex(ValueError,'round cap'):
            select_profile(info,SelectionProtocol())
        with self.assertRaisesRegex(ValueError,'frozen TE/profile'):
            select_profile({},SelectionProtocol())

    def test_fit_boundaries_lock_precedes_fixed_fits_full_oof_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data,train,_,hashes = write_fixture(root)
            output = root/'run'
            protocol = SelectionProtocol()
            dev,sealed = sealed_split(train['satisfaction'].astype(int),protocol)
            development = train.iloc[dev].reset_index(drop=True)
            y = development['satisfaction'].astype(int)
            splits,_ = make_splits(y,CONFIG.n_splits,protocol.outer_seed)
            inner_fit,inner_valid = inner_split(splits[0][0],y,0,protocol)
            def features(f,v,t,labels,seed):
                expected_fit,expected_valid = (inner_fit,inner_valid) if len(f)==len(inner_fit) else splits[0]
                np.testing.assert_array_equal(f.index,expected_fit)
                np.testing.assert_array_equal(v.index,expected_valid)
                np.testing.assert_array_equal(labels,y.iloc[expected_fit])
                self.assertFalse(np.intersect1d(f['id'],train.iloc[sealed]['id']).size)
                self.assertFalse(np.intersect1d(f.index,v.index).size)
                self.assertEqual(seed,CONFIG.seed)
                self.assertEqual(len(t),0)
                return build_profile_pair(f,v,t,labels,seed)
            def select(inner,protocol):
                return VARIANTS[1],inner[VARIANTS[1]]['best_iteration']
            def fixed(*args):
                lock=json.loads((output/'lock_0.json').read_text(encoding='utf-8'))
                self.assertEqual(lock['selected_variant'],VARIANTS[1])
                name = VARIANTS[1] if len(args[0].columns)==len(FEATURES)+4 else VARIANTS[0]
                self.assertEqual(args[3],lock['inner'][name]['best_iteration'])
                self.assertFalse(lock['outer_labels_used'])
                self.assertEqual(len(args),4)
                return fit_fixed(*args)
            with (patch(MODULE+'.build_profile_pair',side_effect=features) as features_mock,
                  patch(MODULE+'.select_profile',side_effect=select),
                  patch(MODULE+'.fit_fixed',side_effect=fixed) as fixed_mock):
                pilot=run_profile_comparison(data,output,CONFIG,folds=[0],expected_hashes=hashes)
                self.assertEqual(features_mock.call_count,2)
                self.assertEqual(fixed_mock.call_count,2)
                with (patch(MODULE+'.fit_baseline',side_effect=AssertionError('No refit')),
                      patch(MODULE+'.fit_fixed',side_effect=AssertionError('No refit'))):
                    resumed=run_profile_comparison(data,output,CONFIG,folds=[0])
                self.assertEqual(pilot['folds'],resumed['folds'])
            # Existing forced lock remains valid only under that same frozen rule.
            with patch(MODULE+'.select_profile',side_effect=select):
                complete=run_profile_comparison(data,output,CONFIG,folds=[1])
            self.assertEqual(complete['status'],'complete')
            self.assertFalse(complete['sealed_evaluated'])
            self.assertFalse(complete['submission_written'])
            self.assertFalse(list(output.glob('*.csv')))
            with np.load(output/'predictions.npz',allow_pickle=False) as a:
                self.assertTrue(np.isfinite(a['selected_oof']).all())
                self.assertFalse(np.intersect1d(a['ids'],train.iloc[sealed]['id']).size)
            manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['feature_definition']['smoothing'],100.)
            self.assertFalse(manifest['ensemble_weights_changed'])

    def test_bad_identity_cap_and_overlap_stop_before_fitting(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            data,_,_,hashes=write_fixture(root)
            with patch(MODULE+'.fit_baseline',side_effect=AssertionError('No fitting')):
                with self.assertRaisesRegex(ValueError,'hash differs'):
                    run_profile_comparison(data,root/'wrong',CONFIG,expected_hashes=dict(hashes,train='bad'))
                for output in (data,data/'overwrite',root):
                    with self.assertRaisesRegex(ValueError,'separate'):
                        run_profile_comparison(data,output,CONFIG)
                for folds in ([],[0,0],[2],[True]):
                    with self.assertRaisesRegex(ValueError,'valid folds'):
                        run_profile_comparison(data,root/'invalid',CONFIG,folds=folds)
            def capped(*args,**kwargs):
                model=fit_baseline(*args,**kwargs)
                model.evals_result_['validation']['auc']=[.5]*CONFIG.max_rounds
                return model
            with (patch(MODULE+'.fit_baseline',side_effect=capped),
                  patch(MODULE+'.fit_fixed',side_effect=AssertionError('No outer fitting'))):
                with self.assertRaisesRegex(ValueError,'round cap'):
                    run_profile_comparison(data,root/'cap',CONFIG,folds=[0])
            self.assertFalse((root/'cap'/'lock_0.json').exists())
            self.assertFalse((root/'cap'/'fold_0.npz').exists())

    def test_lock_inner_partition_prediction_and_manifest_tampering_stop(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            data,_,_,_=write_fixture(root)
            output=root/'run'
            run_profile_comparison(data,output,CONFIG,folds=[0])
            lock_path,meta_path,inner_path=(output/name for name in ('lock_0.json','fold_0.json','inner_0.npz'))
            original_lock,original_meta,original_inner=lock_path.read_bytes(),meta_path.read_bytes(),inner_path.read_bytes()
            with patch(MODULE+'.fit_baseline',side_effect=AssertionError('No fitting')):
                with patch(MODULE+'.source_fingerprint',return_value='changed'):
                    with self.assertRaisesRegex(ValueError,'manifest mismatch'):
                        run_profile_comparison(data,output,CONFIG,folds=[0])
                for key,value in (('selected_variant','invalid'),('selected_rounds',999),('sealed_labels_used',True)):
                    lock=json.loads(original_lock)
                    lock[key]=value
                    lock_path.write_text(json.dumps(lock),encoding='utf-8')
                    meta=json.loads(original_meta)
                    meta['lock_sha256']=fingerprint(lock_path)
                    meta_path.write_text(json.dumps(meta),encoding='utf-8')
                    with self.subTest(key=key),self.assertRaisesRegex(ValueError,'rule/scope'):
                        run_profile_comparison(data,output,CONFIG,folds=[0])
                    lock_path.write_bytes(original_lock)
                    meta_path.write_bytes(original_meta)
                inner_path.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'inner predictions'):
                    run_profile_comparison(data,output,CONFIG,folds=[0])
                inner_path.write_bytes(original_inner)
                with np.load(inner_path,allow_pickle=False) as a:
                    arrays={k:a[k].copy() for k in a.files}
                arrays['fit_indices'][0]=-1
                write_npz(inner_path,**arrays)
                lock=json.loads(original_lock)
                lock['inner_prediction_sha256']=fingerprint(inner_path)
                lock_path.write_text(json.dumps(lock),encoding='utf-8')
                meta=json.loads(original_meta)
                meta['lock_sha256']=fingerprint(lock_path)
                meta_path.write_text(json.dumps(meta),encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'inner partition'):
                    run_profile_comparison(data,output,CONFIG,folds=[0])
                inner_path.write_bytes(original_inner)
                lock_path.write_bytes(original_lock)
                meta_path.write_bytes(original_meta)
                (output/'fold_0.npz').write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'outer predictions'):
                    run_profile_comparison(data,output,CONFIG,folds=[0])

    def test_standalone_notebook_competition_only_partial_and_no_submission(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            data,_,_,hashes=write_fixture(root)
            nb=build_distance_profiles()
            saved_modules={k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
            saved_path=sys.path[:]
            namespace={'__name__':'__main__','display':lambda value:None}
            try:
                for name in saved_modules:
                    del sys.modules[name]
                for cell in nb['cells']:
                    if cell['cell_type']!='code':
                        continue
                    code=''.join(cell['source']).replace('/kaggle/working',root.as_posix())
                    exec(compile(code,cell['id'],'exec'),namespace)
                    if cell['id']=='settings':
                        namespace.update(DATA_OVERRIDE=data,FOLDS=[0],THREADS=1,MAX_ROUNDS=60,EARLY_STOPPING=3,
                                         EXPECTED_INPUT_SHA256=hashes)
                self.assertEqual(namespace['summary']['status'],'partial')
                self.assertEqual(namespace['summary']['completed_folds'],1)
                self.assertFalse(namespace['summary']['submission_written'])
                self.assertEqual(nb['metadata']['kaggle']['accelerator'],'none')
                self.assertFalse(nb['metadata']['kaggle']['isInternetEnabled'])
                self.assertFalse(list(root.glob('submission*.csv')))
            finally:
                for name in list(sys.modules):
                    if name=='s6e10' or name.startswith('s6e10.'):
                        del sys.modules[name]
                sys.modules.update(saved_modules)
                sys.path[:]=saved_path


if __name__=='__main__':
    unittest.main()
