import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from build_notebooks import build_cat_cross_comparison
from s6e10 import cat_cross_comparison as stage
from s6e10.artifacts import write_json, write_npz
from s6e10.audit import FEATURES, RATINGS, fingerprint
from s6e10.cat_cross_features import CONTEXTS, CROSSES, CROSS_COLUMNS, VIEWS, cross_features
from s6e10.catboost_comparison import cat_pool
from s6e10.distance_te_features import TE_COLUMN
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture

MODULE = 's6e10.cat_cross_comparison'


class CrossFeatureTests(unittest.TestCase):
    def test_exact_39_additions_numeric_preserved_and_cat_pool_uses_crosses(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, train, _, _ = write_fixture(Path(tmp))
            fit, valid = train.iloc[:400].copy(), train.iloc[400:].copy()
            labels = fit.satisfaction.astype(int)
            control = cross_features(fit, valid, valid.iloc[:0], labels, 42, VIEWS[0])
            crossed = cross_features(fit, valid, valid.iloc[:0], labels, 42, VIEWS[1])
            self.assertEqual(CROSSES, tuple((r,c) for r in RATINGS for c in CONTEXTS))
            self.assertEqual(len(CROSSES), 39)
            for a,b in zip(control,crossed):
                pd.testing.assert_frame_equal(a,b[list(a)])
                self.assertEqual(list(b.columns[len(a.columns):]),list(CROSS_COLUMNS))
                self.assertEqual(len(b.columns),len(FEATURES)+1+39)
                for col in CROSS_COLUMNS:
                    self.assertIsInstance(b[col].dtype,pd.CategoricalDtype)
                    self.assertEqual(list(b[col].cat.categories),list(crossed[0][col].cat.categories))
            pool = cat_pool(crossed[0],labels)
            expected = {FEATURES.index(c) for c in ('Gender','Customer Type','Type of Travel','Class')}
            expected.update(range(len(FEATURES)+1,len(FEATURES)+1+39))
            self.assertEqual(set(pool.get_cat_feature_indices()),expected)
            self.assertNotIn(len(FEATURES),pool.get_cat_feature_indices())
            with self.assertRaises(ValueError):
                cross_features(fit,valid,valid.iloc[:0],labels,42,'categorical_rating_crosses')

    def test_fit_only_joint_vocabulary_zero_missing_unseen_combinations_and_label_independence(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, train, _, _ = write_fixture(Path(tmp))
            fit, valid = train.iloc[:400].copy(), train.iloc[400:405].copy()
            labels = fit.satisfaction.astype(int)
            for col in RATINGS:
                fit[col] = np.arange(len(fit)) % 2
                valid[col] = [0,1,99,0,0]
            for col in CONTEXTS:
                fit[col] = np.where(np.arange(len(fit)) % 2 == 0,'a|b','c')
                valid[col] = ['a|b','a|b','c','new',None]
            fit.loc[fit.index[1],RATINGS[0]] = np.nan
            crossed = cross_features(fit,valid,valid,labels,42,VIEWS[1])
            col = CROSS_COLUMNS[0]
            self.assertEqual(crossed[0][col].cat.codes.iloc[0],0) # rating zero is observed
            self.assertEqual(crossed[0][col].cat.codes.iloc[1],-1)
            self.assertEqual(crossed[1][col].cat.codes.tolist(),[0,-1,-1,-1,-1])
            pd.testing.assert_frame_equal(crossed[1],crossed[2])
            changed = labels.copy(); changed.iloc[0] = 1-changed.iloc[0]
            other = cross_features(fit,valid,valid,changed,42,VIEWS[1])
            for a,b in zip(crossed,other):
                pd.testing.assert_frame_equal(a[list(CROSS_COLUMNS)],b[list(CROSS_COLUMNS)])
            self.assertEqual(crossed[0][TE_COLUMN].iloc[0],other[0][TE_COLUMN].iloc[0])
            valid[RATINGS[0]] = 1000
            extra = cross_features(fit,valid,valid,labels,42,VIEWS[1])
            pd.testing.assert_frame_equal(crossed[0],extra[0])

    def test_all_missing_fit_and_empty_queries_have_valid_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, train, _, _ = write_fixture(Path(tmp))
            fit = train.iloc[:400].copy()
            fit[RATINGS[0]] = np.nan
            crossed = cross_features(fit,fit.iloc[:0],fit.iloc[:0],fit.satisfaction.astype(int),42,VIEWS[1])
            for col in CROSS_COLUMNS[:3]:
                self.assertEqual(len(crossed[0][col].cat.categories),0)
                self.assertTrue((crossed[0][col].cat.codes == -1).all())
                self.assertEqual(len(crossed[1][col]),0)


class CrossComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, cls.train, _, cls.hashes = write_fixture(cls.root)
        cls.reference = cls.root/'reference'
        with contextlib.redirect_stdout(io.StringIO()):
            cls.summary = stage.run_cat_cross_comparison(cls.data, cls.reference, CONFIG, expected_hashes=cls.hashes)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exact_inner_mean_lock_before_outer_and_sealed_excluded(self):
        protocol = SelectionProtocol()
        dev, sealed = sealed_split(self.train.satisfaction.astype(int), protocol)
        y = self.train.satisfaction.iloc[dev].astype(int).reset_index(drop=True)
        splits, _ = make_splits(y, CONFIG.n_splits, protocol.outer_seed)
        fit, valid = inner_split(splits[0][0], y, 0, protocol)
        real_frames, real_cat, real_outer, real_choose = stage.frames, stage.fit_cat, stage.fit_outer, stage.choose_weight
        calls = []
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'run'
            def frames(family, key, train, test, labels, f, v, seed):
                expected = (fit, valid) if len(calls) < 5 else splits[0]
                np.testing.assert_array_equal(f, expected[0])
                np.testing.assert_array_equal(v, expected[1])
                self.assertFalse(np.intersect1d(train.iloc[f].id, self.train.iloc[sealed].id).size)
                self.assertFalse(np.intersect1d(train.iloc[v].id, self.train.iloc[sealed].id).size)
                self.assertEqual(len(test.iloc[:0]), 0)
                calls.append((family, key))
                return real_frames(family, key, train, test, labels, f, v, seed)
            def cat(xf, labels, config, xv=None, yv=None, rounds=None):
                np.testing.assert_array_equal(xf.index, fit if rounds is None else splits[0][0])
                np.testing.assert_array_equal(labels, y.iloc[xf.index])
                if rounds is not None:
                    self.assertIsNone(xv)
                    self.assertIsNone(yv)
                    lock = stage.read(output/'lock_0.json')
                    key = VIEWS[1] if CROSS_COLUMNS[0] in xf else VIEWS[0]
                    self.assertEqual(rounds, lock['rounds']['cat_'+key])
                else:
                    np.testing.assert_array_equal(xv.index, valid)
                    np.testing.assert_array_equal(yv, y.iloc[valid])
                model = real_cat(xf, labels, config, xv, yv, rounds)
                if rounds is not None:
                    self.assertNotIn('validation',model.get_evals_result())
                return model
            def outer(*args):
                self.assertTrue((output/'lock_0.json').is_file())
                np.testing.assert_array_equal(args[1],y.iloc[splits[0][0]])
                model = real_outer(*args)
                self.assertEqual(model.evals_result_,{})
                return model
            def choose(labels,lgb,cat,threshold):
                np.testing.assert_array_equal(labels,y.iloc[valid])
                ps = []
                for s in stage.SEEDS:
                    with np.load(output/f'inner_0_lgb_{s}.npz') as a:
                        ps.append(a['pred'])
                np.testing.assert_array_equal(lgb,np.column_stack(ps).mean(axis=1))
                return real_choose(labels,lgb,cat,threshold)
            with (patch(MODULE+'.frames',side_effect=frames), patch(MODULE+'.fit_cat',side_effect=cat),
                  patch(MODULE+'.fit_outer',side_effect=outer),patch(MODULE+'.choose_weight',side_effect=choose)):
                summary = stage.run_cat_cross_comparison(self.data,output,CONFIG,folds=[0])
            self.assertEqual(len(calls),10)
            self.assertEqual(summary['status'],'partial')
            self.assertIsNone(summary['pooled_auc'])
            self.assertIsNone(summary['selected_blend_delta'])
            self.assertFalse(summary['sealed_evaluated'] or summary['submission_written'])
            self.assertFalse(list(output.rglob('*.csv')))

    def test_checkpoint_resume_no_training_and_exact_component_fixed_and_selected_blends(self):
        with (contextlib.redirect_stdout(io.StringIO()), patch(MODULE+'.fit_inner',side_effect=AssertionError('No inner')),
              patch(MODULE+'.fit_outer',side_effect=AssertionError('No outer')), patch(MODULE+'.fit_cat',side_effect=AssertionError('No Cat'))):
            resumed = stage.run_cat_cross_comparison(self.data,self.reference,CONFIG)
        self.assertEqual(self.summary['folds'],resumed['folds'])
        self.assertEqual(self.summary['pooled_auc'],resumed['pooled_auc'])
        with np.load(self.reference/'predictions.npz') as a:
            p, folds = a['predictions'],a['fold_id']
            self.assertEqual(list(a['columns']),list(stage.COLUMNS))
            np.testing.assert_array_equal(p[:,3],.75*p[:,2]+.25*p[:,0])
            np.testing.assert_array_equal(p[:,4],.75*p[:,2]+.25*p[:,1])
            for fold in range(CONFIG.n_splits):
                lock = stage.read(self.reference/f'lock_{fold}.json')
                q=p[folds==fold]
                np.testing.assert_array_equal(q[:,7],q[:,5+VIEWS.index(lock['selected_view'])])
                for i,v in enumerate(VIEWS):
                    w=lock['cat_weights'][v]
                    np.testing.assert_array_equal(q[:,5+i],(1-w)*q[:,2]+w*q[:,i])

    def test_later_corruption_missing_pair_changed_lock_runtime_and_partition_stop_before_fit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            for case in ('later','missing','complete_missing','lock','runtime','partition'):
                output=root/case
                shutil.copytree(self.reference,output)
                if case=='later':
                    for p in output.glob('*_0_*.*'): p.unlink()
                    (output/'lock_0.json').unlink()
                    (output/'summary.json').unlink() # simulate an uncommitted first fold
                    (output/'outer_1_cat_numeric_ratings_crosses.npz').write_bytes(b'corrupt')
                elif case=='missing':
                    (output/'inner_0_cat_numeric_ratings.json').unlink()
                elif case=='complete_missing':
                    (output/'outer_0_cat_numeric_ratings.json').unlink()
                    (output/'outer_0_cat_numeric_ratings.npz').unlink()
                elif case=='lock':
                    lock=stage.read(output/'lock_0.json')
                    lock['selected_view']=VIEWS[1-VIEWS.index(lock['selected_view'])]
                    write_json(output/'lock_0.json',lock)
                elif case=='runtime':
                    m=stage.read(output/'manifest.json');m['versions']['python']='changed'
                    write_json(output/'manifest.json',m)
                else:
                    binary=output/'inner_0_cat_numeric_ratings.npz'
                    with np.load(binary) as a: content={k:a[k] for k in a.files}
                    content['fit_indices'][0]=-1
                    write_npz(binary,**content)
                    m=stage.read(binary.with_suffix('.json'));m['prediction_sha256']=fingerprint(binary)
                    write_json(binary.with_suffix('.json'),m)
                with (patch(MODULE+'.fit_inner',side_effect=AssertionError('No fit')),
                      patch(MODULE+'.fit_outer',side_effect=AssertionError('No fit')),
                      patch(MODULE+'.fit_cat',side_effect=AssertionError('No fit')),self.assertRaises(ValueError)):
                    stage.run_cat_cross_comparison(self.data,output,CONFIG,folds=[0])

    def test_cap_input_hash_and_output_overlap_stop(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'run'
            capped=SimpleNamespace(best_iteration_=1,evals_result_={'validation':{'auc':[.5]*CONFIG.max_rounds}},
                                   predict_proba=lambda x:np.tile([.5,.5],(len(x),1)))
            with (patch(MODULE+'.fit_inner',return_value=capped),patch(MODULE+'.fit_outer',side_effect=AssertionError('No outer')),
                  patch(MODULE+'.fit_cat',side_effect=AssertionError('No Cat')),self.assertRaisesRegex(ValueError,'round cap')):
                stage.run_cat_cross_comparison(self.data,output,CONFIG,folds=[0])
            self.assertFalse((output/'lock_0.json').exists())
            with patch(MODULE+'.fit_inner',side_effect=AssertionError('No fit')):
                with self.assertRaisesRegex(ValueError,'Competition data'):
                    stage.run_cat_cross_comparison(self.data,Path(tmp)/'wrong',CONFIG,expected_hashes={})
                with self.assertRaisesRegex(ValueError,'separate'):
                    stage.run_cat_cross_comparison(self.data,self.data/'run',CONFIG)

    def test_interrupted_inner_resumes_only_missing_model(self):
        real=stage.fit_cat
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'run'
            def interrupted(xf,*args,**kwargs):
                if CROSS_COLUMNS[0] in xf:
                    raise RuntimeError('interrupt')
                return real(xf,*args,**kwargs)
            with patch(MODULE+'.fit_cat',side_effect=interrupted),self.assertRaisesRegex(RuntimeError,'interrupt'):
                stage.run_cat_cross_comparison(self.data,output,CONFIG,folds=[0])
            self.assertTrue((output/'inner_0_cat_numeric_ratings.json').is_file())
            self.assertFalse((output/'lock_0.json').exists())
            with patch(MODULE+'.fit_inner',side_effect=AssertionError('No LGB inner')),patch(MODULE+'.fit_cat',wraps=real) as cat:
                stage.run_cat_cross_comparison(self.data,output,CONFIG,folds=[0])
            self.assertEqual(cat.call_count,3) # missing inner plus both fixed outer views

    def test_interrupted_outer_reuses_all_inner_and_completed_outer_models(self):
        real=stage.fit_cat
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'run'
            def interrupted(xf,*args,**kwargs):
                if kwargs.get('rounds') is not None and CROSS_COLUMNS[0] in xf:
                    raise RuntimeError('outer interrupt')
                return real(xf,*args,**kwargs)
            with patch(MODULE+'.fit_cat',side_effect=interrupted),self.assertRaisesRegex(RuntimeError,'outer interrupt'):
                stage.run_cat_cross_comparison(self.data,output,CONFIG,folds=[0])
            self.assertTrue((output/'outer_0_cat_numeric_ratings.json').is_file())
            with (patch(MODULE+'.fit_inner',side_effect=AssertionError('No inner')),
                  patch(MODULE+'.fit_outer',side_effect=AssertionError('No LGB outer')),patch(MODULE+'.fit_cat',wraps=real) as cat):
                summary=stage.run_cat_cross_comparison(self.data,output,CONFIG,folds=[0])
            self.assertEqual(cat.call_count,1)
            self.assertIsNotNone(cat.call_args.kwargs.get('rounds'))
            self.assertEqual(summary['status'],'partial')

    def test_selection_threshold_keeps_numeric_and_rounds_are_per_model(self):
        labels=pd.Series([0,1,0,1])
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            write_json(output/'manifest.json',{})
            inner={}
            for i,(family,key,seed) in enumerate(stage.MODELS):
                inner[family,key]=(np.array([.2,.8,.3,.7]),dict(rounds=i+1))
                write_json(output/f'inner_0_{family}_{key}.json',{})
            scores=[(.25,{'0.25':.5}),(.5,{'0.5':.625})]
            with patch(MODULE+'.choose_weight',side_effect=scores):
                lock=stage.derive_lock(output,0,inner,labels,SelectionProtocol(min_inner_gain=.125))
            self.assertEqual(lock['selected_view'],VIEWS[0])
            self.assertEqual(list(lock['rounds'].values()),[1,2,3,4,5])
            with patch(MODULE+'.choose_weight',side_effect=scores):
                lock=stage.derive_lock(output,0,inner,labels,SelectionProtocol(min_inner_gain=.124))
            self.assertEqual(lock['selected_view'],VIEWS[1])
            self.assertFalse(lock['outer_labels_used'] or lock['sealed_labels_used'] or lock['leaderboard_used'])

    def test_notebook_executes_with_only_competition_input_in_clean_namespace(self):
        notebook=build_cat_cross_comparison()
        self.assertIn('FOLDS = [0]',''.join(notebook['cells'][1]['source']))
        self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
        self.assertEqual(notebook['metadata']['kaggle']['accelerator'],'none')
        saved={k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        old_path=sys.path[:]
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            data,_,_,hashes=write_fixture(root)
            ns={'__name__':'__main__','display':lambda x:None}
            try:
                for k in saved: del sys.modules[k]
                for c in notebook['cells']:
                    if c['cell_type']!='code':continue
                    code=''.join(c['source']).replace('/kaggle/working',root.as_posix())
                    exec(compile(code,c['id'],'exec'),ns)
                    if c['id']=='settings':
                        ns.update(DATA_OVERRIDE=data,EXPECTED_INPUT_SHA256=hashes,THREADS=1,MAX_ROUNDS=60,EARLY_STOPPING=3)
                self.assertEqual(ns['summary']['status'],'partial')
                self.assertFalse(ns['summary']['sealed_evaluated'] or ns['summary']['submission_written'])
                self.assertFalse(list(root.glob('submission*.csv')))
            finally:
                for k in list(sys.modules):
                    if k=='s6e10' or k.startswith('s6e10.'):del sys.modules[k]
                sys.modules.update(saved)
                sys.path[:]=old_path
