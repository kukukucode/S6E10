import contextlib
import copy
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

from build_notebooks import build_capacity127_comparison, build_stack_comparison, same_notebook_sources
from s6e10 import capacity127_comparison as stage
from s6e10.artifacts import write_json, write_npz
from s6e10.audit import fingerprint
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture

MODULE = 's6e10.capacity127_comparison'


class Capacity127Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, cls.train, _, cls.hashes = write_fixture(cls.root)
        cls.reference = cls.root/'reference'
        with contextlib.redirect_stdout(io.StringIO()):
            cls.summary = cls.run_stage(cls.reference)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_stage(cls, output, **kwargs):
        return stage.run_capacity127_comparison(cls.data,output,CONFIG,cat_device='CPU',**kwargs)

    def test_only_capacity_changes_equal_seeds_shared_cat_and_exact_blend_arithmetic(self):
        self.assertEqual(len(stage.MODELS),8)
        a,b = [stage.capacity_parameters(CONFIG,c) for c in stage.CAPACITIES]
        self.assertEqual(a['num_leaves'],63)
        self.assertEqual(b['num_leaves'],127)
        self.assertEqual({k:v for k,v in a.items() if k != 'num_leaves'},
                         {k:v for k,v in b.items() if k != 'num_leaves'})
        self.assertEqual(a['device_type'],'cpu')
        with np.load(self.reference/'predictions.npz') as q:
            for fold in range(CONFIG.n_splits):
                p = q['predictions'][q['fold_id'] == fold]
                lock = stage.read(self.reference/f'lock_{fold}.json')
                for column,capacity in enumerate(stage.CAPACITIES):
                    values = [np.load(self.reference/f'outer_{fold}_lgb_{capacity}_seed{s}.npz')['pred'] for s in stage.SEEDS]
                    np.testing.assert_array_equal(p[:,column],np.column_stack(values).mean(axis=1))
                with np.load(self.reference/f'outer_{fold}_cat_{lock["selected_view"]}.npz') as cat:
                    for i in (0,1):
                        np.testing.assert_array_equal(p[:,2+i],.75*p[:,i]+.25*cat['pred'])
                        w = lock['cat_weight']
                        np.testing.assert_array_equal(p[:,4+i],(1-w)*p[:,i]+w*cat['pred'])
                np.testing.assert_array_equal(p[:,6],p[:,4+stage.CAPACITIES.index(lock['selected_capacity'])])

    def test_inner_labels_only_features_sealed_excluded_and_lock_before_outer(self):
        dev,sealed = sealed_split(self.train.satisfaction.astype(int),SelectionProtocol())
        y = self.train.satisfaction.iloc[dev].astype(int).reset_index(drop=True)
        splits,_ = make_splits(y,CONFIG.n_splits,SelectionProtocol().outer_seed)
        fi,vi = inner_split(splits[0][0],y,0,SelectionProtocol())
        seen, paired_frames=[], {}
        real_frames,real_lgb,real_cat,real_choose = stage.frames,stage.fit_lgb,stage.fit_cat,stage.choose_weight
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'run'
            def frames(family,key,train,test,labels,f,v,seed):
                self.assertTrue(set(train.id).isdisjoint(set(self.train.id.iloc[sealed])))
                self.assertTrue(set(f).isdisjoint(v))
                seen.append((family,key,f.copy(),v.copy(),seed))
                result = real_frames(family,key,train,test,labels,f,v,seed)
                if family == 'lgb':
                    group = seed,tuple(f),tuple(v)
                    if group in paired_frames:
                        for a,b in zip(result,paired_frames[group]):pd.testing.assert_frame_equal(a,b)
                    else:
                        paired_frames[group] = result
                return result
            def fit(real,xf,yf,*args,**kwargs):
                if kwargs.get('rounds') is None:
                    np.testing.assert_array_equal(yf,y.iloc[fi])
                    np.testing.assert_array_equal(kwargs['yvalid'],y.iloc[vi])
                    self.assertFalse((output/'lock_0.json').exists())
                else:
                    self.assertTrue((output/'lock_0.json').is_file())
                    self.assertIsNone(kwargs.get('xvalid'))
                    self.assertIsNone(kwargs.get('yvalid'))
                    np.testing.assert_array_equal(yf,y.iloc[splits[0][0]])
                return real(xf,yf,*args,**kwargs)
            def choose(labels,*args):
                np.testing.assert_array_equal(labels,y.iloc[vi])
                return real_choose(labels,*args)
            with (patch(MODULE+'.frames',side_effect=frames),patch(MODULE+'.choose_weight',side_effect=choose),
                  patch(MODULE+'.fit_lgb',side_effect=lambda *a,**k:fit(real_lgb,*a,**k)),
                  patch(MODULE+'.fit_cat',side_effect=lambda *a,**k:fit(real_cat,*a,**k))):
                summary=self.run_stage(output,folds=[0])
            self.assertEqual(len(seen),16)
            for offset in (0,8):
                for seed in range(3):
                    left,right=seen[offset+seed],seen[offset+3+seed]
                    for a,b in zip(left[2:],right[2:]): np.testing.assert_array_equal(a,b)
            self.assertEqual(summary['status'],'partial')
            self.assertIsNone(summary['pooled_auc'])
            self.assertIsNone(summary['selected_delta'])

    def test_frozen_threshold_control_only_weight_selection_and_per_model_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            write_json(output/'manifest.json',{})
            inner={}
            for i,(f,k,s) in enumerate(stage.MODELS):
                inner[f,k]=(np.array([.2,.8,.3,.7])+i*.001,dict(rounds=i+1))
                write_json(output/f'inner_0_{f}_{k}.json',{})
            labels=pd.Series([0,1,0,1])
            selected=[]
            def choose(y,control,cat,threshold):
                np.testing.assert_array_equal(control,stage.lgb_average(inner,'leaves63'))
                selected.append(cat)
                return .25,{'0.25':.5}
            with patch(MODULE+'.choose_weight',side_effect=choose),patch(MODULE+'.roc_auc_score',side_effect=[.5,.625]):
                lock=stage.derive_lock(output,0,inner,labels,SelectionProtocol(min_inner_gain=.125))
            self.assertEqual(len(selected),2)
            self.assertEqual(lock['selected_view'],stage.VIEWS[0])
            self.assertEqual(lock['selected_capacity'],'leaves63')
            with patch(MODULE+'.choose_weight',side_effect=choose),patch(MODULE+'.roc_auc_score',side_effect=[.5,.625]):
                lock=stage.derive_lock(output,0,inner,labels,SelectionProtocol(min_inner_gain=.124))
            self.assertEqual(lock['selected_capacity'],'leaves127')
            self.assertEqual(list(lock['rounds'].values()),list(range(1,9)))
            self.assertFalse(lock['outer_labels_used'] or lock['sealed_labels_used'] or lock['leaderboard_used'])

    def test_resume_full_cache_saved_input_and_device_identity_without_any_fit(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'copied'
            with (patch(MODULE+'.fit_lgb',side_effect=AssertionError('No LGB fit')),
                  patch(MODULE+'.fit_cat',side_effect=AssertionError('No Cat fit'))):
                result=self.run_stage(output,resume_run=self.reference)
                again=self.run_stage(output)
            self.assertEqual(result['pooled_auc'],self.summary['pooled_auc'])
            self.assertEqual(result['folds'],again['folds'])
            with self.assertRaisesRegex(ValueError,'empty'):
                self.run_stage(output,resume_run=self.reference)
            with patch(MODULE+'.compute_preflight',return_value={'cat_device':'GPU'}),self.assertRaisesRegex(ValueError,'Resume manifest'):
                self.run_stage(Path(tmp)/'wrong',resume_run=self.reference)

    def test_all_later_corruption_missing_dependencies_and_aggregate_tampering_stop_before_fit(self):
        cases=('later','missing','lock','runtime','partition','split','summary','aggregate','extra')
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for case in cases:
                with self.subTest(case=case):
                    output=Path(tmp)/case
                    shutil.copytree(self.reference,output)
                    binary=output/'outer_1_lgb_leaves127_seed42.npz'
                    if case=='later':
                        for p in list(output.iterdir()):
                            if p.name.startswith(('inner_0_','outer_0_','lock_0')) or p.stem in ('summary','predictions'):p.unlink()
                        binary.write_bytes(b'corrupt')
                    elif case=='missing':(output/'inner_1_cat_numeric_ratings.json').unlink()
                    elif case=='lock':
                        p=output/'lock_1.json';m=stage.read(p);m['selected_capacity']='leaves255';write_json(p,m)
                    elif case=='runtime':
                        p=output/'manifest.json';m=stage.read(p);m['versions']['python']='changed';write_json(p,m)
                    elif case=='partition':
                        with np.load(binary) as a:content={k:a[k] for k in a.files}
                        content['fit_indices'][0]=-1;write_npz(binary,**content)
                        p=binary.with_suffix('.json');m=stage.read(p);m['prediction_sha256']=fingerprint(binary);write_json(p,m)
                    elif case=='split':(output/'split.npz').unlink()
                    elif case=='summary':
                        p=output/'summary.json';m=stage.read(p);m['pooled_auc']['selected']=.99;write_json(p,m)
                    elif case=='aggregate':
                        p=output/'predictions.npz'
                        with np.load(p) as a:content={k:a[k] for k in a.files}
                        content['predictions'][0,0]=.5;write_npz(p,**content)
                    else:(output/'unrelated.json').write_text('{}')
                    with (patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fit')),
                          patch(MODULE+'.fit_cat',side_effect=AssertionError('No fit')),self.assertRaises(ValueError)):
                        self.run_stage(output,folds=[0])

    def test_interruption_reuses_inner_and_only_missing_outer_then_partial_to_full(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'run';shutil.copytree(self.reference,output)
            for p in list(output.iterdir()):
                if p.name.startswith(('inner_1_','outer_1_','lock_1')) or p.stem in ('summary','predictions'):p.unlink()
            for suffix in ('.json','.npz'):(output/('outer_0_cat_numeric_ratings_crosses'+suffix)).unlink()
            with (patch(MODULE+'.fit_lgb',side_effect=AssertionError('No LGB')),
                  patch(MODULE+'.fit_cat',wraps=stage.fit_cat) as cat):
                partial=self.run_stage(output,folds=[0])
            self.assertEqual(cat.call_count,1)
            self.assertIsNotNone(cat.call_args.kwargs['rounds'])
            self.assertEqual(partial['status'],'partial')
            full=self.run_stage(output)
            self.assertEqual(full['status'],'complete')
            self.assertEqual(full['pooled_auc'],self.summary['pooled_auc'])

    def test_new_checked_fold_after_old_summary_can_resume_without_refit(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'run'
            partial=self.run_stage(output,folds=[0])
            saved={p.name:p.read_bytes() for p in output.iterdir() if p.stem in ('summary','predictions')}
            self.run_stage(output)
            (output/'summary.json').write_bytes(saved['summary.json'])
            with patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fit')),patch(MODULE+'.fit_cat',side_effect=AssertionError('No fit')):
                self.assertEqual(self.run_stage(output)['status'],'complete')
            for name,content in saved.items():(output/name).write_bytes(content)
            with patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fit')),patch(MODULE+'.fit_cat',side_effect=AssertionError('No fit')):
                result=self.run_stage(output)
            self.assertEqual(partial['completed_folds'],1)
            self.assertEqual(result['status'],'complete')

    def test_gpu_failure_round_cap_wrong_hash_invalid_folds_and_fixed_validation_stop(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            capped=SimpleNamespace(best_iteration_=1,evals_result_={'validation':{'auc':[.5]*CONFIG.max_rounds}},
                predict_proba=lambda x:np.tile([.5,.5],(len(x),1)))
            with (patch(MODULE+'.fit_lgb',return_value=capped),patch(MODULE+'.fit_cat',side_effect=AssertionError('No Cat')),
                  self.assertRaisesRegex(ValueError,'round cap')):
                self.run_stage(root/'cap',folds=[0])
            self.assertFalse((root/'cap'/'lock_0.json').exists())
            with (patch(MODULE+'.compute_preflight',side_effect=RuntimeError('GPU unavailable')),
                  patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fit')),self.assertRaisesRegex(RuntimeError,'GPU unavailable')):
                self.run_stage(root/'no-device')
            with self.assertRaisesRegex(ValueError,'Competition data'):self.run_stage(root/'bad',expected_hashes={})
            with self.assertRaisesRegex(ValueError,'separate'):self.run_stage(self.data/'bad')
            for folds in ([],[True],[0,0],[5]):
                with self.assertRaisesRegex(ValueError,'valid folds'):self.run_stage(root/'badfold',folds=folds)
            with self.assertRaisesRegex(ValueError,'validation labels'):
                stage.fit_lgb(None,None,CONFIG,'leaves127',xvalid=np.zeros(2),rounds=2)

    def test_standalone_notebook_clean_cpu_smoke_and_saved43_full_source_preserved(self):
        notebook=build_capacity127_comparison()
        self.assertIn('FOLDS = [0]',''.join(notebook['cells'][1]['source']))
        self.assertIn("CAT_DEVICE = 'GPU'",''.join(notebook['cells'][1]['source']))
        self.assertTrue(notebook['metadata']['kaggle']['isGpuEnabled'])
        self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
        self.assertIn('FOLDS = None',''.join(build_stack_comparison(full_folds=True)['cells'][1]['source']))
        saved={k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        old_path=sys.path[:]
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);data,_,_,hashes=write_fixture(root)
            ns={'__name__':'__main__','display':lambda x:None}
            try:
                for k in saved:del sys.modules[k]
                for c in notebook['cells']:
                    if c['cell_type'] != 'code':continue
                    exec(compile(''.join(c['source']).replace('/kaggle/working',root.as_posix()),c['id'],'exec'),ns)
                    if c['id']=='settings':ns.update(DATA_OVERRIDE=data,EXPECTED_INPUT_SHA256=hashes,CAT_DEVICE='CPU',
                        THREADS=1,MAX_ROUNDS=60,EARLY_STOPPING=3)
                self.assertEqual(ns['summary']['status'],'partial')
                self.assertFalse(ns['summary']['sealed_evaluated'] or ns['summary']['submission_written'])
                self.assertFalse(list(root.glob('submission*.csv')))
            finally:
                for k in list(sys.modules):
                    if k=='s6e10' or k.startswith('s6e10.'):del sys.modules[k]
                sys.modules.update(saved);sys.path[:]=old_path


class Capacity127NotebookSyncTests(unittest.TestCase):
    def test_saved_full_fold_export_matches_without_losing_outputs_or_weakening_policy(self):
        expected = build_capacity127_comparison(full_folds=True)
        actual = copy.deepcopy(expected)
        for i,c in enumerate(actual['cells']):
            c['id'] = f'kaggle-{i}'
            c['source'] = ''.join(c['source'])
            if c['cell_type'] == 'code':
                c.update(execution_count=i, outputs=[dict(output_type='stream',name='stdout',text=['saved log'])])
        saved = copy.deepcopy(actual)
        self.assertTrue(same_notebook_sources(actual,expected))
        self.assertEqual(actual,saved)
        self.assertFalse(same_notebook_sources(actual,build_capacity127_comparison()))
        changed = copy.deepcopy(actual)
        changed['cells'][1]['source'] = changed['cells'][1]['source'].replace('MAX_ROUNDS = 5000','MAX_ROUNDS = 10')
        self.assertFalse(same_notebook_sources(changed,expected))
        changed = copy.deepcopy(actual)
        changed['metadata']['kaggle']['isInternetEnabled'] = True
        self.assertFalse(same_notebook_sources(changed,expected))
        changed = copy.deepcopy(actual)
        changed['metadata']['kaggle']['isGpuEnabled'] = False
        self.assertFalse(same_notebook_sources(changed,expected))


if __name__=='__main__':unittest.main()
