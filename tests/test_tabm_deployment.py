import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from build_notebooks import build_tabm_deployment
from s6e10 import tabm_comparison as nn
from s6e10 import tabm_deployment as stage
from s6e10.artifacts import write_json
from test_diversity_finalize import write_fixture

HAS_TORCH=importlib.util.find_spec('torch') is not None
if os.environ.get('REQUIRE_TABM_CPU_TEST')=='1' and not HAS_TORCH:raise RuntimeError('Actual Torch tests required')
CONFIG=stage.BaselineConfig(n_splits=2,threads=2,max_rounds=60,early_stopping=3,log_period=0)
NCONFIG=nn.TabMConfig(n_splits=2,max_epochs=3,patience=1,batch_size=64,threads=2,device='cpu',test_only_cpu=True)


class DeploymentPartitionTests(unittest.TestCase):
    def test_five_member_equal_seed_and_procedure_average(self):
        import pandas as pd
        config=stage.BaselineConfig();lock=dict(cat_weight=.25,cat_view='numeric_ratings',tabm_weight=.5,epochs=1,rounds={})
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);write_json(run/'manifest.json',{});write_json(run/'selection.json',lock)
            cache={};expected=[]
            for f in range(5):
                for i,m in enumerate(stage.active_models(lock)):
                    cache[f,m[0],m[1]]=(np.array([.01,.02,.03])*(f+1)*(i+1),dict(seconds=1.))
                lgb=np.column_stack([cache[f,'lgb',f'control_seed{s}'][0] for s in stage.SEEDS]).mean(1)
                core=.75*lgb+.25*cache[f,'cat','numeric_ratings'][0]
                expected.append(np.column_stack((core,.5*core+.5*cache[f,'tabm','tabm'][0])))
            ctx=dict(predict=pd.DataFrame(dict(id=[9,10,11])),mode='final_test')
            a,s=stage.aggregate(run,cache,{('fixture','x'):(None,dict(seconds=1.))},ctx,config,lock)
            np.testing.assert_array_equal(a['member_predictions'],np.array(expected))
            np.testing.assert_array_equal(a['predictions'],np.mean(expected,axis=0))
            self.assertEqual(s['completed_members'],[0,1,2,3,4]);self.assertTrue(s['submission_written'])
            cache[4,'tabm','tabm']=None
            a,s=stage.aggregate(run,cache,{('fixture','x'):(None,dict(seconds=1.))},ctx,config,lock)
            self.assertTrue(np.isnan(a['predictions']).all());self.assertFalse(s['submission_written'])

    def test_evaluation_excluded_from_every_fit_and_final_test_labels_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,train,test,_=write_fixture(Path(tmp));y=train.satisfaction.astype(int)
            for mode in stage.MODES:
                ctx=stage.layout(train,test,y,CONFIG,stage.SelectionProtocol(),mode);a=ctx['arrays']
                self.assertFalse(np.intersect1d(a['inner_fit'],a['inner_valid']).size)
                self.assertFalse(np.intersect1d(a['inner_fit'],a['sealed']).size)
                self.assertFalse(np.intersect1d(a['inner_valid'],a['sealed']).size)
                self.assertFalse(np.intersect1d(a['calibration'],a['evaluation']).size)
                np.testing.assert_array_equal(ctx['labels'].iloc[ctx['held']],-np.ones(len(ctx['held']),dtype=int))
                self.assertNotIn('satisfaction',ctx['frames'])
                for fit,held in ctx['splits']:
                    self.assertFalse(np.intersect1d(fit,held).size)
                    self.assertFalse(np.intersect1d(fit,a['evaluation']).size)
                    if mode=='development':self.assertFalse(np.intersect1d(fit,a['sealed']).size)
                if mode=='final_test':
                    np.testing.assert_array_equal(a['member_pool'],np.arange(len(train)))
                    np.testing.assert_array_equal(ctx['predict'].id,test.id)

    def test_production_notebook_defaults_and_shared_controller(self):
        for mode in stage.MODES:
            nb=build_tabm_deployment(mode);settings=''.join(nb['cells'][1]['source'])
            self.assertTrue(nb['metadata']['kaggle']['isGpuEnabled'])
            self.assertFalse(nb['metadata']['kaggle']['isInternetEnabled'])
            self.assertIn('FOLDS = None',settings)
            self.assertIn(f'MODE = {mode!r}',settings)
            self.assertIn('run_tabm_deployment',''.join(nb['cells'][4]['source']))
            for c in nb['cells']:
                if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
        for mode in ('unknown','',None):
            with self.assertRaises(ValueError):stage.validate_config(CONFIG,NCONFIG,mode)
        with self.assertRaises(ValueError):stage.validate_config(CONFIG,nn.TabMConfig(),'development')


@unittest.skipUnless(HAS_TORCH,'Actual optimizer/checkpoint tests required in dedicated NN CI')
class DeploymentActualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.data,cls.train,cls.test,cls.hashes=write_fixture(cls.root);cls.calls=[]
        cls.runs={};cls.contexts={};real=nn.train_network
        # Real full32/512/2 optimizer update and its saved state/predictions. A duplicated
        # exact-AUC plateau bounds fixture tuning; strict real stop/tie tests live in53.
        def bounded(processor,xf,xh,y,config,*modules,tune_y=None,fixed_epochs=None):
            cls.calls.append(dict(fit_rows=len(y),tune_y=tune_y,fixed_epochs=fixed_epochs))
            if fixed_epochs is not None:
                run=cls.current_run
                assert nn.read(run/'selection.json')['epochs']==fixed_epochs
            p,state,m=real(processor,xf,xh,y,config,*modules,fixed_epochs=fixed_epochs or 1)
            if tune_y is not None:
                score=float(roc_auc_score(tune_y,p));m['curve'][0]['auc']=score
                m['curve'].append(dict(m['curve'][0],epoch=2));m.update(best_auc=score,converged=True)
            return p,state,m
        cls.bounded=staticmethod(bounded)
        with contextlib.redirect_stdout(io.StringIO()),patch.object(nn,'train_network',side_effect=bounded):
            for mode in stage.MODES:
                run=cls.root/mode;cls.current_run=run;cls.runs[mode]=run
                csv=run/'submission.csv' if mode=='final_test' else None
                cls.contexts[mode]=stage.run_tabm_deployment(cls.data,run,mode,csv,CONFIG,NCONFIG,expected_hashes=cls.hashes)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def copy_run(self,mode='final_test'):
        root=Path(tempfile.mkdtemp());self.addCleanup(shutil.rmtree,root);run=root/'run'
        shutil.copytree(self.runs[mode],run);return run

    def audit(self,run,mode='final_test'):
        return stage.checked_producer(self.data,run,run/'submission.csv' if mode=='final_test' else None,self.hashes)

    def invoke(self,run,mode='final_test',folds=None):
        return stage.run_tabm_deployment(self.data,run,mode,run/'submission.csv' if mode=='final_test' else None,
            CONFIG,NCONFIG,folds=folds,expected_hashes=self.hashes)

    def test_complete_reader_and_fitting_replay_never_fit(self):
        with patch.object(stage,'create_model',side_effect=AssertionError('No fitting')),patch.object(
                nn,'torch_preflight',side_effect=AssertionError('Reader needs no GPU')):
            for mode,run in self.runs.items():
                result=self.audit(run,mode);self.assertEqual(result['summary']['status'],'complete')
                self.assertEqual(result['manifest']['source_sha256'],stage.source_fingerprint())
        with patch.object(stage,'create_model',side_effect=AssertionError('No fitting')):
            for mode,run in self.runs.items():self.assertEqual(self.invoke(run,mode),self.contexts[mode])

    def test_member_mean_csv_bytes_and_evaluation_scores(self):
        for mode,run in self.runs.items():
            result=self.audit(run,mode);a=result['arrays'];lock=result['lock']
            np.testing.assert_array_equal(a['predictions'],a['member_predictions'].mean(0))
            for f in range(CONFIG.n_splits):
                core=np.zeros(len(a['prediction_ids']))
                if lock['cat_weight']<1:core+=(1-lock['cat_weight'])*a['lgb_members'][f]
                if lock['cat_weight']>0:core+=lock['cat_weight']*a['cat_members'][f]
                np.testing.assert_array_equal(a['member_predictions'][f,:,0],core)
                selected=core if lock['tabm_weight']==0 else (1-lock['tabm_weight'])*core+lock['tabm_weight']*a['tabm_members'][f]
                np.testing.assert_array_equal(a['member_predictions'][f,:,1],selected)
            if mode=='development':
                self.assertFalse((run/'submission.csv').exists())
                self.assertEqual(result['summary']['averaged_auc']['selected'],roc_auc_score(a['evaluation_y'],a['predictions'][:,1]))
            else:
                self.assertNotIn('evaluation_y',a)
                self.assertNotIn(b'\r',(run/'submission.csv').read_bytes())
                stage.submission_check(run/'submission.csv',stage.load_data(self.data)[2],a)

    def test_actual_fixed_nn_has_no_tuning_labels_and_saved_state(self):
        self.assertTrue(any(c['tune_y'] is not None for c in self.calls))
        # Fixture inner selection may retain core. Exercise the same fixed helper explicitly
        # under a fixture lock; no fabricated prediction or optimizer state is used.
        run=self.copy_run('development');r=self.audit(run,'development');ctx=r['context']
        if r['lock']['tabm_weight']>0:
            self.assertTrue(any(c['fixed_epochs']==1 and c['tune_y'] is None for c in self.calls))
            folder=run/stage.folder_name(stage.NN_MODEL,0)
            with np.load(folder/'predictions.npz') as a:self.assertEqual(a['held_y'].size,0)
        else:
            lock=dict(r['lock'],tabm_weight=.25);write_json(run/'selection.json',lock)
            self.__class__.current_run=run
            with contextlib.redirect_stdout(io.StringIO()),patch.object(nn,'train_network',side_effect=self.bounded):
                state=stage.create_model(run,stage.NN_MODEL,ctx,CONFIG,NCONFIG,nn.torch_preflight(NCONFIG)[:3],0,lock)
            self.assertEqual(state[1]['best_epoch'],1);self.assertIsNone(state[1]['best_auc'])
            with np.load(run/stage.folder_name(stage.NN_MODEL,0)/'predictions.npz') as a:self.assertEqual(a['held_y'].size,0)

    def test_partial_has_no_csv_then_fixed_remaining_members(self):
        run=self.copy_run();r=self.audit(run)
        for name in ('submission.csv','summary.json','predictions.npz'):(run/name).unlink()
        for f in range(CONFIG.n_splits):
            for m in stage.active_models(r['lock']):shutil.rmtree(run/stage.folder_name(m,f))
        self.__class__.current_run=run
        with contextlib.redirect_stdout(io.StringIO()),patch.object(nn,'train_network',side_effect=self.bounded),patch.object(
                stage,'fit_lgb',wraps=stage.fit_lgb) as lf,patch.object(stage,'fit_cat',wraps=stage.fit_cat) as cf:
            partial=self.invoke(run,folds=[0]);self.assertEqual(partial['status'],'partial')
            self.assertFalse((run/'submission.csv').exists())
            self.assertEqual(self.invoke(run)['status'],'complete')
            for call in lf.call_args_list+cf.call_args_list:
                self.assertIn('rounds',call.kwargs);self.assertNotIn('yvalid',call.kwargs);self.assertNotIn('xvalid',call.kwargs)
        self.audit(run)

    def test_late_cache_corruption_stops_before_earlier_missing_fit(self):
        run=self.copy_run();r=self.audit(run);m=stage.active_models(r['lock'])[0]
        for name in ('submission.csv','summary.json','predictions.npz'):(run/name).unlink()
        shutil.rmtree(run/stage.folder_name(m,0))
        path=run/stage.folder_name(m,1)/'predictions.npz';path.write_bytes(path.read_bytes()+b'corrupt')
        with patch.object(stage,'create_model',side_effect=AssertionError('Must audit later first')),self.assertRaises(ValueError):self.invoke(run)

    def test_source_lock_bytes_and_published_missing_model_fail_without_fit(self):
        for corruption in ('source','lock','csv','missing_model','half_fit','orphan','preprocessing','weights'):
            run=self.copy_run();r=self.audit(run)
            if corruption=='source':
                m=nn.read(run/'manifest.json');m['source_sha256']='0'*64;write_json(run/'manifest.json',m)
            elif corruption=='lock':
                lock=nn.read(run/'selection.json');lock['epochs']+=1;write_json(run/'selection.json',lock)
            elif corruption=='csv':(run/'submission.csv').write_bytes(b'invalid')
            elif corruption=='missing_model':shutil.rmtree(run/stage.folder_name(stage.active_models(r['lock'])[0],0))
            elif corruption=='half_fit':(run/stage.folder_name(stage.TREES[0])/'summary.json').unlink()
            elif corruption=='orphan':(run/'summary.json').unlink()
            else:
                folder=run/stage.folder_name(stage.NN_MODEL)
                path=folder/('model.pt' if corruption=='weights' else 'preprocessing.npz');path.write_bytes(path.read_bytes()+b'tamper')
            with (self.subTest(corruption=corruption),patch.object(stage,'create_model',side_effect=AssertionError('No fit')),
                    self.assertRaises(ValueError)):self.invoke(run)

    def test_clean_embedded_source_without_public_tabm_imports(self):
        for mode in stage.MODES:
            with tempfile.TemporaryDirectory() as tmp:
                nb=build_tabm_deployment(mode);source=''.join(nb['cells'][2]['source']).replace('/kaggle/working',tmp.replace('\\','/'))
                settings=''.join(nb['cells'][1]['source']).replace('/kaggle/working',tmp.replace('\\','/'))
                script='import sys\nsys.modules["tabm"]=None\nsys.modules["rtdl_num_embeddings"]=None\n'+settings+source
                script+=f'\nfrom s6e10 import tabm_deployment as d\nassert d.source_fingerprint()=={stage.source_fingerprint()!r}\n'
                script+='from s6e10.tabm_comparison import TabMConfig\nd.nn.torch_preflight(TabMConfig(n_splits=2,max_epochs=3,patience=1,batch_size=64,threads=2,device="cpu",test_only_cpu=True))\n'
                path=Path(tmp)/'embedded.py';path.write_text(script,encoding='utf-8')
                result=subprocess.run([sys.executable,str(path)],cwd=tmp,capture_output=True,text=True,timeout=60)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
