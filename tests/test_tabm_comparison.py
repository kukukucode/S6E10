import contextlib
import importlib.util
import io
import json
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

from build_notebooks import build_tabm_comparison, build_tabm_blend
from s6e10 import tabm_comparison as stage
from s6e10 import tabm_blend as blend
from s6e10.artifacts import write_json
from s6e10.tabm_features import prepare_tabm_pair
from test_diversity_finalize import write_fixture

HAS_TORCH=importlib.util.find_spec('torch') is not None
if os.environ.get('REQUIRE_TABM_CPU_TEST')=='1' and not HAS_TORCH:raise RuntimeError('Actual Torch tests required')
CONFIG=stage.TabMConfig(n_splits=2,max_epochs=3,patience=1,batch_size=64,threads=2,device='cpu',test_only_cpu=True)


class TabMSelectionTests(unittest.TestCase):
    def test_strict_epoch_ties_and_cap_stop(self):
        self.assertEqual(stage.epoch_choice([dict(epoch=1,auc=.8),dict(epoch=2,auc=.8)],CONFIG), (1,.8))
        self.assertEqual(stage.epoch_choice([dict(epoch=1,auc=.8),dict(epoch=2,auc=.9),dict(epoch=3,auc=.9)],CONFIG),(2,.9))
        for values in ([.8,.9,.91],[.8],[.8,.8,.7],[float('nan'),.8]):
            with self.subTest(values=values),self.assertRaises(ValueError):
                stage.epoch_choice([dict(epoch=i+1,auc=v) for i,v in enumerate(values)],CONFIG)

    def test_nn_weight_grid_gain_threshold_and_zero_ties(self):
        y=np.array([0,1,0,1]);core=np.array([.1,.9,.2,.8]);nn=core.copy()
        w,s=blend.choose_tabm_weight(y,core,nn,.00005)
        self.assertEqual(w,0.)
        self.assertEqual(list(s),['0.0','0.1','0.25','0.5','1.0'])
        with patch('s6e10.tabm_blend.roc_auc_score',side_effect=[.8,.80005,.8,.8,.8]):
            self.assertEqual(blend.choose_tabm_weight(y,core,nn,.00005)[0],0.)
        with patch('s6e10.tabm_blend.roc_auc_score',side_effect=[.8,.801,.801,.8,.8]):
            self.assertEqual(blend.choose_tabm_weight(y,core,nn,.00005)[0],.1)

    def test_frozen_production_config_and_notebook_defaults(self):
        for kw in ({'device':'cpu'},{'max_epochs':100},{'n_splits':2},{'batch_size':1024},{'patience':True}):
            with self.subTest(kw=kw),self.assertRaises(ValueError):stage.TabMConfig(**kw)
        a,b=build_tabm_comparison(),build_tabm_blend()
        self.assertTrue(a['metadata']['kaggle']['isGpuEnabled'])
        self.assertFalse(b['metadata']['kaggle'].get('isGpuEnabled',False))
        self.assertIn('MAX_EPOCHS = 80',''.join(a['cells'][1]['source']))
        for nb in (a,b):
            for c in nb['cells']:
                if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')


@unittest.skipUnless(HAS_TORCH,'Actual Torch suite is required in dedicated NN CI')
class TabMNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.data,cls.train,_,cls.hashes=write_fixture(cls.root)
        cls.output=cls.root/'run';cls.calls=[]
        cls.modules=stage.torch_preflight(CONFIG)[:3]
        real=stage.train_network
        # Full-size architecture and real optimizer updates; plateau duplicates freeze epoch1.
        # Epoch-selection behavior is tested independently on actual tuning below.
        def bounded(processor,xf,xh,y,config,*modules,tune_y=None,fixed_epochs=None):
            cls.calls.append(dict(fit_rows=len(y),held_rows=len(xh[0]),tune_y=tune_y,fixed_epochs=fixed_epochs))
            if fixed_epochs is not None:
                fold=len(cls.calls)//2-1
                lock=stage.read(cls.output/f'lock_{fold}.json')
                assert lock['epochs']==fixed_epochs
            p,state,m=real(processor,xf,xh,y,config,*modules,fixed_epochs=1)
            if tune_y is not None:
                score=float(roc_auc_score(tune_y,p));m['curve'][0]['auc']=score
                m['curve'].append(dict(m['curve'][0],epoch=2));m.update(best_auc=score,converged=True)
            return p,state,m
        with contextlib.redirect_stdout(io.StringIO()),patch('s6e10.tabm_comparison.train_network',side_effect=bounded),patch(
                's6e10.tabm_comparison.prepare_tabm_pair',wraps=prepare_tabm_pair) as prepare:
            cls.summary=stage.run_tabm_comparison(cls.data,cls.output,CONFIG,expected_hashes=cls.hashes)
            cls.prepare_calls=prepare.call_args_list

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_fit_boundaries_lock_before_outer_and_no_held_labels(self):
        manifest=stage.read(self.output/'manifest.json')
        with np.load(self.output/'split.npz') as a:dev=a['development'];sealed=a['sealed']
        labels=self.train.satisfaction.iloc[dev].astype(int).reset_index(drop=True)
        frames=self.train.iloc[dev].reset_index(drop=True)
        splits,_=stage.make_splits(labels,2,manifest['selection']['outer_seed'])
        for f,(outer_fit,outer_held) in enumerate(splits):
            fit,held=stage.inner_split(outer_fit,labels,f,stage.SelectionProtocol())
            for i,(expected_fit,expected_held) in enumerate(((fit,held),(outer_fit,outer_held))):
                args=self.prepare_calls[2*f+i].args
                np.testing.assert_array_equal(args[0].id,frames.id.iloc[expected_fit])
                np.testing.assert_array_equal(args[1].id,frames.id.iloc[expected_held])
                self.assertFalse(np.intersect1d(dev[expected_fit],sealed).size)
                self.assertFalse(np.intersect1d(expected_fit,expected_held).size)
            self.assertIsNone(self.calls[2*f+1]['tune_y'])
            self.assertEqual(self.calls[2*f+1]['fixed_epochs'],1)
            with np.load(self.output/f'outer_{f}/predictions.npz') as q:self.assertEqual(q['held_y'].size,0)
        self.assertEqual(self.summary['status'],'complete')
        self.assertFalse(self.summary['sealed_evaluated'] or self.summary['submission_written'])

    def test_actual_inner_training_strict_tie_and_best_weights(self):
        args=self.prepare_calls[0].args;processor,xf,xh=prepare_tabm_pair(*args)
        with contextlib.redirect_stdout(io.StringIO()),patch('s6e10.tabm_comparison.roc_auc_score',side_effect=[.8,.8]):
            p,weights,m=stage.train_network(processor,xf,xh,args[2],CONFIG,*self.modules,tune_y=np.zeros(len(xh[0])))
        self.assertEqual(m['best_epoch'],1);self.assertTrue(m['converged']);self.assertEqual(len(m['curve']),2)
        torch,tabm,embedding=self.modules
        numeric=embedding.PiecewiseLinearEmbeddings(embedding.compute_bins(torch.from_numpy(xf[0]),n_bins=48),
            d_embedding=16,activation=False,version='B')
        model=tabm.TabM.make(n_num_features=xf[0].shape[1],cat_cardinalities=processor.cardinalities,
            num_embeddings=numeric,d_out=1,k=32,d_block=512,n_blocks=2,dropout=.1,arch_type='tabm')
        model.load_state_dict(weights);model.eval()
        with torch.inference_mode():
            replay=torch.sigmoid(model(torch.from_numpy(xh[0]),torch.from_numpy(xh[1])).float().squeeze(-1)).mean(1).numpy().astype(np.float64)
        np.testing.assert_array_equal(p,replay)

    def test_whole_reader_and_complete_cache_never_fit(self):
        with patch('s6e10.tabm_comparison.train_network',side_effect=AssertionError('No training')),patch(
                's6e10.tabm_comparison.prepare_tabm_pair',side_effect=AssertionError('No preprocessing')):
            result=stage.checked_producer(self.data,self.output,self.hashes)
            self.assertEqual(result['manifest']['source_sha256'],stage.source_fingerprint())
            self.assertEqual(stage.run_tabm_comparison(self.data,self.output,CONFIG,expected_hashes=self.hashes),self.summary)

    def test_late_corruption_before_missing_fit_partial_and_source_stop(self):
        for case in ('late','partial','lock','summary','source','split'):
            with self.subTest(case=case),tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp)/'run';shutil.copytree(self.output,run)
                if case=='late':
                    # Remove early fit/aggregate to simulate missing work; corrupt a later completed fit.
                    shutil.rmtree(run/'outer_0');(run/'summary.json').unlink();(run/'predictions.npz').unlink()
                    with (run/'outer_1/model.pt').open('ab') as h:h.write(b'corrupt')
                elif case=='partial':(run/'inner_1/summary.json').unlink()
                elif case=='lock':
                    m=stage.read(run/'lock_1.json');m['epochs']=2;write_json(run/'lock_1.json',m)
                elif case=='summary':
                    m=stage.read(run/'summary.json');m['pooled_auc']=.99;write_json(run/'summary.json',m)
                elif case=='source':
                    m=stage.read(run/'manifest.json');m['source_sha256']='wrong';write_json(run/'manifest.json',m)
                elif case=='split':(run/'split.npz').write_bytes(b'wrong')
                with patch('s6e10.tabm_comparison.train_network',side_effect=AssertionError('No new fitting')),self.assertRaises(ValueError):
                    stage.run_tabm_comparison(self.data,run,CONFIG)

    def test_embedded_sources_identity_in_clean_process(self):
        for builder in (build_tabm_comparison,build_tabm_blend):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);nb=builder();source=''.join(nb['cells'][2]['source']).replace('/kaggle/working',root.as_posix())
                script="import sys, importlib\nfrom pathlib import Path\nsys.modules['tabm']=None\nsys.modules['rtdl_num_embeddings']=None\n"
                script+=''.join(nb['cells'][1]['source']).replace('/kaggle/working',root.as_posix())
                script+=source
                script+=f"\nfrom s6e10 import tabm_comparison as t\nassert t.source_fingerprint()=={stage.source_fingerprint()!r}\n"
                if builder is build_tabm_blend:
                    script+=f"from s6e10 import tabm_blend as b\nassert b.source_fingerprint()=={blend.source_fingerprint()!r}\n"
                path=root/'probe.py';path.write_text(script,encoding='utf-8')
                r=subprocess.run([sys.executable,str(path)],cwd=root,capture_output=True,text=True,timeout=120)
                self.assertEqual(r.returncode,0,r.stdout+r.stderr)


if __name__=='__main__':unittest.main()
