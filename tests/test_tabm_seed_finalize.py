import contextlib
import importlib.util
import io
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from build_notebooks import build_tabm_seed_finalize
from s6e10 import tabm_seed_finalize as d
from test_diversity_finalize import write_fixture

HAS_TORCH=importlib.util.find_spec('torch') is not None
if os.environ.get('REQUIRE_TABM_CPU_TEST')=='1' and not HAS_TORCH:raise RuntimeError('Actual Torch tests required')


class SeedFinalizeNotebookTests(unittest.TestCase):
    def test_clean_embedded_source_and_devices(self):
        for gpu in (False,True):
            nb=build_tabm_seed_finalize(gpu)
            self.assertEqual(nb['metadata']['kaggle']['isGpuEnabled'],gpu)
            self.assertFalse(nb['metadata']['kaggle']['isInternetEnabled'])
            for cell in nb['cells']:
                if cell['cell_type']=='code':compile(''.join(cell['source']),cell['id'],'exec')
            with tempfile.TemporaryDirectory() as tmp:
                script=''.join(nb['cells'][1]['source'])+''.join(nb['cells'][2]['source'])
                script=script.replace('/kaggle/working',Path(tmp).as_posix())
                script+='\nfrom s6e10 import tabm_seed_finalize as d\n'
                script+=f'assert d.source_fingerprint()=={d.source_fingerprint()!r}\n'
                script+=f'assert Path(d.__file__).resolve().parent==Path({str(Path(tmp)/"s6e10")!r}).resolve()\n'
                p=Path(tmp)/'probe.py';p.write_text(script,encoding='utf-8')
                proc=subprocess.run([sys.executable,str(p)],cwd=tmp,text=True,capture_output=True,timeout=60)
                self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)


@unittest.skipUnless(HAS_TORCH,'Dedicated NN job executes real optimizer/checkpoint work')
class SeedFinalizeActualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.data,_,_,cls.hashes=write_fixture(cls.root)
        cls.cpu=cls.root/'cpu';cls.gpu=cls.root/'gpu'
        cls.config=d.base.BaselineConfig(n_splits=2,threads=2,max_rounds=60,early_stopping=3,log_period=0)
        cls.nconfig=d.base.nn.TabMConfig(n_splits=2,threads=2,max_epochs=3,patience=1,batch_size=64,device='cpu',test_only_cpu=True)
        cls.real=d.base.nn.train_network
        def bounded(processor,xf,xh,y,config,*modules,tune_y=None,fixed_epochs=None):
            p,state,m=cls.real(processor,xf,xh,y,config,*modules,fixed_epochs=fixed_epochs or 1)
            if tune_y is not None:
                auc=float(roc_auc_score(tune_y,p));m['curve'][0]['auc']=auc
                m['curve'].append(dict(m['curve'][0],epoch=2));m.update(best_auc=auc,converged=True)
            return p,state,m
        cls.bounded=staticmethod(bounded)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                d.run_cpu_core(cls.data,cls.cpu,cls.config,cls.nconfig,expected_hashes=cls.hashes)
                with patch.object(d.base.nn,'train_network',side_effect=bounded) as spy:
                    cls.summary=d.run_gpu_finalize(cls.data,cls.cpu,cls.gpu,cls.hashes)
                    cls.calls=spy.call_args_list
            cls.ref=d.checked_cpu(cls.data,cls.cpu,cls.hashes)
        except BaseException:cls.tmp.cleanup();raise

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def copy_gpu(self):
        root=Path(tempfile.mkdtemp());self.addCleanup(shutil.rmtree,root)
        target=root/'gpu';shutil.copytree(self.gpu,target);return target

    def test_nested_rows_rng_selection_and_csv_mean(self):
        c=self.ref['context'];select=c['arrays']['selection'];sealed=c['arrays']['sealed']
        self.assertFalse(np.intersect1d(select,np.concatenate([c['arrays']['tune_fit'],c['arrays']['tune_valid']])).size)
        for fit,_ in c['splits']['calibration']:
            self.assertFalse(np.intersect1d(fit,select).size);self.assertFalse(np.intersect1d(fit,sealed).size)
        self.assertTrue(np.all(c['labels'].iloc[c['splits']['calibration'][0][1]]==-1))
        self.assertEqual([call.args[4].seed for call in self.calls[:5]],[42,42,9001,42,9002])
        self.assertIsNotNone(self.calls[0].kwargs['tune_y'])
        for call in self.calls[1:]:self.assertIsNone(call.kwargs['tune_y'])
        with patch.object(d.base.nn,'torch_preflight',side_effect=AssertionError('Portable reader')):
            checked=d.checked_gpu(self.data,self.cpu,self.gpu,self.hashes)
        a=checked['arrays'];np.testing.assert_array_equal(a['predictions'],a['member_predictions'].mean(0))
        d.csv_check(self.gpu,self.ref,a)
        choice=checked['selection'];self.assertEqual(choice['selected'],'diversified' if choice['delta']>.00005 else 'control')
        for i in range(2):
            seed=d.selected_seed(choice,i);m=d.base.nn.read(self.gpu/d.stem('final',i,'nn',seed)/'identity.json')
            self.assertEqual(m['feature_seed'],42+i);self.assertEqual(m['model_seed'],seed)
            with np.load(self.gpu/d.stem('final',i,'nn',seed)/'predictions.npz') as v:
                self.assertEqual(v['held_y'].size,0);np.testing.assert_array_equal(v['held_ids'],a['test_ids'])

    def test_complete_cache_never_refits_and_later_corruption_precedes_missing_fit(self):
        with patch.object(d,'create_tree',side_effect=AssertionError('No refit')),patch.object(d,'create_nn',side_effect=AssertionError('No refit')):
            self.assertEqual(d.run_gpu_finalize(self.data,self.cpu,self.gpu,self.hashes),self.summary)
        run=self.copy_gpu();choice=d.base.nn.read(run/'selection.json')
        for k in ('summary.json','predictions.npz','submission.csv'):(run/k).unlink()
        shutil.rmtree(run/d.stem('final',0,'nn',d.selected_seed(choice,0)))
        model=run/d.stem('final',1,'nn',d.selected_seed(choice,1))/'model.pt';model.write_bytes(model.read_bytes()+b'append')
        with patch.object(d,'create_tree',side_effect=AssertionError('Check later cache first')),patch.object(d,'create_nn',side_effect=AssertionError('Check later cache first')),self.assertRaises(ValueError):
            d.run_gpu_finalize(self.data,self.cpu,run,self.hashes)

    def test_cpu_reference_tamper_and_aggregate_append_rejected(self):
        run=self.copy_gpu();p=run/'predictions.npz';p.write_bytes(p.read_bytes()+b'append')
        with self.assertRaises(ValueError):d.checked_gpu(self.data,self.cpu,run,self.hashes)
        root=Path(tempfile.mkdtemp());self.addCleanup(shutil.rmtree,root);cpu=root/'cpu';shutil.copytree(self.cpu,cpu)
        p=cpu/d.stem('final',1,'lgb',3407)/'model.txt';p.write_bytes(p.read_bytes()+b'append')
        with patch.object(d.base.nn,'torch_preflight',side_effect=AssertionError('Audit first')),self.assertRaises(ValueError):
            d.run_gpu_finalize(self.data,cpu,root/'gpu',self.hashes)

    def test_budget_partial_no_csv_then_complete_resume(self):
        run=self.copy_gpu()
        for k in ('summary.json','predictions.npz','submission.csv','selection.json'):(run/k).unlink()
        for p in run.iterdir():
            if p.is_dir() and not p.name.startswith('tune_'):shutil.rmtree(p)
        with patch.object(d,'create_tree',side_effect=AssertionError('Budget stop before fit')),patch.object(d,'create_nn',side_effect=AssertionError('Budget stop before fit')):
            result=d.run_gpu_finalize(self.data,self.cpu,run,self.hashes,gpu_budget_seconds=.001)
        self.assertEqual(result['status'],'partial')
        partial=d.checked_gpu(self.data,self.cpu,run,self.hashes,require_complete=False)
        self.assertIsNone(partial['summary']['selection_auc']);self.assertFalse((run/'submission.csv').exists())
        restored=run.parent/'restored'
        with patch.object(d,'create_tree',side_effect=AssertionError('Budget pause')),patch.object(d,'create_nn',side_effect=AssertionError('Budget pause')):
            d.run_gpu_finalize(self.data,self.cpu,restored,self.hashes,gpu_budget_seconds=.001,previous_run=run)
        self.assertTrue((restored/'resume_import.json').is_file())
        d.checked_gpu(self.data,self.cpu,restored,self.hashes,require_complete=False)
        with self.assertRaisesRegex(ValueError,'empty'):
            d.run_gpu_finalize(self.data,self.cpu,restored,self.hashes,previous_run=run)
        with contextlib.redirect_stdout(io.StringIO()):result=d.run_gpu_finalize(self.data,self.cpu,restored,self.hashes)
        self.assertEqual(result['status'],'complete')

    def test_threshold_policy_and_both_final_schedule_branches(self):
        _,_,_,cache=d.gpu_state(self.gpu,self.ref)
        for control,candidate,expected in ((.8,.8,'control'),(.8,.8001,'diversified')):
            with patch.object(d,'roc_auc_score',side_effect=[control,candidate]):
                self.assertEqual(d.derive_selection(self.gpu,self.ref,cache)['selected'],expected)
        run=self.copy_gpu()
        for k in ('summary.json','predictions.npz','submission.csv','selection.json'):(run/k).unlink()
        for p in run.iterdir():
            if p.is_dir() and p.name.startswith('final_'):shutil.rmtree(p)
        # Fixture-only selection override exercises the otherwise unvisited final RNG
        # branch. Every final model, optimizer and prediction remains an actual fit.
        original=d.derive_selection
        other='control' if self.summary['selected']=='diversified' else 'diversified'
        def fixture_choice(*args):
            result=original(*args)
            if result is not None:result['selected']=other
            return result
        with contextlib.redirect_stdout(io.StringIO()),patch.object(d,'derive_selection',side_effect=fixture_choice),patch.object(d.base.nn,'train_network',wraps=type(self).real) as spy:
            result=d.run_gpu_finalize(self.data,self.cpu,run,self.hashes)
            checked=d.checked_gpu(self.data,self.cpu,run,self.hashes)
        self.assertEqual(result['selected'],other)
        self.assertEqual([c.args[4].seed for c in spy.call_args_list],[9001,9002] if other=='diversified' else [42,42])
        np.testing.assert_array_equal(checked['arrays']['predictions'],checked['arrays']['member_predictions'].mean(0))

    def test_spawned_workers_have_isolated_rng_and_reproduce_cpu_fits(self):
        run=self.copy_gpu()
        for k in ('summary.json','predictions.npz','submission.csv','selection.json'):(run/k).unlink()
        for p in run.iterdir():
            if p.is_dir() and p.name.startswith('final_'):shutil.rmtree(p)
        for seed in (42,9001):shutil.rmtree(run/d.stem('calibration',0,'nn',seed))
        lock=d.base.nn.read(run/'fit_lock.json')
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as executor:
            futures=[executor.submit(d.nn_worker,str(self.data),str(run),self.config.to_dict(),asdict(self.nconfig),
                asdict(self.ref['protocol']),'calibration',0,seed,lock,None,self.hashes) for seed in (42,9001)]
            for f in futures:f.result(timeout=90)
        for seed in (42,9001):
            fit=d.checked_fit(run,self.ref['context'],self.config,self.nconfig,'calibration',0,'nn',seed,lock,None)
            with np.load(self.gpu/d.stem('calibration',0,'nn',seed)/'predictions.npz') as p:
                np.testing.assert_array_equal(fit[0],p['predictions'])


if __name__=='__main__':unittest.main()
