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

from build_notebooks import build_tabm_seed_diagnostic
from s6e10 import tabm_seed_diagnostic as stage
from s6e10 import tabm_deployment as base
from s6e10.artifacts import write_json
from test_diversity_finalize import write_fixture

HAS_TORCH=importlib.util.find_spec('torch') is not None
if os.environ.get('REQUIRE_TABM_CPU_TEST')=='1' and not HAS_TORCH:raise RuntimeError('Actual Torch tests required')


class SeedNotebookTests(unittest.TestCase):
    def test_production_notebook_and_reference_discovery(self):
        nb=build_tabm_seed_diagnostic()
        self.assertTrue(nb['metadata']['kaggle']['isGpuEnabled'])
        self.assertFalse(nb['metadata']['kaggle']['isInternetEnabled'])
        self.assertIn('FOLDS = None',''.join(nb['cells'][1]['source']))
        for c in nb['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):stage.find_reference(root=tmp)
            p=Path(tmp);write_json(p/'manifest.json',{})
            with patch.object(stage,'REFERENCE_MANIFEST',stage.fingerprint(p/'manifest.json')):
                self.assertEqual(stage.find_reference(root=tmp),p)
                other=p/'duplicate';other.mkdir();shutil.copyfile(p/'manifest.json',other/'manifest.json')
                with self.assertRaises(FileNotFoundError):stage.find_reference(root=tmp)


@unittest.skipUnless(HAS_TORCH,'Actual optimizer/checkpoint tests required in dedicated NN CI')
class SeedActualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.data,_,_,cls.hashes=write_fixture(cls.root);cls.ref=cls.root/'reference'
        cfg=base.BaselineConfig(n_splits=2,threads=2,max_rounds=60,early_stopping=3,log_period=0)
        ncfg=base.nn.TabMConfig(n_splits=2,max_epochs=3,patience=1,batch_size=64,
            threads=2,device='cpu',test_only_cpu=True)
        real=base.nn.train_network;original_lock=base.selection_lock
        # Real full architecture/optimizer/checkpoint, bounded fixture tuning. Force an
        # active NN fixture arm so controller tests do not depend on a random tiny-data win.
        def bounded(processor,xf,xh,y,config,*modules,tune_y=None,fixed_epochs=None):
            p,state,m=real(processor,xf,xh,y,config,*modules,fixed_epochs=fixed_epochs or 1)
            if tune_y is not None:
                score=float(roc_auc_score(tune_y,p));m['curve'][0]['auc']=score
                m['curve'].append(dict(m['curve'][0],epoch=2));m.update(best_auc=score,converged=True)
            return p,state,m
        def fixture_lock(*args):
            value=original_lock(*args);value['tabm_weight']=.5;return value
        cls.selector=patch.object(base,'selection_lock',side_effect=fixture_lock);cls.selector.start()
        try:
            with contextlib.redirect_stdout(io.StringIO()),patch.object(base.nn,'train_network',side_effect=bounded):
                base.run_tabm_deployment(cls.data,cls.ref,'development',config=cfg,nn_config=ncfg,expected_hashes=cls.hashes)
            cls.diagnostic_root=cls.root/'diagnostic'
            with contextlib.redirect_stdout(io.StringIO()),patch.object(base.nn,'train_network',wraps=real) as spy:
                cls.summary=stage.run_seed_diagnostic(cls.data,cls.ref,cls.diagnostic_root,expected_hashes=cls.hashes)
                cls.calls=spy.call_args_list
        except BaseException:
            cls.selector.stop();cls.tmp.cleanup();raise

    @classmethod
    def tearDownClass(cls):cls.selector.stop();cls.tmp.cleanup()

    def copy_result(self):
        root=Path(tempfile.mkdtemp());self.addCleanup(shutil.rmtree,root);run=root/'diagnostic'
        shutil.copytree(self.diagnostic_root,run);return run

    def test_actual_rng_isolated_held_excluded_and_exact_average(self):
        self.assertEqual([c.args[4].seed for c in self.calls],[9001,9002])
        for c in self.calls:
            self.assertIsNone(c.kwargs['tune_y']);self.assertEqual(c.kwargs['fixed_epochs'],1)
        with (patch.object(base.nn,'torch_preflight',side_effect=AssertionError('Portable reader')),
              patch.object(base.nn,'train_network',side_effect=AssertionError('No fitting'))):
            result=stage.checked_result(self.data,self.ref,self.diagnostic_root,self.hashes)
        a=result['arrays'];ref=result['reference'];ctx=ref['context']
        np.testing.assert_array_equal(a['candidate_predictions'],a['candidate_member_predictions'].mean(0))
        np.testing.assert_array_equal(a['candidate_member_predictions'],
            .5*ref['arrays']['member_predictions'][:,:,0]+.5*a['candidate_tabm_members'])
        self.assertEqual(self.summary['averaged_auc']['candidate_blend'],roc_auc_score(a['evaluation_y'],a['candidate_predictions']))
        self.assertFalse(self.summary['adoption_allowed']);self.assertFalse((self.diagnostic_root/'submission.csv').exists())
        for i in range(2):
            ident=base.nn.read(self.diagnostic_root/f'member_{i}/identity.json')
            self.assertEqual(ident['feature_seed'],42+i)
            with np.load(self.diagnostic_root/f'member_{i}/predictions.npz') as p:
                self.assertEqual(p['held_y'].size,0)
                self.assertFalse(np.intersect1d(p['fit'],ctx['arrays']['evaluation']).size)
                self.assertFalse(np.intersect1d(p['fit'],ctx['arrays']['sealed']).size)
            stage.preprocessing_equal(self.diagnostic_root/f'member_{i}',self.ref/f'member_{i}_tabm_tabm')
        self.assertFalse(np.array_equal(a['candidate_tabm_members'],ref['arrays']['tabm_members']))

    def test_complete_run_no_refits_and_runtime_mismatch_stops(self):
        with patch.object(stage,'create_member',side_effect=AssertionError('No refit')):
            self.assertEqual(stage.run_seed_diagnostic(self.data,self.ref,self.diagnostic_root,expected_hashes=self.hashes),self.summary)
        real=base.nn.torch_preflight
        def wrong(config):
            t,m,e,c,v=real(config);v=dict(v,torch='changed');return t,m,e,c,v
        with patch.object(base.nn,'torch_preflight',side_effect=wrong),patch.object(
                stage,'create_member',side_effect=AssertionError('No fitting')),self.assertRaisesRegex(ValueError,'runtime'):
            stage.run_seed_diagnostic(self.data,self.ref,self.root/'wrong_runtime',expected_hashes=self.hashes)

    def test_later_corruption_stops_before_any_missing_fit(self):
        run=self.copy_result()
        for k in ('summary.json','predictions.npz'):(run/k).unlink()
        shutil.rmtree(run/'member_0');p=run/'member_1/model.pt';p.write_bytes(p.read_bytes()+b'corrupt')
        with (patch.object(stage,'create_member',side_effect=AssertionError('Must check later fit')),
              self.assertRaises(ValueError)):stage.run_seed_diagnostic(self.data,self.ref,run,expected_hashes=self.hashes)

    def test_partial_no_auc_then_complete_and_appended_aggregate_rejected(self):
        run=self.copy_result()
        for k in ('summary.json','predictions.npz'):(run/k).unlink()
        shutil.rmtree(run/'member_1')
        with patch.object(stage,'create_member',side_effect=AssertionError('Requested cached member only')):
            partial=stage.run_seed_diagnostic(self.data,self.ref,run,folds=[0],expected_hashes=self.hashes)
        self.assertEqual(partial['status'],'partial');self.assertNotIn('averaged_auc',partial)
        with np.load(run/'predictions.npz') as a:self.assertTrue(np.isnan(a['candidate_predictions']).all())
        with contextlib.redirect_stdout(io.StringIO()):
            completed=stage.run_seed_diagnostic(self.data,self.ref,run,expected_hashes=self.hashes)
        self.assertEqual(completed['status'],'complete')
        p=run/'predictions.npz';p.write_bytes(p.read_bytes()+b'append')
        with self.assertRaises(ValueError):stage.checked_result(self.data,self.ref,run,self.hashes)

    def test_embedded_package_preserves_reference_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            nb=build_tabm_seed_diagnostic();script='sys_modules_unused = None\n'
            script+=''.join(nb['cells'][1]['source'])+''.join(nb['cells'][2]['source'])
            script=script.replace('/kaggle/working',Path(tmp).as_posix())
            script+='\nfrom s6e10 import tabm_seed_diagnostic as d\n'
            script+=f'assert d.source_fingerprint()=={stage.source_fingerprint()!r}\n'
            p=Path(tmp)/'probe.py';p.write_text(script,encoding='utf-8')
            proc=subprocess.run([sys.executable,str(p)],cwd=tmp,capture_output=True,text=True,timeout=60)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)


if __name__=='__main__':unittest.main()
