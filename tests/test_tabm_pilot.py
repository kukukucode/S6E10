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
import pandas as pd

from build_notebooks import ROOT, build_tabm_pilot
from s6e10 import tabm_pilot as stage
from s6e10.artifacts import write_json
from s6e10.audit import fingerprint
from s6e10.tabm_features import TabMPreprocessor, prepare_tabm_pair
from test_diversity_finalize import write_fixture
from test_train import training_fixture

HAS_TORCH = importlib.util.find_spec('torch') is not None
if os.environ.get('REQUIRE_TABM_CPU_TEST') == '1' and not HAS_TORCH:
    raise RuntimeError('Dedicated NN CI must execute actual Torch tests')


class TabMPreprocessingTests(unittest.TestCase):
    def test_medians_missing_flags_constants_fit_vocabulary_known_answers(self):
        frame = pd.DataFrame(dict(value=[1.,3.,np.nan,7.],constant=[5.]*4,allmissing=[np.nan]*4,
            category=pd.Categorical(['z','a',None,'z'],categories=['a','z','held_only'])))
        processor = TabMPreprocessor().fit(frame)
        self.assertEqual(processor.medians.tolist(),[3.,5.,0.])
        self.assertEqual(processor.mask.tolist(),[True,False,False,True,False,False])
        self.assertEqual(processor.vocabularies,{'category':['a','z']})
        self.assertEqual(processor.cardinalities,[3])
        numeric,cats = processor.transform(frame)
        self.assertEqual(numeric.dtype,np.float32)
        self.assertEqual(cats.dtype,np.int64)
        self.assertEqual(cats[:,0].tolist(),[2,1,0,2])
        held = pd.DataFrame(dict(value=[1e6,np.nan],constant=[-10.,9.],allmissing=[3.,4.],
            category=pd.Categorical(['held_only',None])))
        before = processor.state()
        actual = processor.transform(held)
        self.assertEqual(actual[1][:,0].tolist(),[0,0])
        self.assertTrue(np.isfinite(actual[0]).all())
        for key,array in before[1].items():
            np.testing.assert_array_equal(array,processor.state()[1][key])
        self.assertEqual(processor.transform(held.iloc[:0])[0].shape,(0,2))

    def test_transform_rejects_column_order_and_infinity(self):
        frame = pd.DataFrame(dict(a=[1.,2.,3.],b=[4.,5.,6.]))
        processor = TabMPreprocessor().fit(frame)
        with self.assertRaises(ValueError):processor.transform(frame[['b','a']])
        frame.loc[0,'a'] = np.inf
        with self.assertRaises(ValueError):processor.transform(frame)
        with self.assertRaises(ValueError):TabMPreprocessor().fit(frame)
        with self.assertRaises(ValueError):TabMPreprocessor().fit(pd.DataFrame({'a':[1.,1.]}))

    def test_held_predictors_labels_and_ids_do_not_affect_fitted_features(self):
        train,_,_ = training_fixture()
        fit,held = train.iloc[:100].copy(),train.iloc[100:130].copy()
        processor,fit_arrays,_ = prepare_tabm_pair(fit,held,fit.satisfaction.astype(int),42)
        held.loc[:,'Age'] = 100000
        held.loc[:,'Flight Distance'] = -10000
        held.loc[:,'Gender'] = 'unseen'
        held.loc[:,'satisfaction'] = False
        held.loc[:,'id'] = -1
        other,new_fit,held_arrays = prepare_tabm_pair(fit,held,fit.satisfaction.astype(int),42)
        self.assertEqual(processor.state()[0],other.state()[0])
        for before,after in zip(fit_arrays,new_fit):np.testing.assert_array_equal(before,after)
        for key,array in processor.state()[1].items():np.testing.assert_array_equal(array,other.state()[1][key])
        self.assertTrue((held_arrays[1][:,0]==0).all())

    def test_explicit_cpu_identity_and_strict_settings(self):
        for kwargs in ({'device':'cpu'},{'test_only_cpu':True},{'test_only_cpu':1},
                       {'epochs':0},{'batch_size':True},{'seed':2026},{'device':'cuda:1'}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):stage.TabMPilotConfig(**kwargs)
        self.assertEqual(stage.TabMPilotConfig().device,'cuda:0')

    def test_notebook_embeds_pinned_source_licenses_and_gpu_default(self):
        notebook = build_tabm_pilot()
        self.assertTrue(notebook['metadata']['kaggle']['isGpuEnabled'])
        self.assertFalse(notebook['metadata']['kaggle']['isInternetEnabled'])
        settings=''.join(notebook['cells'][1]['source'])
        self.assertIn("DEVICE = 'cuda:0'",settings)
        self.assertIn('TEST_ONLY_CPU = False',settings)
        source=''.join(notebook['cells'][2]['source'])
        for name in ('LICENSE.tabm','LICENSE.rtdl','PROVENANCE.json'):
            self.assertIn(name,source)
        for cell in notebook['cells']:
            if cell['cell_type']=='code':compile(''.join(cell['source']),cell['id'],'exec')
        provenance=json.loads((ROOT/'s6e10/_tabm_vendor/PROVENANCE.json').read_text())
        for name in ('tabm','rtdl_num_embeddings'):
            path=ROOT/f's6e10/_tabm_vendor/{name}.py'
            self.assertEqual(fingerprint(path),provenance[name]['vendored_sha256'])
        original=(ROOT/'s6e10/_tabm_vendor/tabm.py').read_text().replace(
            'from . import rtdl_num_embeddings\n','import rtdl_num_embeddings\n')
        import hashlib
        self.assertEqual(hashlib.sha256(original.encode()).hexdigest(),provenance['tabm']['original_sha256'])


@unittest.skipUnless(HAS_TORCH,'Actual NN smoke runs in dedicated Torch CI')
class TabMActualCPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.data,cls.train,_,cls.hashes=write_fixture(cls.root)
        cls.output=cls.root/'run'
        cls.config=stage.TabMPilotConfig(device='cpu',test_only_cpu=True,n_splits=2,epochs=1,batch_size=64,threads=2)
        with contextlib.redirect_stdout(io.StringIO()),patch('s6e10.tabm_pilot.prepare_tabm_pair',wraps=prepare_tabm_pair) as prepare:
            cls.summary=stage.run_tabm_pilot(cls.data,cls.output,cls.config,expected_hashes=cls.hashes)
            cls.prepare_args=prepare.call_args.args

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_actual_training_fit_boundaries_and_finite_checkpoint_probabilities(self):
        self.assertEqual(self.summary['status'],'complete')
        self.assertIsNone(self.summary['auc'])
        self.assertFalse(self.summary['candidate_eligibility_decided'])
        self.assertIsNone(self.summary['peak_allocated_bytes'])
        with np.load(self.output/'split.npz') as split:
            dev=split['development'];fit=split['inner_fit'];held=split['inference_indices']
            np.testing.assert_array_equal(self.prepare_args[0].id,self.train.id.iloc[dev[fit]])
            np.testing.assert_array_equal(self.prepare_args[1].id,self.train.id.iloc[dev[held]])
            np.testing.assert_array_equal(self.prepare_args[2],self.train.satisfaction.iloc[dev[fit]].astype(int))
            self.assertFalse(np.intersect1d(fit,np.r_[split['inner_valid'],split['outer_held']]).size)
            self.assertFalse(np.intersect1d(dev[fit],split['sealed']).size)
        with np.load(self.output/'predictions.npz') as predictions:
            self.assertTrue(np.isfinite(predictions['predictions']).all())
            self.assertTrue(((predictions['predictions']>=0)&(predictions['predictions']<=1)).all())
        # Independently create the same initial model: saved output weights must have updated.
        torch,tabm,embeddings,*_=stage.torch_preflight(self.config)
        processor,arrays,_=prepare_tabm_pair(*self.prepare_args)
        bins=embeddings.compute_bins(torch.from_numpy(arrays[0]),n_bins=48)
        model=tabm.TabM.make(n_num_features=arrays[0].shape[1],cat_cardinalities=processor.cardinalities,
            num_embeddings=embeddings.PiecewiseLinearEmbeddings(bins,d_embedding=16,activation=False,version='B'),
            d_out=1,k=32,d_block=512,n_blocks=2,dropout=.1,arch_type='tabm')
        trained=torch.load(self.output/'model.pt',weights_only=True)
        self.assertFalse(torch.equal(model.output.weight,trained['output.weight']))
        self.assertTrue(all(torch.isfinite(v).all() for v in trained.values()))

    def test_complete_cache_audit_never_trains_or_refits_preprocessing(self):
        with patch('s6e10.tabm_pilot.train_resource',side_effect=AssertionError('No training')),patch(
                's6e10.tabm_pilot.prepare_tabm_pair',side_effect=AssertionError('No preprocessing refit')):
            self.assertEqual(stage.run_tabm_pilot(self.data,self.output,self.config,expected_hashes=self.hashes),self.summary)

    def test_corrupted_artifacts_partial_run_changed_source_or_settings_stop(self):
        for name in ('model.pt','split.npz','preprocessing.npz','preprocessing.json','predictions.npz'):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as tmp:
                output=Path(tmp)/'run';shutil.copytree(self.output,output)
                with (output/name).open('ab') as file:file.write(b'corrupt')
                with patch('s6e10.tabm_pilot.train_resource',side_effect=AssertionError('No retraining')),self.assertRaises(ValueError):
                    stage.run_tabm_pilot(self.data,output,self.config)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'run';shutil.copytree(self.output,output);(output/'resource_summary.json').unlink()
            with patch('s6e10.tabm_pilot.train_resource',side_effect=AssertionError('No retraining')),self.assertRaises(ValueError):
                stage.run_tabm_pilot(self.data,output,self.config)
        with patch('s6e10.tabm_pilot.source_fingerprint',return_value='changed'),self.assertRaises(ValueError):
            stage.run_tabm_pilot(self.data,self.output,self.config)

    def test_summary_tampering_is_rejected_before_retraining(self):
        changes=[('auc',.99),('fit_rows',1),('epochs',[]),('peak_allocated_bytes',20),
                 ('current_invocation_seconds',-1),('candidate_eligibility_decided',True)]
        for key,value in changes:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as tmp:
                output=Path(tmp)/'run';shutil.copytree(self.output,output)
                summary=dict(self.summary);summary[key]=value;write_json(output/'resource_summary.json',summary)
                with patch('s6e10.tabm_pilot.train_resource',side_effect=AssertionError('No retraining')),self.assertRaises(ValueError):
                    stage.run_tabm_pilot(self.data,output,self.config)

    def test_gpu_absent_or_wrong_hash_stops_before_preprocessing_and_writes(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'run'
            with patch.object(torch.cuda,'is_available',return_value=False),self.assertRaisesRegex(RuntimeError,'no CPU fallback'):
                stage.run_tabm_pilot(self.data,output)
            self.assertFalse(output.exists())
            with patch('s6e10.tabm_pilot.prepare_tabm_pair',side_effect=AssertionError('No fit')),self.assertRaises(ValueError):
                stage.run_tabm_pilot(self.data,output,self.config,expected_hashes={})
            self.assertFalse(output.exists())

    def test_embedded_notebook_executes_in_clean_process_without_installed_tabm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);notebook=build_tabm_pilot()
            script=['from pathlib import Path','import json','display = lambda value: None']
            for cell in notebook['cells']:
                if cell['cell_type']!='code':continue
                code=''.join(cell['source']).replace('/kaggle/working',root.as_posix())
                script.append(code)
                if cell['id']=='settings':
                    script.append(f"DATA_OVERRIDE = Path({str(self.data)!r})\nEXPECTED_INPUT_SHA256 = {self.hashes!r}\n"
                        "DEVICE = 'cpu'\nTEST_ONLY_CPU = True\nN_SPLITS = 2\nEPOCHS = 1\nBATCH_SIZE = 64\nTHREADS = 2")
            script.append("assert summary['status']=='complete' and summary['auc'] is None")
            script.append("assert summary['manifest_sha256'] == fingerprint(RUN/'manifest.json')")
            script.append(f"assert __import__('s6e10.tabm_pilot',fromlist=['source_fingerprint']).source_fingerprint()=={stage.source_fingerprint()!r}")
            # Block installed public modules: embedded relative vendor imports must suffice.
            script.insert(0,"import sys\nsys.modules['tabm']=None\nsys.modules['rtdl_num_embeddings']=None")
            path=root/'clean.py';path.write_text('\n'.join(script),encoding='utf-8')
            result=subprocess.run([sys.executable,str(path)],cwd=root,capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
