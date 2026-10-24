import copy
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from s6e10 import qft_pilot as m
from test_train import training_fixture

HAS_MODEL=all(importlib.util.find_spec(n) is not None for n in ('torch','transformers'))
if os.environ.get('REQUIRE_QFT_CPU_TEST')=='1' and not HAS_MODEL:
    raise RuntimeError('Required QFT CPU integration dependencies missing')


class QFTBoundaryTests(unittest.TestCase):
    def test_fit_only_state_and_unknown_missing_values(self):
        train,test,_=training_fixture();split=m.partitions(train.satisfaction.astype(int))
        fit=split['fit'];state=m.fit_preprocessor(train.iloc[fit]);old=copy.deepcopy(state)
        changed=train.copy();changed.loc[np.r_[split['query'],split['historical_h'],split['sealed']],'Gender']='held-only'
        self.assertEqual(state,m.fit_preprocessor(changed.iloc[fit]))
        test['Gender']='held-only';test['Age']=100000;test['Arrival Delay in Minutes']=np.nan
        encoded=m.transform(test,state)
        self.assertEqual(encoded['values'].shape,(len(test),21))
        self.assertTrue((encoded['codes'][:,m.COLUMNS.index('Gender')]==0).all())
        self.assertTrue((encoded['codes'][:,m.COLUMNS.index('Age')]==0).all())
        self.assertTrue((encoded['missing'][:,m.COLUMNS.index('Arrival Delay in Minutes')]==1).all())
        self.assertTrue(np.isfinite(encoded['values']).all());self.assertEqual(state,old)
        self.assertNotIn('satisfaction',state['columns']);self.assertNotIn('id',state['columns'])

    def test_existing_partial_output_stops_before_preflight_or_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'output';out.mkdir();(out/'partial.pt').write_bytes(b'x')
            with patch.object(m,'preflight',side_effect=AssertionError('must not train')):
                with self.assertRaisesRegex(ValueError,'Existing/partial'):m.run(root/'data',out,{})

    def test_clean_notebook_and_frozen_plan(self):
        from build_notebooks import ROOT,build_qft_pilot
        nb=build_qft_pilot();plan=json.loads((ROOT/'reports/plans/qft_resource_pilot_plan_v1.json').read_text())
        self.assertEqual(plan['source_sha256'],m.source_fingerprint());self.assertEqual(plan['recipe'],m.RECIPE)
        self.assertFalse(plan['reference_replay']);self.assertFalse(plan['automatic_submission'])
        self.assertEqual(plan['execution_owner'],'user');self.assertFalse(plan['pilot_weights_reused'])
        self.assertEqual([c['id'] for c in nb['cells']],['intro','dependencies','source','preflight','qft-pilot'])
        for c in nb['cells']:
            if c['cell_type']=='code':
                compile(''.join(c['source']),c['id'],'exec');self.assertIsNone(c['execution_count']);self.assertEqual(c['outputs'],[])
        source=''.join(nb['cells'][1]['source'])
        self.assertIn('/tmp/s6e10_73_dependencies',source)
        self.assertTrue(nb['metadata']['kaggle']['isInternetEnabled'])


@unittest.skipUnless(HAS_MODEL,'QFT optional CPU integration environment required')
class QFTModelTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2);torch.manual_seed(42)

    def test_corruption_uses_observed_changes_and_recomputes_side_features(self):
        import torch
        train,_,_=training_fixture();state=m.fit_preprocessor(train)
        encoded=m.transform(train.iloc[:4],state);batch={k:torch.from_numpy(v) for k,v in encoded.items()}
        mask=torch.ones_like(batch['codes'],dtype=torch.bool)
        same,target=m.corrupt(batch,batch,mask);self.assertEqual(target.sum(),0)
        donor={k:v.flip(0) for k,v in batch.items()};mixed,target=m.corrupt(batch,donor,mask)
        self.assertTrue((target>=0).all());self.assertGreater(target.sum(),0)
        model=m.make_model(state,tiny=True).eval()
        z,s=model.side_inputs(**mixed);zd,sd=model.side_inputs(**donor)
        torch.testing.assert_close(z,zd);torch.testing.assert_close(s,sd)
        self.assertEqual(s.shape,(4,21,9));self.assertEqual(model.tokens(**mixed).shape,(4,24,32))

    def test_actual_modernbert_zero_position_permutation_and_gradients(self):
        import torch
        train,_,_=training_fixture();state=m.fit_preprocessor(train)
        model=m.make_model(state,tiny=True).eval()
        encoded={k:torch.from_numpy(v) for k,v in m.transform(train.iloc[:6],state).items()}
        order=torch.randperm(21)
        with torch.no_grad():a=model(**encoded);b=model(**encoded,order=order)
        torch.testing.assert_close(a,b,atol=1e-5,rtol=0)
        model.train();loss=model(**encoded,phase='rtd').square().mean();loss.backward()
        self.assertGreater(float(model.backbone.layers[0].attn.Wqkv.weight.grad.abs().sum()),0)
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None))
        config=m.backbone_config();self.assertEqual(config.hidden_size,768);self.assertEqual(config.num_hidden_layers,22)
        self.assertEqual(config._attn_implementation,'sdpa');self.assertFalse(config.reference_compile)

    def test_full_synthetic_rtd_then_supervised_checkpoint_replay_no_auc(self):
        train,test,sample=training_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();pins={}
            for name,frame in [('train',train),('test',test),('sample_submission',sample)]:
                path=data/f'{name}.csv';frame.to_csv(path,index=False);pins[name]=m.fingerprint(path)
            plan=dict(source_sha256=m.source_fingerprint(),recipe=m.RECIPE,dependencies=m.DEPENDENCIES,input_sha256=pins)
            result=m.run(data,root/'output',plan,test_only_cpu=True)
            self.assertEqual(result['status'],'complete');self.assertIsNone(result['auc'])
            self.assertFalse(result['submission_written']);self.assertFalse(result['candidate_eligibility_decided'])
            self.assertEqual([h['phase'] for h in result['metrics']['history']],['rtd']*3+['supervised']*2)
            self.assertLessEqual(result['metrics']['replay_max_absolute_error'],1e-5)
            for n,pin in result['artifact_sha256'].items():self.assertEqual(m.fingerprint(root/'output'/n),pin)
            self.assertFalse((root/'output/submission.csv').exists())
            with patch.object(m,'train_pipeline',side_effect=AssertionError('must not fit')):
                with self.assertRaisesRegex(ValueError,'Existing/partial'):m.run(data,root/'output',plan,test_only_cpu=True)


if __name__=='__main__':unittest.main()
