import importlib.util
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from s6e10 import tabicl_submission as m
from test_train import training_fixture
from test_tabicl_resource import plan as resource_plan

CHECKPOINT=os.environ.get('TEST_TABICL_CHECKPOINT')
HAS_MODEL=bool(CHECKPOINT and importlib.util.find_spec('tabicl'))


class FixedTFMBoundaryTests(unittest.TestCase):
    def test_fixed_query_chunks_and_deadline(self):
        calls=[]
        class Model:
            classes_=[0,1]
            def predict_proba(self,x):
                calls.append(len(x));return np.column_stack([1-x[:,0],x[:,0]])
        x=np.full((2050,21),.4)
        p=m.predict_chunks(Model(),x,time.perf_counter()+60)
        self.assertEqual(calls,[1024,1024,2]);np.testing.assert_array_equal(p,.4)
        with self.assertRaisesRegex(TimeoutError,'chunk budget'):m.predict_chunks(Model(),x,time.perf_counter()-1)

    def test_query_labels_cannot_change_context_choice(self):
        train,_,_=training_fixture();y=train.satisfaction.astype('int8').to_numpy()
        split=m.resource.base.layout(y);scope=split['calibration_0']
        original=m.context_indices(scope,y,True)
        changed=y.copy();changed[split['historical_h']]=1-changed[split['historical_h']]
        np.testing.assert_array_equal(m.context_indices(scope,changed,True),original)
        self.assertFalse(np.intersect1d(original,split['sealed']).size)


@unittest.skipUnless(HAS_MODEL,'Optional official checkpoint CPU integration environment')
class FixedTFMIntegrationTests(unittest.TestCase):
    def test_resource_audit_two_fresh_contexts_saved_audit_and_fixed_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir()
            train,test,sample=training_fixture();hashes={}
            for name,frame in [('train',train),('test',test),('sample_submission',sample)]:
                path=data/f'{name}.csv';frame.to_csv(path,index=False);hashes[name]=m.fingerprint(path)
            y=train.satisfaction.astype('int8');split=m.resource.base.layout(y)
            context,query=m.resource.pilot_rows(y,True);rp=resource_plan(hashes,context,query)
            report=m.resource.run(data,root/'pilot',rp,CHECKPOINT,test_only_cpu=True)
            p=dict(experiment=m.EXPERIMENT,source_sha256=m.source_fingerprint(),recipe=m.RECIPE,dependencies=m.DEPENDENCIES,
                checkpoint_sha256=m.resource.CHECKPOINT_SHA,context_fits=10,internal_estimators=20,maximum_submissions=1,
                resource_pilot_plan=rp,resource_report=report,input_sha256=hashes,
                split_sha256={k:m.resource.base.array_hash(v) for k,v in split.items()})
            result=m.run(data,None,root/'output',p,CHECKPOINT,root/'pilot',test_only_cpu=True,
                fixture_baseline=(np.full(len(split['historical_h']),.4),np.full(len(test),.4)),
                fixture_tasks=['calibration_0','final_0'])
            self.assertEqual(result['status'],'complete_with_saved_artifact_audit')
            self.assertEqual(result['context_fits'],2)
            self.assertEqual(result['saved_output_audit']['contexts'],2)
            self.assertFalse(result['sealed_evaluated'])
            self.assertFalse(result['independent_validation'])
            with np.load(root/'output/predictions.npz') as a:
                np.testing.assert_array_equal(a['blend_test'],.9*a['baseline_test']+.1*a['final_mean'])
            for name,pin in result['artifact_sha256'].items():self.assertEqual(m.fingerprint(root/'output'/name),pin)
            path=root/'output/submission.csv';path.write_bytes(path.read_bytes()+b'\n')
            producer=m.read(root/'output/producer.json');producer['artifact_sha256']['submission.csv']=m.fingerprint(path)
            (root/'output/producer.json').write_text(json.dumps(producer),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'CSV bytes differ'):
                m.audit_output(root/'output',data,p,CHECKPOINT,time.perf_counter()+60,True)
