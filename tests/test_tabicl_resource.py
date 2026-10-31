import copy
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from s6e10 import tabicl_resource as m
from test_train import training_fixture

CHECKPOINT=os.environ.get('TEST_TABICL_CHECKPOINT')
HAS_MODEL=bool(CHECKPOINT and importlib.util.find_spec('tabicl'))


def plan(hashes,context,query):
    return dict(experiment=m.EXPERIMENT,source_sha256=m.source_fingerprint(),recipe=m.RECIPE,
        dependencies=m.DEPENDENCIES,wheel_sha256=m.WHEEL_SHA,checkpoint_sha256=m.CHECKPOINT_SHA,
        accuracy_evaluated=False,maximum_submissions=0,input_sha256=hashes,
        row_sha256=dict(context=m.base.array_hash(context),query=m.base.array_hash(query)))


class TabICLBoundaryTests(unittest.TestCase):
    def test_pilot_rows_disjoint_and_fit_local_unknown_encoding(self):
        train,test,_=training_fixture();y=train.satisfaction.astype('int8')
        context,query=m.pilot_rows(y,True);split=m.base.layout(y)
        self.assertEqual((len(context),len(query)),(64,16))
        self.assertFalse(np.intersect1d(context,query).size)
        for blocked in ('historical_h','sealed'):
            self.assertFalse(np.intersect1d(np.r_[context,query],split[blocked]).size)
        state=m.fit_state(train.iloc[context]);saved=copy.deepcopy(state)
        test['Class']='unseen';a=m.transform(test,state)
        np.testing.assert_array_equal(a[:,20],0.)
        self.assertEqual(state,saved)
        self.assertEqual(a.shape,(20,21))

    def test_frozen_resource_only_plan_and_checkpoint_hash(self):
        p=plan({},np.arange(2),np.arange(2,4));m.validate_plan(p)
        p['accuracy_evaluated']=True
        with self.assertRaisesRegex(ValueError,'Frozen79'):m.validate_plan(p)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.ckpt';path.write_bytes(b'not official')
            with self.assertRaisesRegex(ValueError,'checkpoint hash'):m.checked_checkpoint(path)


@unittest.skipUnless(HAS_MODEL,'Optional official checkpoint CPU integration environment')
class TabICLIntegrationTests(unittest.TestCase):
    def test_actual_official_v2_context_cache_and_complete_artifact_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir()
            train,test,sample=training_fixture();hashes={}
            for name,frame in [('train',train),('test',test),('sample_submission',sample)]:
                path=data/f'{name}.csv';frame.to_csv(path,index=False);hashes[name]=m.fingerprint(path)
            context,query=m.pilot_rows(train.satisfaction.astype('int8'),True)
            p=plan(hashes,context,query)
            result=m.run(data,root/'output',p,CHECKPOINT,test_only_cpu=True)
            self.assertEqual(result['status'],'complete_resource_only')
            self.assertFalse(result['accuracy_evaluated'])
            self.assertFalse(result['submission_written'])
            self.assertFalse(result['sealed_evaluated'])
            self.assertEqual(result['context_rows'],64)
            self.assertEqual(result['query_rows'],16)
            self.assertLessEqual(result['replay_max_absolute_error'],1e-5)
            for name,pin in result['artifact_sha256'].items():self.assertEqual(m.fingerprint(root/'output'/name),pin)
            with self.assertRaisesRegex(ValueError,'Partial/existing'):
                m.run(data,root/'output',p,CHECKPOINT,test_only_cpu=True)
