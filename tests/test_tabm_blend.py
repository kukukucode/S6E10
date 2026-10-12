import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from s6e10 import tabm_blend as stage
from s6e10 import tabm_comparison as producer
from s6e10.artifacts import write_json
import test_tabm_comparison as nn_tests
import test_regularization_blend as core_tests


@unittest.skipUnless(nn_tests.HAS_TORCH,'Dedicated NN CI executes actual complete producer arithmetic')
class TabMBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nn=nn_tests.TabMNetworkTests;cls.core=core_tests.RegularizationBlendTests
        cls.nn.setUpClass();cls.core.setUpClass();cls.output=cls.nn.root/'blend'
        with contextlib.redirect_stdout(io.StringIO()):
            cls.summary=stage.run_tabm_blend(cls.nn.data,cls.nn.output,cls.core.a,cls.core.b,cls.output,cls.nn.hashes)

    @classmethod
    def tearDownClass(cls):cls.nn.tearDownClass();cls.core.tearDownClass()

    def test_exact_stage46_control_and_inner_selected_arithmetic(self):
        with np.load(self.core.output/'predictions.npz') as c,np.load(self.output/'predictions.npz') as n:
            np.testing.assert_array_equal(c['ids'],n['ids'])
            np.testing.assert_array_equal(c['predictions'][:,0],n['predictions'][:,2])
            for f in range(2):
                lock=producer.read(self.output/f'lock_{f}.json');p=n['predictions'][n['fold_id']==f]
                w=lock['tabm_weight'];np.testing.assert_array_equal(p[:,4],(1-w)*p[:,2]+w*p[:,1])
                np.testing.assert_array_equal(p[:,3],.75*p[:,2]+.25*p[:,1])
        m=producer.read(self.output/'manifest.json')
        self.assertTrue(m['cross_runtime_arithmetic_only']);self.assertFalse(m['fitting_performed'])
        self.assertEqual(set(m['producer_artifact_sha256']),{'tabm','regularization','capacity'})
        self.assertFalse(self.summary['sealed_evaluated'] or self.summary['submission_written'])

    def test_replay_no_training_or_preprocessing(self):
        with patch('s6e10.tabm_comparison.train_network',side_effect=AssertionError('No NN fit')),patch(
                's6e10.tabm_comparison.prepare_tabm_pair',side_effect=AssertionError('No preprocessing')),patch(
                's6e10.regularization_comparison.fit_lgb',side_effect=AssertionError('No tree fit')):
            result=stage.run_tabm_blend(self.nn.data,self.nn.output,self.core.a,self.core.b,self.output,self.nn.hashes)
        self.assertEqual(result['pooled_auc'],self.summary['pooled_auc'])

    def test_late_producer_and_consumer_corruption_stop(self):
        for name in ('outer_1/model.pt','lock_1.json','predictions.npz'):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);run=root/'nn';shutil.copytree(self.nn.output,run)
                with (run/name).open('ab') as h:h.write(b'corrupt')
                with self.assertRaises((ValueError,KeyError)):
                    stage.run_tabm_blend(self.nn.data,run,self.core.a,self.core.b,root/'output')
                self.assertFalse((root/'output').exists())
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'consumer';shutil.copytree(self.output,run)
            lock=producer.read(run/'lock_1.json');lock['tabm_weight']=.99;write_json(run/'lock_1.json',lock)
            with self.assertRaises(ValueError):stage.run_tabm_blend(self.nn.data,self.nn.output,self.core.a,self.core.b,run)


if __name__=='__main__':unittest.main()
