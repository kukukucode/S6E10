import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10 import deep_regularized_xgb as m
from test_soft_label_trees import fixture


class DeepXGBTests(unittest.TestCase):
    def test_actual_paired_fits_cpu_replay_exact_csv_and_tamper_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data,train,test,split,cp=fixture(root)
            tasks=['calibration_0','final_0'];control=root/'control'
            result=m.control.run(data,None,control,cp,test_only_cpu=True,
                fixture_baseline=(np.full(len(split['historical_h']),.4),np.full(len(test),.4)),fixture_tasks=tasks)
            plan=dict(experiment=m.EXPERIMENT,source_sha256=m.source_fingerprint(),recipe=m.RECIPE,
                model_fits=10,maximum_submissions=1,dependencies=m.control.DEPENDENCIES,
                control_plan=cp,control_report=result,input_sha256=cp['input_sha256'],split_sha256=cp['split_sha256'])
            real=m.fit_model;calls=[]
            def guarded(xf,labels,xq,cat,folder,deadline,fixture):
                scope=folder.parent.name
                np.testing.assert_array_equal(labels,train.satisfaction.iloc[split[scope]])
                calls.append(scope);return real(xf,labels,xq,cat,folder,deadline,fixture)
            with patch.object(m,'fit_model',side_effect=guarded):
                summary=m.run(data,control,root/'output',plan,test_only_cpu=True,fixture_tasks=tasks)
            self.assertEqual(calls,tasks)
            self.assertEqual(summary['model_fits'],2)
            self.assertEqual(summary['saved_output_audit']['status'],'saved_output_audit_passed')
            self.assertFalse(summary['control_refitted']);self.assertFalse(summary['sealed_evaluated'])
            with np.load(root/'output/predictions.npz') as a:
                frame=pd.read_csv(root/'output/submission.csv');np.testing.assert_array_equal(frame.id,test.id)
                np.testing.assert_allclose(frame.satisfaction,.9*a['baseline_test']+.1*a['final_mean'],atol=1e-15,rtol=0)
            bad=copy.deepcopy(plan);bad['recipe']=dict(plan['recipe'],rounds=3999)
            with patch.object(m,'fit_model',side_effect=AssertionError('must not train')):
                with self.assertRaisesRegex(ValueError,'Frozen81'):m.run(data,control,root/'bad',bad,test_only_cpu=True)
                with self.assertRaisesRegex(ValueError,'Existing/partial'):m.run(data,control,root/'output',plan,test_only_cpu=True)
                with self.assertRaisesRegex(ValueError,'fixture boundary'):m.run(data,control,root/'prod',plan,fixture_tasks=tasks)
                p=control/'calibration_0/teacher_xgb/model.ubj';p.write_bytes(p.read_bytes()+b'x')
                with self.assertRaisesRegex(ValueError,'Artifact hash'):m.run(data,control,root/'corrupt',plan,test_only_cpu=True)
            p=root/'output/submission.csv';p.write_bytes(p.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'Artifact hash'):m.audit_output(root/'output',data,control,plan,True)

    def test_replay_rejects_corrupt_prediction(self):
        import time
        from test_train import training_fixture
        train,test,_=training_fixture()
        xf,xq,_,state=m.control.feature_matrices(train,test,test,train.satisfaction)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'model';p=m.fit_model(xf,train.satisfaction.to_numpy(float),xq,state['categorical_indices'],folder,time.perf_counter()+60,True)
            self.assertLessEqual(m.replay(folder,xq,state['categorical_indices'],p,3),1e-5)
            with self.assertRaises(AssertionError):m.replay(folder,xq,state['categorical_indices'],np.zeros_like(p),3)
