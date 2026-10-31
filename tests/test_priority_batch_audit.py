import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from s6e10 import priority_batch_audit as audit
from test_soft_label_trees import fixture as tree_fixture
from test_priority_realmlp import fixture as nn_fixture

HAS_NN=all(importlib.util.find_spec(n) is not None for n in ('torch','pytabkit'))
if os.environ.get('REQUIRE_AUX_REALMLP_CPU_TEST')=='1' and not HAS_NN:
    raise RuntimeError('Required audit NN dependencies missing')


class SavedAuditTests(unittest.TestCase):
    def test_float64_soft_target_formula_bound_and_corruption(self):
        teachers=np.array([[.01,.2,.8],[.1,.6,.9],[.3,.4,.999]],np.float64)
        original=audit.trees.pseudo_targets(list(teachers))
        rounded=np.nextafter(original,np.inf)
        audit.pseudo_float64_arithmetic(teachers,rounded)
        changed=original.copy();changed[0]+=1e-7
        with self.assertRaisesRegex(ValueError,'float64 operation bound'):
            audit.pseudo_float64_arithmetic(teachers,changed)

    def test_analytic_float32_feature_bound_and_material_corruption(self):
        actual=np.full((2,16),.5,np.float32)
        expected=np.full((2,13),3.5,np.float64)
        saved=audit.nn.aux.finish_features(actual,expected.astype(np.float32))
        saved[:,16:29]=np.nextafter(saved[:,16:29],np.float32(np.inf))
        audit.auxiliary_float32_arithmetic(saved,actual,expected,np.full(13,6))
        saved[0,16]+=.001
        with self.assertRaisesRegex(ValueError,'operation bound'):
            audit.auxiliary_float32_arithmetic(saved,actual,expected,np.full(13,6))
        saved=audit.nn.aux.finish_features(actual,expected.astype(np.float32))
        saved[0,29]+=.01
        with self.assertRaisesRegex(ValueError,'log-feature'):
            audit.auxiliary_float32_arithmetic(saved,actual,expected,np.full(13,6))

    def check_producer(self,module,fixture,stage):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data,train,test,split,plan=fixture(root)
            bh,bt=np.full(len(split['historical_h']),.4),np.full(len(test),.4)
            output=root/'output'
            module.run(data,None,output,plan,test_only_cpu=True,fixture_baseline=(bh,bt),
                       fixture_tasks=['calibration_0','final_0'])
            result=audit.audit(output,data,plan,stage,test_only_fixture=True)
            self.assertEqual(result['status'],'audit_passed')
            self.assertTrue(result['independent_saved_model_cpu_replay'])
            self.assertEqual(len(result['scopes']),2)
            # Even a self-consistent rewritten file hash cannot hide CSV arithmetic changes.
            summary=json.loads((output/'summary.json').read_text(encoding='utf8'))
            candidate=module.CANDIDATES[0]
            path=output/summary['submissions'][candidate]['file']
            contents=path.read_bytes();path.write_bytes(contents+b'\n')
            with self.assertRaisesRegex(ValueError,'Artifact hash mismatch'):
                audit.audit(output,data,plan,stage,test_only_fixture=True)
            summary['artifact_sha256'][path.name]=audit.fingerprint(path)
            summary['submissions'][candidate]['sha256']=audit.fingerprint(path)
            (output/'summary.json').write_text(json.dumps(summary),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'Fixed CSV arithmetic/bytes'):
                audit.audit(output,data,plan,stage,test_only_fixture=True)

    def test_twelve_actual_tree_models_and_tamper_rejection(self):
        self.check_producer(audit.trees,tree_fixture,77)

    @unittest.skipUnless(HAS_NN,'Optional NN CPU environment')
    def test_six_actual_nn_and_96_auxiliary_models_and_tamper_rejection(self):
        self.check_producer(audit.nn,nn_fixture,76)
