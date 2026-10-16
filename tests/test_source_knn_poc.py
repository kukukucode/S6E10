import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10 import source_knn_poc as experiment


class SourceKnnTests(unittest.TestCase):
    def ratings(self,values):
        return pd.DataFrame({c:values for c in experiment.RATINGS})

    def test_knn_uses_only_original_labels_and_fixed_uniform_smoothing(self):
        source=self.ratings([0,1,4,5]);query=self.ratings([0,5])
        with patch.object(experiment,'K',2),patch.object(experiment,'SOURCE_CAP',4):
            actual,state=experiment.source_features(source,np.array([0,0,1,1]),query)
            np.testing.assert_allclose(actual.iloc[:,0],[(0+8)/18,(2+8)/18],rtol=1e-7)
            query['satisfaction']=[1,0]
            other,_=experiment.source_features(source,np.array([0,0,1,1]),query)
            np.testing.assert_array_equal(actual,other)
            self.assertEqual(state['source_matrix'].shape,(4,26))

    def test_source_medians_zero_and_missing_flags_are_explicit(self):
        source=self.ratings([0,2,np.nan]);matrix,medians=experiment.rating_matrix(source)
        np.testing.assert_array_equal(medians,np.ones(13))
        np.testing.assert_allclose(matrix[:,0],[0,.4,.2])
        np.testing.assert_array_equal(matrix[:,13],[0,0,1])
        query=self.ratings([5,np.nan])
        x,_=experiment.rating_matrix(query,medians)
        self.assertEqual(x[1,0],.2)
        for bad in [-1,6,.5,np.inf]:
            with self.assertRaises(ValueError):experiment.rating_matrix(self.ratings([bad]))

    def test_log_delay_is_row_only_and_preserves_missing_and_raw_columns(self):
        frame=pd.DataFrame({'Departure Delay in Minutes':[0,3,np.nan],
                            'Arrival Delay in Minutes':[8,np.nan,0]})
        before=frame.copy(deep=True);out=experiment.log_delays(frame)
        pd.testing.assert_frame_equal(frame,before)
        np.testing.assert_allclose(out.iloc[:,0],[0,np.log(4),np.nan],rtol=1e-7,equal_nan=True)
        np.testing.assert_allclose(out.iloc[:,1],[np.log(9),np.nan,0],rtol=1e-7,equal_nan=True)
        frame.iloc[0,0]=-1
        with self.assertRaises(ValueError):experiment.log_delays(frame)

    def test_feature_cache_corruption_and_partial_state_stop_without_rebuild(self):
        queries=self.ratings([0,5]);queries['id']=[1,2]
        queries['Departure Delay in Minutes']=[0,2];queries['Arrival Delay in Minutes']=[1,np.nan]
        ctx={'frames':queries}
        source=self.ratings([0,1,4,5])
        with tempfile.TemporaryDirectory() as tmp,patch.object(experiment,'K',2),patch.object(experiment,'SOURCE_CAP',4),\
             patch.object(experiment.original_model,'purge_source',return_value=(source,np.array([0,0,1,1]),{'rule':'test'})) as purge:
            root=Path(tmp);features,meta=experiment.feature_cache(root,source,ctx,{'frozen':True})
            experiment.feature_cache(root,source,ctx,{'frozen':True})
            self.assertEqual(purge.call_count,1)
            with self.assertRaises(ValueError):experiment.feature_cache(root,source,ctx,{'frozen':False})
            path=root/'source_features/features.npz';raw=path.read_bytes();path.write_bytes(raw+b'x')
            with self.assertRaises(ValueError):experiment.feature_cache(root,source,ctx,{'frozen':True})
            path.write_bytes(raw);(root/'source_features/state.npz').unlink()
            with self.assertRaises(ValueError):experiment.feature_cache(root,source,ctx,{'frozen':True})
            self.assertEqual(purge.call_count,1)

    def test_plan_freezes_recipe_rounds_runtime_and_submission_order(self):
        plan=dict(experiment=experiment.EXPERIMENT,cells=list(experiment.CELLS),
            source_sha256=experiment.source_fingerprint(),producer_source_sha256=experiment.base.saved.producer.source_fingerprint(),
            execution_versions=experiment.base.runtime_versions(),recipe=experiment.recipe(),rounds=experiment.base.ROUNDS,
            new_lgb_fits=60,nn_weight=.5,submission_order=['source_knn','log_delay'])
        experiment.validate_plan(plan)
        for key,value in [('new_lgb_fits',30),('nn_weight',.75),('recipe',{}),('execution_versions',{}),
                          ('submission_order',['log_delay','source_knn']),('source_sha256','changed')]:
            with self.subTest(key=key),self.assertRaises(ValueError):experiment.validate_plan(dict(plan,**{key:value}))
