import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from s6e10 import tabr_pilot as pilot
from s6e10.audit import NUMERIC,CATEGORICAL

try:
    import torch
except ImportError:
    torch=None
if os.getenv('REQUIRE_TABM_CPU_TEST')=='1' and torch is None:
    raise RuntimeError('TabR CPU tests require installed Torch in the CPU CI job')


def frame(n=600):
    rng=np.random.default_rng(942)
    f=pd.DataFrame({c:rng.integers(0,6,n).astype(float) for c in NUMERIC})
    for c in CATEGORICAL:f[c]=np.where(np.arange(n)%2,'a','b')
    f['id']=np.arange(n)
    return f


class TabRBoundaryTests(unittest.TestCase):
    def test_partitions_exclude_h_sealed_and_query_from_memory(self):
        y=pd.Series(np.arange(600)%2)
        split=pilot.partitions(y)
        for key in ('query','historical_h','sealed'):
            self.assertFalse(np.intersect1d(split['fit'],split[key]).size)
        # Check the shared59 nested split rather than the unrelated outer0 cohort.
        from s6e10.nested import sealed_split,inner_split,SelectionProtocol
        dev,sealed=sealed_split(y,SelectionProtocol())
        pool,h=inner_split(dev,y,5,SelectionProtocol())
        fit,valid=inner_split(pool,y,6,SelectionProtocol())
        np.testing.assert_array_equal(split['historical_h'],h)
        np.testing.assert_array_equal(split['sealed'],sealed)
        self.assertTrue(np.isin(split['fit'],fit).all())
        self.assertTrue(np.isin(split['query'],valid).all())

    def test_preprocessor_fit_only_unknown_and_missing(self):
        f=frame(80);f.loc[:39,NUMERIC[0]]=np.nan
        state=pilot.fit_preprocessor(f.iloc[:40])
        query=f.iloc[40:].copy();query[CATEGORICAL[0]]='unseen';query[NUMERIC[1]]=np.nan
        x=pilot.transform(query,state)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(state['medians'][NUMERIC[0]],0.)
        self.assertNotIn('unseen',state['vocabularies'][CATEGORICAL[0]])
        self.assertEqual(x.shape[1],pilot.transform(f.iloc[:40],state).shape[1])
        self.assertNotIn('id',state['means'])

    def test_partial_output_stops_before_data_or_fitting(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'output';output.mkdir();(output/'model.pt').write_bytes(b'interrupted')
            with patch.object(pilot,'load_data',side_effect=AssertionError('Must not load/refit')):
                with self.assertRaisesRegex(ValueError,'Existing/partial'):
                    pilot.run(Path(d)/'data',output,{})


@unittest.skipIf(torch is None,'Torch CPU optional outside the dedicated CPU job')
class TabRModelTests(unittest.TestCase):
    def test_exact_neighbors_and_self_tie_exclusion(self):
        from s6e10.tabr_model import neighbors
        torch.manual_seed(42)
        memory=torch.randn(19,7,dtype=torch.float64);query=memory[:4].clone();ids=torch.arange(19)
        expected=torch.cdist(query,memory).square()
        expected[:4,:4].fill_diagonal_(float('inf'))
        expected=expected.argsort(dim=1,stable=True)[:,:3]
        actual=neighbors(query,memory,ids[:4],ids,3,block=4)
        torch.testing.assert_close(actual,expected)
        same=torch.zeros(8,3)
        for block in (2,7):
            torch.testing.assert_close(neighbors(same[2:3],same,ids[2:3],ids[:8],3,block),torch.tensor([[0,1,3]]))

    def test_own_label_cannot_be_retrieved_and_selected_keys_have_gradients(self):
        from s6e10.tabr_model import make_model
        torch.manual_seed(7);model=make_model(9,pilot.RECIPE)
        x=torch.randn(50,9);ids=torch.arange(50);y=ids%2
        model.eval()
        with torch.no_grad():
            before=model(x[:1],x,y,ids[:1],ids)
            changed=y.clone();changed[0]=1-y[0]
            after=model(x[:1],x,changed,ids[:1],ids)
        torch.testing.assert_close(before,after,rtol=0,atol=0)
        model.train();loss=model(x[:4],x,y,ids[:4],ids).square().mean();loss.backward()
        for parameter in (model.K.weight,model.label_encoder.weight,model.T[0].weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()),0.)

    def test_synthetic_cpu_pilot_serialization_and_no_scores(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=root/'data';data.mkdir()
            train=frame();train['satisfaction']=np.arange(len(train))%2
            test=frame(40);test.id+=len(train)
            sample=pd.DataFrame(dict(id=test.id,satisfaction=.5))
            for name,f in [('train',train),('test',test),('sample_submission',sample)]:
                f.to_csv(data/(name+'.csv'),index=False)
            hashes=pilot.load_data(data)[4]
            plan=dict(source_sha256=pilot.source_fingerprint(),recipe=pilot.RECIPE,
                experiment=pilot.EXPERIMENT,input_sha256=hashes,upstream_commit=pilot.UPSTREAM,budget_seconds=900)
            out=root/'run'
            result=pilot.run(data,out,plan,test_only_cpu=True)
            self.assertEqual(result['status'],'complete')
            self.assertEqual(result['metrics']['epochs'],3)
            self.assertIsNone(result['auc']);self.assertFalse(result['submission_written'])
            self.assertFalse((out/'submission.csv').exists())
            self.assertLess(result['metrics']['replay_max_absolute_error'],1e-6)
            with self.assertRaisesRegex(ValueError,'Existing/partial'):
                pilot.run(data,out,plan,test_only_cpu=True)
