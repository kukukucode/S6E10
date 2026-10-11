import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from build_notebooks import build_regularization_blend
from s6e10 import capacity127_comparison as capacity
from s6e10 import regularization_comparison as regularization
from s6e10 import regularization_blend as stage
from s6e10.artifacts import write_json
from s6e10.models import BaselineConfig
from s6e10.nested import inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture

CONFIG=BaselineConfig(n_splits=2,threads=1,max_rounds=60,early_stopping=3,log_period=0)
MODULE='s6e10.regularization_blend'


class RegularizationBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.data,cls.train,_,cls.hashes=write_fixture(cls.root)
        cls.a,cls.b=cls.root/'regularization',cls.root/'capacity'
        cls.output=cls.root/'consumer'
        with contextlib.redirect_stdout(io.StringIO()):
            regularization.run_regularization_comparison(cls.data,cls.a,CONFIG)
            versions=capacity.runtime_versions();versions['python']='fixture-other-runtime'
            with patch('s6e10.capacity127_comparison.runtime_versions',return_value=versions):
                capacity.run_capacity127_comparison(cls.data,cls.b,CONFIG,cat_device='CPU')
            cls.summary=stage.run_regularization_blend(cls.data,cls.a,cls.b,cls.output,cls.hashes)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_cross_runtime_arithmetic_shared_cat_and_exact_selected_predictions(self):
        manifest=stage.read(self.output/'manifest.json')
        self.assertNotEqual(manifest['producer_versions']['capacity']['python'],manifest['producer_versions']['regularization']['python'])
        self.assertTrue(manifest['cross_runtime_arithmetic_only'])
        self.assertFalse(manifest['fitting_performed'])
        self.assertEqual(set(manifest['producer_artifact_sha256']),{'regularization','capacity'})
        with np.load(self.output/'predictions.npz') as q:
            for fold in range(CONFIG.n_splits):
                lock=stage.read(self.output/f'lock_{fold}.json')
                cat=np.load(self.b/f'outer_{fold}_cat_{lock["view"]}.npz')['pred']
                p=q['predictions'][q['fold_id']==fold]
                for i,v in enumerate(regularization.VARIANTS):
                    values=[np.load(self.a/f'outer_{fold}_lgb_{v}_seed{s}.npz')['pred'] for s in regularization.SEEDS]
                    expected=(1-lock['cat_weight'])*np.column_stack(values).mean(axis=1)+lock['cat_weight']*cat
                    np.testing.assert_array_equal(p[:,i],expected)
                np.testing.assert_array_equal(p[:,3],p[:,regularization.VARIANTS.index(lock['selected_variant'])])

    def test_replay_never_calls_any_fitter(self):
        with (contextlib.redirect_stdout(io.StringIO()),
              patch('s6e10.capacity127_comparison.fit_lgb',side_effect=AssertionError('No fit')),
              patch('s6e10.capacity127_comparison.fit_cat',side_effect=AssertionError('No fit')),
              patch('s6e10.regularization_comparison.fit_lgb',side_effect=AssertionError('No fit'))):
            summary=stage.run_regularization_blend(self.data,self.a,self.b,self.output,self.hashes)
        self.assertEqual(summary['folds'],self.summary['folds'])
        self.assertFalse(summary['sealed_evaluated'] or summary['submission_written'])

    def test_inner_only_weight_selection_and_threshold_fallback(self):
        manifest=stage.read(self.a/'manifest.json')
        protocol=stage.SelectionProtocol(**{k:v for k,v in manifest['protocol'].items() if k in stage.SelectionProtocol.__dataclass_fields__})
        dev,_=sealed_split(self.train.satisfaction.astype(int),protocol)
        y=self.train.satisfaction.iloc[dev].astype(int).reset_index(drop=True)
        splits,_=make_splits(y,CONFIG.n_splits,protocol.outer_seed)
        expected=[y.iloc[inner_split(f,y,i,protocol)[1]].to_numpy() for i,(f,_) in enumerate(splits)]
        seen=[]
        real=stage.choose_weight
        def choose(labels,*args):seen.append(np.asarray(labels));return real(labels,*args)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),patch(MODULE+'.choose_weight',side_effect=choose):
            output=Path(tmp)/'run'
            stage.run_regularization_blend(self.data,self.a,self.b,output,self.hashes)
            for i,labels in enumerate(seen):np.testing.assert_array_equal(labels,expected[i//2])
        predictions={('lgb',f'{v}_seed{s}'):(np.array([.1,.9]),{}) for v in regularization.VARIANTS for s in regularization.SEEDS}
        cats={('cat',v):(np.array([.2,.8]),{}) for v in capacity.VIEWS}
        with patch(MODULE+'.choose_weight',return_value=(0.,{'0.0':.8})),patch(MODULE+'.roc_auc_score',side_effect=[.8,.80001,.80002]):
            lock=stage.derive_blend_lock(self.output,0,predictions,cats,np.array([0,1]),protocol)
        self.assertEqual(lock['selected_variant'],'control')
        self.assertEqual(lock['view'],capacity.VIEWS[0])
        self.assertFalse(lock['outer_labels_used'] or lock['sealed_labels_used'] or lock['leaderboard_used'])

    def test_incomplete_later_corrupt_producer_stops_before_consumer_write(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for case in ('missing','later','source','parameter','summary','split'):
                with self.subTest(case=case):
                    copied=Path(tmp)/case;shutil.copytree(self.b,copied)
                    if case=='missing':(copied/'inner_1_cat_numeric_ratings.json').unlink()
                    elif case=='later':(copied/'outer_1_cat_numeric_ratings.npz').write_bytes(b'corrupt')
                    elif case in ('source','parameter'):
                        p=copied/'manifest.json';m=stage.read(p)
                        if case=='source':m['source_sha256']='changed'
                        else:m['cat_parameters']['depth']+=1
                        write_json(p,m)
                    elif case=='summary':
                        p=copied/'summary.json';m=stage.read(p);m['pooled_auc']['selected']+=.001;write_json(p,m)
                    else:(copied/'split.npz').write_bytes(b'corrupt')
                    output=Path(tmp)/(case+'-output')
                    with self.assertRaises((ValueError,OSError)):
                        stage.run_regularization_blend(self.data,self.a,copied,output,self.hashes)
                    self.assertFalse(output.exists())

    def test_consumer_missing_lock_and_aggregate_tampering_stop(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for case in ('missing','lock','summary','extra'):
                with self.subTest(case=case):
                    output=Path(tmp)/case;shutil.copytree(self.output,output)
                    if case=='missing':(output/'lock_1.json').unlink()
                    elif case=='extra':(output/'extra.txt').write_text('x')
                    else:
                        p=output/('lock_1.json' if case=='lock' else 'summary.json');m=stage.read(p)
                        if case=='lock':m['selected_variant']='unknown'
                        else:m['pooled_auc']['selected']+=.001
                        write_json(p,m)
                    with self.assertRaises(ValueError):stage.run_regularization_blend(self.data,self.a,self.b,output,self.hashes)

    def test_notebook_is_cpu_arithmetic_with_both_producer_inputs(self):
        n=build_regularization_blend()
        self.assertEqual(n['metadata']['kaggle']['accelerator'],'none')
        self.assertFalse(n['metadata']['kaggle']['isInternetEnabled'])
        for c in n['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
        fit=''.join(n['cells'][4]['source'])
        self.assertIn('run_regularization_blend(DATA, REGULARIZATION_RUN, CAPACITY_RUN',fit)
        self.assertNotIn('run_regularization_comparison(',fit)


if __name__=='__main__':unittest.main()
