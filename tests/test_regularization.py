import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from build_notebooks import build_regularization_comparison
from s6e10 import regularization_comparison as stage
from s6e10.artifacts import write_json
from s6e10.models import BaselineConfig
from s6e10.nested import SelectionProtocol, inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture

CONFIG = BaselineConfig(n_splits=2,threads=1,max_rounds=60,early_stopping=3,log_period=0)
MODULE = 's6e10.regularization_comparison'


class RegularizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data,cls.train,_,cls.hashes = write_fixture(cls.root)
        cls.reference = cls.root/'reference'
        with contextlib.redirect_stdout(io.StringIO()):
            cls.summary = stage.run_regularization_comparison(cls.data,cls.reference,CONFIG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_independent_regularization_changes_and_equal_seed_predictions(self):
        params = [stage.regularization_parameters(CONFIG,v) for v in stage.VARIANTS]
        for i,field in ((1,'min_child_samples'),(2,'reg_lambda')):
            differences = {k for k in params[0] if params[0][k] != params[i][k]}
            self.assertEqual(differences,{field})
        self.assertEqual(params[0]['num_leaves'],63)
        self.assertEqual(params[0]['device_type'],'cpu')
        with np.load(self.reference/'predictions.npz') as q:
            for fold in range(CONFIG.n_splits):
                p = q['predictions'][q['fold_id']==fold]
                for i,v in enumerate(stage.VARIANTS):
                    values = [np.load(self.reference/f'outer_{fold}_lgb_{v}_seed{s}.npz')['pred'] for s in stage.SEEDS]
                    np.testing.assert_array_equal(p[:,i],np.column_stack(values).mean(axis=1))
                lock = stage.read(self.reference/f'lock_{fold}.json')
                np.testing.assert_array_equal(p[:,3],p[:,stage.VARIANTS.index(lock['selected_variant'])])
            self.assertEqual(self.summary['pooled_auc']['selected'],float(roc_auc_score(q['y'],q['predictions'][:,3])))

    def test_inner_selection_threshold_ties_and_control_fallback(self):
        inner = {('lgb',f'{v}_seed{s}'):(np.array([0.,1.]),{'rounds':7}) for v in stage.VARIANTS for s in stage.SEEDS}
        with patch(MODULE+'.roc_auc_score',side_effect=[.8,.80005,.80004]):
            lock = stage.derive_lock(self.reference,0,inner,np.array([0,1]),SelectionProtocol(min_inner_gain=.0001))
        self.assertEqual(lock['selected_variant'],'control')
        with patch(MODULE+'.roc_auc_score',side_effect=[.8,.81,.81]):
            lock = stage.derive_lock(self.reference,0,inner,np.array([0,1]),SelectionProtocol())
        self.assertEqual(lock['selected_variant'],'child300')
        self.assertFalse(lock['outer_labels_used'] or lock['sealed_labels_used'] or lock['leaderboard_used'])

    def test_lock_precedes_outer_and_outer_labels_never_enter_fit(self):
        yfull = self.train.satisfaction.astype(int)
        dev,sealed = sealed_split(yfull,SelectionProtocol())
        y = yfull.iloc[dev].reset_index(drop=True)
        splits,_ = make_splits(y,CONFIG.n_splits,SelectionProtocol().outer_seed)
        fi,vi = inner_split(splits[0][0],y,0,SelectionProtocol())
        real_fit,real_frames = stage.fit_lgb,stage.frames
        seen=[]
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'run'
            def frames(family,key,train,test,labels,f,v,seed):
                self.assertTrue(set(train.id).isdisjoint(self.train.id.iloc[sealed]))
                self.assertTrue(set(f).isdisjoint(v))
                return real_frames(family,key,train,test,labels,f,v,seed)
            def fit(xf,yf,*args,**kwargs):
                outer=kwargs['rounds'] is not None
                seen.append(outer)
                self.assertEqual((output/'lock_0.json').is_file(),outer)
                np.testing.assert_array_equal(yf,y.iloc[splits[0][0] if outer else fi])
                if outer:
                    self.assertIsNone(kwargs['yvalid']);self.assertIsNone(kwargs['xvalid'])
                else:np.testing.assert_array_equal(kwargs['yvalid'],y.iloc[vi])
                return real_fit(xf,yf,*args,**kwargs)
            with patch(MODULE+'.frames',side_effect=frames),patch(MODULE+'.fit_lgb',side_effect=fit):
                result=stage.run_regularization_comparison(self.data,output,CONFIG,folds=[0])
            self.assertEqual(seen,[False]*9+[True]*9)
            self.assertEqual(result['status'],'partial');self.assertIsNone(result['pooled_auc'])

    def test_full_cache_replays_without_fitting(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'run'
            with patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fit')):
                result=stage.run_regularization_comparison(self.data,output,CONFIG,resume_run=self.reference)
                again=stage.run_regularization_comparison(self.data,output,CONFIG)
            self.assertEqual(result['folds'],self.summary['folds'])
            self.assertEqual(again['pooled_auc'],self.summary['pooled_auc'])

    def test_later_corruption_and_identity_changes_stop_before_any_fit(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for case in ('later','lock','runtime','summary','missing','extra'):
                with self.subTest(case=case):
                    output=Path(tmp)/case;shutil.copytree(self.reference,output)
                    if case=='later':
                        for p in output.iterdir():
                            if p.name.startswith(('inner_0_','outer_0_','lock_0')) or p.stem in ('summary','predictions'):p.unlink()
                        (output/'outer_1_lgb_lambda5_seed42.npz').write_bytes(b'corrupt')
                    elif case=='missing':(output/'inner_1_lgb_control_seed42.json').unlink()
                    elif case=='extra':(output/'unexpected.txt').write_text('x')
                    else:
                        p=output/({'lock':'lock_1.json','runtime':'manifest.json','summary':'summary.json'}[case])
                        m=stage.read(p)
                        if case=='lock':m['selected_variant']='lambda100'
                        elif case=='runtime':m['versions']['python']='changed'
                        else:m['pooled_auc']['selected']+=.001
                        write_json(p,m)
                    with patch(MODULE+'.fit_lgb',side_effect=AssertionError('No fit')),self.assertRaises(ValueError):
                        stage.run_regularization_comparison(self.data,output,CONFIG)

    def test_notebook_backend_and_embedded_source_compile(self):
        n=build_regularization_comparison()
        self.assertEqual(n['metadata']['kaggle']['accelerator'],'none')
        self.assertFalse(n['metadata']['kaggle']['isInternetEnabled'])
        self.assertIn('FOLDS = None',''.join(n['cells'][1]['source']))
        for c in n['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
        self.assertIn((Path(stage.__file__).read_text(encoding='utf-8')).__repr__(),''.join(n['cells'][2]['source']))


if __name__=='__main__':unittest.main()
