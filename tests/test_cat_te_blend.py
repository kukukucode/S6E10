import builtins
import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from build_notebooks import build_cat_te_blend
from s6e10.audit import fingerprint
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.cat_distance_te_comparison import run_cat_distance_te, source_fingerprint
from s6e10.cat_te_blend import (cat_te_producer_source, choose_weight, find_cat_blend_inputs,
                              find_cat_te_run, load_checked_cat_te, run_cat_te_blend)
from s6e10.diagnostics import load_checked_oof
from s6e10.distance_te_blend import load_checked_te
from s6e10.distance_te_comparison import run_distance_te
from s6e10.dual_distance_te_blend import load_checked_xgb_te
from s6e10.models import BaselineConfig
from s6e10.xgb_distance_te_comparison import run_xgb_distance_te
from test_distance_te_blend import read, write
from test_diversity_finalize import write_fixture

CONFIG = BaselineConfig(n_splits=2, threads=1, max_rounds=60, early_stopping=3, log_period=0)
MODULE = 's6e10.cat_te_blend'


class CatTEBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, _, _, _ = write_fixture(cls.root)
        cls.reference, cls.lgb, cls.xgb, cls.cat = (cls.root/n for n in ('reference','lgb','xgb','cat'))
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data, cls.reference, CONFIG)
            run_distance_te(cls.data, cls.lgb, CONFIG)
            run_xgb_distance_te(cls.data, cls.xgb, CONFIG, prior_run=cls.reference)
            # As in the supplied Kaggle run, stage19 can fit raw controls without a prior Input.
            run_cat_distance_te(cls.data, cls.cat, CONFIG)
        cls.checked = load_checked_oof(cls.data, cls.reference)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_blend(self, output):
        return run_cat_te_blend(self.data,self.reference,self.lgb,self.xgb,self.cat,output)

    def test_source_discovery_missing_partial_and_multiple_stop(self):
        self.assertEqual(cat_te_producer_source(),source_fingerprint())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(find_cat_blend_inputs(roots=[self.root]),
                             (self.reference,self.lgb,self.xgb,self.cat))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError,'No automatic training'):
                find_cat_te_run([root])
            shutil.copytree(self.cat,root/'a')
            shutil.copytree(self.cat,root/'b')
            with self.assertRaisesRegex(ValueError,'Multiple complete'):
                find_cat_te_run([root])
            document = read(root/'b'/'summary.json')
            document['status'] = 'partial'
            write(root/'b'/'summary.json',document)
            self.assertEqual(find_cat_te_run([root]),root/'a')
            with self.assertRaisesRegex(ValueError,'Complete stage19'):
                find_cat_te_run(override=root/'b')
            (root/'a'/'inner_0.npz').unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete stage19'):
                find_cat_te_run(override=root/'a')

    def test_inner_labels_only_native_dtype_arithmetic_lock_before_new_outer_scores(self):
        rows,y,fold_id,pred,_,producer,identity = self.checked
        lgb,ll,_,_ = load_checked_te(self.lgb,self.reference,rows,y,fold_id,pred)
        xgb,_,xl,_,_ = load_checked_xgb_te(self.xgb,self.reference,rows,y,fold_id,pred,identity)
        cat,cl,_,_ = load_checked_cat_te(self.cat,self.reference,rows,y,fold_id,pred,identity)
        expected,inner_labels = np.empty((len(y),3)),[]
        for fold in range(CONFIG.n_splits):
            with (np.load(self.lgb/f'inner_{fold}.npz') as a,
                  np.load(self.xgb/f'inner_{fold}.npz') as b,
                  np.load(self.cat/f'inner_{fold}.npz') as c):
                iv = c['valid_indices']
                inner_labels.extend([y[iv]]*3)
                threshold = producer['protocol']['min_inner_gain']
                l,x = a[ll[fold]['selected_variant']],b[xl[fold]['selected_variant']]
                wx,_ = choose_weight(y[iv],l,x,threshold)
                inner_base = (1-wx)*l+wx*x
                wr,_ = choose_weight(y[iv],inner_base,c['raw'],threshold)
                wc,_ = choose_weight(y[iv],inner_base,c[cl[fold]['selected_variant']],threshold)
                mask = fold_id == fold
                base = (1-wx)*lgb[mask]+wx*xgb[mask].astype(x.dtype)
                expected[mask] = np.column_stack((base,(1-wr)*base+wr*pred[mask,3],(1-wc)*base+wc*cat[mask]))
        before = {str(p):fingerprint(p) for folder in (self.reference,self.lgb,self.xgb,self.cat)
                  for p in folder.rglob('*') if p.is_file()}
        calls = []
        def select(labels,*args):
            np.testing.assert_array_equal(labels,inner_labels[len(calls)])
            calls.append(labels.copy())
            return choose_weight(labels,*args)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'out'
            def score(labels,p):
                # Readers and inner selection legitimately score before the new lock.
                if len(labels) == len(y) or any(len(labels)==sum(fold_id==f) for f in range(CONFIG.n_splits)):
                    self.assertTrue((output/'lock.json').is_file())
                return roc_auc_score(labels,p)
            with (patch(MODULE+'.choose_weight',side_effect=select),
                  patch(MODULE+'.roc_auc_score',side_effect=score),
                  patch('s6e10.catboost_comparison.fit_cat',side_effect=AssertionError('No training')),
                  patch(MODULE+'.load_checked_cat_te',return_value=(cat,cl,read(self.cat/'manifest.json'),
                         {str(p.relative_to(self.cat)):fingerprint(p) for p in self.cat.iterdir() if p.is_file()}))):
                result = self.run_blend(output)
            resumed = self.run_blend(output)
            self.assertEqual(len(calls),6)
            self.assertEqual(result['base_nested_oof_auc'],roc_auc_score(y,expected[:,0]))
            self.assertEqual(result['raw_cat_nested_oof_auc'],roc_auc_score(y,expected[:,1]))
            self.assertEqual(result['selected_cat_nested_oof_auc'],roc_auc_score(y,expected[:,2]))
            self.assertEqual(result['folds'],resumed['folds'])
            self.assertTrue(all(result[k] is False for k in ('training_performed','outer_winner_selected',
                'sealed_evaluated','submission_written','row_level_output_written')))
            self.assertEqual({p.name for p in output.iterdir()},{'manifest.json','lock.json','summary.json'})
        self.assertEqual(before,{str(p):fingerprint(p) for folder in (self.reference,self.lgb,self.xgb,self.cat)
                                 for p in folder.rglob('*') if p.is_file()})

    def test_weight_ties_and_minimum_gain_fallback(self):
        y = np.array([0,0,1,1])
        p = np.array([.1,.2,.7,.8])
        self.assertEqual(choose_weight(y,p,p,5e-5)[0],0.)
        self.assertEqual(choose_weight(y,p[::-1],p,5e-5)[0],.75)
        self.assertEqual(choose_weight(y,p[::-1],p,1.)[0],0.)

    def test_cat_source_runtime_split_selection_and_prediction_tampering_stop(self):
        rows,y,fold_id,pred,_,_,identity = self.checked
        kinds = ('source','data','runtime','reference','split','inner_hash','inner_indices',
                 'inner_score','nan_score','raw_inner_rounds','scope','decision','outer_raw','aggregate')
        for kind in kinds:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)/'cat'
                shutil.copytree(self.cat,run)
                manifest = read(run/'manifest.json')
                if kind in ('source','data','runtime','reference','split'):
                    if kind=='source': manifest['source_sha256']='wrong'
                    elif kind=='data': manifest['input_sha256']['train']='wrong'
                    elif kind=='runtime': manifest['versions']['catboost']='wrong'
                    elif kind=='reference': manifest['raw_reference_artifact_sha256']={'bad':'wrong'}
                    else: manifest['split_sha256']='wrong'
                    write(run/'manifest.json',manifest)
                elif kind in ('inner_score','nan_score','raw_inner_rounds','scope','decision'):
                    lock = read(run/'lock_0.json')
                    if kind=='inner_score': lock['inner']['raw']['auc'] += .01
                    elif kind=='nan_score': lock['inner']['raw']['auc'] = float('nan')
                    elif kind=='raw_inner_rounds': lock['inner']['raw']['evaluated_rounds'] += 1
                    elif kind=='scope': lock['outer_labels_used']=True
                    else: lock['selected_rounds'] += 1
                    write(run/'lock_0.json',lock)
                    meta = read(run/'fold_0.json')
                    meta.update(lock,lock_sha256=fingerprint(run/'lock_0.json'))
                    write(run/'fold_0.json',meta)
                elif kind=='inner_hash':
                    (run/'inner_0.npz').write_bytes(b'corrupt')
                else:
                    path = run/('predictions.npz' if kind=='aggregate' else
                                'inner_0.npz' if kind=='inner_indices' else 'fold_0.npz')
                    with np.load(path) as a: arrays={k:a[k].copy() for k in a.files}
                    if kind=='aggregate': arrays['selected_oof'][0] += 1e-6
                    elif kind=='inner_indices': arrays['valid_indices']=arrays['valid_indices'][::-1]
                    else: arrays['raw_pred'][0] += 1e-6
                    np.savez(path,**arrays)
                    if kind=='inner_indices':
                        lock=read(run/'lock_0.json');lock['inner_prediction_sha256']=fingerprint(path)
                        write(run/'lock_0.json',lock)
                        meta=read(run/'fold_0.json');meta.update(lock,lock_sha256=fingerprint(run/'lock_0.json'))
                        write(run/'fold_0.json',meta)
                    elif kind=='outer_raw':
                        meta=read(run/'fold_0.json');meta['prediction_sha256']=fingerprint(path)
                        write(run/'fold_0.json',meta)
                with self.assertRaises(ValueError):
                    load_checked_cat_te(run,self.reference,rows,y,fold_id,pred,identity)

    def test_output_overlap_and_changed_artifact_reuse_stop(self):
        for output in (self.reference,self.cat/'report',self.data,self.root):
            with self.assertRaisesRegex(ValueError,'separate from source'):
                self.run_blend(output)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output,run=Path(tmp)/'out',Path(tmp)/'cat'
            shutil.copytree(self.cat,run)
            run_cat_te_blend(self.data,self.reference,self.lgb,self.xgb,run,output)
            document=read(run/'summary.json');document['extra']='changed'
            write(run/'summary.json',document)
            with self.assertRaisesRegex(ValueError,'manifest mismatch'):
                run_cat_te_blend(self.data,self.reference,self.lgb,self.xgb,run,output)

    def test_standalone_notebook_no_training_imports_or_row_outputs(self):
        saved = {k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        saved_path,original_import=sys.path[:],builtins.__import__
        def without_training(name,*args,**kwargs):
            if name.split('.')[0] in ('lightgbm','xgboost','catboost'):
                raise AssertionError(f'No training-library import allowed: {name}')
            return original_import(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root,namespace=Path(tmp),{'__name__':'__main__','display':lambda value:None}
            try:
                with patch('builtins.__import__',side_effect=without_training):
                    for c in build_cat_te_blend()['cells']:
                        if c['cell_type']!='code': continue
                        code=''.join(c['source'])
                        if c['id']=='source':
                            code='\n'.join(line.replace('/kaggle/working',root.as_posix())
                                if line.startswith(('PACKAGE = ',"if '/kaggle/working'")) else line
                                for line in code.splitlines())
                        else: code=code.replace('/kaggle/working',root.as_posix())
                        exec(compile(code,c['id'],'exec'),namespace)
                        if c['id']=='settings':
                            namespace.update(DATA_OVERRIDE=self.data,REFERENCE_RUN=self.reference,
                                LGB_TE_RUN=self.lgb,XGB_TE_RUN=self.xgb,CAT_TE_RUN=self.cat)
                self.assertEqual(namespace['summary']['status'],'complete')
                self.assertFalse(list(root.rglob('*.csv')))
                self.assertFalse(list(root.rglob('*.npz')))
                for name in ('models','diversity','catboost_comparison','cat_distance_te_comparison'):
                    self.assertNotIn('s6e10.'+name,sys.modules)
            finally:
                for k in list(sys.modules):
                    if k=='s6e10' or k.startswith('s6e10.'): del sys.modules[k]
                sys.modules.update(saved);sys.path[:]=saved_path


if __name__ == '__main__':
    unittest.main()
