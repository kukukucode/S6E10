import builtins
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from build_notebooks import build_capacity_blend
from s6e10.audit import fingerprint
from s6e10.artifacts import write_npz
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.cat_distance_te_comparison import run_cat_distance_te
from s6e10.cat_te_blend import choose_weight,run_cat_te_blend
from s6e10.diagnostics import load_checked_oof
from s6e10.distance_te_comparison import run_distance_te
from s6e10.models import BaselineConfig
from s6e10.capacity_comparison import EXPERIMENT,run_capacity_comparison,source_fingerprint
from s6e10.capacity_oof import DEFINITION,find_capacity_run,capacity_producer_source,load_checked_capacity
from s6e10.capacity_blend import find_capacity_blend_inputs,run_capacity_blend
from s6e10.distance_te_blend import load_checked_te,replace_lgb
from s6e10.dual_distance_te_blend import load_checked_xgb_te
from s6e10.cat_te_blend import load_checked_cat_te
from s6e10.xgb_distance_te_comparison import run_xgb_distance_te
from test_diversity_finalize import write_fixture

CONFIG=BaselineConfig(n_splits=2,threads=1,max_rounds=60,early_stopping=3,log_period=0)
MODULE='s6e10.capacity_blend'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    Path(path).write_text(json.dumps(value),encoding='utf-8')


class CapacityBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.tmp.name)
        cls.data,_,_,_=write_fixture(cls.root)
        cls.reference,cls.lgb,cls.xgb,cls.cat,cls.capacity=(cls.root/name for name in ('reference','lgb','xgb','cat','capacity'))
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data,cls.reference,CONFIG)
            run_distance_te(cls.data,cls.lgb,CONFIG)
            run_xgb_distance_te(cls.data,cls.xgb,CONFIG,prior_run=cls.reference)
            run_cat_distance_te(cls.data,cls.cat,CONFIG)
            run_capacity_comparison(cls.data,cls.capacity,CONFIG)
            cls.old=run_cat_te_blend(cls.data,cls.reference,cls.lgb,cls.xgb,cls.cat,cls.root/'old_blend')
        cls.checked=load_checked_oof(cls.data,cls.reference)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_blend(self,output,capacity=None):
        return run_capacity_blend(self.data,self.reference,self.lgb,self.xgb,self.cat,capacity or self.capacity,output)

    def load_capacity(self,capacity):
        rows,y,fold_id,pred,_,_,_=self.checked
        lgb,ll,lm,_=load_checked_te(self.lgb,self.reference,rows,y,fold_id,pred)
        return load_checked_capacity(capacity,self.lgb,rows,y,fold_id,lm)

    def test_source_discovery_complete_only_ambiguity_and_missing_stop(self):
        self.assertEqual(capacity_producer_source(),source_fingerprint())
        self.assertEqual(DEFINITION,EXPERIMENT.feature_definition)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(find_capacity_blend_inputs(roots=[self.root]),
                             (self.reference,self.lgb,self.xgb,self.cat,self.capacity))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError,'No automatic training'):
                find_capacity_run([root])
            shutil.copytree(self.capacity,root/'a')
            shutil.copytree(self.capacity,root/'b')
            with self.assertRaisesRegex(ValueError,'Multiple complete'):
                find_capacity_run([root])
            doc=read(root/'b'/'summary.json');doc['status']='partial';write(root/'b'/'summary.json',doc)
            self.assertEqual(find_capacity_run([root]),root/'a')
            with self.assertRaisesRegex(ValueError,'Complete stage29'):
                find_capacity_run(override=root/'b')
            (root/'a'/'inner_0.npz').unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete stage29'):
                find_capacity_run(override=root/'a')

    def test_original_weights_replayed_capacity_excluded_lock_before_scores_exact_resume(self):
        rows,y,fold_id,pred,_,_,identity=self.checked
        lgb,ll,lm,_=load_checked_te(self.lgb,self.reference,rows,y,fold_id,pred)
        xgb,_,_,_,_=load_checked_xgb_te(self.xgb,self.reference,rows,y,fold_id,pred,identity)
        cat,_,_,_=load_checked_cat_te(self.cat,self.reference,rows,y,fold_id,pred,identity)
        te,capacity,_,_,_=load_checked_capacity(self.capacity,self.lgb,rows,y,fold_id,lm)
        expected=np.empty((len(y),3))
        inner_labels,inner_components=[],[]
        for fold,item in enumerate(self.old['folds']):
            with (np.load(self.lgb/f'inner_{fold}.npz') as a,
                  np.load(self.xgb/f'inner_{fold}.npz') as b,
                  np.load(self.cat/f'inner_{fold}.npz') as c):
                inner_labels.extend([y[a['valid_indices']]]*2)
                lp=a[item['lgb_variant']]
                xp=b[item['xgb_variant']]
                cp=c[item['cat_variant']]
                inner_components.extend([(lp,xp),((1-item['xgb_weight'])*lp+item['xgb_weight']*xp,cp)])
            wx,wc=item['xgb_weight'],item['selected_cat_weight']
            mask=fold_id==fold
            for column,component in enumerate((lgb,te,capacity)):
                expected[mask,column]=replace_lgb(component[mask],xgb[mask],cat[mask],item['xgb_dtype'],wx,wc)
        sources=(self.reference,self.lgb,self.xgb,self.cat,self.capacity)
        before={str(p):fingerprint(p) for source in sources for p in source.rglob('*') if p.is_file()}
        calls=[]
        def select(labels,first,second,threshold):
            np.testing.assert_array_equal(labels,inner_labels[len(calls)])
            for actual,wanted in zip((first,second),inner_components[len(calls)]):
                np.testing.assert_array_equal(actual,wanted)
            calls.append((first.copy(),second.copy()))
            return choose_weight(labels,first,second,threshold)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'out'
            def score(labels,p):
                self.assertTrue((output/'lock.json').is_file())
                return roc_auc_score(labels,p)
            with (patch(MODULE+'.choose_weight',side_effect=select),
                  patch(MODULE+'.roc_auc_score',side_effect=score),
                  patch('s6e10.paired_lgb.fit_baseline',side_effect=AssertionError('No training'))):
                result=self.run_blend(output)
            resumed=self.run_blend(output)
            self.assertEqual(len(calls),2*CONFIG.n_splits)
            self.assertEqual(result['original_nested_oof_auc'],self.old['selected_cat_nested_oof_auc'])
            for key,column in (('original_nested_oof_auc',0),('reference_nested_oof_auc',1),('replacement_nested_oof_auc',2)):
                self.assertEqual(result[key],roc_auc_score(y,expected[:,column]))
            self.assertEqual(result['folds'],resumed['folds'])
            for f,old in zip(result['folds'],self.old['folds']):
                self.assertEqual(f['xgb_weight'],old['xgb_weight'])
                self.assertEqual(f['cat_weight'],old['selected_cat_weight'])
            self.assertTrue(all(result[k] is False for k in ('training_performed','new_weight_search_performed',
                'stage29_used_for_weight_selection','outer_winner_selected','sealed_evaluated','submission_written','row_level_output_written')))
            self.assertEqual({p.name for p in output.iterdir()},{'manifest.json','lock.json','summary.json'})
        self.assertEqual(before,{str(p):fingerprint(p) for source in sources for p in source.rglob('*') if p.is_file()})

    def test_capacity_source_runtime_flags_scores_hashes_partitions_and_aggregate_tampering_stop(self):
        kinds=('source','runtime','parameters','definition','scope','inner_hash','inner_partition','outer_hash','outer_partition',
               'inner_reference','outer_score_nan','aggregate','summary_nan','summary_count')
        for kind in kinds:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp)/'capacity';shutil.copytree(self.capacity,run)
                manifest=read(run/'manifest.json')
                if kind in ('source','runtime','parameters','definition'):
                    if kind=='source': manifest['source_sha256']='bad'
                    elif kind=='runtime': manifest['versions']['numpy']='bad'
                    elif kind=='parameters': manifest['model_parameters']['leaves63']['reg_lambda']=2.
                    else: manifest['feature_definition']['smoothing']=101.
                    write(run/'manifest.json',manifest)
                elif kind=='scope':
                    lock=read(run/'lock_0.json');lock['outer_labels_used']=True
                    write(run/'lock_0.json',lock)
                    meta=read(run/'fold_0.json');meta.update(lock);meta['lock_sha256']=fingerprint(run/'lock_0.json')
                    write(run/'fold_0.json',meta)
                elif kind in ('inner_hash','outer_hash'):
                    (run/('inner_0.npz' if kind=='inner_hash' else 'fold_0.npz')).write_bytes(b'corrupt')
                elif kind in ('inner_partition','inner_reference','outer_partition','aggregate'):
                    path=run/('inner_0.npz' if kind.startswith('inner') else 'fold_0.npz' if kind=='outer_partition' else 'predictions.npz')
                    with np.load(path,allow_pickle=False) as a: arrays={k:a[k].copy() for k in a.files}
                    if kind=='inner_partition': arrays['fit_indices'][0]=-1
                    elif kind=='inner_reference': arrays['leaves31'][0]=.5
                    elif kind=='outer_partition': arrays['valid_indices'][0]=-1
                    else: arrays['selected_oof'][0]=.5
                    write_npz(path,**arrays)
                    if kind.startswith('inner'):
                        lock=read(run/'lock_0.json');lock['inner_prediction_sha256']=fingerprint(path)
                        write(run/'lock_0.json',lock)
                        meta=read(run/'fold_0.json');meta.update(lock);meta['lock_sha256']=fingerprint(run/'lock_0.json')
                        write(run/'fold_0.json',meta)
                    elif kind=='outer_partition':
                        meta=read(run/'fold_0.json');meta['prediction_sha256']=fingerprint(path);write(run/'fold_0.json',meta)
                elif kind=='outer_score_nan':
                    meta=read(run/'fold_0.json');meta['reference_auc']=float('nan');write(run/'fold_0.json',meta)
                else:
                    doc=read(run/'summary.json')
                    doc['fold_wins' if kind=='summary_count' else 'pooled_delta']=99 if kind=='summary_count' else float('nan')
                    write(run/'summary.json',doc)
                with self.assertRaises(ValueError): self.load_capacity(run)

    def test_different_producer_runtime_allowed_only_for_checked_readonly_blending(self):
        rows,y,fold_id,pred,_,_,_=self.checked
        _,_,manifest,_=load_checked_te(self.lgb,self.reference,rows,y,fold_id,pred)
        manifest['versions']=dict(manifest['versions'],python='3.13.15',sklearn='1.6.1')
        result=load_checked_capacity(self.capacity,self.lgb,rows,y,fold_id,manifest)
        self.assertNotEqual(result[3]['versions'],manifest['versions'])
        self.assertTrue(np.isfinite(np.column_stack(result[:2])).all())
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'capacity';shutil.copytree(self.capacity,run)
            meta=read(run/'fold_0.json')
            meta['reference_auc']=float(np.nextafter(meta['reference_auc'],1.))
            write(run/'fold_0.json',meta)
            self.load_capacity(run)
            meta['reference_auc']+=1e-7;write(run/'fold_0.json',meta)
            with self.assertRaisesRegex(ValueError,'outer metrics'):
                self.load_capacity(run)

    def test_output_overlap_and_changed_source_reuse_stop(self):
        for source in (self.data,self.reference,self.lgb,self.xgb,self.cat,self.capacity):
            with self.assertRaisesRegex(ValueError,'separate from source'):
                self.run_blend(source)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output,run=Path(tmp)/'out',Path(tmp)/'capacity'
            shutil.copytree(self.capacity,run)
            self.run_blend(output,run)
            doc=read(run/'summary.json');doc['extra']='changed';write(run/'summary.json',doc)
            with self.assertRaisesRegex(ValueError,'manifest mismatch'): self.run_blend(output,run)

    def test_standalone_notebook_no_training_imports_or_row_level_outputs(self):
        saved={k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        saved_path,original_import=sys.path[:],builtins.__import__
        def without_training(name,*args,**kwargs):
            if name.split('.')[0] in ('lightgbm','xgboost','catboost'):
                raise AssertionError(f'No training-library import allowed: {name}')
            return original_import(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root,namespace=Path(tmp),dict(__name__='__main__',display=lambda value:None)
            try:
                for name in saved: del sys.modules[name]
                with patch('builtins.__import__',side_effect=without_training):
                    for cell in build_capacity_blend()['cells']:
                        if cell['cell_type']!='code': continue
                        code=''.join(cell['source'])
                        if cell['id']=='source':
                            code='\n'.join(line.replace('/kaggle/working',root.as_posix())
                                if line.startswith(('PACKAGE = ',"if '/kaggle/working'")) else line for line in code.splitlines())
                        else: code=code.replace('/kaggle/working',root.as_posix())
                        exec(compile(code,cell['id'],'exec'),namespace)
                        if cell['id']=='settings':
                            namespace.update(DATA_OVERRIDE=self.data,REFERENCE_RUN=self.reference,LGB_TE_RUN=self.lgb,
                                             XGB_TE_RUN=self.xgb,CAT_TE_RUN=self.cat,CAPACITY_RUN=self.capacity)
                self.assertEqual(namespace['summary']['status'],'complete')
                self.assertFalse(list(root.rglob('*.csv')))
                self.assertFalse(list(root.rglob('*.npz')))
                for name in ('models','capacity_comparison','paired_lgb_models','paired_lgb','distance_frequency'):
                    self.assertNotIn('s6e10.'+name,sys.modules)
            finally:
                for name in list(sys.modules):
                    if name=='s6e10' or name.startswith('s6e10.'): del sys.modules[name]
                sys.modules.update(saved);sys.path[:]=saved_path


if __name__=='__main__': unittest.main()
