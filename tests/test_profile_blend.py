import builtins
import contextlib
import copy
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

from build_notebooks import build_profile_blend,same_notebook_sources,build_distance_profiles
from s6e10.audit import fingerprint
from s6e10.artifacts import write_npz
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.cat_distance_te_comparison import run_cat_distance_te
from s6e10.cat_te_blend import choose_weight,run_cat_te_blend
from s6e10.diagnostics import load_checked_oof
from s6e10.distance_te_comparison import run_distance_te
from s6e10.models import BaselineConfig
from s6e10.profile_comparison import run_profile_comparison,source_fingerprint
from s6e10.profile_oof import find_profile_run,profile_producer_source,load_checked_profile
from s6e10.profile_blend import find_profile_blend_inputs,run_profile_blend
from s6e10.distance_te_blend import load_checked_te,replace_lgb
from s6e10.dual_distance_te_blend import load_checked_xgb_te
from s6e10.cat_te_blend import load_checked_cat_te
from s6e10.xgb_distance_te_comparison import run_xgb_distance_te
from test_diversity_finalize import write_fixture

CONFIG=BaselineConfig(n_splits=2,threads=1,max_rounds=60,early_stopping=3,log_period=0)
MODULE='s6e10.profile_blend'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    Path(path).write_text(json.dumps(value),encoding='utf-8')


class ProfileBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.tmp.name)
        cls.data,_,_,_=write_fixture(cls.root)
        cls.reference,cls.lgb,cls.xgb,cls.cat,cls.profiles=(cls.root/name for name in ('reference','lgb','xgb','cat','profiles'))
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data,cls.reference,CONFIG)
            run_distance_te(cls.data,cls.lgb,CONFIG)
            run_xgb_distance_te(cls.data,cls.xgb,CONFIG,prior_run=cls.reference)
            run_cat_distance_te(cls.data,cls.cat,CONFIG)
            run_profile_comparison(cls.data,cls.profiles,CONFIG)
            cls.old=run_cat_te_blend(cls.data,cls.reference,cls.lgb,cls.xgb,cls.cat,cls.root/'old_blend')
        cls.checked=load_checked_oof(cls.data,cls.reference)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_blend(self,output,profiles=None):
        return run_profile_blend(self.data,self.reference,self.lgb,self.xgb,self.cat,profiles or self.profiles,output)

    def load_profile(self,profiles):
        rows,y,fold_id,pred,_,_,_=self.checked
        lgb,ll,lm,_=load_checked_te(self.lgb,self.reference,rows,y,fold_id,pred)
        return load_checked_profile(profiles,self.lgb,rows,y,fold_id,lgb,ll,lm)

    def test_source_discovery_complete_only_ambiguity_and_missing_stop(self):
        self.assertEqual(profile_producer_source(),source_fingerprint())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(find_profile_blend_inputs(roots=[self.root]),
                             (self.reference,self.lgb,self.xgb,self.cat,self.profiles))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError,'No automatic training'):
                find_profile_run([root])
            shutil.copytree(self.profiles,root/'a')
            shutil.copytree(self.profiles,root/'b')
            with self.assertRaisesRegex(ValueError,'Multiple complete'):
                find_profile_run([root])
            doc=read(root/'b'/'summary.json');doc['status']='partial';write(root/'b'/'summary.json',doc)
            self.assertEqual(find_profile_run([root]),root/'a')
            with self.assertRaisesRegex(ValueError,'Complete stage23'):
                find_profile_run(override=root/'b')
            (root/'a'/'inner_0.npz').unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete stage23'):
                find_profile_run(override=root/'a')

    def test_original_weights_replayed_profile_excluded_lock_before_scores_exact_resume(self):
        rows,y,fold_id,pred,_,_,identity=self.checked
        lgb,ll,lm,_=load_checked_te(self.lgb,self.reference,rows,y,fold_id,pred)
        xgb,_,_,_,_=load_checked_xgb_te(self.xgb,self.reference,rows,y,fold_id,pred,identity)
        cat,_,_,_=load_checked_cat_te(self.cat,self.reference,rows,y,fold_id,pred,identity)
        te,profiles,_,_,_=load_checked_profile(self.profiles,self.lgb,rows,y,fold_id,lgb,ll,lm)
        expected=np.empty((len(y),3))
        inner_labels=[]
        for fold,item in enumerate(self.old['folds']):
            with np.load(self.lgb/f'inner_{fold}.npz') as a:
                inner_labels.extend([y[a['valid_indices']]]*2)
            wx,wc=item['xgb_weight'],item['selected_cat_weight']
            mask=fold_id==fold
            for column,component in enumerate((lgb,te,profiles)):
                expected[mask,column]=replace_lgb(component[mask],xgb[mask],cat[mask],item['xgb_dtype'],wx,wc)
        sources=(self.reference,self.lgb,self.xgb,self.cat,self.profiles)
        before={str(p):fingerprint(p) for source in sources for p in source.rglob('*') if p.is_file()}
        calls=[]
        def select(labels,first,second,threshold):
            np.testing.assert_array_equal(labels,inner_labels[len(calls)])
            # New stage23 predictions are not supplied to weight selection.
            calls.append((first.copy(),second.copy()))
            return choose_weight(labels,first,second,threshold)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'out'
            def score(labels,p):
                self.assertTrue((output/'lock.json').is_file())
                return roc_auc_score(labels,p)
            with (patch(MODULE+'.choose_weight',side_effect=select),
                  patch(MODULE+'.roc_auc_score',side_effect=score),
                  patch('s6e10.profile_comparison.fit_baseline',side_effect=AssertionError('No training'))):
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
                'profile_used_for_weight_selection','outer_winner_selected','sealed_evaluated','submission_written','row_level_output_written')))
            self.assertEqual({p.name for p in output.iterdir()},{'manifest.json','lock.json','summary.json'})
        self.assertEqual(before,{str(p):fingerprint(p) for source in sources for p in source.rglob('*') if p.is_file()})

    def test_profile_source_runtime_flags_scores_hashes_partitions_and_aggregate_tampering_stop(self):
        kinds=('source','runtime','definition','scope','inner_hash','inner_partition','outer_hash','outer_partition',
               'inner_reference','outer_score_nan','aggregate','summary_nan')
        for kind in kinds:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp)/'profiles';shutil.copytree(self.profiles,run)
                manifest=read(run/'manifest.json')
                if kind in ('source','runtime','definition'):
                    if kind=='source': manifest['source_sha256']='bad'
                    elif kind=='runtime': manifest['versions']['numpy']='bad'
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
                    elif kind=='inner_reference': arrays['distance_target_encoding'][0]=.5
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
                    doc=read(run/'summary.json');doc['pooled_delta']=float('nan');write(run/'summary.json',doc)
                with self.assertRaises(ValueError): self.load_profile(run)

    def test_output_overlap_and_changed_source_reuse_stop(self):
        for source in (self.data,self.reference,self.lgb,self.xgb,self.cat,self.profiles):
            with self.assertRaisesRegex(ValueError,'separate from source'):
                self.run_blend(source)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output,run=Path(tmp)/'out',Path(tmp)/'profiles'
            shutil.copytree(self.profiles,run)
            self.run_blend(output,run)
            doc=read(run/'summary.json');doc['extra']='changed';write(run/'summary.json',doc)
            with self.assertRaisesRegex(ValueError,'manifest mismatch'): self.run_blend(output,run)

    def test_kaggle_outputs_preserved_sources_and_execution_policy_remain_checked(self):
        expected=build_distance_profiles()
        expected['metadata']['kaggle']['dataSources']=[dict(sourceType='competition',sourceId=125224)]
        actual=copy.deepcopy(expected)
        self.assertIn('FOLDS = None',''.join(actual['cells'][1]['source']))
        actual['cells'][1].update(execution_count=9,outputs=[dict(output_type='stream',text=['saved log'])])
        actual['metadata']['kaggle']['dataSources'].append(dict(sourceType='kernelVersion',sourceId=123))
        actual['metadata']['language_info']['version']='3.13'
        for i, item in enumerate(actual['cells']):
            item['id'] = f'kaggle-generated-{i}'
        self.assertTrue(same_notebook_sources(actual,expected))
        changed=copy.deepcopy(actual);changed['cells'][1]['source'].append('MAX_ROUNDS = 1\n')
        self.assertFalse(same_notebook_sources(changed,expected))
        changed=copy.deepcopy(actual);changed['metadata']['kaggle']['isInternetEnabled']=True
        self.assertFalse(same_notebook_sources(changed,expected))
        changed=copy.deepcopy(actual);changed['metadata']['kaggle']['dataSources']=[]
        self.assertFalse(same_notebook_sources(changed,expected))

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
                    for cell in build_profile_blend()['cells']:
                        if cell['cell_type']!='code': continue
                        code=''.join(cell['source'])
                        if cell['id']=='source':
                            code='\n'.join(line.replace('/kaggle/working',root.as_posix())
                                if line.startswith(('PACKAGE = ',"if '/kaggle/working'")) else line for line in code.splitlines())
                        else: code=code.replace('/kaggle/working',root.as_posix())
                        exec(compile(code,cell['id'],'exec'),namespace)
                        if cell['id']=='settings':
                            namespace.update(DATA_OVERRIDE=self.data,REFERENCE_RUN=self.reference,LGB_TE_RUN=self.lgb,
                                             XGB_TE_RUN=self.xgb,CAT_TE_RUN=self.cat,PROFILE_RUN=self.profiles)
                self.assertEqual(namespace['summary']['status'],'complete')
                self.assertFalse(list(root.rglob('*.csv')))
                self.assertFalse(list(root.rglob('*.npz')))
                for name in ('models','profile_comparison','profile_features','distance_profiles'):
                    self.assertNotIn('s6e10.'+name,sys.modules)
            finally:
                for name in list(sys.modules):
                    if name=='s6e10' or name.startswith('s6e10.'): del sys.modules[name]
                sys.modules.update(saved);sys.path[:]=saved_path


if __name__=='__main__': unittest.main()
