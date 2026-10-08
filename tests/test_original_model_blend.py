import builtins
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from build_notebooks import build_original_model_blend
from s6e10.artifacts import write_npz
from s6e10.audit import fingerprint
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.cat_distance_te_comparison import run_cat_distance_te
from s6e10.cat_te_blend import choose_weight, load_checked_cat_te
from s6e10.diagnostics import load_checked_oof
from s6e10.original_model_comparison import run_original_model_comparison, source_fingerprint
from s6e10.original_model_blend import find_original_model_blend_inputs, run_original_model_blend
from s6e10.original_model_oof import find_original_model_run, original_model_producer_source
from s6e10.seed_comparison import run_seed_comparison
from s6e10.seed_oof import load_checked_seeds
from test_catboost_comparison import CONFIG as BASE_CONFIG
from test_diversity_finalize import write_fixture
from test_original_model import write_original

CONFIG = replace(BASE_CONFIG, max_rounds=150, early_stopping=3)
MODULE = 's6e10.original_model_blend'
PIN = 's6e10.original_model_oof.ORIGINAL_SHA256'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


class OriginalModelBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, train, _, hashes = write_fixture(cls.root)
        original, cls.original_sha = write_original(cls.root, train)
        cls.reference, cls.cat, cls.seeds, cls.model = (cls.root/name for name in ('reference','cat','seeds','model'))
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data, cls.reference, CONFIG)
            run_cat_distance_te(cls.data, cls.cat, CONFIG)
            run_seed_comparison(cls.data, cls.seeds, CONFIG)
            run_original_model_comparison(cls.data, original, cls.model, CONFIG,
                expected_hashes=hashes, expected_original=cls.original_sha, progress=None)
        cls.checked = load_checked_oof(cls.data, cls.reference)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_blend(self, output, model=None):
        with patch(PIN, self.original_sha):
            return run_original_model_blend(self.data, self.reference, self.cat, self.seeds,
                model or self.model, output)

    def test_finder_complete_missing_partial_ambiguous_and_producer_hash(self):
        self.assertEqual(original_model_producer_source(), source_fingerprint())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(find_original_model_blend_inputs(roots=[self.root]),
                (self.reference, self.cat, self.seeds, self.model))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, 'No automatic training'):
                find_original_model_run([root])
            shutil.copytree(self.model, root/'a'); shutil.copytree(self.model, root/'b')
            with self.assertRaisesRegex(ValueError, 'Multiple complete'): find_original_model_run([root])
            doc = read(root/'b'/'summary.json'); doc['status']='partial'; write(root/'b'/'summary.json', doc)
            self.assertEqual(find_original_model_run([root]), root/'a')
            with self.assertRaisesRegex(ValueError, 'Complete stage37'): find_original_model_run(override=root/'b')
            (root/'a'/'inner_1.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete stage37'): find_original_model_run(override=root/'a')

    def test_exact_replacement_original_inner_weights_locked_before_outer_scores(self):
        rows,y,fold_id,pred,_,producer,identity = self.checked
        cat,cl,_,_ = load_checked_cat_te(self.cat,self.reference,rows,y,fold_id,pred,identity)
        single,_,_,_,_ = load_checked_seeds(self.seeds,self.reference,rows,y,fold_id,producer)
        with np.load(self.model/'predictions.npz') as a: selected = a['selected_oof']
        expected, labels, controls = np.empty((len(y),2)), [], []
        for fold in range(CONFIG.n_splits):
            with np.load(self.seeds/f'inner_{fold}.npz') as a, np.load(self.cat/f'inner_{fold}.npz') as b:
                iv,p,c = a['valid_indices'],a['predictions'][:,0],b[cl[fold]['selected_variant']]
                labels.append(y[iv]); controls.append((p.copy(),c.copy()))
                w,_ = choose_weight(y[iv],p,c,producer['protocol']['min_inner_gain'])
            mask = fold_id==fold
            expected[mask] = np.column_stack(((1-w)*single[mask]+w*cat[mask],(1-w)*selected[mask]+w*cat[mask]))
        sources = (self.reference,self.cat,self.seeds,self.model)
        before = {str(p):fingerprint(p) for source in sources for p in source.rglob('*') if p.is_file()}
        calls = []
        def select(y,p,c,threshold):
            np.testing.assert_array_equal(y,labels[len(calls)])
            np.testing.assert_array_equal(p,controls[len(calls)][0])
            np.testing.assert_array_equal(c,controls[len(calls)][1])
            calls.append(y.copy())
            return choose_weight(y,p,c,threshold)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)/'out'
            def score(y,p):
                self.assertEqual(len(read(output/'lock.json')['folds']),CONFIG.n_splits)
                self.assertEqual(len(calls),CONFIG.n_splits)
                return roc_auc_score(y,p)
            with patch(MODULE+'.choose_weight',side_effect=select), patch(MODULE+'.roc_auc_score',side_effect=score):
                result = self.run_blend(output)
            resumed = self.run_blend(output)
            self.assertEqual(result['reference_nested_oof_auc'],roc_auc_score(y,expected[:,0]))
            self.assertEqual(result['replacement_nested_oof_auc'],roc_auc_score(y,expected[:,1]))
            self.assertEqual(result['folds'],resumed['folds'])
            self.assertTrue(all(result[k] is False for k in ('training_performed','outer_winner_selected',
                'sealed_evaluated','submission_written','row_level_output_written','new_predictions_used_for_weight_fitting')))
            self.assertEqual({p.name for p in output.iterdir()},{'manifest.json','lock.json','summary.json'})
        self.assertEqual(before,{str(p):fingerprint(p) for source in sources for p in source.rglob('*') if p.is_file()})

    def test_corrupt_source_identity_locks_partitions_predictions_and_summary_stop(self):
        kinds = ('source','data','config','protocol','parameters','source_parameters','source_pin','source_labels',
            'source_hash','counts','runtime','split','inner_hash','outer_hash','rounds','scope','selection',
            'inner_partition','outer_partition','dtype','aggregate','summary','fold_summary','source_report')
        for kind in kinds:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)/'model'; shutil.copytree(self.model,run)
                if kind in ('source','data','config','protocol','parameters','source_parameters','source_pin',
                            'source_labels','source_hash','counts','runtime'):
                    doc=read(run/'manifest.json'); recipe=doc['feature_definition']['source_provenance']
                    if kind=='source': doc['source_sha256']='bad'
                    elif kind=='data': doc['input_sha256']['train']='bad'
                    elif kind=='config': doc['config']['seed']=1
                    elif kind=='protocol': doc['protocol']['inner_seed']=1
                    elif kind=='parameters': doc['model_parameters']['original_model_probability']['num_leaves']=31
                    elif kind=='source_parameters': recipe['model_parameters']['n_estimators']=501
                    elif kind=='source_pin': recipe['original_sha256']='0'*64
                    elif kind=='source_labels': recipe['competition_labels_used']=True
                    elif kind=='source_hash': recipe['category_sha256']='bad'
                    elif kind=='counts': recipe['retained_positive_rows']=recipe['retained_original_rows']
                    else: doc['versions']['numpy']='bad'
                    write(run/'manifest.json',doc)
                elif kind in ('inner_hash','outer_hash'):
                    (run/('inner_0.npz' if kind=='inner_hash' else 'fold_0.npz')).write_bytes(b'bad')
                elif kind in ('split','inner_partition','outer_partition','dtype','aggregate'):
                    name = {'split':'split.npz','inner_partition':'inner_0.npz','outer_partition':'fold_0.npz',
                            'dtype':'inner_0.npz','aggregate':'predictions.npz'}[kind]
                    path=run/name
                    with np.load(path) as a: arrays={k:a[k].copy() for k in a.files}
                    key={'split':'ids','inner_partition':'fit_indices','outer_partition':'valid_indices',
                         'dtype':'original_model_probability','aggregate':'selected_oof'}[kind]
                    if kind=='dtype': arrays[key]=arrays[key].astype(np.float32)
                    else: arrays[key][0]=-1 if kind!='aggregate' else .5
                    write_npz(path,**arrays)
                    if kind in ('inner_partition','dtype'):
                        lock=read(run/'lock_0.json'); lock['inner_prediction_sha256']=fingerprint(path)
                        write(run/'lock_0.json',lock)
                        meta=read(run/'fold_0.json'); meta.update(lock);meta['lock_sha256']=fingerprint(run/'lock_0.json')
                        write(run/'fold_0.json',meta)
                    elif kind=='outer_partition':
                        meta=read(run/'fold_0.json');meta['prediction_sha256']=fingerprint(path);write(run/'fold_0.json',meta)
                elif kind in ('rounds','scope','selection'):
                    lock=read(run/'lock_0.json')
                    if kind=='rounds': lock['inner']['original_model_probability']['best_iteration']=CONFIG.max_rounds
                    elif kind=='scope': lock['outer_labels_used']=True
                    else: lock['selected_rounds']+=1
                    write(run/'lock_0.json',lock)
                    meta=read(run/'fold_0.json');meta.update(lock);meta['lock_sha256']=fingerprint(run/'lock_0.json')
                    write(run/'fold_0.json',meta)
                elif kind=='source_report':
                    doc=read(run/'original_model_summary.json');doc['fixed_rounds']=501
                    write(run/'original_model_summary.json',doc)
                else:
                    doc=read(run/'summary.json')
                    if kind=='summary': doc['pooled_delta']=float('nan')
                    else: doc['folds'][0]['seconds']+=1
                    write(run/'summary.json',doc)
                output=Path(tmp)/'out'
                with self.assertRaises(ValueError): self.run_blend(output,run)
                self.assertFalse(output.exists())

    def test_drifted_inner_control_and_outer_control_stop_even_with_updated_hashes(self):
        for kind in ('inner','outer'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp)/'model';shutil.copytree(self.model,run)
                path=run/('inner_0.npz' if kind=='inner' else 'fold_0.npz')
                with np.load(path) as a: arrays={k:a[k].copy() for k in a.files}
                key='distance_profiles_frequency' if kind=='inner' else 'reference_pred'
                arrays[key]=.999*arrays[key]+.0005
                if kind=='outer': arrays['selected_pred']=arrays[key].copy()
                write_npz(path,**arrays)
                if kind=='inner':
                    lock=read(run/'lock_0.json');lock['inner_prediction_sha256']=fingerprint(path)
                    write(run/'lock_0.json',lock)
                    meta=read(run/'fold_0.json');meta.update(lock);meta['lock_sha256']=fingerprint(run/'lock_0.json')
                else:
                    meta=read(run/'fold_0.json');meta['prediction_sha256']=fingerprint(path)
                write(run/'fold_0.json',meta)
                with self.assertRaisesRegex(ValueError,'raw .* controls differ'): self.run_blend(Path(tmp)/'out',run)

    def test_output_overlap_and_changed_provenance_reuse_stop(self):
        for source in (self.data,self.reference,self.cat,self.seeds,self.model):
            with self.assertRaisesRegex(ValueError,'separate from source'): self.run_blend(source)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            run,output=Path(tmp)/'model',Path(tmp)/'out';shutil.copytree(self.model,run)
            self.run_blend(output,run)
            doc=read(run/'summary.json');doc['extra']='changed';write(run/'summary.json',doc)
            with self.assertRaisesRegex(ValueError,'manifest mismatch'): self.run_blend(output,run)

    def test_standalone_no_training_import_or_original_dataset_or_row_output(self):
        saved={k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        saved_path,original_import=sys.path[:],builtins.__import__
        def without_training(name,*args,**kwargs):
            if name.split('.')[0] in ('lightgbm','xgboost','catboost','torch','pytabkit'):
                raise AssertionError(f'No training import: {name}')
            return original_import(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root,namespace=Path(tmp),dict(__name__='__main__',display=lambda _:None)
            try:
                for name in saved: del sys.modules[name]
                with patch('builtins.__import__',side_effect=without_training):
                    for cell in build_original_model_blend()['cells']:
                        if cell['cell_type']!='code': continue
                        code=''.join(cell['source'])
                        if cell['id']=='source':
                            code='\n'.join(line.replace('/kaggle/working',root.as_posix())
                                if line.startswith(('PACKAGE = ',"if '/kaggle/working'")) else line for line in code.splitlines())
                        else: code=code.replace('/kaggle/working',root.as_posix())
                        if cell['id']=='blend':
                            import s6e10.original_model_oof as reader
                            reader.ORIGINAL_SHA256=self.original_sha
                        exec(compile(code,cell['id'],'exec'),namespace)
                        if cell['id']=='settings': namespace.update(DATA_OVERRIDE=self.data,REFERENCE_RUN=self.reference,
                            CAT_TE_RUN=self.cat,SEED_RUN=self.seeds,ORIGINAL_MODEL_RUN=self.model)
                self.assertEqual(namespace['summary']['status'],'complete')
                self.assertFalse(list(root.rglob('*.csv')));self.assertFalse(list(root.rglob('*.npz')))
                self.assertNotIn('s6e10.original_model',sys.modules)
                self.assertNotIn('s6e10.original_model_comparison',sys.modules)
            finally:
                for name in list(sys.modules):
                    if name=='s6e10' or name.startswith('s6e10.'): del sys.modules[name]
                sys.modules.update(saved);sys.path[:]=saved_path


if __name__=='__main__': unittest.main()
