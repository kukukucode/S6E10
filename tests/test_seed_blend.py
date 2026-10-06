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

from build_notebooks import build_seed_blend
from s6e10.artifacts import write_npz
from s6e10.audit import fingerprint
from s6e10.catboost_comparison import run_cat_comparison
from s6e10.cat_distance_te_comparison import run_cat_distance_te
from s6e10.cat_te_blend import choose_weight, load_checked_cat_te
from s6e10.diagnostics import load_checked_oof
from s6e10.seed_blend import find_seed_blend_inputs, run_seed_blend
from s6e10.seed_comparison import run_seed_comparison, source_fingerprint
from s6e10.seed_oof import find_seed_run, load_checked_seeds, seed_producer_source
from test_catboost_comparison import CONFIG
from test_diversity_finalize import write_fixture

MODULE = 's6e10.seed_blend'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


class SeedBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data, _, _, _ = write_fixture(cls.root)
        cls.reference, cls.cat, cls.seeds = (cls.root/name for name in ('reference','cat','seeds'))
        with contextlib.redirect_stdout(io.StringIO()):
            run_cat_comparison(cls.data, cls.reference, CONFIG)
            run_cat_distance_te(cls.data, cls.cat, CONFIG)
            run_seed_comparison(cls.data, cls.seeds, CONFIG)
        cls.checked = load_checked_oof(cls.data, cls.reference)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def load_seeds(self, run):
        rows, y, fold_id, _, _, producer, _ = self.checked
        return load_checked_seeds(run, self.reference, rows, y, fold_id, producer)

    def test_source_discovery_missing_partial_and_ambiguous_stop(self):
        self.assertEqual(seed_producer_source(), source_fingerprint())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(find_seed_blend_inputs(roots=[self.root]), (self.reference,self.cat,self.seeds))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, 'No automatic training'):
                find_seed_run([root])
            shutil.copytree(self.seeds, root/'a'); shutil.copytree(self.seeds, root/'b')
            with self.assertRaisesRegex(ValueError, 'Multiple complete'): find_seed_run([root])
            doc = read(root/'b'/'summary.json'); doc['status']='partial'; write(root/'b'/'summary.json',doc)
            self.assertEqual(find_seed_run([root]), root/'a')
            with self.assertRaisesRegex(ValueError, 'Complete stage32'): find_seed_run(override=root/'b')
            (root/'a'/'fold_1_seed_3407.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete stage32'): find_seed_run(override=root/'a')

    def test_exact_three_procedures_inner_only_selection_lock_before_scores_read_only_resume(self):
        rows,y,fold_id,pred,_,producer,identity=self.checked
        cat,cl,_,_=load_checked_cat_te(self.cat,self.reference,rows,y,fold_id,pred,identity)
        single,average,_,_,_=self.load_seeds(self.seeds)
        expected,expected_labels=np.empty((len(y),3)),[]
        for fold in range(CONFIG.n_splits):
            with np.load(self.seeds/f'inner_{fold}.npz') as a, np.load(self.cat/f'inner_{fold}.npz') as b:
                iv,p,c=a['valid_indices'],a['predictions'],b[cl[fold]['selected_variant']]
                expected_labels.extend([y[iv],y[iv]])
                wr,_=choose_weight(y[iv],p[:,0],c,producer['protocol']['min_inner_gain'])
                wa,_=choose_weight(y[iv],p.mean(axis=1),c,producer['protocol']['min_inner_gain'])
            mask=fold_id==fold
            expected[mask]=np.column_stack(((1-wr)*single[mask]+wr*cat[mask],
                (1-wr)*average[mask]+wr*cat[mask],(1-wa)*average[mask]+wa*cat[mask]))
        sources=(self.reference,self.cat,self.seeds)
        before={str(p):fingerprint(p) for source in sources for p in source.rglob('*') if p.is_file()}
        calls=[]
        def select(labels,first,second,threshold):
            np.testing.assert_array_equal(labels,expected_labels[len(calls)])
            calls.append(labels.copy())
            return choose_weight(labels,first,second,threshold)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output=Path(tmp)/'out'
            def score(labels,p):
                self.assertTrue((output/'lock.json').is_file())
                self.assertEqual(len(read(output/'lock.json')['folds']),CONFIG.n_splits)
                self.assertEqual(len(calls),2*CONFIG.n_splits)
                return roc_auc_score(labels,p)
            with patch(MODULE+'.choose_weight',side_effect=select),patch(MODULE+'.roc_auc_score',side_effect=score):
                result=run_seed_blend(self.data,self.reference,self.cat,self.seeds,output)
            resumed=run_seed_blend(self.data,self.reference,self.cat,self.seeds,output)
            for key,column in (('reference_nested_oof_auc',0),('frozen_weight_nested_oof_auc',1),('inner_weight_nested_oof_auc',2)):
                self.assertEqual(result[key],roc_auc_score(y,expected[:,column]))
            self.assertEqual(result['folds'],resumed['folds'])
            self.assertTrue(all(result[k] is False for k in ('training_performed','outer_winner_selected',
                'sealed_evaluated','submission_written','row_level_output_written')))
            self.assertEqual({p.name for p in output.iterdir()},{'manifest.json','lock.json','summary.json'})
        self.assertEqual(before,{str(p):fingerprint(p) for source in sources for p in source.rglob('*') if p.is_file()})

    def test_seed_identity_and_cache_tampering_stop_before_output(self):
        kinds=('source','data','config','protocol','parameters','split','inner_hash','inner_partition','seed_order',
               'rounds','scope','outer_hash','outer_partition','aggregate','summary','fold_summary','runtime')
        for kind in kinds:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp)/'seeds'; shutil.copytree(self.seeds,run)
                if kind in ('source','data','config','protocol','parameters','runtime'):
                    doc=read(run/'manifest.json')
                    if kind=='source': doc['source_sha256']='bad'
                    elif kind=='data': doc['input_sha256']['train.csv']='bad'
                    elif kind=='config': doc['config']['seed']=1
                    elif kind=='protocol': doc['protocol']['inner_seed']=1
                    elif kind=='parameters': doc['model_parameters']['2026']['num_leaves']=31
                    else: doc['versions']['numpy']='bad'
                    write(run/'manifest.json',doc)
                elif kind in ('inner_hash','outer_hash'):
                    (run/('inner_0.npz' if kind=='inner_hash' else 'fold_0_seed_42.npz')).write_bytes(b'bad')
                elif kind in ('split','inner_partition','seed_order','outer_partition','aggregate'):
                    name=('split.npz' if kind=='split' else 'inner_0.npz' if kind in ('inner_partition','seed_order')
                          else 'fold_0_seed_42.npz' if kind=='outer_partition' else 'predictions.npz')
                    path=run/name
                    with np.load(path) as a: arrays={k:a[k].copy() for k in a.files}
                    key={'split':'ids','inner_partition':'fit_indices','seed_order':'seeds',
                         'outer_partition':'valid_indices','aggregate':'average_oof'}[kind]
                    arrays[key][0]=-1 if kind!='aggregate' else .5
                    write_npz(path,**arrays)
                    if kind in ('inner_partition','seed_order'):
                        doc=read(run/'lock_0.json');doc['inner_prediction_sha256']=fingerprint(path)
                        write(run/'lock_0.json',doc)
                    elif kind=='outer_partition':
                        doc=read(run/'fold_0_seed_42.json');doc['prediction_sha256']=fingerprint(path)
                        write(run/'fold_0_seed_42.json',doc)
                elif kind in ('rounds','scope'):
                    doc=read(run/'lock_0.json')
                    if kind=='rounds': doc['inner']['42']['rounds']=CONFIG.max_rounds
                    else: doc['outer_labels_used']=True
                    write(run/'lock_0.json',doc)
                else:
                    doc=read(run/'summary.json')
                    if kind=='summary': doc['pooled_delta']=float('nan')
                    else: doc['folds'][0]['average_auc']=float('nan')
                    write(run/'summary.json',doc)
                output=Path(tmp)/'out'
                with self.assertRaises(ValueError): run_seed_blend(self.data,self.reference,self.cat,run,output)
                self.assertFalse(output.exists())

    def test_different_seed_producer_runtime_recorded_arithmetic_only(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            run,output=Path(tmp)/'seeds',Path(tmp)/'out';shutil.copytree(self.seeds,run)
            doc=read(run/'manifest.json');doc['versions']['python']='3.14.0';write(run/'manifest.json',doc)
            for fold in range(CONFIG.n_splits):
                lock=read(run/f'lock_{fold}.json');lock['manifest_sha256']=fingerprint(run/'manifest.json')
                write(run/f'lock_{fold}.json',lock)
                for seed in (42,2026,3407):
                    path=run/f'fold_{fold}_seed_{seed}.json';meta=read(path)
                    meta['lock_sha256']=fingerprint(run/f'lock_{fold}.json');write(path,meta)
            result=run_seed_blend(self.data,self.reference,self.cat,run,output)
            self.assertFalse(result['training_performed'])
            self.assertEqual(read(output/'manifest.json')['seed_manifest']['versions']['python'],'3.14.0')

    def test_output_overlap_and_changed_provenance_reuse_stop(self):
        for source in (self.data,self.reference,self.cat,self.seeds):
            with self.assertRaisesRegex(ValueError,'separate from source'):
                run_seed_blend(self.data,self.reference,self.cat,self.seeds,source)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            output,run=Path(tmp)/'out',Path(tmp)/'seeds';shutil.copytree(self.seeds,run)
            run_seed_blend(self.data,self.reference,self.cat,run,output)
            doc=read(run/'summary.json');doc['extra']='changed';write(run/'summary.json',doc)
            with self.assertRaisesRegex(ValueError,'manifest mismatch'):
                run_seed_blend(self.data,self.reference,self.cat,run,output)

    def test_standalone_notebook_executes_without_training_libraries_or_csv(self):
        saved={k:v for k,v in sys.modules.items() if k=='s6e10' or k.startswith('s6e10.')}
        saved_path,original_import=sys.path[:],builtins.__import__
        def without_training(name,*args,**kwargs):
            if name.split('.')[0] in ('lightgbm','xgboost','catboost','torch'):
                raise AssertionError(f'No training import: {name}')
            return original_import(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root,namespace=Path(tmp),dict(__name__='__main__',display=lambda value:None)
            try:
                for name in saved: del sys.modules[name]
                with patch('builtins.__import__',side_effect=without_training):
                    for cell in build_seed_blend()['cells']:
                        if cell['cell_type']!='code': continue
                        code=''.join(cell['source'])
                        if cell['id']=='source':
                            code='\n'.join(line.replace('/kaggle/working',root.as_posix())
                                if line.startswith(('PACKAGE = ',"if '/kaggle/working'")) else line for line in code.splitlines())
                        else: code=code.replace('/kaggle/working',root.as_posix())
                        exec(compile(code,cell['id'],'exec'),namespace)
                        if cell['id']=='settings': namespace.update(DATA_OVERRIDE=self.data,
                            REFERENCE_RUN=self.reference,CAT_TE_RUN=self.cat,SEED_RUN=self.seeds)
                self.assertEqual(namespace['summary']['status'],'complete')
                self.assertFalse(list(root.rglob('*.csv')))
                self.assertFalse(list(root.rglob('*.npz')))
                self.assertNotIn('s6e10.seed_comparison',sys.modules)
            finally:
                for name in list(sys.modules):
                    if name=='s6e10' or name.startswith('s6e10.'): del sys.modules[name]
                sys.modules.update(saved);sys.path[:]=saved_path


if __name__=='__main__': unittest.main()
