import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from build_notebooks import build_profile_expansion_blend
from s6e10 import capacity127_comparison as capacity
from s6e10 import profile_expansion_comparison as profile_expansion
from s6e10 import regularization_comparison as reference_stage
from s6e10 import profile_expansion_blend as stage
from s6e10.artifacts import write_json
from s6e10.models import BaselineConfig
from s6e10.nested import inner_split, sealed_split
from s6e10.split import make_splits
from test_diversity_finalize import write_fixture

CONFIG=BaselineConfig(n_splits=2,threads=1,max_rounds=60,early_stopping=3,log_period=0)
MODULE='s6e10.profile_expansion_blend'


class ProfileExpansionBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        cls.data,cls.train,_,cls.hashes=write_fixture(cls.root)
        cls.a,cls.b=cls.root/'profile_expansion',cls.root/'capacity'
        cls.output=cls.root/'consumer'
        cls.reference=cls.root/'reference45'
        with contextlib.redirect_stdout(io.StringIO()):
            reference_stage.run_regularization_comparison(cls.data,cls.reference,CONFIG)
            profile_expansion.run_profile_expansion_comparison(cls.data,cls.a,CONFIG,reference_run=cls.reference)
            versions=capacity.runtime_versions();versions['python']='fixture-other-runtime'
            with patch('s6e10.capacity127_comparison.runtime_versions',return_value=versions):
                capacity.run_capacity127_comparison(cls.data,cls.b,CONFIG,cat_device='CPU')
            cls.summary=stage.run_profile_expansion_blend(cls.data,cls.a,cls.b,cls.output,cls.hashes,reference_run=cls.reference)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_cross_runtime_arithmetic_shared_cat_and_exact_selected_predictions(self):
        manifest=stage.read(self.output/'manifest.json')
        self.assertNotEqual(manifest['producer_versions']['capacity']['python'],manifest['producer_versions']['profile_expansion']['python'])
        self.assertTrue(manifest['cross_runtime_arithmetic_only'])
        self.assertFalse(manifest['fitting_performed'])
        self.assertEqual(set(manifest['producer_artifact_sha256']),{'profile_expansion','capacity'})
        with np.load(self.output/'predictions.npz') as q:
            for fold in range(CONFIG.n_splits):
                lock=stage.read(self.output/f'lock_{fold}.json')
                cat=np.load(self.b/f'outer_{fold}_cat_{lock["view"]}.npz')['pred']
                p=q['predictions'][q['fold_id']==fold]
                for i,v in enumerate(profile_expansion.VARIANTS):
                    values=[np.load(self.a/f'outer_{fold}_lgb_{v}_seed{s}.npz')['pred'] for s in profile_expansion.SEEDS]
                    expected=(1-lock['cat_weight'])*np.column_stack(values).mean(axis=1)+lock['cat_weight']*cat
                    np.testing.assert_array_equal(p[:,i],expected)
                np.testing.assert_array_equal(p[:,2],p[:,profile_expansion.VARIANTS.index(lock['selected_variant'])])

    def test_replay_never_calls_any_fitter(self):
        with (contextlib.redirect_stdout(io.StringIO()),
              patch('s6e10.capacity127_comparison.fit_lgb',side_effect=AssertionError('No fit')),
              patch('s6e10.capacity127_comparison.fit_cat',side_effect=AssertionError('No fit')),
              patch('s6e10.profile_expansion_comparison.fit_lgb',side_effect=AssertionError('No fit')),
              patch('s6e10.regularization_comparison.fit_lgb',side_effect=AssertionError('No fit'))):
            summary=stage.run_profile_expansion_blend(self.data,self.a,self.b,self.output,self.hashes,reference_run=self.reference)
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
            stage.run_profile_expansion_blend(self.data,self.a,self.b,output,self.hashes,reference_run=self.reference)
            for i,labels in enumerate(seen):np.testing.assert_array_equal(labels,expected[i//2])
        predictions={('lgb',f'{v}_seed{s}'):(np.array([.1,.9]),{}) for v in profile_expansion.VARIANTS for s in profile_expansion.SEEDS}
        cats={('cat',v):(np.array([.2,.8]),{}) for v in capacity.VIEWS}
        with patch(MODULE+'.choose_weight',return_value=(0.,{'0.0':.8})),patch(MODULE+'.roc_auc_score',side_effect=[.8,.80001]):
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
                        stage.run_profile_expansion_blend(self.data,self.a,copied,output,self.hashes,reference_run=self.reference)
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
                    with self.assertRaises(ValueError):stage.run_profile_expansion_blend(self.data,self.a,self.b,output,self.hashes,reference_run=self.reference)

    def test_notebook_is_cpu_arithmetic_with_both_producer_inputs(self):
        n=build_profile_expansion_blend()
        self.assertEqual(n['metadata']['kaggle']['accelerator'],'none')
        self.assertFalse(n['metadata']['kaggle']['isInternetEnabled'])
        for c in n['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
        fit=''.join(n['cells'][4]['source'])
        self.assertIn('run_profile_expansion_blend(DATA, PROFILE_EXPANSION_RUN, CAPACITY_RUN',fit)
        self.assertNotIn('run_profile_expansion_comparison(',fit)


    def test_reference_required_and_full_chain_corruption_stops_before_writes(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for case in ('absent','missing','corrupt','summary'):
                with self.subTest(case=case):
                    ref=Path(tmp)/case;shutil.copytree(self.reference,ref)
                    if case=='missing':(ref/'inner_1_lgb_control_seed42.json').unlink()
                    if case=='corrupt':(ref/'outer_1_lgb_control_seed42.npz').write_bytes(b'corrupt')
                    if case=='summary':
                        p=ref/'summary.json';m=stage.read(p);m['pooled_auc']['control']+=.001;write_json(p,m)
                    output=Path(tmp)/(case+'-out')
                    with self.assertRaises((ValueError,OSError)):
                        stage.run_profile_expansion_blend(self.data,self.a,self.b,output,self.hashes,
                            reference_run=None if case=='absent' else ref)
                    self.assertFalse(output.exists())

    def test_copied_control_must_match_checked_reference(self):
        train,_,_,y,hashes=stage.load_data(self.data)
        dev,sealed=sealed_split(y,stage.SelectionProtocol())
        real=profile_expansion.check_reference_controls
        def changed(cached,reference,config):
            key=('lgb','control_seed42')
            pred,meta=cached[1][2][key]
            pred=pred.copy();pred[0]=1-pred[0]
            cached[1][2][key]=pred,meta
            return real(cached,reference,config)
        with patch('s6e10.profile_expansion_comparison.check_reference_controls',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'Copied control'):
                stage.checked_profile_expansion_producer(self.a,self.reference,train.id.to_numpy(),dev,sealed,train,y,hashes)

    def test_inner_gain_adoption_and_fallback(self):
        predictions={('lgb',f'{v}_seed{s}'):(np.array([.1,.9]),{}) for v in profile_expansion.VARIANTS for s in profile_expansion.SEEDS}
        cats={('cat',v):(np.array([.2,.8]),{}) for v in capacity.VIEWS}
        for challenger,expected in ((.50001,'control'),(.5002,'profiles')):
            with patch(MODULE+'.choose_weight',return_value=(0.,{'0.0':.5})),patch(MODULE+'.roc_auc_score',side_effect=[.5,challenger]):
                lock=stage.derive_blend_lock(self.output,0,predictions,cats,np.array([0,1]),stage.SelectionProtocol())
            self.assertEqual(lock['selected_variant'],expected)

    def test_clean_embedded_notebook_executes_without_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);working=path/'working';working.mkdir()
            notebook=build_profile_expansion_blend()
            overrides=dict(DATA_OVERRIDE=str(self.data),RUN=str(path/'result'),PROFILE_EXPANSION_RUN=str(self.a),
                CAPACITY_RUN=str(self.b),REFERENCE_RUN=str(self.reference),EXPECTED_INPUT_SHA256=self.hashes)
            script=path/'execute.py'
            script.write_text(
                'import json\nfrom pathlib import Path\n'
                'def no_fit(*args,**kwargs): raise AssertionError("No fitting in consumer notebook")\n'
                'ns={"display":lambda *args:None}\n'
                f'notebook=json.loads({json.dumps(notebook)!r})\n'
                'for c in notebook["cells"]:\n'
                '    if c["cell_type"]!="code": continue\n'
                f'    source="".join(c["source"]).replace("/kaggle/working",{working.as_posix()!r})\n'
                '    exec(compile(source,c["id"],"exec"),ns)\n'
                '    if c["id"]=="settings":\n'
                f'        ns.update({overrides!r})\n'
                '        for k in ("RUN","PROFILE_EXPANSION_RUN","CAPACITY_RUN","REFERENCE_RUN"): ns[k]=Path(ns[k])\n'
                '    if c["id"]=="source":\n'
                '        from s6e10 import profile_expansion_comparison as rate, regularization_comparison as reference, capacity127_comparison as capacity\n'
                '        rate.fit_lgb=reference.fit_lgb=capacity.fit_lgb=capacity.fit_cat=no_fit\n'
                'from s6e10.profile_expansion_blend import source_fingerprint\n'
                f'assert source_fingerprint()=={stage.source_fingerprint()!r}\n',encoding='utf-8')
            completed=subprocess.run([sys.executable,str(script)],cwd=path,capture_output=True,text=True,timeout=60)
            self.assertEqual(completed.returncode,0,completed.stdout+completed.stderr)
            actual=stage.read(path/'result/summary.json')
            self.assertEqual(actual['pooled_auc'],self.summary['pooled_auc'])
            self.assertEqual(actual['folds'],self.summary['folds'])


if __name__=='__main__':unittest.main()
