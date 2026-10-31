"""One prospectively fixed public joint-parameter adaptation; exact cached77 control."""
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from . import soft_label_trees as control
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data

EXPERIMENT='gpu_deep_regularized_xgb81_v1'
MODULES=(*control.MODULES,'deep_regularized_xgb.py')
PARAMETERS=dict(objective='binary:logistic',tree_method='hist',device='cuda:0',eta=.019,
    max_depth=9,colsample_bytree=.37,reg_lambda=15.7,min_child_weight=20,max_bin=256,seed=42,nthread=4)
RECIPE=dict(rounds=4000,parameters=PARAMETERS,folds=5,weight=.1,budget_seconds=7200,
            replay_rows=8192,replay_atol=1e-5,replay_rtol=0)
NOTE=('Discussion753959 joint-parameter adaptation, not author score reproduction or a pure '
      'depth ablation. Prospectively fixed4000rounds/depth9/eta.019/column.37/lambda15.7; '
      'same fit-local26 features and ten scopes as77, no added original-data teacher. '
      'Exact saved77 teacher_xgb control, no control refits. Five calibration fits exclude '
      'H/sealed; five final fits may include sealed for fitting only; sealed never scored. '
      'All ten fits and saved CPU replay/hash/identity/features/CSV audit precede H reporting. '
      'Shared historicalH is exploratory, not independent OOF. One fixed59prob90/new10 '
      'submission regardless of H/Public. No parameter/round/seed/weight search, no final-slot '
      'change. CUDA0 required, no fallback/resume, two-hour budget checked every iteration.')


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def source_fingerprint():
    h=hashlib.sha256()
    for name in MODULES:
        h.update(name.encode());h.update(Path(__file__).with_name(name).read_text(encoding='utf8').replace('\r\n','\n').encode())
    return h.hexdigest()


def validate_plan(plan):
    expected=dict(experiment=EXPERIMENT,source_sha256=source_fingerprint(),recipe=RECIPE,
                  model_fits=10,maximum_submissions=1,dependencies=control.DEPENDENCIES)
    if any(plan.get(k)!=v for k,v in expected.items()):raise ValueError('Frozen81 plan/source differs')
    control.validate_plan(plan['control_plan'])
    if plan['control_report']['status']!='complete':raise ValueError('Incomplete77 control')


def check_files(root,pins,extras=()):
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual!=set(pins)|{n for n in extras if (root/n).is_file()}:raise ValueError('Artifact file set differs')
    for name,pin in pins.items():
        p=(root/name).resolve()
        if root.resolve() not in p.parents or p.is_symlink() or fingerprint(p)!=pin:raise ValueError('Artifact hash differs')


def prepare_control(root,plan,split,fixture=False):
    root=Path(root)
    if read(root/'summary.json')!=plan['control_report']:raise ValueError('Pinned77 report differs')
    check_files(root,plan['control_report']['artifact_sha256'],('summary.json',))
    if read(root/'manifest.json')['plan']!=plan['control_plan']:raise ValueError('Pinned77 plan differs')
    with np.load(root/'split.npz',allow_pickle=False) as a:
        for k,v in split.items():np.testing.assert_array_equal(a[k],v)
    if not fixture:
        for name in control.MODULES:
            if (root.parent/'s6e10_77'/name).read_text(encoding='utf8').replace('\r\n','\n')!=Path(__file__).with_name(name).read_text(encoding='utf8').replace('\r\n','\n'):
                raise ValueError('Pinned77 source differs')
    return dict(status='all77_hashes_verified',summary_sha256=fingerprint(root/'summary.json'),
                files=len(plan['control_report']['artifact_sha256']),control_refitted=False)


def scope_inputs(train,test,y,split,name,root):
    indices=split[name];query=train.iloc[split['historical_h']] if name.startswith('calibration') else test
    if name.startswith('calibration') and any(np.intersect1d(indices,split[k]).size for k in ('historical_h','sealed')):
        raise ValueError('H/sealed in calibration fit')
    labels=y.iloc[indices].to_numpy(np.float64)
    xf,xq,xt,state=control.feature_matrices(train.iloc[indices],query,test,labels)
    folder=Path(root)/name
    if state!=read(folder/'preprocessing.json'):raise ValueError('Fit-local77 state differs')
    with np.load(folder/'features.npz',allow_pickle=False) as a:
        for k,v in [('fit',xf),('query',xq),('test',xt)]:np.testing.assert_array_equal(a[k],v)
    with np.load(folder/'rows.npz',allow_pickle=False) as a:
        for k,v in [('fit_indices',indices),('fit_ids',train.id.iloc[indices]),('query_ids',query.id),
                    ('test_ids',test.id),('fit_y',labels)]:np.testing.assert_array_equal(a[k],v)
    return xf,xq,labels,state,query


def fit_model(xf,labels,xq,categorical,folder,deadline,fixture=False):
    import xgboost as xgb
    control.check_budget(deadline);folder.mkdir()
    params=dict(PARAMETERS)
    if fixture:params.update(device='cpu',max_depth=2)
    rounds=3 if fixture else 4000
    class Guard(xgb.callback.TrainingCallback):
        def before_training(self,model):
            if json.loads(model.save_config())['learner']['generic_param']['device']!=params['device']:raise RuntimeError('XGB device fallback')
            return model
        def after_iteration(self,model,epoch,evals_log):
            control.check_budget(deadline);return False
    model=xgb.train(params,control.xgb_matrix(xf,categorical,labels),num_boost_round=rounds,callbacks=[Guard()])
    if model.num_boosted_rounds()!=rounds:raise ValueError('Incomplete81 rounds')
    p=control.base.probability(control.predict(model,'xgb',xq,categorical),len(xq))
    model.save_model(folder/'model.ubj')
    write_npz(folder/'predictions.npz',prediction=p)
    write_json(folder/'complete.json',dict(parameters=params,rounds=rounds,fit_rows=len(xf),query_rows=len(xq),
        labels_sha256=control.base.array_hash(labels)))
    del model;gc.collect();control.check_budget(deadline)
    return p


def replay(folder,x,categorical,expected,rounds):
    import xgboost as xgb
    model=xgb.Booster();model.load_model(Path(folder)/'model.ubj');model.set_param({'device':'cpu','nthread':4})
    if model.num_boosted_rounds()!=rounds:raise ValueError('Saved rounds differ')
    p=control.predict(model,'xgb',x[:8192],categorical)
    np.testing.assert_allclose(p,expected[:8192],atol=1e-5,rtol=0)
    return float(np.max(abs(p-expected[:8192])))


def audit_output(root,data,control_root,plan,fixture=False):
    root=Path(root);producer=read(root/'producer.json')
    check_files(root,producer['artifact_sha256'],('producer.json','saved_output_audit.json','summary.json'))
    if read(root/'manifest.json')['plan']!=plan:raise ValueError('Saved81 plan differs')
    train,test,sample,y,hashes=load_data(data);split=control.base.layout(y)
    if hashes!=plan['input_sha256']:raise ValueError('Saved81 input differs')
    tasks=producer['tasks']
    if not fixture and tasks!=[f'{mode}_{i}' for mode in ('calibration','final') for i in range(5)]:raise ValueError('Incomplete81 scopes')
    with np.load(root/'split.npz',allow_pickle=False) as a:
        for k,v in split.items():np.testing.assert_array_equal(a[k],v)
    with np.load(root/'predictions.npz',allow_pickle=False) as a:saved={k:a[k].copy() for k in a.files}
    np.testing.assert_array_equal(saved['test_ids'],sample.id)
    np.testing.assert_array_equal(saved['selection_indices'],split['historical_h'])
    with np.load(Path(control_root)/'predictions.npz',allow_pickle=False) as a:
        for k in ('baseline_h','baseline_test'):np.testing.assert_array_equal(saved[k],a[k])
    if not fixture and hashlib.sha256(sample.assign(satisfaction=saved['baseline_test']).to_csv(index=False,lineterminator='\n').encode()).hexdigest()!=control.base.BASELINE_CSV_SHA:
        raise ValueError('Exact59 baseline differs')
    members={m:[] for m in ('calibration','final')};controls={m:[] for m in members};error=0.
    for name in tasks:
        xf,xq,labels,state,query=scope_inputs(train,test,y,split,name,control_root)
        folder=root/name;cat=state['categorical_indices']
        if read(folder/'preprocessing.json')!=state:raise ValueError('Saved81 fit state differs')
        with np.load(folder/'rows.npz',allow_pickle=False) as a:
            for k,v in [('fit_indices',split[name]),('fit_ids',train.id.iloc[split[name]]),('fit_y',labels),('query_ids',query.id)]:np.testing.assert_array_equal(a[k],v)
        with np.load(folder/'replay_features.npz',allow_pickle=False) as a:np.testing.assert_array_equal(a['query'],xq[:8192])
        meta=read(folder/'complete.json');params=dict(PARAMETERS)
        if fixture:params.update(device='cpu',max_depth=2)
        if meta!=dict(parameters=params,rounds=3 if fixture else 4000,fit_rows=len(xf),query_rows=len(xq),labels_sha256=control.base.array_hash(labels)):
            raise ValueError('Saved81 parameters differ')
        with np.load(folder/'predictions.npz',allow_pickle=False) as a:p=control.base.probability(a['prediction'].copy(),len(query))
        error=max(error,replay(folder,xq,cat,p,3 if fixture else 4000))
        with np.load(Path(control_root)/name/'teacher_xgb/predictions.npz',allow_pickle=False) as a:cp=a['prediction'][len(test):].copy()
        mode='calibration' if name.startswith('calibration') else 'final'
        members[mode].append(p);controls[mode].append(cp)
        print(f'Saved81 CPU replay: {name} passed',flush=True)
    for mode in members:
        for prefix,values in [('',members[mode]),('control_',controls[mode])]:
            a=np.stack(values);np.testing.assert_array_equal(saved[f'{prefix}{mode}_members'],a)
            np.testing.assert_array_equal(saved[f'{prefix}{mode}_mean'],a.mean(0,dtype=np.float64))
    hp=.9*saved['baseline_h']+.1*saved['calibration_mean'];tp=.9*saved['baseline_test']+.1*saved['final_mean']
    np.testing.assert_array_equal(saved['blend_h'],hp);np.testing.assert_array_equal(saved['blend_test'],tp)
    if (root/'submission.csv').read_bytes()!=sample.assign(satisfaction=tp).to_csv(index=False,lineterminator='\n').encode():raise ValueError('Fixed81 CSV bytes differ')
    return dict(status='saved_output_audit_passed',models=len(tasks),verified_files=len(producer['artifact_sha256']),
                replay_max_absolute_error=error,producer_sha256=fingerprint(root/'producer.json'),sealed_evaluated=False,
                independent_local_inference=False,control_refitted=False)


def run(data,control_root,output,plan,*,test_only_cpu=False,fixture_tasks=None):
    started=time.perf_counter();validate_plan(plan);data,control_root,output=map(lambda p:Path(p).resolve(),(data,control_root,output))
    if any(output==p or p in output.parents or output in p.parents for p in (data,control_root)):raise ValueError('Input/output overlap')
    if output.exists() and any(output.iterdir()):raise ValueError('Existing/partial81 output; no resume')
    train,test,sample,y,hashes=load_data(data)
    if hashes!=plan['input_sha256']:raise ValueError('Input hashes differ')
    if (test_only_cpu and len(train)>1000) or (not test_only_cpu and fixture_tasks is not None):raise ValueError('CPU fixture boundary exceeded')
    split=control.base.layout(y)
    if {k:control.base.array_hash(v) for k,v in split.items()}!=plan['split_sha256']:raise ValueError('Split hashes differ')
    prerequisite=prepare_control(control_root,plan,split,test_only_cpu)
    versions=control.preflight(test_only_cpu)
    tasks=[f'{m}_{i}' for m in ('calibration','final') for i in range(5)] if fixture_tasks is None else list(fixture_tasks)
    with np.load(control_root/'predictions.npz',allow_pickle=False) as a:bh,bt=a['baseline_h'].copy(),a['baseline_test'].copy()
    control.base.probability(bh,len(split['historical_h']));control.base.probability(bt,len(test))
    ensure_manifest(output,dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),plan=plan,versions=versions,tasks=tasks,note=NOTE))
    write_json(output/'control_audit.json',prerequisite);write_npz(output/'split.npz',**split)
    deadline=started+7200;predictions={};cached={}
    try:
        for name in tasks:
            xf,xq,labels,state,query=scope_inputs(train,test,y,split,name,control_root)
            folder=output/name;folder.mkdir();write_json(folder/'preprocessing.json',state)
            write_npz(folder/'rows.npz',fit_indices=split[name],fit_ids=train.id.iloc[split[name]].to_numpy(),fit_y=labels,query_ids=query.id.to_numpy())
            write_npz(folder/'replay_features.npz',query=xq[:8192])
            with np.load(control_root/name/'teacher_xgb/predictions.npz',allow_pickle=False) as a:cp=a['prediction'].copy()
            # Original control query begins with TEST; replay this original declared segment.
            with np.load(control_root/name/'features.npz',allow_pickle=False) as a:tx=a['test'][:8192].copy()
            replay(control_root/name/'teacher_xgb',tx,state['categorical_indices'],cp[:len(tx)],3 if test_only_cpu else 1500)
            cached[name]=cp[len(test):]
            predictions[name]=fit_model(xf,labels,xq,state['categorical_indices'],folder/'deep',deadline,test_only_cpu)
            # Keep one model folder layout at scope root for audit and inspection.
            for p in (folder/'deep').iterdir():p.rename(folder/p.name)
            (folder/'deep').rmdir()
            print(f'Deep81 {name} complete; no AUC inspected',flush=True);gc.collect()
        saved=dict(baseline_h=bh,baseline_test=bt,selection_indices=split['historical_h'],test_ids=sample.id.to_numpy())
        for mode in ('calibration','final'):
            names=[n for n in tasks if n.startswith(mode)]
            if not names:raise ValueError('Both81 modes required')
            for prefix,values in [('',predictions),('control_',cached)]:
                members=np.stack([values[n] for n in names]);saved[f'{prefix}{mode}_members']=members
                saved[f'{prefix}{mode}_mean']=members.mean(0,dtype=np.float64)
        saved['blend_h']=.9*bh+.1*saved['calibration_mean'];saved['blend_test']=control.base.probability(.9*bt+.1*saved['final_mean'],len(test))
        write_npz(output/'predictions.npz',**saved)
        sample.assign(satisfaction=saved['blend_test']).to_csv(output/'submission.csv',index=False,lineterminator='\n')
        write_json(output/'producer.json',dict(status='models_complete_unscored',tasks=tasks,artifact_sha256={p.relative_to(output).as_posix():fingerprint(p) for p in sorted(output.rglob('*')) if p.is_file()}))
        control.check_budget(deadline)
        audit=audit_output(output,data,control_root,plan,test_only_cpu);write_json(output/'saved_output_audit.json',audit)
        control.check_budget(deadline)
        scores={k:float(roc_auc_score(y.iloc[split['historical_h']],saved[v])) for k,v in [('baseline59','baseline_h'),('cached77_control','control_calibration_mean'),('deep_mean','calibration_mean'),('fixed10pct','blend_h')]}
        summary=dict(status='complete_with_saved_artifact_audit',model_fits=len(tasks),historical_h_auc=scores,
            paired_h_delta=scores['deep_mean']-scores['cached77_control'],control_refitted=False,independent_validation=False,
            sealed_evaluated=False,final_pair_changed=False,submission=dict(file='submission.csv',sha256=fingerprint(output/'submission.csv'),rows=len(test)),
            saved_output_audit=audit,pipeline_seconds=time.perf_counter()-started,note=NOTE,
            artifact_sha256={p.relative_to(output).as_posix():fingerprint(p) for p in sorted(output.rglob('*')) if p.is_file()})
        write_json(output/'summary.json',summary);return summary
    except Exception as exc:
        write_json(output/'failure.json',dict(status='failed',error_type=type(exc).__name__,message=str(exc)));raise
