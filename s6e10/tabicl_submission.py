"""One fixed raw TabICLv2 context ensemble, followed by saved-output audit."""
import gc
import hashlib
import importlib.metadata as md
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from . import tabicl_resource as resource
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data

EXPERIMENT='gpu_tabiclv2_fixed10pct80_v1'
MODULES=(*resource.MODULES,'tabicl_submission.py')
DEPENDENCIES=resource.DEPENDENCIES
RECIPE=dict(context_rows=16384,context_seed=2042,estimators=2,query_batch_rows=1024,
            folds=5,weight=.1,replay_rows=8192,replay_atol=1e-5,replay_rtol=0,budget_seconds=10800)
NOTE=('One prospectively fixed raw21 TabICLv2 context ensemble. Ten fresh contexts '
      '(five calibration/five final), two transformed estimators each. Public synthetic '
      'pretrained weights remain fixed; no gradient training and no competition OOF. '
      'Context16384 stratified seed2042 within each fitting scope; dictionaries and '
      'all internal transforms fit context only. Calibration context excludes H/sealed. '
      'Final context may include sealed for fitting only; sealed never scored. '
      'Pilot cache is used solely for resource artifact verification, then discarded. '
      'No pilot cache is reused for accuracy. External query chunks1024 match pilot '
      'resource measurement. Shared historicalH is exploratory, not independent OOF. '
      'No H/Public recipe/weight/context/seed selection. One59prob90/new10 CSV '
      'irrespective of H/Public after full saved-output hash/identity/CSV audit and '
      'first8192query same-GPU saved-cache replay for all10 contexts at1e-5/rtol0. '
      'No independent local inference claim. Preserve59/V18 final slots. CUDA0 '
      'required, no CPU fallback/resume; budget checked after context fit and every chunk.')


def source_fingerprint():
    h=hashlib.sha256()
    for name in MODULES:
        h.update(name.encode());h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n','\n').encode())
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_plan(plan):
    expected=dict(experiment=EXPERIMENT,source_sha256=source_fingerprint(),recipe=RECIPE,
                  dependencies=DEPENDENCIES,checkpoint_sha256=resource.CHECKPOINT_SHA,
                  context_fits=10,internal_estimators=20,maximum_submissions=1)
    if any(plan.get(k)!=v for k,v in expected.items()):raise ValueError('Frozen80 plan/source differs')
    resource.validate_plan(plan['resource_pilot_plan'])
    report=plan['resource_report']
    if report['status']!='complete_resource_only' or report['accuracy_evaluated'] or report['submission_written']:
        raise ValueError('Resource prerequisite differs')
    if report['projected_ten_scope_fit_seconds']+report['projected_ten_scope_query_seconds']>21600:
        raise ValueError('Prospective resource gate failed')


def context_indices(scope,y,fixture=False):
    context,_=train_test_split(scope,train_size=64 if fixture else 16384,random_state=2042,
                              stratify=np.asarray(y)[scope])
    return np.sort(context)


def predict_chunks(model,x,deadline):
    result=[]
    for start in range(0,len(x),1024):
        if time.perf_counter()>=deadline:raise TimeoutError('Stage80 chunk budget exceeded')
        p=model.predict_proba(x[start:start+1024])
        if p.shape!=(min(1024,len(x)-start),2) or list(model.classes_)!=[0,1]:raise ValueError('TFM class/shape differs')
        result.append(resource.base.probability(p[:,1].astype(np.float64),len(p)))
        if time.perf_counter()>=deadline:raise TimeoutError('Stage80 chunk budget exceeded')
    return np.concatenate(result)


def check_hashes(root,declared,extra):
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual!=set(declared)|{name for name in extra if (root/name).is_file()} or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Saved file set differs')
    for name,pin in declared.items():
        path=(root/name).resolve()
        if root.resolve() not in path.parents or fingerprint(path)!=pin:raise ValueError('Saved artifact hash differs')


def audit_pilot(root,data,plan,checkpoint,deadline,fixture=False):
    from tabicl import TabICLClassifier
    root=Path(root);report=read(root/'summary.json')
    if report!=plan['resource_report']:raise ValueError('Pinned resource report differs')
    check_hashes(root,report['artifact_sha256'],{'summary.json'})
    manifest=read(root/'manifest.json')
    if manifest['plan']!=plan['resource_pilot_plan'] or manifest['experiment']!=resource.EXPERIMENT+('_cpu_fixture' if fixture else ''):
        raise ValueError('Pilot plan differs')
    if not fixture:
        package=root.parent/'s6e10_79'
        for name in resource.MODULES:
            if (package/name).read_text(encoding='utf8').replace('\r\n','\n')!=Path(__file__).with_name(name).read_text(encoding='utf8').replace('\r\n','\n'):
                raise ValueError('Pilot producer source differs')
        resource.checked_checkpoint(root.parent/'tabicl_weights'/resource.CHECKPOINT)
    train,_,_,y,hashes=load_data(data)
    if hashes!=plan['input_sha256']:raise ValueError('Pilot audit data differs')
    context,query=resource.pilot_rows(y,fixture)
    state=resource.fit_state(train.iloc[context])
    if state!=read(root/'preprocessing.json'):raise ValueError('Pilot context-only state differs')
    with np.load(root/'inputs.npz',allow_pickle=False) as a:
        for name,value in [('context_indices',context),('query_indices',query),('context_ids',train.id.iloc[context]),
                           ('query_ids',train.id.iloc[query]),('context_y',y.iloc[context]),
                           ('context_features',resource.transform(train.iloc[context],state)),
                           ('query_features',resource.transform(train.iloc[query],state))]:np.testing.assert_array_equal(a[name],value)
    model=TabICLClassifier.load(root/'context.pkl',device='cpu' if fixture else 'cuda:0')
    p=predict_chunks(model,resource.transform(train.iloc[query],state),deadline)
    with np.load(root/'predictions.npz',allow_pickle=False) as a:
        np.testing.assert_allclose(a['prediction'],a['replay'],atol=1e-5,rtol=0)
        np.testing.assert_allclose(p,a['prediction'][:,1],atol=1e-5,rtol=0)
    del model;gc.collect()
    return dict(status='pilot_artifacts_verified',files=len(report['artifact_sha256']),
                summary_sha256=fingerprint(root/'summary.json'),accuracy_evaluated=False)


def audit_output(root,data,plan,checkpoint,deadline,fixture=False):
    import torch
    from tabicl import TabICLClassifier
    root=Path(root);producer=read(root/'producer.json')
    check_hashes(root,producer['artifact_sha256'],{'producer.json','saved_output_audit.json','summary.json'})
    train,test,sample,y,hashes=load_data(data);split=resource.base.layout(y)
    if hashes!=plan['input_sha256']:raise ValueError('Saved-output data differs')
    tasks=producer['tasks']
    if read(root/'manifest.json')['plan']!=plan:raise ValueError('Saved plan differs')
    with np.load(root/'split.npz',allow_pickle=False) as a:
        for k,value in split.items():np.testing.assert_array_equal(a[k],value)
    if not fixture and tasks!=[f'{mode}_{i}' for mode in ('calibration','final') for i in range(5)]:raise ValueError('Incomplete contexts')
    with np.load(root/'predictions.npz',allow_pickle=False) as a:saved={k:a[k].copy() for k in a.files}
    np.testing.assert_array_equal(saved['test_ids'],sample.id)
    np.testing.assert_array_equal(saved['selection_indices'],split['historical_h'])
    if not fixture:
        control=sample.assign(satisfaction=saved['baseline_test']).to_csv(index=False,lineterminator='\n').encode()
        if hashlib.sha256(control).hexdigest()!=resource.base.BASELINE_CSV_SHA:raise ValueError('Exact59 control differs')
    max_error=0.;members={'calibration':[],'final':[]}
    for name in tasks:
        folder=root/name;meta=read(folder/'complete.json')
        scope=split[name];context=context_indices(scope,y,fixture)
        query=train.iloc[split['historical_h']] if name.startswith('calibration') else test
        state=resource.fit_state(train.iloc[context])
        if state!=read(folder/'preprocessing.json'):raise ValueError('Context-only fitting state differs')
        with np.load(folder/'inputs.npz',allow_pickle=False) as a:
            for key,value in [('scope_fit_indices',scope),('context_indices',context),('context_ids',train.id.iloc[context]),
                ('query_ids',query.id),('context_y',y.iloc[context]),
                ('context_features',resource.transform(train.iloc[context],state)),
                ('replay_features',resource.transform(query.iloc[:8192],state))]:np.testing.assert_array_equal(a[key],value)
        with np.load(folder/'predictions.npz',allow_pickle=False) as a:
            p=resource.base.probability(a['prediction'].copy(),len(query))
        model=TabICLClassifier.load(folder/'context.pkl',device='cpu' if fixture else 'cuda:0')
        expected_params=resource.parameters(checkpoint,fixture)
        if any(model.get_params(deep=False)[k]!=v for k,v in expected_params.items()):raise ValueError('Saved TFM parameters differ')
        replay=predict_chunks(model,resource.transform(query.iloc[:8192],state),deadline)
        np.testing.assert_allclose(replay,p[:8192],atol=1e-5,rtol=0)
        max_error=max(max_error,float(np.max(abs(replay-p[:8192]))))
        if meta['context_rows']!=len(context) or meta['query_rows']!=len(query):raise ValueError('Saved context counts differ')
        members['calibration' if name.startswith('calibration') else 'final'].append(p)
        del model;gc.collect()
        if not fixture:torch.cuda.empty_cache()
        print(f'Saved-output audit: {name} passed',flush=True)
    for mode in members:
        a=np.stack(members[mode]);np.testing.assert_array_equal(saved[f'{mode}_members'],a)
        np.testing.assert_array_equal(saved[f'{mode}_mean'],a.mean(0,dtype=np.float64))
    hp=.9*saved['baseline_h']+.1*saved['calibration_mean']
    tp=.9*saved['baseline_test']+.1*saved['final_mean']
    np.testing.assert_array_equal(saved['blend_h'],hp);np.testing.assert_array_equal(saved['blend_test'],tp)
    expected=sample.assign(satisfaction=tp).to_csv(index=False,lineterminator='\n').encode()
    if (root/'submission.csv').read_bytes()!=expected:raise ValueError('Fixed submission CSV bytes differ')
    return dict(status='saved_output_audit_passed',contexts=len(tasks),verified_files=len(producer['artifact_sha256']),
                replay_max_absolute_error=max_error,producer_sha256=fingerprint(root/'producer.json'),
                independent_local_inference=False,sealed_evaluated=False)


def run(data,baseline,output,plan,checkpoint,pilot_root,*,test_only_cpu=False,fixture_baseline=None,fixture_tasks=None):
    import torch
    from tabicl import TabICLClassifier
    started=time.perf_counter();validate_plan(plan);resource.checked_checkpoint(checkpoint)
    if {n:md.version(n) for n in DEPENDENCIES}!=DEPENDENCIES:raise ValueError('TFM dependency pins differ')
    if not test_only_cpu and not torch.cuda.is_available():raise RuntimeError('CUDA required; no fallback')
    torch.set_num_threads(4);torch.manual_seed(42)
    if not test_only_cpu:
        torch.cuda.set_device(0);torch.cuda.manual_seed_all(42);torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data,output=Path(data).resolve(),Path(output).resolve()
    if data==output or data in output.parents or output in data.parents:raise ValueError('Data/output overlap')
    if output.exists() and any(output.iterdir()):raise ValueError('Existing/partial80 output; no resume')
    train,test,sample,y,hashes=load_data(data)
    if hashes!=plan['input_sha256']:raise ValueError('Input hashes differ')
    if (test_only_cpu and len(train)>1000) or (not test_only_cpu and (fixture_baseline is not None or fixture_tasks is not None)):
        raise ValueError('CPU fixture boundary exceeded')
    split=resource.base.layout(y)
    if {k:resource.base.array_hash(v) for k,v in split.items()}!=plan['split_sha256']:raise ValueError('Split hashes differ')
    deadline=started+10800
    pilot_audit=audit_pilot(pilot_root,data,plan,checkpoint,deadline,test_only_cpu)
    if not test_only_cpu:torch.cuda.empty_cache()
    h=split['historical_h']
    bh,bt=resource.base.baseline(baseline,sample,h) if fixture_baseline is None else fixture_baseline
    tasks=[f'{mode}_{i}' for mode in ('calibration','final') for i in range(5)] if fixture_tasks is None else list(fixture_tasks)
    ensure_manifest(output,dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),plan=plan,tasks=tasks,
        torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,dependencies=DEPENDENCIES,note=NOTE))
    write_json(output/'pilot_audit.json',pilot_audit);write_npz(output/'split.npz',**split)
    predictions={}
    try:
        for name in tasks:
            if time.perf_counter()>=deadline:raise TimeoutError('Stage80 context budget exceeded')
            indices=context_indices(split[name],y,test_only_cpu)
            if name.startswith('calibration') and any(np.intersect1d(indices,split[k]).size for k in ('historical_h','sealed')):
                raise ValueError('H/sealed entered calibration context')
            query=train.iloc[h] if name.startswith('calibration') else test
            state=resource.fit_state(train.iloc[indices]);xf=resource.transform(train.iloc[indices],state)
            xq=resource.transform(query,state);folder=output/name;folder.mkdir()
            write_json(folder/'preprocessing.json',state)
            write_npz(folder/'inputs.npz',scope_fit_indices=split[name],context_indices=indices,context_ids=train.id.iloc[indices].to_numpy(),
                      query_ids=query.id.to_numpy(),context_y=y.iloc[indices].to_numpy(),context_features=xf,replay_features=xq[:8192])
            model=TabICLClassifier(**resource.parameters(checkpoint,test_only_cpu))
            t=time.perf_counter();model.fit(xf,y.iloc[indices].to_numpy())
            if model.device_.type!=('cpu' if test_only_cpu else 'cuda') or model.model_kv_cache_ is None:raise RuntimeError('TFM device/cache fallback')
            p=predict_chunks(model,xq,deadline)
            model.save(folder/'context.pkl',save_model_weights=False,save_training_data=True,save_kv_cache=True)
            write_npz(folder/'predictions.npz',prediction=p)
            write_json(folder/'complete.json',dict(context_rows=len(indices),query_rows=len(query),parameters=resource.parameters(checkpoint,test_only_cpu),
                seconds=time.perf_counter()-t,artifact_sha256={p.name:fingerprint(p) for p in folder.iterdir()}))
            predictions[name]=p
            del model,xf,xq;gc.collect()
            if not test_only_cpu:torch.cuda.empty_cache()
            print(f'Context {name} complete; no AUC inspected',flush=True)
        arrays=dict(baseline_h=bh,baseline_test=bt,selection_indices=h,test_ids=sample.id.to_numpy())
        for mode in ('calibration','final'):
            members=np.stack([predictions[n] for n in tasks if n.startswith(mode)])
            arrays[f'{mode}_members']=members;arrays[f'{mode}_mean']=members.mean(0,dtype=np.float64)
        arrays['blend_h']=.9*np.asarray(bh)+.1*arrays['calibration_mean']
        arrays['blend_test']=resource.base.probability(.9*np.asarray(bt)+.1*arrays['final_mean'],len(test))
        write_npz(output/'predictions.npz',**arrays)
        sample.assign(satisfaction=arrays['blend_test']).to_csv(output/'submission.csv',index=False,lineterminator='\n')
        write_json(output/'producer.json',dict(status='models_complete_unscored',tasks=tasks,
            artifact_sha256={p.relative_to(output).as_posix():fingerprint(p) for p in sorted(output.rglob('*')) if p.is_file()}))
        audit=audit_output(output,data,plan,checkpoint,deadline,test_only_cpu)
        write_json(output/'saved_output_audit.json',audit)
        scores={name:float(roc_auc_score(y.iloc[h],arrays[key])) for name,key in
                [('baseline59','baseline_h'),('tabicl_mean','calibration_mean'),('fixed10pct','blend_h')]}
        summary=dict(status='complete_with_saved_artifact_audit',context_fits=len(tasks),internal_estimators=len(tasks)*(1 if test_only_cpu else 2),
            historical_h_auc=scores,independent_validation=False,sealed_evaluated=False,final_pair_changed=False,
            submission=dict(file='submission.csv',sha256=fingerprint(output/'submission.csv'),rows=len(test)),saved_output_audit=audit,
            peak_allocated_bytes=None if test_only_cpu else torch.cuda.max_memory_allocated(),pipeline_seconds=time.perf_counter()-started,note=NOTE,
            artifact_sha256={p.relative_to(output).as_posix():fingerprint(p) for p in sorted(output.rglob('*')) if p.is_file()})
        write_json(output/'summary.json',summary)
        return summary
    except Exception as exc:
        write_json(output/'failure.json',dict(status='failed',error_type=type(exc).__name__,message=str(exc)))
        raise
