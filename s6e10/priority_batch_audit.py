"""Read-only saved-output audit, separate from the training producer.

No fitting, recipe selection or sealed scoring. CPU serialization replay uses
the prospectively declared rows and tolerance. Every file is checked first.
"""
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import priority_realmlp as nn
from . import soft_label_trees as trees
from .artifacts import write_json
from .audit import fingerprint
from .data import load_data

MODULES = tuple(dict.fromkeys((*nn.MODULES, *trees.MODULES, 'priority_batch_audit.py')))
DEPENDENCIES = dict(nn.DEPENDENCIES, **trees.DEPENDENCIES)


def source_fingerprint():
    h=hashlib.sha256()
    for name in MODULES:
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n','\n').encode())
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def exact(a, b):
    np.testing.assert_array_equal(a, b)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)


def auxiliary_float32_arithmetic(saved, actual, expected64, terms, averaged=False):
    """Bound float32 arithmetic from operation counts, not observed differences.

    Batched BLAS dot products need not be bit-identical to subset dot products.
    Expected ratings use a float64 reference and gamma_n with eps32 (twice unit
    roundoff); three-fold averaging adds six conservative rounding operations.
    The log sum uses gamma_16 plus4eps for float32 log evaluation. All actual
    probabilities remain exact. Model replay still uses1e-5/rtol0 separately.
    """
    exact(saved[:, :16], actual)
    eps=np.finfo(np.float32).eps
    steps=np.asarray(terms)+(6 if averaged else 0)
    gamma=steps*eps/(1-steps*eps)
    if not np.all(np.abs(saved[:,16:29].astype(np.float64)-expected64)<=gamma*np.abs(expected64)):
        raise ValueError('Auxiliary expected-feature arithmetic exceeds float32 operation bound')
    clipped=np.clip(actual,np.float32(1e-6),np.float32(1)).astype(np.float64)
    log64=np.log(clipped).sum(axis=1,dtype=np.float64)
    log_bound=(16*eps/(1-16*eps)+4*eps)*np.abs(log64)
    if not np.all(np.abs(saved[:,29].astype(np.float64)-log64)<=log_bound):
        raise ValueError('Auxiliary log-feature arithmetic exceeds float32 operation bound')


def pseudo_float64_arithmetic(teachers, saved):
    """Check the formula across CPU math libraries, without changing saved labels.

    Log/log1p/subtraction/three-term mean have a conservative gamma_16 bound;
    sigmoid is1/4-Lipschitz and its exp/add/reciprocal use gamma_8. The factor2
    covers rounding in both evaluations. Training-label hashes below still use
    the original saved soft-target bytes, and model replay remains1e-5/rtol0.
    """
    expected=trees.pseudo_targets(list(teachers))
    a=np.clip(np.asarray(teachers),trees.RECIPE['pseudo_clip'],1-trees.RECIPE['pseudo_clip'])
    scale=np.mean(np.abs(np.log(a))+np.abs(np.log1p(-a)),axis=0,dtype=np.float64)
    eps=np.finfo(np.float64).eps
    bound=.5*(16*eps/(1-16*eps))*scale+2*(8*eps/(1-8*eps))
    trees.base.probability(saved,len(expected))
    if not np.all(np.abs(np.asarray(saved)-expected)<=bound):
        raise ValueError('Soft-target arithmetic exceeds float64 operation bound')


def verify_files(root, summary):
    declared = summary['artifact_sha256']
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual != set(declared) | {'summary.json'} or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Artifact file set differs')
    for name, pin in declared.items():
        path = (root/name).resolve()
        if root not in path.parents or fingerprint(path) != pin:
            raise ValueError(f'Artifact hash mismatch: {name}')
    if 'failure.json' in actual or summary['status'] != 'complete':
        raise ValueError('Incomplete/failed output')
    return len(declared)


def member_files(folder, meta):
    if {p.name for p in folder.iterdir()} != set(meta['artifact_sha256']) | {'complete.json'}:
        raise ValueError('Member file set differs')
    for name, pin in meta['artifact_sha256'].items():
        if fingerprint(folder/name) != pin:
            raise ValueError('Member hash differs')


def audit_nn_scope(folder, fit, query, labels, fixture):
    import xgboost as xgb
    state = nn.base.fit_preprocessor(fit)
    if read(folder/'preprocessing.json') != state:
        raise ValueError('Raw fitting vocabulary differs')
    extra = nn.fit_extra_state(fit)
    ef, eq = nn.transform_extra(fit, extra), nn.transform_extra(query, extra)
    tf, tq, te = nn.crossfit_te(fit, labels, query)
    if read(folder/'extra_preprocessing.json') != dict(extra=extra, target_encoding=te):
        raise ValueError('Fit-only extra/TE state differs')
    with np.load(folder/'te_features.npz', allow_pickle=False) as a:
        exact(a['fit'], tf); exact(a['query'], tq)
    with np.load(folder/'auxiliary_features.npz', allow_pickle=False) as a:
        af, aq = a['fit'].copy(), a['query'].copy()
    if af.shape != (len(fit), 30) or aq.shape != (len(query), 30):
        raise ValueError('Auxiliary feature shape differs')
    folds = nn.aux.aux_folds(len(fit))
    with np.load(folder/'aux_folds.npz', allow_pickle=False) as a:
        for k, (_, held) in enumerate(folds): exact(a[f'held{k}'], held)
    pa = [np.empty((min(4096,len(va)),16),np.float32) for _,va in folds]
    pe = [np.empty((len(p),13),np.float64) for p in pa]
    qa, qe = np.zeros((min(4096,len(query)),16),np.float32), np.zeros((min(4096,len(query)),13),np.float64)
    terms=np.zeros(13,np.int64)
    max_aux = 0.
    for j,target in enumerate(nn.aux.TARGETS):
        for k,(tr,va) in enumerate(folds):
            member = folder/f'aux_{j:02d}_{k}'
            meta = read(member/'complete.json')
            member_files(member,meta)
            state_aux = nn.aux.fit_aux_preprocessor(fit.iloc[tr],target)
            if read(member/'preprocessing.json') != state_aux:
                raise ValueError('Donor-only auxiliary state differs')
            held = fit.iloc[va[:4096]]
            rows = pd.concat([held, query.iloc[:4096]], ignore_index=True)
            x = nn.aux.transform_aux(rows,state_aux)
            with np.load(member/'replay.npz',allow_pickle=False) as a:
                exact(a['indices'], np.r_[np.arange(len(held)),len(va)+np.arange(min(4096,len(query)))])
                saved, producer_replay = a['prediction'].copy(),a['replay'].copy()
            close(saved,producer_replay)
            model=xgb.Booster(); model.load_model(member/'model.ubj')
            model.set_param({'device':'cpu','nthread':4})
            if model.num_boosted_rounds() != (3 if fixture else 200) or meta['rounds'] != (3 if fixture else 200):
                raise ValueError('Auxiliary rounds differ')
            p = nn.aux.predict_aux(model,x,len(state_aux['target_vocabulary']))
            close(saved,p)
            max_aux=max(max_aux,float(np.max(abs(saved-p))))
            # Actual probabilities use direct indexing; rating expectations use
            # float64 reference arithmetic to avoid batch-shape BLAS differences.
            actual,_,_=nn.aux.observed_features(rows,state_aux,saved)
            pa[k][:,j],qa[:,j]=actual[:len(held)],qa[:,j]+actual[len(held):]/3
            if j<13:
                terms[j]=max(terms[j],len(state_aux['target_vocabulary']))
                expected64=saved.astype(np.float64) @ np.asarray(state_aux['target_vocabulary'],np.float64)
                pe[k][:,j],qe[:,j]=expected64[:len(held)],qe[:,j]+expected64[len(held):]/3
            del model
    for k,(_,va) in enumerate(folds): auxiliary_float32_arithmetic(af[va[:4096]],pa[k],pe[k],terms)
    auxiliary_float32_arithmetic(aq[:4096],qa,qe,terms,averaged=True)
    raw,cats=nn.base.transform(query.iloc[:8192],state)
    predictions,max_nn={},0.
    for variant in nn.VARIANTS:
        member=folder/variant
        meta=read(member/'complete.json');member_files(member,meta)
        recipe=nn.nn_recipe(variant,fixture)
        if meta['recipe'] != recipe or meta['epochs']!=recipe['n_epochs'] or meta['internal_networks']!=recipe['n_ens']:
            raise ValueError('NN recipe/epochs differ')
        x=raw.copy()
        if variant=='public3_fe':
            x=pd.concat([x,eq.iloc[:8192].reset_index(drop=True)],axis=1)
            for j in range(4):x[f'fe_te{j}']=tq[:8192,j]
        elif variant=='short6_aux':
            for j,col in enumerate(nn.aux.AUX_COLUMNS):x[col]=aq[:8192,j]
        if list(x)!=meta['input_columns'] or meta['query_rows']!=len(query) or meta['fit_rows']!=len(fit):
            raise ValueError('NN input identity differs')
        with np.load(member/'predictions.npz',allow_pickle=False) as a:
            p=nn.base.probability(a['prediction'].copy(),len(query))
            close(p[:8192],a['replay'])
        replay=nn.aux.saved_nn_prediction(member/'model.pkl',x)
        close(p[:8192],replay)
        max_nn=max(max_nn,float(np.max(abs(p[:8192]-replay))))
        predictions[variant]=p
    del ef,eq,tf,tq,te,af,aq
    gc.collect()
    return predictions,dict(auxiliary_models=48,neural_models=3,aux_cpu_max_error=max_aux,nn_cpu_max_error=max_nn,
        feature_arithmetic='actual probabilities exact; float64 expectation/log references bounded by float32 gamma_n from operation counts')


def audit_tree_scope(folder,fit,query,test,labels,fixture):
    import xgboost as xgb
    import catboost as cb
    import lightgbm as lgb
    xf,xq,xt,state=trees.feature_matrices(fit,query,test,labels)
    if read(folder/'preprocessing.json')!=state:raise ValueError('Tree preprocessor differs')
    with np.load(folder/'features.npz',allow_pickle=False) as a:
        exact(a['fit'],xf);exact(a['query'],xq);exact(a['test'],xt)
    with np.load(folder/'pseudo_labels.npz',allow_pickle=False) as a:
        teachers,pseudo=a['teacher_test'].copy(),a['soft_targets'].copy()
        exact(a['test_ids'],test.id)
    pseudo_float64_arithmetic(teachers,pseudo)
    predictions,max_error={},0.
    for name in trees.MODELS:
        member=folder/name;meta=read(member/'complete.json');member_files(member,meta)
        family=meta['family']
        if meta['rounds']!=(3 if fixture else trees.RECIPE[f'{family}_rounds']):raise ValueError('Tree rounds differ')
        student=name.startswith('student')
        expected_labels=np.r_[labels,pseudo] if student else labels
        weights=np.r_[np.ones(len(fit)),np.full(len(test),.5)] if student else None
        if meta['labels_sha256']!=nn.base.array_hash(expected_labels) or meta['weights_sha256']!=(None if weights is None else nn.base.array_hash(weights)):
            raise ValueError('Student true/pseudo labels or weights differ')
        teacher=name.startswith('teacher')
        expected_query=np.concatenate([xt,xq]) if teacher else xq
        if meta['fit_rows']!=len(expected_labels) or meta['query_rows']!=len(expected_query):raise ValueError('Tree rows differ')
        if family=='xgb':
            model=xgb.Booster();model.load_model(member/'model.ubj');model.set_param({'device':'cpu','nthread':4})
        elif family=='cat':
            model=cb.CatBoost();model.load_model(str(member/'model.cbm'))
        else:model=lgb.Booster(model_file=str(member/'model.txt'))
        with np.load(member/'predictions.npz',allow_pickle=False) as a:
            p=nn.base.probability(a['prediction'].copy(),len(expected_query));close(p[:8192],a['replay'])
        replay=trees.predict(model,family,expected_query[:8192],state['categorical_indices'])
        close(p[:8192],replay);max_error=max(max_error,float(np.max(abs(p[:8192]-replay))))
        if teacher:
            exact(p[:len(test)],teachers[trees.MODELS.index(name)])
            p=p[len(test):]
        predictions[name]=p
        del model
    gc.collect()
    return predictions,dict(tree_models=6,cpu_max_error=max_error)


def audit(root,data,plan,stage,*,test_only_fixture=False):
    started=time.perf_counter()
    module=nn if stage==76 else trees if stage==77 else None
    if module is None:raise ValueError('Only frozen76/77 audits supported')
    module.validate_plan(plan)
    root=Path(root).resolve(); summary=read(root/'summary.json')
    count=verify_files(root,summary)
    manifest=read(root/'manifest.json')
    if manifest['plan']!=plan or manifest['experiment']!=module.EXPERIMENT+('_cpu_fixture' if test_only_fixture else ''):
        raise ValueError('Producer plan/experiment differs')
    train,test,sample,y,hashes=load_data(data)
    if hashes!=plan['input_sha256'] or (test_only_fixture and len(train)>1000):raise ValueError('Audit input/fixture differs')
    if not test_only_fixture:
        package=root.parent/f's6e10_{stage}'
        for name in module.MODULES:
            saved_source=(package/name).read_text(encoding='utf-8').replace('\r\n','\n')
            own_source=Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n','\n')
            if saved_source!=own_source:raise ValueError('Saved producer source differs')
    split=nn.base.layout(y)
    if {k:nn.base.array_hash(v) for k,v in split.items()}!=plan['split_sha256']:raise ValueError('Audit split differs')
    with np.load(root/'split.npz',allow_pickle=False) as a:
        for k,v in split.items():exact(a[k],v)
    tasks=manifest['tasks']
    expected=[f'{mode}_{i}' for mode in ('calibration','final') for i in range(5)]
    if (not test_only_fixture and tasks!=expected) or len(set(tasks))!=len(tasks) or any(t not in expected for t in tasks):
        raise ValueError('Incomplete/unknown fitting scopes')
    with np.load(root/'predictions.npz',allow_pickle=False) as a:saved={k:a[k].copy() for k in a.files}
    h=split['historical_h'];exact(saved['selection_indices'],h);exact(saved['test_ids'],sample.id)
    if not test_only_fixture:
        raw=sample.assign(satisfaction=saved['baseline_test']).to_csv(index=False,lineterminator='\n').encode()
        if hashlib.sha256(raw).hexdigest()!=nn.base.BASELINE_CSV_SHA:raise ValueError('Exact59 CSV control differs')
    for mode in ('h','test'):
        if manifest[f'baseline_{mode}_sha256']!=nn.base.array_hash(saved[f'baseline_{mode}']):raise ValueError('Control array hash differs')
    results={};members={v:{} for v in (nn.VARIANTS if stage==76 else trees.MODELS)}
    for name in tasks:
        folder=root/name;indices=split[name];fit=train.iloc[indices]
        query=train.iloc[h] if name.startswith('calibration') else test
        with np.load(folder/'rows.npz',allow_pickle=False) as a:
            exact(a['fit_indices'],indices);exact(a['fit_ids'],fit.id);exact(a['query_ids'],query.id)
            if stage==77:exact(a['fit_y'],y.iloc[indices]);exact(a['test_ids'],test.id)
        labels=y.iloc[indices].to_numpy(np.float64) if stage==77 else y.iloc[indices]
        if stage==76 and read(folder/'identity.json')!=dict(fit_y_sha256=nn.base.array_hash(labels),
                fit_ids_sha256=nn.base.array_hash(fit.id),query_ids_sha256=nn.base.array_hash(query.id)):
            raise ValueError('NN fit-label/query identity differs')
        p,report=(audit_nn_scope(folder,fit,query,labels,test_only_fixture) if stage==76 else
                  audit_tree_scope(folder,fit,query,test,labels,test_only_fixture))
        for model,value in p.items():members[model][name]=value
        results[name]=report
        print(f'AUDIT {stage} {name}: all saved model replays/identities passed',flush=True)
    means={}
    for model in members:
        means[model]={}
        for mode in ('calibration','final'):
            a=np.stack([members[model][n] for n in tasks if n.startswith(mode)])
            exact(saved[f'{model}_{mode}_members'],a)
            means[model][mode]=a.mean(0,dtype=np.float64);exact(saved[f'{model}_{mode}'],means[model][mode])
    aggregate='equal_three' if stage==76 else 'equal_students'
    components=nn.VARIANTS if stage==76 else ('student_xgb','student_cat')
    means[aggregate]={mode:np.stack([means[v][mode] for v in components]).mean(0,dtype=np.float64) for mode in ('calibration','final')}
    for candidate in module.CANDIDATES:
        hp=.9*saved['baseline_h']+.1*means[candidate]['calibration']
        tp=.9*saved['baseline_test']+.1*means[candidate]['final']
        exact(saved[f'{candidate}_blend_h'],hp);exact(saved[f'{candidate}_blend_test'],tp)
        sub=summary['submissions'][candidate];path=root/sub['file']
        expected=sample.assign(satisfaction=tp).to_csv(index=False,lineterminator='\n').encode()
        if path.read_bytes()!=expected or fingerprint(path)!=sub['sha256'] or sub['rows']!=len(test):raise ValueError('Fixed CSV arithmetic/bytes differ')
    for model in means:
        single='single_or_mean' if stage==76 else 'single'
        score=summary['historical_h_auc'][model]
        if score[single]!=float(roc_auc_score(y.iloc[h],means[model]['calibration'])) or score['fixed10pct']!=float(roc_auc_score(y.iloc[h],.9*saved['baseline_h']+.1*means[model]['calibration'])):
            raise ValueError('Historical H report arithmetic differs')
    if summary['sealed_evaluated'] or summary['final_pair_changed'] or summary['independent_validation']:
        raise ValueError('Audit scope claim differs')
    expected_counts={'neural_fits':3*len(tasks),'auxiliary_fits':48*len(tasks)} if stage==76 else {'model_fits':6*len(tasks)}
    if any(summary[k]!=v for k,v in expected_counts.items()):raise ValueError('Completion counts differ')
    return dict(status='audit_passed',stage=stage,producer_summary_sha256=fingerprint(root/'summary.json'),
        verified_artifact_files=count,scopes=results,counts=expected_counts,submissions=summary['submissions'],
        historical_h_auc=summary['historical_h_auc'],baseline59_h_auc=summary['baseline59_h_auc'],
        independent_saved_model_cpu_replay=True,independent_local_inference=False,
        replay_scope='same prospectively declared bounded rows;atol1e-5/rtol0; separate CPU notebook, no model fitting',
        sealed_evaluated=False,final_pair_changed=False,audit_seconds=time.perf_counter()-started)
