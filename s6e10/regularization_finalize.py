"""Global inner lock for regularization and GPU Cat, then fixed final fold averaging."""
import gc
import hashlib
import math
import time
from dataclasses import replace
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import TARGET, fingerprint
from .cat_cross_comparison import checked_prediction, read, save_prediction
from .cat_cross_features import VIEWS, cross_features
from .catboost_comparison import cat_predict
from .distance_frequency import build_frequency_pair
from .data import load_data
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .paired_lgb import valid_prediction
from .regularization_comparison import VARIANTS, SEEDS, REPRESENTATION, fit_lgb, regularization_parameters
from .regularization_blend import derive_blend_lock, source_fingerprint as base_source
from .capacity127_comparison import check_arrays
from .split import make_splits
from .stack_comparison import compute_preflight, fit_cat, stack_cat_parameters

EXPERIMENT='regularization_shared_gpu_cat_finalize_v1'
MODELS=tuple(('lgb',f'{v}_seed{s}',s) for v in VARIANTS for s in SEEDS)+tuple(('cat',v,42) for v in VIEWS)
NOTE=('New global development inner split locks all candidate rounds, control LGB '
      'Cat view/weight, and regularization adoption using the frozen stage46 rule. '
      'CPU LGB63 equal seeds42/2026/3407; Cat GPU border128/Borders or an explicitly '
      'separate CPU test identity. Five fixed final folds use all competition rows '
      'including sealed rows for fitting only. No held-fold or sealed scoring, '
      'outer-selected parameters, leaderboard refinement, original/external rows '
      'or imported fitting caches. Submit only a complete checked five-fold mean. '
      'This whole global procedure differs from stage31/40 and the fold-local46 '
      'evaluation; historical development remains exploratory. Public gain unverified.')


def source_fingerprint():
    return hashlib.sha256((base_source()+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def features(family,key,train,test,y,fit,valid,seed,final=False):
    args=(train.iloc[fit],train.iloc[:0] if final else train.iloc[valid],test if final else test.iloc[:0],y.iloc[fit],seed)
    if family=='lgb':return build_frequency_pair(*args)[REPRESENTATION]
    return cross_features(*args,key)


def inner_identity(output,family,key,seed,config):
    return dict(manifest_sha256=fingerprint(output/'manifest.json'),family=family,candidate=key,
        model_seed=seed,te_seed=seed+config.n_splits,phase='global_inner',validation_scoring=True)


def selection_lock(output,inner,labels,config,protocol):
    lock=derive_blend_lock(output,config.n_splits,inner,inner,labels,protocol)
    lock.update(selection_scope='single development inner split; frozen stage46 rule',
        inner_cache_sha256={f'{f}_{k}':fingerprint(output/f'inner_{f}_{k}.json') for f,k,_ in MODELS},
        rounds={f'{f}_{k}':inner[f,k][1]['rounds'] for f,k,_ in MODELS},
        seeds=list(SEEDS),seed_weights=[1/3]*3,seed_selection=False)
    return lock


def final_models(lock):
    result=[]
    if lock['cat_weight']<1:
        result.extend(('lgb',f'{lock["selected_variant"]}_seed{s}',s) for s in SEEDS)
    if lock['cat_weight']>0:result.append(('cat',lock['view'],42))
    return tuple(result)


def final_identity(output,fold,family,key,seed,lock):
    return dict(manifest_sha256=fingerprint(output/'manifest.json'),selection_sha256=fingerprint(output/'selection.json'),
        fold=fold,family=family,candidate=key,model_seed=seed,te_seed=seed+fold,
        rounds=lock['rounds'][f'{family}_{key}'],phase='final_test',validation_scoring=False)


def checked_final(output,stem,expected,fit,held,test_ids):
    meta,binary=output/(stem+'.json'),output/(stem+'.npz')
    if not meta.exists() and not binary.exists():return None
    if not meta.is_file() or not binary.is_file():raise ValueError('Incomplete final pair; no implicit refit')
    m=read(meta)
    if (any(m.get(k)!=v for k,v in expected.items()) or m.get('prediction_sha256')!=fingerprint(binary)
            or type(m.get('seconds')) not in (float,int) or not math.isfinite(m['seconds']) or m['seconds']<0):
        raise ValueError('Final cache identity differs')
    with np.load(binary,allow_pickle=False) as a:
        if (set(a.files)!={'pred','fit_indices','held_indices','test_ids'} or not np.array_equal(a['fit_indices'],fit)
                or not np.array_equal(a['held_indices'],held) or not np.array_equal(a['test_ids'],test_ids)):
            raise ValueError('Final cache partition/test IDs differ')
        p=a['pred'].copy()
    valid_prediction(p,len(test_ids))
    if p.dtype!=np.float64:raise ValueError('Final prediction dtype differs')
    return p,m


def aggregate(output,cached,splits,ids,lock,inner):
    fold_predictions=np.full((len(splits),len(ids)),np.nan)
    folds=[]
    models=final_models(lock)
    for fold in range(len(splits)):
        if any(cached[fold,f,k] is None for f,k,_ in models):continue
        p=np.zeros(len(ids))
        if lock['cat_weight']<1:
            p+=(1-lock['cat_weight'])*np.column_stack([cached[fold,'lgb',f'{lock["selected_variant"]}_seed{s}'][0] for s in SEEDS]).mean(axis=1)
        if lock['cat_weight']>0:p+=lock['cat_weight']*cached[fold,'cat',lock['view']][0]
        valid_prediction(p,len(ids));fold_predictions[fold]=p
        folds.append(dict(fold=fold,model_seconds={f'{f}_{k}':cached[fold,f,k][1]['seconds'] for f,k,_ in models}))
    complete=len(folds)==len(splits)
    mean=fold_predictions.mean(axis=0) if complete else np.full(len(ids),np.nan)
    summary=dict(status='complete' if complete else 'partial',manifest_sha256=fingerprint(output/'manifest.json'),
        selection_sha256=fingerprint(output/'selection.json'),completed_folds=len(folds),folds=folds,
        selected_variant=lock['selected_variant'],cat_view=lock['view'],cat_weight=lock['cat_weight'],
        seeds=list(SEEDS),seed_weights=[1/3]*3,rounds=lock['rounds'],
        inner_model_seconds=sum(v[1]['seconds'] for v in inner.values()),
        final_model_seconds=sum(sum(f['model_seconds'].values()) for f in folds),
        submission_rows=len(ids) if complete else None,submission_written=complete,
        sealed_evaluated=False,final_oof_auc=None,public_lb=None,note=NOTE)
    return dict(test_ids=ids,fold_predictions=fold_predictions,predictions=mean),summary


def run_regularization_finalize(data,output,submission,config=None,protocol=None,cat_device='GPU',folds=None,expected_hashes=None):
    started=time.perf_counter()
    config,protocol=config or BaselineConfig(),protocol or SelectionProtocol()
    if config.seed!=42:raise ValueError('Frozen seed42 required')
    chosen=list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen))!=len(chosen) or any(type(f) is not int or not 0<=f<config.n_splits for f in chosen):
        raise ValueError('Select distinct valid folds')
    data,output,submission=(Path(p).resolve() for p in (data,output,submission))
    if (output==data or output in data.parents or data in output.parents or submission==data
            or data in submission.parents or submission in data.parents or submission.suffix!='.csv'
            or submission==output or submission in output.parents
            or output in submission.parents and submission.name!='submission.csv'):
        raise ValueError('Output/submission must be separate from Input and cache files')
    train,test,sample,y,hashes=load_data(data)
    if expected_hashes is not None and hashes!=expected_hashes:raise ValueError('Competition hashes differ')
    dev,sealed=sealed_split(y,protocol)
    inner_fit,inner_valid=inner_split(dev,y,config.n_splits,protocol)
    splits,fold_id=make_splits(y,config.n_splits,config.seed)
    compute=compute_preflight(config,cat_device)
    manifest=dict(schema_version=1,experiment=EXPERIMENT,input_sha256=hashes,source_sha256=source_fingerprint(),
        config=config.to_dict(),protocol={k:v for k,v in protocol.to_dict().items() if k not in ('candidates','tie_break')},
        versions=dict(runtime_versions(),catboost=cb.__version__),compute=compute,
        variants=list(VARIANTS),lgb_seeds=list(SEEDS),lgb_seed_weights=[1/3]*3,lgb_representation=REPRESENTATION,
        lgb_parameters={v:{str(s):regularization_parameters(replace(config,seed=s),v) for s in SEEDS} for v in VARIANTS},
        cat_views=list(VIEWS),cat_parameters=stack_cat_parameters(config,cat_device),
        split_sha256=hashlib.sha256(train.id.to_numpy().tobytes()+dev.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        selection_scope='single development inner; whole regularization/Cat batch',final_validation_scoring=False,
        sealed_evaluated=False,fitting_cache_imported=False,note=NOTE)
    ensure_manifest(output,manifest)
    allowed={'manifest.json','split.npz','selection.json','predictions.npz','final_summary.json'}
    if submission==output/'submission.csv':allowed.add('submission.csv')
    allowed.update(f'inner_{f}_{k}{suffix}' for f,k,_ in MODELS for suffix in ('.json','.npz'))
    allowed.update(f'final_{fold}_{f}_{k}{suffix}' for fold in range(config.n_splits) for f,k,_ in MODELS for suffix in ('.json','.npz'))
    if any(p.name not in allowed or not p.is_file() or p.is_symlink() for p in output.iterdir()):
        raise ValueError('Unexpected/interrupted run files')
    arrays=dict(train_ids=train.id.to_numpy(),test_ids=test.id.to_numpy(),development=dev,sealed=sealed,final_fold_id=fold_id)
    if (output/'split.npz').exists():check_arrays(output/'split.npz',arrays)
    else:
        if any(p.name!='manifest.json' for p in output.iterdir()):raise ValueError('Existing run split missing')
        write_npz(output/'split.npz',**arrays)
    inner={}
    for f,k,s in MODELS:
        state=checked_prediction(output,f'inner_{f}_{k}',inner_identity(output,f,k,s,config),inner_fit,inner_valid)
        if state is not None:
            p,m=state
            if (type(m.get('rounds')) is not int or type(m.get('evaluated_rounds')) is not int
                    or not 1<=m['rounds']<=m['evaluated_rounds']<config.max_rounds
                    or m.get('auc')!=float(roc_auc_score(y.iloc[inner_valid],p))):
                raise ValueError('Inner score/round cap differs')
        inner[f,k]=state
    selection_path=output/'selection.json'
    final_present=any(output.glob('final_*.npz')) or any(output.glob('final_*_*.json')) or (output/'final_summary.json').exists() or (output/'predictions.npz').exists() or submission.exists()
    lock=None
    if selection_path.exists():
        if any(v is None for v in inner.values()):raise ValueError('Locked inner cache missing; no refitting')
        lock=selection_lock(output,inner,y.iloc[inner_valid],config,protocol)
        if read(selection_path)!=lock:raise ValueError('Global selection differs from frozen rule')
    elif final_present:raise ValueError('Final checkpoint/submission without selection')
    cached={}
    if lock is not None:
        active=final_models(lock)
        for fold,(fit,held) in enumerate(splits):
            for f,k,s in MODELS:
                stem=f'final_{fold}_{f}_{k}'
                if (f,k,s) not in active:
                    if any((output/(stem+suffix)).exists() for suffix in ('.json','.npz')):raise ValueError('Final cache for unselected/zero-weight model')
                    continue
                cached[fold,f,k]=checked_final(output,stem,final_identity(output,fold,f,k,s,lock),fit,held,test.id.to_numpy())
        if (output/'final_summary.json').exists():
            old=read(output/'final_summary.json')
            numbered=[m['fold'] for m in old.get('folds',[])]
            if (len(numbered)!=len(set(numbered)) or old.get('completed_folds')!=len(numbered)
                    or any(type(f) is not int or not 0<=f<config.n_splits for f in numbered)
                    or any(cached[f,fam,key] is None for f in numbered for fam,key,_ in active)):
                raise ValueError('Published final cache missing; no refitting')
            previous={key:(value if key[0] in numbered else None) for key,value in cached.items()}
            old_arrays,old_summary=aggregate(output,previous,splits,test.id.to_numpy(),lock,inner)
            sha=old.pop('submission_sha256',None);elapsed=old.pop('current_invocation_seconds',None)
            if old!=old_summary or type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<0:
                raise ValueError('Final summary differs')
            if not (output/'predictions.npz').is_file():raise ValueError('Published final arrays missing')
            try:check_arrays(output/'predictions.npz',old_arrays)
            except ValueError:
                latest,_=aggregate(output,cached,splits,test.id.to_numpy(),lock,inner)
                check_arrays(output/'predictions.npz',latest)
            if old_summary['status']=='complete':
                if not submission.is_file() or fingerprint(submission)!=sha:raise ValueError('Published submission missing/hash differs')
                frame=pd.read_csv(submission,float_precision='round_trip')
                if list(frame)!=['id',TARGET] or not np.array_equal(frame.id,test.id) or not np.array_equal(frame[TARGET],old_arrays['predictions']):
                    raise ValueError('Submission arithmetic/IDs differ')
            elif submission.exists():raise ValueError('Partial run must not have submission')
        elif (output/'predictions.npz').exists():
            expected,_=aggregate(output,cached,splits,test.id.to_numpy(),lock,inner)
            check_arrays(output/'predictions.npz',expected)
            if submission.exists():raise ValueError('Submission exists without published summary; inspect before recovery')
        elif submission.exists():raise ValueError('Orphan submission; no overwrite')
    for f,k,s in MODELS:
        if inner[f,k] is not None:continue
        tick=time.perf_counter();print(f'Global inner {f} {k}; {cat_device if f=="cat" else "CPU"}.',flush=True)
        xf,xv,_=features(f,k,train,test,y,inner_fit,inner_valid,s+config.n_splits)
        cfg=replace(config,seed=s)
        if f=='lgb':
            model=fit_lgb(xf,y.iloc[inner_fit],cfg,k.split('_')[0],xvalid=xv,yvalid=y.iloc[inner_valid])
            p=model.predict_proba(xv)[:,1];rounds=int(model.best_iteration_);evaluated=len(model.evals_result_['validation']['auc'])
        else:
            model=fit_cat(xf,y.iloc[inner_fit],cfg,cat_device,xvalid=xv,yvalid=y.iloc[inner_valid])
            p=cat_predict(model,xv);rounds=int(model.get_best_iteration())+1;evaluated=len(model.get_evals_result()['validation']['AUC'])
        if not 1<=rounds<=evaluated<config.max_rounds:raise ValueError('Global inner hit round cap; no final fits')
        meta=dict(inner_identity(output,f,k,s,config),rounds=rounds,evaluated_rounds=evaluated,
            auc=float(roc_auc_score(y.iloc[inner_valid],p)),seconds=time.perf_counter()-tick)
        save_prediction(output,f'inner_{f}_{k}',p,meta,inner_fit,inner_valid)
        inner[f,k]=p,meta
        del model,xf,xv;gc.collect()
    if lock is None:
        lock=selection_lock(output,inner,y.iloc[inner_valid],config,protocol);write_json(selection_path,lock)
        cached={(fold,f,k):None for fold in range(config.n_splits) for f,k,_ in final_models(lock)}
    print(f'Locked variant={lock["selected_variant"]}, Cat={lock["view"]}/{lock["cat_weight"]}; final fitting has no validation scoring.',flush=True)
    for fold in chosen:
        fit,held=splits[fold]
        for f,k,s in final_models(lock):
            if cached[fold,f,k] is not None:continue
            tick=time.perf_counter();rounds=lock['rounds'][f'{f}_{k}']
            print(f'Final fold{fold} {f} {k}: fixed{rounds}; {cat_device if f=="cat" else "CPU"}.',flush=True)
            xf,_,xt=features(f,k,train,test,y,fit,held,s+fold,final=True)
            cfg=replace(config,seed=s)
            if f=='lgb':
                model=fit_lgb(xf,y.iloc[fit],cfg,k.split('_')[0],rounds=rounds);p=model.predict_proba(xt)[:,1]
            else:
                model=fit_cat(xf,y.iloc[fit],cfg,cat_device,rounds=rounds);p=cat_predict(model,xt)
            valid_prediction(p,len(test))
            meta=dict(final_identity(output,fold,f,k,s,lock),seconds=time.perf_counter()-tick)
            binary=output/f'final_{fold}_{f}_{k}.npz'
            write_npz(binary,pred=p,fit_indices=fit,held_indices=held,test_ids=test.id.to_numpy())
            write_json(binary.with_suffix('.json'),dict(meta,prediction_sha256=fingerprint(binary)))
            cached[fold,f,k]=p,meta
            del model,xf,xt;gc.collect()
    result,summary=aggregate(output,cached,splits,test.id.to_numpy(),lock,inner)
    sha=None
    if summary['status']=='complete':
        sample[TARGET]=result['predictions'];valid_prediction(sample[TARGET].to_numpy(),len(test))
        if not np.array_equal(sample.id,test.id):raise ValueError('Submission IDs differ')
        if not submission.exists():
            submission.parent.mkdir(parents=True,exist_ok=True);temporary=submission.with_suffix('.csv.tmp')
            sample.to_csv(temporary,index=False);temporary.replace(submission)
        sha=fingerprint(submission)
    summary.update(submission_sha256=sha,current_invocation_seconds=time.perf_counter()-started)
    write_npz(output/'predictions.npz',**result);write_json(output/'final_summary.json',summary)
    print(f'Status={summary["status"]}; submission={sha}',flush=True)
    return summary
