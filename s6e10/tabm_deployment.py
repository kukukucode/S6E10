"""One globally locked TabM/core procedure for held development and final test averaging."""
import gc
import hashlib
import time
from dataclasses import asdict, replace
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import tabm_comparison as nn
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import TARGET, fingerprint
from .cat_cross_features import VIEWS, cross_features
from .catboost_comparison import cat_predict
from .data import load_data
from .distance_frequency import build_frequency_pair
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, sealed_split
from .regularization_comparison import SEEDS, REPRESENTATION, fit_lgb, regularization_parameters
from .split import make_splits
from .stack_comparison import compute_preflight, fit_cat, stack_cat_parameters
from .tabm_blend import WEIGHTS, derive_lock, source_fingerprint as blend_source

MODES = ('development', 'final_test')
TREES = tuple(('lgb', f'control_seed{s}', s) for s in SEEDS) + tuple(('cat', v, 42) for v in VIEWS)
NN_MODEL = ('tabm', 'tabm', 42)
ALL_MODELS = TREES + (NN_MODEL,)
COLUMNS = ('core_blend', 'selected')
NOTE = ('A single calibration-only inner split locks three equal-seed LGB63 controls, '
        'GPU Cat numeric/cross view and weight, TabM epochs and weight before fixed member fitting. '
        'The unchanged54 weight rules use inner labels only. Development mode holds out '
        'predeclared development outer fold0 from all calibration and member fits; these '
        'historically inspected rows are exploratory diagnostics, not an independent confirmation. '
        'Final mode tunes only development, then fits all competition training folds, including '
        'sealed rows for fitting only. Five identical-recipe members are averaged; partial runs '
        'never publish a CSV. No held-fold/sealed scoring in final mode, external rows, imported '
        'fitting caches, epoch multiplier, leaderboard tuning or GPU fallback. CPU is a separate '
        'small-fixture identity. Saved GPU weights are checked on CPU without claiming cross-precision '
        'prediction replay. Public gain is unverified until an actual submission.')


def source_fingerprint():
    return hashlib.sha256((blend_source() + Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def check_arrays(path, expected):
    with np.load(path,allow_pickle=False) as stored:
        if set(stored.files)!=set(expected) or any(stored[k].dtype!=v.dtype or not np.array_equal(
                stored[k],v,equal_nan=np.issubdtype(v.dtype,np.floating)) for k,v in expected.items()):
            raise ValueError('Deployment arrays differ')


def validate_config(config, nconfig, mode):
    if (mode not in MODES or config.seed != 42 or config.n_splits != nconfig.n_splits or config.threads != nconfig.threads
            or any(type(v) is not int for v in config.to_dict().values()) or config.log_period<0
            or not 1<=config.early_stopping<config.max_rounds):
        raise ValueError('Deployment config/mode differs')
    if not nconfig.test_only_cpu and config.to_dict() != BaselineConfig().to_dict():
        raise ValueError('Production tree recipe is frozen')


def layout(train, test, y, config, protocol, mode):
    """Indices always refer to original train rows; fixed prediction rows have sentinel labels."""
    dev, sealed = sealed_split(y, protocol)
    if mode == 'development':
        outer, _ = make_splits(y.iloc[dev].reset_index(drop=True), config.n_splits, protocol.outer_seed)
        calibration, evaluation = dev[outer[0][0]], dev[outer[0][1]]
        pool = calibration
        predict = train.iloc[evaluation].drop(columns=TARGET).reset_index(drop=True)
    else:
        calibration, evaluation = dev, np.empty(0, dtype=np.int64)
        pool = np.arange(len(train), dtype=np.int64)
        predict = test.copy()
    local, fold_id = make_splits(y.iloc[pool].reset_index(drop=True), config.n_splits, config.seed)
    splits = [(pool[f], pool[h]) for f, h in local]
    fit, valid = inner_split(calibration, y, config.n_splits, protocol)
    frames = pd.concat([train.drop(columns=TARGET), predict], ignore_index=True)
    labels = pd.concat([y.reset_index(drop=True), pd.Series(np.full(len(predict), -1, dtype=y.dtype))], ignore_index=True)
    held = np.arange(len(train), len(frames), dtype=np.int64)
    arrays = dict(train_ids=train.id.to_numpy(), prediction_ids=predict.id.to_numpy(), development=dev,
                  sealed=sealed, calibration=calibration, evaluation=evaluation, member_pool=pool,
                  member_fold_id=fold_id, inner_fit=fit, inner_valid=valid)
    return dict(train=train, test=test, y=y, predict=predict, frames=frames, labels=labels, held=held,
                splits=splits, arrays=arrays, inner_fit=fit, inner_valid=valid, mode=mode)


def manifest_for(ctx, hashes, config, nconfig, protocol, versions, compute):
    return dict(schema_version=1, experiment=f'tabm_fold_average_{ctx["mode"]}_v1', mode=ctx['mode'],
        source_sha256=source_fingerprint(), input_sha256=hashes, config=config.to_dict(), nn_config=asdict(nconfig),
        selection=asdict(protocol), versions=versions, compute=compute,
        split_sha256=hashlib.sha256(b''.join(v.tobytes() for v in ctx['arrays'].values())).hexdigest(),
        lgb_parameters={str(s):regularization_parameters(replace(config, seed=s), 'control') for s in SEEDS},
        cat_parameters=stack_cat_parameters(config, 'CPU' if nconfig.test_only_cpu else 'GPU'),
        lgb_representation=REPRESENTATION, lgb_seeds=list(SEEDS), seed_weights=[1/3]*3, cat_views=list(VIEWS),
        tabm_architecture=nn.ARCHITECTURE, tabm_optimizer=nn.OPTIMIZER, tabm_features=nn.FEATURE_RECIPE,
        tabm_weights=list(WEIGHTS), cat_weight_grid=[0., .25, .5, .75, 1.],
        evaluation_fold=0 if ctx['mode']=='development' else None, member_seed=42,
        selection_scope='calibration inner only', fixed_validation_scoring=False,
        sealed_evaluated=False, fitting_cache_imported=False, note=NOTE)


def identity(run, model, config, *, fold=None, lock=None):
    family, key, seed = model
    result = dict(manifest_sha256=fingerprint(run/'manifest.json'), family=family, candidate=key,
                  model_seed=seed, feature_seed=seed+(config.n_splits if fold is None else fold),
                  phase='inner' if fold is None else 'member', fold=fold)
    if fold is not None:
        result.update(selection_sha256=fingerprint(run/'selection.json'), validation_scoring=False)
        if family == 'tabm': result['epochs'] = lock['epochs']
        else: result['rounds'] = lock['rounds'][f'{family}_{key}']
    return result


def folder_name(model, fold=None):
    return ('inner' if fold is None else f'member_{fold}') + f'_{model[0]}_{model[1]}'


def rows_for(ctx, fold):
    return (ctx['inner_fit'], ctx['inner_valid']) if fold is None else (ctx['splits'][fold][0], ctx['held'])


def tree_features(ctx, family, key, fit, held, seed):
    args = (ctx['frames'].iloc[fit], ctx['frames'].iloc[held], ctx['frames'].iloc[:0], ctx['labels'].iloc[fit], seed)
    if family == 'lgb': return build_frequency_pair(*args)[REPRESENTATION][:2]
    return cross_features(*args, key)[:2]


def checked_tree(folder, expected, fit, held, ctx, config):
    if not folder.exists(): return None
    model_file = 'model.txt' if expected['family']=='lgb' else 'model.cbm'
    required = {'identity.json', 'summary.json', 'predictions.npz', model_file}
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != required or any(
            not p.is_file() or p.is_symlink() for p in folder.iterdir()):
        raise ValueError('Interrupted/corrupt tree fit; no implicit refit')
    if nn.read(folder/'identity.json') != expected: raise ValueError('Tree identity differs')
    m = nn.read(folder/'summary.json')
    if (set(m) != {'identity','artifact_sha256','seconds','rounds','evaluated_rounds','auc','feature_names'}
            or m['identity'] != expected or set(m['artifact_sha256']) != required-{'summary.json'}
            or any(m['artifact_sha256'][k] != fingerprint(folder/k) for k in required-{'summary.json'})
            or not nn.positive(m['seconds']) or type(m['rounds']) is not int
            or not 1 <= m['rounds'] <= config.max_rounds or not m['feature_names']):
        raise ValueError('Tree metadata/bytes differ')
    values = dict(fit=fit, held=held, fit_ids=ctx['frames'].id.iloc[fit].to_numpy(),
                  held_ids=ctx['frames'].id.iloc[held].to_numpy(), fit_y=ctx['labels'].iloc[fit].to_numpy(),
                  held_y=ctx['labels'].iloc[held].to_numpy() if expected['phase']=='inner' else np.empty(0,dtype=ctx['labels'].dtype))
    with np.load(folder/'predictions.npz', allow_pickle=False) as a:
        if set(a.files) != set(values)|{'predictions'} or any(not np.array_equal(a[k],v) for k,v in values.items()):
            raise ValueError('Tree row/label identity differs')
        p=a['predictions'].copy();nn.probability(p,len(held))
    if expected['phase']=='inner':
        if (type(m['evaluated_rounds']) is not int or not m['rounds'] <= m['evaluated_rounds'] < config.max_rounds
                or type(m['auc']) not in (float,int) or not np.isfinite(m['auc'])
                or abs(m['auc']-float(roc_auc_score(values['held_y'],p)))>1e-15):
            raise ValueError('Tree inner convergence/score differs')
    elif m['rounds'] != expected['rounds'] or m['evaluated_rounds'] is not None or m['auc'] is not None:
        raise ValueError('Tree fixed rounds/label policy differs')
    if expected['family']=='lgb':
        model=lgb.Booster(model_file=str(folder/model_file));count=model.num_trees();names=model.feature_name()
    else:
        model=cb.CatBoostClassifier();model.load_model(str(folder/model_file));count=model.tree_count_;names=model.feature_names_
    expected_names = m['feature_names'] if expected['family']=='lgb' else [str(i) for i in range(len(m['feature_names']))]
    if count != m['rounds'] or names != expected_names: raise ValueError('Tree model shape differs')
    return p,m


def checked_model(run, model, ctx, config, nconfig, fold=None, lock=None):
    fit, held = rows_for(ctx,fold);expected=identity(run,model,config,fold=fold,lock=lock)
    folder=run/folder_name(model,fold)
    if model[0]=='tabm': return nn.checked_fit(folder,expected,fit,held,ctx['frames'],ctx['labels'],nconfig)
    return checked_tree(folder,expected,fit,held,ctx,config)


def create_model(run, model_spec, ctx, config, nconfig, modules, fold=None, lock=None):
    fit, held=rows_for(ctx,fold);expected=identity(run,model_spec,config,fold=fold,lock=lock)
    family,key,seed=model_spec;folder=run/folder_name(model_spec,fold);folder.mkdir()
    write_json(folder/'identity.json',expected);tick=time.perf_counter()
    tune_y=ctx['labels'].iloc[held] if fold is None else None
    print(f'{folder.name}: {len(fit)} fit / {len(held)} predict; fixed={fold is not None}',flush=True)
    if family=='tabm':
        processor,xf,xh=nn.prepare_tabm_pair(ctx['frames'].iloc[fit],ctx['frames'].iloc[held],
                                           ctx['labels'].iloc[fit],expected['feature_seed'])
        preprocessing_seconds=time.perf_counter()-tick;meta,arrays=processor.state()
        write_json(folder/'preprocessing.json',meta);write_npz(folder/'preprocessing.npz',**arrays)
        p,state,m=nn.train_network(processor,xf,xh,ctx['labels'].iloc[fit],nconfig,*modules,
            tune_y=tune_y,fixed_epochs=None if fold is None else lock['epochs'])
        temporary=folder/'model.pt.tmp';modules[0].save(state,temporary);temporary.replace(folder/'model.pt')
        m.update(preprocessing_seconds=preprocessing_seconds)
        artifact_names=nn.FIT_FILES-{'summary.json'}
    else:
        xf,xh=tree_features(ctx,family,key,fit,held,expected['feature_seed']);cfg=replace(config,seed=seed)
        rounds=None if fold is None else expected['rounds']
        tuning=dict(xvalid=xh,yvalid=tune_y) if fold is None else dict(rounds=rounds)
        if family=='lgb':
            fitted=fit_lgb(xf,ctx['labels'].iloc[fit],cfg,'control',**tuning)
            p=fitted.predict_proba(xh)[:,1].astype(np.float64)
            rounds=int(fitted.best_iteration_) if fold is None else rounds
            evaluated=len(fitted.evals_result_['validation']['auc']) if fold is None else None
            fitted.booster_.save_model(str(folder/'model.txt'),num_iteration=rounds)
            model_name='model.txt'
        else:
            fitted=fit_cat(xf,ctx['labels'].iloc[fit],cfg,'CPU' if nconfig.test_only_cpu else 'GPU',**tuning)
            p=cat_predict(fitted,xh).astype(np.float64)
            rounds=int(fitted.get_best_iteration())+1 if fold is None else rounds
            evaluated=len(fitted.get_evals_result()['validation']['AUC']) if fold is None else None
            fitted.save_model(str(folder/'model.cbm'));model_name='model.cbm'
        m=dict(seconds=time.perf_counter()-tick,rounds=rounds,evaluated_rounds=evaluated,
               auc=float(roc_auc_score(tune_y,p)) if fold is None else None,feature_names=list(xf.columns))
        artifact_names={'identity.json','predictions.npz',model_name}
        del fitted,xf,xh;gc.collect()
    nn.probability(p,len(held))
    write_npz(folder/'predictions.npz',fit=fit,held=held,fit_ids=ctx['frames'].id.iloc[fit].to_numpy(),
        held_ids=ctx['frames'].id.iloc[held].to_numpy(),fit_y=ctx['labels'].iloc[fit].to_numpy(),
        held_y=tune_y.to_numpy() if tune_y is not None else np.empty(0,dtype=ctx['labels'].dtype),predictions=p)
    m.update(identity=expected,artifact_sha256={k:fingerprint(folder/k) for k in sorted(artifact_names)})
    write_json(folder/'summary.json',m)
    return checked_model(run,model_spec,ctx,config,nconfig,fold,lock)


def selection_lock(run, inner, ctx, config, protocol):
    trees={(f,k):inner[f,k] for f,k,_ in TREES}
    lock=derive_lock(run,config.n_splits,trees,trees,inner['tabm','tabm'][0],ctx['y'].iloc[ctx['inner_valid']],protocol)
    lock.update(selection_scope='calibration inner only',epochs=inner['tabm','tabm'][1]['best_epoch'],
        rounds={f'{f}_{k}':inner[f,k][1]['rounds'] for f,k,_ in TREES},
        inner_summary_sha256={f'{f}_{k}':fingerprint(run/folder_name((f,k,s))/'summary.json') for f,k,s in ALL_MODELS})
    return lock


def active_models(lock):
    # The paired core is also retained when selected NN weight is1; no score selects members.
    models=[]
    if lock['cat_weight']<1: models.extend(TREES[:len(SEEDS)])
    if lock['cat_weight']>0: models.append(('cat',lock['cat_view'],42))
    if lock['tabm_weight']>0: models.append(NN_MODEL)
    return tuple(models)


def fit_seconds(model):
    m=model[1]
    return m['training_seconds']+m['preprocessing_seconds'] if 'training_seconds' in m else m['seconds']


def aggregate(run, cache, inner, ctx, config, lock, completed=None):
    active=active_models(lock);rows=len(ctx['predict']);members=np.full((config.n_splits,rows,2),np.nan)
    lgb_members=np.full((config.n_splits,rows),np.nan);cat_members=lgb_members.copy();nn_members=lgb_members.copy()
    ready=[f for f in range(config.n_splits) if all(cache[f,m[0],m[1]] is not None for m in active)]
    if completed is not None:
        if (not isinstance(completed,list) or len(set(completed))!=len(completed)
                or any(type(f) is not int or f not in ready for f in completed) or completed!=sorted(completed)):
            raise ValueError('Published completed members missing/differ')
        ready=completed
    cw,nw=lock['cat_weight'],lock['tabm_weight'];seconds={}
    for f in ready:
        core=np.zeros(rows,dtype=np.float64)
        if cw<1:
            lgb_members[f]=np.column_stack([cache[f,'lgb',f'control_seed{s}'][0] for s in SEEDS]).mean(1)
            core+=(1-cw)*lgb_members[f]
        if cw>0:
            cat_members[f]=cache[f,'cat',lock['cat_view']][0];core+=cw*cat_members[f]
        selected=core.copy()
        if nw>0:
            nn_members[f]=cache[f,'tabm','tabm'][0];selected=(1-nw)*core+nw*nn_members[f]
        members[f]=np.column_stack((core,selected))
        seconds[str(f)]=sum(fit_seconds(cache[f,m[0],m[1]]) for m in active)
    complete=len(ready)==config.n_splits
    mean=members.mean(0) if complete else np.full((rows,2),np.nan)
    arrays=dict(prediction_ids=ctx['predict'].id.to_numpy(),columns=np.array(COLUMNS),member_predictions=members,
                lgb_members=lgb_members,cat_members=cat_members,tabm_members=nn_members,predictions=mean)
    summary=dict(status='complete' if complete else 'partial',mode=ctx['mode'],completed_members=ready,
        manifest_sha256=fingerprint(run/'manifest.json'),selection_sha256=fingerprint(run/'selection.json'),
        cat_view=lock['cat_view'],cat_weight=cw,tabm_weight=nw,epochs=lock['epochs'],rounds=lock['rounds'],
        inner_model_seconds=sum(fit_seconds(v) for v in inner.values()),member_model_seconds=seconds,
        prediction_rows=rows,sealed_evaluated=False,public_lb=None,submission_written=complete and ctx['mode']=='final_test',note=NOTE)
    if complete and ctx['mode']=='development':
        labels=ctx['y'].iloc[ctx['arrays']['evaluation']]
        averaged={k:float(roc_auc_score(labels,mean[:,i])) for i,k in enumerate(COLUMNS)}
        individual=[{k:float(roc_auc_score(labels,members[f,:,i])) for i,k in enumerate(COLUMNS)} for f in ready]
        summary.update(averaged_auc=averaged,selected_delta=averaged['selected']-averaged['core_blend'],
            individual_member_auc=individual,evaluation_scope='historically inspected development fold0; exploratory diagnostic only')
        arrays['evaluation_y']=labels.to_numpy()
    return arrays,summary


def submission_check(path, sample, arrays):
    expected=sample.copy();expected[TARGET]=arrays['predictions'][:,1]
    nn.probability(expected[TARGET].to_numpy(),len(expected))
    if not np.array_equal(expected.id,arrays['prediction_ids']):raise ValueError('Submission IDs differ')
    content=expected.to_csv(index=False,lineterminator='\n').encode('utf-8')
    if not path.is_file() or path.read_bytes()!=content:raise ValueError('Submission bytes/arithmetic differ')
    return fingerprint(path)


def audit_existing(run, ctx, config, nconfig, protocol, sample, submission):
    allowed={'manifest.json','split.npz','selection.json','predictions.npz','summary.json'}
    if submission is not None and submission.parent==run:allowed.add(submission.name)
    allowed.update(folder_name(m,f) for m in ALL_MODELS for f in [None,*range(config.n_splits)])
    if any(p.name not in allowed or p.is_symlink() for p in run.iterdir()):raise ValueError('Unexpected run files')
    inner={(m[0],m[1]):checked_model(run,m,ctx,config,nconfig) for m in ALL_MODELS}
    lock=None
    if (run/'selection.json').exists():
        if any(v is None for v in inner.values()):raise ValueError('Locked inner fit missing; no refitting')
        lock=selection_lock(run,inner,ctx,config,protocol)
        nn.equivalent(lock,nn.read(run/'selection.json'))
    present=any((run/folder_name(m,f)).exists() for f in range(config.n_splits) for m in ALL_MODELS)
    published=any((run/k).exists() for k in ('predictions.npz','summary.json'))
    if lock is None and (present or published or submission is not None and submission.exists()):
        raise ValueError('Member/aggregate/CSV without prior selection')
    cache={}
    if lock is not None:
        active=active_models(lock)
        for f in range(config.n_splits):
            for m in ALL_MODELS:
                if m not in active:
                    if (run/folder_name(m,f)).exists():raise ValueError('Zero-weight/unselected model cache')
                else:cache[f,m[0],m[1]]=checked_model(run,m,ctx,config,nconfig,f,lock)
        if published:
            if not all((run/k).is_file() for k in ('predictions.npz','summary.json')):
                raise ValueError('Interrupted publication; inspect before recovery')
            saved=nn.read(run/'summary.json')
            arrays,summary=aggregate(run,cache,inner,ctx,config,lock,saved.get('completed_members'))
            elapsed=saved.pop('current_invocation_seconds',None);sha=saved.pop('submission_sha256',None)
            if not nn.positive(elapsed):raise ValueError('Aggregate duration differs')
            nn.equivalent(saved,summary);check_arrays(run/'predictions.npz',arrays)
            if summary['submission_written']:
                if submission is None or submission_check(submission,sample,arrays)!=sha:raise ValueError('Published CSV missing/hash differs')
            elif sha is not None or submission is not None and submission.exists():raise ValueError('Partial/development CSV forbidden')
        elif submission is not None and submission.exists():raise ValueError('Orphan CSV; no overwrite')
    return inner,lock,cache


def run_tabm_deployment(data, output, mode='development', submission=None, config=None, nn_config=None,
                        protocol=None, folds=None, expected_hashes=None):
    started=time.perf_counter();config=config or BaselineConfig();nconfig=nn_config or nn.TabMConfig()
    protocol=protocol or SelectionProtocol();validate_config(config,nconfig,mode)
    data,run=Path(data).resolve(),Path(output).resolve()
    submission=Path(submission).resolve() if submission is not None else None
    if data==run or data in run.parents or run in data.parents:raise ValueError('Separate input/output required')
    if (mode=='final_test')!=(submission is not None):raise ValueError('Final mode requires CSV path; development forbids CSV')
    if submission is not None and (submission.suffix!='.csv' or submission==data or data in submission.parents
            or submission in data.parents or submission==run or submission in run.parents
            or run in submission.parents and submission!=run/'submission.csv'):
        raise ValueError('Unsafe submission path')
    chosen=list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen))!=len(chosen) or any(type(f) is not int or not 0<=f<config.n_splits for f in chosen):
        raise ValueError('Select distinct valid members')
    train,test,sample,y,hashes=load_data(data)
    if expected_hashes is not None and hashes!=expected_hashes:raise ValueError('Competition hashes differ')
    if nconfig.test_only_cpu and len(train)>1000:raise ValueError('CPU is for small fixtures only')
    ctx=layout(train,test,y,config,protocol,mode)
    torch,tabm,embeddings,ncompute,versions=nn.torch_preflight(nconfig)
    tree_compute=compute_preflight(config,'CPU' if nconfig.test_only_cpu else 'GPU')
    versions=dict(versions,catboost=cb.__version__)
    manifest=manifest_for(ctx,hashes,config,nconfig,protocol,versions,dict(tabm=ncompute,trees=tree_compute))
    ensure_manifest(run,manifest)
    if not (run/'split.npz').exists():
        if {p.name for p in run.iterdir()}!={'manifest.json'}:raise ValueError('Existing split missing')
        write_npz(run/'split.npz',**ctx['arrays'])
    check_arrays(run/'split.npz',ctx['arrays'])
    inner,lock,cache=audit_existing(run,ctx,config,nconfig,protocol,sample,submission)
    if (run/'summary.json').exists() and nn.read(run/'summary.json')['status']=='complete':return nn.read(run/'summary.json')
    modules=(torch,tabm,embeddings)
    for m in ALL_MODELS:
        if inner[m[0],m[1]] is None:inner[m[0],m[1]]=create_model(run,m,ctx,config,nconfig,modules)
    if lock is None:
        lock=selection_lock(run,inner,ctx,config,protocol);write_json(run/'selection.json',lock)
        cache={(f,m[0],m[1]):None for f in range(config.n_splits) for m in active_models(lock)}
    print(f'Global lock Cat={lock["cat_view"]}/{lock["cat_weight"]}; NN={lock["tabm_weight"]}; epochs={lock["epochs"]}',flush=True)
    for f in chosen:
        for m in active_models(lock):
            if cache[f,m[0],m[1]] is None:cache[f,m[0],m[1]]=create_model(run,m,ctx,config,nconfig,modules,f,lock)
    arrays,summary=aggregate(run,cache,inner,ctx,config,lock)
    sha=None
    if summary['submission_written']:
        result=sample.copy();result[TARGET]=arrays['predictions'][:,1]
        nn.probability(result[TARGET].to_numpy(),len(result))
        if not np.array_equal(result.id,arrays['prediction_ids']):raise ValueError('Sample/test IDs differ')
        if submission.exists():raise ValueError('Refuse overwrite of existing CSV')
        submission.parent.mkdir(parents=True,exist_ok=True);temporary=submission.with_suffix('.csv.tmp')
        temporary.write_bytes(result.to_csv(index=False,lineterminator='\n').encode('utf-8'));temporary.replace(submission)
        sha=submission_check(submission,sample,arrays)
    write_npz(run/'predictions.npz',**arrays)
    summary.update(submission_sha256=sha,current_invocation_seconds=time.perf_counter()-started)
    write_json(run/'summary.json',summary)
    return summary


def checked_producer(data, run, submission=None, expected_hashes=None):
    """Reader-only full saved-output audit, with neither GPU preflight nor fitting."""
    run=Path(run).resolve();m=nn.read(run/'manifest.json')
    config=BaselineConfig(**m['config']);nconfig=nn.TabMConfig(**m['nn_config']);protocol=SelectionProtocol(**m['selection'])
    mode=m['mode'];validate_config(config,nconfig,mode)
    train,test,sample,y,hashes=load_data(data)
    if expected_hashes is not None and hashes!=expected_hashes:raise ValueError('Competition hashes differ')
    if nconfig.test_only_cpu and len(train)>1000:raise ValueError('CPU fixture size differs')
    ctx=layout(train,test,y,config,protocol,mode)
    if m!=manifest_for(ctx,hashes,config,nconfig,protocol,m['versions'],m['compute']):raise ValueError('Deployment manifest differs')
    versions=m['versions'];compute=m['compute'];nc=compute['tabm']
    if (set(versions)!={'python','numpy','pandas','lightgbm','sklearn','scipy','platform','torch','tabm','rtdl_num_embeddings','catboost'}
            or any(not isinstance(v,str) or not v for v in versions.values())
            or versions['tabm']!='0.0.3' or versions['rtdl_num_embeddings']!='0.0.12'
            or set(compute)!={'tabm','trees'} or nc['device']!=nconfig.device
            or nc['amp']!=('disabled' if nconfig.test_only_cpu else 'float16')
            or not nconfig.test_only_cpu and (nc['gpu_count']<1 or not nc['gpu_name'] or not nc['cuda_version']
                or not nn.positive(nc['gpu_total_memory_bytes']) or nc['deterministic_gpu'] is not False)):
        raise ValueError('Runtime/compute provenance differs')
    tc=compute['trees']
    if nconfig.test_only_cpu:
        if tc!={'cat_device':'CPU','lgb_device':'CPU','meta_device':'CPU'}:raise ValueError('CPU tree provenance differs')
    elif (set(tc)!={'cat_device','devices','gpu_count','gpu_hardware_driver','gpu_schema_smoke','lgb_device','meta_device','deterministic_gpu'}
            or tc['cat_device']!='GPU' or tc['devices']!='0' or type(tc['gpu_count']) is not int or tc['gpu_count']<1
            or not isinstance(tc['gpu_hardware_driver'],str) or not tc['gpu_hardware_driver'] or tc['gpu_schema_smoke'] is not True
            or tc['lgb_device']!='CPU' or tc['meta_device']!='CPU' or tc['deterministic_gpu'] is not False):
        raise ValueError('GPU tree provenance differs')
    if mode=='final_test':submission=Path(submission).resolve() if submission is not None else run/'submission.csv'
    elif submission is not None:raise ValueError('Development CSV forbidden')
    check_arrays(run/'split.npz',ctx['arrays'])
    inner,lock,cache=audit_existing(run,ctx,config,nconfig,protocol,sample,submission)
    if not (run/'summary.json').exists() or nn.read(run/'summary.json')['status']!='complete':raise ValueError('Complete producer required')
    arrays,summary=aggregate(run,cache,inner,ctx,config,lock)
    digest=hashlib.sha256()
    for p in sorted(run.rglob('*')):
        if p.is_file():digest.update((p.relative_to(run).as_posix()+':'+fingerprint(p)+'\n').encode())
    return dict(manifest=m,manifest_sha256=fingerprint(run/'manifest.json'),artifact_sha256=digest.hexdigest(),
                arrays=arrays,summary=summary,lock=lock,context=ctx,inner=inner,cached=cache)
