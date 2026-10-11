"""Frozen CPU LGB63 regularization batch with equal three-seed averages."""
import gc
import hashlib
import shutil
import time
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .cat_cross_comparison import checked_prediction, frames, identity, read, save_prediction
from .data import load_data
from .models import BaselineConfig, model_parameters
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .seed_comparison import SEEDS, REPRESENTATION
from .split import make_splits
from .cat_cross_comparison import source_fingerprint as base_source

EXPERIMENT = 'cpu_lgb63_regularization_nested_v1'
VARIANTS = ('control', 'child300', 'lambda5')
MODELS = tuple(('lgb', f'{v}_seed{s}', s) for v in VARIANTS for s in SEEDS)
COLUMNS = (*VARIANTS, 'selected')
NOTE = ('Frozen CPU LGB63 distance TE/profile/frequency, equal seeds42/2026/3407. '
        'Control child100/lambda1; child300 changes only min_child_samples; lambda5 '
        'changes only reg_lambda. Inner equal-seed AUC selects the best challenger '
        'only for gain > min_inner_gain, ties follow the declared variant order. '
        'Per-model shared-inner rounds lock before fixed outer fitting. '
        'This is a component comparison, not validation of a Cat ensemble or submission. '
        'Historical development remains exploratory. No sealed scoring, external rows '
        'or final test prediction. Pilot measures support/convergence/runtime only.')


def source_fingerprint():
    return hashlib.sha256((base_source()+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def regularization_parameters(config, variant):
    if variant not in VARIANTS:
        raise ValueError('Only frozen regularization variants allowed')
    return dict(model_parameters(config), num_leaves=63,
                min_child_samples=300 if variant == 'child300' else 100,
                reg_lambda=5.0 if variant == 'lambda5' else 1.0)


def fit_lgb(xfit, yfit, config, variant, xvalid=None, yvalid=None, rounds=None):
    parameters = regularization_parameters(config, variant)
    if rounds is None:
        if xvalid is None or yvalid is None:
            raise ValueError('Inner tuning labels required')
        model = lgb.LGBMClassifier(**parameters)
        model.fit(xfit, yfit, eval_set=[(xvalid, yvalid)], eval_names=['validation'], eval_metric='auc',
                  callbacks=[lgb.early_stopping(config.early_stopping, first_metric_only=True, verbose=True),
                             lgb.log_evaluation(config.log_period)])
    else:
        if type(rounds) is not int or not 1 <= rounds <= config.max_rounds or xvalid is not None or yvalid is not None:
            raise ValueError('Fixed LGB fit must not receive validation labels')
        model = lgb.LGBMClassifier(**dict(parameters, n_estimators=rounds))
        model.fit(xfit, yfit)
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('Unexpected LGB class polarity')
    return model


def lgb_average(predictions, variant):
    return np.column_stack([predictions['lgb', f'{variant}_seed{s}'][0] for s in SEEDS]).mean(axis=1)


def derive_lock(output, fold, inner, labels, protocol):
    scores = {v:float(roc_auc_score(labels,lgb_average(inner,v))) for v in VARIANTS}
    challenger = max(VARIANTS[1:],key=lambda v:scores[v])
    gain = scores[challenger]-scores[VARIANTS[0]]
    selected = challenger if gain > protocol.min_inner_gain else VARIANTS[0]
    return dict(fold=fold,manifest_sha256=fingerprint(output/'manifest.json'),
        inner_cache_sha256={f'{f}_{k}':fingerprint(output/f'inner_{fold}_{f}_{k}.json') for f,k,_ in MODELS},
        rounds={f'{f}_{k}':inner[f,k][1]['rounds'] for f,k,_ in MODELS},
        inner_auc=scores,challenger_gain=gain,selected_variant=selected,
        selection_scope='inner development only; fixed equal-seed component comparison',
        outer_labels_used=False,sealed_labels_used=False,leaderboard_used=False)


def check_all(output, splits, y, config, protocol):
    result = {}
    completed = set()
    if (output/'summary.json').exists():
        summary = read(output/'summary.json')
        numbered = [m.get('fold') for m in summary.get('folds', [])]
        if (summary.get('manifest_sha256') != fingerprint(output/'manifest.json') or not numbered
                or summary.get('completed_folds') != len(numbered) or len(set(numbered)) != len(numbered)
                or any(type(f) is not int or not 0 <= f < config.n_splits for f in numbered)):
            raise ValueError('Summary identity/folds differ')
        completed = set(numbered)
    # Audit every later fold before any earlier missing fit.
    for fold, (outer_fit, outer_valid) in enumerate(splits):
        fit, valid = inner_split(outer_fit, y, fold, protocol)
        inner, outer = {}, {}
        for family, key, seed in MODELS:
            cached = checked_prediction(output, f'inner_{fold}_{family}_{key}',
                identity(output, fold, family, key, seed, 'inner'), fit, valid)
            if cached is not None:
                pred, meta = cached
                if (type(meta.get('rounds')) is not int or type(meta.get('evaluated_rounds')) is not int
                        or not 1 <= meta['rounds'] <= meta['evaluated_rounds'] < config.max_rounds
                        or meta.get('auc') != float(roc_auc_score(y.iloc[valid], pred))):
                    raise ValueError('Inner score/round cap differs')
            inner[family, key] = cached
        path, lock = output/f'lock_{fold}.json', None
        if path.exists():
            if any(v is None for v in inner.values()):
                raise ValueError('Locked inner cache missing; no refitting')
            lock = derive_lock(output, fold, inner, y.iloc[valid], protocol)
            if read(path) != lock:
                raise ValueError('Capacity lock differs from frozen inner rule')
        for family, key, seed in MODELS:
            stem = f'outer_{fold}_{family}_{key}'
            present = any((output/(stem+s)).exists() for s in ('.json', '.npz'))
            if present:
                if lock is None:
                    raise ValueError('Outer checkpoint without variant lock')
                expected = dict(identity(output, fold, family, key, seed, 'outer'),
                    lock_sha256=fingerprint(path), rounds=lock['rounds'][f'{family}_{key}'])
                outer[family,key] = checked_prediction(output, stem, expected, outer_fit, outer_valid)
            else:
                outer[family,key] = None
        if fold in completed and (lock is None or any(v is None for v in outer.values())):
            raise ValueError('Completed fold cache missing; no refitting')
        result[fold] = inner, lock, outer
    return result


def comparison_predictions(outer, lock):
    values = [lgb_average(outer,v) for v in VARIANTS]
    return np.column_stack((*values,values[VARIANTS.index(lock['selected_variant'])]))


def aggregate(output, cached, splits, y, config, included=None):
    oof, metrics = np.full((len(y),len(COLUMNS)),np.nan), []
    for fold, (_, valid) in enumerate(splits):
        if included is not None and fold not in included:
            continue
        inner, lock, outer = cached[fold]
        if any(v is None for v in outer.values()):
            continue
        p = comparison_predictions(outer, lock)
        oof[valid] = p
        scores = {k:float(roc_auc_score(y.iloc[valid],p[:,i])) for i,k in enumerate(COLUMNS)}
        metrics.append(dict(fold=fold,auc=scores,
            variant_deltas={v:scores[v]-scores['control'] for v in VARIANTS[1:]},
            selected_delta=scores['selected']-scores['control'],selected_variant=lock['selected_variant'],
            model_seconds={f'{f}_{k}':inner[f,k][1]['seconds']+outer[f,k][1]['seconds'] for f,k,_ in MODELS}))

    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    scores = {k:float(roc_auc_score(y[measured],oof[measured,i])) for i,k in enumerate(COLUMNS)} if measured.any() else None
    summary = dict(status='complete' if complete else 'partial', manifest_sha256=fingerprint(output/'manifest.json'),
        folds=metrics, completed_folds=len(metrics), n_splits=config.n_splits, lgb_device='CPU',
        pooled_auc=scores if complete else None, partial_auc=None if complete else scores,
        variant_deltas={v:scores[v]-scores['control'] for v in VARIANTS[1:]} if complete else None,
        selected_delta=scores['selected']-scores['control'] if complete else None,
        fold_wins=sum(m['selected_delta']>0 for m in metrics), fold_losses=sum(m['selected_delta']<0 for m in metrics),
        fold_ties=sum(m['selected_delta']==0 for m in metrics),
        sum_model_seconds=sum(sum(m['model_seconds'].values()) for m in metrics),
        sealed_evaluated=False, submission_written=False, note=NOTE)
    return oof, summary


def check_arrays(path, expected):
    with np.load(path, allow_pickle=False) as a:
        if set(a.files) != set(expected) or any(
                not np.array_equal(a[k],v,equal_nan=v.dtype.kind in 'fc') for k,v in expected.items()):
            raise ValueError(f'{path.name}: saved arrays differ')


def run_regularization_comparison(data, output, config=None, protocol=None, folds=None,
                               expected_hashes=None, resume_run=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    if config.seed != 42:
        raise ValueError('Frozen reference seed42 required')
    chosen = list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen)) != len(chosen) or any(type(f) is not int or not 0 <= f < config.n_splits for f in chosen):
        raise ValueError('Select distinct valid folds')
    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Output must be separate from competition Input')
    started = time.perf_counter()
    train, test, _, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data differs; no fitting')
    ids = train.id.to_numpy()
    dev, sealed = sealed_split(y, protocol)
    train, y = train.iloc[dev].reset_index(drop=True), y.iloc[dev].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    manifest = dict(schema_version=1,experiment=EXPERIMENT,input_sha256=hashes,source_sha256=source_fingerprint(),
        config=config.to_dict(),versions=runtime_versions(),compute={'lgb_device':'CPU'},
        protocol={k:v for k,v in protocol.to_dict().items() if k not in ('candidates','tie_break')},
        split_sha256=hashlib.sha256(ids.tobytes()+dev.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        variants=list(VARIANTS),lgb_representation=REPRESENTATION,lgb_seeds=list(SEEDS),lgb_seed_weights=[1/3]*3,
        lgb_parameters={v:{str(s):regularization_parameters(replace(config,seed=s),v) for s in SEEDS} for v in VARIANTS},
        adoption_rule='best inner challenger minus control > min_inner_gain; ties in variant order; otherwise control',
        round_rule='per-model shared inner holdout; lock before outer fitting',
        outer_early_stopping=False,sealed_evaluated=False,submission_written=False,note=NOTE)
    allowed = {'manifest.json','split.npz','predictions.npz','summary.json'}
    for f in range(config.n_splits):
        allowed.add(f'lock_{f}.json')
        allowed.update(f'{phase}_{f}_{family}_{key}{suffix}' for phase in ('inner','outer')
                       for family,key,_ in MODELS for suffix in ('.json','.npz'))
    if resume_run is not None:
        prior = Path(resume_run).resolve()
        if prior == output or prior in output.parents or output in prior.parents:
            raise ValueError('Resume source and destination must be separate')
        if read(prior/'manifest.json') != manifest:
            raise ValueError('Resume manifest differs; no copying or fitting')
        if output.exists() and any(output.iterdir()):
            raise ValueError('Resume destination must be empty')
        files = list(prior.iterdir())
        if any(p.name not in allowed or not p.is_file() or p.is_symlink() for p in files):
            raise ValueError('Unexpected files in saved stage45 folder')
        output.mkdir(parents=True,exist_ok=True)
        for p in files:
            shutil.copyfile(p,output/p.name)
    ensure_manifest(output,manifest)
    if any(p.name not in allowed or not p.is_file() or p.is_symlink() for p in output.iterdir()):
        raise ValueError('Unexpected or interrupted files in run; no implicit refit')
    split_arrays = dict(ids=ids,development=dev,sealed=sealed,development_fold_id=fold_id)
    if (output/'split.npz').exists():
        check_arrays(output/'split.npz',split_arrays)
    else:
        if any(p.name != 'manifest.json' for p in output.iterdir()):
            raise ValueError('Split missing from existing run; no implicit refit')
        write_npz(output/'split.npz',**split_arrays)
    cached = check_all(output,splits,y,config,protocol)
    arrays = dict(ids=train.id.to_numpy(),y=y.to_numpy(),fold_id=fold_id,columns=np.array(COLUMNS))
    if (output/'summary.json').exists():
        saved = read(output/'summary.json')
        # A crash can leave new, checked caches beyond the last published summary.
        old_predictions, old_summary = aggregate(output,cached,splits,y,config,
                                                  included={m['fold'] for m in saved['folds']})
        if any(saved.get(k) != v for k,v in old_summary.items()):
            raise ValueError('Saved summary differs from audited predictions')
        if not (output/'predictions.npz').is_file():
            raise ValueError('Completed summary predictions missing; no implicit refit')
        try:
            check_arrays(output/'predictions.npz',dict(arrays,predictions=old_predictions))
        except ValueError:
            # Atomic NPZ can have landed immediately before an interrupted JSON write.
            # Accept it only if it exactly replays every currently audited model cache.
            latest_predictions, _ = aggregate(output,cached,splits,y,config)
            check_arrays(output/'predictions.npz',dict(arrays,predictions=latest_predictions))
    elif (output/'predictions.npz').exists():
        old_predictions, _ = aggregate(output,cached,splits,y,config)
        check_arrays(output/'predictions.npz',dict(arrays,predictions=old_predictions))
    print('18 CPU LGB fits per new outer fold; 90 per full five-fold batch.',flush=True)
    for fold in chosen:
        outer_fit, outer_valid = splits[fold]
        fit, valid = inner_split(outer_fit,y,fold,protocol)
        inner, lock, outer = cached[fold]
        for phase, f, v, state in (('inner',fit,valid,inner),('outer',outer_fit,outer_valid,outer)):
            if phase == 'outer' and lock is None:
                lock = derive_lock(output,fold,inner,y.iloc[valid],protocol)
                write_json(output/f'lock_{fold}.json',lock)
            for family,key,seed in MODELS:
                if state[family,key] is not None:
                    print(f'Fold {fold}: reuse checked {phase} {family} {key}.',flush=True)
                    continue
                begin = time.perf_counter()
                rounds = None if phase == 'inner' else lock['rounds'][f'{family}_{key}']
                print(f'Fold {fold}: {phase} {family} {key}; rounds={rounds}.',flush=True)
                xf,xv = frames(family,key,train,test,y,f,v,seed+fold)
                cfg = replace(config,seed=seed)
                model = fit_lgb(xf,y.iloc[f],cfg,key.split('_')[0],
                    xvalid=xv if rounds is None else None,yvalid=y.iloc[v] if rounds is None else None,rounds=rounds)
                pred = model.predict_proba(xv)[:,1]
                meta = identity(output,fold,family,key,seed,phase)
                if phase == 'inner':
                    rounds = int(model.best_iteration_)
                    evaluated = len(model.evals_result_['validation']['auc'])
                    if not 1 <= rounds <= evaluated < config.max_rounds:
                        raise ValueError('Inner model hit round cap; no new outer fitting')
                    meta.update(evaluated_rounds=evaluated,auc=float(roc_auc_score(y.iloc[v],pred)))
                else:
                    meta.update(lock_sha256=fingerprint(output/f'lock_{fold}.json'))
                meta.update(rounds=rounds,seconds=time.perf_counter()-begin)
                stem = f'{phase}_{fold}_{family}_{key}'
                save_prediction(output,stem,pred,meta,f,v)
                state[family,key] = pred,meta
                print(f'{stem}: complete {meta["seconds"]:.1f}s',flush=True)
                del model,xf,xv
                gc.collect()
    cached = check_all(output,splits,y,config,protocol)
    oof,summary = aggregate(output,cached,splits,y,config)
    summary['current_invocation_seconds'] = time.perf_counter()-started
    write_npz(output/'predictions.npz',**dict(arrays,predictions=oof))
    write_json(output/'summary.json',summary)
    print(f'Status={summary["status"]}; selected delta={summary["selected_delta"]}',flush=True)
    return summary
