"""Paired 63/127-leaf LGB comparison with shared GPU Cat predictions."""
import gc
import hashlib
import shutil
import time
from dataclasses import replace
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .cat_cross_comparison import checked_prediction, frames, identity, read, save_prediction
from .cat_cross_features import VIEWS
from .data import load_data
from .diversity import WEIGHTS, choose_weight
from .models import BaselineConfig, model_parameters
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .seed_comparison import SEEDS, REPRESENTATION
from .split import make_splits
from .stack_comparison import compute_preflight, fit_cat, stack_cat_parameters, source_fingerprint as base_source
from .catboost_comparison import cat_predict

EXPERIMENT = 'lgb63_127_shared_cat_nested_v1'
CAPACITIES = ('leaves63', 'leaves127')
MODELS = tuple(('lgb', f'{c}_seed{s}', s) for c in CAPACITIES for s in SEEDS) + tuple(('cat', v, 42) for v in VIEWS)
COLUMNS = ('lgb63', 'lgb127', 'fixed63', 'fixed127', 'blend63', 'blend127', 'selected')
NOTE = ('Paired CPU LGB63/127 with identical fit-local distance TE/profile/frequency features '
        'and equal seeds42/2026/3407. Only num_leaves differs between LGB arms. Numeric/cross '
        'Cat views share the GPU border128/Borders recipe from43; both arms use identical Cat '
        'predictions. Inner63 chooses Cat weight/view; freeze them for both capacities. '
        'Adopt127 only when its inner blend gain > min_inner_gain; otherwise63. Rounds per '
        'model use the shared inner holdout, fixed before outer fitting, with no outer early '
        'stopping. Fixed25% blends use the same inner-selected Cat view. No LR/meta OOF, '
        'no43 cache import or direct43 score attribution: round selection differs from43. '
        'GPU is nondeterministic; CPU/GPU caches never mix and no device fallback occurs. '
        'Historical development remains exploratory. No sealed scoring, public OOF, external '
        'rows, final test prediction or submission; pilot checks support/convergence/runtime only.')


def source_fingerprint():
    return hashlib.sha256((base_source()+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def capacity_parameters(config, capacity):
    if capacity not in CAPACITIES:
        raise ValueError('Only frozen63/127 capacities allowed')
    return dict(model_parameters(config), num_leaves=int(capacity[6:]))


def fit_lgb(xfit, yfit, config, capacity, xvalid=None, yvalid=None, rounds=None):
    parameters = capacity_parameters(config, capacity)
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


def lgb_average(predictions, capacity):
    return np.column_stack([predictions['lgb', f'{capacity}_seed{s}'][0] for s in SEEDS]).mean(axis=1)


def derive_lock(output, fold, inner, labels, protocol):
    control = lgb_average(inner, CAPACITIES[0])
    weights, scores = {}, {}
    for view in VIEWS:
        weights[view], scores[view] = choose_weight(labels, control, inner['cat', view][0], protocol.min_inner_gain)
    gain = scores[VIEWS[1]][str(weights[VIEWS[1]])] - scores[VIEWS[0]][str(weights[VIEWS[0]])]
    view = VIEWS[1] if gain > protocol.min_inner_gain else VIEWS[0]
    weight = weights[view]
    cat = inner['cat', view][0]
    capacity_scores = {c:float(roc_auc_score(labels, (1-weight)*lgb_average(inner, c)+weight*cat)) for c in CAPACITIES}
    capacity_gain = capacity_scores[CAPACITIES[1]] - capacity_scores[CAPACITIES[0]]
    capacity = CAPACITIES[1] if capacity_gain > protocol.min_inner_gain else CAPACITIES[0]
    return dict(fold=fold, manifest_sha256=fingerprint(output/'manifest.json'),
        inner_cache_sha256={f'{f}_{k}':fingerprint(output/f'inner_{fold}_{f}_{k}.json') for f,k,_ in MODELS},
        rounds={f'{f}_{k}':inner[f,k][1]['rounds'] for f,k,_ in MODELS},
        control_cat_weights=weights, control_blend_inner_auc=scores, selected_view=view, cat_weight=weight,
        capacity_inner_auc=capacity_scores, capacity_inner_gain=capacity_gain, selected_capacity=capacity,
        selection_scope='inner development only;63 control weights/view shared with127',
        outer_labels_used=False, sealed_labels_used=False, leaderboard_used=False)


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
                    raise ValueError('Outer checkpoint without capacity lock')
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
    ref, challenger = [lgb_average(outer, c) for c in CAPACITIES]
    cat, w = outer['cat',lock['selected_view']][0], lock['cat_weight']
    blends = [(1-w)*p+w*cat for p in (ref, challenger)]
    return np.column_stack((ref, challenger, .75*ref+.25*cat, .75*challenger+.25*cat,
                            *blends, blends[CAPACITIES.index(lock['selected_capacity'])]))


def aggregate(output, cached, splits, y, config, device, included=None):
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
        metrics.append(dict(fold=fold, auc=scores, lgb_delta=scores['lgb127']-scores['lgb63'],
            fixed_blend_delta=scores['fixed127']-scores['fixed63'], blend_delta=scores['blend127']-scores['blend63'],
            selected_delta=scores['selected']-scores['blend63'], selected_capacity=lock['selected_capacity'],
            selected_view=lock['selected_view'], cat_weight=lock['cat_weight'],
            model_seconds={f'{f}_{k}':inner[f,k][1]['seconds']+outer[f,k][1]['seconds'] for f,k,_ in MODELS}))
    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    scores = {k:float(roc_auc_score(y[measured],oof[measured,i])) for i,k in enumerate(COLUMNS)} if measured.any() else None
    summary = dict(status='complete' if complete else 'partial', manifest_sha256=fingerprint(output/'manifest.json'),
        folds=metrics, completed_folds=len(metrics), n_splits=config.n_splits, cat_device=device, lgb_device='CPU',
        pooled_auc=scores if complete else None, partial_auc=None if complete else scores,
        lgb_delta=scores['lgb127']-scores['lgb63'] if complete else None,
        fixed_blend_delta=scores['fixed127']-scores['fixed63'] if complete else None,
        blend_delta=scores['blend127']-scores['blend63'] if complete else None,
        selected_delta=scores['selected']-scores['blend63'] if complete else None,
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


def run_capacity127_comparison(data, output, config=None, protocol=None, cat_device='GPU', folds=None,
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
    compute = compute_preflight(config, cat_device)
    manifest = dict(schema_version=1, experiment=EXPERIMENT, input_sha256=hashes, source_sha256=source_fingerprint(),
        config=config.to_dict(), versions=dict(runtime_versions(),catboost=cb.__version__), compute=compute,
        protocol={k:v for k,v in protocol.to_dict().items() if k not in ('candidates','tie_break')},
        split_sha256=hashlib.sha256(ids.tobytes()+dev.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        capacities=list(CAPACITIES), lgb_representation=REPRESENTATION, lgb_seeds=list(SEEDS), lgb_seed_weights=[1/3]*3,
        lgb_parameters={c:{str(s):capacity_parameters(replace(config,seed=s),c) for s in SEEDS} for c in CAPACITIES},
        cat_parameters=stack_cat_parameters(config,cat_device), cat_views=list(VIEWS), cat_weight_grid=list(WEIGHTS),
        adoption_rule='inner127 minus63 shared-control blend > min_inner_gain; otherwise63',
        round_rule='per-model shared inner holdout; lock before outer fitting',
        source43_reused=False, outer_early_stopping=False, sealed_evaluated=False, submission_written=False, note=NOTE)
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
            raise ValueError('Unexpected files in saved stage44 folder')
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
        old_predictions, old_summary = aggregate(output,cached,splits,y,config,cat_device,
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
            latest_predictions, _ = aggregate(output,cached,splits,y,config,cat_device)
            check_arrays(output/'predictions.npz',dict(arrays,predictions=latest_predictions))
    elif (output/'predictions.npz').exists():
        old_predictions, _ = aggregate(output,cached,splits,y,config,cat_device)
        check_arrays(output/'predictions.npz',dict(arrays,predictions=old_predictions))
    print(f'16 base fits per new outer fold; Cat={cat_device}, LGB=CPU.',flush=True)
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
                if family == 'lgb':
                    model = fit_lgb(xf,y.iloc[f],cfg,key.split('_')[0],
                        xvalid=xv if rounds is None else None,yvalid=y.iloc[v] if rounds is None else None,rounds=rounds)
                    pred = model.predict_proba(xv)[:,1]
                else:
                    model = fit_cat(xf,y.iloc[f],cfg,cat_device,
                        xvalid=xv if rounds is None else None,yvalid=y.iloc[v] if rounds is None else None,rounds=rounds)
                    pred = cat_predict(model,xv)
                meta = identity(output,fold,family,key,seed,phase)
                if phase == 'inner':
                    rounds = int(model.best_iteration_) if family == 'lgb' else int(model.get_best_iteration())+1
                    evaluated = len(model.evals_result_['validation']['auc']) if family == 'lgb' else len(model.get_evals_result()['validation']['AUC'])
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
    oof,summary = aggregate(output,cached,splits,y,config,cat_device)
    summary['current_invocation_seconds'] = time.perf_counter()-started
    write_npz(output/'predictions.npz',**dict(arrays,predictions=oof))
    write_json(output/'summary.json',summary)
    print(f'Status={summary["status"]}; selected delta={summary["selected_delta"]}',flush=True)
    return summary
