"""Frozen 39-cross pair with shared three-seed LGB and inner-only blend selection."""
import gc
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import catboost as cb
import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import RATINGS, fingerprint
from .capacity_comparison import capacity_parameters, fit_inner, fit_outer
from .catboost_comparison import cat_parameters, cat_predict, fit_cat
from .cat_cross_features import CONTEXTS, CROSSES, VIEWS, cross_features
from .data import load_data
from .distance_frequency import build_frequency_pair
from .diversity import WEIGHTS, choose_weight
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .paired_lgb import valid_prediction
from .seed_comparison import REPRESENTATION, SEEDS, source_fingerprint as base_source
from .split import make_splits

EXPERIMENT = 'cpu_cat_rating_crosses_nested_v1'
MODELS = tuple(('lgb', str(s), s) for s in SEEDS) + tuple(('cat', v, 42) for v in VIEWS)
COLUMNS = ('cat_numeric', 'cat_crosses', 'lgb_average', 'fixed_numeric',
           'fixed_crosses', 'inner_weight_numeric', 'inner_weight_crosses', 'selected')
NOTE = ('Two frozen CPU CatBoost views: numeric ratings plus distance TE versus the same '
        'features plus 39 rating-context categorical crosses. Each joint vocabulary uses '
        'current fit predictors only; missing/unseen combinations use code -1. Numeric '
        'ratings stay unchanged. Share LGB63 TE/profile/frequency seeds42/2026/3407 equally. '
        'Each outer fit has inner-selected rounds, coarse Cat weights and a cross-view lock. '
        'Prefer the no-cross control for optimized inner gains <= min_inner_gain. Fit both '
        'outer Cat views for paired component and fixed0.25-weight diagnostics; outer '
        'results never choose features, weights or rounds. This isolates crosses on our '
        'numeric-rating CPU distance-TE control; it does not reproduce the published GPU '
        'categorical-rating control, extra numeric-category copies or L2=3. No public OOF, '
        'sealed scoring or submission. Reused development remains exploratory, not '
        'independent evidence, zero selection bias or a Public/Private gain claim. This '
        'does not evaluate stage40 global raw/TE selection or final test fold averaging. '
        'Pilot only measures convergence/runtime, not candidate eligibility.')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_fingerprint():
    h = hashlib.sha256(base_source().encode())
    for name in ('distance_te_features', 'diversity', 'catboost_comparison',
                 'cat_cross_features', 'cat_cross_comparison'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name+'.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def frames(family, key, train, test, y, fit, valid, seed):
    if family == 'lgb':
        return build_frequency_pair(train.iloc[fit], train.iloc[valid], test.iloc[:0],
                                    y.iloc[fit], seed)[REPRESENTATION][:2]
    return cross_features(train.iloc[fit], train.iloc[valid], test.iloc[:0],
                           y.iloc[fit], seed, key)[:2]


def checked_prediction(output, stem, expected, fit, valid):
    path, binary = output/(stem+'.json'), output/(stem+'.npz')
    # Missing metadata/binary in an existing pair is ambiguous; never refit it silently.
    if not path.exists() and not binary.exists():
        return None
    if not path.is_file() or not binary.is_file():
        raise ValueError(f'{stem} incomplete cache; no implicit refit')
    meta = read(path)
    if (any(meta.get(k) != v for k, v in expected.items())
            or meta.get('prediction_sha256') != fingerprint(binary)
            or not isinstance(meta.get('seconds'), (int, float))
            or not np.isfinite(meta['seconds']) or meta['seconds'] < 0):
        raise ValueError(f'{stem} cache identity differs')
    with np.load(binary, allow_pickle=False) as a:
        if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], valid)):
            raise ValueError(f'{stem} partition differs')
        pred = a['pred'].copy()
    valid_prediction(pred, len(valid))
    if pred.dtype != np.float64:
        raise ValueError(f'{stem} prediction dtype differs')
    return pred, meta


def save_prediction(output, stem, pred, meta, fit, valid):
    valid_prediction(pred, len(valid))
    if pred.dtype != np.float64:
        raise ValueError('Expected float64 model predictions')
    binary = output/(stem+'.npz')
    write_npz(binary, pred=pred, fit_indices=fit, valid_indices=valid)
    write_json(output/(stem+'.json'), dict(meta, prediction_sha256=fingerprint(binary)))


def identity(output, fold, family, key, seed, phase):
    return dict(manifest_sha256=fingerprint(output/'manifest.json'), fold=fold,
                family=family, candidate=key, model_seed=seed, te_seed=seed+fold,
                phase=phase, validation_scoring=phase == 'inner')


def derive_lock(output, fold, inner, labels, protocol):
    lgb = np.column_stack([inner['lgb', str(s)][0] for s in SEEDS]).mean(axis=1)
    weights, scores = {}, {}
    for view in VIEWS:
        weights[view], scores[view] = choose_weight(labels, lgb, inner['cat', view][0], protocol.min_inner_gain)
    control, challenger = VIEWS
    gain = scores[challenger][str(weights[challenger])] - scores[control][str(weights[control])]
    selected = challenger if gain > protocol.min_inner_gain else control
    return dict(fold=fold, manifest_sha256=fingerprint(output/'manifest.json'),
                inner_cache_sha256={f'{f}_{k}': fingerprint(output/f'inner_{fold}_{f}_{k}.json') for f, k, _ in MODELS},
                rounds={f'{f}_{k}': inner[f, k][1]['rounds'] for f, k, _ in MODELS},
                cat_weights=weights, blend_inner_auc=scores, selected_view=selected,
                selection_scope='inner development only', outer_labels_used=False,
                sealed_labels_used=False, leaderboard_used=False)


def check_all(output, splits, y, config, protocol):
    result = {}
    summary_path = output/'summary.json'
    completed = set()
    if summary_path.is_file():
        summary = read(summary_path)
        if summary.get('manifest_sha256') != fingerprint(output/'manifest.json'):
            raise ValueError('Summary manifest identity differs')
        completed = {m['fold'] for m in summary['folds']}
    # Validate every existing later-fold checkpoint before any earlier missing fitting.
    for fold, (outer_fit, outer_valid) in enumerate(splits):
        fit, valid = inner_split(outer_fit, y, fold, protocol)
        inner = {}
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
        path = output/f'lock_{fold}.json'
        lock = None
        if path.exists():
            if any(v is None for v in inner.values()):
                raise ValueError('Locked inner cache missing; no refitting')
            lock = derive_lock(output, fold, inner, y.iloc[valid], protocol)
            if read(path) != lock:
                raise ValueError('Cross lock differs from frozen inner rule')
        if fold in completed and (lock is None or any(v is None for v in inner.values())):
            raise ValueError('Completed fold has missing inner cache/lock; no refitting')
        outer = {}
        for family, key, seed in MODELS:
            stem = f'outer_{fold}_{family}_{key}'
            if (output/(stem+'.json')).exists() or (output/(stem+'.npz')).exists():
                if lock is None:
                    raise ValueError('Outer checkpoint without cross lock')
                expected = dict(identity(output, fold, family, key, seed, 'outer'),
                                lock_sha256=fingerprint(path), rounds=lock['rounds'][f'{family}_{key}'])
                outer[family, key] = checked_prediction(output, stem, expected, outer_fit, outer_valid)
            else:
                outer[family, key] = None
            if fold in completed and outer[family, key] is None:
                raise ValueError('Completed fold has missing outer cache; no refitting')
        result[fold] = inner, lock, outer
    return result


def comparison_predictions(lgb, cats, lock):
    ref, cat = (cats[v] for v in VIEWS)
    weighted = [(1-lock['cat_weights'][v])*lgb + lock['cat_weights'][v]*cats[v] for v in VIEWS]
    return np.column_stack((ref, cat, lgb, .75*lgb+.25*ref, .75*lgb+.25*cat,
                            *weighted, weighted[VIEWS.index(lock['selected_view'])]))


def run_cat_cross_comparison(data, output, config=None, protocol=None, folds=None, expected_hashes=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    if config.seed != 42:
        raise ValueError('Frozen Cat/partition reference seed42 required')
    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Output must be separate from competition Input')
    chosen = list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen)) != len(chosen) or any(type(f) is not int or not 0 <= f < config.n_splits for f in chosen):
        raise ValueError('Select distinct valid folds')
    started = time.perf_counter()
    train, test, _, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data differs; no fitting')
    ids = train['id'].to_numpy()
    development, sealed = sealed_split(y, protocol)
    train, y = train.iloc[development].reset_index(drop=True), y.iloc[development].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    ensure_manifest(output, dict(schema_version=1, experiment=EXPERIMENT, input_sha256=hashes,
        source_sha256=source_fingerprint(), config=config.to_dict(),
        versions=dict(runtime_versions(), catboost=cb.__version__),
        split_sha256=hashlib.sha256(ids.tobytes()+development.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        protocol={k:v for k,v in protocol.to_dict().items() if k not in ('candidates', 'tie_break')},
        candidates=list(VIEWS), rating_columns=RATINGS, rating_view='numeric unchanged; add only 39 crosses to challenger',
        cross_pairs=[list(pair) for pair in CROSSES], cross_contexts=list(CONTEXTS), cross_count=39,
        categorical_scope='current fit vocabulary; missing/unseen code -1',
        cat_distance_te=True, te_folds=5, te_smoothing=100, te_splitter='label independent KFold',
        lgb_seeds=list(SEEDS), lgb_seed_weights=[1/3]*3, lgb_representation=REPRESENTATION,
        lgb_parameters={str(s):capacity_parameters(replace(config, seed=s), 'leaves63') for s in SEEDS},
        cat_parameters=cat_parameters(config), cat_weight_grid=list(WEIGHTS), fixed_cat_weight=.25,
        selection='inner optimized blend gain > min_inner_gain; prefer no-cross control otherwise',
        outer_early_stopping=False, sealed_evaluated=False, submission_written=False))
    cached = check_all(output, splits, y, config, protocol)
    write_npz(output/'split.npz', ids=ids, development=development, sealed=sealed, development_fold_id=fold_id)
    for fold in chosen:
        outer_fit, outer_valid = splits[fold]
        fit, valid = inner_split(outer_fit, y, fold, protocol)
        inner, lock, outer = cached[fold]
        for family, key, seed in MODELS:
            if inner[family, key] is not None:
                print(f'Fold {fold}: reuse checked inner {family} {key}.', flush=True)
                continue
            begin = time.perf_counter()
            print(f'Fold {fold}: inner CPU {family} {key}.', flush=True)
            xf, xv = frames(family, key, train, test, y, fit, valid, seed+fold)
            if family == 'lgb':
                model = fit_inner(xf, y.iloc[fit], xv, y.iloc[valid], replace(config, seed=seed), 'leaves63')
                pred = model.predict_proba(xv)[:,1]
                rounds, evaluated = int(model.best_iteration_), len(model.evals_result_['validation']['auc'])
            else:
                model = fit_cat(xf, y.iloc[fit], config, xv, y.iloc[valid])
                pred = cat_predict(model, xv)
                rounds, evaluated = int(model.get_best_iteration())+1, len(model.get_evals_result()['validation']['AUC'])
            valid_prediction(pred, len(valid))
            if not 1 <= rounds <= evaluated < config.max_rounds:
                raise ValueError('Inner model hit round cap; no new outer fitting')
            meta = dict(identity(output, fold, family, key, seed, 'inner'), rounds=rounds,
                        evaluated_rounds=evaluated, auc=float(roc_auc_score(y.iloc[valid], pred)),
                        seconds=time.perf_counter()-begin)
            save_prediction(output, f'inner_{fold}_{family}_{key}', pred, meta, fit, valid)
            inner[family, key] = pred, meta
            del model, xf, xv
            gc.collect()
        if lock is None:
            lock = derive_lock(output, fold, inner, y.iloc[valid], protocol)
            write_json(output/f'lock_{fold}.json', lock)
        print(f'Fold {fold}: locked view={lock["selected_view"]}; Cat weights={lock["cat_weights"]}.', flush=True)
        for family, key, seed in MODELS:
            if outer[family, key] is not None:
                print(f'Fold {fold}: reuse checked outer {family} {key}.', flush=True)
                continue
            begin = time.perf_counter()
            rounds = lock['rounds'][f'{family}_{key}']
            print(f'Fold {fold}: fixed outer CPU {family} {key}, rounds={rounds}.', flush=True)
            xf, xv = frames(family, key, train, test, y, outer_fit, outer_valid, seed+fold)
            if family == 'lgb':
                model = fit_outer(xf, y.iloc[outer_fit], replace(config, seed=seed), rounds, 'leaves63')
                pred = model.predict_proba(xv)[:,1]
            else:
                model = fit_cat(xf, y.iloc[outer_fit], config, rounds=rounds)
                pred = cat_predict(model, xv)
            meta = dict(identity(output, fold, family, key, seed, 'outer'), rounds=rounds,
                        lock_sha256=fingerprint(output/f'lock_{fold}.json'), seconds=time.perf_counter()-begin)
            save_prediction(output, f'outer_{fold}_{family}_{key}', pred, meta, outer_fit, outer_valid)
            print(f'Fold {fold}: outer {family} {key} complete, {meta["seconds"]:.1f}s.', flush=True)
            del model, xf, xv
            gc.collect()
    cached = check_all(output, splits, y, config, protocol)
    oof, metrics = np.full((len(y), len(COLUMNS)), np.nan), []
    for fold, (_, valid) in enumerate(splits):
        inner, lock, outer = cached[fold]
        if any(v is None for v in outer.values()):
            continue
        lgb = np.column_stack([outer['lgb',str(s)][0] for s in SEEDS]).mean(axis=1)
        cats = {v:outer['cat',v][0] for v in VIEWS}
        p = comparison_predictions(lgb, cats, lock)
        oof[valid] = p
        scores = {k:float(roc_auc_score(y.iloc[valid], p[:,i])) for i,k in enumerate(COLUMNS)}
        seconds = {f'{f}_{k}':inner[f,k][1]['seconds']+outer[f,k][1]['seconds'] for f,k,_ in MODELS}
        metric = dict(fold=fold, auc=scores, cat_delta=scores['cat_crosses']-scores['cat_numeric'],
            fixed_blend_delta=scores['fixed_crosses']-scores['fixed_numeric'],
            selected_blend_delta=scores['selected']-scores['inner_weight_numeric'],
            selected_view=lock['selected_view'], cat_weights=lock['cat_weights'], model_seconds=seconds)
        metrics.append(metric)
        print(f'Fold {fold}: Cat delta={metric["cat_delta"]:+.9f}; fixed blend delta={metric["fixed_blend_delta"]:+.9f}; '
              f'selected blend delta={metric["selected_blend_delta"]:+.9f}.', flush=True)
    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    scores = {k:float(roc_auc_score(y[measured], oof[measured,i])) for i,k in enumerate(COLUMNS)}
    summary = dict(status='complete' if complete else 'partial', manifest_sha256=fingerprint(output/'manifest.json'),
        folds=metrics, completed_folds=len(metrics),
        n_splits=config.n_splits, device='cpu', pooled_auc=scores if complete else None,
        partial_auc=None if complete else scores,
        cat_delta=scores['cat_crosses']-scores['cat_numeric'] if complete else None,
        fixed_blend_delta=scores['fixed_crosses']-scores['fixed_numeric'] if complete else None,
        selected_blend_delta=scores['selected']-scores['inner_weight_numeric'] if complete else None,
        fold_wins=sum(m['selected_blend_delta']>0 for m in metrics),
        fold_losses=sum(m['selected_blend_delta']<0 for m in metrics),
        fold_ties=sum(m['selected_blend_delta']==0 for m in metrics),
        sum_model_seconds=sum(sum(m['model_seconds'].values()) for m in metrics),
        current_invocation_seconds=time.perf_counter()-started,
        sealed_evaluated=False, submission_written=False, note=NOTE)
    write_npz(output/'predictions.npz', ids=train['id'].to_numpy(), y=y.to_numpy(), fold_id=fold_id,
              columns=np.array(COLUMNS), predictions=oof)
    write_json(output/'summary.json', summary)
    print(f'Status={summary["status"]}; selected blend delta={summary["selected_blend_delta"]}', flush=True)
    return summary
