"""Frozen CPU CatBoost addition to the nested LightGBM/XGBoost procedure."""
from __future__ import annotations

import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .diversity import (WEIGHTS, checked_fold, choose_weight, run_diversity,
                        source_fingerprint as base_fingerprint)
from .features import raw_features
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .split import make_splits


def cat_parameters(config, rounds=None):
    return dict(iterations=config.max_rounds if rounds is None else rounds,
                loss_function='Logloss', eval_metric='AUC', task_type='CPU',
                depth=6, learning_rate=0.05, l2_leaf_reg=5.0,
                random_seed=config.seed, thread_count=config.threads,
                bootstrap_type='No', boosting_type='Plain', random_strength=1.0,
                border_count=254, one_hot_max_size=2, max_ctr_complexity=1,
                counter_calc_method='SkipTest', allow_writing_files=False)


def cat_pool(frame, labels=None):
    # NumPy input avoids version-specific pandas adapters. Unknown categories
    # retain the fold-local missing code; validation objects never build CTRs.
    matrix = np.empty(frame.shape, dtype=object)
    categories = []
    for i, column in enumerate(frame):
        if isinstance(frame[column].dtype, pd.CategoricalDtype):
            matrix[:, i] = frame[column].cat.codes.to_numpy().astype(str)
            categories.append(i)
        else:
            matrix[:, i] = frame[column].to_numpy(dtype=np.float32, na_value=np.nan)
    return cb.Pool(matrix, label=None if labels is None else np.asarray(labels),
                   cat_features=categories)


def fit_cat(xfit, yfit, config, xvalid=None, yvalid=None, rounds=None):
    parameters = cat_parameters(config, rounds)
    if rounds is not None and (not 1 <= rounds <= config.max_rounds
                              or xvalid is not None or yvalid is not None):
        raise ValueError('Fixed outer fit must not receive validation labels')
    model = cb.CatBoostClassifier(**parameters)
    if rounds is None:
        if xvalid is None or yvalid is None:
            raise ValueError('Inner validation required for early stopping')
        model.fit(cat_pool(xfit, yfit), eval_set=cat_pool(xvalid, yvalid),
                  early_stopping_rounds=config.early_stopping, use_best_model=True,
                  verbose=config.log_period or False)
    else:
        model.fit(cat_pool(xfit, yfit), use_best_model=False, verbose=False)
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('Unexpected class polarity')
    return model


def cat_predict(model, frame):
    return model.predict_proba(cat_pool(frame))[:, 1]


def import_base_cache(prior, destination):
    """Copy only stage05 caches; run_diversity validates their full identity."""
    prior, destination = Path(prior), Path(destination)
    if prior.resolve() == destination.resolve() or (destination / 'manifest.json').is_file():
        return
    if not (prior / 'manifest.json').is_file():
        raise FileNotFoundError('PRIOR_BASE_RUN must contain the stage05 manifest.json')
    manifest = json.loads((prior / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('experiment') != 'cpu_raw_lgb_xgb_nested_v1':
        raise ValueError('Only stage05 nested caches can be reused, not final predictions')
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Base cache destination is not empty')
    destination.mkdir(parents=True, exist_ok=True)
    for pattern in ('manifest.json', 'fold_*.json', 'fold_*.npz', 'lock_*.json', 'inner_*.npz'):
        for path in prior.glob(pattern):
            shutil.copyfile(path, destination / path.name)


def base_inner_prediction(base, fold, indices, y, meta, protocol):
    path = base / f'inner_{fold}.npz'
    with np.load(path, allow_pickle=False) as arrays:
        if not np.array_equal(arrays['valid_indices'], indices):
            raise ValueError('Base inner validation indices differ')
        lgb, xgb = arrays['lgb_pred'].copy(), arrays['xgb_pred'].copy()
    for pred in (lgb, xgb):
        if pred.shape != (len(indices),) or not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
            raise ValueError('Invalid base inner predictions')
    weight, scores = choose_weight(y, lgb, xgb, protocol.min_inner_gain)
    if weight != meta['xgb_weight'] or any(
            abs(scores[k] - meta['inner_auc'][k]) > 1e-12 for k in scores):
        raise ValueError('Base inner predictions disagree with the frozen selection')
    return (1 - weight) * lgb + weight * xgb


def base_identity(base, fold):
    return {name: fingerprint(base / name) for name in
            (f'inner_{fold}.npz', f'fold_{fold}.npz', f'lock_{fold}.json')}


def checked_cat_fold(output, base, fold, indices):
    cached = checked_fold(output, fold, indices)
    if cached is None:
        return None
    pred, meta = cached
    lock = json.loads((output / f'lock_{fold}.json').read_text(encoding='utf-8'))
    if lock['base_sha256'] != base_identity(base, fold):
        raise ValueError('Base cache changed after CatBoost selection')
    return pred, meta


def run_cat_comparison(data, output, config=None, protocol=None, folds=None, prior_base=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    chosen = list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen)) != len(chosen) or any(f < 0 or f >= config.n_splits for f in chosen):
        raise ValueError('Select distinct valid folds')
    started = time.perf_counter()
    train, test, _, y, hashes = load_data(data)
    development, sealed = sealed_split(y, protocol)
    ids = train['id'].to_numpy()
    train = train.iloc[development].reset_index(drop=True)
    y = y.iloc[development].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    output, base = Path(output), Path(output) / 'base'
    source = hashlib.sha256(base_fingerprint().encode()
                            + Path(__file__).read_text(encoding='utf-8').encode()).hexdigest()
    ensure_manifest(output, {
        'schema_version': 1, 'experiment': 'cpu_catboost_nested_addition_v1',
        'input_sha256': hashes, 'source_sha256': source,
        'split_sha256': hashlib.sha256(development.tobytes() + sealed.tobytes()
                                      + ids.tobytes() + fold_id.tobytes()).hexdigest(),
        'config': config.to_dict(), 'versions': dict(runtime_versions(), catboost=cb.__version__),
        'protocol': protocol.to_dict(), 'cat_parameters': cat_parameters(config),
        'cat_weight_grid': list(WEIGHTS), 'base_procedure_sha256': base_fingerprint(),
        'outer_early_stopping': False, 'sealed_evaluated': False,
        'tie_break': 'prefer lower CatBoost weight; keep base for small inner gain',
    })
    if prior_base is not None:
        import_base_cache(prior_base, base)
    # Stage05 validates copied manifests, locks and outer prediction hashes.
    base_summary = run_diversity(data, base, config, protocol, folds=chosen)
    write_npz(output / 'split.npz', ids=ids, development=development, sealed=sealed,
              development_fold_id=fold_id)
    empty_test = test.iloc[:0]
    for fold in chosen:
        outer_fit, outer_valid = splits[fold]
        if checked_cat_fold(output, base, fold, outer_valid) is not None:
            print(f'Fold {fold}: reuse checked CatBoost comparison', flush=True)
            continue
        fold_started = time.perf_counter()
        base_pred, base_meta = checked_fold(base, fold, outer_valid)
        fit, valid = inner_split(outer_fit, y, fold, protocol)
        inner_base = base_inner_prediction(base, fold, valid, y.iloc[valid], base_meta, protocol)
        xf, xv, _ = raw_features(train.iloc[fit], train.iloc[valid], empty_test)
        print(f'Fold {fold}: inner CPU CatBoost', flush=True)
        model = fit_cat(xf, y.iloc[fit], config, xv, y.iloc[valid])
        rounds = int(model.get_best_iteration()) + 1
        evaluated = len(model.get_evals_result()['validation']['AUC'])
        if evaluated >= config.max_rounds or rounds < 1:
            raise ValueError('CatBoost inner model hit round cap; CatBoost outer evaluation was not performed')
        weight, scores = choose_weight(y.iloc[valid], inner_base, cat_predict(model, xv),
                                       protocol.min_inner_gain)
        lock = {'fold': fold, 'cat_rounds': rounds, 'cat_evaluated_rounds': evaluated,
                'cat_weight': weight, 'inner_auc': scores, 'base_sha256': base_identity(base, fold),
                'selection_scope': 'inner development only', 'outer_labels_used': False,
                'sealed_labels_used': False, 'leaderboard_used': False}
        write_json(output / f'lock_{fold}.json', lock)
        del model, xf, xv
        gc.collect()
        xf, xv, _ = raw_features(train.iloc[outer_fit], train.iloc[outer_valid], empty_test)
        print(f'Fold {fold}: fixed CatBoost outer fit; CatBoost weight={weight}', flush=True)
        model = fit_cat(xf, y.iloc[outer_fit], config, rounds=rounds)
        cat_pred = cat_predict(model, xv)
        pred = np.column_stack((base_pred[:, 2], cat_pred,
                                (1 - weight) * base_pred[:, 2] + weight * cat_pred))
        auc = [float(roc_auc_score(y.iloc[outer_valid], p)) for p in pred.T]
        binary = output / f'fold_{fold}.npz'
        write_npz(binary, valid_indices=outer_valid, predictions=pred)
        meta = dict(lock, base_auc=auc[0], cat_auc=auc[1], combined_auc=auc[2],
                    delta=auc[2] - auc[0], seconds=time.perf_counter() - fold_started,
                    prediction_sha256=fingerprint(binary),
                    lock_sha256=fingerprint(output / f'lock_{fold}.json'))
        write_json(output / f'fold_{fold}.json', meta)
        print(f'Fold {fold}: base={auc[0]:.9f}, CatBoost={auc[1]:.9f}, combined={auc[2]:.9f}; '
              f"{meta['seconds']:.1f}s", flush=True)
        del model, xf, xv
        gc.collect()
    oof, metrics = np.full((len(y), 3), np.nan), []
    for fold, (_, indices) in enumerate(splits):
        cached = checked_cat_fold(output, base, fold, indices)
        if cached is not None:
            oof[indices], meta = cached
            metrics.append(meta)
    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    auc = [float(roc_auc_score(y[measured], p)) for p in oof[measured].T]
    summary = {'status': 'complete' if complete else 'partial', 'folds': metrics,
               'completed_folds': len(metrics), 'n_splits': config.n_splits, 'device': 'cpu',
               'base_nested_oof_auc': auc[0] if complete else None,
               'cat_nested_oof_auc': auc[1] if complete else None,
               'combined_nested_oof_auc': auc[2] if complete else None,
               'pooled_delta': auc[2] - auc[0] if complete else None,
               'partial_auc': None if complete else dict(zip(('base', 'cat', 'combined'), auc)),
               'fold_wins': sum(m['delta'] > 0 for m in metrics),
               'cat_sum_fold_seconds': sum(m['seconds'] for m in metrics),
               'base_current_invocation_seconds': base_summary['current_invocation_seconds'],
               'current_invocation_seconds': time.perf_counter() - started,
               'sealed_evaluated': False, 'submission_written': False,
               'note': 'Pilot is for convergence/runtime, not candidate elimination. '
                       'CatBoost rounds and blend weights use inner labels only; '
                       'outer scores do not refine parameters or weights. '
                       'Previously inspected rows; not a fresh untouched evaluation or zero historical selection bias.'}
    write_npz(output / 'predictions.npz', ids=train['id'].to_numpy(), y=y.to_numpy(),
              fold_id=fold_id, base_oof=oof[:, 0], cat_oof=oof[:, 1], combined_oof=oof[:, 2])
    write_json(output / 'summary.json', summary)
    print(f"Status={summary['status']}; CatBoost addition delta={summary['pooled_delta']}", flush=True)
    return summary
