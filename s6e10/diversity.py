"""Frozen CPU model-family comparison; selection stays inside each outer fit."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .features import raw_features
from .models import BaselineConfig, fit_baseline, model_parameters
from .nested import (SelectionProtocol, experiment_fingerprint, fit_fixed,
                     inner_split, runtime_versions, sealed_split)
from .split import make_splits

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def xgb_parameters(config, rounds=None):
    return dict(objective='binary:logistic', eval_metric='auc', tree_method='hist',
                device='cpu', enable_categorical=True, max_depth=6,
                learning_rate=0.05, min_child_weight=20, reg_lambda=5.0,
                reg_alpha=0.0, subsample=1.0, colsample_bytree=1.0, max_bin=256,
                random_state=config.seed, n_jobs=config.threads,
                n_estimators=config.max_rounds if rounds is None else rounds,
                verbosity=0)


def xgb_input(frame):
    # Older XGBoost releases do not recognize pandas 3 DataFrame class paths.
    # Explicit categorical codes retain native categorical splits and unknowns as missing.
    values, types = [], []
    for col in frame:
        if isinstance(frame[col].dtype, pd.CategoricalDtype):
            code = frame[col].cat.codes.to_numpy(dtype=np.float32)
            code[code < 0] = np.nan
            values.append(code)
            types.append('c')
        else:
            values.append(frame[col].to_numpy(dtype=np.float32, na_value=np.nan))
            types.append('q')
    return np.column_stack(values), types


def xgb_predict(model, frame):
    matrix, types = xgb_input(frame)
    if types != model.get_params()['feature_types']:
        raise ValueError('XGBoost feature types differ')
    return model.predict_proba(matrix)[:, 1]


def fit_xgb(xfit, yfit, config, xvalid=None, yvalid=None, rounds=None):
    params = xgb_parameters(config, rounds)
    matrix, params['feature_types'] = xgb_input(xfit)
    if rounds is None:
        if xvalid is None or yvalid is None:
            raise ValueError('Inner validation required for early stopping')
        params['early_stopping_rounds'] = config.early_stopping
        model = xgb.XGBClassifier(**params)
        valid_matrix, valid_types = xgb_input(xvalid)
        if valid_types != params['feature_types']:
            raise ValueError('XGBoost feature types differ')
        model.fit(matrix, np.asarray(yfit), eval_set=[(valid_matrix, np.asarray(yvalid))],
                  verbose=config.log_period or False)
    else:
        if not 1 <= rounds <= config.max_rounds or xvalid is not None or yvalid is not None:
            raise ValueError('Fixed outer fit must not receive validation labels')
        model = xgb.XGBClassifier(**params)
        model.fit(matrix, np.asarray(yfit))
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('Unexpected class polarity')
    return model


def choose_weight(y, lgb_pred, xgb_pred, min_gain):
    scores = {str(w): float(roc_auc_score(y, (1 - w) * lgb_pred + w * xgb_pred))
              for w in WEIGHTS}
    weight = max(WEIGHTS, key=lambda w: scores[str(w)])
    if scores[str(weight)] - scores['0.0'] <= min_gain:
        weight = 0.0
    return weight, scores


def source_fingerprint():
    h = hashlib.sha256(experiment_fingerprint().encode())
    h.update(Path(__file__).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def checked_fold(folder, fold, indices):
    meta_path, binary = folder / f'fold_{fold}.json', folder / f'fold_{fold}.npz'
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if not binary.is_file() or fingerprint(binary) != meta['prediction_sha256']:
        raise ValueError('Corrupt diversity fold predictions')
    lock = folder / f'lock_{fold}.json'
    if not lock.is_file() or fingerprint(lock) != meta['lock_sha256']:
        raise ValueError('Diversity fold lock changed')
    with np.load(binary, allow_pickle=False) as a:
        if not np.array_equal(a['valid_indices'], indices):
            raise ValueError('Diversity validation indices differ')
        pred = a['predictions'].copy()
    if (pred.shape != (len(indices), 3) or not np.isfinite(pred).all()
            or ((pred < 0) | (pred > 1)).any()):
        raise ValueError('Invalid diversity predictions')
    return pred, meta


def run_diversity(data, output, config=None, protocol=None, folds=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    selected_folds = list(range(config.n_splits)) if folds is None else list(folds)
    if not selected_folds or len(set(selected_folds)) != len(selected_folds) or any(
            f < 0 or f >= config.n_splits for f in selected_folds):
        raise ValueError('Select distinct valid folds')
    started = time.perf_counter()
    train, test, _, y, hashes = load_data(data)
    ids = train['id'].to_numpy()
    development, sealed = sealed_split(y, protocol)
    train = train.iloc[development].reset_index(drop=True)
    y = y.iloc[development].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    output = Path(output)
    versions = dict(runtime_versions(), xgboost=xgb.__version__)
    partition = hashlib.sha256(development.tobytes() + sealed.tobytes()
                               + ids.tobytes() + fold_id.tobytes()).hexdigest()
    ensure_manifest(output, {
        'schema_version': 1, 'experiment': 'cpu_raw_lgb_xgb_nested_v1',
        'input_sha256': hashes, 'source_sha256': source_fingerprint(),
        'split_sha256': partition, 'config': config.to_dict(), 'versions': versions,
        'selection_protocol': {k: v for k, v in protocol.to_dict().items()
                               if k not in ('candidates', 'tie_break')},
        'feature_variant': 'raw', 'weight_grid': list(WEIGHTS),
        'tie_break': 'prefer lower XGBoost weight; fall back to LightGBM for small inner gain',
        'lgb_parameters': model_parameters(config), 'xgb_parameters': xgb_parameters(config),
        'original_rows_added': False, 'excluded': ['id'],
    })
    write_npz(output / 'split.npz', ids=ids, development=development, sealed=sealed,
              development_fold_id=fold_id)
    empty_test = test.iloc[:0]
    for fold in selected_folds:
        outer_fit, outer_valid = splits[fold]
        if checked_fold(output, fold, outer_valid) is not None:
            print(f'Fold {fold}: reuse checked predictions', flush=True)
            continue
        fold_started = time.perf_counter()
        fit, valid = inner_split(outer_fit, y, fold, protocol)
        xf, xv, _ = raw_features(train.iloc[fit], train.iloc[valid], empty_test)
        print(f'Fold {fold}: inner LightGBM, then CPU XGBoost', flush=True)
        lgb_model = fit_baseline(xf, y.iloc[fit], xv, y.iloc[valid], config)
        lgb_pred = lgb_model.predict_proba(xv)[:, 1]
        lgb_rounds = int(lgb_model.best_iteration_)
        lgb_evaluated = len(lgb_model.evals_result_['validation']['auc'])
        del lgb_model
        xgb_model = fit_xgb(xf, y.iloc[fit], config, xv, y.iloc[valid])
        xgb_pred = xgb_predict(xgb_model, xv)
        xgb_rounds = int(xgb_model.best_iteration) + 1
        xgb_evaluated = len(xgb_model.evals_result()['validation_0']['auc'])
        if max(lgb_evaluated, xgb_evaluated) >= config.max_rounds:
            raise ValueError('Inner model hit round cap; outer evaluation was not performed')
        weight, scores = choose_weight(y.iloc[valid], lgb_pred, xgb_pred, protocol.min_inner_gain)
        lock = {'fold': fold, 'xgb_weight': weight, 'inner_auc': scores,
                'lgb_rounds': lgb_rounds, 'xgb_rounds': xgb_rounds,
                'lgb_evaluated_rounds': lgb_evaluated, 'xgb_evaluated_rounds': xgb_evaluated,
                'selection_scope': 'inner development only', 'outer_labels_used': False,
                'sealed_labels_used': False, 'leaderboard_used': False}
        # Commit the decision before accessing any outer score.
        write_json(output / f'lock_{fold}.json', lock)
        write_npz(output / f'inner_{fold}.npz', valid_indices=valid,
                  lgb_pred=lgb_pred, xgb_pred=xgb_pred)
        del xgb_model, xf, xv
        gc.collect()
        xf, xv, _ = raw_features(train.iloc[outer_fit], train.iloc[outer_valid], empty_test)
        print(f'Fold {fold}: fixed outer fits; XGBoost weight={weight}', flush=True)
        model = fit_fixed(xf, y.iloc[outer_fit], config, lgb_rounds)
        lgb_pred = model.predict_proba(xv)[:, 1]
        del model
        model = fit_xgb(xf, y.iloc[outer_fit], config, rounds=xgb_rounds)
        xgb_pred = xgb_predict(model, xv)
        pred = np.column_stack((lgb_pred, xgb_pred, (1 - weight) * lgb_pred + weight * xgb_pred))
        auc = [float(roc_auc_score(y.iloc[outer_valid], p)) for p in pred.T]
        binary = output / f'fold_{fold}.npz'
        write_npz(binary, valid_indices=outer_valid, predictions=pred)
        meta = dict(lock, lgb_auc=auc[0], xgb_auc=auc[1], blend_auc=auc[2],
                    blend_delta=auc[2] - auc[0], seconds=time.perf_counter() - fold_started,
                    prediction_sha256=fingerprint(binary),
                    lock_sha256=fingerprint(output / f'lock_{fold}.json'))
        write_json(output / f'fold_{fold}.json', meta)
        print(f'Fold {fold}: LGB={auc[0]:.9f}, XGB={auc[1]:.9f}, blend={auc[2]:.9f}; '
              f"{meta['seconds']:.1f}s", flush=True)
        del model, xf, xv
        gc.collect()
    oof, metrics = np.full((len(y), 3), np.nan), []
    for fold, (_, indices) in enumerate(splits):
        cached = checked_fold(output, fold, indices)
        if cached is not None:
            oof[indices], meta = cached
            metrics.append(meta)
    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    auc = [float(roc_auc_score(y[measured], p)) for p in oof[measured].T]
    summary = {'status': 'complete' if complete else 'partial', 'completed_folds': len(metrics),
               'n_splits': config.n_splits, 'folds': metrics, 'device': 'cpu',
               'lgb_nested_oof_auc': auc[0] if complete else None,
               'xgb_nested_oof_auc': auc[1] if complete else None,
               'blend_nested_oof_auc': auc[2] if complete else None,
               'partial_auc': None if complete else dict(zip(('lgb', 'xgb', 'blend'), auc)),
               'pooled_delta': auc[2] - auc[0] if complete else None,
               'fold_wins': sum(m['blend_delta'] > 0 for m in metrics),
               'fold_losses': sum(m['blend_delta'] < 0 for m in metrics),
               'development_rows': len(development), 'sealed_rows': len(sealed),
               'sealed_evaluated': False, 'submission_written': False,
               'sum_fold_seconds': sum(m['seconds'] for m in metrics),
               'current_invocation_seconds': time.perf_counter() - started,
               'note': 'Pilot fold is for convergence/runtime, not model elimination. '
                       'Weights and rounds use inner labels only; outer labels score once. '
                       'No outer/leaderboard-driven parameter or weight refinement. '
                       'Previously inspected rows; not a fresh untouched evaluation or zero historical selection bias.'}
    write_npz(output / 'predictions.npz', ids=train['id'].to_numpy(), y=y.to_numpy(),
              fold_id=fold_id, lgb_oof=oof[:, 0], xgb_oof=oof[:, 1], blend_oof=oof[:, 2])
    write_json(output / 'summary.json', summary)
    print(f"Status={summary['status']}; paired nested delta={summary['pooled_delta']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/cpu_diversity_v1'))
    parser.add_argument('--folds', type=int, nargs='+')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    run_diversity(args.data, args.output, BaselineConfig(threads=args.threads), folds=args.folds)


if __name__ == '__main__':
    main()
