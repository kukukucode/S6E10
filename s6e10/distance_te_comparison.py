"""Nested evaluation of a supervised feature with explicit fit-label boundaries."""
import gc
import hashlib
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .distance_te_features import SMOOTHING, TE_FOLDS, VARIANTS, distance_te_features
from .feature_comparison import checked_fold, select_variant
from .models import BaselineConfig, fit_baseline, model_parameters
from .nested import (SelectionProtocol, experiment_fingerprint, fit_fixed, inner_split,
                     runtime_versions, sealed_split)
from .split import make_splits


def source_fingerprint():
    h = hashlib.sha256(experiment_fingerprint().encode())
    for name in ('distance_te_features.py', 'distance_te_comparison.py', 'feature_comparison.py'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def run_distance_te(data, output, config=None, protocol=None, folds=None):
    variants = VARIANTS
    experiment = 'cpu_distance_target_encoding_nested_v1'
    source_sha256 = source_fingerprint()
    definition = {'added_features': ['distance_target_encoding'], 'raw_columns_kept': True,
                  'smoothing': SMOOTHING, 'te_folds': TE_FOLDS, 'seed_rule': 'config.seed + outer fold',
                  'te_splitter': 'shuffled KFold, label independent',
                  'training_encoding': 'exclude the entire TE held partition',
                  'validation_encoding': 'current model fit partition only',
                  'unknown_distance': 'current fit prior', 'missing_distance': 'separate category',
                  'distance_rounding': False, 'output_dtype': 'float32'}
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    if len(variants) != 2 or variants[0] != 'raw' or len(set(variants)) != 2:
        raise ValueError('Exactly the frozen raw/feature pair is required')
    chosen = list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen)) != len(chosen) or any(f < 0 or f >= config.n_splits for f in chosen):
        raise ValueError('Select distinct valid folds')
    started = time.perf_counter()
    train, test, _, y, hashes = load_data(data)
    ids = train['id'].to_numpy()
    development, sealed = sealed_split(y, protocol)
    train = train.iloc[development].reset_index(drop=True)
    y = y.iloc[development].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    output = Path(output)
    ensure_manifest(output, {
        'schema_version': 1, 'experiment': experiment,
        'input_sha256': hashes, 'source_sha256': source_sha256,
        'split_sha256': hashlib.sha256(ids.tobytes() + development.tobytes() + sealed.tobytes() + fold_id.tobytes()).hexdigest(),
        'config': config.to_dict(), 'versions': runtime_versions(),
        'model_parameters': model_parameters(config), 'feature_definition': definition,
        'protocol': {k: v for k, v in protocol.to_dict().items() if k not in ('candidates', 'tie_break')},
        'candidates': list(variants), 'tie_break': 'raw for tied or small inner gains',
        'scope': 'LightGBM component only', 'ensemble_weights_changed': False,
        'sealed_evaluated': False, 'submission_written': False,
    })
    write_npz(output / 'split.npz', ids=ids, development=development, sealed=sealed, development_fold_id=fold_id)
    empty = test.iloc[:0]
    for fold in chosen:
        outer_fit, outer_valid = splits[fold]
        if checked_fold(output, fold, outer_valid) is not None:
            print(f'Fold {fold}: reuse checked feature predictions.', flush=True)
            continue
        fold_started = time.perf_counter()
        te_seed = config.seed + fold
        fit, valid = inner_split(outer_fit, y, fold, protocol)
        inner, predictions = {}, {}
        for name in variants:
            print(f'Fold {fold}: inner LightGBM {name}.', flush=True)
            xf, xv, _ = distance_te_features(train.iloc[fit], train.iloc[valid], empty, name, y.iloc[fit], te_seed)
            model = fit_baseline(xf, y.iloc[fit], xv, y.iloc[valid], config)
            pred = model.predict_proba(xv)[:, 1]
            evaluated = len(model.evals_result_['validation']['auc'])
            inner[name] = {'auc': float(roc_auc_score(y.iloc[valid], pred)),
                           'best_iteration': int(model.best_iteration_), 'evaluated_rounds': evaluated,
                           'hit_round_cap': evaluated >= config.max_rounds}
            if inner[name]['hit_round_cap']:
                raise ValueError('Inner model hit round cap; no outer fitting performed')
            predictions[name] = pred
            del model, xf, xv
            gc.collect()
        variant, rounds = select_variant(inner, variants, protocol)
        inner_path = output / f'inner_{fold}.npz'
        write_npz(inner_path, fit_indices=fit, valid_indices=valid, **predictions)
        lock = {'fold': fold, 'te_seed': te_seed, 'inner': inner, 'selected_variant': variant, 'selected_rounds': rounds,
                'inner_prediction_sha256': fingerprint(inner_path), 'selection_scope': 'inner development only',
                'outer_labels_used': False, 'sealed_labels_used': False, 'leaderboard_used': False}
        write_json(output / f'lock_{fold}.json', lock)
        outer_predictions = {}
        for name in dict.fromkeys(('raw', variant)):
            print(f'Fold {fold}: fixed outer LightGBM {name}.', flush=True)
            xf, xv, _ = distance_te_features(train.iloc[outer_fit], train.iloc[outer_valid], empty, name, y.iloc[outer_fit], te_seed)
            model = fit_fixed(xf, y.iloc[outer_fit], config, inner[name]['best_iteration'])
            outer_predictions[name] = model.predict_proba(xv)[:, 1]
            del model, xf, xv
            gc.collect()
        raw, selected = outer_predictions['raw'], outer_predictions[variant]
        auc = [float(roc_auc_score(y.iloc[outer_valid], pred)) for pred in (raw, selected)]
        binary = output / f'fold_{fold}.npz'
        write_npz(binary, valid_indices=outer_valid, raw_pred=raw, selected_pred=selected)
        meta = dict(lock, raw_auc=auc[0], selected_auc=auc[1], delta=auc[1] - auc[0],
                    prediction_sha256=fingerprint(binary), lock_sha256=fingerprint(output / f'lock_{fold}.json'),
                    seconds=time.perf_counter() - fold_started)
        write_json(output / f'fold_{fold}.json', meta)
        print(f'Fold {fold}: raw={auc[0]:.9f}, selected={auc[1]:.9f}, delta={auc[1]-auc[0]:+.9f}; '
              f"{meta['seconds']:.1f}s", flush=True)
    oof, metrics = np.full((len(y), 2), np.nan), []
    for fold, (_, indices) in enumerate(splits):
        cached = checked_fold(output, fold, indices)
        if cached is not None:
            oof[indices, 0], oof[indices, 1], meta = cached
            metrics.append(meta)
    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    auc = [float(roc_auc_score(y[measured], pred)) for pred in oof[measured].T]
    summary = {'status': 'complete' if complete else 'partial', 'folds': metrics,
               'completed_folds': len(metrics), 'n_splits': config.n_splits, 'device': 'cpu',
               'raw_nested_oof_auc': auc[0] if complete else None,
               'selected_nested_oof_auc': auc[1] if complete else None,
               'partial_auc': None if complete else {'raw': auc[0], 'selected': auc[1]},
               'pooled_delta': auc[1] - auc[0] if complete else None,
               'fold_wins': sum(m['delta'] > 0 for m in metrics),
               'fold_losses': sum(m['delta'] < 0 for m in metrics),
               'fold_ties': sum(m['delta'] == 0 for m in metrics),
               'current_invocation_seconds': time.perf_counter() - started,
               'sum_fold_seconds': sum(m['seconds'] for m in metrics),
               'sealed_evaluated': False, 'submission_written': False,
               'note': 'LightGBM component comparison only; full-ensemble gain is unmeasured. '
                       'Distance TE training rows use five label-independent cross-fitting folds; '
                       'validation encodings use current fit labels only. Smoothing=100 is frozen. '
                       'Two variants and their feature definitions are frozen before fitting. Inner labels '
                       'select representation and rounds; outer labels only score fixed fits. Pilot is for '
                       'convergence/runtime, not elimination. Do not retune from outer/leaderboard scores. '
                       'Previously inspected rows; no zero historical selection-bias claim.'}
    write_npz(output / 'predictions.npz', ids=train['id'].to_numpy(), y=y.to_numpy(), fold_id=fold_id,
              raw_oof=oof[:, 0], selected_oof=oof[:, 1])
    write_json(output / 'summary.json', summary)
    print(f"Status={summary['status']}; LightGBM feature delta={summary['pooled_delta']}", flush=True)
    return summary
