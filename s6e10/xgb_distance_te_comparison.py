"""Frozen CPU XGBoost distance-TE comparison with checked raw-OOF reuse."""
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .diagnostics import CAT_EXPERIMENT, load_checked_oof
from .diversity import (fit_xgb, source_fingerprint as base_source, xgb_parameters, xgb_predict)
from .distance_te_features import SMOOTHING, TE_FOLDS, VARIANTS, distance_te_features
from .feature_comparison import checked_fold, select_variant
from .models import BaselineConfig
from .nested import (SelectionProtocol, inner_split,
                     runtime_versions, sealed_split)
from .split import make_splits


def load_raw_reference(data, run, config, protocol, train, y, fold_id):
    """Return checked inner/outer raw controls; an invalid explicit source never refits."""
    if run is None:
        return {}, {}
    rows, reference_y, reference_fold, pred, _, producer, identity = load_checked_oof(data, run)
    base = Path(run) / 'base' if producer['experiment'] == CAT_EXPERIMENT else Path(run)
    manifest = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))
    expected_protocol = {k: v for k, v in protocol.to_dict().items() if k not in ('candidates', 'tie_break')}
    versions = dict(runtime_versions(), xgboost=xgb.__version__)
    if (manifest['config'] != config.to_dict() or manifest['selection_protocol'] != expected_protocol
            or manifest['xgb_parameters'] != xgb_parameters(config)
            or any(manifest['versions'].get(k) != v for k, v in versions.items())
            or not np.array_equal(rows['id'], train['id']) or not np.array_equal(reference_y, y)
            or not np.array_equal(reference_fold, fold_id)):
        raise ValueError('Raw XGBoost reference config/runtime/split/model identity differs. No training started.')
    cached = {}
    for fold in range(config.n_splits):
        _, valid = inner_split(np.flatnonzero(fold_id != fold), y, fold, protocol)
        block = json.loads((base / f'lock_{fold}.json').read_text(encoding='utf-8'))
        best, evaluated = block['xgb_rounds'], block['xgb_evaluated_rounds']
        if type(best) is not int or type(evaluated) is not int or not 1 <= best <= evaluated < config.max_rounds:
            raise ValueError('Raw XGBoost reference rounds invalid or capped. No training started.')
        with np.load(base / f'inner_{fold}.npz', allow_pickle=False) as a:
            # The checked producer stores inner-valid indices; fit is reconstructed
            # by its source-verified split rule, not a field in its legacy NPZ.
            if not np.array_equal(a['valid_indices'], valid):
                raise ValueError('Raw XGBoost reference inner indices differ. No training started.')
            inner = a['xgb_pred'].copy()
        cached[fold] = {'inner': inner, 'outer': pred[fold_id == fold, 1].astype(inner.dtype),
                        'info': {'auc': float(roc_auc_score(y.iloc[valid], inner)),
                                 'best_iteration': best, 'evaluated_rounds': evaluated,
                                 'hit_round_cap': False}}
    print('Checked raw XGBoost reference:', run, flush=True)
    return cached, identity


def source_fingerprint():
    h = hashlib.sha256(base_source().encode())
    for name in ('distance_te_features.py', 'xgb_distance_te_comparison.py', 'feature_comparison.py', 'diagnostics.py', 'oof_outputs.py'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def run_xgb_distance_te(data, output, config=None, protocol=None, folds=None, prior_run=None):
    variants = VARIANTS
    experiment = 'cpu_xgb_distance_target_encoding_nested_v1'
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
    output = Path(output).resolve()
    for source in (Path(data).resolve(), *([Path(prior_run).resolve()] if prior_run is not None else [])):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Comparison output must be separate from competition Input and raw reference.')
    started = time.perf_counter()
    train, test, _, y, hashes = load_data(data)
    ids = train['id'].to_numpy()
    development, sealed = sealed_split(y, protocol)
    train = train.iloc[development].reset_index(drop=True)
    y = y.iloc[development].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    raw_cache, reference_identity = load_raw_reference(data, prior_run, config, protocol, train, y, fold_id)
    ensure_manifest(output, {
        'schema_version': 1, 'experiment': experiment,
        'input_sha256': hashes, 'source_sha256': source_sha256,
        'split_sha256': hashlib.sha256(ids.tobytes() + development.tobytes() + sealed.tobytes() + fold_id.tobytes()).hexdigest(),
        'config': config.to_dict(), 'versions': dict(runtime_versions(), xgboost=xgb.__version__),
        'model_parameters': xgb_parameters(config), 'raw_reference_artifact_sha256': reference_identity, 'feature_definition': definition,
        'protocol': {k: v for k, v in protocol.to_dict().items() if k not in ('candidates', 'tie_break')},
        'candidates': list(variants), 'tie_break': 'raw for tied or small inner gains',
        'scope': 'XGBoost component only', 'ensemble_weights_changed': False,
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
            if name == 'raw' and raw_cache:
                inner[name], predictions[name] = raw_cache[fold]['info'], raw_cache[fold]['inner']
                print(f'Fold {fold}: reuse checked raw inner XGBoost.', flush=True)
                continue
            print(f'Fold {fold}: inner CPU XGBoost {name}.', flush=True)
            xf, xv, _ = distance_te_features(train.iloc[fit], train.iloc[valid], empty, name, y.iloc[fit], te_seed)
            model = fit_xgb(xf, y.iloc[fit], config, xv, y.iloc[valid])
            pred = xgb_predict(model, xv)
            evaluated = len(model.evals_result()['validation_0']['auc'])
            inner[name] = {'auc': float(roc_auc_score(y.iloc[valid], pred)),
                           'best_iteration': int(model.best_iteration) + 1, 'evaluated_rounds': evaluated,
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
            if name == 'raw' and raw_cache:
                outer_predictions[name] = raw_cache[fold]['outer']
                print(f'Fold {fold}: reuse checked raw outer XGBoost.', flush=True)
                continue
            print(f'Fold {fold}: fixed outer CPU XGBoost {name}.', flush=True)
            xf, xv, _ = distance_te_features(train.iloc[outer_fit], train.iloc[outer_valid], empty, name, y.iloc[outer_fit], te_seed)
            model = fit_xgb(xf, y.iloc[outer_fit], config, rounds=inner[name]['best_iteration'])
            outer_predictions[name] = xgb_predict(model, xv)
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
               'raw_reference_reused': bool(raw_cache), 'raw_reference_artifact_sha256': reference_identity,
               'note': 'XGBoost component comparison only; full-ensemble gain is unmeasured. '
                       'Distance TE training rows use five label-independent cross-fitting folds; '
                       'validation encodings use current fit labels only. Smoothing=100 is frozen. '
                       'Two variants and their feature definitions are frozen before fitting. Inner labels '
                       'select representation and rounds; outer labels only score fixed fits. Pilot is for '
                       'convergence/runtime, not elimination. Do not retune from outer/leaderboard scores. '
                       'Previously inspected rows; no zero historical selection-bias claim. '
                       'Checked raw stage05/13 predictions are reused only when data, code, runtime, '
                       'config, splits, inner indices and rounds agree; invalid references stop before fitting.'}
    write_npz(output / 'predictions.npz', ids=train['id'].to_numpy(), y=y.to_numpy(), fold_id=fold_id,
              raw_oof=oof[:, 0], selected_oof=oof[:, 1])
    write_json(output / 'summary.json', summary)
    print(f"Status={summary['status']}; XGBoost feature delta={summary['pooled_delta']}", flush=True)
    return summary
