"""Evaluate a frozen rating-selection procedure on outer folds, without outer early stopping."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .models import BaselineConfig, fit_baseline, model_parameters
from .rating_features import VARIANTS, rating_features
from .split import make_splits
from .train import code_fingerprint


@dataclass(frozen=True)
class SelectionProtocol:
    sealed_seed: int = 3407
    sealed_fraction: float = 0.2
    outer_seed: int = 2026
    inner_seed: int = 104729
    inner_valid_fraction: float = 0.2
    min_inner_gain: float = 0.00005

    def __post_init__(self):
        if not 0 < self.sealed_fraction < 1 or not 0 < self.inner_valid_fraction < 1 or self.min_inner_gain < 0:
            raise ValueError('Invalid frozen selection protocol')

    def to_dict(self):
        return dict(asdict(self), candidates=list(VARIANTS),
                    tie_break='prefer raw, then fixed candidate order',
                    outer_early_stopping=False, leaderboard_used=False)


def experiment_fingerprint():
    h = hashlib.sha256(code_fingerprint().encode())
    for name in ('rating_features.py', 'nested.py', 'sealed.py'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def runtime_versions():
    return {'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'lightgbm': lgb.__version__,
            'sklearn': sklearn.__version__, 'scipy': scipy.__version__,
            'platform': platform.system()}


def sealed_split(y, protocol):
    development, sealed = train_test_split(np.arange(len(y)), test_size=protocol.sealed_fraction,
                                           random_state=protocol.sealed_seed, stratify=y)
    return np.sort(development), np.sort(sealed)


def inner_split(outer_fit, y, fold, protocol):
    fit, valid = train_test_split(outer_fit, test_size=protocol.inner_valid_fraction,
                                 random_state=protocol.inner_seed + fold,
                                 stratify=y.iloc[outer_fit])
    return np.sort(fit), np.sort(valid)


def select_candidate(inner, protocol):
    if set(inner) != set(VARIANTS):
        raise ValueError('Exactly the frozen three candidates are required')
    if any(not np.isfinite(m['auc']) or m['hit_round_cap'] for m in inner.values()):
        raise ValueError('Inner fit invalid or reached round cap; no outer evaluation performed')
    chosen = max(VARIANTS, key=lambda name: inner[name]['auc'])
    if inner[chosen]['auc'] - inner['raw']['auc'] <= protocol.min_inner_gain:
        chosen = 'raw'
    return chosen, int(inner[chosen]['best_iteration'])


def fit_fixed(xfit, yfit, config, rounds):
    if not 1 <= rounds <= config.max_rounds:
        raise ValueError('Invalid inner-selected iteration count')
    parameters = model_parameters(config)
    parameters['n_estimators'] = rounds
    model = lgb.LGBMClassifier(**parameters)
    # The outer validation labels never enter fit or an early-stopping callback.
    model.fit(xfit, yfit)
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('Unexpected class polarity')
    return model


def cached_fold(output, fold, indices):
    metadata, binary = output / f'fold_{fold}.json', output / f'fold_{fold}.npz'
    if not metadata.is_file():
        return None
    meta = json.loads(metadata.read_text(encoding='utf-8'))
    if not binary.is_file() or fingerprint(binary) != meta['prediction_sha256']:
        raise ValueError(f'Corrupt nested fold {fold}')
    with np.load(binary, allow_pickle=False) as arrays:
        if not np.array_equal(arrays['valid_indices'], indices):
            raise ValueError('Nested validation indices differ')
        raw, selected = arrays['raw_pred'].copy(), arrays['selected_pred'].copy()
    for pred in (raw, selected):
        if pred.shape != (len(indices),) or not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
            raise ValueError('Invalid nested predictions')
    return raw, selected, meta


def run_nested(data, output, config=None, protocol=None, folds=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    chosen_folds = list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen_folds or len(set(chosen_folds)) != len(chosen_folds) or any(
            f < 0 or f >= config.n_splits for f in chosen_folds):
        raise ValueError('Select distinct valid outer folds')
    started = time.perf_counter()
    train, test, _, y, hashes = load_data(data)
    all_ids = train['id'].to_numpy()
    development, sealed = sealed_split(y, protocol)
    train = train.iloc[development].reset_index(drop=True)
    y = y.iloc[development].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    output = Path(output)
    manifest = {
        'schema_version': 1, 'input_sha256': hashes,
        'code_sha256': experiment_fingerprint(), 'config': config.to_dict(),
        'model_parameters': model_parameters(config), 'protocol': protocol.to_dict(),
        'target_positive': 'True', 'excluded': ['id'], 'original_rows_added': False,
        'versions': runtime_versions(),
    }
    # The protocol is committed before any candidate fit; changes cannot reuse this run.
    ensure_manifest(output, manifest)
    split_path = output / 'split.npz'
    if split_path.is_file():
        with np.load(split_path, allow_pickle=False) as saved:
            if not (np.array_equal(saved['development'], development)
                    and np.array_equal(saved['sealed'], sealed)
                    and np.array_equal(saved['ids'], all_ids)):
                raise ValueError('Sealed split differs from frozen protocol')
    else:
        write_npz(split_path, ids=all_ids, development=development, sealed=sealed)
    empty_test = test.iloc[:0]
    for fold in chosen_folds:
        outer_fit, outer_valid = splits[fold]
        if cached_fold(output, fold, outer_valid) is not None:
            print(f'Outer fold {fold}: reuse checked predictions', flush=True)
            continue
        fold_started = time.perf_counter()
        inner_fit, inner_valid = inner_split(outer_fit, y, fold, protocol)
        inner = {}
        for variant in VARIANTS:
            print(f'Outer fold {fold}: inner comparison {variant}', flush=True)
            xfit, xvalid, _ = rating_features(train.iloc[inner_fit], train.iloc[inner_valid], empty_test, variant)
            model = fit_baseline(xfit, y.iloc[inner_fit], xvalid, y.iloc[inner_valid], config)
            if not np.array_equal(model.classes_, [0, 1]):
                raise ValueError('Unexpected class polarity')
            rounds = len(model.evals_result_['validation']['auc'])
            inner[variant] = {'auc': float(roc_auc_score(y.iloc[inner_valid], model.predict_proba(xvalid)[:, 1])),
                              'best_iteration': int(model.best_iteration_),
                              'evaluated_rounds': rounds, 'hit_round_cap': rounds >= config.max_rounds}
            del model, xfit, xvalid
            gc.collect()
        variant, rounds = select_candidate(inner, protocol)
        print(f'Outer fold {fold}: frozen selection {variant}, {rounds} rounds', flush=True)
        outer_predictions = {}
        for name in dict.fromkeys(('raw', variant)):
            xfit, xvalid, _ = rating_features(train.iloc[outer_fit], train.iloc[outer_valid], empty_test, name)
            model = fit_fixed(xfit, y.iloc[outer_fit], config, inner[name]['best_iteration'])
            if not np.array_equal(model.classes_, [0, 1]):
                raise ValueError('Unexpected class polarity')
            outer_predictions[name] = model.predict_proba(xvalid)[:, 1]
            del model, xfit, xvalid
            gc.collect()
        raw_pred, selected_pred = outer_predictions['raw'], outer_predictions[variant]
        raw_auc = float(roc_auc_score(y.iloc[outer_valid], raw_pred))
        selected_auc = float(roc_auc_score(y.iloc[outer_valid], selected_pred))
        meta = {'fold': fold, 'inner': inner, 'selected_variant': variant,
                'selected_rounds': rounds, 'outer_fit_rows': len(outer_fit),
                'outer_valid_rows': len(outer_valid), 'raw_auc': raw_auc,
                'selected_auc': selected_auc, 'delta': selected_auc - raw_auc,
                'seconds': time.perf_counter() - fold_started}
        binary = output / f'fold_{fold}.npz'
        write_npz(binary, valid_indices=outer_valid, raw_pred=raw_pred, selected_pred=selected_pred)
        meta['prediction_sha256'] = fingerprint(binary)
        write_json(output / f'fold_{fold}.json', meta)
        print(f"Outer fold {fold}: raw={raw_auc:.9f}, selected={selected_auc:.9f}, "
              f"delta={meta['delta']:+.9f}, {meta['seconds']:.1f}s", flush=True)
    raw_oof = np.full(len(y), np.nan)
    selected_oof = np.full(len(y), np.nan)
    metrics = []
    for fold, (_, indices) in enumerate(splits):
        cached = cached_fold(output, fold, indices)
        if cached is not None:
            raw_oof[indices], selected_oof[indices], meta = cached
            metrics.append(meta)
    complete = bool(np.isfinite(selected_oof).all())
    measured = np.isfinite(selected_oof)
    summary = {
        'status': 'complete' if complete else 'partial', 'protocol': protocol.to_dict(),
        'completed_folds': len(metrics), 'n_splits': config.n_splits, 'folds': metrics,
        'development_rows': len(development), 'sealed_rows': len(sealed), 'sealed_evaluated': False,
        'raw_nested_oof_auc': float(roc_auc_score(y, raw_oof)) if complete else None,
        'selected_nested_oof_auc': float(roc_auc_score(y, selected_oof)) if complete else None,
        'partial_raw_auc': float(roc_auc_score(y[measured], raw_oof[measured])) if not complete else None,
        'partial_selected_auc': float(roc_auc_score(y[measured], selected_oof[measured])) if not complete else None,
        'fold_wins': sum(m['delta'] > 0 for m in metrics),
        'fold_losses': sum(m['delta'] < 0 for m in metrics),
        'fold_ties': sum(m['delta'] == 0 for m in metrics),
        'sum_fold_seconds': sum(m['seconds'] for m in metrics),
        'current_invocation_seconds': time.perf_counter() - started,
        'device': 'cpu', 'submission_written': False, 'public_lb': None,
        'note': 'Sealed rows are excluded from all candidate fitting and selection. Outer development labels '
                'are used only for scoring. These rows were previously reviewed in baseline OOF; '
                'another split is a robustness check, not a fresh independent dataset. '
                'Do not retune the protocol from outer results. No generalization guarantee or zero-bias claim.',
    }
    summary['pooled_delta'] = (summary['selected_nested_oof_auc'] - summary['raw_nested_oof_auc']
                               if complete else None)
    write_npz(output / 'predictions.npz', ids=train['id'].to_numpy(), y=y.to_numpy(),
              fold_id=fold_id, raw_oof=raw_oof, selected_oof=selected_oof)
    write_json(output / 'summary.json', summary)
    print(f"Nested status={summary['status']}, pooled delta={summary['pooled_delta']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/nested_ratings_v1'))
    parser.add_argument('--folds', type=int, nargs='+')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    run_nested(args.data, args.output, BaselineConfig(threads=args.threads), folds=args.folds)


if __name__ == '__main__':
    main()
