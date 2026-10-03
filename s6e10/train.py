"""Fixed CPU LightGBM baseline with resumable fold predictions."""
from __future__ import annotations

import argparse
import gc
import hashlib
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, load_fold, save_fold, write_json, write_npz
from .audit import FEATURES, TARGET
from .data import load_data
from .features import raw_features
from .models import BaselineConfig, fit_baseline, model_parameters
from .split import make_splits


def code_fingerprint():
    root = Path(__file__).parent
    h = hashlib.sha256()
    for name in ('audit.py', 'data.py', 'split.py', 'features.py', 'models.py', 'artifacts.py', 'train.py'):
        h.update(name.encode())
        # Git's CRLF conversion must not invalidate identical Windows/Linux source.
        h.update((root / name).read_text(encoding='utf-8').replace('\r\n', '\n').encode())
    return h.hexdigest()


def run_training(data, output, config=None, folds=None, submission=None):
    config = config or BaselineConfig()
    output = Path(output)
    chosen = list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen)) != len(chosen) or any(f < 0 or f >= config.n_splits for f in chosen):
        raise ValueError('Select distinct fold indices within n_splits')
    started = time.perf_counter()
    train, test, sample, y, hashes = load_data(data)
    splits, fold_id = make_splits(y, config.n_splits, config.seed)
    manifest = {
        'schema_version': 1, 'input_sha256': hashes, 'code_sha256': code_fingerprint(),
        'config': config.to_dict(), 'model_parameters': model_parameters(config),
        'features': FEATURES, 'excluded': ['id'], 'target_positive': 'True',
        'feature_variant': 'raw', 'category_fit_scope': 'outer training fold only',
        'original_rows_added': False,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'pandas': pd.__version__, 'lightgbm': lgb.__version__,
                     'sklearn': sklearn.__version__, 'scipy': scipy.__version__,
                     'platform': platform.system()},
    }
    ensure_manifest(output, manifest)
    write_npz(output / 'split.npz', ids=train['id'].to_numpy(), fold_id=fold_id)
    for fold in chosen:
        fit_indices, valid_indices = splits[fold]
        cached = load_fold(output, fold, valid_indices, len(test))
        if cached is not None:
            print(f"Fold {fold}: reuse cached AUC={cached[2]['auc']:.9f}", flush=True)
            continue
        fold_started = time.perf_counter()
        print(f'Fold {fold}: CPU training, {len(fit_indices):,}/{len(valid_indices):,} fit/valid rows', flush=True)
        xfit, xvalid, xtest = raw_features(train.iloc[fit_indices], train.iloc[valid_indices], test)
        model = fit_baseline(xfit, y.iloc[fit_indices], xvalid, y.iloc[valid_indices], config)
        if not np.array_equal(model.classes_, [0, 1]):
            raise ValueError('Unexpected model class polarity')
        valid_pred = model.predict_proba(xvalid, num_iteration=model.best_iteration_)[:, 1]
        test_pred = model.predict_proba(xtest, num_iteration=model.best_iteration_)[:, 1]
        rounds = len(model.evals_result_['validation']['auc'])
        hit_cap = rounds >= config.max_rounds
        metrics = {
            'fold': fold, 'train_rows': len(fit_indices), 'valid_rows': len(valid_indices),
            'auc': float(roc_auc_score(y.iloc[valid_indices], valid_pred)),
            'best_iteration': int(model.best_iteration_), 'evaluated_rounds': rounds,
            'hit_round_cap': hit_cap,
            'early_stopped': rounds < config.max_rounds,
            'seconds': time.perf_counter() - fold_started,
            'gain_importance': dict(zip(FEATURES, model.booster_.feature_importance('gain').tolist())),
        }
        save_fold(output, fold, valid_indices, valid_pred, test_pred, metrics)
        print(f"Fold {fold}: AUC={metrics['auc']:.9f}; best={metrics['best_iteration']}; "
              f"rounds={rounds}; {metrics['seconds']:.1f}s; hit_cap={hit_cap}", flush=True)
        if hit_cap:
            print('WARNING: round cap reached. Do not infer sufficient training from this run.', flush=True)
        del model, xfit, xvalid, xtest
        gc.collect()

    oof = np.full(len(train), np.nan, dtype=np.float64)
    test_predictions, fold_metrics = [], []
    for fold, (_, valid_indices) in enumerate(splits):
        cached = load_fold(output, fold, valid_indices, len(test))
        if cached is None:
            continue
        oof[valid_indices], predictions, metrics = cached
        test_predictions.append(predictions)
        fold_metrics.append(metrics)
    complete = bool(np.isfinite(oof).all())
    measured = np.isfinite(oof)
    summary = {
        'status': 'complete' if complete else 'partial', 'feature_variant': 'raw',
        'completed_folds': len(fold_metrics), 'n_splits': config.n_splits,
        'train_rows': len(train), 'test_rows': len(test),
        'folds': fold_metrics,
        'pooled_oof_auc': float(roc_auc_score(y, oof)) if complete else None,
        'partial_validation_auc': float(roc_auc_score(y[measured], oof[measured])) if not complete else None,
        'fold_auc_mean': float(np.mean([m['auc'] for m in fold_metrics])),
        'fold_auc_std': float(np.std([m['auc'] for m in fold_metrics], ddof=1)) if len(fold_metrics) > 1 else None,
        'sum_fold_seconds': float(sum(m['seconds'] for m in fold_metrics)),
        'current_invocation_seconds': time.perf_counter() - started,
        'any_round_cap_hit': any(m['hit_round_cap'] for m in fold_metrics),
        'public_lb': None, 'device': 'cpu', 'submission_written': False,
        'note': 'Validation folds are used for early stopping. Partial validation is not full OOF. No leaderboard feedback used.',
    }
    if complete:
        average = np.mean(test_predictions, axis=0)
        write_npz(output / 'predictions.npz', ids=train['id'].to_numpy(), y=y.to_numpy(),
                  oof=oof, fold_id=fold_id, test_ids=test['id'].to_numpy(), test_pred=average)
        if submission is not None:
            dest = Path(submission)
            dest.parent.mkdir(parents=True, exist_ok=True)
            frame = sample.copy()
            frame[TARGET] = average
            frame.to_csv(dest, index=False)
            summary['submission_written'] = True
    elif submission is not None:
        print('Partial run: no submission written. Complete all folds first.', flush=True)
    write_json(output / 'summary.json', summary)
    print(f"Status={summary['status']}; complete folds={len(fold_metrics)}/{config.n_splits}; "
          f"pooled OOF={summary['pooled_oof_auc']}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/lgb_raw_seed42'))
    parser.add_argument('--folds', type=int, nargs='+')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-rounds', type=int, default=5000)
    parser.add_argument('--early-stopping', type=int, default=100)
    parser.add_argument('--submission', type=Path)
    args = parser.parse_args()
    config = BaselineConfig(threads=args.threads, max_rounds=args.max_rounds,
                            early_stopping=args.early_stopping)
    run_training(args.data, args.output, config, args.folds, args.submission)


if __name__ == '__main__':
    main()
