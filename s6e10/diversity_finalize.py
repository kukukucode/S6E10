"""Lock the CPU blend on development only, then predict with fixed five-fold fits."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import TARGET, fingerprint
from .data import load_data
from .diversity import WEIGHTS, choose_weight, fit_xgb, source_fingerprint, xgb_parameters, xgb_predict
from .features import raw_features
from .models import BaselineConfig, fit_baseline, model_parameters
from .nested import SelectionProtocol, fit_fixed, inner_split, runtime_versions, sealed_split
from .split import make_splits


def finalize_source_fingerprint():
    h = hashlib.sha256(source_fingerprint().encode())
    h.update(Path(__file__).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def valid_prediction(pred, rows):
    if (pred.shape != (rows,) or not np.isfinite(pred).all()
            or ((pred < 0) | (pred > 1)).any()):
        raise ValueError('Invalid finalization predictions')


def checked_lock(output, y, fit, valid, config, protocol):
    lock_path, binary = output / 'selection.json', output / 'selection_predictions.npz'
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if lock['manifest_sha256'] != fingerprint(output / 'manifest.json'):
        raise ValueError('Selection/manifest identity differs')
    if not binary.is_file() or fingerprint(binary) != lock['prediction_sha256']:
        raise ValueError('Corrupt inner selection predictions')
    with np.load(binary, allow_pickle=False) as a:
        if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], valid)):
            raise ValueError('Inner selection partition differs')
        lgb_pred, xgb_pred = a['lgb_pred'].copy(), a['xgb_pred'].copy()
    for pred in (lgb_pred, xgb_pred):
        valid_prediction(pred, len(valid))
    weight, scores = choose_weight(y.iloc[valid], lgb_pred, xgb_pred, protocol.min_inner_gain)
    if lock['xgb_weight'] != weight or lock['inner_auc'] != scores:
        raise ValueError('Selection differs from the frozen inner rule')
    for family in ('lgb', 'xgb'):
        if not 1 <= lock[f'{family}_rounds'] <= lock[f'{family}_evaluated_rounds'] < config.max_rounds:
            raise ValueError('Invalid locked iteration count or round cap')
    if any(lock[key] for key in ('outer_scores_used', 'sealed_scores_used', 'leaderboard_used')):
        raise ValueError('Selection scope differs')
    state = output / 'finalization_state.json'
    if state.is_file() and json.loads(state.read_text(encoding='utf-8'))['selection_sha256'] != fingerprint(lock_path):
        raise ValueError('Selection changed after finalization began')
    return lock


def lock_from_development(train, test, y, development, output, config, protocol):
    fit, valid = inner_split(development, y, config.n_splits, protocol)
    if (output / 'selection.json').is_file():
        print('Reuse checked development lock.', flush=True)
        return checked_lock(output, y, fit, valid, config, protocol)
    if (output / 'finalization_state.json').exists():
        raise ValueError('Missing lock after finalization began')
    xf, xv, _ = raw_features(train.iloc[fit], train.iloc[valid], test.iloc[:0])
    print('Lock: fit LightGBM and CPU XGBoost on development inner split only.', flush=True)
    model = fit_baseline(xf, y.iloc[fit], xv, y.iloc[valid], config)
    lgb_pred = model.predict_proba(xv)[:, 1]
    lgb_rounds = int(model.best_iteration_)
    lgb_evaluated = len(model.evals_result_['validation']['auc'])
    del model
    model = fit_xgb(xf, y.iloc[fit], config, xv, y.iloc[valid])
    xgb_pred = xgb_predict(model, xv)
    xgb_rounds = int(model.best_iteration) + 1
    xgb_evaluated = len(model.evals_result()['validation_0']['auc'])
    for pred in (lgb_pred, xgb_pred):
        valid_prediction(pred, len(valid))
    if max(lgb_evaluated, xgb_evaluated) >= config.max_rounds:
        raise ValueError('Inner model hit round cap; no final fitting performed')
    weight, scores = choose_weight(y.iloc[valid], lgb_pred, xgb_pred, protocol.min_inner_gain)
    binary = output / 'selection_predictions.npz'
    write_npz(binary, fit_indices=fit, valid_indices=valid, lgb_pred=lgb_pred, xgb_pred=xgb_pred)
    lock = {'manifest_sha256': fingerprint(output / 'manifest.json'),
            'prediction_sha256': fingerprint(binary), 'xgb_weight': weight, 'inner_auc': scores,
            'lgb_rounds': lgb_rounds, 'xgb_rounds': xgb_rounds,
            'lgb_evaluated_rounds': lgb_evaluated, 'xgb_evaluated_rounds': xgb_evaluated,
            'selection_scope': 'single fixed development inner split only',
            'outer_scores_used': False, 'sealed_scores_used': False, 'leaderboard_used': False}
    write_json(output / 'selection.json', lock)
    del model, xf, xv
    gc.collect()
    return checked_lock(output, y, fit, valid, config, protocol)


def run_finalize(data, output, submission, config=None, protocol=None, expected_hashes=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    started = time.perf_counter()
    train, test, sample, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data differs from the compared dataset')
    development, sealed = sealed_split(y, protocol)
    splits, fold_id = make_splits(y, config.n_splits, config.seed)
    partition = hashlib.sha256(development.tobytes() + sealed.tobytes()
                               + train['id'].to_numpy().tobytes() + fold_id.tobytes()).hexdigest()
    output = Path(output)
    ensure_manifest(output, {
        'schema_version': 1, 'experiment': 'cpu_raw_blend_finalize_v1',
        'input_sha256': hashes, 'source_sha256': finalize_source_fingerprint(),
        'config': config.to_dict(), 'split_sha256': partition,
        'versions': dict(runtime_versions(), xgboost=xgb.__version__),
        'selection_protocol': {k: v for k, v in protocol.to_dict().items()
                               if k not in ('candidates', 'tie_break')},
        'feature_variant': 'raw', 'weight_grid': list(WEIGHTS),
        'lgb_parameters': model_parameters(config), 'xgb_parameters': xgb_parameters(config),
        'final_early_stopping': False, 'sealed_evaluated': False,
        'outer_scores_used_for_selection': False, 'original_rows_added': False,
    })
    lock = lock_from_development(train, test, y, development, output, config, protocol)
    selection_sha = fingerprint(output / 'selection.json')
    write_json(output / 'finalization_state.json', {'selection_sha256': selection_sha})
    print(f"Locked XGBoost weight={lock['xgb_weight']}; LGB/XGB rounds="
          f"{lock['lgb_rounds']}/{lock['xgb_rounds']}. Sealed labels were not scored.", flush=True)
    predictions, metrics = [], []
    for fold, (fit, valid) in enumerate(splits):
        meta_path, binary = output / f'final_fold_{fold}.json', output / f'final_fold_{fold}.npz'
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if (meta['selection_sha256'] != selection_sha or not binary.is_file()
                    or fingerprint(binary) != meta['prediction_sha256']):
                raise ValueError('Final fold cache identity differs')
            with np.load(binary, allow_pickle=False) as a:
                if not (np.array_equal(a['valid_indices'], valid)
                        and np.array_equal(a['test_ids'], test['id'].to_numpy())):
                    raise ValueError('Final fold row identity differs')
                pred = a['test_pred'].copy()
            print(f'Final fold {fold}: reuse checked predictions.', flush=True)
        else:
            fold_started = time.perf_counter()
            print(f'Final fold {fold}: fixed CPU fits on {len(fit):,} rows.', flush=True)
            # Final validation labels are not supplied to either model or scored.
            xf, _, xt = raw_features(train.iloc[fit], train.iloc[valid], test)
            weight = lock['xgb_weight']
            pred = np.zeros(len(test), dtype=np.float64)
            if weight < 1:
                model = fit_fixed(xf, y.iloc[fit], config, lock['lgb_rounds'])
                pred += (1 - weight) * model.predict_proba(xt)[:, 1]
                del model
            if weight > 0:
                model = fit_xgb(xf, y.iloc[fit], config, rounds=lock['xgb_rounds'])
                pred += weight * xgb_predict(model, xt)
                del model
            valid_prediction(pred, len(test))
            write_npz(binary, valid_indices=valid, test_ids=test['id'].to_numpy(), test_pred=pred)
            meta = {'fold': fold, 'selection_sha256': selection_sha,
                    'prediction_sha256': fingerprint(binary),
                    'fit_rows': len(fit), 'seconds': time.perf_counter() - fold_started}
            write_json(meta_path, meta)
            del xf, xt
            gc.collect()
            print(f"Final fold {fold}: complete, {meta['seconds']:.1f}s.", flush=True)
        valid_prediction(pred, len(test))
        predictions.append(pred)
        metrics.append(meta)
    sample[TARGET] = np.mean(predictions, axis=0)
    submission = Path(submission)
    submission.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(submission, index=False)
    summary = {'status': 'complete', 'submission_sha256': fingerprint(submission),
               'selection_sha256': selection_sha, 'xgb_weight': lock['xgb_weight'],
               'lgb_rounds': lock['lgb_rounds'], 'xgb_rounds': lock['xgb_rounds'],
               'folds': metrics, 'submission_rows': len(sample), 'device': 'cpu',
               'current_invocation_seconds': time.perf_counter() - started,
               'sealed_evaluated': False, 'final_oof_auc': None, 'public_lb': None,
               'note': 'Final weight/iterations use development inner labels only; no outer AUC '
                       'or averaged outer weights used for selection. All training rows participate '
                       'in fixed final fold fitting. Previously reviewed sealed rows are not rescored. '
                       'Historical feature/model selection remains exploratory; no zero-bias claim.'}
    write_json(output / 'final_summary.json', summary)
    print(f'Submission written: {submission}; SHA256={summary["submission_sha256"]}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/cpu_blend_finalize_v1'))
    parser.add_argument('--submission', type=Path, required=True)
    args = parser.parse_args()
    run_finalize(args.data, args.output, args.submission)


if __name__ == '__main__':
    main()
