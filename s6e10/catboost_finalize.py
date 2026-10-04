"""Lock the tested CatBoost addition on development, then fit fixed final folds."""
from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import catboost as cb
import numpy as np
import xgboost as xgb

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import TARGET, fingerprint
from .catboost_comparison import cat_parameters, cat_predict, fit_cat
from .data import load_data
from .diversity import WEIGHTS, choose_weight, fit_xgb, xgb_parameters, xgb_predict
from .diversity_finalize import finalize_source_fingerprint, valid_prediction
from .features import raw_features
from .models import BaselineConfig, fit_baseline, model_parameters
from .nested import SelectionProtocol, fit_fixed, inner_split, runtime_versions, sealed_split
from .split import make_splits


def source_fingerprint():
    h = hashlib.sha256(finalize_source_fingerprint().encode())
    for name in ('catboost_comparison.py', 'catboost_finalize.py'):
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def checked_selection(output, y, fit, valid, config, protocol):
    path, binary = output / 'selection.json', output / 'selection_predictions.npz'
    lock = json.loads(path.read_text(encoding='utf-8'))
    if lock['manifest_sha256'] != fingerprint(output / 'manifest.json'):
        raise ValueError('Selection/manifest identity differs')
    if not binary.is_file() or lock['prediction_sha256'] != fingerprint(binary):
        raise ValueError('Corrupt inner selection predictions')
    with np.load(binary, allow_pickle=False) as a:
        if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], valid)):
            raise ValueError('Inner selection partition differs')
        lgb, xgb_pred, cat = (a[k].copy() for k in ('lgb_pred', 'xgb_pred', 'cat_pred'))
    for pred in (lgb, xgb_pred, cat):
        valid_prediction(pred, len(valid))
    weight, scores = choose_weight(y.iloc[valid], lgb, xgb_pred, protocol.min_inner_gain)
    cat_weight, cat_scores = choose_weight(y.iloc[valid], (1 - weight) * lgb + weight * xgb_pred,
                                           cat, protocol.min_inner_gain)
    if (lock['xgb_weight'] != weight or lock['base_inner_auc'] != scores
            or lock['cat_weight'] != cat_weight or lock['cat_inner_auc'] != cat_scores):
        raise ValueError('Selection differs from the frozen inner rule')
    for family in ('lgb', 'xgb', 'cat'):
        if not 1 <= lock[f'{family}_rounds'] <= lock[f'{family}_evaluated_rounds'] < config.max_rounds:
            raise ValueError('Invalid locked iteration count or round cap')
    if any(lock[k] for k in ('outer_scores_used', 'sealed_scores_used', 'leaderboard_used')):
        raise ValueError('Selection scope differs')
    state = output / 'finalization_state.json'
    if state.is_file() and json.loads(state.read_text(encoding='utf-8'))['selection_sha256'] != fingerprint(path):
        raise ValueError('Selection changed after finalization began')
    return lock


def lock_selection(train, test, y, development, output, config, protocol):
    fit, valid = inner_split(development, y, config.n_splits, protocol)
    if (output / 'selection.json').is_file():
        print('Reuse checked development lock.', flush=True)
        return checked_selection(output, y, fit, valid, config, protocol)
    if (output / 'finalization_state.json').exists():
        raise ValueError('Missing lock after finalization began')
    xf, xv, _ = raw_features(train.iloc[fit], train.iloc[valid], test.iloc[:0])
    lock, predictions = {}, {}
    print('Lock: development inner LightGBM, XGBoost, then CPU CatBoost.', flush=True)
    for family in ('lgb', 'xgb', 'cat'):
        if family == 'lgb':
            model = fit_baseline(xf, y.iloc[fit], xv, y.iloc[valid], config)
            pred = model.predict_proba(xv)[:, 1]
            rounds = int(model.best_iteration_)
            evaluated = len(model.evals_result_['validation']['auc'])
        elif family == 'xgb':
            model = fit_xgb(xf, y.iloc[fit], config, xv, y.iloc[valid])
            pred = xgb_predict(model, xv)
            rounds = int(model.best_iteration) + 1
            evaluated = len(model.evals_result()['validation_0']['auc'])
        else:
            model = fit_cat(xf, y.iloc[fit], config, xv, y.iloc[valid])
            pred = cat_predict(model, xv)
            rounds = int(model.get_best_iteration()) + 1
            evaluated = len(model.get_evals_result()['validation']['AUC'])
        valid_prediction(pred, len(valid))
        if evaluated >= config.max_rounds or rounds < 1:
            raise ValueError('Inner model hit round cap; no final fitting performed')
        lock.update({f'{family}_rounds': rounds, f'{family}_evaluated_rounds': evaluated})
        predictions[f'{family}_pred'] = pred
        del model
        gc.collect()
    weight, scores = choose_weight(y.iloc[valid], predictions['lgb_pred'], predictions['xgb_pred'],
                                   protocol.min_inner_gain)
    base = (1 - weight) * predictions['lgb_pred'] + weight * predictions['xgb_pred']
    cat_weight, cat_scores = choose_weight(y.iloc[valid], base, predictions['cat_pred'], protocol.min_inner_gain)
    binary = output / 'selection_predictions.npz'
    write_npz(binary, fit_indices=fit, valid_indices=valid, **predictions)
    lock.update(manifest_sha256=fingerprint(output / 'manifest.json'),
                prediction_sha256=fingerprint(binary), xgb_weight=weight, cat_weight=cat_weight,
                base_inner_auc=scores, cat_inner_auc=cat_scores,
                selection_scope='single fixed development inner split only',
                outer_scores_used=False, sealed_scores_used=False, leaderboard_used=False)
    write_json(output / 'selection.json', lock)
    return checked_selection(output, y, fit, valid, config, protocol)


def checked_final_fold(output, fold, valid, test_ids, selection_sha):
    path, binary = output / f'final_fold_{fold}.json', output / f'final_fold_{fold}.npz'
    if not path.is_file():
        return None
    meta = json.loads(path.read_text(encoding='utf-8'))
    if (meta['selection_sha256'] != selection_sha or not binary.is_file()
            or meta['prediction_sha256'] != fingerprint(binary)):
        raise ValueError('Final fold cache identity differs')
    with np.load(binary, allow_pickle=False) as a:
        if not (np.array_equal(a['valid_indices'], valid) and np.array_equal(a['test_ids'], test_ids)):
            raise ValueError('Final fold row identity differs')
        base, combined = a['base_pred'].copy(), a['combined_pred'].copy()
    for pred in (base, combined):
        valid_prediction(pred, len(test_ids))
    return base, combined, meta


def run_cat_finalize(data, output, submission, config=None, protocol=None, expected_hashes=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    started = time.perf_counter()
    train, test, sample, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data differs from the compared dataset')
    development, sealed = sealed_split(y, protocol)
    splits, fold_id = make_splits(y, config.n_splits, config.seed)
    output = Path(output)
    ensure_manifest(output, {
        'schema_version': 1, 'experiment': 'cpu_catboost_addition_finalize_v1',
        'input_sha256': hashes, 'source_sha256': source_fingerprint(), 'config': config.to_dict(),
        'split_sha256': hashlib.sha256(development.tobytes() + sealed.tobytes()
                                      + train['id'].to_numpy().tobytes() + fold_id.tobytes()).hexdigest(),
        'versions': dict(runtime_versions(), xgboost=xgb.__version__, catboost=cb.__version__),
        'selection_protocol': {k: v for k, v in protocol.to_dict().items()
                               if k not in ('candidates', 'tie_break')},
        'base_weight_grid': list(WEIGHTS), 'cat_weight_grid': list(WEIGHTS),
        'lgb_parameters': model_parameters(config), 'xgb_parameters': xgb_parameters(config),
        'cat_parameters': cat_parameters(config), 'feature_variant': 'raw',
        'final_early_stopping': False, 'sealed_evaluated': False,
        'outer_scores_used_for_selection': False, 'original_rows_added': False,
    })
    lock = lock_selection(train, test, y, development, output, config, protocol)
    selection_sha = fingerprint(output / 'selection.json')
    write_json(output / 'finalization_state.json', {'selection_sha256': selection_sha})
    weight, cat_weight = lock['xgb_weight'], lock['cat_weight']
    print(f'Locked base XGB weight={weight}; CatBoost weight={cat_weight}. '
          'Final fits have no early stopping or validation scoring.', flush=True)
    base_predictions, combined_predictions, metrics = [], [], []
    for fold, (fit, valid) in enumerate(splits):
        cached = checked_final_fold(output, fold, valid, test['id'].to_numpy(), selection_sha)
        if cached is not None:
            base, combined, meta = cached
            print(f'Final fold {fold}: reuse checked predictions.', flush=True)
        else:
            fold_started = time.perf_counter()
            print(f'Final fold {fold}: fixed CPU fits on {len(fit):,} rows.', flush=True)
            # Validation labels are never fitted, scored or used for early stopping.
            xf, _, xt = raw_features(train.iloc[fit], train.iloc[:0], test)
            base = np.zeros(len(test), dtype=np.float64)
            if weight < 1:
                model = fit_fixed(xf, y.iloc[fit], config, lock['lgb_rounds'])
                base += (1 - weight) * model.predict_proba(xt)[:, 1]
                del model
            if weight > 0:
                model = fit_xgb(xf, y.iloc[fit], config, rounds=lock['xgb_rounds'])
                base += weight * xgb_predict(model, xt)
                del model
            combined = base.copy()
            if cat_weight > 0:
                model = fit_cat(xf, y.iloc[fit], config, rounds=lock['cat_rounds'])
                combined = (1 - cat_weight) * base + cat_weight * cat_predict(model, xt)
                del model
            for pred in (base, combined):
                valid_prediction(pred, len(test))
            binary = output / f'final_fold_{fold}.npz'
            write_npz(binary, valid_indices=valid, test_ids=test['id'].to_numpy(),
                      base_pred=base, combined_pred=combined)
            meta = {'fold': fold, 'selection_sha256': selection_sha,
                    'prediction_sha256': fingerprint(binary), 'fit_rows': len(fit),
                    'seconds': time.perf_counter() - fold_started, 'cat_fitted': cat_weight > 0}
            write_json(output / f'final_fold_{fold}.json', meta)
            del xf, xt
            gc.collect()
            print(f"Final fold {fold}: complete, {meta['seconds']:.1f}s.", flush=True)
        base_predictions.append(base)
        combined_predictions.append(combined)
        metrics.append(meta)
    submission = Path(submission)
    base_csv = submission.with_name(submission.stem + '_base.csv')
    submission.parent.mkdir(parents=True, exist_ok=True)
    sample[TARGET] = np.mean(base_predictions, axis=0)
    sample.to_csv(base_csv, index=False)
    sample[TARGET] = np.mean(combined_predictions, axis=0)
    sample.to_csv(submission, index=False)
    summary = {'status': 'complete', 'submission_sha256': fingerprint(submission),
               'base_submission_sha256': fingerprint(base_csv), 'selection_sha256': selection_sha,
               'cat_weight': cat_weight, 'xgb_weight': weight,
               'family_weights': {'lgb': (1 - cat_weight) * (1 - weight),
                                  'xgb': (1 - cat_weight) * weight, 'cat': cat_weight},
               'lgb_rounds': lock['lgb_rounds'], 'xgb_rounds': lock['xgb_rounds'],
               'cat_rounds': lock['cat_rounds'], 'folds': metrics, 'submission_rows': len(sample),
               'submissions_identical': fingerprint(submission) == fingerprint(base_csv),
               'current_invocation_seconds': time.perf_counter() - started, 'device': 'cpu',
               'sealed_evaluated': False, 'final_oof_auc': None, 'public_lb': None,
               'note': 'Both stages of blend selection and iterations use development inner labels only. '
                       'No averaged outer weights or outer/leaderboard refinement. All rows participate '
                       'in fixed final fitting; sealed is not rescored. Historical selection is exploratory. '
                       'The base CSV is a comparison artifact, not proof of identity with a previous submission.'}
    write_json(output / 'final_summary.json', summary)
    print(f'Submission written: {submission}; SHA256={summary["submission_sha256"]}', flush=True)
    if summary['submissions_identical']:
        print('CatBoost weight is zero: base and combined CSVs are identical; submit only one.', flush=True)
    return summary
