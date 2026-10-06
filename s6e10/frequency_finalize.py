"""Admit fit-only distance frequency after the unchanged stage25 inner baseline."""
import gc
import hashlib
import json
import time
from pathlib import Path

import catboost as cb
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import TARGET, fingerprint
from .catboost_comparison import cat_parameters, cat_predict, fit_cat
from .distance_te_finalize import checked_final_fold
from .profile_finalize import (build_features as prior_features,
                               select_family as prior_selection,
                               source_fingerprint as prior_source)
from .distance_frequency import FREQUENCY_COLUMN, build_frequency_pair
from .distance_profiles import PROFILE_NAMES
from .data import load_data
from .distance_te_features import SMOOTHING, TE_FOLDS, VARIANTS
from .diversity import WEIGHTS, choose_weight, fit_xgb, xgb_parameters, xgb_predict
from .diversity_finalize import valid_prediction
from .models import BaselineConfig, fit_baseline, model_parameters
from .nested import SelectionProtocol, fit_fixed, inner_split, runtime_versions, sealed_split
from .split import make_splits

CANDIDATES = dict(lgb=(*VARIANTS, 'distance_profiles', 'distance_profiles_frequency'), xgb=VARIANTS, cat=VARIANTS)
NOTE = ('One fixed development inner split reproduces the stage25 raw/TE/profile baseline, '
        'then admits LGB frequency only strictly above the unchanged minimum gain. '
        'XGB/Cat representations and model parameters are unchanged. Rounds and coarse '
        'weights are locked before fixed final fits. Profiles/counts use current fit '
        'predictors only; TE uses fit-local priors and five label-independent cross-fitting '
        'folds. No final validation scoring, sealed rescoring or outer/leaderboard refinement. '
        'Stage27 historical OOF does not evaluate this globally locked submission procedure; '
        'no independent evaluation, zero selection-bias or Public/Private gain claim.')


def select_family(info, family, protocol):
    if family not in CANDIDATES or set(info) != set(CANDIDATES[family]):
        raise ValueError('Selection candidate set differs')
    if any(not np.isfinite(m['auc']) or m['hit_round_cap'] for m in info.values()):
        raise ValueError('Inner model hit round cap or is invalid')
    baseline = {k: v for k, v in info.items() if k != 'distance_profiles_frequency'}
    variant, rounds = prior_selection(baseline, family, protocol)
    if (family == 'lgb' and info['distance_profiles_frequency']['auc']-info[variant]['auc']
            > protocol.min_inner_gain):
        variant = 'distance_profiles_frequency'
        rounds = info[variant]['best_iteration']
    return variant, rounds


def build_features(fit, valid, test, variant, labels, seed):
    if variant == 'distance_profiles_frequency':
        return build_frequency_pair(fit, valid, test, labels, seed)[variant]
    return prior_features(fit, valid, test, variant, labels, seed)


def source_fingerprint():
    h = hashlib.sha256(prior_source().encode())
    for name in ('frequency_finalize.py', 'distance_frequency.py'):
        h.update(name.encode())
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
        predictions = {k: a[k].copy() for k in
                       (f'{family}_{variant}' for family, variants in CANDIDATES.items() for variant in variants)}
    for p in predictions.values():
        valid_prediction(p, len(valid))
    selected = {}
    for family in ('lgb', 'xgb', 'cat'):
        variants = CANDIDATES[family]
        info = lock['candidates'][family]
        if set(info) != set(variants):
            raise ValueError('Selection candidate set differs')
        for name in variants:
            item = info[name]
            if (type(item['best_iteration']) is not int or type(item['evaluated_rounds']) is not int
                    or not 1 <= item['best_iteration'] <= item['evaluated_rounds'] < config.max_rounds
                    or item['hit_round_cap']
                    or item['auc'] != float(roc_auc_score(y.iloc[valid], predictions[f'{family}_{name}']))):
                raise ValueError('Inner prediction score/round cap differs')
        variant, rounds = select_family(info, family, protocol)
        if lock['variants'][family] != variant or lock['rounds'][family] != rounds:
            raise ValueError('Selection differs from the frozen representation rule')
        selected[family] = predictions[f'{family}_{variant}']
    wx, base_scores = choose_weight(y.iloc[valid], selected['lgb'], selected['xgb'], protocol.min_inner_gain)
    wc, cat_scores = choose_weight(y.iloc[valid], (1-wx)*selected['lgb']+wx*selected['xgb'],
                                  selected['cat'], protocol.min_inner_gain)
    if (lock['xgb_weight'] != wx or lock['cat_weight'] != wc
            or lock['base_inner_auc'] != base_scores or lock['cat_inner_auc'] != cat_scores
            or lock['te_seed'] != config.seed + config.n_splits
            or lock['selection_scope'] != 'single fixed development inner split only'
            or any(lock[k] for k in ('outer_scores_used', 'sealed_scores_used', 'leaderboard_used'))):
        raise ValueError('Selection differs from the frozen inner blend rule/scope')
    state = output / 'finalization_state.json'
    if state.is_file() and json.loads(state.read_text(encoding='utf-8'))['selection_sha256'] != fingerprint(path):
        raise ValueError('Selection changed after finalization began')
    return lock


def lock_selection(train, test, y, development, output, config, protocol):
    fit, valid = inner_split(development, y, config.n_splits, protocol)
    if (output / 'selection.json').is_file():
        print('Reuse checked development representation/blend lock.', flush=True)
        return checked_selection(output, y, fit, valid, config, protocol)
    if (output / 'finalization_state.json').exists():
        raise ValueError('Missing lock after finalization began')
    te_seed = config.seed + config.n_splits
    candidates, predictions = {}, {}
    for family in ('lgb', 'xgb', 'cat'):
        candidates[family] = {}
        for variant in CANDIDATES[family]:
            print(f'Lock: development inner CPU {family} {variant}.', flush=True)
            xf, xv, _ = build_features(train.iloc[fit], train.iloc[valid], test.iloc[:0],
                                             variant, y.iloc[fit], te_seed)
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
            if not 1 <= rounds <= evaluated < config.max_rounds:
                raise ValueError('Inner model hit round cap; no final fitting performed')
            candidates[family][variant] = dict(auc=float(roc_auc_score(y.iloc[valid], pred)),
                best_iteration=rounds, evaluated_rounds=evaluated, hit_round_cap=False)
            predictions[f'{family}_{variant}'] = pred
            del model, xf, xv
            gc.collect()
    variants, rounds, selected = {}, {}, {}
    for family in ('lgb', 'xgb', 'cat'):
        variants[family], rounds[family] = select_family(candidates[family], family, protocol)
        selected[family] = predictions[f'{family}_{variants[family]}']
    wx, scores = choose_weight(y.iloc[valid], selected['lgb'], selected['xgb'], protocol.min_inner_gain)
    wc, cat_scores = choose_weight(y.iloc[valid], (1-wx)*selected['lgb']+wx*selected['xgb'],
                                  selected['cat'], protocol.min_inner_gain)
    binary = output / 'selection_predictions.npz'
    write_npz(binary, fit_indices=fit, valid_indices=valid, **predictions)
    lock = dict(manifest_sha256=fingerprint(output / 'manifest.json'), prediction_sha256=fingerprint(binary),
                candidates=candidates, variants=variants, rounds=rounds, te_seed=te_seed,
                xgb_weight=wx, cat_weight=wc, base_inner_auc=scores, cat_inner_auc=cat_scores,
                selection_scope='single fixed development inner split only',
                outer_scores_used=False, sealed_scores_used=False, leaderboard_used=False)
    write_json(output / 'selection.json', lock)
    return checked_selection(output, y, fit, valid, config, protocol)


def run_frequency_finalize(data, output, submission, config=None, protocol=None, expected_hashes=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    output, submission, data = (Path(p).resolve() for p in (output, submission, data))
    if (submission.suffix != '.csv' or output == data or data in output.parents or output in data.parents
            or submission == data or data in submission.parents or submission == output
            or submission in output.parents or (output in submission.parents
                                               and submission.name != 'submission.csv')):
        raise ValueError('Output/submission must be separate from source data and cache files')
    started = time.perf_counter()
    train, test, sample, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data differs from the compared dataset')
    development, sealed = sealed_split(y, protocol)
    splits, fold_id = make_splits(y, config.n_splits, config.seed)
    ensure_manifest(output, dict(schema_version=1, experiment='cpu_distance_frequency_finalize_v1',
        input_sha256=hashes, source_sha256=source_fingerprint(), config=config.to_dict(),
        split_sha256=hashlib.sha256(development.tobytes()+sealed.tobytes()
                                    +train['id'].to_numpy().tobytes()+fold_id.tobytes()).hexdigest(),
        versions=dict(runtime_versions(), xgboost=xgb.__version__, catboost=cb.__version__),
        protocol=protocol.to_dict(), lgb_parameters=model_parameters(config),
        xgb_parameters=xgb_parameters(config), cat_parameters=cat_parameters(config),
        candidates={family: list(variants) for family, variants in CANDIDATES.items()},
        representation_rule='unchanged stage25 baseline, then LGB frequency gain strictly above min_inner_gain',
        feature_definition=dict(frequency_column=FREQUENCY_COLUMN,
            frequency_scope='log1p current fit exact-distance counts; training self-count allowed',
            unknown_frequency=0, validation_test_counts_used=False, profile_columns=list(PROFILE_NAMES), profile_scope='current fit predictors only',
            profile_group='exact Flight Distance', unknown_profile='current fit observed mean', smoothing=SMOOTHING, te_folds=TE_FOLDS, raw_columns_kept=True,
            te_splitter='shuffled KFold, label independent', training_encoding='current fit cross-fitting',
            validation_test_encoding='current fit only', inner_te_seed=config.seed+config.n_splits,
            final_te_seed_rule='config.seed + final fold'),
        base_weight_grid=list(WEIGHTS), cat_weight_grid=list(WEIGHTS), final_early_stopping=False,
        outer_scores_used_for_selection=False, sealed_evaluated=False, original_rows_added=False))
    lock = lock_selection(train, test, y, development, output, config, protocol)
    selection_sha = fingerprint(output / 'selection.json')
    write_json(output / 'finalization_state.json', dict(selection_sha256=selection_sha))
    wx, wc = lock['xgb_weight'], lock['cat_weight']
    weights = dict(lgb=(1-wc)*(1-wx), xgb=(1-wc)*wx, cat=wc)
    print(f"Locked variants={lock['variants']}; weights={weights}; rounds={lock['rounds']}. "
          'Final fits have no validation scoring or early stopping.', flush=True)
    predictions, metrics = [], []
    for fold, (fit, valid) in enumerate(splits):
        cached = checked_final_fold(output, fold, fit, valid, test['id'].to_numpy(), selection_sha)
        if cached is not None:
            pred, meta = cached
            print(f'Final fold {fold}: reuse checked predictions.', flush=True)
        else:
            fold_started = time.perf_counter()
            pred, frames = np.zeros(len(test), dtype=np.float64), {}
            print(f'Final fold {fold}: fixed CPU fits on {len(fit):,} rows.', flush=True)
            for family, weight in weights.items():
                if weight == 0:
                    continue
                variant = lock['variants'][family]
                if variant not in frames:
                    # No held-out labels enter features or fixed final fits.
                    xf, _, xt = build_features(train.iloc[fit], train.iloc[:0], test,
                                                     variant, y.iloc[fit], config.seed+fold)
                    frames[variant] = xf, xt
                xf, xt = frames[variant]
                if family == 'lgb':
                    model = fit_fixed(xf, y.iloc[fit], config, lock['rounds'][family])
                    p = model.predict_proba(xt)[:, 1]
                elif family == 'xgb':
                    model = fit_xgb(xf, y.iloc[fit], config, rounds=lock['rounds'][family])
                    p = xgb_predict(model, xt)
                else:
                    model = fit_cat(xf, y.iloc[fit], config, rounds=lock['rounds'][family])
                    p = cat_predict(model, xt)
                valid_prediction(p, len(test))
                pred += weight * p
                del model
                gc.collect()
            valid_prediction(pred, len(test))
            binary = output / f'final_fold_{fold}.npz'
            write_npz(binary, fit_indices=fit, valid_indices=valid, test_ids=test['id'].to_numpy(), test_pred=pred)
            meta = dict(fold=fold, selection_sha256=selection_sha, prediction_sha256=fingerprint(binary),
                        fit_rows=len(fit), seconds=time.perf_counter()-fold_started,
                        fitted_families=[f for f, w in weights.items() if w > 0])
            write_json(output / f'final_fold_{fold}.json', meta)
            del frames, xf, xt
            gc.collect()
            print(f"Final fold {fold}: complete, {meta['seconds']:.1f}s.", flush=True)
        predictions.append(pred)
        metrics.append(meta)
    sample[TARGET] = np.mean(predictions, axis=0)
    valid_prediction(sample[TARGET].to_numpy(), len(test))
    if not np.array_equal(sample['id'], test['id']):
        raise ValueError('Submission/test row identity differs')
    submission.parent.mkdir(parents=True, exist_ok=True)
    temporary = submission.with_suffix(submission.suffix+'.tmp')
    sample.to_csv(temporary, index=False)
    temporary.replace(submission)
    summary = dict(status='complete', variants=lock['variants'], rounds=lock['rounds'], family_weights=weights,
        xgb_weight=wx, cat_weight=wc, selection_sha256=selection_sha, folds=metrics,
        submission_sha256=fingerprint(submission), submission_rows=len(sample), submission_written=True,
        device='cpu', current_invocation_seconds=time.perf_counter()-started,
        sealed_evaluated=False, final_oof_auc=None, public_lb=None, note=NOTE)
    write_json(output / 'final_summary.json', summary)
    print(f'Submission written: {submission}; SHA256={summary["submission_sha256"]}', flush=True)
    return summary
