"""Extend the stage28 inner lock with one fixed 63-leaf frequency challenger."""
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from . import frequency_finalize as baseline
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import TARGET, fingerprint
from .catboost_comparison import cat_parameters, cat_predict, fit_cat
from .data import load_data
from .distance_te_finalize import checked_final_fold
from .diversity import WEIGHTS, choose_weight, fit_xgb, xgb_parameters, xgb_predict
from .diversity_finalize import valid_prediction
from .models import BaselineConfig, model_parameters
from .nested import SelectionProtocol, fit_fixed, inner_split, runtime_versions, sealed_split
from .split import make_splits

CHALLENGER = 'distance_profiles_frequency'
NOTE = ('Stage28 representation selection is unchanged; one 63-leaf frequency challenger '
        'must exceed that inner baseline by the unchanged minimum gain. Coarse blend weights '
        'and rounds use the same development inner labels only and are locked before final fits. '
        'Fit-local statistics and five label-independent TE folds are unchanged. Final fits '
        'do not score validation or sealed rows. Stage30 exploratory OOF is not an evaluation '
        'of this globally locked procedure; no zero historical selection bias or Public/Private '
        'gain claim. Checked stage28 inner predictions can be reused; its blended final '
        'predictions are reusable only when the full procedure is identical. Otherwise '
        'model-specific predictions are fitted and checkpointed separately.')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_fingerprint():
    h = hashlib.sha256(baseline.source_fingerprint().encode())
    h.update(Path(__file__).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def baseline_manifest(hashes, train, development, sealed, fold_id, config, protocol):
    # Match the unchanged stage28 producer, including source and runtime identity.
    return dict(schema_version=1, experiment='cpu_distance_frequency_finalize_v1',
        input_sha256=hashes, source_sha256=baseline.source_fingerprint(), config=config.to_dict(),
        split_sha256=hashlib.sha256(development.tobytes()+sealed.tobytes()
                                    +train['id'].to_numpy().tobytes()+fold_id.tobytes()).hexdigest(),
        versions=dict(runtime_versions(), xgboost=xgb.__version__, catboost=cb.__version__),
        protocol=protocol.to_dict(), lgb_parameters=model_parameters(config),
        xgb_parameters=xgb_parameters(config), cat_parameters=cat_parameters(config),
        candidates={family: list(variants) for family, variants in baseline.CANDIDATES.items()},
        representation_rule='unchanged stage25 baseline, then LGB frequency gain strictly above min_inner_gain',
        feature_definition=dict(frequency_column=baseline.FREQUENCY_COLUMN,
            frequency_scope='log1p current fit exact-distance counts; training self-count allowed',
            unknown_frequency=0, validation_test_counts_used=False,
            profile_columns=list(baseline.PROFILE_NAMES), profile_scope='current fit predictors only',
            profile_group='exact Flight Distance', unknown_profile='current fit observed mean',
            smoothing=baseline.SMOOTHING, te_folds=baseline.TE_FOLDS, raw_columns_kept=True,
            te_splitter='shuffled KFold, label independent', training_encoding='current fit cross-fitting',
            validation_test_encoding='current fit only', inner_te_seed=config.seed+config.n_splits,
            final_te_seed_rule='config.seed + final fold'),
        base_weight_grid=list(WEIGHTS), cat_weight_grid=list(WEIGHTS), final_early_stopping=False,
        outer_scores_used_for_selection=False, sealed_evaluated=False, original_rows_added=False)


def find_baseline_run(override=None, roots=('/kaggle/input',)):
    if override is not None:
        return Path(override).resolve()
    found = set()
    for root in map(Path, roots):
        for path in root.rglob('manifest.json') if root.is_dir() else ():
            if read_json(path).get('experiment') == 'cpu_distance_frequency_finalize_v1':
                found.add(path.parent.resolve())
    if len(found) > 1:
        raise ValueError('Multiple stage28 runs; set BASELINE_RUN to one exact folder:\n'
                         + '\n'.join(map(str, sorted(found))))
    return next(iter(found)) if found else None


def checked_baseline(folder, expected, y, fit, valid, config, protocol):
    if not (folder / 'manifest.json').is_file() or read_json(folder / 'manifest.json') != expected:
        raise ValueError('Stage28 baseline data/code/runtime/config/split identity differs; no fitting')
    return baseline.checked_selection(folder, y, fit, valid, config, protocol)


def lgb_parameters(config, leaves, rounds=None):
    if leaves not in (31, 63):
        raise ValueError('Invalid frozen LightGBM capacity')
    params = model_parameters(config)
    params['num_leaves'] = leaves
    if rounds is not None:
        if type(rounds) is not int or not 1 <= rounds < config.max_rounds:
            raise ValueError('Invalid fixed iteration count')
        params['n_estimators'] = rounds
    return params


def derive_lock(base, base_predictions, pred, metric, yvalid, config, protocol):
    variants, rounds = dict(base['variants']), dict(base['rounds'])
    leaves = 31
    reference = base['candidates']['lgb'][variants['lgb']]['auc']
    if metric['auc'] - reference > protocol.min_inner_gain:
        variants['lgb'], rounds['lgb'], leaves = CHALLENGER, metric['best_iteration'], 63
    selected = {f: base_predictions[f'{f}_{variants[f]}'] for f in ('lgb', 'xgb', 'cat')}
    if leaves == 63:
        selected['lgb'] = pred
    wx, scores = choose_weight(yvalid, selected['lgb'], selected['xgb'], protocol.min_inner_gain)
    wc, cat_scores = choose_weight(yvalid, (1-wx)*selected['lgb']+wx*selected['xgb'],
                                  selected['cat'], protocol.min_inner_gain)
    return dict(variants=variants, rounds=rounds, lgb_num_leaves=leaves,
        xgb_weight=wx, cat_weight=wc, base_inner_auc=scores, cat_inner_auc=cat_scores,
        te_seed=config.seed+config.n_splits,
        selection_scope='single fixed development inner split only',
        outer_scores_used=False, sealed_scores_used=False, leaderboard_used=False)


def checked_selection(output, y, fit, valid, config, protocol, expected_base):
    base_folder = output / 'baseline'
    base = checked_baseline(base_folder, expected_base, y, fit, valid, config, protocol)
    lock = read_json(output / 'selection.json')
    binary = output / 'selection_predictions.npz'
    if (lock['manifest_sha256'] != fingerprint(output / 'manifest.json')
            or lock['baseline_selection_sha256'] != fingerprint(base_folder / 'selection.json')
            or not binary.is_file() or lock['prediction_sha256'] != fingerprint(binary)):
        raise ValueError('Capacity selection/cache identity differs')
    with np.load(binary, allow_pickle=False) as a:
        if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], valid)):
            raise ValueError('Capacity inner partition differs')
        pred = a['challenger_pred'].copy()
    valid_prediction(pred, len(valid))
    metric = lock['challenger']
    if (type(metric['best_iteration']) is not int or type(metric['evaluated_rounds']) is not int
            or not 1 <= metric['best_iteration'] <= metric['evaluated_rounds'] < config.max_rounds
            or metric['hit_round_cap'] or metric['auc'] != float(roc_auc_score(y.iloc[valid], pred))):
        raise ValueError('Capacity inner score/round cap differs')
    with np.load(base_folder / 'selection_predictions.npz', allow_pickle=False) as a:
        predictions = {k: a[k].copy() for k in a.files if k not in ('fit_indices', 'valid_indices')}
    expected = derive_lock(base, predictions, pred, metric, y.iloc[valid], config, protocol)
    expected.update(manifest_sha256=fingerprint(output / 'manifest.json'),
        baseline_selection_sha256=fingerprint(base_folder / 'selection.json'),
        prediction_sha256=fingerprint(binary), challenger=metric)
    if lock != expected:
        raise ValueError('Capacity selection differs from the frozen inner rule')
    state = output / 'finalization_state.json'
    if state.is_file() and read_json(state)['selection_sha256'] != fingerprint(output / 'selection.json'):
        raise ValueError('Selection changed after finalization began')
    return lock


def lock_selection(train, test, y, development, output, config, protocol, expected_base, reference):
    fit, valid = inner_split(development, y, config.n_splits, protocol)
    folder = output / 'baseline'
    if reference is not None:
        checked_baseline(reference, expected_base, y, fit, valid, config, protocol)
    if not (folder / 'selection.json').is_file():
        ensure_manifest(folder, expected_base)
        if reference is not None:
            for name in ('selection_predictions.npz', 'selection.json'):
                shutil.copyfile(reference / name, folder / name)
            # Original lock hashes the producer manifest bytes, not just its JSON value.
            shutil.copyfile(reference / 'manifest.json', folder / 'manifest.json')
            print('Reuse verified stage28 development inner predictions.', flush=True)
        else:
            print('No stage28 input: fit its unchanged inner baseline first.', flush=True)
            baseline.lock_selection(train, test, y, development, folder, config, protocol)
    base = checked_baseline(folder, expected_base, y, fit, valid, config, protocol)
    if reference is not None and fingerprint(folder / 'selection.json') != fingerprint(reference / 'selection.json'):
        raise ValueError('Stage28 reference differs from the saved baseline lock')
    if (output / 'selection.json').is_file():
        print('Reuse checked capacity/blend lock.', flush=True)
        return checked_selection(output, y, fit, valid, config, protocol, expected_base)
    if (output / 'finalization_state.json').exists():
        raise ValueError('Missing capacity lock after finalization began')
    print('Lock: development inner CPU LGB frequency, 63 leaves.', flush=True)
    xf, xv, _ = baseline.build_features(train.iloc[fit], train.iloc[valid], test.iloc[:0],
        CHALLENGER, y.iloc[fit], config.seed+config.n_splits)
    model = lgb.LGBMClassifier(**lgb_parameters(config, 63))
    model.fit(xf, y.iloc[fit], eval_set=[(xv, y.iloc[valid])], eval_names=['validation'],
        eval_metric='auc', callbacks=[lgb.early_stopping(config.early_stopping, first_metric_only=True),
                                     lgb.log_evaluation(config.log_period)])
    pred = model.predict_proba(xv)[:, 1]
    valid_prediction(pred, len(valid))
    rounds, evaluated = int(model.best_iteration_), len(model.evals_result_['validation']['auc'])
    if not 1 <= rounds <= evaluated < config.max_rounds:
        raise ValueError('Capacity inner model hit round cap; no final fitting')
    metric = dict(auc=float(roc_auc_score(y.iloc[valid], pred)), best_iteration=rounds,
                  evaluated_rounds=evaluated, hit_round_cap=False)
    with np.load(folder / 'selection_predictions.npz', allow_pickle=False) as a:
        predictions = {k: a[k].copy() for k in a.files if k not in ('fit_indices', 'valid_indices')}
    lock = derive_lock(base, predictions, pred, metric, y.iloc[valid], config, protocol)
    binary = output / 'selection_predictions.npz'
    write_npz(binary, fit_indices=fit, valid_indices=valid, challenger_pred=pred)
    lock.update(manifest_sha256=fingerprint(output / 'manifest.json'),
        baseline_selection_sha256=fingerprint(folder / 'selection.json'),
        prediction_sha256=fingerprint(binary), challenger=metric)
    write_json(output / 'selection.json', lock)
    del model, xf, xv
    gc.collect()
    return checked_selection(output, y, fit, valid, config, protocol, expected_base)


def checked_family(output, fold, family, fit, valid, test_ids, lock, selection_sha):
    stem = f'final_{family}_{fold}'
    path, binary = output / f'{stem}.json', output / f'{stem}.npz'
    if not path.is_file():
        return None
    meta = read_json(path)
    expected = dict(manifest_sha256=fingerprint(output / 'manifest.json'), selection_sha256=selection_sha,
        fold=fold, family=family, variant=lock['variants'][family], rounds=lock['rounds'][family],
        num_leaves=lock['lgb_num_leaves'] if family == 'lgb' else None)
    if (any(meta.get(k) != v for k, v in expected.items()) or not binary.is_file()
            or meta['prediction_sha256'] != fingerprint(binary)):
        raise ValueError('Family prediction cache identity differs')
    with np.load(binary, allow_pickle=False) as a:
        if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], valid)
                and np.array_equal(a['test_ids'], test_ids)):
            raise ValueError('Family prediction row identity differs')
        pred = a['test_pred'].copy()
    valid_prediction(pred, len(test_ids))
    return pred, meta


def run_capacity_finalize(data, output, submission, config=None, protocol=None, expected_hashes=None,
                          baseline_run=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    data, output, submission = map(lambda p: Path(p).resolve(), (data, output, submission))
    if (submission.suffix != '.csv' or output == data or data in output.parents or output in data.parents
            or submission == data or data in submission.parents or submission == output
            or submission in output.parents or (output in submission.parents and submission.name != 'submission.csv')):
        raise ValueError('Output/submission must be separate from input and cache files')
    reference = Path(baseline_run).resolve() if baseline_run is not None else None
    if reference is not None and (reference == output or reference in output.parents
            or output in reference.parents or reference == data or reference in data.parents
            or data in reference.parents or submission == reference or reference in submission.parents):
        raise ValueError('Stage28 reference must be separate from output/submission/data')
    started = time.perf_counter()
    train, test, sample, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data differs from the compared dataset')
    development, sealed = sealed_split(y, protocol)
    splits, fold_id = make_splits(y, config.n_splits, config.seed)
    expected_base = baseline_manifest(hashes, train, development, sealed, fold_id, config, protocol)
    prior = {}
    if reference is not None:
        inner_fit, inner_valid = inner_split(development, y, config.n_splits, protocol)
        checked_baseline(reference, expected_base, y, inner_fit, inner_valid, config, protocol)
        prior_sha = fingerprint(reference / 'selection.json')
        if any(reference.glob('final_fold_*.json')) and not (reference / 'finalization_state.json').is_file():
            raise ValueError('Stage28 final caches have no finalization state; no fitting')
        # Validate all available prior caches before any new fitting.
        for fold, (fit, valid) in enumerate(splits):
            prior[fold] = checked_final_fold(reference, fold, fit, valid, test['id'].to_numpy(), prior_sha)
    manifest = dict(expected_base, experiment='cpu_lgb_capacity_finalize_v1',
        source_sha256=source_fingerprint(), baseline_source_sha256=expected_base['source_sha256'],
        capacity_candidates=[31, 63], challenger_representation=CHALLENGER,
        challenger_parameters=lgb_parameters(config, 63),
        representation_rule='unchanged stage28 baseline, then 63-leaf frequency gain strictly above min_inner_gain',
        final_family_checkpoints=True)
    ensure_manifest(output, manifest)
    lock = lock_selection(train, test, y, development, output, config, protocol, expected_base, reference)
    selection_sha = fingerprint(output / 'selection.json')
    write_json(output / 'finalization_state.json', dict(selection_sha256=selection_sha))
    base = read_json(output / 'baseline' / 'selection.json')
    identical = (lock['lgb_num_leaves'] == 31 and all(lock[k] == base[k]
                 for k in ('variants', 'rounds', 'xgb_weight', 'cat_weight')))
    wx, wc = lock['xgb_weight'], lock['cat_weight']
    weights = dict(lgb=(1-wc)*(1-wx), xgb=(1-wc)*wx, cat=wc)
    print(f"Locked leaves={lock['lgb_num_leaves']}; variants={lock['variants']}; "
          f"weights={weights}; rounds={lock['rounds']}. No final validation scoring.", flush=True)
    predictions, metrics = [], []
    # A broken later checkpoint must stop before fitting an earlier missing family.
    cached_folds, cached_families = {}, {}
    for fold, (fit, valid) in enumerate(splits):
        cached_folds[fold] = checked_final_fold(output, fold, fit, valid, test['id'].to_numpy(), selection_sha)
        for family in weights:
            cached_families[fold, family] = checked_family(output, fold, family, fit, valid,
                test['id'].to_numpy(), lock, selection_sha)
    for fold, (fit, valid) in enumerate(splits):
        cached = cached_folds[fold]
        if cached is not None:
            pred, meta = cached
            print(f'Final fold {fold}: reuse checked predictions.', flush=True)
        else:
            fold_started = time.perf_counter()
            reused_prior = identical and prior.get(fold) is not None
            family_meta = {}
            if reused_prior:
                pred = prior[fold][0]
                print(f'Final fold {fold}: identical procedure; reuse checked stage28 blend.', flush=True)
            else:
                pred, frames = np.zeros(len(test), dtype=np.float64), {}
                for family, weight in weights.items():
                    if weight == 0:
                        continue
                    cached_family = cached_families[fold, family]
                    if cached_family is not None:
                        p, fm = cached_family
                        print(f'Final fold {fold}: reuse checked {family}.', flush=True)
                    else:
                        family_started = time.perf_counter()
                        variant = lock['variants'][family]
                        if variant not in frames:
                            xf, _, xt = baseline.build_features(train.iloc[fit], train.iloc[:0], test,
                                variant, y.iloc[fit], config.seed+fold)
                            frames[variant] = xf, xt
                        xf, xt = frames[variant]
                        print(f'Final fold {fold}: fixed CPU {family}, {len(fit):,} rows.', flush=True)
                        if family == 'lgb':
                            if lock['lgb_num_leaves'] == 31:
                                model = fit_fixed(xf, y.iloc[fit], config, lock['rounds'][family])
                            else:
                                model = lgb.LGBMClassifier(**lgb_parameters(config, 63, lock['rounds'][family]))
                                model.fit(xf, y.iloc[fit])
                            p = model.predict_proba(xt)[:, 1]
                        elif family == 'xgb':
                            model = fit_xgb(xf, y.iloc[fit], config, rounds=lock['rounds'][family])
                            p = xgb_predict(model, xt)
                        else:
                            model = fit_cat(xf, y.iloc[fit], config, rounds=lock['rounds'][family])
                            p = cat_predict(model, xt)
                        if not np.array_equal(model.classes_, [0, 1]):
                            raise ValueError('Unexpected final class polarity')
                        valid_prediction(p, len(test))
                        binary = output / f'final_{family}_{fold}.npz'
                        write_npz(binary, fit_indices=fit, valid_indices=valid,
                                  test_ids=test['id'].to_numpy(), test_pred=p)
                        fm = dict(manifest_sha256=fingerprint(output / 'manifest.json'),
                            selection_sha256=selection_sha, prediction_sha256=fingerprint(binary),
                            fold=fold, family=family, variant=variant, rounds=lock['rounds'][family],
                            num_leaves=lock['lgb_num_leaves'] if family == 'lgb' else None,
                            seconds=time.perf_counter()-family_started)
                        write_json(output / f'final_{family}_{fold}.json', fm)
                        del model
                        gc.collect()
                    family_meta[family] = fm
                    pred += weight*p
                del frames
                gc.collect()
            valid_prediction(pred, len(test))
            binary = output / f'final_fold_{fold}.npz'
            write_npz(binary, fit_indices=fit, valid_indices=valid,
                      test_ids=test['id'].to_numpy(), test_pred=pred)
            meta = dict(fold=fold, selection_sha256=selection_sha, prediction_sha256=fingerprint(binary),
                fit_rows=len(fit), seconds=time.perf_counter()-fold_started,
                prior_blend_reused=reused_prior, families=family_meta)
            write_json(output / f'final_fold_{fold}.json', meta)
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
    prior_summary = read_json(reference / 'final_summary.json') if reference is not None and (reference / 'final_summary.json').is_file() else None
    summary = dict(status='complete', variants=lock['variants'], rounds=lock['rounds'], family_weights=weights,
        lgb_num_leaves=lock['lgb_num_leaves'], selection_sha256=selection_sha, folds=metrics,
        baseline_procedure_identical=identical, stage28_inner_reused=reference is not None,
        submission_sha256=fingerprint(submission), submission_rows=len(sample), submission_written=True,
        reported_stage28_sha256=prior_summary.get('submission_sha256') if prior_summary else None,
        same_as_reported_stage28_csv=(fingerprint(submission) == prior_summary.get('submission_sha256')) if prior_summary else None,
        device='cpu', current_invocation_seconds=time.perf_counter()-started,
        sealed_evaluated=False, final_oof_auc=None, public_lb=None, note=NOTE)
    write_json(output / 'final_summary.json', summary)
    print(f'Submission written: {submission}; SHA256={summary["submission_sha256"]}', flush=True)
    return summary
