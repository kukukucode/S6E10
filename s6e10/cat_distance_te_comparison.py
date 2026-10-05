"""Frozen CatBoost raw/TE comparison; reuse checked legacy outer controls only."""
import gc
import hashlib
import json
import time
from pathlib import Path

import catboost as cb
import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .catboost_comparison import cat_parameters, cat_predict, fit_cat
from .data import load_data
from .diagnostics import CAT_EXPERIMENT, load_checked_oof, producer_sources
from .distance_te_features import SMOOTHING, TE_FOLDS, VARIANTS, distance_te_features
from .feature_comparison import checked_fold, select_variant
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .oof_outputs import inspect_oof_output, inventory_oof_outputs
from .split import make_splits

NOTE = ('CatBoost component comparison only; benefit to the current stage18 TE ensemble is unmeasured. '
        'Two raw/TE candidates, smoothing100, label-independent five-fold TE and model parameters '
        'are frozen. TE and its prior use current fit labels only. Inner labels select representation '
        'and rounds; outer labels score fixed fits only. Save all candidate inner predictions for '
        'future inner-only blend fitting. A checked stage07/13 reference can reuse raw outer '
        'predictions only; legacy CatBoost inner predictions were not saved and are refitted. '
        'Pilot is for convergence/runtime, not elimination. No sealed scoring, weight search, '
        'submission or leaderboard refinement. Historical development evaluation remains exploratory, '
        'not fresh independent evidence or zero historical selection bias.')


def find_raw_reference(roots=('/kaggle/input', '/kaggle/working'), override=None):
    if override is not None:
        item = inspect_oof_output(override)
        if item['experiment'] != CAT_EXPERIMENT or not item['files_complete']:
            raise ValueError('REFERENCE_RUN must be complete stage07/13 CatBoost OOF; not stage18 submission Output.')
        return Path(override)
    candidates = [Path(i['folder']) for i in inventory_oof_outputs(roots)
                  if i['experiment'] == CAT_EXPERIMENT and i['files_complete']]
    if len(candidates) > 1:
        raise ValueError('Multiple raw CatBoost OOF references. Set REFERENCE_RUN to one exact folder:\n'
                         + '\n'.join(map(str, candidates)))
    if candidates:
        return candidates[0]
    print('No complete raw CatBoost OOF reference: fit raw/TE candidates; no LGB/XGB training.', flush=True)
    return None


def load_raw_reference(data, run, config, protocol, train, y, fold_id):
    if run is None:
        return {}, {}
    rows, ref_y, ref_fold, pred, _, manifest, identity = load_checked_oof(data, run)
    versions = dict(runtime_versions(), catboost=cb.__version__)
    if (manifest['experiment'] != CAT_EXPERIMENT or manifest['config'] != config.to_dict()
            or manifest['protocol'] != protocol.to_dict() or manifest['cat_parameters'] != cat_parameters(config)
            or any(manifest['versions'].get(k) != v for k, v in versions.items())
            or not np.array_equal(rows['id'], train['id']) or not np.array_equal(ref_y, y)
            or not np.array_equal(ref_fold, fold_id)):
        raise ValueError('Raw CatBoost reference config/runtime/split/model identity differs. No training started.')
    cache = {}
    for fold in range(config.n_splits):
        lock = json.loads((Path(run) / f'lock_{fold}.json').read_text(encoding='utf-8'))
        best, evaluated = lock['cat_rounds'], lock['cat_evaluated_rounds']
        if (type(best) is not int or type(evaluated) is not int
                or not 1 <= best <= evaluated < config.max_rounds):
            raise ValueError('Raw CatBoost reference rounds invalid or capped. No training started.')
        cache[fold] = dict(outer=pred[fold_id == fold, 3].copy(), best_iteration=best,
                           evaluated_rounds=evaluated, inner_auc=lock['inner_auc']['1.0'])
    print('Checked raw CatBoost outer reference:', run, flush=True)
    return cache, identity


def source_fingerprint():
    h = hashlib.sha256(producer_sources()[CAT_EXPERIMENT].encode())
    for name in ('distance_te_features', 'feature_comparison', 'diagnostics', 'oof_outputs',
                 'cat_distance_te_comparison'):
        h.update(f'{name}.py'.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def checked_comparison_fold(output, fold, fit, valid, outer_valid, y, config, protocol):
    cached = checked_fold(output, fold, outer_valid)
    if cached is None:
        return None
    raw, selected, meta = cached
    lock = json.loads((output / f'lock_{fold}.json').read_text(encoding='utf-8'))
    with np.load(output / f'inner_{fold}.npz', allow_pickle=False) as a:
        if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], valid)):
            raise ValueError('CatBoost inner partition differs')
        for name in VARIANTS:
            p, info = a[name], lock['inner'][name]
            if (p.shape != (len(valid),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()
                    or info['auc'] != float(roc_auc_score(y.iloc[valid], p))
                    or type(info['best_iteration']) is not int or type(info['evaluated_rounds']) is not int
                    or not 1 <= info['best_iteration'] <= info['evaluated_rounds'] < config.max_rounds
                    or info['hit_round_cap']):
                raise ValueError('Invalid CatBoost inner predictions/scores/rounds')
    variant, rounds = select_variant(lock['inner'], VARIANTS, protocol)
    if (lock['selected_variant'] != variant or lock['selected_rounds'] != rounds
            or lock['fold'] != fold or lock['te_seed'] != config.seed+fold
            or lock['selection_scope'] != 'inner development only'
            or any(lock[k] for k in ('outer_labels_used', 'sealed_labels_used', 'leaderboard_used'))
            or any(meta[k] != v for k, v in lock.items())
            or (variant == 'raw' and not np.array_equal(raw, selected))):
        raise ValueError('CatBoost selection/metadata differs from the frozen inner rule')
    return cached


def run_cat_distance_te(data, output, config=None, protocol=None, folds=None, prior_run=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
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
    train, y = train.iloc[development].reset_index(drop=True), y.iloc[development].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    raw_cache, identity = load_raw_reference(data, prior_run, config, protocol, train, y, fold_id)
    ensure_manifest(output, dict(schema_version=1, experiment='cpu_cat_distance_target_encoding_nested_v1',
        input_sha256=hashes, source_sha256=source_fingerprint(), config=config.to_dict(),
        split_sha256=hashlib.sha256(ids.tobytes()+development.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        versions=dict(runtime_versions(), catboost=cb.__version__), model_parameters=cat_parameters(config),
        protocol=protocol.to_dict(), candidates=list(VARIANTS), tie_break='raw for tied or small inner gains',
        raw_reference_artifact_sha256=identity, raw_inner_reference_reused=False,
        feature_definition=dict(added_features=['distance_target_encoding'], raw_columns_kept=True,
            smoothing=SMOOTHING, te_folds=TE_FOLDS, seed_rule='config.seed + outer fold',
            te_splitter='shuffled KFold, label independent', training_encoding='exclude entire TE held partition',
            validation_encoding='current model fit partition only', output_dtype='float32'),
        scope='CatBoost component only', ensemble_weights_changed=False, outer_early_stopping=False, sealed_evaluated=False,
        submission_written=False))
    write_npz(output / 'split.npz', ids=ids, development=development, sealed=sealed, development_fold_id=fold_id)
    empty = test.iloc[:0]
    for fold in chosen:
        outer_fit, outer_valid = splits[fold]
        fit, valid = inner_split(outer_fit, y, fold, protocol)
        if checked_comparison_fold(output, fold, fit, valid, outer_valid, y, config, protocol) is not None:
            print(f'Fold {fold}: reuse checked CatBoost feature predictions.', flush=True)
            continue
        fold_started = time.perf_counter()
        inner, predictions = {}, {}
        for variant in VARIANTS:
            print(f'Fold {fold}: inner CPU CatBoost {variant}.', flush=True)
            xf, xv, _ = distance_te_features(train.iloc[fit], train.iloc[valid], empty,
                                             variant, y.iloc[fit], config.seed+fold)
            model = fit_cat(xf, y.iloc[fit], config, xv, y.iloc[valid])
            pred = cat_predict(model, xv)
            rounds, evaluated = int(model.get_best_iteration())+1, len(model.get_evals_result()['validation']['AUC'])
            if not 1 <= rounds <= evaluated < config.max_rounds:
                raise ValueError('CatBoost inner model hit round cap; no outer fitting performed')
            inner[variant] = dict(auc=float(roc_auc_score(y.iloc[valid], pred)), best_iteration=rounds,
                                  evaluated_rounds=evaluated, hit_round_cap=False)
            if variant == 'raw' and raw_cache:
                ref = raw_cache[fold]
                if (rounds != ref['best_iteration'] or evaluated != ref['evaluated_rounds']
                        or abs(inner[variant]['auc']-ref['inner_auc']) > 1e-12):
                    raise ValueError('Refitted raw CatBoost inner control differs from reference; no TE/outer fitting.')
            predictions[variant] = pred
            del model, xf, xv
            gc.collect()
        variant, rounds = select_variant(inner, VARIANTS, protocol)
        binary = output / f'inner_{fold}.npz'
        write_npz(binary, fit_indices=fit, valid_indices=valid, **predictions)
        lock = dict(fold=fold, te_seed=config.seed+fold, inner=inner, selected_variant=variant,
                    selected_rounds=rounds, inner_prediction_sha256=fingerprint(binary),
                    selection_scope='inner development only', outer_labels_used=False,
                    sealed_labels_used=False, leaderboard_used=False)
        write_json(output / f'lock_{fold}.json', lock)
        outer = {}
        for name in dict.fromkeys(('raw', variant)):
            if name == 'raw' and raw_cache:
                print(f'Fold {fold}: reuse checked raw outer CatBoost.', flush=True)
                outer[name] = raw_cache[fold]['outer']
                continue
            print(f'Fold {fold}: fixed outer CPU CatBoost {name}.', flush=True)
            xf, xv, _ = distance_te_features(train.iloc[outer_fit], train.iloc[outer_valid], empty,
                                             name, y.iloc[outer_fit], config.seed+fold)
            model = fit_cat(xf, y.iloc[outer_fit], config, rounds=inner[name]['best_iteration'])
            outer[name] = cat_predict(model, xv)
            del model, xf, xv
            gc.collect()
        raw, selected = outer['raw'], outer[variant]
        auc = [float(roc_auc_score(y.iloc[outer_valid], p)) for p in (raw, selected)]
        binary = output / f'fold_{fold}.npz'
        write_npz(binary, valid_indices=outer_valid, raw_pred=raw, selected_pred=selected)
        meta = dict(lock, raw_auc=auc[0], selected_auc=auc[1], delta=auc[1]-auc[0],
                    prediction_sha256=fingerprint(binary), lock_sha256=fingerprint(output / f'lock_{fold}.json'),
                    seconds=time.perf_counter()-fold_started)
        write_json(output / f'fold_{fold}.json', meta)
        print(f'Fold {fold}: raw={auc[0]:.9f}, selected={auc[1]:.9f}, delta={auc[1]-auc[0]:+.9f}; '
              f"{meta['seconds']:.1f}s", flush=True)
    oof, metrics = np.full((len(y), 2), np.nan), []
    for fold, (outer_fit, valid) in enumerate(splits):
        fit, iv = inner_split(outer_fit, y, fold, protocol)
        cached = checked_comparison_fold(output, fold, fit, iv, valid, y, config, protocol)
        if cached is not None:
            raw, selected, meta = cached
            oof[valid, 0], oof[valid, 1] = raw, selected
            metrics.append(meta)
    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    auc = [float(roc_auc_score(y[measured], p)) for p in oof[measured].T]
    summary = dict(status='complete' if complete else 'partial', folds=metrics, completed_folds=len(metrics),
        n_splits=config.n_splits, device='cpu', raw_nested_oof_auc=auc[0] if complete else None,
        selected_nested_oof_auc=auc[1] if complete else None, pooled_delta=auc[1]-auc[0] if complete else None,
        partial_auc=None if complete else dict(raw=auc[0], selected=auc[1]),
        fold_wins=sum(m['delta'] > 0 for m in metrics), fold_losses=sum(m['delta'] < 0 for m in metrics),
        fold_ties=sum(m['delta'] == 0 for m in metrics), current_invocation_seconds=time.perf_counter()-started,
        sum_fold_seconds=sum(m['seconds'] for m in metrics), raw_outer_reference_reused=bool(raw_cache),
        raw_inner_reference_reused=False, raw_reference_artifact_sha256=identity,
        sealed_evaluated=False, submission_written=False, note=NOTE)
    write_npz(output / 'predictions.npz', ids=train['id'].to_numpy(), y=y.to_numpy(), fold_id=fold_id,
              raw_oof=oof[:, 0], selected_oof=oof[:, 1])
    write_json(output / 'summary.json', summary)
    print(f"Status={summary['status']}; CatBoost feature delta={summary['pooled_delta']}", flush=True)
    return summary
