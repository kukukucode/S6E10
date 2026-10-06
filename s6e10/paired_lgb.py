"""Nested evaluation of a frozen LightGBM representation pair, without a submission."""
import gc
import hashlib
import json
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .models import BaselineConfig, fit_baseline, model_parameters
from .nested import SelectionProtocol, fit_fixed, inner_split, runtime_versions, sealed_split
from .split import make_splits


@dataclass(frozen=True)
class FrozenLGBPair:
    name: str
    variants: tuple[str, str]
    build_features: Callable
    source_fingerprint: Callable
    feature_definition: dict
    note: str

    def __post_init__(self):
        if len(self.variants) != 2 or len(set(self.variants)) != 2:
            raise ValueError('Exactly two distinct frozen representations are required')


def valid_prediction(pred, rows):
    if pred.shape != (rows,) or not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
        raise ValueError('Invalid paired LGB predictions')


def select_pair(inner, protocol, experiment):
    if set(inner) != set(experiment.variants):
        raise ValueError('Exactly the frozen representation pair is required')
    if any(not np.isfinite(m['auc']) or m['hit_round_cap'] for m in inner.values()):
        raise ValueError('Inner model hit round cap or is invalid; no outer fitting performed')
    reference, candidate = experiment.variants
    chosen = candidate if inner[candidate]['auc']-inner[reference]['auc'] > protocol.min_inner_gain else reference
    return chosen, inner[chosen]['best_iteration']


def checked_fold(output, fold, outer_fit, outer_valid, y, config, protocol, experiment):
    metadata = output / f'fold_{fold}.json'
    if not metadata.is_file():
        return None
    meta = json.loads(metadata.read_text(encoding='utf-8'))
    lock_path, inner_path, binary = (output / f'{name}_{fold}.{ext}' for name, ext in
                                    (('lock', 'json'), ('inner', 'npz'), ('fold', 'npz')))
    if not lock_path.is_file() or fingerprint(lock_path) != meta['lock_sha256']:
        raise ValueError('Paired LGB selection lock changed')
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if not inner_path.is_file() or fingerprint(inner_path) != lock['inner_prediction_sha256']:
        raise ValueError('Corrupt paired LGB inner predictions')
    fit, valid = inner_split(outer_fit, y, fold, protocol)
    with np.load(inner_path, allow_pickle=False) as a:
        if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], valid)):
            raise ValueError('Paired LGB inner partition differs')
        for name in experiment.variants:
            pred = a[name]
            valid_prediction(pred, len(valid))
            item = lock['inner'][name]
            if (type(item['best_iteration']) is not int or type(item['evaluated_rounds']) is not int
                    or not 1 <= item['best_iteration'] <= item['evaluated_rounds'] < config.max_rounds
                    or item['auc'] != float(roc_auc_score(y.iloc[valid], pred))):
                raise ValueError('Paired LGB inner score/rounds differ')
    variant, rounds = select_pair(lock['inner'], protocol, experiment)
    expected = dict(fold=fold, te_seed=config.seed+fold, selected_variant=variant, selected_rounds=rounds,
                    manifest_sha256=fingerprint(output/'manifest.json'), selection_scope='inner development only',
                    outer_labels_used=False, sealed_labels_used=False, leaderboard_used=False)
    if any(lock[k] != value or meta[k] != value for k, value in expected.items()):
        raise ValueError('Paired LGB selection rule/scope differs')
    if not binary.is_file() or fingerprint(binary) != meta['prediction_sha256']:
        raise ValueError('Corrupt paired LGB outer predictions')
    with np.load(binary, allow_pickle=False) as a:
        if not np.array_equal(a['valid_indices'], outer_valid):
            raise ValueError('Paired LGB outer partition differs')
        reference, selected = a['reference_pred'].copy(), a['selected_pred'].copy()
    for pred, key in ((reference, 'reference_auc'), (selected, 'selected_auc')):
        valid_prediction(pred, len(outer_valid))
        if meta[key] != float(roc_auc_score(y.iloc[outer_valid], pred)):
            raise ValueError('Paired LGB outer score differs')
    if variant == experiment.variants[0] and not np.array_equal(reference, selected):
        raise ValueError('Paired LGB baseline fallback predictions differ')
    if meta['delta'] != meta['selected_auc']-meta['reference_auc']:
        raise ValueError('Paired LGB delta differs')
    return reference, selected, meta


def run_pair(data, output, experiment, config=None, protocol=None, folds=None, expected_hashes=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    data, output = Path(data).resolve(), Path(output).resolve()
    if output == data or data in output.parents or output in data.parents:
        raise ValueError('Paired LGB output must be separate from competition data')
    chosen = list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen)) != len(chosen) or any(type(f) is not int or not 0 <= f < config.n_splits for f in chosen):
        raise ValueError('Select distinct valid folds')
    started = time.perf_counter()
    train, test, _, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data hash differs. No training started.')
    ids = train['id'].to_numpy()
    development, sealed = sealed_split(y, protocol)
    train, y = train.iloc[development].reset_index(drop=True), y.iloc[development].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    ensure_manifest(output, dict(schema_version=1, experiment=experiment.name,
        input_sha256=hashes, source_sha256=experiment.source_fingerprint(), config=config.to_dict(),
        versions=runtime_versions(), model_parameters=model_parameters(config),
        split_sha256=hashlib.sha256(ids.tobytes()+development.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        protocol={k:v for k,v in protocol.to_dict().items() if k not in ('candidates','tie_break')},
        candidates=list(experiment.variants), tie_break='prefer first representation for tied or small inner gains',
        feature_definition=experiment.feature_definition,
        scope='LightGBM component only', ensemble_weights_changed=False, sealed_evaluated=False, submission_written=False))
    write_npz(output/'split.npz', ids=ids, development=development, sealed=sealed, development_fold_id=fold_id)
    for fold in chosen:
        outer_fit, outer_valid = splits[fold]
        if checked_fold(output, fold, outer_fit, outer_valid, y, config, protocol, experiment) is not None:
            print(f'Fold {fold}: reuse checked paired LGB predictions.', flush=True)
            continue
        fold_started = time.perf_counter()
        fit, valid = inner_split(outer_fit, y, fold, protocol)
        pair = experiment.build_features(train.iloc[fit], train.iloc[valid], test.iloc[:0], y.iloc[fit], config.seed+fold)
        inner, predictions = {}, {}
        for name in experiment.variants:
            print(f'Fold {fold}: inner CPU LightGBM {name}.', flush=True)
            xf, xv, _ = pair[name]
            model = fit_baseline(xf, y.iloc[fit], xv, y.iloc[valid], config)
            pred = model.predict_proba(xv)[:,1]
            valid_prediction(pred, len(valid))
            evaluated, rounds = len(model.evals_result_['validation']['auc']), int(model.best_iteration_)
            inner[name] = dict(auc=float(roc_auc_score(y.iloc[valid],pred)), best_iteration=rounds,
                               evaluated_rounds=evaluated, hit_round_cap=evaluated >= config.max_rounds)
            if not 1 <= rounds <= evaluated < config.max_rounds:
                raise ValueError('Inner model hit round cap; no outer fitting performed')
            predictions[name] = pred
            del model
            gc.collect()
        variant, rounds = select_pair(inner, protocol, experiment)
        inner_path = output/f'inner_{fold}.npz'
        write_npz(inner_path, fit_indices=fit, valid_indices=valid, **predictions)
        lock = dict(fold=fold, te_seed=config.seed+fold, inner=inner, selected_variant=variant, selected_rounds=rounds,
            inner_prediction_sha256=fingerprint(inner_path), manifest_sha256=fingerprint(output/'manifest.json'),
            selection_scope='inner development only', outer_labels_used=False, sealed_labels_used=False, leaderboard_used=False)
        write_json(output/f'lock_{fold}.json', lock)
        del pair, xf, xv
        gc.collect()
        pair = experiment.build_features(train.iloc[outer_fit], train.iloc[outer_valid], test.iloc[:0], y.iloc[outer_fit], config.seed+fold)
        outer = {}
        for name in dict.fromkeys((experiment.variants[0], variant)):
            print(f'Fold {fold}: fixed outer CPU LightGBM {name}.', flush=True)
            xf, xv, _ = pair[name]
            model = fit_fixed(xf, y.iloc[outer_fit], config, inner[name]['best_iteration'])
            outer[name] = model.predict_proba(xv)[:,1]
            valid_prediction(outer[name],len(outer_valid))
            del model
            gc.collect()
        reference, selected = outer[experiment.variants[0]], outer[variant]
        auc = [float(roc_auc_score(y.iloc[outer_valid],p)) for p in (reference,selected)]
        binary = output/f'fold_{fold}.npz'
        write_npz(binary, valid_indices=outer_valid, reference_pred=reference, selected_pred=selected)
        meta = dict(lock, reference_auc=auc[0], selected_auc=auc[1], delta=auc[1]-auc[0],
            prediction_sha256=fingerprint(binary), lock_sha256=fingerprint(output/f'lock_{fold}.json'),
            seconds=time.perf_counter()-fold_started)
        write_json(output/f'fold_{fold}.json',meta)
        del pair, xf, xv
        gc.collect()
        print(f'Fold {fold}: reference={auc[0]:.9f}, selected={auc[1]:.9f}, delta={auc[1]-auc[0]:+.9f}; {meta["seconds"]:.1f}s',flush=True)
    oof, metrics = np.full((len(y),2),np.nan), []
    for fold,(fit,valid) in enumerate(splits):
        cached = checked_fold(output,fold,fit,valid,y,config,protocol,experiment)
        if cached is not None:
            oof[valid,0],oof[valid,1],meta = cached
            metrics.append(meta)
    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    auc = [float(roc_auc_score(y[measured],p)) for p in oof[measured].T]
    summary = dict(status='complete' if complete else 'partial',folds=metrics,completed_folds=len(metrics),
        n_splits=config.n_splits,device='cpu', reference_nested_oof_auc=auc[0] if complete else None,
        selected_nested_oof_auc=auc[1] if complete else None,
        partial_auc=None if complete else dict(reference=auc[0],selected=auc[1]),
        pooled_delta=auc[1]-auc[0] if complete else None,
        fold_wins=sum(m['delta']>0 for m in metrics),fold_losses=sum(m['delta']<0 for m in metrics),
        fold_ties=sum(m['delta']==0 for m in metrics),current_invocation_seconds=time.perf_counter()-started,
        sum_fold_seconds=sum(m['seconds'] for m in metrics),sealed_evaluated=False,submission_written=False,note=experiment.note)
    write_npz(output/'predictions.npz',ids=train['id'].to_numpy(),y=y.to_numpy(),fold_id=fold_id,
              reference_oof=oof[:,0],selected_oof=oof[:,1])
    write_json(output/'summary.json',summary)
    print(f'Status={summary["status"]}; LightGBM representation delta={summary["pooled_delta"]}',flush=True)
    return summary
