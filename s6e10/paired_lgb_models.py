"""Nested model-pair evaluation without changing earlier hashed producers."""
import gc
import hashlib
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .paired_lgb import checked_fold, select_pair, valid_prediction
from .split import make_splits


@dataclass(frozen=True)
class FrozenLGBModelPair:
    name: str
    variants: tuple[str, str]
    build_features: Callable
    fit_inner: Callable
    fit_outer: Callable
    model_parameters: Callable
    source_fingerprint: Callable
    feature_definition: dict
    note: str

    def __post_init__(self):
        if len(self.variants) != 2 or len(set(self.variants)) != 2:
            raise ValueError('Exactly two distinct frozen model candidates are required')


def run_model_pair(data, output, experiment, config=None, protocol=None, folds=None, expected_hashes=None):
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
        versions=runtime_versions(),
        model_parameters={name: experiment.model_parameters(config, name) for name in experiment.variants},
        split_sha256=hashlib.sha256(ids.tobytes()+development.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        protocol={k:v for k,v in protocol.to_dict().items() if k not in ('candidates','tie_break')},
        candidates=list(experiment.variants), tie_break='prefer first capacity for tied or small inner gains',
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
            model = experiment.fit_inner(xf, y.iloc[fit], xv, y.iloc[valid], config, name)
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
            model = experiment.fit_outer(xf, y.iloc[outer_fit], config, inner[name]['best_iteration'], name)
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
    print(f'Status={summary["status"]}; LightGBM capacity delta={summary["pooled_delta"]}',flush=True)
    return summary
