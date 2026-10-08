"""Replace one LGB component while keeping the original CatBoost blend rule fixed."""
import hashlib
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json
from .cat_te_blend import WEIGHTS, choose_weight, load_checked_cat_te
from .diagnostics import CAT_EXPERIMENT, load_checked_oof, valid_predictions
from .seed_oof import load_checked_seeds
from .seed_blend import find_seed_blend_inputs
from .original_model_oof import find_original_model_run, load_checked_original_model

NOTE = ('Read-only stage34-reference ablation: seed42 LGB plus stage19 inner-selected CatBoost, '
        'then replace only LGB with stage37 inner-selected source-probability predictions. '
        'Replay the original coarse Cat weight rule using stage32 seed42 and stage19 inner predictions; '
        'stage37 predictions never enter weight fitting. Lock every fold before new blend scoring. '
        'Stage37 raw inner/outer controls must exactly match stage32, including rounds and partitions. '
        'Producer runtimes and source recipe hashes are recorded for arithmetic only; no training cache reuse, '
        'source refitting or independent model reconstruction. No new weight search, training, XGB blending, '
        'sealed scoring, submission CSV or outer-selected winner. This does not evaluate stage31 submission '
        'or stage34 three-seed averaging. Predictor-dependent source purging does not prove independence; '
        'historically inspected development and experiment choices remain exploratory, not independent '
        'evidence, zero selection bias or a Public/Private gain claim. Do not refine the recipe or grid '
        'from these outer scores.')


def find_original_model_blend_inputs(reference=None, cat_te=None, seeds=None, original_model=None,
                                     roots=('/kaggle/input','/kaggle/working')):
    runs = (*find_seed_blend_inputs(reference, cat_te, seeds, roots),
            find_original_model_run(roots, original_model))
    print('Source-probability37:', runs[-1], flush=True)
    return runs


def run_original_model_blend(data, reference, cat_te, seeds, original_model, output):
    started = time.perf_counter()
    data, reference, cat_te, seeds, original_model, output = map(
        lambda p:Path(p).resolve(), (data, reference, cat_te, seeds, original_model, output))
    for source in (data, reference, cat_te, seeds, original_model):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Blend output must be separate from source OOF and competition Input.')
    rows, y, fold_id, pred, _, producer, identity = load_checked_oof(data, reference)
    if producer['experiment'] != CAT_EXPERIMENT:
        raise ValueError('Complete stage13/07 CatBoost OOF required to verify stage19 controls.')
    cat, cat_locks, cm, ci = load_checked_cat_te(cat_te, reference, rows, y, fold_id, pred, identity)
    single, _, seed_locks, sm, si = load_checked_seeds(seeds, reference, rows, y, fold_id, producer)
    _, replacement, source_locks, om, oi = load_checked_original_model(
        original_model, seeds, rows, y, fold_id, sm, seed_locks, single, producer)
    threshold, locks = producer['protocol']['min_inner_gain'], []
    for fold in range(producer['config']['n_splits']):
        with (np.load(seeds/f'inner_{fold}.npz', allow_pickle=False) as a,
              np.load(cat_te/f'inner_{fold}.npz', allow_pickle=False) as b):
            iv = a['valid_indices']
            if not np.array_equal(iv, b['valid_indices']) or not np.array_equal(a['fit_indices'], b['fit_indices']):
                raise ValueError('Stage32/19 inner partitions are not aligned.')
            p, c = a['predictions'], b[cat_locks[fold]['selected_variant']]
            wr, sr = choose_weight(y[iv], p[:,0], c, threshold)
            locks.append(dict(fold=fold, cat_variant=cat_locks[fold]['selected_variant'],
                cat_weight=wr, reference_inner_auc=sr,
                lgb_variant=source_locks[fold]['selected_variant']))
    h = hashlib.sha256()
    for name in ('original_model_blend', 'original_model_oof', 'seed_blend', 'seed_oof', 'capacity_oof', 'frequency_oof', 'profile_oof', 'cat_te_blend',
                 'dual_distance_te_blend', 'distance_te_blend', 'diagnostics', 'oof_outputs', 'audit', 'data', 'split', 'artifacts'):
        h.update(f'{name}.py'.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    ensure_manifest(output, dict(experiment='cpu_original_model_cat_blend_v1', source_sha256=h.hexdigest(),
        reference_manifest=producer, cat_manifest=cm, seed_manifest=sm, original_model_manifest=om,
        reference_artifact_sha256=identity, cat_artifact_sha256=ci, seed_artifact_sha256=si, original_model_artifact_sha256=oi,
        lgb_control_seed=42, new_predictions_used_for_weight_fitting=False, cat_weight_grid=list(WEIGHTS), min_inner_gain=threshold,
        versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__),
        training_performed=False, sealed_evaluated=False, submission_written=False))
    write_json(output/'lock.json', dict(folds=locks, selection_scope='each outer training partition inner labels only',
        outer_labels_used=False, sealed_labels_used=False, leaderboard_used=False))
    predictions, folds = np.full((len(y),2), np.nan), []
    for item in locks:
        mask = fold_id == item['fold']
        wr = item['cat_weight']
        predictions[mask] = np.column_stack(((1-wr)*single[mask]+wr*cat[mask],
            (1-wr)*replacement[mask]+wr*cat[mask]))
        auc = [float(roc_auc_score(y[mask], p)) for p in predictions[mask].T]
        folds.append(dict(item, reference_auc=auc[0], replacement_auc=auc[1], delta=auc[1]-auc[0]))
    valid_predictions(predictions, len(y), 2)
    auc = [float(roc_auc_score(y, p)) for p in predictions.T]
    counts = dict(wins=sum(f['delta']>0 for f in folds), losses=sum(f['delta']<0 for f in folds),
                  ties=sum(f['delta']==0 for f in folds))
    summary = dict(status='complete', rows=len(y), folds=folds, reference_nested_oof_auc=auc[0],
        replacement_nested_oof_auc=auc[1], pooled_delta=auc[1]-auc[0], fold_counts=counts,
        seconds=time.perf_counter()-started, training_performed=False,
        weight_selection_scope='replay original stage34-reference inner rule; fixed for both blends',
        new_predictions_used_for_weight_fitting=False, outer_winner_selected=False,
        sealed_evaluated=False, submission_written=False, row_level_output_written=False, note=NOTE)
    write_json(output/'summary.json', summary)
    print(f'Checked {len(y):,} aligned OOF rows; fixed-weight source-probability blend '
          f'delta={auc[1]-auc[0]:+.9f}. No training or new weight search.', flush=True)
    return summary
