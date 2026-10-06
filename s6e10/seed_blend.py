"""Read-only seed-average/CatBoost comparison with inner-only coarse weights."""
import hashlib
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json
from .cat_te_blend import WEIGHTS, choose_weight, find_cat_te_run, load_checked_cat_te
from .diagnostics import CAT_EXPERIMENT, find_oof_run, load_checked_oof, valid_predictions
from .seed_oof import find_seed_run, load_checked_seeds

NOTE = ('Read-only comparison: seed42 LGB plus stage19 inner-selected CatBoost, fixed three-seed '
        'LGB average with the same Cat weight, and the average with its own inner-only Cat weight. '
        'All three LGB/TE seeds are always averaged equally; no best-seed selection. '
        'Coarse Cat weights are locked for all folds before new outer blend scoring. '
        'Different seed/Cat producer runtimes are recorded for arithmetic only, not training-cache reuse. '
        'No training, XGB blending, sealed scoring, submission CSV or outer-selected winner. '
        'This does not evaluate the globally selected stage31 submission procedure. Historical '
        'feature/capacity/experiment choices and development reuse remain exploratory, not independent '
        'evidence, zero selection bias or a Public/Private gain claim. Do not refine the seed set or grid '
        'from these outer scores.')


def find_seed_blend_inputs(reference=None, cat_te=None, seeds=None, roots=('/kaggle/input','/kaggle/working')):
    runs = (find_oof_run(roots=roots, override=reference, report=True),
            find_cat_te_run(roots, cat_te), find_seed_run(roots, seeds))
    print('Reference13 / Cat19 / seeds32:', *runs, sep='\n', flush=True)
    return runs


def run_seed_blend(data, reference, cat_te, seeds, output):
    started = time.perf_counter()
    data, reference, cat_te, seeds, output = map(lambda p:Path(p).resolve(), (data, reference, cat_te, seeds, output))
    for source in (data, reference, cat_te, seeds):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Blend output must be separate from source OOF and competition Input.')
    rows, y, fold_id, pred, _, producer, identity = load_checked_oof(data, reference)
    if producer['experiment'] != CAT_EXPERIMENT:
        raise ValueError('Complete stage13/07 CatBoost OOF required to verify stage19 controls.')
    cat, cat_locks, cm, ci = load_checked_cat_te(cat_te, reference, rows, y, fold_id, pred, identity)
    single, average, _, sm, si = load_checked_seeds(seeds, reference, rows, y, fold_id, producer)
    threshold, locks = producer['protocol']['min_inner_gain'], []
    for fold in range(producer['config']['n_splits']):
        with (np.load(seeds/f'inner_{fold}.npz', allow_pickle=False) as a,
              np.load(cat_te/f'inner_{fold}.npz', allow_pickle=False) as b):
            iv = a['valid_indices']
            if not np.array_equal(iv, b['valid_indices']) or not np.array_equal(a['fit_indices'], b['fit_indices']):
                raise ValueError('Stage32/19 inner partitions are not aligned.')
            p, c = a['predictions'], b[cat_locks[fold]['selected_variant']]
            wr, sr = choose_weight(y[iv], p[:,0], c, threshold)
            wa, sa = choose_weight(y[iv], p.mean(axis=1), c, threshold)
            locks.append(dict(fold=fold, cat_variant=cat_locks[fold]['selected_variant'],
                reference_cat_weight=wr, average_cat_weight=wa,
                reference_inner_auc=sr, average_inner_auc=sa))
    h = hashlib.sha256()
    for name in ('seed_blend', 'seed_oof', 'capacity_oof', 'frequency_oof', 'profile_oof', 'cat_te_blend',
                 'dual_distance_te_blend', 'distance_te_blend', 'diagnostics', 'oof_outputs', 'audit', 'data', 'split', 'artifacts'):
        h.update(f'{name}.py'.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    ensure_manifest(output, dict(experiment='cpu_seed_average_cat_blend_v1', source_sha256=h.hexdigest(),
        reference_manifest=producer, cat_manifest=cm, seed_manifest=sm,
        reference_artifact_sha256=identity, cat_artifact_sha256=ci, seed_artifact_sha256=si,
        seed_weights=[1/3]*3, cat_weight_grid=list(WEIGHTS), min_inner_gain=threshold,
        versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__),
        training_performed=False, sealed_evaluated=False, submission_written=False))
    write_json(output/'lock.json', dict(folds=locks, selection_scope='each outer training partition inner labels only',
        outer_labels_used=False, sealed_labels_used=False, leaderboard_used=False))
    predictions, folds = np.full((len(y),3), np.nan), []
    for item in locks:
        mask = fold_id == item['fold']
        wr, wa = item['reference_cat_weight'], item['average_cat_weight']
        predictions[mask] = np.column_stack(((1-wr)*single[mask]+wr*cat[mask],
            (1-wr)*average[mask]+wr*cat[mask], (1-wa)*average[mask]+wa*cat[mask]))
        auc = [float(roc_auc_score(y[mask], p)) for p in predictions[mask].T]
        folds.append(dict(item, reference_auc=auc[0], frozen_weight_auc=auc[1], inner_weight_auc=auc[2],
            frozen_delta=auc[1]-auc[0], inner_delta=auc[2]-auc[0], inner_vs_frozen_delta=auc[2]-auc[1]))
    valid_predictions(predictions, len(y), 3)
    auc = [float(roc_auc_score(y, p)) for p in predictions.T]
    counts = {name: dict(wins=sum(f[key]>0 for f in folds), losses=sum(f[key]<0 for f in folds),
        ties=sum(f[key]==0 for f in folds)) for name,key in (('frozen', 'frozen_delta'), ('inner', 'inner_delta'))}
    summary = dict(status='complete', rows=len(y), folds=folds, reference_nested_oof_auc=auc[0],
        frozen_weight_nested_oof_auc=auc[1], inner_weight_nested_oof_auc=auc[2], frozen_delta=auc[1]-auc[0],
        inner_delta=auc[2]-auc[0], inner_vs_frozen_delta=auc[2]-auc[1], fold_counts=counts,
        seconds=time.perf_counter()-started, training_performed=False, weight_selection_scope='inner only',
        outer_winner_selected=False, sealed_evaluated=False, submission_written=False,
        row_level_output_written=False, note=NOTE)
    write_json(output/'summary.json', summary)
    print(f'Checked {len(y):,} aligned OOF rows; frozen seed-blend delta={auc[1]-auc[0]:+.9f}, '
          f'inner-weight delta={auc[2]-auc[0]:+.9f}. No training.', flush=True)
    return summary
