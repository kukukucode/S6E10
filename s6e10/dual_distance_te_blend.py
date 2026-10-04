"""Read-only ablation of checked LGB/XGB distance-TE OOF with frozen weights."""
import hashlib
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .artifacts import ensure_manifest, write_json
from .audit import fingerprint
from .diagnostics import (BASE_EXPERIMENT, CAT_EXPERIMENT, load_checked_oof,
                          producer_sources, read_json, valid_predictions)
from .distance_te_blend import (DEFINITION, VARIANTS, find_blend_inputs,
                               load_checked_te, replace_lgb)

XGB_TE_EXPERIMENT = 'cpu_xgb_distance_target_encoding_nested_v1'
NOTE = ('Read-only ablation of stage13: report original, LGB-TE-only and LGB/XGB-TE blends '
        'with the same stage13 fold-specific inner weights and unchanged CatBoost. '
        'No training, weight search, new selection, sealed scoring or submission CSV. '
        'Old weights are not reoptimized for the new components. This is not the fixed stage08 '
        'submission ensemble. Previously inspected development rows remain exploratory; '
        'no fresh independent evaluation, zero historical selection bias or Public/Private gain claim. '
        'Do not refine weights or features from these outer scores.')


def xgb_te_producer_source():
    """Reproduce stage16 source identity without importing XGBoost or training code."""
    h = hashlib.sha256(producer_sources()[BASE_EXPERIMENT].encode())
    for name in ('distance_te_features', 'xgb_distance_te_comparison', 'feature_comparison',
                 'diagnostics', 'oof_outputs'):
        h.update(f'{name}.py'.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def inspect_xgb_te_run(folder):
    folder = Path(folder).resolve()
    manifest, summary = (read_json(folder / name) for name in ('manifest.json', 'summary.json'))
    n = manifest.get('config', {}).get('n_splits')
    if (manifest.get('experiment') != XGB_TE_EXPERIMENT or type(n) is not int or n < 2
            or summary.get('status') != 'complete' or summary.get('completed_folds') != n
            or summary.get('n_splits') != n):
        raise ValueError(f'Complete stage16 OOF required: {folder}. No automatic training.')
    required = ['split.npz', 'predictions.npz'] + [f'{kind}_{f}.{ext}' for f in range(n)
        for kind, ext in (('fold', 'npz'), ('fold', 'json'), ('lock', 'json'), ('inner', 'npz'))]
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise ValueError('Incomplete stage16 OOF: ' + ', '.join(missing) + '. No automatic training.')
    return folder


def find_xgb_te_run(roots=('/kaggle/input', '/kaggle/working'), override=None):
    if override is not None:
        return inspect_xgb_te_run(override)
    candidates, issues = [], []
    for root in map(Path, roots):
        if root.is_dir():
            for path in sorted(root.rglob('manifest.json')):
                try:
                    if read_json(path).get('experiment') == XGB_TE_EXPERIMENT:
                        candidates.append(inspect_xgb_te_run(path.parent))
                except (OSError, ValueError, AttributeError) as error:
                    issues.append(str(error))
    candidates = sorted(set(candidates))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError('Multiple complete stage16 runs; set XGB_TE_RUN to one exact folder:\n'
                         + '\n'.join(map(str, candidates)))
    raise FileNotFoundError('Complete stage16 Output not found. Keep same-Draft working files '
                            'or attach its saved Notebook Output. No automatic training.\n'
                            + '\n'.join(issues))


def find_dual_blend_inputs(reference=None, lgb_te=None, xgb_te=None,
                           roots=('/kaggle/input', '/kaggle/working')):
    reference, lgb_te = find_blend_inputs(reference=reference, te=lgb_te, roots=roots)
    xgb_te = find_xgb_te_run(roots, xgb_te)
    print('XGBoost distance TE OOF:', xgb_te)
    return reference, lgb_te, xgb_te


def load_checked_xgb_te(run, reference, rows, y, fold_id, base_pred, reference_identity):
    run, reference = inspect_xgb_te_run(run), Path(reference)
    base = reference / 'base'
    base_manifest = read_json(base / 'manifest.json')
    provenance = {}
    def record(name):
        path = run / name
        provenance[name] = fingerprint(path)
        return path
    manifest = read_json(record('manifest.json'))
    protocol, config = base_manifest['selection_protocol'], base_manifest['config']
    if (manifest['input_sha256'] != base_manifest['input_sha256']
            or manifest['config'] != config or manifest['protocol'] != protocol
            or manifest['model_parameters'] != base_manifest['xgb_parameters']
            or manifest['candidates'] != list(VARIANTS) or manifest['feature_definition'] != DEFINITION
            or manifest['source_sha256'] != xgb_te_producer_source()
            or manifest.get('schema_version') != 1 or manifest.get('scope') != 'XGBoost component only'
            or manifest.get('tie_break') != 'raw for tied or small inner gains'
            or any(manifest.get(k) is not False for k in
                   ('ensemble_weights_changed', 'sealed_evaluated', 'submission_written'))):
        raise ValueError('Stage16 data/source/config/protocol/feature identity differs from reference.')
    if any(manifest['versions'].get(k) != base_manifest['versions'].get(k)
           for k in ('python', 'numpy', 'pandas', 'lightgbm', 'xgboost', 'sklearn', 'scipy', 'platform')):
        raise ValueError('Stage16/reference producer runtime versions differ. No automatic training.')
    # A reused stage05 control may record only the base artifacts; either must be exact.
    raw_identity = manifest.get('raw_reference_artifact_sha256')
    base_identity = {k.removeprefix('base/'): v for k, v in reference_identity.items() if k.startswith('base/')}
    if not isinstance(raw_identity, dict) or (raw_identity and raw_identity not in (reference_identity, base_identity)):
        raise ValueError('Stage16 reused raw reference artifact identity differs.')
    with np.load(base / 'split.npz', allow_pickle=False) as saved:
        expected = {key: saved[key].copy() for key in
                    ('ids', 'development', 'sealed', 'development_fold_id')}
    split_hash = hashlib.sha256(expected['ids'].tobytes() + expected['development'].tobytes()
                                + expected['sealed'].tobytes() + fold_id.tobytes()).hexdigest()
    if manifest['split_sha256'] != split_hash:
        raise ValueError('Stage16 split hash differs from reference.')
    with np.load(record('split.npz'), allow_pickle=False) as saved:
        if any(not np.array_equal(saved[key], value) for key, value in expected.items()):
            raise ValueError('Stage16 split arrays differ from reference.')
    record('summary.json')
    selected, locks, dtypes = np.full(len(y), np.nan), [], []
    for fold in range(config['n_splits']):
        valid, outer_fit = np.flatnonzero(fold_id == fold), np.flatnonzero(fold_id != fold)
        fit, inner_valid = train_test_split(outer_fit, test_size=protocol['inner_valid_fraction'],
                                            random_state=protocol['inner_seed'] + fold, stratify=y[outer_fit])
        fit, inner_valid = np.sort(fit), np.sort(inner_valid)
        meta, lock = (read_json(record(f'{kind}_{fold}.json')) for kind in ('fold', 'lock'))
        binary, inner_path = record(f'fold_{fold}.npz'), record(f'inner_{fold}.npz')
        if (meta['prediction_sha256'] != provenance[f'fold_{fold}.npz']
                or meta['lock_sha256'] != provenance[f'lock_{fold}.json']
                or lock['inner_prediction_sha256'] != provenance[f'inner_{fold}.npz']):
            raise ValueError('Stage16 prediction/inner/lock hash mismatch.')
        if (any(meta.get(k) != v for k, v in lock.items()) or lock['fold'] != fold
                or lock.get('selection_scope') != 'inner development only'
                or lock['te_seed'] != config['seed'] + fold or set(lock['inner']) != set(VARIANTS)
                or any(lock.get(k) is not False for k in
                       ('outer_labels_used', 'sealed_labels_used', 'leaderboard_used'))):
            raise ValueError('Stage16 selection lock is inconsistent.')
        with np.load(inner_path, allow_pickle=False) as a:
            if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], inner_valid)):
                raise ValueError('Stage16 inner indices differ from reference.')
            inner = {name: a[name].copy() for name in VARIANTS}
        valid_predictions(np.column_stack(list(inner.values())), len(inner_valid), 2)
        for name, p in inner.items():
            info = lock['inner'][name]
            if (not np.isfinite(info['auc']) or abs(roc_auc_score(y[inner_valid], p) - info['auc']) > 1e-12
                    or info['hit_round_cap'] is not False
                    or type(info['best_iteration']) is not int or type(info['evaluated_rounds']) is not int
                    or not 1 <= info['best_iteration'] <= info['evaluated_rounds'] < config['max_rounds']):
                raise ValueError('Stage16 inner AUC/rounds disagree with selection lock.')
        chosen = max(VARIANTS, key=lambda name: lock['inner'][name]['auc'])
        if lock['inner'][chosen]['auc'] - lock['inner']['raw']['auc'] <= protocol['min_inner_gain']:
            chosen = 'raw'
        if lock['selected_variant'] != chosen or lock['selected_rounds'] != lock['inner'][chosen]['best_iteration']:
            raise ValueError('Stage16 decision differs from frozen inner rule.')
        block = read_json(base / f'lock_{fold}.json')
        with np.load(base / f'inner_{fold}.npz', allow_pickle=False) as a:
            if not (np.array_equal(a['xgb_pred'], inner['raw']) and a['xgb_pred'].dtype == inner['raw'].dtype
                    and np.array_equal(a['valid_indices'], inner_valid)
                    and block['xgb_rounds'] == lock['inner']['raw']['best_iteration']
                    and block['xgb_evaluated_rounds'] == lock['inner']['raw']['evaluated_rounds']):
                raise ValueError('Stage16 raw inner baseline differs from stage13.')
        with np.load(binary, allow_pickle=False) as a:
            raw, p = a['raw_pred'].copy(), a['selected_pred'].copy()
            valid_predictions(np.column_stack((raw, p)), len(valid), 2)
            if not (np.array_equal(a['valid_indices'], valid) and np.array_equal(raw, base_pred[valid, 1])
                    and raw.dtype == p.dtype == inner['raw'].dtype
                    and (chosen != 'raw' or np.array_equal(raw, p))):
                raise ValueError('Stage16 outer indices/raw baseline/dtypes differ from stage13.')
        selected[valid] = p
        dtypes.append(p.dtype)
        locks.append(lock)
    with np.load(record('predictions.npz'), allow_pickle=False) as a:
        if not (np.array_equal(a['ids'], rows['id']) and np.array_equal(a['y'], y)
                and np.array_equal(a['fold_id'], fold_id) and np.array_equal(a['raw_oof'], base_pred[:, 1])
                and np.array_equal(a['selected_oof'], selected)):
            raise ValueError('Stage16 aggregate OOF differs from checked folds.')
    return selected, dtypes, locks, manifest, provenance


def run_dual_distance_te_blend(data, reference, lgb_te, xgb_te, output):
    started = time.perf_counter()
    reference, lgb_te, xgb_te, output = (Path(p).resolve() for p in (reference, lgb_te, xgb_te, output))
    for source in (reference, lgb_te, xgb_te, Path(data).resolve()):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Blend output must be separate from source OOF and competition Input.')
    rows, y, fold_id, pred, _, producer, base_identity = load_checked_oof(data, reference)
    if producer['experiment'] != CAT_EXPERIMENT:
        raise ValueError('Complete stage13/07 CatBoost OOF required.')
    lgb, lgb_locks, lgb_manifest, lgb_identity = load_checked_te(lgb_te, reference, rows, y, fold_id, pred)
    xgb, dtypes, xgb_locks, xgb_manifest, xgb_identity = load_checked_xgb_te(
        xgb_te, reference, rows, y, fold_id, pred, base_identity)
    weights = []
    for fold in range(producer['config']['n_splits']):
        wx = read_json(reference / 'base' / f'lock_{fold}.json')['xgb_weight']
        wc = read_json(reference / f'lock_{fold}.json')['cat_weight']
        weights.append(dict(fold=fold, xgb_weight=wx, cat_weight=wc,
                            family_weights={'lgb': (1-wc)*(1-wx), 'xgb': (1-wc)*wx, 'cat': wc},
                            lgb_variant=lgb_locks[fold]['selected_variant'],
                            xgb_variant=xgb_locks[fold]['selected_variant'], xgb_dtype=str(dtypes[fold])))
    source_hash = hashlib.sha256()
    for name in ('dual_distance_te_blend', 'distance_te_blend', 'diagnostics', 'oof_outputs',
                 'audit', 'data', 'artifacts', 'split'):
        source_hash.update(f'{name}.py'.encode())
        source_hash.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    ensure_manifest(output, dict(experiment='cpu_dual_distance_te_frozen_blend_v1',
        source_sha256=source_hash.hexdigest(), reference_manifest=producer,
        lgb_te_manifest=lgb_manifest, xgb_te_manifest=xgb_manifest,
        reference_artifact_sha256=base_identity, lgb_te_artifact_sha256=lgb_identity,
        xgb_te_artifact_sha256=xgb_identity, frozen_fold_weights=weights,
        versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__),
        training_performed=False, weight_search_performed=False, selection_performed=False,
        sealed_evaluated=False, submission_written=False))
    write_json(output / 'lock.json', dict(weights=weights, weight_source='stage13 inner selection locks',
                                        selection_performed=False, outer_labels_used_for_selection=False))
    replacement, lgb_only, folds = np.full(len(y), np.nan), np.full(len(y), np.nan), []
    for item in weights:
        fold, wx, wc = item['fold'], item['xgb_weight'], item['cat_weight']
        mask = fold_id == fold
        with np.load(reference / 'base' / f'inner_{fold}.npz', allow_pickle=False) as a:
            raw_dtype = a['xgb_pred'].dtype
        lgb_only[mask] = replace_lgb(lgb[mask], pred[mask, 1], pred[mask, 3], raw_dtype, wx, wc)
        replacement[mask] = replace_lgb(lgb[mask], xgb[mask], pred[mask, 3], dtypes[fold], wx, wc)
        before, single, after = (float(roc_auc_score(y[mask], p[mask]))
                                for p in (pred[:, 4], lgb_only, replacement))
        folds.append(dict(item, rows=int(mask.sum()), reference_auc=before, lgb_only_auc=single,
                          replacement_auc=after, delta=after-before, delta_vs_lgb_only=after-single))
    valid_predictions(np.column_stack((lgb_only, replacement)), len(y), 2)
    before, single, after = (float(roc_auc_score(y, p)) for p in (pred[:, 4], lgb_only, replacement))
    summary = dict(status='complete', rows=len(y), folds=folds, reference_nested_oof_auc=before,
        lgb_only_nested_oof_auc=single, replacement_nested_oof_auc=after,
        pooled_delta=after-before, delta_vs_lgb_only=after-single,
        fold_wins=sum(f['delta'] > 0 for f in folds), fold_losses=sum(f['delta'] < 0 for f in folds),
        fold_ties=sum(f['delta'] == 0 for f in folds),
        fold_wins_vs_lgb_only=sum(f['delta_vs_lgb_only'] > 0 for f in folds),
        training_performed=False, weight_search_performed=False, selection_performed=False,
        sealed_evaluated=False, submission_written=False, row_level_output_written=False,
        seconds=time.perf_counter()-started, note=NOTE)
    write_json(output / 'summary.json', summary)
    print(f'Checked {len(y):,} aligned OOF rows; dual-TE delta={after-before:+.9f}, '
          f'versus LGB-TE-only={after-single:+.9f}. No training or weight search.', flush=True)
    return summary
