"""Compare checked OOF blends by replacing LGB; no training or weight search."""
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
from .diagnostics import (CAT_EXPERIMENT, PRODUCER_FILES, find_oof_run,
                          load_checked_oof, read_json, valid_predictions)

TE_EXPERIMENT = 'cpu_distance_target_encoding_nested_v1'
VARIANTS = ('raw', 'distance_target_encoding')
DEFINITION = {
    'added_features': ['distance_target_encoding'], 'raw_columns_kept': True,
    'smoothing': 100.0, 'te_folds': 5, 'seed_rule': 'config.seed + outer fold',
    'te_splitter': 'shuffled KFold, label independent',
    'training_encoding': 'exclude the entire TE held partition',
    'validation_encoding': 'current model fit partition only',
    'unknown_distance': 'current fit prior', 'missing_distance': 'separate category',
    'distance_rounding': False, 'output_dtype': 'float32',
}
NOTE = ('Ablation of the stage13 nested ensemble: replace only its LGB prediction with '
        'the stage14 inner-selected prediction and keep stage13 fold-specific XGB/CatBoost weights. '
        'No weight search, training, submission CSV or sealed scoring. CatBoost inner predictions '
        'were not saved, so weights are not reselected for the new component. This is not the '
        'fixed stage08 submission ensemble. Previously inspected development rows are exploratory; '
        'no fresh independent evaluation or zero historical selection-bias claim. '
        'Do not refine weights, features or thresholds from these outer scores.')


def te_producer_source():
    """Reproduce stage14 identity from text without importing training modules."""
    root = Path(__file__).parent
    def source(name):
        return (root / f'{name}.py').read_text(encoding='utf-8').encode()
    core = hashlib.sha256()
    for name in PRODUCER_FILES[:7]:
        core.update(f'{name}.py'.encode())
        core.update(source(name))
    nested = hashlib.sha256(core.hexdigest().encode())
    for name in ('rating_features', 'nested', 'sealed'):
        nested.update(f'{name}.py'.encode())
        nested.update(source(name))
    te = hashlib.sha256(nested.hexdigest().encode())
    for name in ('distance_te_features', 'distance_te_comparison', 'feature_comparison'):
        te.update(f'{name}.py'.encode())
        te.update(source(name))
    return te.hexdigest()


def inspect_te_run(folder):
    folder = Path(folder)
    manifest = read_json(folder / 'manifest.json')
    summary = read_json(folder / 'summary.json')
    n = manifest.get('config', {}).get('n_splits')
    if (manifest.get('experiment') != TE_EXPERIMENT or type(n) is not int or n < 2
            or summary.get('status') != 'complete' or summary.get('completed_folds') != n
            or summary.get('n_splits') != n):
        raise ValueError(f'Complete stage14 OOF required: {folder}. No automatic training.')
    required = ['manifest.json', 'summary.json', 'split.npz', 'predictions.npz']
    required += [f'{kind}_{f}.{ext}' for f in range(n)
                 for kind, ext in (('fold', 'npz'), ('fold', 'json'), ('lock', 'json'), ('inner', 'npz'))]
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise ValueError('Incomplete stage14 OOF: ' + ', '.join(missing) + '. No automatic training.')
    return folder.resolve()


def find_te_run(roots=('/kaggle/input', '/kaggle/working'), override=None):
    if override is not None:
        return inspect_te_run(override)
    candidates, issues = [], []
    for root in map(Path, roots):
        if root.is_dir():
            for path in sorted(root.rglob('manifest.json')):
                try:
                    if read_json(path).get('experiment') == TE_EXPERIMENT:
                        candidates.append(inspect_te_run(path.parent))
                except (OSError, ValueError, AttributeError) as error:
                    issues.append(str(error))
    candidates = sorted(set(candidates))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError('Multiple complete stage14 runs; set TE_RUN to one exact folder:\n'
                         + '\n'.join(map(str, candidates)))
    raise FileNotFoundError('Complete stage14 Output not found. Keep its same-Draft working files '
                            'or attach its saved Notebook Output. Do not rerun training automatically.\n'
                            + '\n'.join(issues))


def find_blend_inputs(reference=None, te=None, roots=('/kaggle/input', '/kaggle/working')):
    reference = find_oof_run(roots=roots, override=reference, report=True)
    if read_json(reference / 'manifest.json')['experiment'] != CAT_EXPERIMENT:
        raise ValueError('Stage13/07 complete CatBoost Output required; stage05 alone is insufficient.')
    te = find_te_run(roots, te)
    print('Reference OOF:', reference, '\nDistance TE OOF:', te)
    return reference, te


def load_checked_te(run, reference, rows, y, fold_id, base_pred):
    run, reference = inspect_te_run(run), Path(reference)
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
            or manifest['model_parameters'] != base_manifest['lgb_parameters']
            or manifest['candidates'] != list(VARIANTS) or manifest['feature_definition'] != DEFINITION
            or manifest['source_sha256'] != te_producer_source()
            or manifest.get('schema_version') != 1
            or manifest.get('scope') != 'LightGBM component only'
            or manifest.get('tie_break') != 'raw for tied or small inner gains'
            or manifest.get('ensemble_weights_changed') is not False
            or manifest.get('sealed_evaluated') is not False
            or manifest.get('submission_written') is not False):
        raise ValueError('Stage14 data/source/config/protocol/feature identity differs from reference.')
    if any(manifest['versions'].get(k) != base_manifest['versions'].get(k)
           for k in ('python', 'numpy', 'pandas', 'lightgbm', 'sklearn', 'scipy', 'platform')):
        raise ValueError('Stage14/reference producer runtime versions differ. Do not retrain automatically.')
    with np.load(base / 'split.npz', allow_pickle=False) as saved:
        expected = {key: saved[key].copy() for key in
                    ('ids', 'development', 'sealed', 'development_fold_id')}
    split_hash = hashlib.sha256(expected['ids'].tobytes() + expected['development'].tobytes()
                                + expected['sealed'].tobytes() + fold_id.tobytes()).hexdigest()
    if manifest['split_sha256'] != split_hash:
        raise ValueError('Stage14 split hash differs from reference.')
    with np.load(record('split.npz'), allow_pickle=False) as saved:
        if any(not np.array_equal(saved[key], value) for key, value in expected.items()):
            raise ValueError('Stage14 split arrays differ from reference.')
    record('summary.json')
    selected, locks = np.full(len(y), np.nan), []
    for fold in range(config['n_splits']):
        valid = np.flatnonzero(fold_id == fold)
        outer_fit = np.flatnonzero(fold_id != fold)
        fit, inner_valid = train_test_split(outer_fit, test_size=protocol['inner_valid_fraction'],
                                            random_state=protocol['inner_seed'] + fold,
                                            stratify=y[outer_fit])
        fit, inner_valid = np.sort(fit), np.sort(inner_valid)
        meta = read_json(record(f'fold_{fold}.json'))
        lock = read_json(record(f'lock_{fold}.json'))
        binary, inner_path = record(f'fold_{fold}.npz'), record(f'inner_{fold}.npz')
        if (meta['prediction_sha256'] != fingerprint(binary)
                or meta['lock_sha256'] != provenance[f'lock_{fold}.json']
                or lock['inner_prediction_sha256'] != fingerprint(inner_path)):
            raise ValueError('Stage14 prediction/inner/lock hash mismatch.')
        if (any(meta.get(k) != v for k, v in lock.items()) or lock['fold'] != fold
                or lock.get('selection_scope') != 'inner development only'
                or lock['te_seed'] != config['seed'] + fold
                or any(lock.get(k) is not False for k in
                       ('outer_labels_used', 'sealed_labels_used', 'leaderboard_used'))
                or set(lock['inner']) != set(VARIANTS)):
            raise ValueError('Stage14 selection lock is inconsistent.')
        with np.load(inner_path, allow_pickle=False) as a:
            if not (np.array_equal(a['fit_indices'], fit)
                    and np.array_equal(a['valid_indices'], inner_valid)):
                raise ValueError('Stage14 inner indices differ from reference.')
            inner = {name: a[name].copy() for name in VARIANTS}
        valid_predictions(np.column_stack(list(inner.values())), len(inner_valid), 2)
        for name, pred in inner.items():
            info = lock['inner'][name]
            if (abs(roc_auc_score(y[inner_valid], pred) - info['auc']) > 1e-12
                    or not np.isfinite(info['auc']) or info['hit_round_cap'] is not False
                    or not 1 <= info['best_iteration'] <= info['evaluated_rounds'] < config['max_rounds']):
                raise ValueError('Stage14 inner AUC/rounds disagree with selection lock.')
        chosen = max(VARIANTS, key=lambda name: lock['inner'][name]['auc'])
        if lock['inner'][chosen]['auc'] - lock['inner']['raw']['auc'] <= protocol['min_inner_gain']:
            chosen = 'raw'
        if lock['selected_variant'] != chosen or lock['selected_rounds'] != lock['inner'][chosen]['best_iteration']:
            raise ValueError('Stage14 decision differs from frozen inner rule.')
        block = read_json(base / f'lock_{fold}.json')
        with np.load(base / f'inner_{fold}.npz', allow_pickle=False) as a:
            if not (np.array_equal(a['lgb_pred'], inner['raw'])
                    and np.array_equal(a['valid_indices'], inner_valid)
                    and block['lgb_rounds'] == lock['inner']['raw']['best_iteration']
                    and block['lgb_evaluated_rounds'] == lock['inner']['raw']['evaluated_rounds']):
                raise ValueError('Stage14 raw inner baseline differs from stage13.')
        with np.load(binary, allow_pickle=False) as a:
            raw, pred = a['raw_pred'].copy(), a['selected_pred'].copy()
            valid_predictions(np.column_stack((raw, pred)), len(valid), 2)
            if not (np.array_equal(a['valid_indices'], valid) and np.array_equal(raw, base_pred[valid, 0])
                    and (chosen != 'raw' or np.array_equal(raw, pred))):
                raise ValueError('Stage14 outer indices/raw baseline differ from stage13.')
        selected[valid] = pred
        locks.append(lock)
    with np.load(record('predictions.npz'), allow_pickle=False) as a:
        if not (np.array_equal(a['ids'], rows['id']) and np.array_equal(a['y'], y)
                and np.array_equal(a['fold_id'], fold_id) and np.array_equal(a['raw_oof'], base_pred[:, 0])
                and np.array_equal(a['selected_oof'], selected)):
            raise ValueError('Stage14 aggregate OOF differs from checked folds.')
    return selected, locks, manifest, provenance


def replace_lgb(selected, xgb, cat, xgb_dtype, xgb_weight, cat_weight):
    # Producer multiplies XGB in its original dtype before summing with LGB.
    base = (1-xgb_weight)*selected + xgb_weight*xgb.astype(xgb_dtype)
    return (1-cat_weight)*base + cat_weight*cat


def run_distance_te_blend(data, reference, te, output):
    started = time.perf_counter()
    reference, te, output = (Path(p).resolve() for p in (reference, te, output))
    for source in (reference, te, Path(data).resolve()):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Blend output must be separate from source OOF and competition Input.')
    rows, y, fold_id, pred, _, producer, base_identity = load_checked_oof(data, reference)
    if producer['experiment'] != CAT_EXPERIMENT:
        raise ValueError('Complete stage13/07 CatBoost OOF required.')
    selected, te_locks, te_manifest, te_identity = load_checked_te(te, reference, rows, y, fold_id, pred)
    source = hashlib.sha256()
    for name in ('distance_te_blend', 'diagnostics', 'oof_outputs', 'audit', 'data', 'artifacts', 'split'):
        source.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    weights = []
    for fold in range(producer['config']['n_splits']):
        wx = read_json(reference / 'base' / f'lock_{fold}.json')['xgb_weight']
        wc = read_json(reference / f'lock_{fold}.json')['cat_weight']
        weights.append({'fold': fold, 'xgb_weight': wx, 'cat_weight': wc,
                        'family_weights': {'lgb': (1-wc)*(1-wx), 'xgb': (1-wc)*wx, 'cat': wc},
                        'lgb_variant': te_locks[fold]['selected_variant']})
    ensure_manifest(output, {'experiment': 'cpu_distance_te_frozen_blend_v1',
                             'source_sha256': source.hexdigest(), 'reference_manifest': producer,
                             'te_manifest': te_manifest, 'reference_artifact_sha256': base_identity,
                             'te_artifact_sha256': te_identity, 'frozen_fold_weights': weights,
                             'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                                          'sklearn': sklearn.__version__},
                             'training_performed': False, 'weight_search_performed': False,
                             'sealed_evaluated': False, 'submission_written': False})
    # Freeze the existing decisions before evaluating the replacement ensemble.
    write_json(output / 'lock.json', {'weights': weights, 'weight_source': 'stage13 inner selection locks',
                                     'selection_performed': False, 'outer_labels_used_for_selection': False})
    replacement, folds = np.full(len(y), np.nan), []
    for item in weights:
        fold, wx, wc = item['fold'], item['xgb_weight'], item['cat_weight']
        mask = fold_id == fold
        with np.load(reference / 'base' / f'inner_{fold}.npz', allow_pickle=False) as a:
            dtype = a['xgb_pred'].dtype
        replacement[mask] = replace_lgb(selected[mask], pred[mask, 1], pred[mask, 3], dtype, wx, wc)
        before = float(roc_auc_score(y[mask], pred[mask, 4]))
        after = float(roc_auc_score(y[mask], replacement[mask]))
        folds.append(dict(item, rows=int(mask.sum()), reference_auc=before,
                          replacement_auc=after, delta=after-before))
    valid_predictions(replacement[:, None], len(y), 1)
    before, after = (float(roc_auc_score(y, p)) for p in (pred[:, 4], replacement))
    summary = {'status': 'complete', 'rows': len(y), 'folds': folds,
               'reference_nested_oof_auc': before, 'replacement_nested_oof_auc': after,
               'pooled_delta': after-before, 'fold_wins': sum(f['delta'] > 0 for f in folds),
               'fold_losses': sum(f['delta'] < 0 for f in folds),
               'fold_ties': sum(f['delta'] == 0 for f in folds),
               'training_performed': False, 'weight_search_performed': False,
               'selection_performed': False, 'sealed_evaluated': False,
               'submission_written': False, 'row_level_output_written': False,
               'seconds': time.perf_counter()-started, 'note': NOTE}
    write_json(output / 'summary.json', summary)
    print(f'Checked {len(y):,} aligned OOF rows; frozen-weight blend delta={after-before:+.9f}. '
          'No training or weight search.', flush=True)
    return summary
