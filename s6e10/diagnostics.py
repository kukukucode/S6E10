"""Read-only diagnostics of checked nested OOF caches; no training or selection."""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .artifacts import ensure_manifest, write_json
from .audit import fingerprint
from .data import load_data
from .oof_outputs import (BASE_EXPERIMENT, CAT_EXPERIMENT, format_inventory,
                          inspect_oof_output, inventory_oof_outputs, read_document)
from .split import make_splits

WEIGHTS = (0., .25, .5, .75, 1.)
PRODUCER_FILES = ('audit', 'data', 'split', 'features', 'models', 'artifacts', 'train',
                  'rating_features', 'nested', 'sealed', 'diversity', 'catboost_comparison')
BASE_MODELS = ('lgb', 'xgb', 'base_blend')
CAT_MODELS = (*BASE_MODELS, 'cat', 'combined')
MIN_GROUP_ROWS, MIN_CLASS_ROWS = 1000, 100
NOTE = ('Exploratory diagnostics of previously inspected development rows, not a fresh independent '
        'evaluation. Nested procedures differ from the fixed stage08 submission. Correlation is descriptive '
        'and does not establish blend usefulness. Group AUC is conditional within each group and does not '
        'decompose overall AUC. Log loss/Brier assess probability errors, not the competition ranking metric. '
        'No model, iteration, representation, threshold or blend weight is selected here; sealed is not scored.')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def producer_sources():
    """Reproduce producer source hashes without importing any training library."""
    root = Path(__file__).parent
    def source(name):
        return (root / f'{name}.py').read_text(encoding='utf-8').replace('\r\n', '\n').encode()
    core = hashlib.sha256()
    for name in PRODUCER_FILES[:7]:
        core.update(f'{name}.py'.encode())
        core.update(source(name))
    nested = hashlib.sha256(core.hexdigest().encode())
    for name in ('rating_features', 'nested', 'sealed'):
        nested.update(f'{name}.py'.encode())
        nested.update(source(name))
    base = hashlib.sha256(nested.hexdigest().encode() + source('diversity')).hexdigest()
    cat = hashlib.sha256(base.encode() + source('catboost_comparison')).hexdigest()
    return {BASE_EXPERIMENT: base, CAT_EXPERIMENT: cat}


def find_oof_run(roots=('/kaggle/input', '/kaggle/working'), override=None, report=False):
    if override is not None:
        folder = Path(override)
        manifest = folder / 'manifest.json'
        if manifest.is_file():
            if read_document(manifest).get('experiment') not in (BASE_EXPERIMENT, CAT_EXPERIMENT):
                raise ValueError('OOF_RUN must be stage07 or stage05 comparison Output, not finalize/test predictions')
            item = inspect_oof_output(folder)
            if report:
                print(format_inventory([item]))
            if not item['files_complete']:
                raise ValueError(format_inventory([item]))
            return folder
        roots = (folder,)
    items = inventory_oof_outputs(roots)
    if report:
        print(format_inventory(items))
    for experiment in (CAT_EXPERIMENT, BASE_EXPERIMENT):
        candidates = [Path(item['folder']) for item in items
                      if item['experiment'] == experiment and item['files_complete']]
        if len(candidates) == 1:
            if report:
                print('Selected complete OOF. Data/source/split/lock/prediction checks follow.')
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError('Multiple OOF runs. Set OOF_RUN to one exact folder:\n' + format_inventory(items))
    inputs = []
    for root in map(Path, roots):
        if root.is_dir():
            inputs.extend(str(path) for path in sorted(root.iterdir())[:20] if path.is_dir())
    raise FileNotFoundError(
        'No completed stage05/07 OOF Output is available.\n' + format_inventory(items)
        + '\nVisible folders:\n' + ('\n'.join(inputs) or '(none)')
        + '\nAdd Input → Notebook Outputで、07（または05）の5-fold完了済みVersionを追加してください。'
          '\nDraftで実行したログだけでは保存済みOutputになりません。保存版のOutputタブを確認してください。'
          '\n提出用08・submission.csvはOOFではありません。Do not retrain from this diagnostics Notebook.'
          '\n完了済みファイルがどこにも残っていなければ診断は保留できます。追加学習は自動実行しません。')


def valid_predictions(values, rows, columns):
    if (values.shape != (rows, columns) or not np.isfinite(values).all()
            or ((values < 0) | (values > 1)).any()):
        raise ValueError('Invalid or incomplete OOF predictions')


def check_inner_auc(y, lgb_pred, xgb_pred, scores, fold):
    valid_predictions(np.column_stack((lgb_pred, xgb_pred)), len(y), 2)
    for weight in WEIGHTS:
        # Preserve each saved dtype: the producer multiplies float32 XGB values
        # before adding float64 LGB values. Promoting first can change ties/AUC.
        p = (1 - weight) * lgb_pred + weight * xgb_pred
        actual = float(roc_auc_score(y, p))
        expected = scores[str(weight)]
        if abs(actual - expected) > 1e-12:
            raise ValueError(f'OOF inner predictions disagree with the selection lock: '
                             f'fold={fold}, weight={weight}, saved={expected:.17g}, '
                             f'recomputed={actual:.17g}')


def check_base_blend(predictions, weight, lgb_dtype, xgb_dtype):
    # Outer columns were stacked after blending. Recover the producer dtypes
    # from its saved inner predictions before reproducing that arithmetic.
    lgb = predictions[:, 0].astype(lgb_dtype)
    xgb = predictions[:, 1].astype(xgb_dtype)
    if not (np.array_equal(lgb, predictions[:, 0]) and np.array_equal(xgb, predictions[:, 1])):
        raise ValueError('OOF base prediction values disagree with producer dtypes')
    expected = (1 - weight) * lgb + weight * xgb
    if not np.allclose(predictions[:, 2], expected, rtol=0., atol=1e-14):
        raise ValueError('OOF base blend differs from locked weight')


def load_checked_oof(data, run):
    item = inspect_oof_output(run)
    if not item['files_complete']:
        raise ValueError(format_inventory([item]))
    train, _, _, y, hashes = load_data(data)
    run = Path(run)
    provenance = {}
    def record(path):
        path = Path(path)
        if not path.is_file():
            raise ValueError(f'Incomplete OOF Output: missing {path.name}. Attach an already completed comparison Output.')
        provenance[path.relative_to(run).as_posix()] = fingerprint(path)
        return path
    def manifest(folder):
        item = read_json(record(folder / 'manifest.json'))
        experiment = item.get('experiment')
        if experiment not in (BASE_EXPERIMENT, CAT_EXPERIMENT):
            raise ValueError('Only stage05/stage07 nested OOF is supported; finalize/test predictions are not OOF')
        if item.get('input_sha256') != hashes:
            raise ValueError('Competition data hash differs from OOF producer')
        if item.get('source_sha256') != producer_sources()[experiment]:
            raise ValueError('OOF producer source differs from this Notebook. Use the corresponding code version; do not retrain.')
        return item
    top = manifest(run)
    has_cat = top['experiment'] == CAT_EXPERIMENT
    base = run / 'base' if has_cat else run
    bm = manifest(base) if has_cat else top
    if bm['experiment'] != BASE_EXPERIMENT:
        raise ValueError('Stage07 base must be the stage05 nested comparison')
    protocol = bm['selection_protocol']
    if has_cat and (top['config'] != bm['config'] or any(top['protocol'][k] != v for k, v in protocol.items())
                    or top.get('base_procedure_sha256') != bm['source_sha256']):
        raise ValueError('CatBoost/base protocol or source mismatch')
    if bm['weight_grid'] != list(WEIGHTS) or (has_cat and top['cat_weight_grid'] != list(WEIGHTS)):
        raise ValueError('Unexpected frozen blend grid')
    development, sealed = train_test_split(np.arange(len(y)), test_size=protocol['sealed_fraction'],
                                           random_state=protocol['sealed_seed'], stratify=y)
    development, sealed = np.sort(development), np.sort(sealed)
    rows = train.iloc[development].reset_index(drop=True)
    dev_y = y.iloc[development].reset_index(drop=True)
    splits, fold_id = make_splits(dev_y, bm['config']['n_splits'], protocol['outer_seed'])
    split_sha = hashlib.sha256(development.tobytes() + sealed.tobytes()
                               + train['id'].to_numpy().tobytes() + fold_id.tobytes()).hexdigest()
    manifests = ((base, bm), (run, top)) if has_cat else ((base, bm),)
    for folder, m in manifests:
        if m['split_sha256'] != split_sha:
            raise ValueError('OOF split hash differs from the frozen protocol')
        with np.load(record(folder / 'split.npz'), allow_pickle=False) as saved:
            for key, expected in (('ids', train['id']), ('development', development), ('sealed', sealed),
                                  ('development_fold_id', fold_id)):
                if not np.array_equal(saved[key], expected):
                    raise ValueError(f'OOF split {key} differs')
        summary = read_json(record(folder / 'summary.json'))
        if summary.get('status') != 'complete' or summary.get('completed_folds') != len(splits):
            raise ValueError('OOF comparison is partial. Attach an already completed Output; no automatic training is performed.')

    def fold_predictions(folder, fold, indices, weight_key):
        meta = read_json(record(folder / f'fold_{fold}.json'))
        binary, lock_path = record(folder / f'fold_{fold}.npz'), record(folder / f'lock_{fold}.json')
        if fingerprint(binary) != meta['prediction_sha256'] or fingerprint(lock_path) != meta['lock_sha256']:
            raise ValueError('OOF prediction or lock hash mismatch')
        lock = read_json(lock_path)
        if (lock['fold'] != fold or lock.get('selection_scope') != 'inner development only'
                or any(lock.get(k) is not False for k in ('outer_labels_used', 'sealed_labels_used', 'leaderboard_used'))
                or any(meta.get(k) != v for k, v in lock.items()) or lock[weight_key] not in WEIGHTS):
            raise ValueError('OOF selection lock is inconsistent')
        scores = lock['inner_auc']
        if set(scores) != {str(w) for w in WEIGHTS} or not all(np.isfinite(list(scores.values()))):
            raise ValueError('Invalid locked inner AUC')
        expected_weight = max(WEIGHTS, key=lambda w: scores[str(w)])
        if scores[str(expected_weight)] - scores['0.0'] <= protocol['min_inner_gain']:
            expected_weight = 0.
        if lock[weight_key] != expected_weight:
            raise ValueError('Locked weight differs from the frozen inner rule')
        with np.load(binary, allow_pickle=False) as a:
            if not np.array_equal(a['valid_indices'], indices):
                raise ValueError('OOF validation indices differ')
            pred = a['predictions'].copy()
        valid_predictions(pred, len(indices), 3)
        return pred, lock

    models = CAT_MODELS if has_cat else BASE_MODELS
    predictions = np.full((len(dev_y), len(models)), np.nan)
    for fold, (fit, valid) in enumerate(splits):
        bpred, block = fold_predictions(base, fold, valid, 'xgb_weight')
        _, inner_valid = train_test_split(fit, test_size=protocol['inner_valid_fraction'],
                                          random_state=protocol['inner_seed'] + fold, stratify=dev_y.iloc[fit])
        inner_path = record(base / f'inner_{fold}.npz')
        with np.load(inner_path, allow_pickle=False) as saved:
            if not np.array_equal(saved['valid_indices'], np.sort(inner_valid)):
                raise ValueError('OOF inner validation indices differ')
            inner_lgb = saved['lgb_pred'].copy()
            inner_xgb = saved['xgb_pred'].copy()
        check_inner_auc(dev_y.iloc[np.sort(inner_valid)], inner_lgb, inner_xgb,
                        block['inner_auc'], fold)
        check_base_blend(bpred, block['xgb_weight'], inner_lgb.dtype, inner_xgb.dtype)
        predictions[valid, :3] = bpred
        if has_cat:
            cpred, clock = fold_predictions(run, fold, valid, 'cat_weight')
            for name, expected in clock['base_sha256'].items():
                if name not in (f'inner_{fold}.npz', f'fold_{fold}.npz', f'lock_{fold}.json'):
                    raise ValueError('Unexpected CatBoost base artifact reference')
                if fingerprint(base / name) != expected:
                    raise ValueError('CatBoost/base artifact hash mismatch')
            if set(clock['base_sha256']) != {f'inner_{fold}.npz', f'fold_{fold}.npz', f'lock_{fold}.json'}:
                raise ValueError('Incomplete CatBoost/base artifact identity')
            if (not np.array_equal(cpred[:, 0], bpred[:, 2])
                    or not np.allclose(cpred[:, 2], (1 - clock['cat_weight']) * cpred[:, 0]
                                       + clock['cat_weight'] * cpred[:, 1], rtol=0., atol=1e-14)):
                raise ValueError('OOF CatBoost blend differs from locked weight/base')
            predictions[valid, 3:] = cpred[:, 1:]
    valid_predictions(predictions, len(dev_y), len(models))
    aggregates = [(base, ('lgb_oof', 'xgb_oof', 'blend_oof'), predictions[:, :3])]
    if has_cat:
        aggregates.append((run, ('base_oof', 'cat_oof', 'combined_oof'), predictions[:, [2, 3, 4]]))
    for folder, keys, expected in aggregates:
        with np.load(record(folder / 'predictions.npz'), allow_pickle=False) as saved:
            if not (np.array_equal(saved['ids'], rows['id']) and np.array_equal(saved['y'], dev_y)
                    and np.array_equal(saved['fold_id'], fold_id)
                    and np.array_equal(np.column_stack([saved[k] for k in keys]), expected)):
                raise ValueError('Aggregate OOF IDs/labels/folds/predictions disagree with checked folds')
    return rows, dev_y.to_numpy(), fold_id, predictions, models, top, provenance


def score_predictions(y, pred):
    p = np.clip(pred, 1e-15, 1 - 1e-15)
    return {'auc': float(roc_auc_score(y, pred)) if np.unique(y).size == 2 else None,
            'brier': float(np.mean((pred - y) ** 2)),
            'log_loss': float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))}


def correlation_matrix(values, names):
    # Constant columns have undefined correlations; emit null, not NaN or a made-up zero.
    corr = pd.DataFrame(values, columns=names).corr().to_numpy()
    return {a: {b: float(corr[i, j]) if np.isfinite(corr[i, j]) else None
                for j, b in enumerate(names)} for i, a in enumerate(names)}


def fixed_groups(rows):
    groups = {c: rows[c].astype('string').fillna('(missing)')
              for c in ('Class', 'Customer Type', 'Type of Travel', 'Gender')}
    groups['Age band'] = pd.cut(rows['Age'], [-np.inf, 18, 35, 55, np.inf], right=False,
                                labels=['<18', '18-34', '35-54', '55+']).astype('string').fillna('(missing)')
    groups['Distance band'] = pd.cut(rows['Flight Distance'], [-np.inf, 500, 1500, 3000, np.inf],
                                     labels=['<=500', '(500,1500]', '(1500,3000]', '>3000']).astype('string').fillna('(missing)')
    arrival = rows['Arrival Delay in Minutes']
    groups['Arrival delay'] = pd.Series(np.where(arrival.isna(), 'missing',
                                                 np.where(arrival.gt(0), 'delayed', 'not delayed')), index=rows.index)
    return groups


def make_diagnostics(rows, y, fold_id, predictions, models):
    overall = [dict(model=name, rows=len(y), **score_predictions(y, predictions[:, i]))
               for i, name in enumerate(models)]
    folds, groups = [], []
    reference = len(models) - 1
    for fold in sorted(np.unique(fold_id)):
        mask = fold_id == fold
        for i, name in enumerate(models):
            folds.append(dict(fold=int(fold), model=name, rows=int(mask.sum()),
                              **score_predictions(y[mask], predictions[mask, i])))
    for feature, labels in fixed_groups(rows).items():
        for group in sorted(labels.unique()):
            mask = labels.eq(group).to_numpy(dtype=bool)
            n, positive = int(mask.sum()), int(y[mask].sum())
            reliable = n >= MIN_GROUP_ROWS and min(positive, n - positive) >= MIN_CLASS_ROWS
            reference_score = score_predictions(y[mask], predictions[mask, reference]) if reliable else None
            for i, name in enumerate(models):
                metrics = score_predictions(y[mask], predictions[mask, i]) if reliable else dict(auc=None, brier=None, log_loss=None)
                groups.append(dict(feature=feature, group=str(group), model=name, rows=n, positive=positive,
                                   negative=n-positive, positive_rate=positive/n, metrics_available=reliable,
                                   **metrics, brier_delta_vs_reference=metrics['brier']-reference_score['brier'] if reliable else None,
                                   auc_delta_vs_reference=metrics['auc']-reference_score['auc'] if reliable else None))
    return {'overall': overall, 'folds': folds, 'groups': groups,
            'reference_model': models[reference],
            'prediction_pearson': correlation_matrix(predictions, models),
            'prediction_spearman': correlation_matrix(pd.DataFrame(predictions).rank(method='average').to_numpy(), models),
            'residual_pearson': correlation_matrix(y[:, None] - predictions, models),
            'group_min_rows': MIN_GROUP_ROWS, 'group_min_class_rows': MIN_CLASS_ROWS}


def run_diagnostics(data, run, output):
    started = time.perf_counter()
    run, output = Path(run).resolve(), Path(output).resolve()
    data_path = Path(data).resolve()
    if (output == run or run in output.parents or output in run.parents
            or output == data_path or data_path in output.parents or output in data_path.parents):
        raise ValueError('Diagnostic output must be separate from source OOF and competition Input')
    rows, y, fold_id, pred, models, producer, provenance = load_checked_oof(data, run)
    source = hashlib.sha256()
    for name in ('diagnostics', 'oof_outputs', 'audit', 'data', 'artifacts', 'split'):
        source.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    ensure_manifest(output, {'experiment': 'cpu_oof_diagnostics_v1', 'source_sha256': source.hexdigest(),
                             'producer_manifest': producer, 'artifact_sha256': provenance,
                             'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                                          'pandas': pd.__version__, 'sklearn': sklearn.__version__},
                             'group_min_rows': MIN_GROUP_ROWS, 'group_min_class_rows': MIN_CLASS_ROWS,
                             'training_performed': False, 'selection_performed': False, 'sealed_evaluated': False})
    summary = dict(make_diagnostics(rows, y, fold_id, pred, models), status='complete',
                   producer_experiment=producer['experiment'], device='cpu',
                   training_performed=False, selection_performed=False, sealed_evaluated=False,
                   submission_written=False, row_level_output_written=False,
                   seconds=time.perf_counter()-started, note=NOTE)
    write_json(output / 'summary.json', summary)
    print(f"Checked {len(y):,} development OOF rows; {len(models)} predictions. No training. "
          f"CPU diagnostics: {summary['seconds']:.1f}s.", flush=True)
    return summary
