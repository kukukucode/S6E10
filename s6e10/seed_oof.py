"""Verify complete stage32 artifacts without importing model training libraries."""
import hashlib
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .audit import fingerprint
from .capacity_oof import capacity_producer_source, same_metric
from .diagnostics import read_json, valid_predictions

EXPERIMENT = 'cpu_lgb_seed_average_nested_v1'
SEEDS = (42, 2026, 3407)


def seed_producer_source():
    h = hashlib.sha256(capacity_producer_source().encode())
    h.update(Path(__file__).with_name('seed_comparison.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def inspect_seed_run(folder):
    folder = Path(folder).resolve()
    manifest, summary = (read_json(folder/name) for name in ('manifest.json', 'summary.json'))
    n = manifest.get('config', {}).get('n_splits')
    if (manifest.get('experiment') != EXPERIMENT or type(n) is not int or n < 2
            or summary.get('status') != 'complete' or summary.get('completed_folds') != n
            or summary.get('n_splits') != n):
        raise ValueError(f'Complete stage32 OOF required: {folder}. No automatic training.')
    names = ['split.npz', 'predictions.npz']
    for fold in range(n):
        names += [f'lock_{fold}.json', f'inner_{fold}.npz']
        names += [f'fold_{fold}_seed_{seed}.{ext}' for seed in SEEDS for ext in ('json', 'npz')]
    missing = [name for name in names if not (folder/name).is_file()]
    if missing:
        raise ValueError('Incomplete stage32 OOF: '+', '.join(missing)+'. No automatic training.')
    return folder


def find_seed_run(roots=('/kaggle/input', '/kaggle/working'), override=None):
    if override is not None:
        return inspect_seed_run(override)
    candidates, issues = set(), []
    for root in map(Path, roots):
        if root.is_dir():
            for path in sorted(root.rglob('manifest.json')):
                try:
                    if read_json(path).get('experiment') == EXPERIMENT:
                        candidates.add(inspect_seed_run(path.parent))
                except (OSError, ValueError, AttributeError) as error:
                    issues.append(str(error))
    if len(candidates) == 1:
        return candidates.pop()
    if candidates:
        raise ValueError('Multiple complete stage32 runs; set SEED_RUN to one exact folder:\n'
                         +'\n'.join(map(str, sorted(candidates))))
    raise FileNotFoundError('Complete stage32 Output not found. Add its saved 5-fold Notebook Output. '
                           'Logs and submission CSV are not OOF. No automatic training.\n'+'\n'.join(issues))


def load_checked_seeds(run, reference, rows, y, fold_id, producer):
    run, reference = inspect_seed_run(run), Path(reference)
    provenance = {}
    def record(name):
        path = run/name
        provenance[name] = fingerprint(path)
        return path
    manifest = read_json(record('manifest.json'))
    config, protocol = producer['config'], producer['protocol']
    excluded = ('candidates', 'tie_break', 'min_inner_gain')
    base = read_json(reference/'base'/'manifest.json')
    parameters = {str(seed): dict(base['lgb_parameters'], num_leaves=63, random_state=seed) for seed in SEEDS}
    required = dict(schema_version=1, input_sha256=producer['input_sha256'], source_sha256=seed_producer_source(),
        config=config, protocol={k:v for k,v in protocol.items() if k not in excluded},
        model_parameters=parameters, representation='distance_profiles_frequency', model_seeds=list(SEEDS),
        te_seed_rule='model seed + outer fold', te_folds=5, smoothing=100, statistics_scope='current fit only',
        validation_test_statistics_used=False, procedures=['seed42', 'equal three-seed average'],
        seed_selection=False, scope='LightGBM component only', ensemble_weights_changed=False,
        sealed_evaluated=False, submission_written=False)
    if config['seed'] != SEEDS[0] or any(manifest.get(k) != v for k,v in required.items()):
        raise ValueError('Stage32 data/source/config/protocol/seed rule differs from reference.')
    versions = manifest.get('versions', {})
    if (set(versions) != {'python', 'numpy', 'pandas', 'lightgbm', 'sklearn', 'scipy', 'platform'}
            or versions.get('platform') not in ('Linux', 'Windows', 'Darwin')
            or any(not isinstance(versions.get(k), str)
                   or not re.fullmatch(r'\d+\.\d+\.\d+(?:[a-zA-Z0-9.+-]*)', versions[k])
                   for k in ('python', 'numpy', 'pandas', 'lightgbm', 'sklearn', 'scipy'))):
        raise ValueError('Invalid stage32 producer runtime identity.')
    # Runtime differences are recorded for arithmetic only; no model cache is reused.
    with np.load(reference/'split.npz', allow_pickle=False) as a:
        expected = {k:a[k].copy() for k in ('ids', 'development', 'sealed', 'development_fold_id')}
    split_sha = hashlib.sha256(expected['ids'].tobytes()+expected['development'].tobytes()
                              +expected['sealed'].tobytes()+fold_id.tobytes()).hexdigest()
    with np.load(record('split.npz'), allow_pickle=False) as a:
        if manifest.get('split_sha256') != split_sha or any(not np.array_equal(a[k], v) for k,v in expected.items()):
            raise ValueError('Stage32 split hash/arrays differ from reference.')
    summary = read_json(record('summary.json'))
    oof, locks, metrics = np.full((len(y), 3), np.nan), [], []
    for fold in range(config['n_splits']):
        valid, outer_fit = np.flatnonzero(fold_id == fold), np.flatnonzero(fold_id != fold)
        fit, iv = train_test_split(outer_fit, test_size=protocol['inner_valid_fraction'],
            random_state=protocol['inner_seed']+fold, stratify=y[outer_fit])
        fit, iv = np.sort(fit), np.sort(iv)
        lock = read_json(record(f'lock_{fold}.json'))
        inner = record(f'inner_{fold}.npz')
        if (lock.get('fold') != fold or lock.get('seeds') != list(SEEDS) or lock.get('weights') != [1/3]*3
                or lock.get('scope') != 'inner labels only' or set(lock.get('inner', {})) != set(map(str, SEEDS))
                or any(lock.get(k) is not False for k in ('outer_labels_used', 'sealed_labels_used', 'leaderboard_used'))
                or lock.get('manifest_sha256') != provenance['manifest.json']
                or lock.get('inner_prediction_sha256') != provenance[f'inner_{fold}.npz']):
            raise ValueError('Stage32 inner lock/hash/scope differs.')
        if not same_metric(lock.get('inner_seconds'), lock.get('inner_seconds', np.nan)) or lock['inner_seconds'] < 0:
            raise ValueError('Invalid stage32 inner timing.')
        with np.load(inner, allow_pickle=False) as a:
            p = a['predictions']
            valid_predictions(p, len(iv), 3)
            if (not np.array_equal(a['fit_indices'], fit) or not np.array_equal(a['valid_indices'], iv)
                    or not np.array_equal(a['seeds'], SEEDS) or p.dtype != np.float64):
                raise ValueError('Stage32 inner partition/seeds/dtype differ.')
            for col, seed in enumerate(SEEDS):
                info = lock['inner'][str(seed)]
                rounds, evaluated = info.get('rounds'), info.get('evaluated_rounds')
                if (type(rounds) is not int or type(evaluated) is not int
                        or not 1 <= rounds <= evaluated < config['max_rounds']
                        or info.get('te_seed') != seed+fold
                        or not same_metric(info.get('auc'), roc_auc_score(y[iv], p[:, col]))):
                    raise ValueError('Stage32 inner scores/rounds differ.')
        seconds = lock['inner_seconds']
        for col, seed in enumerate(SEEDS):
            stem = f'fold_{fold}_seed_{seed}'
            meta, binary = read_json(record(stem+'.json')), record(stem+'.npz')
            if (meta.get('fold') != fold or meta.get('seed') != seed or meta.get('validation_scoring') is not False
                    or meta.get('rounds') != lock['inner'][str(seed)]['rounds']
                    or meta.get('lock_sha256') != provenance[f'lock_{fold}.json']
                    or meta.get('prediction_sha256') != provenance[stem+'.npz']
                    or not same_metric(meta.get('seconds'), meta.get('seconds', np.nan)) or meta['seconds'] < 0):
                raise ValueError('Stage32 outer lock/hash/timing differs.')
            with np.load(binary, allow_pickle=False) as a:
                p = a['pred']
                valid_predictions(p.reshape(-1,1), len(valid), 1)
                if p.shape != (len(valid),) or p.dtype != np.float64 or not np.array_equal(a['valid_indices'], valid):
                    raise ValueError('Stage32 outer partition/dtype differs.')
                oof[valid, col] = p
            seconds += meta['seconds']
        auc = [float(roc_auc_score(y[valid], p)) for p in (oof[valid, 0], oof[valid].mean(axis=1))]
        metrics.append(dict(fold=fold, reference_auc=auc[0], average_auc=auc[1], delta=auc[1]-auc[0],
            rounds=[lock['inner'][str(s)]['rounds'] for s in SEEDS], seconds=seconds))
        locks.append(lock)
    with np.load(record('predictions.npz'), allow_pickle=False) as a:
        if not (np.array_equal(a['ids'], rows['id']) and np.array_equal(a['y'], y)
                and np.array_equal(a['fold_id'], fold_id) and np.array_equal(a['seeds'], SEEDS)
                and np.array_equal(a['seed_oof'], oof) and np.array_equal(a['reference_oof'], oof[:,0])
                and np.array_equal(a['average_oof'], oof.mean(axis=1))):
            raise ValueError('Stage32 aggregate predictions differ from checked folds.')
    auc = [float(roc_auc_score(y, p)) for p in (oof[:,0], oof.mean(axis=1))]
    if (summary.get('seeds') != list(SEEDS) or summary.get('partial_auc') is not None
            or not same_metric(summary.get('reference_nested_oof_auc'), auc[0])
            or not same_metric(summary.get('average_nested_oof_auc'), auc[1])
            or not same_metric(summary.get('pooled_delta'), auc[1]-auc[0])
            or summary.get('sealed_evaluated') is not False or summary.get('submission_written') is not False
            or summary.get('fold_wins') != sum(m['delta']>0 for m in metrics)
            or summary.get('fold_losses') != sum(m['delta']<0 for m in metrics)
            or summary.get('fold_ties') != sum(m['delta']==0 for m in metrics)
            or not same_metric(summary.get('sum_fold_seconds'), sum(m['seconds'] for m in metrics))):
        raise ValueError('Stage32 summary metrics/counts differ.')
    if len(summary.get('folds', [])) != len(metrics):
        raise ValueError('Stage32 fold summaries differ.')
    for actual, expected in zip(summary['folds'], metrics):
        if any(actual.get(k) != expected[k] for k in ('fold', 'rounds')) or any(
                not same_metric(actual.get(k), expected[k]) for k in ('reference_auc', 'average_auc', 'delta', 'seconds')):
            raise ValueError('Stage32 fold summary metrics differ.')
    return oof[:,0], oof.mean(axis=1), locks, manifest, provenance
