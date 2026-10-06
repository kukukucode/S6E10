"""Fixed three-seed LGB/TE averaging; no seed or ensemble-weight selection."""
import gc
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .capacity_comparison import capacity_parameters, fit_inner, fit_outer, source_fingerprint as prior_source
from .data import load_data
from .distance_frequency import build_frequency_pair
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .paired_lgb import valid_prediction
from .split import make_splits

SEEDS = (42, 2026, 3407)
VARIANT = 'leaves63'
REPRESENTATION = 'distance_profiles_frequency'
NOTE = ('LightGBM component only: fixed 63 leaves and distance TE/profile/frequency, '
        'seed42 versus the equal average of all three prescribed seeds42/2026/3407. '
        'Both model seeds and label-independent TE cross-fitting seeds change; '
        'outer/inner partitions remain identical. Each seed uses its own inner-only '
        'iteration count, locked before any outer fit. No seed selection, weight '
        'search, XGB/Cat fitting, sealed scoring or submission CSV. This does not '
        'evaluate the globally selected stage31 ensemble. Representation/capacity '
        'were chosen in previous experiments; historical development is exploratory, '
        'not independent evidence, zero selection bias or a Public/Private gain claim. '
        'Pilot measures runtime/convergence, not seed elimination.')


def source_fingerprint():
    h = hashlib.sha256(prior_source().encode())
    h.update(Path(__file__).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _frames(train, test, y, fit, valid, seed):
    return build_frequency_pair(train.iloc[fit], train.iloc[valid], test.iloc[:0],
                                y.iloc[fit], seed)[REPRESENTATION][:2]


def _checked_inner(output, fold, outer_fit, y, config, protocol):
    path, binary = output/f'lock_{fold}.json', output/f'inner_{fold}.npz'
    if not path.exists():
        return None
    lock = _read(path)
    if (lock.get('fold') != fold or lock.get('seeds') != list(SEEDS)
            or lock.get('weights') != [1/3]*3 or lock.get('scope') != 'inner labels only'
            or lock.get('outer_labels_used') is not False or lock.get('sealed_labels_used') is not False
            or lock.get('leaderboard_used') is not False
            or lock.get('inner_seconds', -1) < 0 or not np.isfinite(lock.get('inner_seconds', np.nan))
            or lock.get('manifest_sha256') != fingerprint(output/'manifest.json')):
        raise ValueError('Seed lock rule/scope differs')
    if not binary.is_file() or lock.get('inner_prediction_sha256') != fingerprint(binary):
        raise ValueError('Corrupt seed inner predictions')
    fit, valid = inner_split(outer_fit, y, fold, protocol)
    with np.load(binary, allow_pickle=False) as arrays:
        if (not np.array_equal(arrays['fit_indices'], fit)
                or not np.array_equal(arrays['valid_indices'], valid)
                or not np.array_equal(arrays['seeds'], SEEDS)):
            raise ValueError('Seed inner partition differs')
        predictions = arrays['predictions'].copy()
    if predictions.shape != (len(valid), len(SEEDS)) or set(lock.get('inner', {})) != set(map(str, SEEDS)):
        raise ValueError('Seed inner candidates differ')
    for column, seed in enumerate(SEEDS):
        valid_prediction(predictions[:, column], len(valid))
        m = lock['inner'][str(seed)]
        rounds, evaluated = m.get('rounds'), m.get('evaluated_rounds')
        if (type(rounds) is not int or type(evaluated) is not int
                or not 1 <= rounds <= evaluated < config.max_rounds
                or m.get('te_seed') != seed+fold
                or m.get('auc') != float(roc_auc_score(y.iloc[valid], predictions[:, column]))):
            raise ValueError('Seed inner rounds/metrics differ')
    return lock


def _checked_outer(output, fold, seed, valid, lock):
    stem = output/f'fold_{fold}_seed_{seed}'
    path, binary = stem.with_suffix('.json'), stem.with_suffix('.npz')
    if not path.exists():
        return None
    meta = _read(path)
    if (lock is None or meta.get('lock_sha256') != fingerprint(output/f'lock_{fold}.json')
            or meta.get('fold') != fold or meta.get('seed') != seed
            or meta.get('rounds') != lock['inner'][str(seed)]['rounds']
            or meta.get('validation_scoring') is not False
            or meta.get('seconds', -1) < 0 or not np.isfinite(meta.get('seconds', np.nan))):
        raise ValueError('Seed outer lock differs')
    if not binary.is_file() or meta.get('prediction_sha256') != fingerprint(binary):
        raise ValueError('Corrupt seed outer predictions')
    with np.load(binary, allow_pickle=False) as arrays:
        if not np.array_equal(arrays['valid_indices'], valid):
            raise ValueError('Seed outer partition differs')
        pred = arrays['pred'].copy()
    valid_prediction(pred, len(valid))
    return pred, meta


def _check_all(output, splits, y, config, protocol):
    # Validate later-fold caches before spending time fitting an earlier missing fold.
    cached = {}
    for fold, (fit, valid) in enumerate(splits):
        lock = _checked_inner(output, fold, fit, y, config, protocol)
        predictions = {seed: _checked_outer(output, fold, seed, valid, lock) for seed in SEEDS}
        cached[fold] = lock, predictions
    return cached


def run_seed_comparison(data, output, config=None, protocol=None, folds=None, expected_hashes=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    if config.seed != SEEDS[0]:
        raise ValueError('Frozen seed42 reference required; do not select individual seeds')
    data, output = Path(data).resolve(), Path(output).resolve()
    if output == data or data in output.parents or output in data.parents:
        raise ValueError('Seed output must be separate from competition data')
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
    ensure_manifest(output, dict(schema_version=1, experiment='cpu_lgb_seed_average_nested_v1',
        input_sha256=hashes, source_sha256=source_fingerprint(), config=config.to_dict(), versions=runtime_versions(),
        split_sha256=hashlib.sha256(ids.tobytes()+development.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        protocol={k: v for k, v in protocol.to_dict().items() if k not in ('candidates', 'tie_break', 'min_inner_gain')},
        model_parameters={str(s): capacity_parameters(replace(config, seed=s), VARIANT) for s in SEEDS},
        representation=REPRESENTATION, model_seeds=list(SEEDS), te_seed_rule='model seed + outer fold',
        te_folds=5, smoothing=100, statistics_scope='current fit only', validation_test_statistics_used=False,
        procedures=['seed42', 'equal three-seed average'], seed_selection=False,
        scope='LightGBM component only', ensemble_weights_changed=False, sealed_evaluated=False, submission_written=False))
    cached = _check_all(output, splits, y, config, protocol)
    write_npz(output/'split.npz', ids=ids, development=development, sealed=sealed, development_fold_id=fold_id)
    for fold in chosen:
        outer_fit, outer_valid = splits[fold]
        lock, outer = cached[fold]
        if all(outer[s] is not None for s in SEEDS):
            print(f'Fold {fold}: reuse checked three-seed predictions.', flush=True)
            continue
        if lock is None:
            inner_started = time.perf_counter()
            fit, valid = inner_split(outer_fit, y, fold, protocol)
            inner, predictions = {}, []
            for seed in SEEDS:
                print(f'Fold {fold}: inner CPU LightGBM seed={seed}, TE seed={seed+fold}.', flush=True)
                xf, xv = _frames(train, test, y, fit, valid, seed+fold)
                model = fit_inner(xf, y.iloc[fit], xv, y.iloc[valid], replace(config, seed=seed), VARIANT)
                pred = model.predict_proba(xv)[:, 1]
                valid_prediction(pred, len(valid))
                rounds = int(model.best_iteration_)
                evaluated = len(model.evals_result_['validation']['auc'])
                if not 1 <= rounds <= evaluated < config.max_rounds:
                    raise ValueError('Inner model hit round cap; no outer fitting performed')
                inner[str(seed)] = dict(rounds=rounds, evaluated_rounds=evaluated, te_seed=seed+fold,
                                        auc=float(roc_auc_score(y.iloc[valid], pred)))
                predictions.append(pred)
                del xf, xv, model
                gc.collect()
            binary = output/f'inner_{fold}.npz'
            write_npz(binary, fit_indices=fit, valid_indices=valid, seeds=np.array(SEEDS),
                      predictions=np.column_stack(predictions))
            lock = dict(fold=fold, seeds=list(SEEDS), weights=[1/3]*3, inner=inner,
                inner_prediction_sha256=fingerprint(binary), manifest_sha256=fingerprint(output/'manifest.json'),
                scope='inner labels only', outer_labels_used=False, sealed_labels_used=False, leaderboard_used=False,
                inner_seconds=time.perf_counter()-inner_started)
            write_json(output/f'lock_{fold}.json', lock)
        for seed in SEEDS:
            if outer[seed] is not None:
                print(f'Fold {fold}: reuse checked outer seed={seed}.', flush=True)
                continue
            seed_started = time.perf_counter()
            rounds = lock['inner'][str(seed)]['rounds']
            print(f'Fold {fold}: fixed outer CPU LightGBM seed={seed}, rounds={rounds}.', flush=True)
            xf, xv = _frames(train, test, y, outer_fit, outer_valid, seed+fold)
            model = fit_outer(xf, y.iloc[outer_fit], replace(config, seed=seed), rounds, VARIANT)
            pred = model.predict_proba(xv)[:, 1]
            valid_prediction(pred, len(outer_valid))
            stem = output/f'fold_{fold}_seed_{seed}'
            write_npz(stem.with_suffix('.npz'), valid_indices=outer_valid, pred=pred)
            write_json(stem.with_suffix('.json'), dict(fold=fold, seed=seed, rounds=rounds,
                lock_sha256=fingerprint(output/f'lock_{fold}.json'), prediction_sha256=fingerprint(stem.with_suffix('.npz')),
                validation_scoring=False, seconds=time.perf_counter()-seed_started))
            del xf, xv, model
            gc.collect()
    cached = _check_all(output, splits, y, config, protocol)
    oof, metrics = np.full((len(y), len(SEEDS)), np.nan), []
    for fold, (_, valid) in enumerate(splits):
        lock, outer = cached[fold]
        if not all(outer[s] is not None for s in SEEDS):
            continue
        p = np.column_stack([outer[s][0] for s in SEEDS])
        oof[valid] = p
        auc = [float(roc_auc_score(y.iloc[valid], q)) for q in (p[:, 0], p.mean(axis=1))]
        metrics.append(dict(fold=fold, reference_auc=auc[0], average_auc=auc[1], delta=auc[1]-auc[0],
            rounds=[lock['inner'][str(s)]['rounds'] for s in SEEDS],
            seconds=lock['inner_seconds']+sum(outer[s][1]['seconds'] for s in SEEDS)))
        print(f'Fold {fold}: seed42={auc[0]:.9f}, fixed average={auc[1]:.9f}, delta={auc[1]-auc[0]:+.9f}', flush=True)
    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    auc = [float(roc_auc_score(y[measured], p)) for p in (oof[measured, 0], oof[measured].mean(axis=1))]
    summary = dict(status='complete' if complete else 'partial', folds=metrics, completed_folds=len(metrics),
        n_splits=config.n_splits, device='cpu', seeds=list(SEEDS),
        reference_nested_oof_auc=auc[0] if complete else None, average_nested_oof_auc=auc[1] if complete else None,
        partial_auc=None if complete else dict(reference=auc[0], average=auc[1]),
        pooled_delta=auc[1]-auc[0] if complete else None,
        fold_wins=sum(m['delta'] > 0 for m in metrics), fold_losses=sum(m['delta'] < 0 for m in metrics),
        fold_ties=sum(m['delta'] == 0 for m in metrics), current_invocation_seconds=time.perf_counter()-started,
        sum_fold_seconds=sum(m['seconds'] for m in metrics), sealed_evaluated=False, submission_written=False, note=NOTE)
    write_npz(output/'predictions.npz', ids=train['id'].to_numpy(), y=y.to_numpy(), fold_id=fold_id,
              seeds=np.array(SEEDS), seed_oof=oof, reference_oof=oof[:, 0], average_oof=oof.mean(axis=1))
    write_json(output/'summary.json', summary)
    print(f'Status={summary["status"]}; fixed seed-average delta={summary["pooled_delta"]}', flush=True)
    return summary
