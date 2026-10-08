"""Lock three equally weighted LGB seeds and a CatBoost blend before final fitting."""
import gc
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import catboost as cb
import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import TARGET, fingerprint
from .capacity_comparison import capacity_parameters, fit_inner, fit_outer
from .catboost_comparison import cat_parameters, cat_predict, fit_cat
from .data import load_data
from .distance_frequency import build_frequency_pair
from .distance_te_features import VARIANTS as CAT_VARIANTS, distance_te_features
from .diversity import WEIGHTS, choose_weight
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .paired_lgb import valid_prediction
from .seed_comparison import REPRESENTATION, SEEDS, source_fingerprint as prior_source
from .split import make_splits

EXPERIMENT = 'cpu_seed_average_finalize_v1'
CANDIDATES = (tuple(('lgb', str(s), s, REPRESENTATION) for s in SEEDS)
              + tuple(('cat', v, SEEDS[0], v) for v in CAT_VARIANTS))
NOTE = ('The prescribed LGB/TE seeds42/2026/3407 always have equal weights. One fixed '
        'development inner split selects each seed\'s rounds, CatBoost raw/TE and the '
        'unchanged coarse Cat weight using the mean of all three inner LGB predictions. '
        'Lock before five fixed final fits with shared partitions and no validation scoring '
        'or early stopping. No best-seed or seed42-versus-average selection, XGB or source '
        'model fitting. Competition TE uses five label-independent folds and fit-local '
        'priors; profiles/counts use fit predictors only. No sealed rescoring, averaged '
        'outer weights or outer/leaderboard refinement. Stage34 historical OOF is not an '
        'evaluation of this global lock; historical development and experiment choices '
        'remain exploratory, not independent evidence, zero selection bias or a '
        'Public/Private gain claim.')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_fingerprint():
    h = hashlib.sha256(prior_source().encode())
    for name in ('seed_finalize', 'catboost_comparison', 'diversity'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name+'.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def frames(family, variant, fit, valid, test, labels, seed):
    if family == 'lgb' and variant == REPRESENTATION:
        return build_frequency_pair(fit, valid, test, labels, seed)[REPRESENTATION]
    if family == 'cat' and variant in CAT_VARIANTS:
        return distance_te_features(fit, valid, test, variant, labels, seed)
    raise ValueError('Unknown frozen family/representation')


def checked_prediction(output, stem, expected, rows, fit, valid, ids=None):
    path, binary = output/(stem+'.json'), output/(stem+'.npz')
    if not path.is_file():
        return None
    meta = read_json(path)
    if (any(meta.get(k) != v for k, v in expected.items()) or not binary.is_file()
            or meta.get('prediction_sha256') != fingerprint(binary)):
        raise ValueError(f'{stem} cache identity differs')
    with np.load(binary, allow_pickle=False) as a:
        if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], valid)):
            raise ValueError(f'{stem} partition differs')
        if ids is not None and not np.array_equal(a['test_ids'], ids):
            raise ValueError(f'{stem} test row identity differs')
        p = a['pred'].copy()
    valid_prediction(p, rows)
    if p.dtype != np.float64:
        raise ValueError(f'{stem} prediction dtype differs')
    return p, meta


def save_prediction(output, stem, p, meta, fit, valid, ids=None):
    binary = output/(stem+'.npz')
    arrays = dict(pred=p, fit_indices=fit, valid_indices=valid)
    if ids is not None:
        arrays['test_ids'] = ids
    write_npz(binary, **arrays)
    write_json(output/(stem+'.json'), dict(meta, prediction_sha256=fingerprint(binary)))


def inner_identity(output, family, key, seed, variant, config):
    return dict(manifest_sha256=fingerprint(output/'manifest.json'), family=family,
                candidate=key, seed=seed, variant=variant, te_seed=seed+config.n_splits)


def checked_inner(output, candidate, y, fit, valid, config):
    family, key, seed, variant = candidate
    cached = checked_prediction(output, f'inner_{family}_{key}',
        inner_identity(output, *candidate, config), len(valid), fit, valid)
    if cached is None:
        return None
    p, m = cached
    if (type(m.get('best_iteration')) is not int or type(m.get('evaluated_rounds')) is not int
            or not 1 <= m['best_iteration'] <= m['evaluated_rounds'] < config.max_rounds
            or m.get('auc') != float(roc_auc_score(y.iloc[valid], p))):
        raise ValueError('Inner score/round cap differs')
    return p, m


def derive_lock(output, inner, yvalid, protocol):
    first, second = CAT_VARIANTS
    cat_variant = (second if inner['cat', second][1]['auc']-inner['cat', first][1]['auc']
                   > protocol.min_inner_gain else first)
    lgb = np.column_stack([inner['lgb', str(s)][0] for s in SEEDS]).mean(axis=1)
    weight, scores = choose_weight(yvalid, lgb, inner['cat', cat_variant][0], protocol.min_inner_gain)
    return dict(manifest_sha256=fingerprint(output/'manifest.json'),
        inner_cache_sha256={f'{f}_{k}': fingerprint(output/f'inner_{f}_{k}.json')
                           for f, k, _, _ in CANDIDATES},
        seeds=list(SEEDS), seed_weights=[1/len(SEEDS)]*len(SEEDS), seed_selection=False,
        variants=dict(lgb=REPRESENTATION, cat=cat_variant),
        rounds=dict(lgb={str(s): inner['lgb', str(s)][1]['best_iteration'] for s in SEEDS},
                    cat=inner['cat', cat_variant][1]['best_iteration']),
        cat_seed=SEEDS[0], cat_weight=weight, cat_inner_auc=scores,
        selection_scope='single development inner split', outer_scores_used=False,
        sealed_scores_used=False, leaderboard_used=False)


def lock_selection(train, test, y, development, output, config, protocol):
    fit, valid = inner_split(development, y, config.n_splits, protocol)
    inner = {(f, k): checked_inner(output, c, y, fit, valid, config)
             for c in CANDIDATES for f, k, _, _ in (c,)}
    path = output/'selection.json'
    state = output/'finalization_state.json'
    if path.exists() or state.exists() or any(output.glob('final_*.json')):
        if not path.is_file() or any(m is None for m in inner.values()):
            raise ValueError('Incomplete locked inner caches; no refitting')
        expected = derive_lock(output, inner, y.iloc[valid], protocol)
        if read_json(path) != expected:
            raise ValueError('Selection differs from frozen inner rule')
        if state.is_file() and read_json(state) != dict(selection_sha256=fingerprint(path)):
            raise ValueError('Selection changed after finalization began')
        print('Reuse checked development three-seed/blend lock.', flush=True)
        return expected
    for candidate in CANDIDATES:
        family, key, seed, variant = candidate
        if inner[family, key] is not None:
            print(f'Lock: reuse checked inner {family} {key}.', flush=True)
            continue
        print(f'Lock: development inner CPU {family} {key}, TE seed={seed+config.n_splits}.', flush=True)
        xf, xv, _ = frames(family, variant, train.iloc[fit], train.iloc[valid], test.iloc[:0],
                          y.iloc[fit], seed+config.n_splits)
        if family == 'lgb':
            model = fit_inner(xf, y.iloc[fit], xv, y.iloc[valid], replace(config, seed=seed), 'leaves63')
            p = model.predict_proba(xv)[:, 1]
            rounds, evaluated = int(model.best_iteration_), len(model.evals_result_['validation']['auc'])
        else:
            model = fit_cat(xf, y.iloc[fit], config, xv, y.iloc[valid])
            p = cat_predict(model, xv)
            rounds, evaluated = int(model.get_best_iteration())+1, len(model.get_evals_result()['validation']['AUC'])
        valid_prediction(p, len(valid))
        if not 1 <= rounds <= evaluated < config.max_rounds:
            raise ValueError('Inner model hit round cap; no final fitting')
        meta = dict(inner_identity(output, *candidate, config), auc=float(roc_auc_score(y.iloc[valid], p)),
                    best_iteration=rounds, evaluated_rounds=evaluated)
        save_prediction(output, f'inner_{family}_{key}', p, meta, fit, valid)
        inner[family, key] = checked_inner(output, candidate, y, fit, valid, config)
        del model, xf, xv
        gc.collect()
    lock = derive_lock(output, inner, y.iloc[valid], protocol)
    write_json(path, lock)
    return lock


def run_seed_finalize(data, output, submission, config=None, protocol=None, expected_hashes=None):
    started = time.perf_counter()
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    if config.seed != SEEDS[0]:
        raise ValueError('Frozen seed42 partition/Cat reference required; no seed selection')
    data, output, submission = (Path(p).resolve() for p in (data, output, submission))
    if (output == data or data in output.parents or output in data.parents
            or submission == data or data in submission.parents or submission in data.parents):
        raise ValueError('Output/submission must be separate from competition Input')
    if (submission.suffix != '.csv' or submission == output or submission in output.parents
            or (output in submission.parents and submission.name != 'submission.csv')):
        raise ValueError('Submission must be separate from cache files')
    train, test, sample, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data differs; no fitting')
    development, sealed = sealed_split(y, protocol)
    splits, fold_id = make_splits(y, config.n_splits, config.seed)
    ensure_manifest(output, dict(schema_version=1, experiment=EXPERIMENT, input_sha256=hashes,
        source_sha256=source_fingerprint(), config=config.to_dict(),
        versions=dict(runtime_versions(), catboost=cb.__version__),
        protocol={k: v for k, v in protocol.to_dict().items() if k not in ('candidates', 'tie_break')},
        seeds=list(SEEDS), seed_weights=[1/len(SEEDS)]*len(SEEDS), seed_selection=False,
        representation=REPRESENTATION, cat_candidates=list(CAT_VARIANTS), cat_weight_grid=list(WEIGHTS),
        split_sha256=hashlib.sha256(development.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        lgb_parameters={str(s): capacity_parameters(replace(config, seed=s), 'leaves63') for s in SEEDS},
        cat_parameters=cat_parameters(config), te_seed_rule='model seed + inner salt/final fold',
        final_validation_scoring=False, sealed_evaluated=False))
    lock = lock_selection(train, test, y, development, output, config, protocol)
    selection_sha = fingerprint(output/'selection.json')
    write_json(output/'finalization_state.json', dict(selection_sha256=selection_sha))
    weights = dict(lgb=1-lock['cat_weight'], cat=lock['cat_weight'])
    print(f"Locked equal seeds={list(SEEDS)}; variants={lock['variants']}; weights={weights}; rounds={lock['rounds']}. No final scoring.", flush=True)
    models = (tuple(('lgb', str(s), s, REPRESENTATION, lock['rounds']['lgb'][str(s)]) for s in SEEDS)
              + (('cat', lock['variants']['cat'], SEEDS[0], lock['variants']['cat'], lock['rounds']['cat']),))
    cache, identities = {}, {}
    # Check later checkpoints before spending CPU time on an earlier missing fit.
    for fold, (fit, valid) in enumerate(splits):
        for family, key, seed, variant, rounds in models:
            stem = f'final_{fold}_{family}_{key}'
            identities[fold, family, key] = dict(manifest_sha256=fingerprint(output/'manifest.json'),
                selection_sha256=selection_sha, fold=fold, family=family, candidate=key,
                seed=seed, te_seed=seed+fold, variant=variant, rounds=rounds, validation_scoring=False)
            cache[fold, family, key] = checked_prediction(output, stem, identities[fold, family, key],
                len(test), fit, valid, test['id'].to_numpy())
    predictions, metrics = [], []
    for fold, (fit, valid) in enumerate(splits):
        tick, components, fitting = time.perf_counter(), {}, []
        for family, key, seed, variant, rounds in models:
            if not weights[family]:
                continue
            cached = cache[fold, family, key]
            if cached is None:
                print(f'Final fold {fold}: fixed CPU {family} {key} on {len(fit):,} rows; rounds={rounds}.', flush=True)
                xf, _, xt = frames(family, variant, train.iloc[fit], train.iloc[:0], test, y.iloc[fit], seed+fold)
                if family == 'lgb':
                    model = fit_outer(xf, y.iloc[fit], replace(config, seed=seed), rounds, 'leaves63')
                    p = model.predict_proba(xt)[:, 1]
                else:
                    model = fit_cat(xf, y.iloc[fit], config, rounds=rounds)
                    p = cat_predict(model, xt)
                valid_prediction(p, len(test))
                save_prediction(output, f'final_{fold}_{family}_{key}', p, identities[fold, family, key],
                                fit, valid, test['id'].to_numpy())
                del model, xf, xt
                gc.collect()
            else:
                p = cached[0]
                print(f'Final fold {fold}: reuse checked {family} {key}.', flush=True)
            components[family, key] = p
            fitting.append(dict(family=family, candidate=key, seed=seed, rounds=rounds, reused=cached is not None))
        p = np.zeros(len(test))
        if weights['lgb']:
            p += weights['lgb']*np.column_stack([components['lgb', str(s)] for s in SEEDS]).mean(axis=1)
        if weights['cat']:
            p += weights['cat']*components['cat', lock['variants']['cat']]
        predictions.append(p)
        metrics.append(dict(fold=fold, seconds=time.perf_counter()-tick, models=fitting))
        print(f'Final fold {fold}: complete, {metrics[-1]["seconds"]:.1f}s.', flush=True)
    sample[TARGET] = np.mean(predictions, axis=0)
    valid_prediction(sample[TARGET].to_numpy(), len(test))
    if not np.array_equal(sample['id'], test['id']):
        raise ValueError('Submission row identity differs')
    submission.parent.mkdir(parents=True, exist_ok=True)
    temporary = submission.with_suffix('.csv.tmp')
    sample.to_csv(temporary, index=False)
    temporary.replace(submission)
    summary = dict(status='complete', seeds=list(SEEDS), seed_weights=lock['seed_weights'],
        variants=lock['variants'], rounds=lock['rounds'], family_weights=weights,
        submission_sha256=fingerprint(submission), submission_rows=len(sample), submission_written=True,
        selection_sha256=selection_sha, folds=metrics, current_invocation_seconds=time.perf_counter()-started,
        sealed_evaluated=False, final_oof_auc=None, public_lb=None, note=NOTE)
    write_json(output/'final_summary.json', summary)
    print(f'Submission written: {submission}; SHA256={summary["submission_sha256"]}', flush=True)
    return summary
