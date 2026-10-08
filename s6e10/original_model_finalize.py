"""Freeze a source-probability LGB63/Cat procedure before unscored final fits."""
import gc
import hashlib
import json
import time
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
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
from .original_audit import ORIGINAL_SHA256, find_original_data
from .original_model import (SOURCE_COLUMN, SOURCE_ROUNDS, VARIANTS, digest, fit_source_model,
                             purge_source, source_parameters)
from .original_distance import PURGE_RULE
from .original_model_comparison import source_fingerprint as prior_source
from .paired_lgb import valid_prediction
from .split import make_splits

EXPERIMENT = 'cpu_original_model_finalize_v1'
CANDIDATES = dict(lgb=VARIANTS, cat=CAT_VARIANTS)
NOTE = ('One development inner split selects the source-probability challenger to fixed '
        'LGB63 distance TE/profile/frequency and raw/TE CatBoost, then locks rounds and '
        'the unchanged coarse Cat weight grid before five unscored final fits. No XGB '
        'or seed averaging. Source500 rounds, vocabulary and all21/all20 predictor-only '
        'purge are unchanged from stage37. Source labels never join competition rows; '
        'competition labels never train the source model. Competition TE/statistics '
        'remain fit-local. No outer/leaderboard refinement or sealed rescoring. Stage38 '
        'historical OOF is not an evaluation of this global lock; no independent evidence, '
        'zero selection bias, source independence or Public/Private gain claim.')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_fingerprint():
    h = hashlib.sha256(prior_source().encode())
    # Include dependencies used in final fitting and coarse blend selection.
    for name in ('original_model_finalize', 'catboost_comparison', 'diversity'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name+'.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


class CachedSource:
    def __init__(self, ids, probability, provenance):
        self.values = pd.Series(probability, index=ids)
        self.provenance = provenance

    def predict(self, frame):
        return self.values.loc[frame['id']].to_numpy(dtype=np.float32)


def checked_source(output, train, test, threads):
    meta_path, binary = output/'source.json', output/'source_predictions.npz'
    if not meta_path.is_file():
        if (output/'selection.json').exists() or (output/'finalization_state.json').exists():
            raise ValueError('Missing source cache after selection; no refitting')
        return None
    meta = read_json(meta_path)
    manifest = read_json(output/'manifest.json')
    if (meta['manifest_sha256'] != fingerprint(output/'manifest.json')
            or not binary.is_file() or meta['prediction_sha256'] != fingerprint(binary)
            or meta['recipe_sha256'] != digest(meta['provenance'])
            or meta['provenance']['original_sha256'] != manifest['original_sha256']
            or meta['provenance']['input_sha256'] != manifest['input_sha256']
            or meta['provenance']['rule'] != PURGE_RULE
            or meta['provenance']['model_parameters'] != source_parameters(threads)
            or meta['provenance']['fixed_rounds'] != SOURCE_ROUNDS
            or meta['provenance']['competition_labels_used'] is not False
            or meta['provenance']['early_stopping'] is not False
            or meta['provenance']['validation_scoring'] is not False):
        raise ValueError('Source cache identity differs; no refitting')
    with np.load(binary, allow_pickle=False) as a:
        ids = np.concatenate((train['id'].to_numpy(), test['id'].to_numpy()))
        p = a['probability'].copy()
        if not np.array_equal(ids, a['ids']) or p.dtype != np.float32:
            raise ValueError('Source prediction row identity/dtype differs')
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Source cache requires distinct competition IDs')
    valid_prediction(p, len(ids))
    return CachedSource(ids, p, meta['provenance'])


def prepare_source(output, original, train, test, hashes, config):
    source = checked_source(output, train, test, config.threads)
    if source is not None:
        print('Reuse checked source-model probabilities; no source fitting.', flush=True)
        return source
    retained, labels, provenance = purge_source(pd.read_csv(original), train, test)
    if fingerprint(original) != read_json(output/'manifest.json')['original_sha256']:
        raise ValueError('Original data changed before source fitting')
    provenance.update(original_sha256=fingerprint(original), input_sha256=hashes)
    print(f'Source-only CPU LGB: {len(retained):,} retained rows, fixed500 rounds.', flush=True)
    predictor = fit_source_model(retained, labels, config.threads, provenance)
    p = np.concatenate((predictor.predict(train), predictor.predict(test)))
    binary = output/'source_predictions.npz'
    write_npz(binary, ids=np.concatenate((train['id'], test['id'])), probability=p)
    write_json(output/'source.json', dict(manifest_sha256=fingerprint(output/'manifest.json'),
        prediction_sha256=fingerprint(binary), recipe_sha256=digest(predictor.provenance),
        provenance=predictor.provenance))
    del predictor, retained, labels
    gc.collect()
    return checked_source(output, train, test, config.threads)


def frames(family, variant, fit, valid, test, labels, seed, source):
    if family not in CANDIDATES or variant not in CANDIDATES[family]:
        raise ValueError('Unknown frozen family/representation')
    if family == 'cat':
        return distance_te_features(fit, valid, test, variant, labels, seed)
    result = build_frequency_pair(fit, valid, test, labels, seed)[VARIANTS[0]]
    if variant == VARIANTS[1]:
        result = tuple(x.assign(**{SOURCE_COLUMN: source.predict(q)})
                       for x, q in zip(result, (fit, valid, test)))
    return result


def checked_prediction(output, stem, expected, rows, fit, valid, ids=None):
    path, binary = output/(stem+'.json'), output/(stem+'.npz')
    if not path.is_file():
        return None
    meta = read_json(path)
    if (any(meta.get(k) != v for k, v in expected.items()) or not binary.is_file()
            or meta['prediction_sha256'] != fingerprint(binary)):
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


def checked_inner(output, family, variant, y, fit, valid, config):
    cached = checked_prediction(output, f'inner_{family}_{variant}',
        dict(manifest_sha256=fingerprint(output/'manifest.json'),
             source_cache_sha256=fingerprint(output/'source.json'), family=family, variant=variant),
        len(valid), fit, valid)
    if cached is None:
        return None
    p, m = cached
    if (type(m['best_iteration']) is not int or type(m['evaluated_rounds']) is not int
            or not 1 <= m['best_iteration'] <= m['evaluated_rounds'] < config.max_rounds
            or m['auc'] != float(roc_auc_score(y.iloc[valid], p))):
        raise ValueError('Inner score/round cap differs')
    return p, m


def derive_lock(output, inner, yvalid, config, protocol):
    variants, rounds, selected = {}, {}, {}
    for family, pair in CANDIDATES.items():
        first, second = pair
        choice = second if inner[family, second][1]['auc']-inner[family, first][1]['auc'] > protocol.min_inner_gain else first
        variants[family], rounds[family] = choice, inner[family, choice][1]['best_iteration']
        selected[family] = inner[family, choice][0]
    weight, scores = choose_weight(yvalid, selected['lgb'], selected['cat'], protocol.min_inner_gain)
    return dict(manifest_sha256=fingerprint(output/'manifest.json'),
        source_cache_sha256=fingerprint(output/'source.json'),
        inner_cache_sha256={f'{f}_{v}': fingerprint(output/f'inner_{f}_{v}.json')
                           for f, pair in CANDIDATES.items() for v in pair},
        variants=variants, rounds=rounds, cat_weight=weight, cat_inner_auc=scores,
        te_seed=config.seed+config.n_splits, selection_scope='single development inner split',
        outer_scores_used=False, sealed_scores_used=False, leaderboard_used=False)


def lock_selection(train, test, y, development, output, config, protocol, source):
    fit, valid = inner_split(development, y, config.n_splits, protocol)
    inner = {(f, v): checked_inner(output, f, v, y, fit, valid, config)
             for f, pair in CANDIDATES.items() for v in pair}
    path = output/'selection.json'
    if path.exists() or (output/'finalization_state.json').exists():
        if not path.is_file() or any(m is None for m in inner.values()):
            raise ValueError('Incomplete locked inner caches; no refitting')
        expected = derive_lock(output, inner, y.iloc[valid], config, protocol)
        if read_json(path) != expected:
            raise ValueError('Selection differs from frozen inner rule')
        state = output/'finalization_state.json'
        if state.is_file() and read_json(state) != dict(selection_sha256=fingerprint(path)):
            raise ValueError('Selection changed after finalization began')
        print('Reuse checked development source/blend lock.', flush=True)
        return expected
    for (family, variant), cached in inner.items():
        if cached is not None:
            continue
        print(f'Lock: development inner CPU {family} {variant}.', flush=True)
        xf, xv, _ = frames(family, variant, train.iloc[fit], train.iloc[valid], test.iloc[:0],
                          y.iloc[fit], config.seed+config.n_splits, source)
        if family == 'lgb':
            model = fit_inner(xf, y.iloc[fit], xv, y.iloc[valid], config, 'leaves63')
            p = model.predict_proba(xv)[:, 1]
            rounds, evaluated = int(model.best_iteration_), len(model.evals_result_['validation']['auc'])
        else:
            model = fit_cat(xf, y.iloc[fit], config, xv, y.iloc[valid])
            p = cat_predict(model, xv)
            rounds, evaluated = int(model.get_best_iteration())+1, len(model.get_evals_result()['validation']['AUC'])
        valid_prediction(p, len(valid))
        if not 1 <= rounds <= evaluated < config.max_rounds:
            raise ValueError('Inner model hit round cap; no final fitting')
        meta = dict(manifest_sha256=fingerprint(output/'manifest.json'), family=family, variant=variant,
            source_cache_sha256=fingerprint(output/'source.json'),
            auc=float(roc_auc_score(y.iloc[valid], p)), best_iteration=rounds, evaluated_rounds=evaluated)
        save_prediction(output, f'inner_{family}_{variant}', p, meta, fit, valid)
        inner[family, variant] = checked_inner(output, family, variant, y, fit, valid, config)
        del model, xf, xv
        gc.collect()
    lock = derive_lock(output, inner, y.iloc[valid], config, protocol)
    write_json(path, lock)
    return lock


def run_original_model_finalize(data, original, output, submission, config=None, protocol=None,
                                expected_hashes=None, expected_original=ORIGINAL_SHA256):
    started = time.perf_counter()
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    data, original, output, submission = (Path(p).resolve() for p in (data, original, output, submission))
    for source in (data, original):
        if (output == source or source in output.parents or output in source.parents
                or submission == source or source in submission.parents or submission in source.parents):
            raise ValueError('Output/submission must be separate from inputs')
    if (submission.suffix != '.csv' or submission == output or submission in output.parents
            or (output in submission.parents and submission.name != 'submission.csv')):
        raise ValueError('Submission must be separate from cache files')
    original = find_original_data(override=original, expected_sha256=expected_original)
    train, test, sample, y, hashes = load_data(data)
    ids = np.concatenate((train['id'].to_numpy(), test['id'].to_numpy()))
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Distinct train/test IDs required; no fitting')
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data differs; no fitting')
    development, sealed = sealed_split(y, protocol)
    splits, fold_id = make_splits(y, config.n_splits, config.seed)
    ensure_manifest(output, dict(schema_version=1, experiment=EXPERIMENT, input_sha256=hashes,
        original_sha256=expected_original, source_sha256=source_fingerprint(), config=config.to_dict(),
        versions=dict(runtime_versions(), catboost=cb.__version__),
        protocol={k: v for k, v in protocol.to_dict().items() if k not in ('candidates', 'tie_break')},
        candidates={f: list(v) for f, v in CANDIDATES.items()}, cat_weight_grid=list(WEIGHTS),
        split_sha256=hashlib.sha256(development.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        lgb_parameters=capacity_parameters(config, 'leaves63'), cat_parameters=cat_parameters(config),
        source_parameters=source_parameters(config.threads), source_rounds=SOURCE_ROUNDS,
        final_validation_scoring=False, sealed_evaluated=False))
    source = prepare_source(output, original, train, test, hashes, config)
    lock = lock_selection(train, test, y, development, output, config, protocol, source)
    selection_sha = fingerprint(output/'selection.json')
    write_json(output/'finalization_state.json', dict(selection_sha256=selection_sha))
    weights = dict(lgb=1-lock['cat_weight'], cat=lock['cat_weight'])
    print(f"Locked variants={lock['variants']}; weights={weights}; rounds={lock['rounds']}. No final scoring.", flush=True)
    cache, expected = {}, {}
    # Validate every later checkpoint before starting an earlier missing fit.
    for fold, (fit, valid) in enumerate(splits):
        for family in CANDIDATES:
            stem = f'final_{family}_{fold}'
            expected[fold, family] = dict(manifest_sha256=fingerprint(output/'manifest.json'),
                selection_sha256=selection_sha, fold=fold, family=family,
                variant=lock['variants'][family], rounds=lock['rounds'][family])
            cache[fold, family] = checked_prediction(output, stem, expected[fold, family],
                len(test), fit, valid, test['id'].to_numpy())
    predictions, metrics = [], []
    for fold, (fit, valid) in enumerate(splits):
        tick, p, families = time.perf_counter(), np.zeros(len(test)), {}
        for family, weight in weights.items():
            if not weight:
                continue
            cached = cache[fold, family]
            if cached is None:
                variant = lock['variants'][family]
                print(f'Final fold {fold}: fixed CPU {family} on {len(fit):,} rows.', flush=True)
                xf, _, xt = frames(family, variant, train.iloc[fit], train.iloc[:0], test,
                                  y.iloc[fit], config.seed+fold, source)
                if family == 'lgb':
                    model = fit_outer(xf, y.iloc[fit], config, lock['rounds'][family], 'leaves63')
                    fp = model.predict_proba(xt)[:, 1]
                else:
                    model = fit_cat(xf, y.iloc[fit], config, rounds=lock['rounds'][family])
                    fp = cat_predict(model, xt)
                valid_prediction(fp, len(test))
                save_prediction(output, f'final_{family}_{fold}', fp, expected[fold, family],
                                fit, valid, test['id'].to_numpy())
                del model, xf, xt
                gc.collect()
            else:
                fp = cached[0]
                print(f'Final fold {fold}: reuse checked {family}.', flush=True)
            p += weight*fp
            families[family] = dict(weight=weight, reused=cached is not None)
        predictions.append(p)
        metrics.append(dict(fold=fold, seconds=time.perf_counter()-tick, families=families))
        print(f'Final fold {fold}: complete, {metrics[-1]["seconds"]:.1f}s.', flush=True)
    sample[TARGET] = np.mean(predictions, axis=0)
    valid_prediction(sample[TARGET].to_numpy(), len(test))
    if not np.array_equal(sample['id'], test['id']):
        raise ValueError('Submission row identity differs')
    submission.parent.mkdir(parents=True, exist_ok=True)
    temporary = submission.with_suffix('.csv.tmp')
    sample.to_csv(temporary, index=False)
    temporary.replace(submission)
    summary = dict(status='complete', variants=lock['variants'], rounds=lock['rounds'], family_weights=weights,
        submission_sha256=fingerprint(submission), submission_rows=len(sample), submission_written=True,
        source_provenance=source.provenance, selection_sha256=selection_sha, folds=metrics,
        current_invocation_seconds=time.perf_counter()-started, sealed_evaluated=False,
        final_oof_auc=None, public_lb=None, note=NOTE)
    write_json(output/'final_summary.json', summary)
    print(f'Submission written: {submission}; SHA256={summary["submission_sha256"]}', flush=True)
    return summary
