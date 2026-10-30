"""Finite fresh-weight RealMLP batch; historical H never selects a recipe.

Inspired by yekenot Version10/script361819188 (Apache2.0) and MathsOnChain
discussion752304. Independent fit-local implementation, not score reproduction.
"""
import gc
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import auxiliary_realmlp as aux
from . import realmlp_short_recipe as base
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import FEATURES, CATEGORICAL, fingerprint
from .data import load_data

EXPERIMENT = 'gpu_priority_realmlp_batch76_v1'
MODULES = (*aux.MODULES, 'priority_realmlp.py')
DEPENDENCIES = aux.DEPENDENCIES
VARIANTS = ('short6_aux', 'public3_raw', 'public3_fe')
CANDIDATES = (*VARIANTS, 'equal_three')
PUBLIC_RECIPE = dict(base.RECIPE, n_epochs=3, batch_size=288, wd=.015,
                     lr_sched='flat_anneal', p_drop_sched='pow5', plr_sigma=.75)
COMBOS = (('Class', 'Type of Travel', 'Gender'), ('Class', 'Type of Travel', 'Age'),
          ('Food and drink', 'Cleanliness'), ('Flight Distance', 'Departure/Arrival time convenient'))
COUNT_COLS = (*CATEGORICAL, 'Leg room service', 'Flight Distance')
RECIPE = dict(variants={v: base.RECIPE if v == 'short6_aux' else PUBLIC_RECIPE for v in VARIANTS},
              auxiliary=aux.AUX_RECIPE, folds=5, seed=42, te_folds=5, te_smoothing=100.,
              weight=.1, total_budget_seconds=14400, fit_budget_seconds=1800,
              replay_rows=8192, replay_atol=1e-5, replay_rtol=0)
NOTE = ('Three prospectively fixed variants and their equal probability mean. '
        'Each uses5calibration+5final fits with8 internal networks;30fresh NN fits '
        '(240internal networks) plus480 auxiliary boosters. Five calibration fits '
        'share historicalH and overlapping training rows; not independent OOF. '
        'No evaluation predictors/labels in fit-local transforms or auxiliaries. '
        'Final fits include sealed only for fitting, never sealed scoring. '
        'Every candidate is59prob90/new10 and is submitted regardless of H/Public '
        'after integrity audit. No adaptive weight/epoch/feature/seed selection. '
        'Existing59/V18 final slots remain. CUDA0 only; no fallback or resume. '
        'Auxiliary replay covers deterministic first4096held+4096query rows per '
        'booster; NN producer GPU-to-CPU replay covers first8192query rows. '
        'Both atol1e-5/rtol0; this differs from75 full-query pilot replay. '
        'No pilot weights/public predictions are reused. Agent execution and '
        'submission authorized by the human on2026-10-30.')


def source_fingerprint():
    h = hashlib.sha256()
    for name in MODULES:
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n', '\n').encode())
    return h.hexdigest()


def validate_plan(plan):
    expected = dict(experiment=EXPERIMENT, source_sha256=source_fingerprint(),
                    recipe=RECIPE, dependencies=DEPENDENCIES,
                    variants=list(VARIANTS), candidates=list(CANDIDATES),
                    neural_fits=30, auxiliary_fits=480, maximum_submissions=4)
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError('Frozen76 plan/source differs')


def keys(frame, columns):
    out = pd.DataFrame(index=np.arange(len(frame)))
    for i, col in enumerate(columns):
        values = frame[col].reset_index(drop=True)
        values = values.astype(str) if col in CATEGORICAL else pd.Series(base.numeric_values(frame, col)).astype(str)
        if values.str.contains('|', regex=False).any():
            raise ValueError('Unexpected feature delimiter')
        out[i] = values
    return out.agg('|'.join, axis=1)


def fit_extra_state(fit):
    return dict(counts=[keys(fit, [c]).value_counts().sort_index().to_dict() for c in COUNT_COLS],
                combo_vocabularies=[sorted(keys(fit, c).unique().tolist()) for c in COMBOS],
                fit_rows=len(fit))


def transform_extra(frame, state):
    out = pd.DataFrame(index=np.arange(len(frame)))
    for i, col in enumerate(COUNT_COLS):
        out[f'fe_count{i}'] = (keys(frame, [col]).map(state['counts'][i]).fillna(0) / state['fit_rows']).astype(np.float32)
    for i in (0, 2):
        vocab = state['combo_vocabularies'][i]
        codes = pd.Index(vocab).get_indexer(keys(frame, COMBOS[i])) + 1
        out[f'fe_combo{i}'] = pd.Categorical(codes, categories=range(len(vocab)+1))
    return out


def te_state(k, y):
    yy = np.asarray(y, dtype=np.float64)
    prior = float(yy.mean())
    group = pd.DataFrame({'k': np.asarray(k), 'y': yy}).groupby('k', sort=True).y.agg(['sum', 'count'])
    m = RECIPE['te_smoothing']
    mapping = ((group['sum'] + m*prior) / (group['count'] + m)).to_dict()
    return dict(prior=prior, values=mapping, smoothing=m, fit_rows=len(yy))


def apply_te(k, state):
    return pd.Series(np.asarray(k)).map(state['values']).fillna(state['prior']).to_numpy(np.float32)


def crossfit_te(fit, y, query):
    yy = np.asarray(y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.arange(len(fit)), yy))
    train_features = np.full((len(fit), 4), np.nan, np.float32)
    query_features = np.empty((len(query), 4), np.float32)
    states = []
    for j, columns in enumerate(COMBOS):
        fk, qk = keys(fit, columns), keys(query, columns)
        inner = []
        for tr, va in folds:
            state = te_state(fk.iloc[tr], yy[tr])
            train_features[va, j] = apply_te(fk.iloc[va], state)
            inner.append(state)
        full = te_state(fk, yy)
        query_features[:, j] = apply_te(qk, full)
        states.append(dict(inner=inner, query=full))
    if not np.isfinite(train_features).all() or not np.isfinite(query_features).all():
        raise ValueError('Incomplete cross-fit TE')
    return train_features, query_features, states


def aux_task(fit, held, query, target, folder, deadline, *, test_only_cpu=False):
    import xgboost as xgb
    aux.check_budget(deadline)
    folder.mkdir()
    state = aux.fit_aux_preprocessor(fit, target)
    write_json(folder/'preprocessing.json', state)
    xf = aux.transform_aux(fit, state)
    rows = pd.concat([held, query], ignore_index=True)
    xq = aux.transform_aux(rows, state)
    labels = pd.Index(state['target_vocabulary']).get_indexer(aux.target_values(fit, target))
    classes, device = len(state['target_vocabulary']), 'cpu' if test_only_cpu else 'cuda:0'
    rounds = 3 if test_only_cpu else 200
    params = dict(tree_method='hist', device=device, nthread=4, seed=42, max_depth=2 if test_only_cpu else 6,
                  eta=.1, subsample=.8, colsample_bytree=.8, max_bin=256, reg_lambda=1.,
                  objective='binary:logistic' if classes == 2 else 'multi:softprob',
                  eval_metric='logloss' if classes == 2 else 'mlogloss')
    if classes > 2:
        params['num_class'] = classes
    class Guard(xgb.callback.TrainingCallback):
        def before_training(self, model):
            if json.loads(model.save_config())['learner']['generic_param']['device'] != device:
                raise RuntimeError('Auxiliary device fallback')
            return model
        def after_iteration(self, model, epoch, evals_log):
            aux.check_budget(deadline)
            if not np.isfinite(list(evals_log['fit'].values())[0][-1]):
                raise ValueError('Nonfinite auxiliary loss')
            return False
    started, history = time.perf_counter(), {}
    matrix = xgb.DMatrix(xf, label=labels, nthread=4)
    model = xgb.train(params, matrix, num_boost_round=rounds, evals=[(matrix, 'fit')],
                      evals_result=history, callbacks=[Guard()], verbose_eval=False)
    if model.num_boosted_rounds() != rounds:
        raise RuntimeError('Incomplete auxiliary rounds')
    prediction = aux.predict_aux(model, xq, classes)
    # The replay population is fixed by row position before prediction.
    replay_indices = np.r_[np.arange(min(4096, len(held))), len(held)+np.arange(min(4096, len(query)))]
    model.save_model(folder/'model.ubj')
    del model, matrix
    restored = xgb.Booster()
    restored.load_model(folder/'model.ubj')
    restored.set_param({'device': device, 'nthread': 4})
    replay = aux.predict_aux(restored, xq[replay_indices], classes)
    if not np.allclose(prediction[replay_indices], replay, atol=1e-5, rtol=0):
        raise ValueError('Auxiliary serialization replay failed')
    write_npz(folder/'replay.npz', indices=replay_indices, prediction=prediction[replay_indices], replay=replay)
    write_json(folder/'complete.json', dict(rounds=rounds, parameters=params, history=history,
        fit_rows=len(fit), held_rows=len(held), query_rows=len(query), replay_rows=len(replay),
        seconds=time.perf_counter()-started,
        replay_max_absolute_error=float(abs(prediction[replay_indices]-replay).max()),
        artifact_sha256={p.name: fingerprint(p) for p in folder.iterdir()}))
    return aux.observed_features(rows, state, prediction)


def build_auxiliary(fit, query, output, deadline, *, test_only_cpu=False):
    fit, query = fit.loc[:, FEATURES].reset_index(drop=True), query.loc[:, FEATURES].reset_index(drop=True)
    pa, pe = np.full((len(fit), 16), np.nan, np.float32), np.full((len(fit), 13), np.nan, np.float32)
    qa, qe = np.zeros((len(query), 16), np.float32), np.zeros((len(query), 13), np.float32)
    unknown = []
    folds = aux.aux_folds(len(fit))
    write_npz(output/'aux_folds.npz', **{f'held{k}': va for k, (_, va) in enumerate(folds)})
    for j, target in enumerate(aux.TARGETS):
        for k, (tr, va) in enumerate(folds):
            actual, expected, missing = aux_task(fit.iloc[tr], fit.iloc[va], query, target,
                output/f'aux_{j:02d}_{k}', deadline, test_only_cpu=test_only_cpu)
            pa[va, j], qa[:, j] = actual[:len(va)], qa[:, j] + actual[len(va):]/3
            if j < 13:
                pe[va, j], qe[:, j] = expected[:len(va)], qe[:, j] + expected[len(va):]/3
            unknown.append(dict(target=target, fold=k, unknown=missing))
            print(f'{output.name}: auxiliary {j*3+k+1}/48 complete', flush=True)
    af, aq = aux.finish_features(pa, pe), aux.finish_features(qa, qe)
    write_npz(output/'auxiliary_features.npz', fit=af, query=aq)
    write_json(output/'auxiliary_unknown.json', unknown)
    return af, aq


def nn_recipe(variant, test_only_cpu=False):
    recipe = dict(RECIPE['variants'][variant])
    if test_only_cpu:
        recipe.update(n_epochs=1, n_ens=2, batch_size=64, hidden_sizes=[16, 16],
                      plr_hidden_1=4, plr_hidden_2=4, verbosity=0)
    return recipe


def fit_nn(xfit, y, query, cats, folder, variant, deadline, *, test_only_cpu=False):
    import cloudpickle
    aux.check_budget(deadline)
    folder.mkdir()
    torch, cls, _ = aux.preflight(test_only_cpu)
    device, recipe = 'cpu' if test_only_cpu else 'cuda:0', nn_recipe(variant, test_only_cpu)
    if not test_only_cpu:
        torch.cuda.reset_peak_memory_stats()
    model, started = cls(device=device, **recipe), time.perf_counter()
    model.fit(xfit, np.asarray(y), val_idxs=np.array([], np.int64), cat_col_names=cats,
              time_to_fit_in_seconds=min(RECIPE['fit_budget_seconds'], deadline-time.perf_counter()))
    if not test_only_cpu:
        torch.cuda.synchronize()
    aux.check_budget(deadline)
    if (not np.isclose(model.cv_alg_interface_.model.progress.epoch_float, recipe['n_epochs'], atol=1e-6, rtol=0)
            or list(model.classes_) != [0, 1] or model.cv_alg_interface_.device != device):
        raise RuntimeError('Incomplete NN epochs or device/polarity mismatch')
    if any(not torch.isfinite(p).all().item() for p in model.cv_alg_interface_.model.parameters()):
        raise ValueError('Nonfinite NN parameters')
    resolved = model.get_config()
    if any(resolved[k] != v for k, v in recipe.items()):
        raise ValueError('Resolved NN recipe differs')
    prediction = base.probability(model.predict_proba(query)[:, 1].astype(np.float64), len(query))
    peak = None if test_only_cpu else torch.cuda.max_memory_allocated()
    model.to('cpu')
    with (folder/'model.pkl').open('wb') as f:
        cloudpickle.dump(model, f, protocol=5)
    del model
    gc.collect()
    if not test_only_cpu:
        torch.cuda.empty_cache()
    replay = aux.saved_nn_prediction(folder/'model.pkl', query.iloc[:8192])
    if not np.allclose(prediction[:len(replay)], replay, atol=1e-5, rtol=0):
        raise ValueError('NN serialized CPU replay failed')
    write_npz(folder/'predictions.npz', prediction=prediction, replay=replay)
    write_json(folder/'complete.json', dict(variant=variant, recipe=recipe, resolved_config=resolved,
        input_columns=list(xfit.columns), fit_rows=len(xfit), query_rows=len(query),
        epochs=recipe['n_epochs'], internal_networks=recipe['n_ens'], device=device,
        replay_rows=len(replay), replay_max_absolute_error=float(abs(prediction[:len(replay)]-replay).max()),
        peak_allocated_bytes=peak, seconds=time.perf_counter()-started,
        artifact_sha256={p.name: fingerprint(p) for p in folder.iterdir()}))
    return prediction


def run(data, baseline_path, output, plan, *, test_only_cpu=False, fixture_baseline=None, fixture_tasks=None):
    started = time.perf_counter()
    validate_plan(plan)
    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Data/output overlap')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Existing/partial76 output; no resume')
    train, test, sample, y, hashes = load_data(data)
    if hashes != plan['input_sha256']:
        raise ValueError('Input hashes differ')
    if (test_only_cpu and len(train) > 1000) or (not test_only_cpu and (fixture_baseline is not None or fixture_tasks is not None)):
        raise ValueError('CPU fixture boundary exceeded')
    arrays = base.layout(y)
    split_hashes = {k: base.array_hash(v) for k, v in arrays.items()}
    if plan['split_sha256'] != split_hashes:
        raise ValueError('Split hashes differ')
    h = arrays['historical_h']
    bh, bt = base.baseline(baseline_path, sample, h) if fixture_baseline is None else fixture_baseline
    base.probability(bh, len(h)); base.probability(bt, len(test))
    torch, _, versions = aux.preflight(test_only_cpu)
    tasks = [f'{mode}_{i}' for mode in ('calibration', 'final') for i in range(5)]
    if fixture_tasks is not None:
        tasks = list(fixture_tasks)
    ensure_manifest(output, dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''), plan=plan,
        versions=versions, tasks=tasks, note=NOTE, baseline_h_sha256=base.array_hash(bh),
        baseline_test_sha256=base.array_hash(bt)))
    write_npz(output/'split.npz', **arrays)
    deadline = started+RECIPE['total_budget_seconds']
    predictions = {v: {} for v in VARIANTS}
    memory = aux.DeviceMemorySampler(not test_only_cpu)
    try:
        with memory:
            for name in tasks:
                fit_indices = arrays[name]
                fit, query = train.iloc[fit_indices], train.iloc[h] if name.startswith('calibration') else test
                folder = output/name
                folder.mkdir()
                write_npz(folder/'rows.npz', fit_indices=fit_indices, fit_ids=fit.id.to_numpy(),
                          query_ids=query.id.to_numpy())
                write_json(folder/'identity.json', dict(fit_y_sha256=base.array_hash(y.iloc[fit_indices]),
                    fit_ids_sha256=base.array_hash(fit.id), query_ids_sha256=base.array_hash(query.id)))
                state = base.fit_preprocessor(fit)
                write_json(folder/'preprocessing.json', state)
                xf, cats = base.transform(fit, state)
                xq, _ = base.transform(query, state)
                # Complete all fixed raw/FE models irrespective of diagnostic outcomes.
                predictions['public3_raw'][name] = fit_nn(xf, y.iloc[fit_indices], xq, cats,
                    folder/'public3_raw', 'public3_raw', deadline, test_only_cpu=test_only_cpu)
                extra = fit_extra_state(fit)
                ef, eq = transform_extra(fit, extra), transform_extra(query, extra)
                tf, tq, te = crossfit_te(fit, y.iloc[fit_indices], query)
                write_json(folder/'extra_preprocessing.json', dict(extra=extra, target_encoding=te))
                write_npz(folder/'te_features.npz', fit=tf, query=tq)
                ff, fq = pd.concat([xf, ef], axis=1), pd.concat([xq, eq], axis=1)
                for j in range(4):
                    ff[f'fe_te{j}'], fq[f'fe_te{j}'] = tf[:, j], tq[:, j]
                predictions['public3_fe'][name] = fit_nn(ff, y.iloc[fit_indices], fq,
                    cats+['fe_combo0', 'fe_combo2'], folder/'public3_fe', 'public3_fe', deadline, test_only_cpu=test_only_cpu)
                del ff, fq, ef, eq, tf, tq, te, extra
                af, aq = build_auxiliary(fit, query, folder, deadline, test_only_cpu=test_only_cpu)
                ff, fq = xf.copy(), xq.copy()
                for j, col in enumerate(aux.AUX_COLUMNS):
                    ff[col], fq[col] = af[:, j], aq[:, j]
                predictions['short6_aux'][name] = fit_nn(ff, y.iloc[fit_indices], fq, cats,
                    folder/'short6_aux', 'short6_aux', deadline, test_only_cpu=test_only_cpu)
                del xf, xq, ff, fq, af, aq
                gc.collect()
                torch.cuda.empty_cache() if not test_only_cpu else None
                write_json(output/'progress.json', dict(completed_scopes=list(predictions['short6_aux']),
                    neural_fits=3*len(predictions['short6_aux']), auxiliary_fits=48*len(predictions['short6_aux'])))
                print(f'Scope {name} complete; no AUC inspected', flush=True)
        write_json(output/'device_memory.json', memory.report())
        aux.check_budget(deadline)
        modes = {mode: [n for n in tasks if n.startswith(mode)] for mode in ('calibration', 'final')}
        if any(not names for names in modes.values()):
            raise ValueError('Both calibration and final modes required')
        saved = dict(baseline_h=bh, baseline_test=bt, selection_indices=h, test_ids=sample.id.to_numpy())
        means = {}
        for variant in VARIANTS:
            means[variant] = {}
            for mode, names in modes.items():
                members = np.stack([predictions[variant][name] for name in names])
                saved[f'{variant}_{mode}_members'] = members
                means[variant][mode] = members.mean(0, dtype=np.float64)
                saved[f'{variant}_{mode}'] = means[variant][mode]
        means['equal_three'] = {mode: np.stack([means[v][mode] for v in VARIANTS]).mean(0, dtype=np.float64) for mode in modes}
        scores, submissions = {}, {}
        for candidate in CANDIDATES:
            hp = .9*np.asarray(bh) + .1*means[candidate]['calibration']
            tp = base.probability(.9*np.asarray(bt) + .1*means[candidate]['final'], len(test))
            saved[f'{candidate}_blend_h'], saved[f'{candidate}_blend_test'] = hp, tp
            path = output/f'submission_{candidate}.csv'
            sample.assign(satisfaction=tp).to_csv(path, index=False, lineterminator='\n')
            submissions[candidate] = dict(file=path.name, sha256=fingerprint(path), rows=len(test))
            scores[candidate] = dict(single_or_mean=float(roc_auc_score(y.iloc[h], means[candidate]['calibration'])),
                                      fixed10pct=float(roc_auc_score(y.iloc[h], hp)))
        write_npz(output/'predictions.npz', **saved)
        summary = dict(status='complete', neural_fits=3*len(tasks), auxiliary_fits=48*len(tasks),
            internal_networks=3*len(tasks)*nn_recipe(VARIANTS[0], test_only_cpu)['n_ens'],
            baseline59_h_auc=float(roc_auc_score(y.iloc[h], bh)), historical_h_auc=scores,
            independent_validation=False, submissions=submissions, sealed_evaluated=False,
            final_pair_changed=False, pipeline_seconds=time.perf_counter()-started, note=NOTE,
            artifact_sha256={p.relative_to(output).as_posix(): fingerprint(p) for p in sorted(output.rglob('*')) if p.is_file()})
        write_json(output/'summary.json', summary)
        return summary
    except Exception as exc:
        write_json(output/'failure.json', dict(status='failed', error_type=type(exc).__name__, message=str(exc),
                    pipeline_seconds=time.perf_counter()-started, no_implicit_resume=True))
        raise
