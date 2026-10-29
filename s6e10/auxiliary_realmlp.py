"""Fit-only auxiliary-feature/RealMLP resource pilot, without accuracy selection.

Motivation: MathsOnChain discussion752304 and Apache2.0 notebooks361569786 /
361586622. Independent implementation; no public predictions or code execution.
Unlike the public transductive recipe, every auxiliary dependency excludes query,
historical H, sealed and test. This is not a reproduction of its reported AUC.
"""
import gc
import hashlib
import json
import pickle
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from . import realmlp_short_recipe as base
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import FEATURES, CATEGORICAL, RATINGS, fingerprint
from .data import load_data

EXPERIMENT = 'gpu_auxiliary_realmlp_resource_pilot_v1'
MODULES = ('audit.py', 'artifacts.py', 'data.py', 'realmlp_short_recipe.py',
           'auxiliary_realmlp.py')
DEPENDENCIES = dict(base.DEPENDENCIES, xgboost='3.1.3')
TARGETS = tuple(RATINGS + ['Customer Type', 'Type of Travel', 'Class'])
AUX_COLUMNS = tuple([f'aux_p_{c}' for c in TARGETS]
                    + [f'aux_ev_{c}' for c in RATINGS] + ['aux_loglik'])
AUX_RECIPE = dict(folds=3, seed=42, rounds=200, max_depth=6, learning_rate=.1,
                  subsample=.8, colsample_bytree=.8, max_bin=256,
                  reg_lambda=1., n_threads=4)
RECIPE = dict(seed=42, fit_rows=16384, query_rows=2048, budget_seconds=1800,
              realmlp_fit_budget_seconds=600, auxiliary=AUX_RECIPE,
              realmlp=base.RECIPE, replay_atol=1e-5, replay_rtol=0)
NOTE = ('Resource-only fit-only auxiliary-feature pilot. Sixteen observed-input '
        'targets, three cross-fit folds, exactly48 fresh XGBoost boosters with200 '
        'fixed rounds. Each target is excluded from its20 predictors; satisfaction '
        'and id never enter auxiliary learning. Fold-local vocabularies and zero '
        'numeric imputation. Unknown target probability0, log clipped at1e-6. '
        'Training features are out-of-fold; query probabilities/expectations are '
        'averaged over3 auxiliary models before computing loglik. No full-fit '
        'auxiliary refit. Two fresh RealMLP fits: raw38 control and raw38+30aux, '
        'same72 six-epoch/eight-network recipe, no validation rows or labels. '
        '16384fit/2048query; H/sealed/query/test excluded from all fitting. '
        'No original data, TE, public OOF, AUC, blend selection, CSV or submission. '
        'All auxiliary models have full held+query same-device serialization '
        'replay; both RealMLPs have full-query serialized GPU-to-CPU replay, '
        'atol1e-5/rtol0. No independent local replay claim. GPU0 only, no CPU '
        'fallback/resume. Total1800s checked between rounds/phases; an active '
        'operation is not forcibly interrupted. Single-class auxiliary folds, '
        'OOM/nonfinite/incomplete/replay failure stop and retain failure.json. '
        'Pilot weights are not reusable for accuracy evaluation. User executes.')


def source_fingerprint():
    h = hashlib.sha256()
    for name in MODULES:
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n', '\n').encode())
    return h.hexdigest()


def ah(value):
    return base.array_hash(value)


def partitions(y):
    labels = np.asarray(y)
    dev, sealed = train_test_split(np.arange(len(y)), test_size=.2,
                                  random_state=3407, stratify=labels)
    pool, h = train_test_split(np.sort(dev), test_size=.2,
                              random_state=104734, stratify=labels[np.sort(dev)])
    fit, query = train_test_split(np.sort(pool), test_size=.2,
                                 random_state=104735, stratify=labels[np.sort(pool)])
    fit = np.sort(np.random.default_rng(42).choice(np.sort(fit),
                  min(len(fit), RECIPE['fit_rows']), replace=False))
    query = np.sort(query)[:RECIPE['query_rows']]
    if len(fit) < 32 or not len(query):
        raise ValueError('Insufficient pilot rows')
    if any(np.intersect1d(fit, blocked).size for blocked in (query, h, sealed)):
        raise ValueError('Query/H/sealed entered fit')
    return dict(fit=fit, query=query, historical_h=np.sort(h), sealed=np.sort(sealed))


def aux_folds(rows):
    return list(KFold(3, shuffle=True, random_state=42).split(np.arange(rows)))


def check_budget(deadline):
    if time.perf_counter() >= deadline:
        raise RuntimeError('Stage75 total resource budget exceeded; no resume')


def target_values(frame, target):
    values = frame[target]
    if values.isna().any():
        raise ValueError('Missing auxiliary target')
    if target in CATEGORICAL:
        return values.astype(str).to_numpy()
    out = values.to_numpy(dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite auxiliary target')
    return out


def fit_aux_preprocessor(fit, target):
    if target not in TARGETS:
        raise ValueError('Unknown auxiliary target')
    features = [c for c in FEATURES if c != target]
    vocabulary = np.unique(target_values(fit, target)).tolist()
    if len(vocabulary) < 2:
        raise ValueError('Single-class auxiliary fold; no fallback')
    return dict(target=target, features=features, target_vocabulary=vocabulary,
                categorical_vocabularies={c: sorted(fit[c].dropna().astype(str).unique().tolist())
                                          for c in features if c in CATEGORICAL},
                numeric_imputation=0., unknown_category=0, unknown_target_probability=0.)


def transform_aux(frame, state):
    if state['features'] != [c for c in FEATURES if c != state['target']]:
        raise ValueError('Auxiliary feature schema differs')
    out = np.empty((len(frame), 20), dtype=np.float32)
    for i, c in enumerate(state['features']):
        if c in CATEGORICAL:
            out[:, i] = pd.Index(state['categorical_vocabularies'][c]).get_indexer(
                frame[c].astype('string').fillna('').to_numpy()) + 1
        else:
            out[:, i] = base.numeric_values(frame, c)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite auxiliary predictors')
    return out


def proba_matrix(value, rows, classes):
    a = np.asarray(value, dtype=np.float32)
    if classes == 2 and a.shape == (rows,):
        a = np.column_stack([1-a, a])
    if (a.shape != (rows, classes) or not np.isfinite(a).all()
            or ((a < 0) | (a > 1)).any() or not np.allclose(a.sum(1), 1, atol=1e-5, rtol=0)):
        raise ValueError('Invalid auxiliary probabilities')
    return a


def observed_features(frame, state, proba):
    vocabulary = state['target_vocabulary']
    p = proba_matrix(proba, len(frame), len(vocabulary))
    codes = pd.Index(vocabulary).get_indexer(target_values(frame, state['target']))
    actual = np.zeros(len(frame), dtype=np.float32)
    known = codes >= 0
    actual[known] = p[np.flatnonzero(known), codes[known]]
    expected = None
    if state['target'] in RATINGS:
        expected = (p @ np.asarray(vocabulary, dtype=np.float32)).astype(np.float32)
    return actual, expected, int((~known).sum())


def finish_features(actual, expected):
    loglik = np.log(np.clip(actual, 1e-6, 1)).sum(axis=1, dtype=np.float32)
    out = np.column_stack([actual, expected, loglik]).astype(np.float32)
    if out.shape[1] != 30 or not np.isfinite(out).all():
        raise ValueError('Incomplete auxiliary feature block')
    return out


def preflight(test_only_cpu=False):
    import importlib.metadata as md
    import xgboost as xgb
    torch, cls, versions = base.preflight(test_only_cpu)
    if {k: md.version(k) for k in DEPENDENCIES} != DEPENDENCIES:
        raise ValueError('Stage75 pinned dependencies differ')
    build = xgb.build_info()
    if not test_only_cpu and not build.get('USE_CUDA'):
        raise RuntimeError('XGBoost CUDA build required')
    versions.update(xgboost=md.version('xgboost'), xgboost_build=build)
    return torch, cls, versions


class DeviceMemorySampler:
    """Sample physical-device memory; not a process peak or allocation tracer."""
    def __init__(self, enabled):
        self.enabled, self.samples, self.errors = enabled, [], []
        self.stop = threading.Event()

    def sample(self):
        raw = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                              '--format=csv,noheader,nounits'], check=True,
                             capture_output=True, text=True, timeout=5).stdout
        rows = [line.split(',') for line in raw.strip().splitlines()]
        self.samples.append(dict(seconds=time.perf_counter(), devices=[
            dict(physical_index=int(i.strip()), uuid=u.strip(), used_mib=int(m.strip()))
            for i, u, m in rows]))

    def loop(self):
        while not self.stop.wait(1):
            try:
                self.sample()
            except Exception as exc:
                self.errors.append(type(exc).__name__ + ': ' + str(exc))

    def __enter__(self):
        if self.enabled:
            self.sample()  # Fail before training if measurement is unavailable.
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *args):
        if self.enabled:
            self.stop.set()
            self.thread.join(timeout=6)

    def report(self):
        peaks = {}
        for sample in self.samples:
            for row in sample['devices']:
                key = row['uuid']
                peaks[key] = max(peaks.get(key, 0), row['used_mib'])
        return dict(scope='nvidia-smi physical-device-wide used memory, sampled1s; '
                         'includes other processes, not a process peak; all visible physical GPUs',
                    enabled=self.enabled, sample_count=len(self.samples),
                    peak_observed_mib_by_uuid=peaks, errors=self.errors)


def predict_aux(model, x, classes):
    import xgboost as xgb
    return proba_matrix(model.predict(xgb.DMatrix(x, nthread=4)), len(x), classes)


def fit_aux_task(fit, held_and_query, target, folder, deadline, *, test_only_cpu=False):
    import xgboost as xgb
    check_budget(deadline)
    folder.mkdir()
    state = fit_aux_preprocessor(fit, target)
    write_json(folder/'preprocessing.json', state)
    xfit, xquery = transform_aux(fit, state), transform_aux(held_and_query, state)
    labels = pd.Index(state['target_vocabulary']).get_indexer(target_values(fit, target))
    classes, device = len(state['target_vocabulary']), 'cpu' if test_only_cpu else 'cuda:0'
    rounds = 3 if test_only_cpu else AUX_RECIPE['rounds']
    params = dict(tree_method='hist', device=device, nthread=4, seed=42,
                  max_depth=2 if test_only_cpu else 6, eta=.1, subsample=.8,
                  colsample_bytree=.8, max_bin=256, reg_lambda=1.,
                  objective='binary:logistic' if classes == 2 else 'multi:softprob',
                  eval_metric='logloss' if classes == 2 else 'mlogloss')
    if classes > 2:
        params['num_class'] = classes

    class Guard(xgb.callback.TrainingCallback):
        def before_training(self, model):
            check_budget(deadline)
            actual = json.loads(model.save_config())['learner']['generic_param']['device']
            if actual != device:
                raise RuntimeError('XGBoost device fallback prohibited')
            return model

        def before_iteration(self, model, epoch, evals_log):
            check_budget(deadline)
            return False

        def after_iteration(self, model, epoch, evals_log):
            check_budget(deadline)
            if not np.isfinite(list(evals_log['fit'].values())[0][-1]):
                raise ValueError('Nonfinite auxiliary fit loss')
            return False

    started, history = time.perf_counter(), {}
    matrix = xgb.DMatrix(xfit, label=labels, nthread=4)
    model = xgb.train(params, matrix, num_boost_round=rounds, evals=[(matrix, 'fit')],
                      evals_result=history, callbacks=[Guard()], verbose_eval=False)
    if model.num_boosted_rounds() != rounds:
        raise RuntimeError('Incomplete auxiliary rounds')
    prediction = predict_aux(model, xquery, classes)
    model.save_model(folder/'model.ubj')
    del model, matrix
    restored = xgb.Booster()
    restored.load_model(folder/'model.ubj')
    restored.set_param({'device': device, 'nthread': 4})
    replay = predict_aux(restored, xquery, classes)
    if not np.allclose(prediction, replay, atol=1e-5, rtol=0):
        raise ValueError('Auxiliary serialized replay differs')
    write_npz(folder/'replay.npz', prediction=prediction, replay=replay)
    write_json(folder/'complete.json', dict(rounds=rounds, device=device, parameters=params,
        fit_rows=len(fit), query_rows=len(held_and_query), history=history,
        seconds=time.perf_counter()-started,
        resolved_config=json.loads(restored.save_config()),
        replay_max_absolute_error=float(abs(prediction-replay).max()),
        artifact_sha256={p.name:fingerprint(p) for p in folder.iterdir()}))
    return observed_features(held_and_query, state, prediction)


def build_auxiliary(fit, query, output, deadline, *, test_only_cpu=False):
    # Select raw predictors before any auxiliary function can inspect the frame.
    fit, query = fit.loc[:, FEATURES].reset_index(drop=True), query.loc[:, FEATURES].reset_index(drop=True)
    pa, pe = np.full((len(fit), 16), np.nan, np.float32), np.full((len(fit), 13), np.nan, np.float32)
    qa, qe = np.zeros((len(query), 16), np.float32), np.zeros((len(query), 13), np.float32)
    folds, unknown, completed = aux_folds(len(fit)), [], 0
    for j, target in enumerate(TARGETS):
        for k, (tr, va) in enumerate(folds):
            rows = pd.concat([fit.iloc[va], query], ignore_index=True)
            actual, expected, missing = fit_aux_task(fit.iloc[tr], rows, target,
                output/f'aux_{j:02d}_{k}', deadline, test_only_cpu=test_only_cpu)
            pa[va, j] = actual[:len(va)]
            qa[:, j] += actual[len(va):]/3
            if j < 13:
                pe[va, j] = expected[:len(va)]
                qe[:, j] += expected[len(va):]/3
            unknown.append(dict(target=target, fold=k, unknown_held_and_query_target_count=missing))
            completed += 1
            write_json(output/'progress.json', dict(auxiliary_tasks_complete=completed, realmlp_fits_complete=0))
            print(f'Auxiliary task {completed}/48 complete: {target}, fold{k}', flush=True)
    return finish_features(pa, pe), finish_features(qa, qe), unknown


def nn_recipe(test_only_cpu=False):
    recipe = dict(base.RECIPE)
    if test_only_cpu:
        recipe.update(n_epochs=1, n_ens=2, batch_size=64, hidden_sizes=[16, 16],
                      plr_hidden_1=4, plr_hidden_2=4, verbosity=0)
    return recipe


def saved_nn_prediction(path, query):
    with Path(path).open('rb') as handle:
        model = pickle.load(handle)
    prediction = base.probability(model.predict_proba(query)[:, 1].astype(np.float64), len(query))
    del model
    gc.collect()
    return prediction


def fit_nn(xfit, fit_y, query, cats, folder, deadline, *, test_only_cpu=False):
    import cloudpickle
    check_budget(deadline)
    folder.mkdir()
    torch, cls, _ = preflight(test_only_cpu)
    device, recipe = 'cpu' if test_only_cpu else 'cuda:0', nn_recipe(test_only_cpu)
    if not test_only_cpu:
        torch.cuda.reset_peak_memory_stats()
    model, start = cls(device=device, **recipe), time.perf_counter()
    check_budget(deadline)
    model.fit(xfit, np.asarray(fit_y), val_idxs=np.array([], dtype=np.int64),
              cat_col_names=cats, time_to_fit_in_seconds=min(600., deadline-time.perf_counter()))
    if not test_only_cpu:
        torch.cuda.synchronize()
    check_budget(deadline)
    if (not np.isclose(model.cv_alg_interface_.model.progress.epoch_float, recipe['n_epochs'], atol=1e-6, rtol=0)
            or list(model.classes_) != [0, 1] or model.cv_alg_interface_.device != device):
        raise RuntimeError('Incomplete RealMLP epochs or polarity/device mismatch')
    resolved = model.get_config()
    if resolved['n_ens'] != recipe['n_ens'] or resolved['ens_av_before_softmax'] is not False:
        raise ValueError('RealMLP internal ensemble differs')
    if any(not torch.isfinite(p).all().item() for p in model.cv_alg_interface_.model.parameters()):
        raise ValueError('Nonfinite RealMLP parameter')
    prediction = base.probability(model.predict_proba(query)[:, 1].astype(np.float64), len(query))
    fit_predict_seconds = time.perf_counter()-start
    allocated = None if test_only_cpu else torch.cuda.max_memory_allocated()
    reserved = None if test_only_cpu else torch.cuda.max_memory_reserved()
    model.to('cpu')
    with (folder/'model.pkl').open('wb') as handle:
        cloudpickle.dump(model, handle, protocol=5)
    del model
    gc.collect()
    if not test_only_cpu:
        torch.cuda.empty_cache()
    replay = saved_nn_prediction(folder/'model.pkl', query)
    if not np.allclose(prediction, replay, atol=1e-5, rtol=0):
        raise ValueError('RealMLP serialized CPU replay differs')
    write_npz(folder/'predictions.npz', prediction=prediction, replay=replay)
    meta = dict(epochs=recipe['n_epochs'], internal_networks=recipe['n_ens'],
        input_columns=list(xfit.columns), fit_rows=len(xfit), query_rows=len(query),
        fit_predict_seconds=fit_predict_seconds, total_seconds=time.perf_counter()-start,
        torch_nn_peak_allocated_bytes=allocated, torch_nn_peak_reserved_bytes=reserved,
        device=device, cpu_replay_rows=len(query),
        replay_max_absolute_error=float(abs(prediction-replay).max()), resolved_config=resolved,
        artifact_sha256={p.name:fingerprint(p) for p in folder.iterdir()})
    write_json(folder/'complete.json', meta)
    return prediction, replay, meta


def validate_plan(plan):
    expected = dict(experiment=EXPERIMENT, source_sha256=source_fingerprint(),
        recipe=RECIPE, dependencies=DEPENDENCIES, auxiliary_targets=list(TARGETS),
        auxiliary_columns=list(AUX_COLUMNS), auxiliary_tasks=48, realmlp_fits=2,
        replay_atol=1e-5, replay_rtol=0)
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError('Frozen75 plan/source differs')


def run(data, output, plan, *, test_only_cpu=False):
    started = time.perf_counter()
    validate_plan(plan)
    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Data/output overlap')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Existing/partial Stage75 output; no implicit resume')
    train, _, _, y, hashes = load_data(data)
    if hashes != plan['input_sha256']:
        raise ValueError('Input hashes differ')
    if test_only_cpu and len(train) > 1000:
        raise ValueError('CPU synthetic fixture limited to1000 rows')
    split = partitions(y)
    split_hashes = {k:ah(v) for k,v in split.items()}
    if split_hashes != plan['split_sha256']:
        raise ValueError('Frozen75 split hashes differ')
    torch, _, versions = preflight(test_only_cpu)
    manifest = dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),
        source_sha256=source_fingerprint(), input_sha256=hashes, split_sha256=split_hashes,
        fit_ids_sha256=ah(train.id.iloc[split['fit']].to_numpy()),
        fit_labels_sha256=ah(y.iloc[split['fit']].to_numpy()),
        query_ids_sha256=ah(train.id.iloc[split['query']].to_numpy()),
        versions=versions, recipe=RECIPE, effective_nn_recipe=nn_recipe(test_only_cpu),
        effective_aux_rounds=3 if test_only_cpu else 200, note=NOTE)
    ensure_manifest(output, manifest)
    memory = DeviceMemorySampler(not test_only_cpu)
    try:
        deadline = started+RECIPE['budget_seconds']
        fold_ids = np.full(len(split['fit']), -1, dtype=np.int8)
        for k, (_, va) in enumerate(aux_folds(len(fold_ids))):
            fold_ids[va] = k
        write_npz(output/'split.npz', **split, auxiliary_fold=fold_ids,
                  fit_ids=train.id.iloc[split['fit']].to_numpy(), query_ids=train.id.iloc[split['query']].to_numpy())
        fit, query = train.iloc[split['fit']], train.iloc[split['query']]
        state = base.fit_preprocessor(fit)
        write_json(output/'preprocessing.json', state)
        xfit, cats = base.transform(fit, state)
        xquery, _ = base.transform(query, state)
        with memory:
            af, aq, unknown = build_auxiliary(fit, query, output, deadline, test_only_cpu=test_only_cpu)
            write_npz(output/'auxiliary_features.npz', fit=af, query=aq)
            c, cr, cm = fit_nn(xfit, y.iloc[split['fit']], xquery, cats,
                              output/'control', deadline, test_only_cpu=test_only_cpu)
            write_json(output/'progress.json', dict(auxiliary_tasks_complete=48, realmlp_fits_complete=1))
            print('RealMLP control1/2 complete', flush=True)
            xf, xq = xfit.copy(), xquery.copy()
            for j, name in enumerate(AUX_COLUMNS):
                xf[name], xq[name] = af[:, j], aq[:, j]
            a, ar, am = fit_nn(xf, y.iloc[split['fit']], xq, cats,
                              output/'augmented', deadline, test_only_cpu=test_only_cpu)
            write_json(output/'progress.json', dict(auxiliary_tasks_complete=48, realmlp_fits_complete=2))
            print('RealMLP augmented2/2 complete', flush=True)
        check_budget(deadline)
        write_json(output/'device_memory.json', memory.report())
        write_npz(output/'predictions.npz', control=c, control_replay=cr, augmented=a, augmented_replay=ar)
        summary = dict(status='complete', fit_rows=len(fit), query_rows=len(query),
            auxiliary_tasks=48, realmlp_fits=2, internal_nn_count=2*nn_recipe(test_only_cpu)['n_ens'],
            unknown_auxiliary_targets=unknown, control=cm, augmented=am,
            gpu_memory=memory.report(), versions=versions,
            pipeline_seconds=time.perf_counter()-started, auc=None, sealed_evaluated=False,
            submission_written=False, candidate_eligibility_decided=False,
            independent_local_replay=False, note=NOTE,
            artifact_sha256={p.relative_to(output).as_posix():fingerprint(p)
                            for p in sorted(output.rglob('*')) if p.is_file()})
        write_json(output/'resource_summary.json', summary)
        return summary
    except Exception as exc:
        write_json(output/'device_memory.json', memory.report())
        write_json(output/'failure.json', dict(status='failed', error_type=type(exc).__name__,
            message=str(exc), pipeline_seconds=time.perf_counter()-started,
            auc=None, submission_written=False, no_implicit_resume=True))
        raise
