"""Fixed transductive soft-label students and one paired leaf-size comparison.

Inspired by MathsOnChain script362548585, Apache-2.0. Independent adaptation:
fit-only distance/profile features, fixed rounds and no H-based selection.
"""
import gc
import hashlib
import importlib.metadata as md
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import realmlp_short_recipe as base
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import CATEGORICAL, fingerprint
from .data import load_data
from .distance_frequency import build_frequency_pair

EXPERIMENT = 'gpu_transductive_soft_label_trees77_v1'
MODULES = (*base.MODULES, 'features.py', 'distance_te_features.py',
           'distance_profiles.py', 'distance_frequency.py', 'soft_label_trees.py')
DEPENDENCIES = {'xgboost': '3.1.3', 'catboost': '1.2.8', 'lightgbm': '4.6.0'}
MODELS = ('teacher_xgb', 'teacher_cat', 'teacher_lgb', 'student_xgb', 'student_cat', 'leaf500')
CANDIDATES = ('student_xgb', 'student_cat', 'equal_students', 'leaf500')
RECIPE = dict(seed=42, threads=4, xgb_rounds=1500, cat_rounds=2000, lgb_rounds=1500,
              depth=6, learning_rate=.05, lgb_leaves=63, control_min_child=100,
              compared_min_child=500, pseudo_weight=.5, pseudo_clip=1e-6,
              teacher_combination='equal_logit_mean', folds=5, blend_weight=.1,
              total_budget_seconds=21600, replay_rows=8192, replay_atol=1e-5, replay_rtol=0)
NOTE = ('Transductive: each teacher sees true fitting rows only; students additionally '
        'fit all competition TEST predictors with soft targets from the equal logit mean '
        'of three same-scope teachers, weight0.5 per test row. No H/sealed dependency '
        'in calibration teachers, transforms, priors or pseudo labels. H predictors '
        'are query-only and never pseudo-training rows. Final fitting may include '
        'sealed labels; sealed is never scored. Fit-only raw21/distance crossfitTE/'
        'three profiles/logfrequency26 features, frozen rounds/no early stopping. '
        'Teacher controls and students share parameters; leaf500 pairs with LGB100. '
        'Ten scopes/six models each; all4fixed59prob90/new10 submissions irrespective '
        'of historicalH/Public after integrity audit. No weight/round/seed selection. '
        'H is reused exploratory evidence, five sharedH members are not independent '
        'OOF. No final-slot change. Fresh models, no public OOF or original data. '
        'XGB/Cat CUDA0, LGB CPU4; no GPU fallback/resume. Bounded first8192 query '
        'serialization replay at1e-5/rtol0. Source recipe is not score reproduction.')


def source_fingerprint():
    h = hashlib.sha256()
    for name in MODULES:
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n', '\n').encode())
    return h.hexdigest()


def validate_plan(plan):
    expected = dict(experiment=EXPERIMENT, source_sha256=source_fingerprint(), recipe=RECIPE,
                    dependencies=DEPENDENCIES, models=list(MODELS), candidates=list(CANDIDATES),
                    maximum_submissions=4, model_fits=60, test_predictors_used_for_fit=True)
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError('Frozen77 plan/source differs')


def check_budget(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError('Stage77 wall-time budget exceeded')


def preflight(test_only_cpu=False):
    versions = {n: md.version(n) for n in DEPENDENCIES}
    if versions != DEPENDENCIES:
        raise ValueError('Pinned tree dependencies differ')
    if not test_only_cpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; no CPU fallback')
        versions.update(torch=torch.__version__, cuda=torch.version.cuda,
                        device=torch.cuda.get_device_name(0))
    versions.update(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    sklearn=md.version('scikit-learn'))
    return versions


def feature_matrices(fit, query, test, labels):
    frames = build_frequency_pair(fit, query, test, labels, 42)['distance_profiles_frequency']
    categorical = [j for j, c in enumerate(frames[0]) if isinstance(frames[0][c].dtype, pd.CategoricalDtype)]
    if len(categorical) != 4 or frames[0].shape[1] != 26:
        raise ValueError('Expected26 features/four categorical')
    state = dict(columns=list(frames[0]), categorical_indices=categorical,
                 categorical_vocabularies={c: frames[0][c].cat.categories.tolist()
                                          for c in frames[0] if isinstance(frames[0][c].dtype, pd.CategoricalDtype)},
                 transform_scope='true fitting rows only; no test/H/sealed fit dependency in calibration')
    matrices = []
    for frame in frames:
        value = np.empty(frame.shape, np.float32)
        for j, col in enumerate(frame):
            value[:, j] = frame[col].cat.codes.to_numpy() if j in categorical else frame[col].to_numpy(np.float32)
        if np.isinf(value).any():
            raise ValueError('Infinite tree feature')
        matrices.append(value)
    return (*matrices, state)


def pseudo_targets(predictions):
    if len(predictions) != 3:
        raise ValueError('Three teacher families required')
    a = np.stack([base.probability(p, len(predictions[0])) for p in predictions])
    a = np.clip(a, RECIPE['pseudo_clip'], 1-RECIPE['pseudo_clip'])
    logit = np.mean(np.log(a)-np.log1p(-a), axis=0, dtype=np.float64)
    return base.probability(1/(1+np.exp(-logit)), a.shape[1])


def xgb_matrix(x, categorical, labels=None, weights=None):
    import xgboost as xgb
    a = x.copy()
    for j in categorical:
        a[a[:, j] < 0, j] = np.nan
    return xgb.DMatrix(a, label=labels, weight=weights,
                       feature_types=['c' if j in categorical else 'q' for j in range(a.shape[1])],
                       enable_categorical=True, nthread=4)


def cat_pool(x, categorical, labels=None, weights=None):
    import catboost as cb
    a = np.empty(x.shape, object)
    for j in range(x.shape[1]):
        a[:, j] = x[:, j].astype(np.int32).astype(str) if j in categorical else x[:, j]
    return cb.Pool(a, label=labels, weight=weights, cat_features=categorical)


def predict(model, family, x, categorical):
    if family == 'xgb':
        return model.predict(xgb_matrix(x, categorical)).astype(np.float64)
    if family == 'cat':
        return model.predict(cat_pool(x, categorical), prediction_type='Probability')[:, 1].astype(np.float64)
    return model.predict(x, num_threads=4).astype(np.float64)


def fit_model(name, xf, labels, query, categorical, folder, deadline, *, weights=None, test_only_cpu=False):
    import xgboost as xgb
    import catboost as cb
    import lightgbm as lgb
    check_budget(deadline)
    started = time.perf_counter()
    folder.mkdir()
    family = 'lgb' if name == 'leaf500' else name.split('_')[1]
    rounds = 3 if test_only_cpu else RECIPE[f'{family}_rounds']
    device = 'cpu' if test_only_cpu else 'cuda:0'
    if family == 'xgb':
        params = dict(objective='binary:logistic', eval_metric='logloss', tree_method='hist',
                      device=device, max_depth=2 if test_only_cpu else 6, eta=.05,
                      min_child_weight=20, reg_lambda=5., max_bin=256, seed=42, nthread=4)
        class Guard(xgb.callback.TrainingCallback):
            def before_training(self, model):
                if json.loads(model.save_config())['learner']['generic_param']['device'] != device:
                    raise RuntimeError('XGB device fallback')
                return model
            def after_iteration(self, model, epoch, evals_log):
                check_budget(deadline)
                return False
        model = xgb.train(params, xgb_matrix(xf, categorical, labels, weights),
                          num_boost_round=rounds, callbacks=[Guard()])
        if model.num_boosted_rounds() != rounds:
            raise ValueError('Incomplete XGB rounds')
        model_file = folder/'model.ubj'
        prediction = predict(model, family, query, categorical)
        model.save_model(model_file)
        restored = xgb.Booster()
        restored.load_model(model_file)
        restored.set_param({'device': 'cpu', 'nthread': 4})
    elif family == 'cat':
        params = dict(iterations=rounds, loss_function='CrossEntropy', task_type='CPU' if test_only_cpu else 'GPU',
                      depth=2 if test_only_cpu else 6, learning_rate=.05, l2_leaf_reg=5.,
                      random_seed=42, thread_count=4, bootstrap_type='No', boosting_type='Plain',
                      random_strength=1., border_count=254, one_hot_max_size=2, max_ctr_complexity=1,
                      counter_calc_method='SkipTest', allow_writing_files=False)
        if not test_only_cpu:
            params['devices'] = '0'
        model = cb.CatBoost(params)
        model.fit(cat_pool(xf, categorical, labels, weights), verbose=False)
        if model.tree_count_ != rounds:
            raise ValueError('Incomplete Cat rounds')
        prediction = predict(model, family, query, categorical)
        model_file = folder/'model.cbm'
        model.save_model(str(model_file))
        restored = cb.CatBoost()
        restored.load_model(str(model_file))
    else:
        child = 500 if name == 'leaf500' else 100
        params = dict(objective='binary', metric='binary_logloss', learning_rate=.05, num_leaves=7 if test_only_cpu else 63,
                      min_child_samples=2 if test_only_cpu else child, reg_lambda=1., verbosity=-1,
                      num_threads=4, seed=42, deterministic=True, force_col_wise=True,
                      feature_pre_filter=False)
        def guard(env): check_budget(deadline)
        model = lgb.train(params, lgb.Dataset(xf, label=labels, weight=weights,
                                            categorical_feature=categorical),
                          num_boost_round=rounds, callbacks=[guard])
        if model.current_iteration() != rounds:
            raise ValueError('Incomplete LGB rounds')
        prediction = predict(model, family, query, categorical)
        model_file = folder/'model.txt'
        model.save_model(str(model_file))
        restored = lgb.Booster(model_file=str(model_file))
    check_budget(deadline)
    prediction = base.probability(prediction, len(query))
    replay = base.probability(predict(restored, family, query[:8192], categorical), min(8192, len(query)))
    if not np.allclose(prediction[:len(replay)], replay, atol=1e-5, rtol=0):
        raise ValueError('Tree serialized CPU replay failed')
    write_npz(folder/'predictions.npz', prediction=prediction, replay=replay)
    write_json(folder/'complete.json', dict(name=name, family=family, params=params, rounds=rounds,
        fit_rows=len(xf), query_rows=len(query), labels_sha256=base.array_hash(labels),
        weights_sha256=None if weights is None else base.array_hash(weights),
        replay_rows=len(replay), replay_max_absolute_error=float(np.max(abs(prediction[:len(replay)]-replay))),
        seconds=time.perf_counter()-started, artifact_sha256={p.name: fingerprint(p) for p in folder.iterdir()}))
    del model, restored
    gc.collect()
    return prediction


def run(data, baseline_path, output, plan, *, test_only_cpu=False, fixture_baseline=None, fixture_tasks=None):
    started = time.perf_counter()
    validate_plan(plan)
    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Data/output overlap')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Existing/partial77 output; no resume')
    train, test, sample, y, hashes = load_data(data)
    if hashes != plan['input_sha256']:
        raise ValueError('Input hashes differ')
    if (test_only_cpu and len(train) > 1000) or (not test_only_cpu and (fixture_baseline is not None or fixture_tasks is not None)):
        raise ValueError('CPU fixture boundary exceeded')
    arrays = base.layout(y)
    if plan['split_sha256'] != {k: base.array_hash(v) for k, v in arrays.items()}:
        raise ValueError('Split hashes differ')
    h = arrays['historical_h']
    bh, bt = base.baseline(baseline_path, sample, h) if fixture_baseline is None else fixture_baseline
    base.probability(bh, len(h)); base.probability(bt, len(test))
    versions = preflight(test_only_cpu)
    tasks = [f'{mode}_{i}' for mode in ('calibration', 'final') for i in range(5)] if fixture_tasks is None else list(fixture_tasks)
    ensure_manifest(output, dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),
        plan=plan, versions=versions, tasks=tasks, note=NOTE,
        baseline_h_sha256=base.array_hash(bh), baseline_test_sha256=base.array_hash(bt)))
    write_npz(output/'split.npz', **arrays)
    deadline = started+RECIPE['total_budget_seconds']
    predictions = {m: {} for m in MODELS}
    try:
        for name in tasks:
            indices = arrays[name]
            fit = train.iloc[indices]
            query = train.iloc[h] if name.startswith('calibration') else test
            labels = y.iloc[indices].to_numpy(np.float64)
            xf, xq, xt, state = feature_matrices(fit, query, test, labels)
            folder = output/name
            folder.mkdir()
            write_json(folder/'preprocessing.json', state)
            write_npz(folder/'features.npz', fit=xf, query=xq, test=xt)
            write_npz(folder/'rows.npz', fit_indices=indices, fit_ids=fit.id.to_numpy(),
                      query_ids=query.id.to_numpy(), test_ids=test.id.to_numpy(), fit_y=labels)
            # First query segment is always competition test for teacher distillation.
            both = np.concatenate([xt, xq])
            teachers = []
            for model in MODELS[:3]:
                p = fit_model(model, xf, labels, both, state['categorical_indices'], folder/model,
                              deadline, test_only_cpu=test_only_cpu)
                teachers.append(p[:len(test)])
                predictions[model][name] = p[len(test):]
                print(f'{name}: {model} complete; no AUC inspected', flush=True)
            pseudo = pseudo_targets(teachers)
            write_npz(folder/'pseudo_labels.npz', soft_targets=pseudo, teacher_test=np.stack(teachers),
                      test_ids=test.id.to_numpy())
            xs = np.concatenate([xf, xt])
            ys = np.concatenate([labels, pseudo])
            weights = np.concatenate([np.ones(len(xf)), np.full(len(xt), .5)])
            for model in MODELS[3:]:
                student = model.startswith('student')
                predictions[model][name] = fit_model(model, xs if student else xf, ys if student else labels,
                    xq, state['categorical_indices'], folder/model, deadline,
                    weights=weights if student else None, test_only_cpu=test_only_cpu)
                print(f'{name}: {model} complete; no AUC inspected', flush=True)
            del xf, xq, xt, xs, ys, both, teachers
            gc.collect()
            write_json(output/'progress.json', dict(completed_scopes=list(predictions['leaf500']),
                                                   model_fits=6*len(predictions['leaf500'])))
        check_budget(deadline)
        modes = {mode: [n for n in tasks if n.startswith(mode)] for mode in ('calibration', 'final')}
        if any(not names for names in modes.values()):
            raise ValueError('Both calibration and final modes required')
        saved = dict(baseline_h=bh, baseline_test=bt, selection_indices=h, test_ids=sample.id.to_numpy())
        means = {}
        for model in MODELS:
            means[model] = {}
            for mode, names in modes.items():
                members = np.stack([predictions[model][n] for n in names])
                saved[f'{model}_{mode}_members'] = members
                means[model][mode] = members.mean(0, dtype=np.float64)
                saved[f'{model}_{mode}'] = means[model][mode]
        means['equal_students'] = {mode: (means['student_xgb'][mode]+means['student_cat'][mode])/2 for mode in modes}
        scores, submissions = {}, {}
        for model in (*MODELS, 'equal_students'):
            scores[model] = dict(single=float(roc_auc_score(y.iloc[h], means[model]['calibration'])),
                fixed10pct=float(roc_auc_score(y.iloc[h], .9*np.asarray(bh)+.1*means[model]['calibration'])))
        for candidate in CANDIDATES:
            hp = .9*np.asarray(bh)+.1*means[candidate]['calibration']
            tp = base.probability(.9*np.asarray(bt)+.1*means[candidate]['final'], len(test))
            saved[f'{candidate}_blend_h'], saved[f'{candidate}_blend_test'] = hp, tp
            path = output/f'submission_{candidate}.csv'
            sample.assign(satisfaction=tp).to_csv(path, index=False, lineterminator='\n')
            submissions[candidate] = dict(file=path.name, sha256=fingerprint(path), rows=len(test))
        write_npz(output/'predictions.npz', **saved)
        summary = dict(status='complete', model_fits=6*len(tasks), test_predictors_used_for_fit=True,
            baseline59_h_auc=float(roc_auc_score(y.iloc[h], bh)), historical_h_auc=scores,
            paired_h_delta={student: scores[student]['single']-scores[teacher]['single'] for student, teacher in
                            [('student_xgb','teacher_xgb'),('student_cat','teacher_cat'),('leaf500','teacher_lgb')]},
            submissions=submissions, independent_validation=False, sealed_evaluated=False,
            final_pair_changed=False, pipeline_seconds=time.perf_counter()-started, note=NOTE,
            artifact_sha256={p.relative_to(output).as_posix(): fingerprint(p) for p in sorted(output.rglob('*')) if p.is_file()})
        write_json(output/'summary.json', summary)
        return summary
    except Exception as exc:
        write_json(output/'failure.json', dict(status='failed', error_type=type(exc).__name__, message=str(exc),
            pipeline_seconds=time.perf_counter()-started, no_implicit_resume=True))
        raise
