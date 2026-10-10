"""Nested base cross-fitting and inner selection of a regularized logit LR stack."""
import gc
import hashlib
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import catboost as cb
import numpy as np
import threadpoolctl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, train_test_split

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .capacity_comparison import capacity_parameters, fit_inner, fit_outer
from .catboost_comparison import cat_parameters, cat_pool, cat_predict
from .cat_cross_comparison import MODELS, frames, read, source_fingerprint as base_source
from .cat_cross_features import VIEWS
from .data import load_data
from .diversity import WEIGHTS, choose_weight
from .logit_stack import CS, StackProtocol, fit_stack, stack_predict, stack_state
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .split import make_splits

EXPERIMENT = 'nested_logit_lr_stack_v1'
COLUMNS = ('coarse_blend', 'logit_lr', 'selected')
NOTE = ('A paired new procedure: CPU LGB63 seeds42/2026/3407 equally averaged plus '
        'numeric/cross Cat views, shared by coarse blending and standardized logit L2 LR. '
        'Each meta held row is excluded from base fitting, preprocessing, TE priors and '
        'local round tuning. Inner meta OOF excludes inner validation entirely. Full-base '
        'rounds are the integer median of inner-meta local tuning rounds; C, coarse weights '
        'and procedure adoption use inner validation only, locked before outer work. '
        'Outer meta OOF uses its own fit-local tuning, never the global round lock. '
        'GPU Cat uses border128/Borders CTR only; CPU Cat uses border254/SkipTest. '
        'These are separate run identities without fallback. GPU arithmetic is not '
        'deterministic. This is not a direct replay of stage42 CPU scores or stage40 '
        'deployment. Historical development remains exploratory. No public OOF, sealed '
        'scoring, external rows, final test prediction or submission; pilot only checks '
        'device support, convergence and runtime, never candidate elimination.')


def source_fingerprint():
    h = hashlib.sha256(base_source().encode())
    for name in ('logit_stack', 'stack_comparison'):
        h.update(Path(__file__).with_name(name+'.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def stack_cat_parameters(config, device, rounds=None):
    if device not in ('CPU', 'GPU'):
        raise ValueError('Explicit CPU or GPU Cat device required')
    p = cat_parameters(config, rounds)
    if device == 'GPU':
        p.update(task_type='GPU', devices='0', border_count=128, simple_ctr=['Borders'])
        # CPU-only knobs; supervised Borders CTRs avoid validation frequency counters.
        del p['random_strength'], p['counter_calc_method']
    return p


def fit_cat(xfit, yfit, config, device, xvalid=None, yvalid=None, rounds=None):
    if rounds is not None and (type(rounds) is not int or not 1 <= rounds <= config.max_rounds
                              or xvalid is not None or yvalid is not None):
        raise ValueError('Fixed base fit must not receive validation labels')
    model = cb.CatBoostClassifier(**stack_cat_parameters(config, device, rounds))
    if rounds is None:
        if xvalid is None or yvalid is None:
            raise ValueError('Local tuning labels required')
        model.fit(cat_pool(xfit, yfit), eval_set=cat_pool(xvalid, yvalid),
                  early_stopping_rounds=config.early_stopping, use_best_model=True,
                  verbose=config.log_period or False)
    else:
        model.fit(cat_pool(xfit, yfit), use_best_model=False, verbose=False)
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('Unexpected Cat class polarity')
    return model


def compute_preflight(config, device):
    """Tiny synthetic GPU smoke, before any competition fitting; never fall back."""
    stack_cat_parameters(config, device)
    if device == 'CPU':
        return dict(cat_device='CPU', lgb_device='CPU', meta_device='CPU')
    from catboost.utils import get_gpu_device_count
    count = get_gpu_device_count()
    if count < 1:
        raise RuntimeError('Cat GPU unavailable. Enable Kaggle GPU; no CPU fallback.')
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version',
                              '--format=csv,noheader'], capture_output=True, text=True,
                             check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError('Cannot record GPU hardware/driver identity') from e
    # Test both 4- and 43-category schemas with the actual frozen GPU parameters.
    for categories in (4, 43):
        x = np.empty((64, categories+1), dtype=object)
        x[:, 0] = np.arange(64, dtype=float)
        for j in range(1, categories+1):
            x[:, j] = (np.arange(64) % (j+2)).astype(str)
        p = stack_cat_parameters(config, device, 2)
        model = cb.CatBoostClassifier(**p)
        model.fit(cb.Pool(x, label=np.arange(64) % 2, cat_features=list(range(1, categories+1))), verbose=False)
        pred = model.predict_proba(cb.Pool(x, cat_features=list(range(1, categories+1))))[:, 1]
        if not np.isfinite(pred).all():
            raise RuntimeError('GPU schema smoke failed')
    return dict(cat_device='GPU', devices='0', gpu_count=count, gpu_hardware_driver=gpu,
                gpu_schema_smoke=True, lgb_device='CPU', meta_device='CPU', deterministic_gpu=False)


def meta_splits(indices, fold, scope, stack):
    splitter = KFold(stack.meta_folds, shuffle=True, random_state=stack.meta_seed+fold+scope*1000)
    return [(indices[a], indices[b]) for a, b in splitter.split(indices)]


def node(stem, family, key, seed, fit, valid, te_seed, tuning=False, deps=()):
    return dict(stem=stem, family=family, candidate=key, seed=seed, fit=fit, valid=valid,
                te_seed=te_seed, tuning=tuning, deps=tuple(deps))


def crossfit_plan(indices, y, fold, scope, protocol, stack, lock_stem=None):
    nodes, held = [], meta_splits(indices, fold, scope, stack)
    prefix = f'meta{scope}_{fold}'
    for k, (learn, valid) in enumerate(held):
        fit, tune = train_test_split(learn, test_size=protocol.inner_valid_fraction,
                                    random_state=stack.meta_seed+fold*100+scope*10+k,
                                    stratify=y.iloc[learn])
        fit, tune = np.sort(fit), np.sort(tune)
        for family, key, seed in MODELS:
            te_seed = seed+fold+scope*1000+k*997
            stem = f'{prefix}_{k}_{family}_{key}'
            nodes.append(node(stem+'_tune', family, key, seed, fit, tune, te_seed, True,
                              () if lock_stem is None else (lock_stem,)))
            nodes.append(node(stem, family, key, seed, learn, valid, te_seed,
                              deps=(stem+'_tune',)))
    return nodes, held


def median_rounds(nodes, state, family, key):
    stems = [n['stem'] for n in nodes if n['tuning'] and n['family'] == family and n['candidate'] == key]
    if any(state[s] is None for s in stems):
        return None
    return int(np.median([state[s][1]['rounds'] for s in stems]))


def expected_identity(output, n, state, rounds):
    return dict(manifest_sha256=fingerprint(output/'manifest.json'), family=n['family'],
        candidate=n['candidate'], model_seed=n['seed'], te_seed=n['te_seed'],
        tuning=n['tuning'], fixed_rounds=rounds,
        dependencies={s:fingerprint(output/(s+'.json')) for s in n['deps'] if state.get(s) is not None})


def validate_pred(pred, rows, columns=None):
    expected = (rows,) if columns is None else (rows, columns)
    if pred.shape != expected or pred.dtype != np.float64 or not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
        raise ValueError('Invalid cached probability shape/dtype/value')


def checked_cache(output, stem, expected, fit, valid, columns=None):
    meta, binary = output/(stem+'.json'), output/(stem+'.npz')
    if not meta.exists() and not binary.exists():
        return None
    if not meta.is_file() or not binary.is_file():
        raise ValueError(f'{stem}: incomplete cache; no implicit refit')
    saved = read(meta)
    if any(saved.get(k) != v for k, v in expected.items()) or saved.get('prediction_sha256') != fingerprint(binary):
        raise ValueError(f'{stem}: cache identity differs')
    if not isinstance(saved.get('seconds'), (int, float)) or not np.isfinite(saved['seconds']) or saved['seconds'] < 0:
        raise ValueError(f'{stem}: invalid elapsed time')
    with np.load(binary, allow_pickle=False) as a:
        if not np.array_equal(a['fit_indices'], fit) or not np.array_equal(a['valid_indices'], valid):
            raise ValueError(f'{stem}: partition differs')
        pred = a['pred'].copy()
    validate_pred(pred, len(valid), columns)
    return pred, saved


def save_cache(output, stem, pred, meta, fit, valid):
    validate_pred(pred, len(valid), None if pred.ndim == 1 else len(COLUMNS))
    binary = output/(stem+'.npz')
    write_npz(binary, pred=pred, fit_indices=fit, valid_indices=valid)
    meta = dict(meta, prediction_sha256=fingerprint(binary))
    write_json(output/(stem+'.json'), meta)
    return pred, meta


def execute_node(output, n, state, rounds, train, test, y, config, device, dry):
    stem = n['stem']
    present = (output/(stem+'.json')).exists() or (output/(stem+'.npz')).exists()
    missing = any(state.get(s) is None for s in n['deps']) or (not n['tuning'] and rounds is None)
    if missing:
        if present:
            raise ValueError(f'{stem}: missing dependency/lock; no implicit refit')
        return None
    identity = expected_identity(output, n, state, rounds)
    cached = checked_cache(output, stem, identity, n['fit'], n['valid'])
    if cached is not None:
        if n['tuning']:
            m = cached[1]
            if (type(m.get('rounds')) is not int or type(m.get('evaluated_rounds')) is not int
                    or not 1 <= m['rounds'] <= m['evaluated_rounds'] < config.max_rounds
                    or m.get('auc') != float(roc_auc_score(y.iloc[n['valid']], cached[0]))):
                raise ValueError(f'{stem}: invalid local tuning rounds/AUC')
        return cached
    if dry:
        return None
    started = time.perf_counter()
    print(f'{stem}: {device if n["family"] == "cat" else "CPU"}; '
          f'{"local round tuning" if n["tuning"] else "fixed rounds="+str(rounds)}', flush=True)
    xf, xv = frames(n['family'], n['candidate'], train, test, y, n['fit'], n['valid'], n['te_seed'])
    cfg = replace(config, seed=n['seed'])
    if n['family'] == 'cat':
        model = fit_cat(xf, y.iloc[n['fit']], cfg, device,
                        xv if n['tuning'] else None, y.iloc[n['valid']] if n['tuning'] else None, rounds)
        pred = np.asarray(cat_predict(model, xv), dtype=np.float64)
        if n['tuning']:
            selected, evaluated = int(model.get_best_iteration())+1, len(model.get_evals_result()['validation']['AUC'])
    else:
        model = (fit_inner(xf, y.iloc[n['fit']], xv, y.iloc[n['valid']], cfg, 'leaves63') if n['tuning'] else
                 fit_outer(xf, y.iloc[n['fit']], cfg, rounds, 'leaves63'))
        pred = np.asarray(model.predict_proba(xv)[:, 1], dtype=np.float64)
        if n['tuning']:
            selected, evaluated = int(model.best_iteration_), len(model.evals_result_['validation']['auc'])
    meta = dict(identity, seconds=time.perf_counter()-started)
    if n['tuning']:
        if not 1 <= selected <= evaluated < config.max_rounds:
            raise ValueError('Local model hit round cap; no subsequent fitting')
        meta.update(rounds=selected, evaluated_rounds=evaluated, auc=float(roc_auc_score(y.iloc[n['valid']], pred)))
    del model, xf, xv
    gc.collect()
    print(f'{stem}: complete {meta["seconds"]:.1f}s', flush=True)
    return save_cache(output, stem, pred, meta, n['fit'], n['valid'])


def base_matrix(items):
    return np.column_stack((np.column_stack(items[:3]).mean(axis=1), *items[3:]))


def meta_matrix(indices, held, prefix, state):
    stems = [f'{prefix}_{k}_{f}_{v}' for k in range(len(held)) for f, v, _ in MODELS]
    if any(state[s] is None for s in stems):
        return None
    result = np.full((len(indices), 3), np.nan)
    for k, (_, valid) in enumerate(held):
        rows = np.searchsorted(indices, valid)
        result[rows] = base_matrix([state[f'{prefix}_{k}_{f}_{v}'][0] for f, v, _ in MODELS])
    validate_pred(result, len(indices), 3)
    return result


def query_matrix(prefix, state):
    stems = [f'{prefix}_{f}_{v}' for f, v, _ in MODELS]
    return None if any(state[s] is None for s in stems) else base_matrix([state[s][0] for s in stems])


def derive_lock(meta, meta_y, query, query_y, rounds, protocol):
    weights, scores = {}, {}
    for i, v in enumerate(VIEWS, 1):
        weights[v], scores[v] = choose_weight(query_y, query[:, 0], query[:, i], protocol.min_inner_gain)
    ref, cross = VIEWS
    view = cross if scores[cross][str(weights[cross])]-scores[ref][str(weights[ref])] > protocol.min_inner_gain else ref
    coarse_auc = scores[view][str(weights[view])]
    lr_scores, states = {}, {}
    for C in CS:
        model = fit_stack(meta, meta_y, C)
        lr_scores[str(C)] = float(roc_auc_score(query_y, stack_predict(model, query)))
        states[str(C)] = stack_state(model)
    C = max(CS, key=lambda c: lr_scores[str(c)])
    return dict(rounds=rounds, coarse_view=view, cat_weights=weights, coarse_inner_auc=scores,
                C=C, lr_inner_auc=lr_scores, inner_lr_state=states[str(C)],
                selected='logit_lr' if lr_scores[str(C)]-coarse_auc > protocol.min_inner_gain else 'coarse_blend',
                outer_labels_used=False, sealed_labels_used=False, leaderboard_used=False)


def fold_walk(output, fold, split, train, test, y, config, protocol, stack, device, dry):
    outer_fit, outer_valid = split
    inner_fit, inner_valid = inner_split(outer_fit, y, fold, protocol)
    state = {}
    inner_nodes, inner_held = crossfit_plan(inner_fit, y, fold, 0, protocol, stack)
    for n in inner_nodes:
        rounds = None if n['tuning'] or state[n['deps'][0]] is None else state[n['deps'][0]][1]['rounds']
        state[n['stem']] = execute_node(output, n, state, rounds, train, test, y, config, device, dry)
    rounds = {f'{f}_{v}':median_rounds(inner_nodes, state, f, v) for f, v, _ in MODELS}
    for f, v, s in MODELS:
        deps = tuple(n['stem'] for n in inner_nodes if n['tuning'] and n['family'] == f and n['candidate'] == v)
        n = node(f'inner_{fold}_{f}_{v}', f, v, s, inner_fit, inner_valid, s+fold, deps=deps)
        state[n['stem']] = execute_node(output, n, state, rounds[f'{f}_{v}'], train, test, y, config, device, dry)
    meta = meta_matrix(inner_fit, inner_held, f'meta0_{fold}', state)
    query = query_matrix(f'inner_{fold}', state)
    lock_stem = f'lock_{fold}'
    lock_path, lock = output/(lock_stem+'.json'), None
    if meta is not None and query is not None:
        lock = dict(derive_lock(meta, y.iloc[inner_fit], query, y.iloc[inner_valid], rounds, protocol),
                    manifest_sha256=fingerprint(output/'manifest.json'),
                    dependencies={s:fingerprint(output/(s+'.json')) for s in state}, fold=fold)
        if lock_path.exists():
            if read(lock_path) != lock:
                raise ValueError(f'{lock_stem}: differs from replayed inner rule')
        elif not dry:
            write_json(lock_path, lock)
            print(f'Fold {fold}: locked C={lock["C"]}, coarse={lock["coarse_view"]}, selected={lock["selected"]}', flush=True)
        else:
            lock = None
    elif lock_path.exists():
        raise ValueError(f'{lock_stem}: inner cache missing; no refitting')
    state[lock_stem] = lock
    outer_nodes, outer_held = crossfit_plan(outer_fit, y, fold, 1, protocol, stack, lock_stem)
    for n in outer_nodes:
        local_rounds = None if n['tuning'] or state[n['deps'][0]] is None else state[n['deps'][0]][1]['rounds']
        state[n['stem']] = execute_node(output, n, state, local_rounds, train, test, y, config, device, dry)
    for f, v, s in MODELS:
        n = node(f'outer_{fold}_{f}_{v}', f, v, s, outer_fit, outer_valid, s+fold, deps=(lock_stem,))
        state[n['stem']] = execute_node(output, n, state, rounds[f'{f}_{v}'], train, test, y, config, device, dry)
    stem = f'fold_{fold}'
    present = (output/(stem+'.json')).exists() or (output/(stem+'.npz')).exists()
    if any(v is None for v in state.values()):
        if present:
            raise ValueError(f'{stem}: missing completed dependencies; no refitting')
        return None
    outer_meta = meta_matrix(outer_fit, outer_held, f'meta1_{fold}', state)
    query = query_matrix(f'outer_{fold}', state)
    meta_started = time.perf_counter()
    model = fit_stack(outer_meta, y.iloc[outer_fit], lock['C'])
    cat_i = 1+VIEWS.index(lock['coarse_view'])
    w = lock['cat_weights'][lock['coarse_view']]
    coarse = (1-w)*query[:, 0]+w*query[:, cat_i]
    lr = stack_predict(model, query)
    pred = np.column_stack((coarse, lr, lr if lock['selected'] == 'logit_lr' else coarse))
    identity = dict(manifest_sha256=fingerprint(output/'manifest.json'),
                    dependencies={s:fingerprint(output/(s+'.json')) for s in state},
                    lr_state=stack_state(model), columns=list(COLUMNS))
    cached = checked_cache(output, stem, identity, outer_fit, outer_valid, 3)
    if cached is not None:
        if not np.allclose(pred, cached[0], rtol=0, atol=1e-12):
            raise ValueError(f'{stem}: predictions differ from deterministic stack replay')
        return cached
    if dry:
        return None
    return save_cache(output, stem, pred, dict(identity, seconds=time.perf_counter()-meta_started), outer_fit, outer_valid)


def fold_metric(output, f, valid, pred, y):
    lock = read(output/f'lock_{f}.json')
    auc = {k:float(roc_auc_score(y.iloc[valid], pred[:, i])) for i, k in enumerate(COLUMNS)}
    return dict(fold=f, auc=auc, stack_delta=auc['logit_lr']-auc['coarse_blend'],
                selected_delta=auc['selected']-auc['coarse_blend'], C=lock['C'],
                selected=lock['selected'], coarse_view=lock['coarse_view'], cat_weights=lock['cat_weights'])


def run_stack_comparison(data, output, config=None, protocol=None, stack=None, cat_device='GPU', folds=None, expected_hashes=None, resume_run=None):
    config, protocol, stack = config or BaselineConfig(), protocol or SelectionProtocol(), stack or StackProtocol()
    if config.seed != 42:
        raise ValueError('Frozen reference seed42 required')
    chosen = list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen)) != len(chosen) or any(type(f) is not int or not 0 <= f < config.n_splits for f in chosen):
        raise ValueError('Select distinct valid outer folds')
    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Output must be separate from competition Input')
    started = time.perf_counter()
    train, test, _, y, hashes = load_data(data)
    if expected_hashes is not None and expected_hashes != hashes:
        raise ValueError('Competition data differs; no fitting')
    ids = train.id.to_numpy()
    dev, sealed = sealed_split(y, protocol)
    train, y = train.iloc[dev].reset_index(drop=True), y.iloc[dev].reset_index(drop=True)
    splits, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    compute = compute_preflight(config, cat_device)
    manifest = dict(schema_version=1, experiment=EXPERIMENT, input_sha256=hashes,
        source_sha256=source_fingerprint(), config=config.to_dict(), stack=stack.to_dict(), compute=compute,
        versions=dict(runtime_versions(), catboost=cb.__version__, threadpoolctl=threadpoolctl.__version__),
        protocol={k:v for k,v in protocol.to_dict().items() if k not in ('candidates', 'tie_break')},
        split_sha256=hashlib.sha256(ids.tobytes()+dev.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest(),
        lgb_parameters={str(s):capacity_parameters(replace(config, seed=s), 'leaves63') for _, _, s in MODELS[:3]},
        cat_parameters=stack_cat_parameters(config, cat_device), cat_views=list(VIEWS), cat_weight_grid=list(WEIGHTS),
        round_rule='fit-local tuning for every meta fold; integer median inner-meta rounds for full base fits',
        adoption_rule='inner LR minus optimized coarse > min_inner_gain; otherwise coarse',
        source42_reused=False, outer_early_stopping=False, sealed_evaluated=False, submission_written=False, note=NOTE)
    if resume_run is not None:
        prior = Path(resume_run).resolve()
        if prior == output or prior in output.parents or output in prior.parents:
            raise ValueError('Resume source and destination must be separate')
        if read(prior/'manifest.json') != manifest:
            raise ValueError('Resume manifest differs; no fitting or copying')
        if output.exists() and any(output.iterdir()):
            raise ValueError('Resume destination must be empty; use existing RUN without RESUME_RUN')
        files = list(prior.iterdir())
        if any(not p.is_file() or p.is_symlink() or p.suffix not in ('.json', '.npz') for p in files):
            raise ValueError('Unexpected files in saved stage43 folder')
        output.mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.copyfile(p, output/p.name)
    ensure_manifest(output, manifest)
    allowed = {'manifest.json', 'split.npz', 'predictions.npz', 'summary.json'}
    for f, (outer_fit, _) in enumerate(splits):
        inner_fit, _ = inner_split(outer_fit, y, f, protocol)
        for scope, indices in ((0, inner_fit), (1, outer_fit)):
            nodes, _ = crossfit_plan(indices, y, f, scope, protocol, stack)
            allowed.update(n['stem']+suffix for n in nodes for suffix in ('.json', '.npz'))
        for scope in ('inner', 'outer'):
            allowed.update(f'{scope}_{f}_{family}_{view}{suffix}' for family, view, _ in MODELS for suffix in ('.json', '.npz'))
        allowed.add(f'lock_{f}.json')
        allowed.update(f'fold_{f}{suffix}' for suffix in ('.json', '.npz'))
    if any(p.name not in allowed or not p.is_file() or p.is_symlink() for p in output.iterdir()):
        raise ValueError('Unexpected or interrupted files in run; no implicit refit')
    split_path = output/'split.npz'
    split_arrays = dict(ids=ids, development=dev, sealed=sealed, development_fold_id=fold_id)
    if split_path.exists():
        with np.load(split_path, allow_pickle=False) as a:
            if set(a.files) != set(split_arrays) or any(not np.array_equal(a[k], v) for k, v in split_arrays.items()):
                raise ValueError('Saved split differs')
    else:
        if any(p.name != 'manifest.json' for p in output.iterdir()):
            raise ValueError('Split missing from existing run; no implicit refit')
        write_npz(split_path, **split_arrays)
    # Audit ALL later folds before any new base training for a missing earlier fold.
    cached = [fold_walk(output, f, s, train, test, y, config, protocol, stack, cat_device, True) for f, s in enumerate(splits)]
    if (output/'summary.json').exists():
        old = read(output/'summary.json')
        records = old.get('folds', [])
        numbered = [m.get('fold') for m in records]
        if (old.get('manifest_sha256') != fingerprint(output/'manifest.json') or not records
                or old.get('completed_folds') != len(records) or old.get('n_splits') != config.n_splits
                or len(set(numbered)) != len(records)
                or any(type(f) is not int or not 0 <= f < config.n_splits or cached[f] is None for f in numbered)):
            raise ValueError('Completed summary dependencies missing; no implicit refit')
        if any(m != fold_metric(output, m['fold'], splits[m['fold']][1], cached[m['fold']][0], y) for m in records):
            raise ValueError('Summary metrics differ from audited fold predictions')
    print(f'Planned {10+20*stack.meta_folds} base fits per new outer fold; Cat={cat_device}, LGB/LR=CPU.', flush=True)
    for f in chosen:
        if cached[f] is None:
            cached[f] = fold_walk(output, f, splits[f], train, test, y, config, protocol, stack, cat_device, False)
        else:
            print(f'Fold {f}: reuse audited stack predictions.', flush=True)
    oof, metrics = np.full((len(y), 3), np.nan), []
    for f, item in enumerate(cached):
        if item is None:
            continue
        valid = splits[f][1]
        oof[valid] = item[0]
        m = fold_metric(output, f, valid, item[0], y)
        metrics.append(m)
        print(f'Fold {f}: stack delta={m["stack_delta"]:+.9f}, selected delta={m["selected_delta"]:+.9f}', flush=True)
    measured = np.isfinite(oof).all(axis=1)
    complete = bool(measured.all())
    scores = {k:float(roc_auc_score(y[measured], oof[measured, i])) for i, k in enumerate(COLUMNS)}
    model_seconds = sum(read(p)['seconds'] for p in output.glob('*.json') if p.stem.startswith(('meta0_', 'meta1_', 'inner_', 'outer_')))
    summary = dict(status='complete' if complete else 'partial', manifest_sha256=fingerprint(output/'manifest.json'),
        folds=metrics, completed_folds=len(metrics), n_splits=config.n_splits, compute=compute,
        pooled_auc=scores if complete else None, partial_auc=None if complete else scores,
        stack_delta=scores['logit_lr']-scores['coarse_blend'] if complete else None,
        selected_delta=scores['selected']-scores['coarse_blend'] if complete else None,
        sum_base_seconds=model_seconds, current_invocation_seconds=time.perf_counter()-started,
        sealed_evaluated=False, submission_written=False, note=NOTE)
    write_npz(output/'predictions.npz', ids=train.id.to_numpy(), y=y.to_numpy(), fold_id=fold_id,
              columns=np.array(COLUMNS), predictions=oof)
    write_json(output/'summary.json', summary)
    return summary
