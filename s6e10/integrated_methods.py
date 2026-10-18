"""Joint source-probability LGB and rating-cross Cat recipe; saved TabM fixed."""
import gc
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import tabm_blend_poc as saved
from . import original_model, original_audit, original_distance
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .catboost_comparison import cat_pool, cat_predict
from .nested import runtime_versions

EXPERIMENT = 'integrated_source_probability_cat_crosses_v1'
SEEDS = (42, 2026, 3407)
MODELS = tuple(('lgb', s) for s in SEEDS) + (('cat', 42),)
NOTE = ('One joint method-level experiment, not a blend of prior submission CSVs. '
        'LGB63 distance TE/profile/frequency and equal3seeds gain one source-only '
        'probability feature. Numeric-rating Cat distance TE gains39fit-local '
        'rating/context crosses. Checked59 TabM member predictions stay fixed. '
        'Weights LGB37.5/Cat12.5/TabM50 and five-member probability mean are fixed. '
        'Fresh rounds use only59 tune_fit/tune_valid; H and sealed are excluded. '
        'Calibration uses exactly59 selection rows, never outer0 of67. '
        'Source500round model excludes original21/20-of21 predictor matches to '
        'all competition predictors and uses original labels only; independence '
        'is not proven. H is historical descriptive, not independent5foldOOF. '
        'No H/Public adoption, feature elimination, weight search, sealed score '
        'or final-slot change. User executes. Partial/corrupt caches stop; no '
        'implicit refit, CPU fallback or CSV before all45fits complete.')


def source_fingerprint():
    value = saved.source_fingerprint()
    for module in (original_model, original_audit, original_distance):
        value += Path(module.__file__).read_text(encoding='utf-8')
    return hashlib.sha256((value + Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def ah(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256((a.dtype.str+str(a.shape)).encode()+a.tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def probability(p, rows):
    p = np.asarray(p)
    if p.shape != (rows,) or p.dtype != np.float64 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid aligned float64 probabilities')
    return p


def rows(ctx, phase, member):
    if phase == 'tune':
        return ctx['arrays']['tune_fit'], ctx['arrays']['tune_valid']
    fit, query = ctx['splits'][phase][member]
    if phase == 'calibration' and any(np.intersect1d(fit, ctx['arrays'][k]).size for k in ('selection', 'sealed')):
        raise ValueError('H/sealed entered calibration fitting')
    return fit, query


def combine(lgb_members, cat_members, nn_members):
    lgb_members, cat_members, nn_members = (np.asarray(x, dtype=np.float64) for x in (lgb_members, cat_members, nn_members))
    if lgb_members.ndim != 2 or lgb_members.shape[0] != 5 or not (lgb_members.shape == cat_members.shape == nn_members.shape):
        raise ValueError('Five complete aligned members required')
    for a in (lgb_members, cat_members, nn_members):
        probability(a.ravel(), a.size)
    return (.375*lgb_members + .125*cat_members + .5*nn_members).mean(0, dtype=np.float64)


def features(ctx, family, fit, query, seed, source_probability):
    key = 'control_seed'+str(seed) if family == 'lgb' else 'numeric_ratings_crosses'
    xf, xq = saved.producer.base.tree_features(ctx, family, key, fit, query, seed)
    if family == 'lgb':
        xf, xq = xf.copy(), xq.copy()
        if original_model.SOURCE_COLUMN in xf:
            raise ValueError('Source column collision')
        xf[original_model.SOURCE_COLUMN] = source_probability[fit]
        xq[original_model.SOURCE_COLUMN] = source_probability[query]
    return xf, xq


def check_folder(folder, required, expected):
    if not folder.exists():
        return None
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != required or any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
        raise ValueError('Partial/corrupt cache; no implicit refit')
    meta = read(folder/'summary.json')
    if (meta['identity'] != expected or set(meta['artifact_sha256']) != required-{'summary.json'}
            or any(fingerprint(folder/name) != sha for name, sha in meta['artifact_sha256'].items())):
        raise ValueError('Cached identity/bytes differ')
    return meta


def source_features(run, ctx, original_path, root_sha, create=False):
    folder = run/'source'
    identity = dict(manifest_sha256=root_sha, original_sha256=fingerprint(original_path),
                    query_ids_sha256=ah(ctx['frames'].id.to_numpy()))
    required = {'summary.json', 'model.txt', 'categories.json', 'predictions.npz'}
    meta = check_folder(folder, required, identity)
    if meta is not None:
        with np.load(folder/'predictions.npz', allow_pickle=False) as a:
            np.testing.assert_array_equal(a['query_ids'], ctx['frames'].id)
            p = a['predictions'].copy()
        probability(p.astype(np.float64), len(ctx['frames']))
        model = lgb.Booster(model_file=str(folder/'model.txt'))
        if model.num_trees() != 500 or p.dtype != np.float32:
            raise ValueError('Source model/array differs')
        return p
    if not create:
        return None
    original = pd.read_csv(original_path)
    # No duplicate H in the exclusion query; original labels enter only after purge.
    query = pd.concat([ctx['frames'].iloc[:len(ctx['y'])], ctx['frames'].iloc[ctx['splits']['final'][0][1]]], ignore_index=True)
    retained, labels, provenance = original_model.purge_source(original, query)
    folder.mkdir()
    predictor = original_model.fit_source_model(retained, labels, 4, provenance)
    p = predictor.predict(ctx['frames'])
    predictor.model.booster_.save_model(str(folder/'model.txt'))
    write_json(folder/'categories.json', predictor.categories)
    write_npz(folder/'predictions.npz', predictions=p, query_ids=ctx['frames'].id.to_numpy())
    replay = lgb.Booster(model_file=str(folder/'model.txt')).predict(predictor.transform(ctx['frames'].iloc[:8192])).astype(np.float32)
    np.testing.assert_array_equal(replay, p[:8192])
    write_json(folder/'summary.json', dict(identity=identity, recipe=predictor.provenance,
        serialized_replay_rows=len(replay), artifact_sha256={p.name:fingerprint(p) for p in folder.iterdir()}))
    return source_features(run, ctx, original_path, root_sha)


def task_name(phase, member, family, seed):
    return f'{phase}_{member}_{family}_{seed}'


def identity(root_sha, source_sha, ctx, phase, member, family, seed, lock, device):
    fit, query = rows(ctx, phase, member)
    return dict(manifest_sha256=root_sha, source_cache_sha256=source_sha, phase=phase, member=member,
        family=family, model_seed=seed, feature_seed=seed+(5 if phase=='tune' else member),
        cat_device=device, rounds=None if phase=='tune' else lock[f'{family}_{seed}'],
        rows_sha256={k:ah(v) for k,v in dict(fit=fit, query=query, fit_ids=ctx['frames'].id.iloc[fit].to_numpy(),
           query_ids=ctx['frames'].id.iloc[query].to_numpy(), fit_y=ctx['labels'].iloc[fit].to_numpy()).items()})


def checked_task(folder, expected, ctx, phase, member):
    binary = 'model.txt' if expected['family']=='lgb' else 'model.cbm'
    meta = check_folder(folder, {'summary.json','identity.json','predictions.npz',binary}, expected)
    if meta is None:
        return None
    if read(folder/'identity.json') != expected:
        raise ValueError('Task identity file differs')
    fit, query = rows(ctx, phase, member)
    with np.load(folder/'predictions.npz', allow_pickle=False) as a:
        np.testing.assert_array_equal(a['fit_ids'], ctx['frames'].id.iloc[fit])
        np.testing.assert_array_equal(a['query_ids'], ctx['frames'].id.iloc[query])
        pred = probability(a['predictions'].copy(), len(query))
    if expected['family']=='lgb':
        model = lgb.Booster(model_file=str(folder/binary)); count = model.num_trees()
        names = model.feature_name()
    else:
        model = cb.CatBoostClassifier(); model.load_model(str(folder/binary)); count = model.tree_count_
        names = model.feature_names_
    expected_names = meta['feature_names'] if expected['family']=='lgb' else [str(i) for i in range(len(meta['feature_names']))]
    if names != expected_names or count != meta['rounds'] or phase!='tune' and count != expected['rounds']:
        raise ValueError('Model round lock differs')
    if phase=='tune' and not 1 <= meta['rounds'] <= meta['evaluated_rounds'] < 5000:
        raise ValueError('Unconverged/corrupt inner tuning; no cap expansion')
    return pred, meta


def create_task(run, expected, ctx, config, phase, member, family, seed, source_probability):
    folder = run/task_name(phase, member, family, seed)
    fit, query = rows(ctx, phase, member)
    xf, xq = features(ctx, family, fit, query, expected['feature_seed'], source_probability)
    folder.mkdir(); write_json(folder/'identity.json', expected)
    cfg = replace(config, seed=seed)
    tune = phase=='tune'; args = dict(xvalid=xq, yvalid=ctx['labels'].iloc[query]) if tune else dict(rounds=expected['rounds'])
    tick = time.perf_counter()
    if family=='lgb':
        model = saved.producer.base.fit_lgb(xf, ctx['labels'].iloc[fit], cfg, 'control', **args)
        pred = model.predict_proba(xq)[:,1].astype(np.float64)
        rounds = int(model.best_iteration_) if tune else expected['rounds']
        evaluated = len(model.evals_result_['validation']['auc']) if tune else None
        filename = 'model.txt'; model.booster_.save_model(str(folder/filename), num_iteration=rounds)
        replay = lgb.Booster(model_file=str(folder/filename)).predict(xq.iloc[:8192])
    else:
        model = saved.producer.base.fit_cat(xf, ctx['labels'].iloc[fit], cfg, expected['cat_device'], **args)
        pred = cat_predict(model, xq).astype(np.float64)
        rounds = int(model.get_best_iteration())+1 if tune else expected['rounds']
        evaluated = len(model.get_evals_result()['validation']['AUC']) if tune else None
        filename = 'model.cbm'; model.save_model(str(folder/filename))
        loaded = cb.CatBoostClassifier(); loaded.load_model(str(folder/filename))
        replay = loaded.predict_proba(cat_pool(xq.iloc[:8192]), task_type='CPU')[:,1]
    probability(pred, len(query))
    if not np.allclose(pred[:8192], replay, atol=1e-5 if family=='cat' else 1e-12, rtol=0):
        raise ValueError('Serialized prediction replay differs')
    if tune and not 1 <= rounds <= evaluated < 5000:
        raise ValueError('Unconverged inner fit; no CSV or cap expansion')
    write_npz(folder/'predictions.npz', predictions=pred, fit_ids=ctx['frames'].id.iloc[fit].to_numpy(),
              query_ids=ctx['frames'].id.iloc[query].to_numpy())
    write_json(folder/'summary.json', dict(identity=expected, rounds=rounds, evaluated_rounds=evaluated,
        seconds=time.perf_counter()-tick, feature_names=list(xf), serialized_replay_rows=len(replay),
        artifact_sha256={p.name:fingerprint(p) for p in folder.iterdir()}))
    del model, xf, xq; gc.collect()
    return checked_task(folder, expected, ctx, phase, member)


def find_run(experiment, root='/kaggle/input'):
    matches = [p.parent for p in Path(root).rglob('manifest.json') if read(p).get('experiment')==experiment]
    if len(matches)!=1:
        raise FileNotFoundError(f'Attach exactly one complete saved Output: {experiment}')
    return matches[0]


def run(data, original_path, cpu_run, gpu_run, output, plan, *, test_only_cpu=False):
    begin = time.perf_counter(); output = Path(output).resolve()
    if any(output==Path(p).resolve() or output.is_relative_to(Path(p).resolve()) or Path(p).resolve().is_relative_to(output)
           for p in (data, original_path, cpu_run, gpu_run)):
        raise ValueError('Output overlaps input')
    if (plan['source_sha256']!=source_fingerprint() or plan['experiment']!=EXPERIMENT
            or plan['weights']!=[.375,.125,.5] or plan['models']!=45
            or fingerprint(original_path)!=plan['original_sha256']):
        raise ValueError('Frozen source/data/recipe differs')
    checked, portability = saved.checked_saved_gpu(data, cpu_run, gpu_run, plan['input_sha256'])
    if (checked['artifact_sha256']!=plan['gpu_artifact_sha256']
            or checked['reference']['artifact_sha256']!=plan['cpu_artifact_sha256']):
        raise ValueError('Wrong saved58/59 reference')
    ref = checked['reference']; ctx = ref['context']; config = ref['config']
    if test_only_cpu and len(ctx['y'])>1000:
        raise ValueError('CPU fixture limited to1000 rows')
    device = 'CPU' if test_only_cpu else 'GPU'
    tasks = [('tune',0,f,s) for f,s in MODELS]+[(p,i,f,s) for p in ('calibration','final') for i in range(5) for f,s in MODELS]
    manifest = dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),source_sha256=source_fingerprint(),
        plan=plan,versions=runtime_versions(),device=device,reference_csv_sha256=fingerprint(Path(gpu_run)/'submission.csv'),note=NOTE)
    ensure_manifest(output, manifest); root_sha = fingerprint(output/'manifest.json')
    allowed = {'manifest.json','compute.json','split.npz','source','fit_lock.json','progress.json','predictions.npz','summary.json','submission.csv'}|{task_name(*t) for t in tasks}
    if any(p.name not in allowed for p in output.iterdir()):
        raise ValueError('Unexpected run artifacts')
    if (output/'split.npz').exists():
        saved.producer.base.check_arrays(output/'split.npz',ctx['arrays'])
    else:
        write_npz(output/'split.npz',**ctx['arrays'])
    source_p = source_features(output, ctx, original_path, root_sha)
    folders = [output/task_name(*t) for t in tasks]
    if source_p is None and any(p.exists() for p in folders):
        raise ValueError('Missing source dependency for existing models')
    lock = read(output/'fit_lock.json') if (output/'fit_lock.json').exists() else None
    if lock is None and any(p.exists() for t,p in zip(tasks,folders) if t[0]!='tune'):
        raise ValueError('Missing round lock; no fitting')
    cache = {}
    # Audit every existing later task before ANY new source/tree fitting.
    for task, folder in zip(tasks, folders):
        if folder.exists():
            expected = identity(root_sha, fingerprint(output/'source/summary.json'), ctx, *task, lock, device)
            cache[task] = checked_task(folder, expected, ctx, task[0], task[1])
    if lock is not None:
        if source_p is None or any(t not in cache for t in tasks[:4]) or lock != {f'{f}_{s}':cache['tune',0,f,s][1]['rounds'] for f,s in MODELS}:
            raise ValueError('Round lock does not match all completed inner fits')
    published = any((output/name).exists() for name in ('summary.json','submission.csv','predictions.npz'))
    if published and len(cache)!=44:
        raise ValueError('Published output has missing fits; no fitting')
    if (output/'summary.json').exists():
        previous = read(output/'summary.json')
        if any(fingerprint(output/name)!=value for name,value in previous['artifact_sha256'].items()):
            raise ValueError('Published artifact corruption; no fitting')
    def remaining():
        if plan['budget_seconds']-(time.perf_counter()-begin)<900:
            write_json(output/'progress.json',dict(status='budget_pause',completed_tasks=list(map(str,cache)),note='No partial CSV; incomplete fit directories require investigation.'))
            return False
        return True
    compute = saved.producer.base.compute_preflight(config, device)
    if (output/'compute.json').exists() and read(output/'compute.json')!=compute:
        raise ValueError('GPU hardware/driver identity differs; no fitting')
    if not (output/'compute.json').exists():write_json(output/'compute.json',compute)
    if source_p is None:
        if not remaining():return dict(status='budget_pause')
        source_p = source_features(output, ctx, original_path, root_sha, create=True)
    source_sha = fingerprint(output/'source/summary.json')
    for task in tasks:
        phase,member,family,seed = task
        if phase!='tune' and lock is None:
            lock = {f'{f}_{s}':cache['tune',0,f,s][1]['rounds'] for f,s in MODELS}
            write_json(output/'fit_lock.json',lock)
        if task not in cache:
            if not remaining():return dict(status='budget_pause')
            expected = identity(root_sha,source_sha,ctx,*task,lock,device)
            cache[task] = create_task(output,expected,ctx,config,*task,source_p)
            print(task_name(*task)+' complete',flush=True)
    predictions = {}; diagnostics = {}
    for phase in ('calibration','final'):
        core, nn = saved.component_members(checked,gpu_run,phase)
        lgb_members = np.array([np.mean([cache[phase,i,'lgb',s][0] for s in SEEDS],axis=0) for i in range(5)])
        cat_members = np.array([cache[phase,i,'cat',42][0] for i in range(5)])
        predictions[phase] = combine(lgb_members,cat_members,nn)
        predictions[phase+'_control'] = (.5*core+.5*nn).mean(0)
    h = ctx['arrays']['selection']; target = ctx['y'].iloc[h]
    diagnostics = {k:float(roc_auc_score(target,predictions[k])) for k in ('calibration','calibration_control')}
    csv = ctx['sample'].assign(satisfaction=predictions['final']).to_csv(index=False,lineterminator='\n').encode()
    if (output/'submission.csv').exists() and (output/'submission.csv').read_bytes()!=csv:
        raise ValueError('Existing CSV differs')
    (output/'submission.csv').write_bytes(csv)
    write_npz(output/'predictions.npz',**predictions,test_ids=ctx['sample'].id.to_numpy(),selection_indices=h)
    result = dict(status='complete',new_fits=45,rounds=lock,h_auc=diagnostics,
        h_delta=diagnostics['calibration']-diagnostics['calibration_control'],historical_h_only=True,
        submission_sha256=fingerprint(output/'submission.csv'),source_sha256=source_fingerprint(),
        rows=len(ctx['sample']),seconds=time.perf_counter()-begin,selection_portability=portability,
        sealed_evaluated=False,final_pair_changed=False,note=NOTE,
        artifact_sha256={p.relative_to(output).as_posix():fingerprint(p) for p in output.rglob('*') if p.is_file() and p!=output/'summary.json'})
    write_json(output/'summary.json',result)
    return result
