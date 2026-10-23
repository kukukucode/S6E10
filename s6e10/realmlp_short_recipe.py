"""One fixed short-schedule RealMLP comparison, adapted from public recipes.

Reference: yekenot/ps-s6-e10-realmlp-pytabkit, Version1/script354269815,
Apache2.0, Vladimir Demidov. Independently implemented fit-local preprocessing.
The reported six-epoch recipe is not identical to that public version; this
adaptation explicitly changes epochs/batch/one-hot threshold and fit boundaries.
No public OOF, weights, teacher features or validation-fitted dictionaries.
"""
import gc
import hashlib
import importlib.metadata as md
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .audit import CATEGORICAL, NUMERIC, fingerprint
from .artifacts import ensure_manifest, write_json, write_npz
from .data import load_data

EXPERIMENT = 'gpu_realmlp_short6_ens8_fixed10pct_v1'
MODULES = ('audit.py', 'artifacts.py', 'data.py', 'realmlp_short_recipe.py')
DEPENDENCIES = {'pytabkit': '1.7.3', 'pytorch-lightning': '2.5.5',
    'torchmetrics': '1.8.2', 'lightning-utilities': '0.15.2', 'psutil': '7.1.0',
    'PyYAML': '6.0.3', 'tqdm': '4.67.1', 'fsspec': '2025.9.0', 'probmetrics': '1.3.0',
    'cloudpickle': '3.1.2'}
RECIPE = dict(random_state=42, verbosity=1, n_threads=4,
    n_cv=1, n_refit=0, n_repeats=1, n_ens=8, ens_av_before_softmax=False,
    n_epochs=6, batch_size=512, predict_batch_size=2048,
    use_early_stopping=False, use_best_mean_epoch_for_cv=False,
    val_metric_name='cross_entropy', lr=.053, wd=.0236, sq_mom=.988,
    lr_sched='lin_cos_log_15', wd_sched='cos_log_15', first_layer_lr_factor=.25,
    embedding_size=5, max_one_hot_cat_size=2, hidden_sizes=[512, 256, 128],
    act='silu', p_drop=.05, p_drop_sched='expm4t', plr_hidden_1=16,
    plr_hidden_2=8, plr_act_name='gelu', plr_lr_factor=.1151, plr_sigma=2.33,
    use_ls=True, ls_eps=.01, ls_eps_sched='sqrt_cos', add_front_scale=False,
    bias_init_mode='neg-uniform-dynamic-2',
    tfms=['one_hot', 'median_center', 'robust_scale', 'smooth_clip', 'embedding', 'l2_normalize'])
WEIGHT = .1
FIT_BUDGET = 1800
TOTAL_BUDGET = 21600
BASELINE_NPZ_SHA = '1e22fc826d82efa59cdf8a94e02cc3b019eadd01c7ac214a53eea5821f7acd9c'
BASELINE_CSV_SHA = '017130543b7a01375c77817b3b1aac1bf8136c462cf18c976323826eb9f5920c'
NOTE = ('One frozen six-epoch/lin_cos_log_15/n_ens8 recipe with raw21 plus17 '
    'categorical numeric twins. Fit-only vocabularies, zero imputation and all '
    'library transforms. A declared adaptation, not a replay of the author score '
    'or a pure epoch ablation. Ten fresh fits (5calibration+5final), each with8 '
    'internal networks averaged as probabilities; no pilot or public OOF reuse. '
    'Calibration excludes exact59 commonH and sealed from every dependency. '
    'Five calibration fits share H and overlap in training: not independent5fold '
    'OOF. H is historical/exploratory, scored only after all final fits; no H/Public '
    'recipe, weight or adoption selection. Final fits include sealed for fitting '
    'only; never sealed scoring.69 provides59 controls only. One submission.csv '
    'with59prob90percent/RealMLPmean10percent. No automatic submission or final '
    'slot changes. CUDA0 required, no CPU fallback. Partial/corrupt caches stop '
    'before new fits. Runtime identity and serialized CPU replay required; '
    'cross-device exact equality is not assumed. User executes Kaggle training.')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def array_hash(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256((a.dtype.str+str(a.shape)).encode()+a.tobytes()).hexdigest()


def source_fingerprint():
    h = hashlib.sha256()
    for name in MODULES:
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n', '\n').encode())
    return h.hexdigest()


def probability(value, rows):
    a = np.asarray(value)
    if a.shape != (rows,) or not np.isfinite(a).all() or ((a < 0) | (a > 1)).any():
        raise ValueError('Invalid probability vector')
    return a


def layout(y):
    dev, sealed = train_test_split(np.arange(len(y)), test_size=.2, random_state=3407, stratify=y)
    dev, sealed = np.sort(dev), np.sort(sealed)
    pool, h = train_test_split(dev, test_size=.2, random_state=104734, stratify=np.asarray(y)[dev])
    pool, h = np.sort(pool), np.sort(h)
    arrays = dict(development=dev, sealed=sealed, pool=pool, historical_h=h)
    for mode, rows in [('calibration', pool), ('final', np.arange(len(y)))]:
        for i, (fit, _) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(rows, np.asarray(y)[rows])):
            arrays[f'{mode}_{i}'] = rows[fit]
            if mode == 'calibration' and (np.intersect1d(rows[fit], h).size or np.intersect1d(rows[fit], sealed).size):
                raise ValueError('H/sealed entered calibration fitting')
    return arrays


def numeric_values(frame, col):
    a = pd.to_numeric(frame[col], errors='raise').to_numpy(dtype=np.float64)
    if np.isinf(a).any():
        raise ValueError('Infinite predictor')
    return np.nan_to_num(a, nan=0.)


def fit_preprocessor(fit):
    return dict(numerical=list(NUMERIC), categorical=list(CATEGORICAL),
        numeric_vocabularies={col: np.unique(numeric_values(fit, col)).tolist() for col in NUMERIC},
        categorical_vocabularies={col: sorted(fit[col].dropna().astype(str).unique().tolist()) for col in CATEGORICAL},
        numeric_imputation=0., unknown_category=0)


def transform(frame, state):
    if state['numerical'] != list(NUMERIC) or state['categorical'] != list(CATEGORICAL):
        raise ValueError('Preprocessing schema differs')
    out = pd.DataFrame(index=np.arange(len(frame)))
    cats = []
    for i, col in enumerate(NUMERIC):
        values = numeric_values(frame, col)
        out[f'n{i}'] = values.astype(np.float32)
        name = f'n{i}_cat'
        codes = pd.Index(state['numeric_vocabularies'][col]).get_indexer(values)+1
        out[name] = pd.Categorical(codes, categories=range(len(state['numeric_vocabularies'][col])+1))
        cats.append(name)
    for i, col in enumerate(CATEGORICAL):
        name = f'c{i}'
        vocab = state['categorical_vocabularies'][col]
        codes = frame[col].map({v: j+1 for j, v in enumerate(vocab)}).fillna(0).to_numpy(dtype=np.int64)
        out[name] = pd.Categorical(codes, categories=range(len(vocab)+1))
        cats.append(name)
    if len(out.columns) != 38 or len(cats) != 21:
        raise ValueError('Expected17 numeric+21 categorical predictors')
    return out, cats


def preflight(test_only_cpu=False):
    import torch
    from pytabkit import RealMLP_TD_Classifier
    versions = {name: md.version(name) for name in DEPENDENCIES}
    if versions != DEPENDENCIES:
        raise ValueError('Pinned RealMLP dependencies differ')
    if not test_only_cpu and not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if not test_only_cpu:
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    versions.update(python=platform.python_version(), platform=platform.system(), numpy=np.__version__,
        pandas=pd.__version__, sklearn=md.version('scikit-learn'), torch=torch.__version__, cuda=torch.version.cuda)
    return torch, RealMLP_TD_Classifier, versions


def find_baseline(root='/kaggle/input'):
    found = [p for p in Path(root).rglob('predictions.npz')
        if p.parent.name == 's6e10_integrated_source_probability_cat_crosses_v1' and fingerprint(p) == BASELINE_NPZ_SHA]
    if len(found) != 1:
        raise FileNotFoundError('Attach69 saved Output/script359790676 containing exact59 controls; expected one match')
    return found[0]


def baseline(path, sample, h):
    if fingerprint(path) != BASELINE_NPZ_SHA:
        raise ValueError('69 control NPZ hash differs')
    with np.load(path, allow_pickle=False) as a:
        np.testing.assert_array_equal(a['selection_indices'], h)
        np.testing.assert_array_equal(a['test_ids'], sample.id)
        ph, pt = a['calibration_control'].copy(), a['final_control'].copy()
    probability(ph, len(h)); probability(pt, len(sample))
    raw = sample.assign(satisfaction=pt).to_csv(index=False, lineterminator='\n').encode()
    if hashlib.sha256(raw).hexdigest() != BASELINE_CSV_SHA:
        raise ValueError('59 scored CSV bytes do not reproduce')
    return ph, pt


def cached(folder, identity, fit_ids, query_ids):
    if not folder.exists():
        return None
    required = {'identity.json', 'preprocessing.json', 'model.pkl', 'arrays.npz', 'complete.json'}
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != required or any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
        raise ValueError('Partial/corrupt member; no implicit refit')
    meta = read(folder/'complete.json')
    if read(folder/'identity.json') != identity or meta['identity'] != identity:
        raise ValueError('Member identity differs')
    if set(meta['artifact_sha256']) != required-{'complete.json'} or any(fingerprint(folder/n) != pin for n, pin in meta['artifact_sha256'].items()):
        raise ValueError('Member artifacts differ')
    if meta['epochs'] != 6 or meta['internal_networks'] != 8 or meta['replay_rows'] != min(8192, len(query_ids)):
        raise ValueError('Incomplete recipe or replay')
    with np.load(folder/'arrays.npz', allow_pickle=False) as a:
        np.testing.assert_array_equal(a['fit_ids'], fit_ids)
        np.testing.assert_array_equal(a['query_ids'], query_ids)
        pred = probability(a['prediction'].copy(), len(query_ids))
        replay = probability(a['replay'], meta['replay_rows'])
        if not np.allclose(pred[:len(replay)], replay, atol=1e-5, rtol=0):
            raise ValueError('Saved serialization replay differs')
    return pred


def fit_member(train, y, query, fit, folder, identity, *, test_only_cpu=False):
    import cloudpickle
    folder.mkdir()
    write_json(folder/'identity.json', identity)
    state = fit_preprocessor(train.iloc[fit])
    xfit, cats = transform(train.iloc[fit], state)
    xquery, _ = transform(query, state)
    write_json(folder/'preprocessing.json', state)
    torch, cls, _ = preflight(test_only_cpu)
    device = 'cpu' if test_only_cpu else 'cuda:0'
    if not test_only_cpu:
        torch.cuda.reset_peak_memory_stats()
    model = cls(device=device, **RECIPE)
    start = time.perf_counter()
    # Never pass H/test as validation: library transforms also see fitting rows only.
    model.fit(xfit, np.asarray(y)[fit], val_idxs=np.array([], dtype=np.int64),
        cat_col_names=cats, time_to_fit_in_seconds=FIT_BUDGET)
    if not test_only_cpu:
        torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    if not np.isclose(model.cv_alg_interface_.model.progress.epoch_float, 6, atol=1e-6, rtol=0):
        raise RuntimeError('Incomplete six-epoch member; no completion or CSV')
    if list(model.classes_) != [0, 1] or model.cv_alg_interface_.device != device:
        raise ValueError('Model polarity/device differs')
    pred = probability(model.predict_proba(xquery)[:, 1].astype(np.float64), len(query))
    resolved = model.get_config()
    if resolved['n_ens'] != 8 or resolved['ens_av_before_softmax'] is not False:
        raise ValueError('Internal ensemble aggregation differs')
    peak = None if test_only_cpu else torch.cuda.max_memory_allocated()
    model.to('cpu')
    with (folder/'model.pkl').open('wb') as handle:
        # The public short schedules contain local lambdas: stdlib pickle fails.
        cloudpickle.dump(model, handle, protocol=5)
    del model
    gc.collect()
    with (folder/'model.pkl').open('rb') as handle:
        restored = pickle.load(handle)
    replay = probability(restored.predict_proba(xquery.iloc[:8192])[:, 1].astype(np.float64), min(8192, len(query)))
    if not np.allclose(pred[:len(replay)], replay, atol=1e-5, rtol=0):
        raise ValueError('Serialized CPU replay exceeds original1e-5 tolerance')
    write_npz(folder/'arrays.npz', prediction=pred, replay=replay,
        fit_ids=train.id.iloc[fit].to_numpy(), query_ids=query.id.to_numpy())
    write_json(folder/'complete.json', dict(identity=identity, epochs=6, internal_networks=8,
        fit_seconds=seconds, replay_rows=len(replay), replay_max_absolute_error=float(abs(pred[:len(replay)]-replay).max()),
        resolved_config=resolved, peak_allocated_bytes=peak,
        artifact_sha256={p.name: fingerprint(p) for p in folder.iterdir()}))
    del restored, xfit, xquery
    gc.collect()
    if not test_only_cpu:
        torch.cuda.empty_cache()
    return pred


def run(data, baseline_path, output, plan, *, test_only_cpu=False, fixture_baseline=None):
    started = time.perf_counter()
    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Data/output overlap')
    if plan['recipe'] != RECIPE or plan['source_sha256'] != source_fingerprint():
        raise ValueError('Frozen72 recipe/source differs')
    train, test, sample, y, hashes = load_data(data)
    if hashes != plan['input_sha256']:
        raise ValueError('Input hashes differ')
    if (test_only_cpu and len(train) > 1000) or (fixture_baseline is not None and not test_only_cpu):
        raise ValueError('CPU/fixture boundary exceeded')
    arrays = layout(y)
    h = arrays['historical_h']
    bh, bt = baseline(baseline_path, sample, h) if fixture_baseline is None else fixture_baseline
    bh, bt = probability(bh, len(h)), probability(bt, len(sample))
    torch, _, versions = preflight(test_only_cpu)
    manifest = dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''), plan=plan,
        source_sha256=source_fingerprint(), versions=versions, note=NOTE,
        compute=dict(device='cpu' if test_only_cpu else 'cuda:0',
            name=platform.processor() if test_only_cpu else torch.cuda.get_device_name(0)),
        baseline_npz_sha256=None if fixture_baseline is not None else BASELINE_NPZ_SHA,
        baseline_csv_sha256=None if fixture_baseline is not None else BASELINE_CSV_SHA,
        baseline_h_sha256=array_hash(bh), baseline_test_sha256=array_hash(bt),
        split_sha256={k: array_hash(v) for k, v in arrays.items()})
    ensure_manifest(output, manifest)
    tasks = [f'{mode}_{i}' for mode in ('calibration', 'final') for i in range(5)]
    allowed = {'manifest.json', 'split.npz', 'summary.json', 'predictions.npz', 'submission.csv'} | set(tasks)
    if any(p.name not in allowed or p.is_symlink() for p in output.iterdir()):
        raise ValueError('Unexpected root artifact')
    if (output/'summary.json').exists():
        old = read(output/'summary.json')
        actual = {p.relative_to(output).as_posix(): fingerprint(p) for p in output.rglob('*') if p.is_file() and p.name != 'summary.json'}
        if actual != old['artifact_sha256']:
            raise ValueError('Published root artifacts differ; no fitting')
    if (output/'split.npz').exists():
        with np.load(output/'split.npz', allow_pickle=False) as a:
            if set(a.files) != set(arrays) or any(not np.array_equal(a[k], v) for k, v in arrays.items()):
                raise ValueError('Stored split differs')
    else:
        write_npz(output/'split.npz', **arrays)
    identities, cached_predictions = {}, {}
    # Audit ALL later caches before starting any earlier missing fit.
    for name in tasks:
        fit = arrays[name]
        query = train.iloc[h] if name.startswith('calibration') else test
        identity = dict(root_manifest_sha256=fingerprint(output/'manifest.json'), task=name,
            fit_indices_sha256=array_hash(fit), fit_ids_sha256=array_hash(train.id.iloc[fit]),
            fit_y_sha256=array_hash(y.iloc[fit]), query_ids_sha256=array_hash(query.id))
        identities[name] = identity
        cached_predictions[name] = cached(output/name, identity, train.id.iloc[fit].to_numpy(), query.id.to_numpy())
    if any((output/n).exists() for n in ('predictions.npz', 'submission.csv', 'summary.json')) and any(v is None for v in cached_predictions.values()):
        raise ValueError('Published output without all ten completed fits')
    predictions = {}
    for name in tasks:
        pred = cached_predictions[name]
        if pred is None:
            if TOTAL_BUDGET-(time.perf_counter()-started) < FIT_BUDGET+60:
                raise RuntimeError('Budget insufficient before next fit; no CSV')
            query = train.iloc[h] if name.startswith('calibration') else test
            pred = fit_member(train, y, query, arrays[name], output/name, identities[name], test_only_cpu=test_only_cpu)
        predictions[name] = pred
        print(f'{name}: complete (6epochs,8 internal networks)', flush=True)
    cal = np.array([predictions[f'calibration_{i}'] for i in range(5)])
    final = np.array([predictions[f'final_{i}'] for i in range(5)])
    cp, tp = cal.mean(0, dtype=np.float64), final.mean(0, dtype=np.float64)
    hm, tm = (1-WEIGHT)*bh+WEIGHT*cp, (1-WEIGHT)*bt+WEIGHT*tp
    raw = sample.assign(satisfaction=tm).to_csv(index=False, lineterminator='\n').encode()
    path = output/'submission.csv'
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('Published CSV differs; no overwrite')
    write_npz(output/'predictions.npz', calibration_members=cal, final_members=final,
        calibration_prediction=cp, test_prediction=tp, baseline_h=bh, baseline_test=bt,
        blend_h=hm, blend_test=tm, selection_indices=h, test_ids=sample.id.to_numpy())
    temp = output/'submission.csv.tmp'
    temp.write_bytes(raw); temp.replace(path)
    scores = dict(baseline59=float(roc_auc_score(y.iloc[h], bh)),
        realmlp=float(roc_auc_score(y.iloc[h], cp)), fixed10pct=float(roc_auc_score(y.iloc[h], hm)))
    scores['delta'] = scores['fixed10pct']-scores['baseline59']
    summary = dict(status='complete', fit_count=10, internal_networks_per_fit=8, epochs=6,
        historical_h_auc=scores, independent_validation=False, realmlp_weight=WEIGHT,
        submission_rows=len(sample), submission_sha256=fingerprint(path),
        sealed_evaluated=False, final_pair_changed=False, note=NOTE,
        current_invocation_seconds=time.perf_counter()-started,
        artifact_sha256={p.relative_to(output).as_posix(): fingerprint(p) for p in output.rglob('*') if p.is_file() and p.name != 'summary.json'})
    write_json(output/'summary.json', summary)
    return summary
