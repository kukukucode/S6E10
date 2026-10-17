"""Fixed RealMLP resource pilot; no held labels, model selection or submission."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import CATEGORICAL, NUMERIC, fingerprint
from .data import load_data
from .split import make_splits

EXPERIMENT = 'gpu_realmlp_resource_pilot_v1'
DEPENDENCIES = {'pytabkit': '1.7.3', 'pytorch-lightning': '2.5.5',
                'torchmetrics': '1.8.2', 'lightning-utilities': '0.15.2',
                'psutil': '7.1.0', 'PyYAML': '6.0.3', 'tqdm': '4.67.1',
                'fsspec': '2025.9.0'}
RECIPE = dict(n_cv=1, n_refit=0, n_repeats=1, n_ens=1, n_epochs=3,
              batch_size=1024, predict_batch_size=4096, hidden_sizes=[256, 256, 256],
              random_state=42, n_threads=4, use_ls=False, val_metric_name='cross_entropy',
              use_early_stopping=False, use_best_mean_epoch_for_cv=False, verbosity=2)
NOTE = ('Resource-only pilot on development outer0 inner fit. Raw21 predictors plus '
        'fit-only numerical missing flags and median imputation. Fit-only category '
        'vocabulary; unknown/missing share a reserved category. The library receives '
        'only fit rows with an explicit empty validation index, so all internal '
        'transforms exclude inner validation, outer held, sealed and test. One NN, '
        'three fixed epochs, no AUC, epoch/weight selection, CSV or adoption. '
        'Pilot models cannot be reused for a performance comparison. CUDA required; '
        'CPU fixture runs have a separate identity and at most1000 rows.')


def source_fingerprint():
    h = hashlib.sha256()
    for name in ('audit.py', 'artifacts.py', 'data.py', 'split.py', 'realmlp_pilot.py'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n', '\n').encode())
    return h.hexdigest()


def partitions(y):
    dev, sealed = train_test_split(np.arange(len(y)), test_size=.2, random_state=3407, stratify=y)
    dev, sealed = np.sort(dev), np.sort(sealed)
    splits, _ = make_splits(np.asarray(y)[dev], 5, 2026)
    outer_fit, outer_held = splits[0]
    fit, valid = train_test_split(outer_fit, test_size=.2, random_state=104729,
                                  stratify=np.asarray(y)[dev][outer_fit])
    return dict(development=dev, sealed=sealed, fit=dev[np.sort(fit)],
                inner_valid=dev[np.sort(valid)], outer_held=dev[outer_held])


def fit_preprocessor(fit):
    state = {'numerical': list(NUMERIC), 'categorical': list(CATEGORICAL),
             'medians': {}, 'vocabularies': {}}
    for col in NUMERIC:
        values = pd.to_numeric(fit[col], errors='raise').to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError('Infinite fit predictor')
        observed = values[~np.isnan(values)]
        state['medians'][col] = float(np.median(observed)) if len(observed) else 0.
    for col in CATEGORICAL:
        state['vocabularies'][col] = sorted(fit[col].dropna().astype(str).unique().tolist())
    return state


def transform(frame, state):
    out = pd.DataFrame(index=np.arange(len(frame)))
    for i, col in enumerate(NUMERIC):
        values = pd.to_numeric(frame[col], errors='raise').to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError('Infinite inference predictor')
        out[f'n{i}'] = np.where(np.isnan(values), state['medians'][col], values).astype(np.float32)
        out[f'm{i}'] = np.isnan(values).astype(np.float32)
    cats = []
    for i, col in enumerate(CATEGORICAL):
        # Map before calling the library: held values never expand its vocabulary.
        vocabulary = state['vocabularies'][col]
        codes = pd.Index(vocabulary).get_indexer(frame[col].astype('string').fillna('').to_numpy()) + 1
        codes[frame[col].isna().to_numpy()] = 0
        name = f'c{i}'
        out[name] = pd.Categorical(codes.astype(str), categories=[str(j) for j in range(len(vocabulary)+1)])
        cats.append(name)
    return out, cats


def preflight(test_only_cpu=False):
    import torch
    from pytabkit import RealMLP_TD_Classifier
    versions = {name: md.version(name) for name in DEPENDENCIES}
    if versions != DEPENDENCIES:
        raise ValueError('RealMLP pinned dependency versions differ')
    if not test_only_cpu and not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if not test_only_cpu:
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    versions.update(python=platform.python_version(), platform=platform.system(),
                    numpy=np.__version__, pandas=pd.__version__, sklearn=md.version('scikit-learn'),
                    torch=torch.__version__, cuda=torch.version.cuda)
    return torch, RealMLP_TD_Classifier, versions


def check_prediction(pred, rows):
    pred = np.asarray(pred)
    if pred.shape != (rows, 2) or not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
        raise ValueError('Invalid binary probabilities')
    if not np.allclose(pred.sum(axis=1), 1., atol=1e-6, rtol=0):
        raise ValueError('Probability rows do not sum to one')


def train_fixed(xfit, yfit, xquery, cats, *, test_only_cpu=False, budget=900):
    torch, cls, versions = preflight(test_only_cpu)
    device = 'cpu' if test_only_cpu else 'cuda:0'
    if not test_only_cpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    model = cls(device=device, **RECIPE)
    tick = time.perf_counter()
    # This prevents the sklearn adapter from learning category vocabularies on held rows.
    model.fit(xfit, np.asarray(yfit, dtype=np.int64), val_idxs=np.array([], dtype=np.int64),
              cat_col_names=cats, time_to_fit_in_seconds=budget)
    if not test_only_cpu:
        torch.cuda.synchronize()
    fit_seconds = time.perf_counter()-tick
    progress = model.cv_alg_interface_.model.progress
    completed = float(progress.epoch_float)
    if not np.isclose(completed, RECIPE['n_epochs'], atol=1e-6, rtol=0):
        raise RuntimeError(f'Incomplete resource pilot ({completed} epochs); no completion artifacts')
    tick = time.perf_counter()
    pred = model.predict_proba(xquery)
    if not test_only_cpu:
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter()-tick
    check_prediction(pred, len(xquery))
    if list(model.classes_) != [0, 1] or model.cv_alg_interface_.device != device:
        raise ValueError('Polarity/device mismatch')
    metrics = dict(fit_seconds=fit_seconds, inference_seconds=inference_seconds,
                   measured_epochs=completed, total_samples=int(progress.total_samples),
                   seconds_per_epoch_including_initialization=fit_seconds/RECIPE['n_epochs'],
                   peak_allocated_bytes=None if test_only_cpu else torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=None if test_only_cpu else torch.cuda.max_memory_reserved(),
                   device=device, device_name=platform.processor() if test_only_cpu else torch.cuda.get_device_name(0),
                   resolved_config=model.get_config(), versions=versions)
    model.to('cpu')
    return model, pred, metrics


def run_realmlp_pilot(data, output, expected_hashes, *, test_only_cpu=False):
    started = time.perf_counter()
    data, output = Path(data).resolve(), Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Data/output overlap')
    train, _, _, y, hashes = load_data(data)
    if hashes != expected_hashes:
        raise ValueError('Input hashes differ; no fitting')
    if test_only_cpu and len(train) > 1000:
        raise ValueError('CPU fixture identity limited to1000 rows')
    _, _, versions = preflight(test_only_cpu)
    split = partitions(y)
    query = split['inner_valid'][:8192]
    manifest = dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),
                    source_sha256=source_fingerprint(), input_sha256=hashes, versions=versions,
                    recipe=RECIPE, budget_seconds=900, note=NOTE,
                    split_sha256=hashlib.sha256(b''.join(v.tobytes() for v in split.values())).hexdigest())
    ensure_manifest(output, manifest)
    if any(p.name != 'manifest.json' for p in output.iterdir()):
        raise ValueError('Existing/partial pilot output: audit separately; never silently retrain')
    write_npz(output/'split.npz', **split, query=query)
    state = fit_preprocessor(train.iloc[split['fit']])
    xfit, cats = transform(train.iloc[split['fit']], state)
    xquery, _ = transform(train.iloc[query], state)
    write_json(output/'preprocessing.json', state)
    model, pred, metrics = train_fixed(xfit, y.iloc[split['fit']], xquery, cats,
                                       test_only_cpu=test_only_cpu)
    with (output/'pilot_model.pkl').open('wb') as handle:
        pickle.dump(model, handle, protocol=5)
    # Replay the serialized CPU model on the same query before publication.
    with (output/'pilot_model.pkl').open('rb') as handle:
        replay = pickle.load(handle).predict_proba(xquery)
    if not np.allclose(pred, replay, atol=1e-5, rtol=0):
        raise ValueError('Serialized pilot replay differs')
    write_npz(output/'predictions.npz', prediction=pred, replay=replay)
    summary = dict(status='complete', fit_rows=len(xfit), inference_rows=len(xquery),
                   input_columns=len(xfit.columns), metrics=metrics,
                   current_invocation_seconds=time.perf_counter()-started,
                   auc=None, sealed_evaluated=False, submission_written=False,
                   candidate_eligibility_decided=False, note=NOTE,
                   artifact_sha256={p.name:fingerprint(p) for p in output.iterdir()})
    write_json(output/'resource_summary.json', summary)
    return summary
