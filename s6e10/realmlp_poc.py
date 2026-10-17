"""One prospectively fixed RealMLP addition; no H/Public-based recipe selection."""
from __future__ import annotations

import gc
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .realmlp_pilot import (RECIPE, check_prediction, fit_preprocessor, partitions,
                           preflight, source_fingerprint as pilot_source, transform)
from .split import make_splits

EXPERIMENT = 'gpu_realmlp_fixed64_submission_poc_v1'
EPOCHS = 64
WEIGHT = .1
BASELINE_SHA = '017130543b7a01375c77817b3b1aac1bf8136c462cf18c976323826eb9f5920c'
NOTE = ('One fixed raw21 RealMLP recipe,64 epochs,seed42,five-member probability mean. '
        'Current59 fixed predictions receive90% and RealMLP10%. No epoch/seed/weight '
        'search or H/Public-based elimination. Five calibration fits share the same '
        'historically inspected H; this is not independent five-fold OOF or a nested '
        'adoption test. H is excluded from all calibration fitting/preprocessing. '
        'The component H AUC is descriptive only; mixed H contribution is audited '
        'separately using saved59 controls. All five final fits use full-train folds, '
        'including sealed rows for fitting only. No sealed score. Submit the single '
        'fixed candidate after artifact audit regardless of descriptive H results; '
        'never replace final59/V18 automatically. No pilot weights or models reused. '
        'This tests an entire new recipe with raw features, not architecture alone.')


def source_fingerprint():
    return hashlib.sha256((pilot_source()+Path(__file__).read_text(encoding='utf-8').replace('\r\n','\n')).encode()).hexdigest()


def member_splits(y):
    split = partitions(y)
    pool = np.sort(np.concatenate([split['fit'], split['inner_valid']]))
    result = {}
    for mode, rows in (('calibration', pool), ('final', np.arange(len(y)))):
        folds, _ = make_splits(np.asarray(y)[rows], 5, 42)
        result[mode] = [rows[fit] for fit, _ in folds]
    return split, result


def baseline_prediction(path, sample):
    if fingerprint(path) != BASELINE_SHA:
        raise ValueError('Expected the exact stage59 probability50 submission CSV')
    frame = pd.read_csv(path)
    if list(frame.columns) != ['id','satisfaction'] or not np.array_equal(frame.id, sample.id):
        raise ValueError('Baseline submission IDs/schema differ')
    pred = frame.satisfaction.to_numpy(dtype=np.float64)
    check_prediction(np.column_stack([1-pred,pred]),len(sample))
    return pred


def find_baseline(root='/kaggle/input'):
    found = [p for p in Path(root).rglob('submission.csv') if fingerprint(p) == BASELINE_SHA]
    if len(found) != 1:
        raise FileNotFoundError('Attach the saved59 Notebook Output containing the exact submission.csv; expected one match')
    return found[0]


def fixed_blend(baseline, members):
    baseline, members = np.asarray(baseline), np.asarray(members)
    if members.shape != (5,len(baseline)):
        raise ValueError('All five final member predictions are required')
    for pred in [baseline, *members]:
        check_prediction(np.column_stack([1-pred,pred]),len(baseline))
    return (1-WEIGHT)*baseline+WEIGHT*members.mean(axis=0,dtype=np.float64)


def fit_member(train, labels, query, fit, folder, identity, budget, test_only_cpu, audit_only=False):
    folder = Path(folder)
    ensure_manifest(folder, identity)
    if (folder/'complete.json').is_file():
        meta = json.loads((folder/'complete.json').read_text(encoding='utf-8'))
        required = {'manifest.json','preprocessing.json','model.pkl','predictions.npz','complete.json'}
        if set(p.name for p in folder.iterdir()) != required or set(meta['artifact_sha256']) != required-{'complete.json'}:
            raise ValueError('Unexpected cached member artifacts')
        if any(fingerprint(folder/n) != sha for n,sha in meta['artifact_sha256'].items()):
            raise ValueError('Corrupt cached member; no refit')
        with np.load(folder/'predictions.npz',allow_pickle=False) as a:
            if not np.array_equal(a['query_ids'],query.id) or not np.array_equal(a['fit_ids'],train.id.iloc[fit]):
                raise ValueError('Cached member IDs differ')
            pred = a['prediction'].copy()
        check_prediction(np.column_stack([1-pred,pred]),len(query))
        return pred
    if set(p.name for p in folder.iterdir()) != {'manifest.json'}:
        raise ValueError('Partial member: stop, never silently overwrite/refit')
    if audit_only:
        return None
    state = fit_preprocessor(train.iloc[fit])
    xfit,cats = transform(train.iloc[fit],state)
    xquery,_ = transform(query,state)
    write_json(folder/'preprocessing.json',state)
    torch,cls,_ = preflight(test_only_cpu)
    recipe = dict(RECIPE,n_epochs=EPOCHS,verbosity=1)
    device = 'cpu' if test_only_cpu else 'cuda:0'
    model = cls(device=device,**recipe)
    tick = time.perf_counter()
    model.fit(xfit,np.asarray(labels)[fit],val_idxs=np.array([],dtype=np.int64),
              cat_col_names=cats,time_to_fit_in_seconds=budget)
    if not test_only_cpu:
        torch.cuda.synchronize()
    fit_seconds = time.perf_counter()-tick
    if not np.isclose(model.cv_alg_interface_.model.progress.epoch_float,EPOCHS,atol=1e-6,rtol=0):
        raise RuntimeError('Incomplete64-epoch member; no completion/CSV')
    if list(model.classes_) != [0,1] or model.cv_alg_interface_.device != device:
        raise ValueError('Model polarity/device differs')
    probabilities = model.predict_proba(xquery)
    check_prediction(probabilities,len(query))
    model.to('cpu')
    with (folder/'model.pkl').open('wb') as handle:
        pickle.dump(model,handle,protocol=5)
    with (folder/'model.pkl').open('rb') as handle:
        replay = pickle.load(handle).predict_proba(xquery.iloc[:8192])
    if not np.allclose(probabilities[:8192],replay,atol=1e-5,rtol=0):
        raise ValueError('Serialized member replay differs')
    pred = probabilities[:,1].astype(np.float64)
    write_npz(folder/'predictions.npz',prediction=pred,fit_ids=train.id.iloc[fit].to_numpy(),query_ids=query.id.to_numpy())
    write_json(folder/'complete.json',dict(fit_seconds=fit_seconds,epochs=EPOCHS,serialized_replay=True,
        artifact_sha256={p.name:fingerprint(p) for p in folder.iterdir()}))
    del model,xfit,xquery,probabilities,replay
    gc.collect()
    if not test_only_cpu:
        torch.cuda.empty_cache()
    return pred


def run_realmlp_poc(data, baseline_csv, output, expected_hashes, *, test_only_cpu=False):
    started = time.perf_counter()
    data,output = Path(data).resolve(),Path(output).resolve()
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Data/output overlap')
    train,test,sample,y,hashes = load_data(data)
    if hashes != expected_hashes:
        raise ValueError('Input hashes differ')
    if test_only_cpu and len(train) > 1000:
        raise ValueError('CPU fixture limited to1000 rows')
    baseline = baseline_prediction(baseline_csv,sample)
    _,_,versions = preflight(test_only_cpu)
    split,members = member_splits(y)
    manifest = dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),
        source_sha256=source_fingerprint(),input_sha256=hashes,baseline_csv_sha256=BASELINE_SHA,
        versions=versions,recipe=dict(RECIPE,n_epochs=EPOCHS,verbosity=1),realmlp_weight=WEIGHT,
        total_budget_seconds=7200,note=NOTE)
    ensure_manifest(output,manifest)
    allowed = {'manifest.json','split.npz','predictions.npz','summary.json','submission.csv'}|{
        f'{mode}_{i}' for mode in ('calibration','final') for i in range(5)}
    if any(p.name not in allowed for p in output.iterdir()):
        raise ValueError('Unexpected run artifact')
    if any((output/name).exists() for name in ('submission.csv','summary.json','predictions.npz')) and any(
            not (output/f'{mode}_{i}'/'complete.json').is_file() for mode in members for i in range(5)):
        raise ValueError('Published output without every completed member; no fitting')
    split_arrays = dict(**split,**{f'{mode}_{i}':fit for mode in members for i,fit in enumerate(members[mode])})
    if (output/'split.npz').exists():
        with np.load(output/'split.npz',allow_pickle=False) as a:
            if set(a.files)!=set(split_arrays) or any(not np.array_equal(a[k],v) for k,v in split_arrays.items()):
                raise ValueError('Stored split differs')
    else:
        write_npz(output/'split.npz',**split_arrays)
    predictions = {'calibration':[],'final':[]}
    identities, cached = {}, {}
    # Inspect every existing cache before spending GPU time on any missing member.
    for mode in predictions:
        query = train.iloc[split['outer_held']] if mode=='calibration' else test
        for i,fit in enumerate(members[mode]):
            key = (mode,i)
            identities[key] = dict(run_manifest_sha256=fingerprint(output/'manifest.json'),mode=mode,member=i,
                fit_indices_sha256=hashlib.sha256(fit.tobytes()).hexdigest(),
                query_ids_sha256=hashlib.sha256(query.id.to_numpy().tobytes()).hexdigest())
            cached[key] = fit_member(train,y,query,fit,output/f'{mode}_{i}',identities[key],900,
                                     test_only_cpu,audit_only=True)
    for mode in predictions:
        query = train.iloc[split['outer_held']] if mode=='calibration' else test
        for i,fit in enumerate(members[mode]):
            folder = output/f'{mode}_{i}'
            if not (folder/'complete.json').is_file() and 7200-(time.perf_counter()-started)<930:
                raise RuntimeError('Budget insufficient before next missing fit; no new CSV')
            pred = cached[(mode,i)]
            if pred is None:
                pred = fit_member(train,y,query,fit,folder,identities[(mode,i)],900,test_only_cpu)
            predictions[mode].append(pred)
            print(f'{mode} member{i+1}/5 complete',flush=True)
    final = fixed_blend(baseline,np.asarray(predictions['final']))
    frame = sample.copy();frame['satisfaction'] = final
    csv = frame.to_csv(index=False,lineterminator='\n').encode('utf-8')
    path = output/'submission.csv'
    if path.exists() and path.read_bytes()!=csv:
        raise ValueError('Existing CSV differs; no overwrite')
    # No CSV is published before every required model passes its serialized replay.
    temp = output/'submission.csv.tmp';temp.write_bytes(csv);temp.replace(path)
    write_npz(output/'predictions.npz',calibration_members=np.asarray(predictions['calibration']),
        calibration_indices=split['outer_held'],test_members=np.asarray(predictions['final']),test_ids=test.id.to_numpy(),
        baseline=baseline,prediction=final)
    summary = dict(status='complete',epochs=EPOCHS,members_per_phase=5,
        component_h_auc=float(roc_auc_score(y.iloc[split['outer_held']],np.mean(predictions['calibration'],axis=0))),
        component_h_scope='historically inspected commonH; descriptive, no candidate selection',
        submission_rows=len(sample),submission_sha256=fingerprint(path),sealed_evaluated=False,
        final_pair_changed=False,realmlp_weight=WEIGHT,current_invocation_seconds=time.perf_counter()-started,note=NOTE,
        artifact_sha256={p.relative_to(output).as_posix():fingerprint(p) for p in output.rglob('*') if p.is_file() and p.name!='summary.json'})
    write_json(output/'summary.json',summary)
    return summary
