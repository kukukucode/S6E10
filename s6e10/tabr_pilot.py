"""Resource-only TabR pilot: fit-local raw features, self-excluded labeled memory."""
import hashlib
import importlib.metadata as md
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import CATEGORICAL, NUMERIC, fingerprint
from .data import load_data
from .tabr_model import make_model

EXPERIMENT = 'gpu_tabr_resource_pilot_v1'
UPSTREAM = '17baa9082506f8e7a0f8d11bb1e08212926a1507'
RECIPE = dict(seed=42, fit_rows=16384, query_rows=2048, epochs=3,
              d_main=128, context_size=32, batch_size=256, encoding_batch_size=2048,
              search_block=4096, dropout=.1, context_dropout=.1,
              learning_rate=.0003, weight_decay=.0001)
NOTE = ('One fixed3epoch binary TabR resource pilot; raw21 predictors with fit-only '
        'median/standardization/missing flags and categorical OHE. Exact blocked Torch '
        'search replaces upstream Faiss, no numerical embeddings, one encoder/predictor '
        'block. All16384 memory rows are fitting rows; selfIDs are excluded even in training. '
        'Fit/query are disjoint subsets of saved59-equivalent deeper tune partitions; '
        'historicalH/sealed/test excluded from preprocessing, training and memory. '
        'No held labels reach training, no AUC or candidate selection, CSV or submission. '
        'Pilot weights cannot enter a performance experiment. CUDA0 FP32 required, no '
        'CPU fallback; CPU fixtures are distinct and limited to1000 competition rows. '
        '900s budget checked before each minibatch; not a hard interrupt of an ongoing step. '
        'Existing/partial output stops rather than implicitly retraining. GPU cost unmeasured.')


def source_fingerprint():
    h = hashlib.sha256()
    for name in ('audit.py','artifacts.py','data.py','tabr_model.py','tabr_pilot.py'):
        h.update(name.encode());h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def partitions(y):
    dev,sealed = train_test_split(np.arange(len(y)),test_size=.2,random_state=3407,stratify=y)
    dev,sealed = np.sort(dev),np.sort(sealed)
    pool,held = train_test_split(dev,test_size=.2,random_state=104734,stratify=y.iloc[dev])
    pool,held = np.sort(pool),np.sort(held)
    fit,valid = train_test_split(pool,test_size=.2,random_state=104735,stratify=y.iloc[pool])
    rng = np.random.default_rng(42)
    fit = np.sort(rng.choice(np.sort(fit),size=min(RECIPE['fit_rows'],len(fit)),replace=False))
    query = np.sort(valid)[:RECIPE['query_rows']]
    if len(fit) <= RECIPE['context_size'] or not len(query):
        raise ValueError('Pilot needs more fitting rows than context size')
    if any(np.intersect1d(fit,a).size for a in (query,held,sealed)):
        raise ValueError('Held rows in fitting memory')
    return dict(fit=fit,query=query,historical_h=held,sealed=sealed)


def fit_preprocessor(fit):
    state = dict(medians={},means={},scales={},vocabularies={})
    for c in NUMERIC:
        x = fit[c].to_numpy(dtype=np.float64)
        if np.isinf(x).any():raise ValueError('Infinite predictor')
        median = float(np.nanmedian(x)) if np.isfinite(x).any() else 0.
        x = np.where(np.isnan(x),median,x)
        state['medians'][c] = median;state['means'][c] = float(x.mean())
        state['scales'][c] = float(x.std()) if x.std()>0 else 1.
    for c in CATEGORICAL:
        state['vocabularies'][c] = sorted(fit[c].dropna().astype(str).unique().tolist())
    return state


def transform(frame,state):
    columns = []
    for c in NUMERIC:
        x = frame[c].to_numpy(dtype=np.float64)
        if np.isinf(x).any():raise ValueError('Infinite predictor')
        columns.extend([((np.where(np.isnan(x),state['medians'][c],x)-state['means'][c])/state['scales'][c]), np.isnan(x)])
    for c in CATEGORICAL:
        vocab = state['vocabularies'][c]
        codes = pd.Index(vocab).get_indexer(frame[c].astype('string').fillna('').to_numpy())+1
        codes[frame[c].isna().to_numpy()] = 0
        columns.extend((codes==i) for i in range(len(vocab)+1))
    matrix = np.column_stack(columns).astype(np.float32)
    if not np.isfinite(matrix).all():raise ValueError('Invalid transformed predictors')
    return matrix


def preflight(test_only_cpu=False):
    import torch
    if not test_only_cpu and not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(4);torch.manual_seed(42)
    device = 'cpu' if test_only_cpu else 'cuda:0'
    if not test_only_cpu:
        torch.cuda.set_device(0);torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    versions=dict(python=platform.python_version(),platform=platform.system(),numpy=np.__version__,
        pandas=pd.__version__,sklearn=md.version('scikit-learn'),torch=torch.__version__,cuda=torch.version.cuda)
    compute=dict(device=device,name=platform.processor() if test_only_cpu else torch.cuda.get_device_name(0),
        total_memory_bytes=None if test_only_cpu else torch.cuda.get_device_properties(0).total_memory)
    return torch,device,versions,compute


def train_fixed(x,y,query,fit_ids,query_ids,output,*,test_only_cpu=False,budget=900):
    if not np.isin(np.asarray(y),[0,1]).all():raise ValueError('Binary fitting labels required')
    torch,device,versions,compute=preflight(test_only_cpu)
    if not test_only_cpu:
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    def sync():
        if not test_only_cpu:torch.cuda.synchronize()
    model=make_model(x.shape[1],RECIPE).to(device)
    memory=torch.as_tensor(x,device=device);labels=torch.as_tensor(np.array(y,copy=True),dtype=torch.long,device=device)
    mids=torch.as_tensor(np.array(fit_ids,copy=True),dtype=torch.long,device=device)
    q=torch.as_tensor(query,device=device);qids=torch.as_tensor(np.array(query_ids,copy=True),dtype=torch.long,device=device)
    if np.intersect1d(fit_ids,query_ids).size:raise ValueError('Held query in memory')
    optimizer=torch.optim.AdamW(model.parameters(),lr=RECIPE['learning_rate'],weight_decay=RECIPE['weight_decay'])
    generator=torch.Generator().manual_seed(42)
    begin=time.perf_counter();steps=0
    for epoch in range(RECIPE['epochs']):
        model.train()
        for batch in torch.randperm(len(x),generator=generator).split(RECIPE['batch_size']):
            if time.perf_counter()-begin >= budget:
                write_json(output/'progress.json',dict(status='resource_budget_stop',completed_epochs=epoch,steps=steps))
                raise RuntimeError('Resource budget exhausted; incomplete output; no implicit resume')
            batch=batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(memory[batch],memory,labels,mids[batch],mids)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels[batch].float())
            if not torch.isfinite(loss):raise ValueError('Nonfinite fitting loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite gradients')
            optimizer.step();steps+=1
        sync();print(f'TabR epoch {epoch+1}/{RECIPE["epochs"]}: {time.perf_counter()-begin:.1f}s',flush=True)
    sync();fit_seconds=time.perf_counter()-begin
    def predict(net):
        net.eval();sync();tick=time.perf_counter()
        with torch.no_grad():keys=net.memory_keys(memory)
        sync();encoding_seconds=time.perf_counter()-tick;tick=time.perf_counter()
        preds=[]
        with torch.no_grad():
            for start in range(0,len(q),RECIPE['batch_size']):
                preds.append(net(q[start:start+RECIPE['batch_size']],memory,labels,qids[start:start+RECIPE['batch_size']],mids,keys).sigmoid().cpu().numpy())
        sync()
        return np.concatenate(preds),encoding_seconds,time.perf_counter()-tick
    pred,encode_seconds,infer_seconds=predict(model)
    checkpoint=output/'pilot_model.pt'
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},checkpoint)
    loaded=make_model(x.shape[1],RECIPE).to(device)
    loaded.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    replay,_,_=predict(loaded)
    if not np.isfinite(pred).all() or ((pred<0)|(pred>1)).any() or not np.allclose(pred,replay,atol=1e-5,rtol=0):
        raise ValueError('Serialized same-device replay differs')
    metrics=dict(fit_seconds=fit_seconds,memory_encoding_seconds=encode_seconds,inference_seconds=infer_seconds,
        steps=steps,epochs=RECIPE['epochs'],parameter_count=sum(p.numel() for p in model.parameters()),
        peak_allocated_bytes=None if test_only_cpu else torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=None if test_only_cpu else torch.cuda.max_memory_reserved(),
        replay_max_absolute_error=float(np.max(abs(pred-replay))),versions=versions,compute=compute)
    return pred,replay,metrics


def run(data,output,plan,*,test_only_cpu=False):
    data,output=Path(data).resolve(),Path(output).resolve()
    if data==output or data in output.parents or output in data.parents:raise ValueError('Input/output overlap')
    if output.exists() and any(output.iterdir()):raise ValueError('Existing/partial pilot; audit separately; no refitting')
    if (plan['source_sha256']!=source_fingerprint() or plan['recipe']!=RECIPE or plan['experiment']!=EXPERIMENT
            or plan['upstream_commit']!=UPSTREAM or plan['budget_seconds']!=900):
        raise ValueError('Frozen source/recipe differs')
    train,_,_,y,hashes=load_data(data)
    if hashes!=plan['input_sha256']:raise ValueError('Input hashes differ')
    if test_only_cpu and len(train)>1000:raise ValueError('CPU fixture limited to1000 rows')
    split=partitions(y)
    _,_,versions,compute=preflight(test_only_cpu)
    manifest=dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),plan=plan,
        source_sha256=source_fingerprint(),versions=versions,compute=compute,note=NOTE)
    ensure_manifest(output,manifest)
    write_npz(output/'split.npz',**split,fit_ids=train.id.iloc[split['fit']].to_numpy(),query_ids=train.id.iloc[split['query']].to_numpy())
    state=fit_preprocessor(train.iloc[split['fit']]);write_json(output/'preprocessing.json',state)
    x=transform(train.iloc[split['fit']],state);q=transform(train.iloc[split['query']],state)
    pred,replay,metrics=train_fixed(x,y.iloc[split['fit']],q,train.id.iloc[split['fit']].to_numpy(),
        train.id.iloc[split['query']].to_numpy(),output,test_only_cpu=test_only_cpu,budget=plan['budget_seconds'])
    write_npz(output/'predictions.npz',predictions=pred,replay=replay,query_ids=train.id.iloc[split['query']].to_numpy())
    result=dict(status='complete',source_sha256=source_fingerprint(),fit_rows=len(x),memory_rows=len(x),query_rows=len(q),input_columns=x.shape[1],
        metrics=metrics,auc=None,submission_written=False,sealed_evaluated=False,candidate_eligibility_decided=False,
        note=NOTE,artifact_sha256={p.name:fingerprint(p) for p in output.iterdir()})
    write_json(output/'resource_summary.json',result)
    return result
