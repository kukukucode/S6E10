"""Official TabICLv2 resource-only context pilot; no accuracy evaluation."""
import gc
import hashlib
import importlib.metadata as md
import platform
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from . import realmlp_short_recipe as base
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import NUMERIC, CATEGORICAL, fingerprint
from .data import load_data

EXPERIMENT='gpu_tabiclv2_resource_pilot79_v1'
MODULES=(*base.MODULES,'tabicl_resource.py')
DEPENDENCIES={'tabicl':'2.2.0','einops':'0.8.1','huggingface-hub':'0.36.0','psutil':'7.1.0',
              'fsspec':'2025.9.0','tqdm':'4.67.1','filelock':'3.20.0','PyYAML':'6.0.3',
              'requests':'2.32.5','urllib3':'2.5.0','charset-normalizer':'3.4.4','idna':'3.11','certifi':'2025.10.5'}
WHEEL_SHA='c80b8ec2719be26bc0bf1dd758a2361f58019d8f7877038b785529a425789ce4'
CHECKPOINT='tabicl-classifier-v2-20260212.ckpt'
CHECKPOINT_URL=f'https://huggingface.co/jingang/TabICL/resolve/main/{CHECKPOINT}'
CHECKPOINT_SHA='bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
RECIPE=dict(context_rows=16384,query_rows=1024,n_estimators=2,batch_size=1,kv_cache=True,
    norm_methods=['none','power'],feat_shuffle_method='latin',class_shuffle_method='shift',
    softmax_temperature=.9,average_logits=True,outlier_threshold=4.,random_state=42,n_jobs=4,
    use_amp=True,use_fa3=False,offload_mode='cpu',budget_seconds=1800,replay_atol=1e-5,replay_rtol=0)


def source_fingerprint():
    h=hashlib.sha256()
    for name in MODULES:
        h.update(name.encode());h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n','\n').encode())
    return h.hexdigest()


def pilot_rows(y,fixture=False):
    scope=base.layout(y)['calibration_0']
    context,left=train_test_split(scope,train_size=64 if fixture else 16384,random_state=42,stratify=np.asarray(y)[scope])
    query,_=train_test_split(left,train_size=16 if fixture else 1024,random_state=1042,stratify=np.asarray(y)[left])
    return np.sort(context),np.sort(query)


def fit_state(frame):
    return dict(numeric=list(NUMERIC),categorical=list(CATEGORICAL),numeric_imputation=0.,unknown_category=0,
                vocabularies={c:sorted(frame[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL})


def transform(frame,state):
    a=np.empty((len(frame),21),np.float32)
    for j,c in enumerate(NUMERIC):a[:,j]=base.numeric_values(frame,c)
    for j,c in enumerate(CATEGORICAL):
        a[:,len(NUMERIC)+j]=frame[c].map({v:k+1 for k,v in enumerate(state['vocabularies'][c])}).fillna(0).to_numpy(np.float32)
    if not np.isfinite(a).all():raise ValueError('Nonfinite TabICL features')
    return a


def checked_checkpoint(path):
    path=Path(path)
    if not path.is_file() or fingerprint(path)!=CHECKPOINT_SHA:raise ValueError('Official checkpoint hash differs')
    return path


def download_checkpoint(folder):
    path=Path(folder)/CHECKPOINT
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():urllib.request.urlretrieve(CHECKPOINT_URL,path)
    return checked_checkpoint(path)


def parameters(path,fixture=False):
    return {k:RECIPE[k] for k in ('batch_size','kv_cache','norm_methods','feat_shuffle_method','class_shuffle_method',
        'softmax_temperature','average_logits','outlier_threshold','random_state','n_jobs','use_fa3','offload_mode')} | dict(
        n_estimators=1 if fixture else 2,use_amp=False if fixture else True,device='cpu' if fixture else 'cuda:0',
        model_path=str(path),allow_auto_download=False,checkpoint_version=CHECKPOINT,verbose=False)


def validate_plan(plan):
    expected=dict(experiment=EXPERIMENT,source_sha256=source_fingerprint(),recipe=RECIPE,dependencies=DEPENDENCIES,
                  wheel_sha256=WHEEL_SHA,checkpoint_sha256=CHECKPOINT_SHA,accuracy_evaluated=False,maximum_submissions=0)
    if any(plan.get(k)!=v for k,v in expected.items()):raise ValueError('Frozen79 plan/source differs')


def run(data,output,plan,checkpoint,*,test_only_cpu=False):
    import torch
    from tabicl import TabICLClassifier
    started=time.perf_counter();validate_plan(plan);checkpoint=checked_checkpoint(checkpoint)
    versions={n:md.version(n) for n in DEPENDENCIES}
    if versions!=DEPENDENCIES:raise ValueError('TabICL dependency pins differ')
    if not test_only_cpu and not torch.cuda.is_available():raise RuntimeError('CUDA required; no fallback')
    torch.set_num_threads(4);torch.manual_seed(42)
    if not test_only_cpu:
        torch.cuda.set_device(0);torch.cuda.manual_seed_all(42);torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    versions.update(torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),
                    numpy=np.__version__,sklearn=md.version('scikit-learn'))
    data,output=Path(data).resolve(),Path(output).resolve()
    if data==output or data in output.parents or output in data.parents:raise ValueError('Data/output overlap')
    if output.exists() and any(output.iterdir()):raise ValueError('Partial/existing79 output; no resume')
    train,test,_,y,hashes=load_data(data)
    if hashes!=plan['input_sha256'] or (test_only_cpu and len(train)>1000):raise ValueError('Input/CPU fixture boundary differs')
    context,query=pilot_rows(y,test_only_cpu)
    if plan['row_sha256']!={k:base.array_hash(v) for k,v in [('context',context),('query',query)]}:raise ValueError('Pilot row hashes differ')
    split=base.layout(y)
    if any(np.intersect1d(np.r_[context,query],split[k]).size for k in ('historical_h','sealed')) or np.intersect1d(context,query).size:
        raise ValueError('Pilot H/sealed/context/query overlap')
    ensure_manifest(output,dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),plan=plan,versions=versions))
    deadline=started+RECIPE['budget_seconds']
    def budget():
        if time.perf_counter()>=deadline:raise TimeoutError('TabICL resource pilot time budget exceeded')
    try:
        state=fit_state(train.iloc[context]);write_json(output/'preprocessing.json',state)
        xf,xq=transform(train.iloc[context],state),transform(train.iloc[query],state)
        labels=y.iloc[context].to_numpy()
        write_npz(output/'inputs.npz',context_indices=context,context_ids=train.id.iloc[context].to_numpy(),
                  query_indices=query,query_ids=train.id.iloc[query].to_numpy(),context_features=xf,query_features=xq,context_y=labels)
        model=TabICLClassifier(**parameters(checkpoint,test_only_cpu))
        t=time.perf_counter();model.fit(xf,labels)
        if not test_only_cpu:torch.cuda.synchronize()
        fit_seconds=time.perf_counter()-t;budget()
        if model.device_.type!=('cpu' if test_only_cpu else 'cuda') or model.model_kv_cache_ is None:
            raise RuntimeError('TabICL device/cache fallback')
        t=time.perf_counter();prediction=model.predict_proba(xq)
        if not test_only_cpu:torch.cuda.synchronize()
        query_seconds=time.perf_counter()-t;budget()
        if prediction.shape!=(len(query),2) or list(model.classes_)!=[0,1] or not np.isfinite(prediction).all():
            raise ValueError('Invalid TabICL probability/polarity')
        base.probability(prediction[:,1],len(query))
        model.save(output/'context.pkl',save_model_weights=False,save_training_data=True,save_kv_cache=True)
        params=model.get_params(deep=False)
        del model;gc.collect()
        if not test_only_cpu:torch.cuda.empty_cache()
        restored=TabICLClassifier.load(output/'context.pkl',device='cpu' if test_only_cpu else 'cuda:0')
        replay=restored.predict_proba(xq)
        if not np.allclose(prediction,replay,atol=1e-5,rtol=0):raise ValueError('TabICL saved-cache replay differs')
        budget();write_npz(output/'predictions.npz',prediction=prediction,replay=replay)
        total_query_rows=5*(len(split['historical_h'])+len(test))
        summary=dict(status='complete_resource_only',context_rows=len(context),query_rows=len(query),
            estimators=params['n_estimators'],fit_seconds=fit_seconds,query_seconds=query_seconds,
            projected_ten_scope_query_seconds=query_seconds*total_query_rows/len(query),
            projected_ten_scope_fit_seconds=10*fit_seconds,
            projection_is_measurement_not_guarantee=True,accuracy_evaluated=False,submission_written=False,
            sealed_evaluated=False,final_pair_changed=False,checkpoint_sha256=CHECKPOINT_SHA,
            replay_max_absolute_error=float(np.max(abs(prediction-replay))),resolved_parameters=params,
            peak_allocated_bytes=None if test_only_cpu else torch.cuda.max_memory_allocated(),
            pipeline_seconds=time.perf_counter()-started,
            artifact_sha256={p.name:fingerprint(p) for p in output.iterdir()})
        write_json(output/'summary.json',summary)
        return summary
    except Exception as exc:
        write_json(output/'failure.json',dict(status='failed',error_type=type(exc).__name__,message=str(exc)))
        raise
