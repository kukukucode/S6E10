"""GPU-only fixed-epoch TabM resource pilot; CPU permitted only for small test fixtures."""
import gc
import hashlib
import json
import time
from dataclasses import asdict,dataclass
from pathlib import Path

import numpy as np

from .artifacts import ensure_manifest,write_json,write_npz
from .audit import fingerprint
from .data import load_data
from .nested import SelectionProtocol,inner_split,runtime_versions,sealed_split
from .seed_comparison import source_fingerprint as base_source
from .split import make_splits
from .tabm_features import FEATURE_RECIPE,prepare_tabm_pair

EXPERIMENT='gpu_tabm_resource_pilot_v1'
ARCHITECTURE=dict(k=32,d_block=512,n_blocks=2,dropout=.1,arch_type='tabm',
                  embedding_dim=16,bins=48,embedding_version='B')
OPTIMIZER=dict(type='AdamW',learning_rate=.002,weight_decay=.0003,gradient_clip=1.)
NOTE=('Resource-only TabM pilot on outer0 development inner fit. Every feature/TE prior/normalizer/'
      'vocabulary/PLE bin is fit-local; sealed, inner validation and final test never enter fitting. '
      'Three prescribed epochs measure support, loss, memory and timing, never candidate eligibility. '
      'No AUC, outer scoring, round tuning, test prediction or submission; no automatic CPU fallback. '
      'A complete pilot can be byte-audited without retraining; incomplete runs stop. Pilot models '
      'are not reused as fitting caches in a later comparison. CPU is a separate small-fixture test identity.')


@dataclass(frozen=True)
class TabMPilotConfig:
    seed:int=42
    n_splits:int=5
    fold:int=0
    epochs:int=3
    batch_size:int=2048
    inference_batch_size:int=4096
    prediction_rows:int=8192
    threads:int=4
    device:str='cuda:0'
    test_only_cpu:bool=False

    def __post_init__(self):
        integers=('seed','n_splits','fold','epochs','batch_size','inference_batch_size','prediction_rows','threads')
        if any(type(getattr(self,k)) is not int for k in integers):raise ValueError('Integer pilot settings required')
        if self.seed!=42 or self.n_splits<2 or not 0<=self.fold<self.n_splits or min(
                self.epochs,self.batch_size,self.inference_batch_size,self.prediction_rows,self.threads)<1:
            raise ValueError('Invalid fixed pilot configuration')
        if type(self.test_only_cpu) is not bool or self.device not in ('cuda:0','cpu') or (self.device=='cpu')!=self.test_only_cpu:
            raise ValueError('GPU required; CPU only with explicit small-fixture test identity')


def source_fingerprint():
    h=hashlib.sha256(base_source().encode())
    root=Path(__file__).parent
    for name in ('tabm_features.py','tabm_pilot.py','_tabm_vendor/tabm.py',
                 '_tabm_vendor/__init__.py','_tabm_vendor/rtdl_num_embeddings.py','_tabm_vendor/PROVENANCE.json',
                 '_tabm_vendor/LICENSE.tabm','_tabm_vendor/LICENSE.rtdl'):
        h.update(name.encode());h.update((root/name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def torch_preflight(config):
    import torch
    from ._tabm_vendor import tabm,rtdl_num_embeddings
    vendor=Path(__file__).parent/'_tabm_vendor'
    provenance=json.loads((vendor/'PROVENANCE.json').read_text())
    for module in (tabm,rtdl_num_embeddings):
        name=Path(module.__file__).stem
        if (module.__version__!=provenance[name]['version']
                or fingerprint(vendor/f'{name}.py')!=provenance[name]['vendored_sha256']):
            raise ValueError('Pinned vendor identity differs')
    version=tuple(int(v) for v in torch.__version__.split('+')[0].split('.')[:2])
    if not (2,3)<=version<(3,0):raise RuntimeError('PyTorch2.3..<3 required for frozen AMP API')
    if config.device!='cpu' and not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    gpu=config.device!='cpu'
    if gpu:
        torch.cuda.set_device(0);torch.cuda.manual_seed_all(config.seed)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    return torch,tabm,rtdl_num_embeddings,dict(device=config.device,amp='float16' if gpu else 'disabled',
        cuda_version=torch.version.cuda,gpu_count=torch.cuda.device_count() if gpu else 0,
        gpu_name=torch.cuda.get_device_name(0) if gpu else None,
        gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory if gpu else None,
        deterministic_gpu=False if gpu else None),dict(
        runtime_versions(),torch=torch.__version__,tabm=tabm.__version__,rtdl_num_embeddings=rtdl_num_embeddings.__version__)


def train_resource(processor,fit_arrays,valid_arrays,fit_y,config,torch,tabm,embeddings):
    tick=time.perf_counter();gpu=config.device!='cpu';device=torch.device(config.device)
    if gpu:torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    xf,cf=(torch.from_numpy(x).to(device) for x in fit_arrays)
    xv,cv=(torch.from_numpy(x).to(device) for x in valid_arrays)
    y=torch.as_tensor(np.asarray(fit_y,dtype=np.float32),device=device)
    # Bins are built from the current fit only; never validation or target-directed trees.
    bins=embeddings.compute_bins(xf,n_bins=min(ARCHITECTURE['bins'],len(xf)-1))
    numeric=embeddings.PiecewiseLinearEmbeddings(bins,d_embedding=ARCHITECTURE['embedding_dim'],
        activation=False,version=ARCHITECTURE['embedding_version'])
    model=tabm.TabM.make(n_num_features=xf.shape[1],cat_cardinalities=processor.cardinalities,
        num_embeddings=numeric,d_out=1,**{k:ARCHITECTURE[k] for k in ('k','d_block','n_blocks','dropout','arch_type')}).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=OPTIMIZER['learning_rate'],weight_decay=OPTIMIZER['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=gpu)
    generator=torch.Generator(device=device).manual_seed(config.seed)
    if gpu:torch.cuda.synchronize()
    epoch_metrics=[]
    for epoch in range(config.epochs):
        begin=time.perf_counter();model.train();total=0.;seen=0;steps=0;skipped=0
        order=torch.randperm(len(xf),generator=generator,device=device)
        for indices in order.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=gpu):
                logits=model(xf[indices],cf[indices] if cf.shape[1] else None).squeeze(-1)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y[indices,None].expand_as(logits))
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            old_scale=scaler.get_scale();scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),OPTIMIZER['gradient_clip'],error_if_nonfinite=not gpu)
            scaler.step(optimizer);scaler.update()
            skipped+=int(scaler.get_scale()<old_scale);steps+=1
            total+=float(loss.detach())*len(indices);seen+=len(indices)
        if gpu:torch.cuda.synchronize()
        if skipped==steps:raise ValueError('All optimizer updates skipped')
        measured=dict(epoch=epoch+1,mean_training_loss=total/seen,seconds=time.perf_counter()-begin,
                      batches=steps,skipped_updates=skipped)
        epoch_metrics.append(measured);print(f'Pilot epoch {epoch+1}: {measured}',flush=True)
    model.eval();predictions=[];begin=time.perf_counter()
    with torch.inference_mode():
        for i in range(0,len(xv),config.inference_batch_size):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=gpu):
                logits=model(xv[i:i+config.inference_batch_size],cv[i:i+config.inference_batch_size] if cv.shape[1] else None)
            predictions.append(torch.sigmoid(logits.float().squeeze(-1)).mean(dim=1).cpu().numpy())
    if gpu:torch.cuda.synchronize()
    prediction=np.concatenate(predictions).astype(np.float64)
    if not np.isfinite(prediction).all() or ((prediction<0)|(prediction>1)).any():raise ValueError('Invalid pilot probabilities')
    metrics=dict(epochs=epoch_metrics,inference_seconds=time.perf_counter()-begin,
        resource_processing_seconds=time.perf_counter()-tick,parameter_count=sum(p.numel() for p in model.parameters()),
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved() if gpu else None)
    weights={k:v.detach().cpu() for k,v in model.state_dict().items()}
    if any(not torch.isfinite(v).all() for v in weights.values()):raise ValueError('Nonfinite trained weights')
    del model,optimizer,xf,cf,xv,cv,y;gc.collect()
    if gpu:torch.cuda.empty_cache()
    return prediction,weights,metrics


def check_arrays(path,expected):
    with np.load(path,allow_pickle=False) as stored:
        if set(stored.files)!=set(expected) or any(not np.array_equal(stored[k],v) for k,v in expected.items()):
            raise ValueError(f'{path.name}: pilot arrays differ')


def check_resource_summary(summary,config,fit_rows,inference_rows):
    expected={'status','manifest_sha256','fit_rows','inference_rows','numeric_features','category_cardinalities',
        'preprocessing_seconds','epochs','inference_seconds','resource_processing_seconds','parameter_count',
        'peak_allocated_bytes','peak_reserved_bytes','current_invocation_seconds','candidate_eligibility_decided',
        'auc','sealed_evaluated','submission_written','note','artifact_sha256'}
    if (set(summary)!=expected or summary['fit_rows']!=fit_rows or summary['inference_rows']!=inference_rows
            or summary['auc'] is not None or summary['note']!=NOTE or len(summary['epochs'])!=config.epochs
            or type(summary['numeric_features']) is not int or summary['numeric_features']<1
            or type(summary['parameter_count']) is not int or summary['parameter_count']<1
            or not isinstance(summary['category_cardinalities'],list)
            or any(type(c) is not int or c<1 for c in summary['category_cardinalities'])):
        raise ValueError('Pilot summary schema/resource dimensions differ')
    def positive(value):
        return type(value) in (float,int) and np.isfinite(value) and value>0
    timings=('preprocessing_seconds','inference_seconds','resource_processing_seconds','current_invocation_seconds')
    if any(not positive(summary[k]) for k in timings):raise ValueError('Invalid pilot duration')
    if summary['resource_processing_seconds']<summary['inference_seconds']:raise ValueError('Pilot timing inconsistency')
    for i,epoch in enumerate(summary['epochs']):
        if (set(epoch)!={'epoch','mean_training_loss','seconds','batches','skipped_updates'} or epoch['epoch']!=i+1
                or not positive(epoch['mean_training_loss']) or not positive(epoch['seconds'])
                or epoch['batches']!=(fit_rows+config.batch_size-1)//config.batch_size
                or type(epoch['skipped_updates']) is not int or not 0<=epoch['skipped_updates']<epoch['batches']):
            raise ValueError('Invalid pilot epoch record')
    allocated,reserved=summary['peak_allocated_bytes'],summary['peak_reserved_bytes']
    if config.test_only_cpu:
        if allocated is not None or reserved is not None:raise ValueError('CPU cannot claim GPU memory measurements')
    elif type(allocated) is not int or type(reserved) is not int or not 0<allocated<=reserved:
        raise ValueError('Invalid measured GPU memory')


def check_preprocessing(output,summary,fit_rows):
    meta=json.loads((output/'preprocessing.json').read_text())
    if (set(meta)!={'seed','columns','numeric','categorical','vocabularies','cardinalities','recipe'}
            or meta['recipe']!=FEATURE_RECIPE or meta['cardinalities']!=summary['category_cardinalities']
            or set(meta['columns'])!=set(meta['numeric'])|set(meta['categorical'])
            or len(meta['columns'])!=len(set(meta['columns']))
            or set(meta['vocabularies'])!=set(meta['categorical'])):
        raise ValueError('Invalid preprocessing metadata')
    for column,size in zip(meta['categorical'],meta['cardinalities']):
        vocabulary=meta['vocabularies'][column]
        if size!=len(vocabulary)+1 or vocabulary!=sorted(set(vocabulary)):
            raise ValueError('Invalid fit vocabulary')
    with np.load(output/'preprocessing.npz',allow_pickle=False) as a:
        n=len(meta['numeric']);width=summary['numeric_features'];quantiles=min(1000,fit_rows)
        if (set(a.files)!={'medians','mask','quantiles','references'}
                or a['medians'].dtype!=np.float64 or a['medians'].shape!=(n,)
                or a['mask'].dtype!=np.bool_ or a['mask'].shape!=(2*n,) or a['mask'].sum()!=width
                or a['quantiles'].shape!=(quantiles,width) or a['references'].shape!=(quantiles,)
                or any(not np.isfinite(a[k]).all() for k in ('medians','quantiles','references'))
                or (np.diff(a['quantiles'],axis=0)<0).any()
                or not np.array_equal(a['references'],np.linspace(0,1,quantiles))):
            raise ValueError('Invalid fit normalization state')


def run_tabm_pilot(data,output,config=None,protocol=None,expected_hashes=None):
    started=time.perf_counter();config=config or TabMPilotConfig();protocol=protocol or SelectionProtocol()
    data,output=Path(data).resolve(),Path(output).resolve()
    if data==output or data in output.parents or output in data.parents:raise ValueError('Input and output must be separate')
    torch,tabm,embeddings,compute,versions=torch_preflight(config)
    train,test,_,y,hashes=load_data(data)
    if expected_hashes is not None and hashes!=expected_hashes:raise ValueError('Competition hashes differ; no fitting')
    if config.test_only_cpu and len(train)>1000:raise ValueError('CPU identity only permits small test fixtures')
    dev,sealed=sealed_split(y,protocol);development=train.iloc[dev].reset_index(drop=True);labels=y.iloc[dev].reset_index(drop=True)
    splits,fold_id=make_splits(labels,config.n_splits,protocol.outer_seed)
    fit,valid=inner_split(splits[config.fold][0],labels,config.fold,protocol)
    held=splits[config.fold][1];sample=valid[:config.prediction_rows]
    split_arrays=dict(train_ids=train.id.to_numpy(),development=dev,sealed=sealed,development_fold_id=fold_id,
        inner_fit=fit,inner_valid=valid,outer_held=held,inference_indices=sample)
    manifest=dict(schema_version=1,experiment=EXPERIMENT,source_sha256=source_fingerprint(),input_sha256=hashes,
        config=asdict(config),protocol=protocol.to_dict(),architecture=ARCHITECTURE,optimizer=OPTIMIZER,
        versions=versions,compute=compute,feature_recipe=FEATURE_RECIPE,
        split_sha256=hashlib.sha256(b''.join(v.tobytes() for v in split_arrays.values())).hexdigest(),
        candidate_eligibility_decided=False,sealed_evaluated=False,submission_written=False,note=NOTE)
    ensure_manifest(output,manifest)
    allowed={'manifest.json','split.npz','preprocessing.json','preprocessing.npz','model.pt','predictions.npz','resource_summary.json'}
    if any(p.name not in allowed or not p.is_file() or p.is_symlink() for p in output.iterdir()):raise ValueError('Unexpected pilot files')
    if (output/'resource_summary.json').exists():
        summary=json.loads((output/'resource_summary.json').read_text())
        check_resource_summary(summary,config,len(fit),len(sample))
        if (set(p.name for p in output.iterdir())!=allowed or summary.get('manifest_sha256')!=fingerprint(output/'manifest.json')
                or summary.get('status')!='complete' or summary.get('candidate_eligibility_decided') is not False
                or summary.get('sealed_evaluated') is not False or summary.get('submission_written') is not False
                or set(summary['artifact_sha256'])!=allowed-{'resource_summary.json'}
                or any(summary['artifact_sha256'].get(n)!=fingerprint(output/n) for n in allowed-{'resource_summary.json'})):
            raise ValueError('Incomplete/corrupt published pilot; no retraining')
        check_arrays(output/'split.npz',split_arrays)
        check_preprocessing(output,summary,len(fit))
        with np.load(output/'predictions.npz',allow_pickle=False) as a:
            if set(a.files)!={'indices','ids','predictions'} or not np.array_equal(a['indices'],sample) or not np.array_equal(a['ids'],development.id.iloc[sample]):
                raise ValueError('Pilot inference row identity differs')
            p=a['predictions']
            if p.dtype!=np.float64 or p.shape!=(len(sample),) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid saved pilot probabilities')
        state=torch.load(output/'model.pt',map_location='cpu',weights_only=True)
        if not isinstance(state,dict) or not state or any(not isinstance(v,torch.Tensor) or not torch.isfinite(v).all() for v in state.values()):
            raise ValueError('Invalid pilot weights')
        print('Complete pilot byte audit PASS; no retraining.',flush=True);return summary
    if any(p.name!='manifest.json' for p in output.iterdir()):raise ValueError('Interrupted pilot; inspect before a new run, no implicit refit')
    write_npz(output/'split.npz',**split_arrays)
    tick=time.perf_counter()
    processor,fit_arrays,valid_arrays=prepare_tabm_pair(development.iloc[fit],development.iloc[sample],labels.iloc[fit],config.seed+config.fold)
    preprocessing_seconds=time.perf_counter()-tick;meta,arrays=processor.state()
    write_json(output/'preprocessing.json',meta);write_npz(output/'preprocessing.npz',**arrays)
    prediction,weights,metrics=train_resource(processor,fit_arrays,valid_arrays,labels.iloc[fit],config,torch,tabm,embeddings)
    temporary=output/'model.pt.tmp';torch.save(weights,temporary);temporary.replace(output/'model.pt')
    write_npz(output/'predictions.npz',indices=sample,ids=development.id.iloc[sample].to_numpy(),predictions=prediction)
    summary=dict(status='complete',manifest_sha256=fingerprint(output/'manifest.json'),fit_rows=len(fit),
        inference_rows=len(sample),numeric_features=fit_arrays[0].shape[1],category_cardinalities=processor.cardinalities,
        preprocessing_seconds=preprocessing_seconds,**metrics,current_invocation_seconds=time.perf_counter()-started,
        candidate_eligibility_decided=False,auc=None,sealed_evaluated=False,submission_written=False,note=NOTE,
        artifact_sha256={n:fingerprint(output/n) for n in sorted(allowed-{'resource_summary.json'})})
    check_resource_summary(summary,config,len(fit),len(sample));check_preprocessing(output,summary,len(fit))
    write_json(output/'resource_summary.json',summary);print('Resource pilot complete; no AUC or candidate selection.',flush=True)
    return summary
