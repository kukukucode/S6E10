"""Fit-local TabM inner epoch tuning and fixed-epoch outer predictions."""
import gc
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .nested import SelectionProtocol, inner_split, sealed_split
from .split import make_splits
from .tabm_features import FEATURE_RECIPE, prepare_tabm_pair
from .tabm_pilot import ARCHITECTURE, OPTIMIZER, check_arrays, check_preprocessing, torch_preflight
from .tabm_pilot import source_fingerprint as pilot_source

EXPERIMENT = 'gpu_tabm_nested_comparison_v1'
NOTE = ('TabM32/512/2 with fit-local TE/profile/frequency, median/missing/constant masks, '
        'quantiles, vocabularies and label-free PLE16/max48bins. Inner AUC selects the earliest '
        'strictly best epoch, max80/patience10 in production; unconverged cap stops. The '
        'epoch lock is saved before a fresh outer fit; no outer early stopping or epoch multiplier. '
        'Equal mean of32 sigmoid probabilities; GPU0 fp16, no CPU fallback or pilot weights. '
        'Every existing fit and later fold is audited before any missing fit. Complete fits '
        'are reused only at identical runtime/config/identity; incomplete fits stop, with no '
        'optimizer resume or implicit retraining. No sealed scoring, final test or submission. '
        'Historical development remains exploratory; CPU is a separate small-fixture test identity.')
FIT_FILES = {'identity.json','preprocessing.json','preprocessing.npz','model.pt','predictions.npz','summary.json'}


@dataclass(frozen=True)
class TabMConfig:
    seed: int = 42
    n_splits: int = 5
    max_epochs: int = 80
    patience: int = 10
    batch_size: int = 2048
    inference_batch_size: int = 4096
    threads: int = 4
    device: str = 'cuda:0'
    test_only_cpu: bool = False

    def __post_init__(self):
        names=('seed','n_splits','max_epochs','patience','batch_size','inference_batch_size','threads')
        if any(type(getattr(self,k)) is not int for k in names):raise ValueError('Integer TabM settings required')
        if (self.seed!=42 or self.n_splits<2 or min(getattr(self,k) for k in names[2:])<1
                or self.patience>=self.max_epochs or type(self.test_only_cpu) is not bool
                or self.device not in ('cuda:0','cpu') or (self.device=='cpu')!=self.test_only_cpu):
            raise ValueError('Invalid TabM configuration; CPU requires explicit test identity')
        if not self.test_only_cpu and (self.n_splits,self.max_epochs,self.patience,self.batch_size,
                self.inference_batch_size,self.threads)!=(5,80,10,2048,4096,4):
            raise ValueError('Production TabM recipe is frozen; use a new experiment for changes')


def source_fingerprint():
    return hashlib.sha256((pilot_source()+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def protocol_dict(protocol):
    return dict(asdict(protocol),outer_early_stopping=False,leaderboard_used=False,
                epoch_tie_break='earliest strict best',prediction='mean32 sigmoid probabilities')


def positive(value):
    return type(value) in (float,int) and math.isfinite(value) and value>0


def equivalent(a,b):
    if isinstance(a,dict):
        if not isinstance(b,dict) or set(a)!=set(b):raise ValueError('Summary keys differ')
        for k in a:equivalent(a[k],b[k])
    elif isinstance(a,list):
        if not isinstance(b,list) or len(a)!=len(b):raise ValueError('Summary lists differ')
        for x,y in zip(a,b):equivalent(x,y)
    elif isinstance(a,float):
        if type(b) not in (float,int) or not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>1e-15:
            raise ValueError('Summary arithmetic differs')
    elif type(a)!=type(b) or a!=b:raise ValueError('Summary decision differs')


def probability(pred,rows):
    if pred.dtype!=np.float64 or pred.shape!=(rows,) or not np.isfinite(pred).all() or ((pred<0)|(pred>1)).any():
        raise ValueError('Invalid TabM probabilities')


def check_weights(state,m,config):
    import torch
    if not isinstance(state,dict) or not state or any(not isinstance(v,torch.Tensor) or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Invalid TabM state')
    n=m['numeric_features'];cards=m['category_cardinalities'];width=n*16+sum(cards)
    if not isinstance(cards,list) or any(type(c) is not int or c<1 for c in cards):raise ValueError('Invalid category dimensions')
    bin_width=state.get('num_module.impl.weight',torch.empty(0)).shape
    if len(bin_width)!=2 or bin_width[0]!=n or not 1<=bin_width[1]<=48:raise ValueError('Invalid PLE dimensions')
    bins=bin_width[1]
    shapes={'num_module.linear0.weight':(n,16),'num_module.linear0.bias':(n,16),
        'num_module.impl.weight':(n,bins),'num_module.impl.bias':(n,bins),
        'num_module.linear.weight':(n,bins,16),'output.weight':(32,512,1),'output.bias':(32,1)}
    for i,inputs in enumerate((width,512)):
        prefix=f'backbone.blocks.{i}.0.'
        shapes.update({prefix+'weight':(512,inputs),prefix+'r':(32,inputs),
                       prefix+'s':(32,512),prefix+'bias':(32,512)})
    optional={'num_module.impl.single_bin_mask':(n,),'num_module.impl.mask':(n,bins)}
    if not set(shapes)<=set(state) or not set(state)<=set(shapes)|set(optional):raise ValueError('TabM architecture keys differ')
    for k,v in state.items():
        if tuple(v.shape)!=(shapes|optional)[k] or v.dtype!=(torch.bool if k in optional else torch.float32):
            raise ValueError('TabM architecture shape/dtype differs')
    count=sum(state[k].numel() for k in shapes if not k.startswith('num_module.impl.'))
    if count!=m['parameter_count']:raise ValueError('TabM parameter count differs')


def epoch_choice(curve,config):
    """Replay tuning and its exact stop boundary; ties never replace the best epoch."""
    if not curve or len(curve)>config.max_epochs:raise ValueError('Invalid learning curve length')
    best=0;score=-math.inf;converged=False
    for i,m in enumerate(curve,1):
        if converged or m['epoch']!=i or type(m['auc']) not in (int,float) or not 0<=m['auc']<=1:
            raise ValueError('Invalid tuning curve/stop boundary')
        if m['auc']>score:best,score=i,m['auc']
        converged=i-best>=config.patience
    if not converged:raise ValueError('Inner did not converge under the frozen cap; no outer fitting')
    return best,score


def train_network(processor,fit_arrays,held_arrays,fit_y,config,torch,tabm,embeddings,
                  *,tune_y=None,fixed_epochs=None):
    if (tune_y is None)==(fixed_epochs is None):raise ValueError('Exactly one of tuning/fixed epochs required')
    if fixed_epochs is not None and (type(fixed_epochs) is not int or not 1<=fixed_epochs<=config.max_epochs):
        raise ValueError('Invalid locked epoch count')
    begin=time.perf_counter();device=torch.device(config.device);gpu=device.type=='cuda'
    torch.manual_seed(config.seed)
    if gpu:
        torch.cuda.manual_seed_all(config.seed);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    xf,cf=(torch.from_numpy(a).to(device) for a in fit_arrays)
    xv,cv=(torch.from_numpy(a).to(device) for a in held_arrays)
    labels=torch.as_tensor(np.asarray(fit_y,dtype=np.float32),device=device)
    bins=embeddings.compute_bins(xf,n_bins=min(ARCHITECTURE['bins'],len(xf)-1))
    numeric=embeddings.PiecewiseLinearEmbeddings(bins,d_embedding=16,activation=False,version='B')
    model=tabm.TabM.make(n_num_features=xf.shape[1],cat_cardinalities=processor.cardinalities,
        num_embeddings=numeric,d_out=1,**{k:ARCHITECTURE[k] for k in ('k','d_block','n_blocks','dropout','arch_type')}).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=OPTIMIZER['learning_rate'],weight_decay=OPTIMIZER['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=gpu)
    generator=torch.Generator(device=device).manual_seed(config.seed)

    def predict():
        model.eval();pieces=[]
        with torch.inference_mode():
            for i in range(0,len(xv),config.inference_batch_size):
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=gpu):
                    logits=model(xv[i:i+config.inference_batch_size],cv[i:i+config.inference_batch_size] if cv.shape[1] else None)
                pieces.append(torch.sigmoid(logits.float().squeeze(-1)).mean(1).cpu().numpy())
        p=np.concatenate(pieces).astype(np.float64);probability(p,len(xv));return p

    curve=[];best_epoch=0;best_score=-math.inf;best_pred=None;best_state=None;converged=False
    for epoch in range(1,(fixed_epochs or config.max_epochs)+1):
        tick=time.perf_counter();model.train();total=0.;seen=0;steps=0;skipped=0
        for ix in torch.randperm(len(xf),generator=generator,device=device).split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=gpu):
                logits=model(xf[ix],cf[ix] if cf.shape[1] else None).squeeze(-1)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels[ix,None].expand_as(logits))
            if not torch.isfinite(loss):raise ValueError('Nonfinite TabM loss')
            scale=scaler.get_scale();scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=not gpu)
            scaler.step(optimizer);scaler.update();skipped+=int(scaler.get_scale()<scale);steps+=1
            total+=float(loss.detach())*len(ix);seen+=len(ix)
        if skipped==steps:raise ValueError('All optimizer updates skipped')
        p=predict() if tune_y is not None or epoch==fixed_epochs else None
        auc=float(roc_auc_score(tune_y,p)) if tune_y is not None else None
        if gpu:torch.cuda.synchronize()
        curve.append(dict(epoch=epoch,auc=auc,mean_training_loss=total/seen,
                          seconds=time.perf_counter()-tick,batches=steps,skipped_updates=skipped))
        print(f'TabM epoch {epoch}: {curve[-1]}',flush=True)
        if tune_y is not None:
            if auc>best_score:
                best_epoch,best_score,best_pred=epoch,auc,p.copy()
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if epoch-best_epoch>=config.patience:converged=True;break
        else:
            best_epoch=epoch;best_pred=p
    if tune_y is None:best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if any(not torch.isfinite(v).all() for v in best_state.values()):raise ValueError('Nonfinite TabM weights')
    metrics=dict(curve=curve,best_epoch=best_epoch,best_auc=best_score if tune_y is not None else None,
        converged=converged if tune_y is not None else None,training_seconds=time.perf_counter()-begin,
        numeric_features=xf.shape[1],category_cardinalities=processor.cardinalities,
        parameter_count=sum(p.numel() for p in model.parameters()),
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved() if gpu else None)
    del model,optimizer,xf,cf,xv,cv,labels;gc.collect()
    if gpu:torch.cuda.empty_cache()
    return best_pred,best_state,metrics


def fit_identity(run,fold,phase,epochs=None):
    value=dict(manifest_sha256=fingerprint(run/'manifest.json'),fold=fold,phase=phase,
               feature_seed=42+fold,model_seed=42)
    if phase=='outer':value.update(epochs=epochs,lock_sha256=fingerprint(run/f'lock_{fold}.json'))
    return value


def checked_fit(folder,expected,fit,held,frames,labels,config):
    if not folder.exists():return None
    if folder.is_symlink() or {p.name for p in folder.iterdir()}!=FIT_FILES or any(
            not p.is_file() or p.is_symlink() for p in folder.iterdir()):
        raise ValueError('Incomplete/corrupt TabM fit; no implicit retraining or optimizer resume')
    if read(folder/'identity.json')!=expected:raise ValueError('TabM fit identity differs')
    m=read(folder/'summary.json')
    keys={'identity','artifact_sha256','preprocessing_seconds','curve','best_epoch','best_auc','converged',
          'training_seconds','numeric_features','category_cardinalities','parameter_count',
          'peak_allocated_bytes','peak_reserved_bytes'}
    if set(m)!=keys or m['identity']!=expected or set(m['artifact_sha256'])!=FIT_FILES-{'summary.json'} or any(
            m['artifact_sha256'][n]!=fingerprint(folder/n) for n in FIT_FILES-{'summary.json'}):
        raise ValueError('TabM fit metadata/bytes differ')
    if (not positive(m['preprocessing_seconds']) or not positive(m['training_seconds'])
            or type(m['numeric_features']) is not int or m['numeric_features']<1
            or type(m['parameter_count']) is not int or m['parameter_count']<1):
        raise ValueError('Invalid fit dimensions/timings')
    for i,c in enumerate(m['curve'],1):
        if (set(c)!={'epoch','auc','mean_training_loss','seconds','batches','skipped_updates'} or c['epoch']!=i
                or not positive(c['mean_training_loss']) or not positive(c['seconds'])
                or c['batches']!=(len(fit)+config.batch_size-1)//config.batch_size
                or type(c['skipped_updates']) is not int or not 0<=c['skipped_updates']<c['batches']):
            raise ValueError('Invalid fit learning curve')
    if config.test_only_cpu:
        if m['peak_allocated_bytes'] is not None or m['peak_reserved_bytes'] is not None:raise ValueError('CPU memory claim')
    elif (type(m['peak_allocated_bytes']) is not int or type(m['peak_reserved_bytes']) is not int
          or not 0<m['peak_allocated_bytes']<=m['peak_reserved_bytes']):raise ValueError('Invalid GPU memory')
    check_preprocessing(folder,m,len(fit))
    if read(folder/'preprocessing.json')['seed']!=expected['feature_seed']:raise ValueError('Feature seed differs')
    with np.load(folder/'predictions.npz',allow_pickle=False) as a:
        required={'fit','held','fit_ids','held_ids','fit_y','held_y','predictions'}
        held_y=labels.iloc[held].to_numpy() if expected['phase']=='inner' else np.empty(0,dtype=labels.dtype)
        if set(a.files)!=required:raise ValueError('TabM fit arrays differ')
        values=dict(fit=fit,held=held,fit_ids=frames.id.iloc[fit].to_numpy(),held_ids=frames.id.iloc[held].to_numpy(),
                    fit_y=labels.iloc[fit].to_numpy(),held_y=held_y)
        if any(not np.array_equal(a[k],v) for k,v in values.items()):raise ValueError('TabM fit row/label identity differs')
        p=a['predictions'].copy();probability(p,len(held))
    if expected['phase']=='inner':
        epoch,score=epoch_choice(m['curve'],config)
        if (m['converged'] is not True or m['best_epoch']!=epoch or m['best_auc']!=score
                or abs(float(roc_auc_score(held_y,p))-score)>1e-15):raise ValueError('Inner epoch/AUC differs')
    elif (m['best_epoch']!=expected['epochs'] or len(m['curve'])!=expected['epochs'] or m['best_auc'] is not None
          or m['converged'] is not None or any(c['auc'] is not None for c in m['curve'])):
        raise ValueError('Outer fixed epoch/held label policy differs')
    import torch
    state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    check_weights(state,m,config)
    return p,m


def create_fit(run,fold,phase,fit,held,frames,labels,config,modules,epochs=None):
    folder=run/f'{phase}_{fold}';folder.mkdir()
    identity=fit_identity(run,fold,phase,epochs);write_json(folder/'identity.json',identity)
    tick=time.perf_counter()
    processor,xf,xh=prepare_tabm_pair(frames.iloc[fit],frames.iloc[held],labels.iloc[fit],42+fold)
    preprocessing_seconds=time.perf_counter()-tick;meta,arrays=processor.state()
    write_json(folder/'preprocessing.json',meta);write_npz(folder/'preprocessing.npz',**arrays)
    p,state,m=train_network(processor,xf,xh,labels.iloc[fit],config,*modules,
        tune_y=labels.iloc[held] if phase=='inner' else None,fixed_epochs=epochs)
    path=folder/'model.pt.tmp';modules[0].save(state,path);path.replace(folder/'model.pt')
    write_npz(folder/'predictions.npz',fit=fit,held=held,fit_ids=frames.id.iloc[fit].to_numpy(),
        held_ids=frames.id.iloc[held].to_numpy(),fit_y=labels.iloc[fit].to_numpy(),
        held_y=labels.iloc[held].to_numpy() if phase=='inner' else np.empty(0,dtype=labels.dtype),predictions=p)
    m.update(identity=identity,preprocessing_seconds=preprocessing_seconds,
             artifact_sha256={n:fingerprint(folder/n) for n in sorted(FIT_FILES-{'summary.json'})})
    write_json(folder/'summary.json',m)
    # A cap publishes forensic artifacts but cannot be adopted or silently rerun.
    return checked_fit(folder,identity,fit,held,frames,labels,config)


def derive_lock(run,fold,inner):
    return dict(fold=fold,manifest_sha256=fingerprint(run/'manifest.json'),
                inner_summary_sha256=fingerprint(run/f'inner_{fold}'/'summary.json'),
                epochs=inner[1]['best_epoch'],inner_auc=inner[1]['best_auc'],
                selection_scope='inner only',outer_labels_used=False,sealed_labels_used=False,leaderboard_used=False)


def audit_existing(run,frames,labels,splits,config):
    allowed={'manifest.json','split.npz','predictions.npz','summary.json'}
    allowed.update(f'{phase}_{f}' for f in range(config.n_splits) for phase in ('inner','outer'))
    allowed.update(f'lock_{f}.json' for f in range(config.n_splits))
    if any(p.name not in allowed or p.is_symlink() for p in run.iterdir()):raise ValueError('Unexpected TabM run files')
    cache={}
    for fold,(outer_fit,outer_held) in enumerate(splits):
        fit,held=inner_split(outer_fit,labels,fold,SelectionProtocol(**read(run/'manifest.json')['selection']))
        inner=checked_fit(run/f'inner_{fold}',fit_identity(run,fold,'inner'),fit,held,frames,labels,config)
        lock_path=run/f'lock_{fold}.json';outer=None
        if lock_path.exists():
            if inner is None or read(lock_path)!=derive_lock(run,fold,inner):raise ValueError('TabM epoch lock differs')
        if (run/f'outer_{fold}').exists():
            if not lock_path.exists():raise ValueError('Outer fit without prior epoch lock')
            outer=checked_fit(run/f'outer_{fold}',fit_identity(run,fold,'outer',inner[1]['best_epoch']),
                              outer_fit,outer_held,frames,labels,config)
        cache[fold]=(inner,outer)
    if (run/'summary.json').exists() or (run/'predictions.npz').exists():
        if any(a is None or b is None for a,b in cache.values()):raise ValueError('Published partial TabM run')
        p,summary=aggregate(run,cache,splits,labels)
        arrays=dict(ids=frames.id.to_numpy(),y=labels.to_numpy(),fold_id=make_splits(labels,config.n_splits,
            read(run/'manifest.json')['selection']['outer_seed'])[1],predictions=p)
        if not (run/'predictions.npz').exists() or not (run/'summary.json').exists():raise ValueError('Incomplete aggregate')
        check_arrays(run/'predictions.npz',arrays)
        saved=read(run/'summary.json');elapsed=saved.pop('current_invocation_seconds',None)
        if not positive(elapsed):raise ValueError('TabM aggregate duration differs')
        equivalent(saved,summary)
    return cache


def aggregate(run,cache,splits,labels):
    p=np.full(len(labels),np.nan);folds=[]
    for fold,(_,held) in enumerate(splits):
        if cache[fold][1] is None:raise ValueError('Incomplete TabM producer')
        pred,m=cache[fold][1];p[held]=pred
        folds.append(dict(fold=fold,auc=float(roc_auc_score(labels.iloc[held],pred)),epochs=m['best_epoch'],
            inner_auc=cache[fold][0][1]['best_auc']))
    summary=dict(status='complete',manifest_sha256=fingerprint(run/'manifest.json'),folds=folds,
        pooled_auc=float(roc_auc_score(labels,p)),training_seconds=sum(m['training_seconds'] for pair in cache.values() for _,m in pair),
        predictions_sha256=fingerprint(run/'predictions.npz') if (run/'predictions.npz').exists() else None,
        sealed_evaluated=False,submission_written=False,note=NOTE)
    return p,summary


def run_tabm_comparison(data,output,config=None,protocol=None,expected_hashes=None):
    started=time.perf_counter();config=config or TabMConfig();protocol=protocol or SelectionProtocol()
    data,run=Path(data).resolve(),Path(output).resolve()
    if data==run or data in run.parents or run in data.parents:raise ValueError('Separate input and output required')
    torch,tabm,embeddings,compute,versions=torch_preflight(config)
    train,_,_,y,hashes=load_data(data)
    if expected_hashes is not None and hashes!=expected_hashes:raise ValueError('Competition hashes differ')
    if config.test_only_cpu and len(train)>1000:raise ValueError('CPU is for small fixtures only')
    dev,sealed=sealed_split(y,protocol);frames=train.iloc[dev].reset_index(drop=True);labels=y.iloc[dev].reset_index(drop=True)
    splits,fold_id=make_splits(labels,config.n_splits,protocol.outer_seed)
    arrays=dict(ids=train.id.to_numpy(),development=dev,sealed=sealed,development_fold_id=fold_id)
    manifest=dict(schema_version=1,experiment=EXPERIMENT,source_sha256=source_fingerprint(),input_sha256=hashes,
        config=asdict(config),selection=asdict(protocol),protocol=protocol_dict(protocol),architecture=ARCHITECTURE,
        optimizer=OPTIMIZER,feature_recipe=FEATURE_RECIPE,versions=versions,compute=compute,
        split_sha256=hashlib.sha256(b''.join(v.tobytes() for v in arrays.values())).hexdigest(),
        sealed_evaluated=False,submission_written=False,note=NOTE)
    ensure_manifest(run,manifest)
    if not (run/'split.npz').exists():
        if {p.name for p in run.iterdir()}!={'manifest.json'}:raise ValueError('Missing split with existing artifacts')
        write_npz(run/'split.npz',**arrays)
    check_arrays(run/'split.npz',arrays)
    cache=audit_existing(run,frames,labels,splits,config)  # entire later cache before any missing fit
    if (run/'summary.json').exists():return read(run/'summary.json')
    for fold,(outer_fit,outer_held) in enumerate(splits):
        fit,held=inner_split(outer_fit,labels,fold,protocol);inner,outer=cache[fold]
        print(f'Fold {fold}: inner TabM tuning / fixed outer',flush=True)
        if inner is None:inner=create_fit(run,fold,'inner',fit,held,frames,labels,config,(torch,tabm,embeddings))
        lock=derive_lock(run,fold,inner);path=run/f'lock_{fold}.json'
        if path.exists():
            if read(path)!=lock:raise ValueError('Epoch lock differs')
        else:write_json(path,lock)
        if outer is None:outer=create_fit(run,fold,'outer',outer_fit,outer_held,frames,labels,config,
                                         (torch,tabm,embeddings),lock['epochs'])
        cache[fold]=(inner,outer)
    pred,summary=aggregate(run,cache,splits,labels)
    write_npz(run/'predictions.npz',ids=frames.id.to_numpy(),y=labels.to_numpy(),fold_id=fold_id,predictions=pred)
    summary['predictions_sha256']=fingerprint(run/'predictions.npz')
    summary['current_invocation_seconds']=time.perf_counter()-started;write_json(run/'summary.json',summary)
    return summary


def checked_producer(data,run,expected_hashes=None):
    """Full byte and selection audit for an arithmetic consumer; no GPU or refitting."""
    run=Path(run).resolve();manifest=read(run/'manifest.json');train,_,_,y,hashes=load_data(data)
    config=TabMConfig(**manifest['config']);protocol=SelectionProtocol(**manifest['selection'])
    if expected_hashes is not None and hashes!=expected_hashes:raise ValueError('Competition hashes differ')
    dev,sealed=sealed_split(y,protocol);frames=train.iloc[dev].reset_index(drop=True);labels=y.iloc[dev].reset_index(drop=True)
    splits,fold_id=make_splits(labels,config.n_splits,protocol.outer_seed)
    arrays=dict(ids=train.id.to_numpy(),development=dev,sealed=sealed,development_fold_id=fold_id)
    if (set(manifest)!={'schema_version','experiment','source_sha256','input_sha256','config','selection','protocol',
            'architecture','optimizer','feature_recipe','versions','compute','split_sha256','sealed_evaluated','submission_written','note'}
            or manifest['schema_version']!=1 or manifest['experiment']!=EXPERIMENT or manifest['source_sha256']!=source_fingerprint()
            or manifest['input_sha256']!=hashes or manifest['protocol']!=protocol_dict(protocol)
            or manifest['architecture']!=ARCHITECTURE or manifest['optimizer']!=OPTIMIZER or manifest['feature_recipe']!=FEATURE_RECIPE
            or manifest['sealed_evaluated'] is not False or manifest['submission_written'] is not False or manifest['note']!=NOTE
            or manifest['split_sha256']!=hashlib.sha256(b''.join(v.tobytes() for v in arrays.values())).hexdigest()):
        raise ValueError('TabM producer identity differs')
    versions=manifest['versions'];compute=manifest['compute']
    if set(versions)!={'python','numpy','pandas','lightgbm','sklearn','scipy','platform','torch','tabm','rtdl_num_embeddings'} or any(
            not isinstance(v,str) or not v for v in versions.values()):raise ValueError('TabM runtime missing')
    if versions['tabm']!='0.0.3' or versions['rtdl_num_embeddings']!='0.0.12':raise ValueError('TabM vendor versions differ')
    if (compute['device']!=config.device or compute['amp']!=('disabled' if config.test_only_cpu else 'float16')
            or not config.test_only_cpu and (compute['gpu_count']<1 or not compute['gpu_name'] or not compute['cuda_version']
                or not positive(compute['gpu_total_memory_bytes']) or compute['deterministic_gpu'] is not False)):
        raise ValueError('TabM compute identity differs')
    check_arrays(run/'split.npz',arrays)
    cache=audit_existing(run,frames,labels,splits,config)
    if not (run/'summary.json').exists():raise ValueError('Complete TabM producer required')
    digest=hashlib.sha256()
    for p in sorted(run.rglob('*')):
        if p.is_file():digest.update((p.relative_to(run).as_posix()+':'+fingerprint(p)+'\n').encode())
    return dict(run=run,manifest=manifest,manifest_sha256=fingerprint(run/'manifest.json'),artifact_sha256=digest.hexdigest(),
                config=config,protocol=protocol,cached=cache,splits=splits,fold_id=fold_id,y=labels,train=frames,dev=dev,sealed=sealed)
