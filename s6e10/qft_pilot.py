"""Fit-local, resource-only Q-FT-inspired ModernBERT adaptation; not a score replay.

Motivation: cdeotte, S6E10 discussion751334. Independently implemented table
tokenization/RTD. HuggingFace ModernBERT is used through its Apache2.0 package.
This pilot uses a randomly initialized encoder and compact fit-only side inputs,
not the author's shared train/test/original pretraining or auxiliary models.
"""
import gc
import hashlib
import importlib.metadata as md
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .audit import NUMERIC, CATEGORICAL, RATINGS, fingerprint
from .artifacts import write_json, write_npz, ensure_manifest
from .data import load_data

EXPERIMENT='gpu_qft_resource_pilot_v1'
MODULES=('audit.py','artifacts.py','data.py','qft_pilot.py')
DEPENDENCIES={'transformers':'4.57.1','tokenizers':'0.22.1','huggingface-hub':'0.36.0',
    'safetensors':'0.6.2','regex':'2025.9.18','requests':'2.32.5','urllib3':'2.5.0',
    'certifi':'2025.10.5','charset-normalizer':'3.4.4','idna':'3.11','filelock':'3.20.0',
    'fsspec':'2025.9.0','packaging':'25.0','PyYAML':'6.0.3','tqdm':'4.67.1'}
RECIPE=dict(seed=42,fit_rows=16384,query_rows=2048,rtd_epochs=3,supervised_epochs=2,
    replacement_probability=.15,micro_batch=64,accumulation=8,inference_batch=64,
    backbone_lr=.00005,adapter_lr=.001,weight_decay=.01,warmup_fraction=.03,
    clip_norm=1.,periodic_frequencies=16,token_scale=.02,budget_seconds=1200,
    hidden_size=768,layers=22,heads=12,intermediate_size=1152,
    attention='sdpa',precision='cuda_fp16_gradscaler',gradient_checkpointing=True,initial_loss_scale=128.)
COLUMNS=tuple(NUMERIC+CATEGORICAL)
SIDE_FEATURES=['log_count','relative_count','unknown','missing','numeric_z',
    'abs_numeric_z','squared_numeric_z','numeric_zero','is_numeric']
NOTE=('Resource-only QFT-inspired adaptation, not reproduction of reported AUC. '
    'Scratch ModernBERT encoder22x768/12heads; unused word vocabulary reduced to2. '
    'Column/value/periodic numeric tokens,9 compact fit-only side inputs,28 rating/'
    'delay summary values and17 normalized numeric values form24tokens,all positions0. '
    'No language checkpoint,external rows,auxiliary predictors or target encoding. '
    'Three RTD epochs then2supervised epochs on16384fit-only rows; observed changed '
    'values define RTD positives; corruption precedes all side/summary computation. '
    'CUDA0 FP16/SDPA, micro64 accumulation8,effective512; no DataParallel/CPUfallback. '
    'H/sealed/query/test excluded from all fitting,donors,dictionaries and statistics. '
    'Query labels never passed; no AUC,candidate selection,submission or final-slot '
    'change. Pilot weights cannot be reused for performance evaluation.1200second '
    'training budget checked before microbatches,not a hard step interrupt. '
    'Existing/partial output stops without implicit resume. User executes training.')


def source_fingerprint():
    h=hashlib.sha256()
    for name in MODULES:
        h.update(name.encode());h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n','\n').encode())
    return h.hexdigest()


def ah(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256((a.dtype.str+str(a.shape)).encode()+a.tobytes()).hexdigest()


def partitions(y):
    rows=np.arange(len(y));labels=np.asarray(y)
    dev,sealed=train_test_split(rows,test_size=.2,random_state=3407,stratify=labels)
    pool,h=train_test_split(np.sort(dev),test_size=.2,random_state=104734,stratify=labels[np.sort(dev)])
    fit,query=train_test_split(np.sort(pool),test_size=.2,random_state=104735,stratify=labels[np.sort(pool)])
    fit=np.sort(np.random.default_rng(42).choice(np.sort(fit),min(len(fit),RECIPE['fit_rows']),replace=False))
    query=np.sort(query)[:RECIPE['query_rows']]
    if len(fit)<16 or not len(query):raise ValueError('Insufficient pilot rows')
    if any(np.intersect1d(fit,b).size for b in (query,h,sealed)):raise ValueError('Held rows entered fitting')
    return dict(fit=fit,query=query,historical_h=np.sort(h),sealed=np.sort(sealed))


def fit_preprocessor(fit):
    state=dict(columns=list(COLUMNS),numeric=list(NUMERIC),medians=[],scales=[],vocabularies=[],counts=[],fit_rows=len(fit))
    for col in COLUMNS:
        if col in NUMERIC:
            raw=fit[col].to_numpy(dtype=np.float64)
            if np.isinf(raw).any():raise ValueError('Infinite predictor')
            finite=raw[np.isfinite(raw)];median=float(np.median(finite)) if len(finite) else 0.
            scale=float(np.subtract(*np.percentile(finite,[75,25]))) if len(finite) else 1.
            scale=scale if scale>0 else 1.
            vocab,counts=np.unique(finite,return_counts=True)
        else:
            present=fit[col].dropna().astype(str)
            vocab=sorted(present.unique().tolist());counts=present.value_counts().reindex(vocab).to_numpy()
            median,scale=0.,1.
        state['medians'].append(median);state['scales'].append(scale)
        state['vocabularies'].append(list(vocab) if col not in NUMERIC else vocab.tolist())
        state['counts'].append([0]+np.asarray(counts,dtype=int).tolist())
    return state


def transform(frame,state):
    if state['columns']!=list(COLUMNS):raise ValueError('Feature schema differs')
    values=np.zeros((len(frame),21),dtype=np.float32);codes=np.zeros((len(frame),21),dtype=np.int64)
    missing=np.zeros((len(frame),21),dtype=np.float32)
    for j,col in enumerate(COLUMNS):
        mask=frame[col].isna().to_numpy();missing[:,j]=mask
        if col in NUMERIC:
            raw=frame[col].to_numpy(dtype=np.float64)
            if np.isinf(raw).any():raise ValueError('Infinite predictor')
            values[:,j]=np.where(mask,state['medians'][j],raw)
            codes[:,j]=pd.Index(state['vocabularies'][j]).get_indexer(raw)+1
        else:
            raw=frame[col].astype('string').fillna('').to_numpy()
            codes[:,j]=pd.Index(state['vocabularies'][j]).get_indexer(raw)+1
        codes[mask,j]=0
    if not np.isfinite(values).all():raise ValueError('Nonfinite transformed input')
    return dict(values=values,codes=codes,missing=missing)


def backbone_config(tiny=False):
    from transformers import ModernBertConfig
    return ModernBertConfig(vocab_size=2,hidden_size=32 if tiny else RECIPE['hidden_size'],
        intermediate_size=48 if tiny else RECIPE['intermediate_size'],
        num_hidden_layers=2 if tiny else RECIPE['layers'],num_attention_heads=4 if tiny else RECIPE['heads'],
        max_position_embeddings=32,local_attention=128,global_attn_every_n_layers=3,
        reference_compile=False,attention_dropout=0.,embedding_dropout=0.,mlp_dropout=0.,
        pad_token_id=0,bos_token_id=1,eos_token_id=1,attn_implementation='sdpa')


def make_model(state,tiny=False):
    import torch
    from torch import nn
    from transformers import ModernBertModel
    config=backbone_config(tiny);d=config.hidden_size
    class TableEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=ModernBertModel(config)
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            sizes=[len(v)+1 for v in state['vocabularies']]
            offsets=np.r_[0,np.cumsum(sizes)[:-1]]
            self.register_buffer('offsets',torch.tensor(offsets,dtype=torch.long))
            self.register_buffer('medians',torch.tensor(state['medians'],dtype=torch.float32))
            self.register_buffer('scales',torch.tensor(state['scales'],dtype=torch.float32))
            self.register_buffer('num_mask',torch.tensor([c in NUMERIC for c in COLUMNS],dtype=torch.float32))
            self.register_buffer('counts',torch.tensor(np.concatenate(state['counts']),dtype=torch.float32))
            self.column=nn.Embedding(21,d);self.value=nn.Embedding(sum(sizes),d)
            self.freq=nn.Parameter(torch.randn(21,16)*2.)
            self.numeric=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,d))
            self.side=nn.Parameter(torch.randn(21,9,d)*.02)
            self.summary=nn.Linear(28,d);self.numeric_summary=nn.Linear(17,d)
            self.cls=nn.Parameter(torch.zeros(1,1,d));self.norm=nn.RMSNorm(d)
            self.rtd_head=nn.Linear(d,1);self.head=nn.Linear(d,1)
            for embedding in (self.column,self.value):nn.init.normal_(embedding.weight,std=.02)

        def side_inputs(self,values,codes,missing):
            z=((values-self.medians)/self.scales).clamp(-32,32)*self.num_mask
            counts=self.counts[codes+self.offsets]
            side=torch.stack([torch.log1p(counts),counts/state['fit_rows'],
                (codes==0).float()*(1-missing),missing,z,z.abs(),z.square(),
                (values==0).float()*self.num_mask*(1-missing),self.num_mask.expand_as(values)],dim=-1)
            return z,side

        def summaries(self,values,missing,z):
            idx=[COLUMNS.index(c) for c in RATINGS]
            r=values[:,idx];mask=1-missing[:,idx];safe=r*mask
            n=mask.sum(1).clamp_min(1);mean=safe.sum(1)/n
            std=(((r-mean[:,None]).square()*mask).sum(1)/n).sqrt()
            low=r.masked_fill(mask==0,float('inf')).min(1).values
            high=r.masked_fill(mask==0,float('-inf')).max(1).values
            low=torch.where(mask.sum(1)>0,low,0.);high=torch.where(mask.sum(1)>0,high,0.)
            nz=mask*(r!=0);nz_n=nz.sum(1).clamp_min(1);nz_mean=(r*nz).sum(1)/nz_n
            nz_std=(((r-nz_mean[:,None]).square()*nz).sum(1)/nz_n).sqrt()
            nz_low=r.masked_fill(nz==0,float('inf')).min(1).values
            nz_high=r.masked_fill(nz==0,float('-inf')).max(1).values
            nz_low=torch.where(nz.sum(1)>0,nz_low,0.);nz_high=torch.where(nz.sum(1)>0,nz_high,0.)
            dep=values[:,COLUMNS.index('Departure Delay in Minutes')]
            arr=values[:,COLUMNS.index('Arrival Delay in Minutes')]
            stats=[safe.sum(1),mean,std,low,high]+[((r==v)*mask).sum(1) for v in range(6)]
            stats += [(((r>=1)&(r<=2))*mask).sum(1),((r>=4)*mask).sum(1),
                ((r==0)*mask).sum(1),(1-mask).sum(1),nz_mean,nz_std,nz_low,nz_high,
                dep.asinh(),arr.asinh(),(arr-dep).asinh(),((dep==0)&(arr==0)).float(),
                ((dep>0)|(arr>0)).float(),z[:,0],z[:,1],mask.sum(1),high-low]
            summary=torch.stack(stats,dim=1)
            if summary.shape[1]!=28:raise ValueError('Summary width differs')
            return summary,z[:,:17]

        def tokens(self,values,codes,missing):
            z,side=self.side_inputs(values,codes,missing)
            angle=2*math.pi*z[:,:,None]*self.freq
            periodic=torch.cat([angle.sin(),angle.cos()],dim=-1)
            numeric=self.numeric(periodic)*self.num_mask[None,:,None]
            tok=self.column.weight[None]+self.value(codes+self.offsets)+numeric+torch.einsum('bfs,fsd->bfd',side,self.side)
            summary,numeric_summary=self.summaries(values,missing,z)
            tok=torch.cat([self.cls.expand(len(values),-1,-1),tok,self.summary(summary)[:,None],self.numeric_summary(numeric_summary)[:,None]],dim=1)
            return self.norm(tok)*RECIPE['token_scale']

        def forward(self,values,codes,missing,phase='supervised',order=None):
            tok=self.tokens(values,codes,missing)
            if order is not None:tok=torch.cat([tok[:,:1],tok[:,1:22][:,order],tok[:,22:]],dim=1)
            encoded=self.backbone(inputs_embeds=tok,position_ids=torch.zeros(tok.shape[:2],dtype=torch.long,device=tok.device),
                attention_mask=torch.ones(tok.shape[:2],dtype=torch.long,device=tok.device)).last_hidden_state
            return self.rtd_head(encoded[:,1:22]).squeeze(-1) if phase=='rtd' else self.head(encoded[:,1:].mean(1)).squeeze(-1)
    return TableEncoder()


def corrupt(batch,donor,mask):
    import torch
    out={k:torch.where(mask,donor[k],v) for k,v in batch.items()}
    changed=((out['codes']!=batch['codes']) | (out['values']!=batch['values']) | (out['missing']!=batch['missing'])) & mask
    return out,changed.float()


def preflight(test_only_cpu=False):
    import torch
    versions={k:md.version(k) for k in DEPENDENCIES}
    if versions!=DEPENDENCIES:raise ValueError('Pinned dependencies differ')
    if not test_only_cpu and not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(4);torch.manual_seed(42)
    if not test_only_cpu:
        torch.cuda.set_device(0);torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    versions.update(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        torch=torch.__version__,cuda=torch.version.cuda,sklearn=md.version('scikit-learn'))
    device='cpu' if test_only_cpu else 'cuda:0'
    return torch,device,versions


def train_pipeline(encoded,fit_y,state,output,*,test_only_cpu=False):
    torch,device,versions=preflight(test_only_cpu)
    if not np.isin(fit_y,[0,1]).all():raise ValueError('Binary fitting labels required')
    model=make_model(state,tiny=test_only_cpu).to(device)
    config=model.backbone.config.to_dict();write_json(output/'backbone_config.json',config)
    tensors={k:torch.from_numpy(v) for k,v in encoded.items()};labels=torch.tensor(np.asarray(fit_y).copy(),dtype=torch.float32)
    generator=torch.Generator().manual_seed(42);begin=time.perf_counter();history=[];updates=0
    if not test_only_cpu:torch.cuda.reset_peak_memory_stats()
    for phase,epochs in [('rtd',RECIPE['rtd_epochs']),('supervised',RECIPE['supervised_epochs'])]:
        backbone=list(model.backbone.parameters());backbone_ids={id(v) for v in backbone}
        adapter=[v for v in model.parameters() if id(v) not in backbone_ids]
        optimizer=torch.optim.AdamW([dict(params=backbone,lr=RECIPE['backbone_lr']),dict(params=adapter,lr=RECIPE['adapter_lr'])],weight_decay=RECIPE['weight_decay'])
        scaler=torch.amp.GradScaler('cuda',enabled=not test_only_cpu,
            init_scale=RECIPE['initial_loss_scale'],growth_interval=1000000)
        effective=RECIPE['micro_batch']*RECIPE['accumulation'];steps=epochs*math.ceil(len(labels)/effective)
        warmup=max(1,math.ceil(steps*RECIPE['warmup_fraction']));step=0
        model.train()
        for epoch in range(epochs):
            total_loss=0.;seen=0
            for window in torch.randperm(len(labels),generator=generator).split(effective):
                factor=min((step+1)/warmup,max(0.,(steps-step)/(max(1,steps-warmup))))
                for group,lr in zip(optimizer.param_groups,[RECIPE['backbone_lr'],RECIPE['adapter_lr']]):group['lr']=lr*factor
                optimizer.zero_grad(set_to_none=True)
                for indices in window.split(RECIPE['micro_batch']):
                    if time.perf_counter()-begin>RECIPE['budget_seconds']:raise RuntimeError('Training resource budget exhausted; partial output cannot resume')
                    batch={k:v[indices].to(device) for k,v in tensors.items()}
                    if phase=='rtd':
                        donors=torch.randint(len(labels),batch['codes'].shape,generator=generator)
                        cols=torch.arange(21)[None].expand_as(donors)
                        donor={k:v[donors,cols].to(device) for k,v in tensors.items()}
                        mask=(torch.rand(batch['codes'].shape,generator=generator)<RECIPE['replacement_probability']).to(device)
                        batch,target=corrupt(batch,donor,mask)
                    else:target=labels[indices].to(device)
                    with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=not test_only_cpu):logits=model(**batch,phase=phase)
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),target.float())
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                    scaler.scale(loss*len(indices)/len(window)).backward()
                    total_loss+=float(loss.detach())*len(indices);seen+=len(indices)
                scaler.unscale_(optimizer)
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),RECIPE['clip_norm'])
                if not torch.isfinite(norm):raise ValueError('Nonfinite gradients; no precision fallback')
                scaler.step(optimizer);scaler.update();step+=1;updates+=1
            if not test_only_cpu:torch.cuda.synchronize()
            item=dict(phase=phase,epoch=epoch+1,fit_loss=total_loss/seen,seconds=time.perf_counter()-begin,updates=updates)
            history.append(item);write_json(output/'progress.json',dict(status='training',history=history))
            print(f'QFT {phase} {epoch+1}/{epochs}: loss={item["fit_loss"]:.6f}, {item["seconds"]:.1f}s',flush=True)
        del optimizer,scaler;gc.collect()
    if not test_only_cpu:torch.cuda.synchronize()
    return model,dict(history=history,fit_seconds=time.perf_counter()-begin,updates=updates,
        parameter_count=sum(v.numel() for v in model.parameters()),versions=versions,
        device=device,peak_allocated_bytes=None if test_only_cpu else torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=None if test_only_cpu else torch.cuda.max_memory_reserved())


def predict(model,encoded,test_only_cpu=False):
    import torch
    device=next(model.parameters()).device;model.eval();out=[]
    if not test_only_cpu:torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.no_grad():
        for start_row in range(0,len(encoded['codes']),RECIPE['inference_batch']):
            batch={k:torch.from_numpy(v[start_row:start_row+RECIPE['inference_batch']]).to(device) for k,v in encoded.items()}
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=not test_only_cpu):logits=model(**batch)
            out.append(logits.float().sigmoid().cpu().numpy())
    if not test_only_cpu:torch.cuda.synchronize()
    return np.concatenate(out),time.perf_counter()-start


def run(data,output,plan,*,test_only_cpu=False):
    data,output=Path(data).resolve(),Path(output).resolve()
    if data==output or data in output.parents or output in data.parents:raise ValueError('Data/output overlap')
    if output.exists() and any(output.iterdir()):raise ValueError('Existing/partial output; no implicit training or resume')
    if plan['source_sha256']!=source_fingerprint() or plan['recipe']!=RECIPE or plan['dependencies']!=DEPENDENCIES:raise ValueError('Frozen source/recipe differs')
    train,_,_,y,hashes=load_data(data)
    if hashes!=plan['input_sha256']:raise ValueError('Data hashes differ')
    if test_only_cpu and len(train)>1000:raise ValueError('CPU synthetic fixture limited to1000 rows')
    split=partitions(y);torch,device,versions=preflight(test_only_cpu)
    state=fit_preprocessor(train.iloc[split['fit']])
    manifest=dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),plan=plan,note=NOTE,
        source_sha256=source_fingerprint(),versions=versions,device=device,
        device_name=platform.processor() if test_only_cpu else torch.cuda.get_device_name(0),
        split_sha256={k:ah(v) for k,v in split.items()},fit_ids_sha256=ah(train.id.iloc[split['fit']]),fit_y_sha256=ah(y.iloc[split['fit']]))
    ensure_manifest(output,manifest);write_json(output/'preprocessing.json',state)
    write_npz(output/'split.npz',**split,fit_ids=train.id.iloc[split['fit']],query_ids=train.id.iloc[split['query']])
    model,metrics=train_pipeline(transform(train.iloc[split['fit']],state),y.iloc[split['fit']],state,output,test_only_cpu=test_only_cpu)
    query=transform(train.iloc[split['query']],state)
    pred,seconds=predict(model,query,test_only_cpu)
    checkpoint=output/'pilot_model.pt'
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},checkpoint)
    del model;gc.collect()
    if not test_only_cpu:torch.cuda.empty_cache()
    restored=make_model(state,tiny=test_only_cpu)
    restored.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True);restored.to(device)
    replay,_=predict(restored,query,test_only_cpu)
    if not np.isfinite(pred).all() or ((pred<0)|(pred>1)).any() or not np.allclose(pred,replay,atol=1e-5,rtol=0):raise ValueError('Same-device serialization replay differs')
    write_npz(output/'predictions.npz',predictions=pred,replay=replay,query_ids=train.id.iloc[split['query']])
    metrics.update(inference_seconds=seconds,replay_max_absolute_error=float(abs(pred-replay).max()))
    write_json(output/'progress.json',dict(status='complete',history=metrics['history']))
    summary=dict(status='complete',source_sha256=source_fingerprint(),fit_rows=len(split['fit']),query_rows=len(split['query']),
        tokens_per_row=24,metrics=metrics,auc=None,submission_written=False,sealed_evaluated=False,
        candidate_eligibility_decided=False,note=NOTE,artifact_sha256={f.name:fingerprint(f) for f in output.iterdir()})
    write_json(output/'resource_summary.json',summary)
    return summary
