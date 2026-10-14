"""Nested calibration of five-member model RNG schedules, followed by fixed test fitting."""
import gc
import hashlib
import multiprocessing
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import tabm_deployment as base
from .artifacts import ensure_manifest, write_json, write_npz
from .nested import SelectionProtocol, inner_split, sealed_split, runtime_versions

SEEDS = (9001, 9002, 9003, 9004, 9005)
CPU_EXPERIMENT = 'tabm_seed_selection_cpu_core_v1'
GPU_EXPERIMENT = 'tabm_seed_selection_finalize_v1'
NOTE = ('One finite control42 versus diversified9001..9005 comparison of actual five-member '
        'probability means. Development selection rows are excluded from all calibration member fits, '
        'preprocessing and round/epoch tuning. A deeper fit-only split tunes rounds/epochs first. '
        'Numeric Cat25% inside core and TabM50% are prospectively fixed; selection requires '
        'diversified blended AUC gain strictly above0.00005, otherwise control. Selection locks '
        'before final GPU fits. Common CPU final LGB fits are independent of the seed decision and '
        'cannot enter selection. No57 models/epochs/weights are imported. Historical development '
        'remains exploratory, not independent confirmation. Sealed rows are final-fitting-only. '
        'Two isolated GPU processes; no shared thread RNG. Full later-cache audit precedes missing '
        'fits. Budget pauses only before new fits; incomplete fits stop without implicit refitting '
        'or optimizer resume. Partial runs never write a CSV. No leaderboard tuning or CPU fallback.')


def source_fingerprint():
    return hashlib.sha256((base.source_fingerprint()+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def digest(run):
    h=hashlib.sha256()
    for p in sorted(Path(run).rglob('*')):
        if p.is_file():h.update((p.relative_to(run).as_posix()+':'+base.fingerprint(p)+'\n').encode())
    return h.hexdigest()


def context(data, config, nconfig, protocol, expected_hashes=None):
    base.validate_config(config,nconfig,'final_test')
    if config.n_splits>len(SEEDS):raise ValueError('Fixed five-member schedule required')
    train,test,sample,y,hashes=base.load_data(data)
    if expected_hashes is not None and hashes!=expected_hashes:raise ValueError('Input hashes differ')
    if nconfig.test_only_cpu and len(train)>1000:raise ValueError('CPU NN fixtures only')
    dev,sealed=sealed_split(y,protocol)
    pool,select=inner_split(dev,y,config.n_splits,protocol)
    tune_fit,tune_valid=inner_split(pool,y,config.n_splits+1,protocol)
    cal,cal_id=base.make_splits(y.iloc[pool].reset_index(drop=True),config.n_splits,42)
    final,final_id=base.make_splits(y,config.n_splits,42)
    frames=pd.concat([train.drop(columns=base.TARGET),train.iloc[select].drop(columns=base.TARGET),test],ignore_index=True)
    labels=pd.concat([y,pd.Series(np.full(len(select)+len(test),-1,dtype=y.dtype))],ignore_index=True)
    cal_held=np.arange(len(train),len(train)+len(select),dtype=np.int64)
    test_held=np.arange(len(train)+len(select),len(frames),dtype=np.int64)
    arrays=dict(train_ids=train.id.to_numpy(),test_ids=test.id.to_numpy(),development=dev,sealed=sealed,
        calibration_pool=pool,selection=select,tune_fit=tune_fit,tune_valid=tune_valid,
        calibration_fold_id=cal_id,final_fold_id=final_id)
    splits={'calibration':[(pool[f],cal_held) for f,_ in cal],
            'final':[(f,test_held) for f,_ in final]}
    if np.intersect1d(np.concatenate([tune_fit,tune_valid]),select).size:
        raise ValueError('Selection entered tuning')
    for fit,_ in splits['calibration']:
        if np.intersect1d(fit,select).size or np.intersect1d(fit,sealed).size:
            raise ValueError('Selection/sealed entered calibration fitting')
    return dict(frames=frames,labels=labels,y=y,sample=sample,hashes=hashes,arrays=arrays,splits=splits)


def manifest(ctx, config, nconfig, protocol, versions, experiment, **extra):
    return dict(schema_version=1,experiment=experiment,source_sha256=source_fingerprint(),
        input_sha256=ctx['hashes'],config=config.to_dict(),nn_config=asdict(nconfig),protocol=asdict(protocol),
        split_sha256=hashlib.sha256(b''.join(a.tobytes() for a in ctx['arrays'].values())).hexdigest(),
        versions=versions,model_seeds=list(SEEDS[:config.n_splits]),feature_seeds=[42+i for i in range(config.n_splits)],
        cat_view='numeric_ratings',cat_weight=.25,tabm_weight=.5,min_selection_gain=.00005,
        architecture=base.nn.ARCHITECTURE,optimizer=base.nn.OPTIMIZER,note=NOTE,**extra)


def stem(stage, member, family, seed):
    return f'{stage}_{member}_{family}_{seed}'


def task_rows(ctx, stage, member):
    if stage=='tune':return ctx['arrays']['tune_fit'],ctx['arrays']['tune_valid']
    return ctx['splits'][stage][member]


def ident(run,stage,member,family,seed,config,lock=None,slot=None):
    value=dict(manifest_sha256=base.fingerprint(run/'manifest.json'),phase='inner' if stage=='tune' else 'member',
        stage=stage,fold=member,family=family,candidate='numeric_ratings' if family=='cat' else f'control_seed{seed}',
        model_seed=seed,feature_seed=(seed if family=='lgb' else 42)+(config.n_splits if stage=='tune' else member))
    if family=='nn':value.update(candidate='tabm',gpu_slot=slot)
    if stage!='tune':
        value.update(fit_lock_sha256=base.fingerprint(run/'fit_lock.json'))
        value['epochs' if family=='nn' else 'rounds']=lock['epochs' if family=='nn' else 'cat_rounds'] if family!='lgb' else lock[str(seed)]
        if stage=='final' and family!='lgb':value['selection_sha256']=base.fingerprint(run/'selection.json')
    return value


def checked_fit(run,ctx,config,nconfig,stage,member,family,seed,lock=None,slot=None):
    fit,held=task_rows(ctx,stage,member);identity=ident(run,stage,member,family,seed,config,lock,slot)
    folder=run/stem(stage,member,family,seed)
    if family=='nn':return base.nn.checked_fit(folder,identity,fit,held,ctx['frames'],ctx['labels'],nconfig)
    return base.checked_tree(folder,identity,fit,held,ctx,config)


def create_tree(run,ctx,config,nconfig,stage,member,family,seed,lock=None):
    identity=ident(run,stage,member,family,seed,config,lock);folder=run/stem(stage,member,family,seed)
    fit,held=task_rows(ctx,stage,member);folder.mkdir();write_json(folder/'identity.json',identity);tick=time.perf_counter()
    key='numeric_ratings' if family=='cat' else f'control_seed{seed}'
    xf,xh=base.tree_features(ctx,family,key,fit,held,identity['feature_seed'])
    tune=stage=='tune';rounds=None if tune else identity['rounds'];cfg=replace(config,seed=seed)
    args=dict(xvalid=xh,yvalid=ctx['labels'].iloc[held]) if tune else dict(rounds=rounds)
    print(f'{folder.name}: {len(fit)} fit / {len(held)} predict; tune={tune}',flush=True)
    if family=='lgb':
        model=base.fit_lgb(xf,ctx['labels'].iloc[fit],cfg,'control',**args)
        p=model.predict_proba(xh)[:,1].astype(np.float64);rounds=int(model.best_iteration_) if tune else rounds
        evaluated=len(model.evals_result_['validation']['auc']) if tune else None;filename='model.txt'
        model.booster_.save_model(str(folder/filename),num_iteration=rounds)
    else:
        model=base.fit_cat(xf,ctx['labels'].iloc[fit],cfg,'CPU' if nconfig.test_only_cpu else 'GPU',**args)
        p=base.cat_predict(model,xh).astype(np.float64);rounds=int(model.get_best_iteration())+1 if tune else rounds
        evaluated=len(model.get_evals_result()['validation']['AUC']) if tune else None;filename='model.cbm'
        model.save_model(str(folder/filename))
    m=dict(identity=identity,seconds=time.perf_counter()-tick,rounds=rounds,evaluated_rounds=evaluated,
        auc=float(roc_auc_score(ctx['labels'].iloc[held],p)) if tune else None,feature_names=list(xf.columns))
    write_npz(folder/'predictions.npz',fit=fit,held=held,fit_ids=ctx['frames'].id.iloc[fit].to_numpy(),
        held_ids=ctx['frames'].id.iloc[held].to_numpy(),fit_y=ctx['labels'].iloc[fit].to_numpy(),
        held_y=ctx['labels'].iloc[held].to_numpy() if tune else np.empty(0,dtype=ctx['labels'].dtype),predictions=p)
    m['artifact_sha256']={k:base.fingerprint(folder/k) for k in ('identity.json','predictions.npz',filename)}
    write_json(folder/'summary.json',m);del model,xf,xh;gc.collect()
    return checked_fit(run,ctx,config,nconfig,stage,member,family,seed,lock)


def create_nn(run,ctx,config,nconfig,stage,member,seed,lock=None,slot=None):
    identity=ident(run,stage,member,'nn',seed,config,lock,slot);folder=run/stem(stage,member,'nn',seed)
    fit,held=task_rows(ctx,stage,member);folder.mkdir();write_json(folder/'identity.json',identity)
    modules=base.nn.torch_preflight(nconfig)[:3];torch=modules[0]
    values=asdict(nconfig);values.update(seed=seed,device='cpu' if nconfig.test_only_cpu else f'cuda:{slot}')
    if not nconfig.test_only_cpu:torch.cuda.set_device(slot)
    tick=time.perf_counter()
    processor,xf,xh=base.nn.prepare_tabm_pair(ctx['frames'].iloc[fit],ctx['frames'].iloc[held],ctx['labels'].iloc[fit],identity['feature_seed'])
    elapsed=time.perf_counter()-tick;meta,a=processor.state()
    write_json(folder/'preprocessing.json',meta);write_npz(folder/'preprocessing.npz',**a)
    print(f'{folder.name}: model seed={seed}, feature seed={identity["feature_seed"]}, GPU={slot}; epochs={None if lock is None else lock["epochs"]}',flush=True)
    p,state,m=base.nn.train_network(processor,xf,xh,ctx['labels'].iloc[fit],SimpleNamespace(**values),*modules,
        tune_y=ctx['labels'].iloc[held] if stage=='tune' else None,fixed_epochs=None if stage=='tune' else lock['epochs'])
    tmp=folder/'model.pt.tmp';torch.save(state,tmp);tmp.replace(folder/'model.pt')
    write_npz(folder/'predictions.npz',fit=fit,held=held,fit_ids=ctx['frames'].id.iloc[fit].to_numpy(),
        held_ids=ctx['frames'].id.iloc[held].to_numpy(),fit_y=ctx['labels'].iloc[fit].to_numpy(),
        held_y=ctx['labels'].iloc[held].to_numpy() if stage=='tune' else np.empty(0,dtype=ctx['labels'].dtype),predictions=p)
    m.update(identity=identity,preprocessing_seconds=elapsed,artifact_sha256={k:base.fingerprint(folder/k) for k in sorted(base.nn.FIT_FILES-{'summary.json'})})
    write_json(folder/'summary.json',m)
    checked_fit(run,ctx,config,nconfig,stage,member,'nn',seed,lock,slot)


def nn_worker(data,run,config_values,nn_values,protocol_values,stage,member,seed,lock,slot,hashes):
    """Spawned process owns its Torch/CUDA RNG and complete fit transaction."""
    config=base.BaselineConfig(**config_values);nconfig=base.nn.TabMConfig(**nn_values)
    ctx=context(data,config,nconfig,SelectionProtocol(**protocol_values),hashes)
    create_nn(Path(run),ctx,config,nconfig,stage,member,seed,lock,slot)


def validate_directory(run, allowed):
    if any(p.name not in allowed or p.is_symlink() for p in run.iterdir()):raise ValueError('Unexpected run files')


def publication(run,arrays,summary):
    write_npz(run/'predictions.npz',**arrays)
    summary['prediction_sha256']=base.fingerprint(run/'predictions.npz');write_json(run/'summary.json',summary)
    return summary


def check_publication(run,arrays,summary):
    present=[(run/k).exists() for k in ('summary.json','predictions.npz')]
    if any(present):
        if not all(present):raise ValueError('Interrupted publication; inspect before recovery')
        saved=base.nn.read(run/'summary.json');sha=saved.pop('prediction_sha256',None)
        elapsed=saved.pop('current_invocation_seconds',None)
        if sha!=base.fingerprint(run/'predictions.npz') or not base.nn.positive(elapsed):raise ValueError('Published bytes/timing differ')
        base.nn.equivalent(saved,summary);base.check_arrays(run/'predictions.npz',arrays)


def cpu_state(run,ctx,config,nconfig):
    allowed={'manifest.json','split.npz','fit_lock.json','predictions.npz','summary.json'}
    allowed|={stem(s,i,'lgb',seed) for seed in base.SEEDS for s,indices in [('tune',[0]),('calibration',range(config.n_splits)),('final',range(config.n_splits))] for i in indices}
    validate_directory(run,allowed);base.check_arrays(run/'split.npz',ctx['arrays'])
    tune={s:checked_fit(run,ctx,config,nconfig,'tune',0,'lgb',s) for s in base.SEEDS}
    lock=None;cache={}
    if (run/'fit_lock.json').exists():
        if any(v is None for v in tune.values()):raise ValueError('CPU lock without complete tuning')
        lock={str(s):tune[s][1]['rounds'] for s in base.SEEDS}
        lock['tuning_summary_sha256']={str(s):base.fingerprint(run/stem('tune',0,'lgb',s)/'summary.json') for s in base.SEEDS}
        if base.nn.read(run/'fit_lock.json')!=lock:raise ValueError('CPU round lock differs')
        cache={(s,i,seed):checked_fit(run,ctx,config,nconfig,s,i,'lgb',seed,lock) for s in ('calibration','final') for i in range(config.n_splits) for seed in base.SEEDS}
    elif any(p.is_dir() and not p.name.startswith('tune_') for p in run.iterdir()):raise ValueError('Member fit before CPU lock')
    return tune,lock,cache


def cpu_aggregate(run,ctx,config,cache):
    arrays={};ready={}
    for stage in ('calibration','final'):
        rows=len(ctx['splits'][stage][0][1]);members=np.full((config.n_splits,rows),np.nan)
        ready[stage]=[i for i in range(config.n_splits) if all(cache.get((stage,i,s)) is not None for s in base.SEEDS)]
        for i in ready[stage]:members[i]=np.column_stack([cache[stage,i,s][0] for s in base.SEEDS]).mean(1)
        arrays[stage+'_lgb_members']=members
    summary=dict(status='complete' if all(len(v)==config.n_splits for v in ready.values()) else 'partial',
        manifest_sha256=base.fingerprint(run/'manifest.json'),completed=ready,auc=None,submission_written=False,note=NOTE)
    return arrays,summary


def run_cpu_core(data,output,config=None,nn_config=None,protocol=None,folds=None,expected_hashes=None):
    begin=time.perf_counter();config=config or base.BaselineConfig();nconfig=nn_config or base.nn.TabMConfig();protocol=protocol or SelectionProtocol()
    ctx=context(data,config,nconfig,protocol,expected_hashes);run=Path(output).resolve()
    input_path=Path(data).resolve()
    if run==input_path or run.is_relative_to(input_path) or input_path.is_relative_to(run):raise ValueError('Separate input/output required')
    ensure_manifest(run,manifest(ctx,config,nconfig,protocol,dict(runtime_versions(),catboost=base.cb.__version__),CPU_EXPERIMENT,compute='CPU LightGBM only'))
    if not (run/'split.npz').exists():
        if {p.name for p in run.iterdir()}!={'manifest.json'}:raise ValueError('Split missing from existing run')
        write_npz(run/'split.npz',**ctx['arrays'])
    tune,lock,cache=cpu_state(run,ctx,config,nconfig)
    a,s=cpu_aggregate(run,ctx,config,cache);check_publication(run,a,s)
    if s['status']=='complete':return base.nn.read(run/'summary.json')
    chosen=list(range(config.n_splits)) if folds is None else list(folds)
    if not chosen or len(set(chosen))!=len(chosen) or any(type(i) is not int or not 0<=i<config.n_splits for i in chosen):raise ValueError('Invalid folds')
    for seed in base.SEEDS:
        if tune[seed] is None:tune[seed]=create_tree(run,ctx,config,nconfig,'tune',0,'lgb',seed)
    if lock is None:
        lock={str(s):tune[s][1]['rounds'] for s in base.SEEDS};lock['tuning_summary_sha256']={str(s):base.fingerprint(run/stem('tune',0,'lgb',s)/'summary.json') for s in base.SEEDS}
        write_json(run/'fit_lock.json',lock);cache={(s,i,k):None for s in ('calibration','final') for i in range(config.n_splits) for k in base.SEEDS}
    for stage in ('calibration','final'):
        for i in chosen:
            for seed in base.SEEDS:
                if cache[stage,i,seed] is None:cache[stage,i,seed]=create_tree(run,ctx,config,nconfig,stage,i,'lgb',seed,lock)
    a,s=cpu_aggregate(run,ctx,config,cache);s['current_invocation_seconds']=time.perf_counter()-begin
    return publication(run,a,s)


def checked_cpu(data,run,expected_hashes=None):
    run=Path(run).resolve();m=base.nn.read(run/'manifest.json');config=base.BaselineConfig(**m['config']);nconfig=base.nn.TabMConfig(**m['nn_config']);protocol=SelectionProtocol(**m['protocol'])
    ctx=context(data,config,nconfig,protocol,expected_hashes)
    if m!=manifest(ctx,config,nconfig,protocol,m['versions'],CPU_EXPERIMENT,compute='CPU LightGBM only'):raise ValueError('CPU manifest differs')
    if set(m['versions'])!={'python','numpy','pandas','lightgbm','sklearn','scipy','platform','catboost'} or any(not isinstance(v,str) or not v for v in m['versions'].values()):raise ValueError('CPU versions differ')
    tune,lock,cache=cpu_state(run,ctx,config,nconfig);a,s=cpu_aggregate(run,ctx,config,cache);check_publication(run,a,s)
    if not (run/'summary.json').is_file() or s['status']!='complete':raise ValueError('Complete CPU producer required')
    return dict(run=run,manifest=m,config=config,nconfig=nconfig,protocol=protocol,context=ctx,arrays=a,
        artifact_sha256=digest(run),manifest_sha256=base.fingerprint(run/'manifest.json'))


def find_cpu_reference(override=None,root='/kaggle/input'):
    folders=[Path(override)] if override is not None else [p.parent for p in Path(root).rglob('manifest.json')]
    matches=[p for p in folders if (p/'manifest.json').is_file() and base.nn.read(p/'manifest.json').get('experiment')==CPU_EXPERIMENT and base.nn.read(p/'manifest.json').get('source_sha256')==source_fingerprint()]
    if len(matches)!=1:raise FileNotFoundError('Attach exactly one complete58 CPU core Output')
    return matches[0]


def selected_seed(selection,i):
    return SEEDS[i] if selection['selected']=='diversified' else 42


def slot_for(stage,i,diversified,nconfig):
    if nconfig.test_only_cpu:return None
    return (1 if diversified else 0) if stage=='calibration' else i%2


def gpu_manifest(ref,versions,compute):
    return manifest(ref['context'],ref['config'],ref['nconfig'],ref['protocol'],versions,GPU_EXPERIMENT,
        cpu_manifest_sha256=ref['manifest_sha256'],cpu_artifact_sha256=ref['artifact_sha256'],compute=compute,
        execution_policy=('serial CPU fixture; process isolation tested separately' if ref['nconfig'].test_only_cpu else
            'two spawned RNG-isolated processes; calibration controlGPU0/challengerGPU1; final member i%2'))


def gpu_state(run,ref):
    ctx=ref['context'];config=ref['config'];nconfig=ref['nconfig'];n=config.n_splits
    allowed={'manifest.json','fit_lock.json','selection.json','predictions.npz','summary.json','submission.csv','resume_import.json'}
    allowed|={stem('tune',0,'cat',42),stem('tune',0,'nn',42)}
    allowed|={stem(stage,i,'cat',42) for stage in ('calibration','final') for i in range(n)}
    allowed|={stem(stage,i,'nn',seed) for stage in ('calibration','final') for i in range(n) for seed in (42,SEEDS[i])}
    validate_directory(run,allowed)
    if (run/'resume_import.json').exists():
        imported=base.nn.read(run/'resume_import.json')
        if set(imported)!={'manifest_sha256','previous_artifact_sha256','immutable_files'} or imported['manifest_sha256']!=base.fingerprint(run/'manifest.json'):
            raise ValueError('Resume provenance differs')
        sha=imported['previous_artifact_sha256']
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):raise ValueError('Resume producer hash differs')
        if not isinstance(imported['immutable_files'],dict) or not imported['immutable_files']:raise ValueError('Resume file inventory missing')
        for relative,sha in imported['immutable_files'].items():
            p=(run/relative).resolve()
            if not p.is_relative_to(run) or not p.is_file() or p.is_symlink() or base.fingerprint(p)!=sha:
                raise ValueError('Imported immutable fit bytes differ')
    tune={f:checked_fit(run,ctx,config,nconfig,'tune',0,f,42,slot=0 if f=='nn' and not nconfig.test_only_cpu else None) for f in ('cat','nn')}
    lock=None;selection=None;cache={}
    if (run/'fit_lock.json').exists():
        if any(v is None for v in tune.values()):raise ValueError('GPU lock without complete tuning')
        lock=dict(epochs=tune['nn'][1]['best_epoch'],cat_rounds=tune['cat'][1]['rounds'],
            tuning_summary_sha256={f:base.fingerprint(run/stem('tune',0,f,42)/'summary.json') for f in tune})
        if base.nn.read(run/'fit_lock.json')!=lock:raise ValueError('GPU fit lock differs')
        for i in range(n):
            cache['calibration',i,'cat',42]=checked_fit(run,ctx,config,nconfig,'calibration',i,'cat',42,lock)
            for seed in (42,SEEDS[i]):cache['calibration',i,'nn',seed]=checked_fit(run,ctx,config,nconfig,'calibration',i,'nn',seed,lock,slot_for('calibration',i,seed!=42,nconfig))
            if all(cache['calibration',i,'nn',s] is not None for s in (42,SEEDS[i])):
                folders=[run/stem('calibration',i,'nn',s) for s in (42,SEEDS[i])]
                if base.nn.read(folders[0]/'preprocessing.json')!=base.nn.read(folders[1]/'preprocessing.json'):raise ValueError('Paired preprocessing differs')
                with np.load(folders[0]/'preprocessing.npz',allow_pickle=False) as a:base.check_arrays(folders[1]/'preprocessing.npz',{k:a[k] for k in a.files})
        if (run/'selection.json').exists():
            selection=derive_selection(run,ref,cache)
            if selection is None or base.nn.read(run/'selection.json')!=selection:raise ValueError('Selection lock differs')
        for i in range(n):
            for f,seeds in [('cat',(42,)),('nn',(42,SEEDS[i]))]:
                for seed in seeds:
                    folder=run/stem('final',i,f,seed)
                    active=selection is not None and (f=='cat' or seed==selected_seed(selection,i))
                    if not active and folder.exists():raise ValueError('Final fitting before selection or unselected seed')
                    if active:cache['final',i,f,seed]=checked_fit(run,ctx,config,nconfig,'final',i,f,seed,lock,slot_for('final',i,False,nconfig) if f=='nn' else None)
    elif any(p.is_dir() and not p.name.startswith('tune_') for p in run.iterdir()):raise ValueError('Member fit before GPU lock')
    if lock is None and any((run/k).exists() for k in ('selection.json','submission.csv')):raise ValueError('Selection/CSV before fit lock')
    return tune,lock,selection,cache


def derive_selection(run,ref,cache):
    n=ref['config'].n_splits
    if any(cache.get(('calibration',i,f,s)) is None for i in range(n) for f,s in [('cat',42),('nn',42),('nn',SEEDS[i])]):return None
    lgb=ref['arrays']['calibration_lgb_members']
    core=.75*lgb+.25*np.array([cache['calibration',i,'cat',42][0] for i in range(n)])
    control=.5*core+.5*np.array([cache['calibration',i,'nn',42][0] for i in range(n)])
    candidate=.5*core+.5*np.array([cache['calibration',i,'nn',SEEDS[i]][0] for i in range(n)])
    y=ref['context']['y'].iloc[ref['context']['arrays']['selection']]
    scores={k:float(roc_auc_score(y,p.mean(0))) for k,p in [('control',control),('diversified',candidate)]}
    delta=scores['diversified']-scores['control']
    dependencies={stem('calibration',i,f,s):base.fingerprint(run/stem('calibration',i,f,s)/'summary.json') for i in range(n) for f,s in [('cat',42),('nn',42),('nn',SEEDS[i])]}
    return dict(selected='diversified' if delta>.00005 else 'control',auc=scores,delta=delta,min_gain=.00005,
        selection_rows=len(y),fit_lock_sha256=base.fingerprint(run/'fit_lock.json'),dependencies=dependencies,
        cpu_artifact_sha256=ref['artifact_sha256'],scope='nested calibration only; historical development remains exploratory',
        sealed_evaluated=False,test_predictions_used=False)


def gpu_aggregate(run,ref,selection,cache):
    n=ref['config'].n_splits;rows=len(ref['context']['sample']);members=np.full((n,rows),np.nan)
    ready=[]
    if selection is not None:
        for i in range(n):
            seed=selected_seed(selection,i)
            if all(cache.get(('final',i,f,s)) is not None for f,s in [('cat',42),('nn',seed)]):
                core=.75*ref['arrays']['final_lgb_members'][i]+.25*cache['final',i,'cat',42][0]
                members[i]=.5*core+.5*cache['final',i,'nn',seed][0];ready.append(i)
    complete=len(ready)==n;mean=members.mean(0) if complete else np.full(rows,np.nan)
    arrays=dict(test_ids=ref['context']['sample'].id.to_numpy(),member_predictions=members,predictions=mean)
    summary=dict(status='complete' if complete else 'partial',manifest_sha256=base.fingerprint(run/'manifest.json'),
        selected=None if selection is None else selection['selected'],selection_auc=None if selection is None else selection['auc'],
        selection_delta=None if selection is None else selection['delta'],completed_final_members=ready,
        submission_written=complete,sealed_evaluated=False,public_lb=None,note=NOTE)
    if complete:summary['submission_sha256']=base.fingerprint(run/'submission.csv') if (run/'submission.csv').is_file() else None
    return arrays,summary


def csv_check(run,ref,arrays):
    expected=ref['context']['sample'].copy();expected[base.TARGET]=arrays['predictions']
    base.nn.probability(arrays['predictions'],len(expected))
    if not np.array_equal(expected.id,arrays['test_ids']) or (run/'submission.csv').read_bytes()!=expected.to_csv(index=False,lineterminator='\n').encode('utf-8'):raise ValueError('CSV IDs/bytes/mean differ')


def run_gpu_finalize(data,cpu_run,output,expected_hashes=None,gpu_budget_seconds=3000,previous_run=None):
    begin=time.perf_counter();ref=checked_cpu(data,cpu_run,expected_hashes);config=ref['config'];nconfig=ref['nconfig'];ctx=ref['context'];run=Path(output).resolve()
    if run==ref['run'] or run.is_relative_to(ref['run']) or ref['run'].is_relative_to(run):raise ValueError('Separate outputs required')
    if type(gpu_budget_seconds) not in (int,float) or not np.isfinite(gpu_budget_seconds) or gpu_budget_seconds<=0:raise ValueError('Positive GPU invocation budget required')
    torch,_,_,compute,versions=base.nn.torch_preflight(nconfig);versions=dict(versions,catboost=base.cb.__version__)
    if ref['manifest']['versions']!={k:versions[k] for k in ref['manifest']['versions']}:raise ValueError('CPU reference arithmetic runtime differs')
    if not nconfig.test_only_cpu and (compute['gpu_count']<2 or torch.cuda.get_device_name(1)!=compute['gpu_name'] or torch.cuda.get_device_properties(1).total_memory!=compute['gpu_total_memory_bytes']):raise ValueError('Two matching GPUs required; no serial fallback')
    compute=dict(compute,cat=base.compute_preflight(config,'CPU' if nconfig.test_only_cpu else 'GPU'))
    wanted=gpu_manifest(ref,versions,compute)
    if previous_run is not None:
        previous=Path(previous_run).resolve()
        if previous==run or previous.is_relative_to(run) or run.is_relative_to(previous):raise ValueError('Separate resume input/output required')
        old=checked_gpu(data,cpu_run,previous,expected_hashes,require_complete=False)
        if old['manifest']!=wanted:raise ValueError('Resume runtime/config/source/producer differs')
        if run.exists() and any(run.iterdir()):raise ValueError('Resume destination must be empty; no overwrite')
        immutable={p.relative_to(previous).as_posix():base.fingerprint(p) for p in previous.rglob('*') if p.is_file()
            and (p.parent!=previous or p.name not in ('predictions.npz','summary.json','submission.csv','resume_import.json'))}
        shutil.copytree(previous,run,dirs_exist_ok=True)
        write_json(run/'resume_import.json',dict(manifest_sha256=base.fingerprint(run/'manifest.json'),
            previous_artifact_sha256=old['artifact_sha256'],immutable_files=immutable))
    ensure_manifest(run,wanted)
    tune,lock,selection,cache=gpu_state(run,ref);a,s=gpu_aggregate(run,ref,selection,cache);check_publication(run,a,s)
    if s['status']=='complete':csv_check(run,ref,a);return base.nn.read(run/'summary.json')
    if (run/'submission.csv').exists():raise ValueError('Orphan/partial CSV; no overwrite')
    def budget_allows(estimate):return time.perf_counter()-begin+estimate<=gpu_budget_seconds
    def save_partial():
        print('GPU invocation budget pause BEFORE missing fit; complete fits preserved; no partial CSV.',flush=True)
        a,s=gpu_aggregate(run,ref,selection,cache);s['current_invocation_seconds']=time.perf_counter()-begin;return publication(run,a,s)
    for f in ('cat','nn'):
        if tune[f] is None:
            if not budget_allows(750 if f=='nn' else 180):return save_partial()
            if f=='cat':tune[f]=create_tree(run,ctx,config,nconfig,'tune',0,'cat',42)
            else:
                create_nn(run,ctx,config,nconfig,'tune',0,42,slot=0 if not nconfig.test_only_cpu else None)
                tune[f]=checked_fit(run,ctx,config,nconfig,'tune',0,'nn',42,slot=0 if not nconfig.test_only_cpu else None)
    if lock is None:
        lock=dict(epochs=tune['nn'][1]['best_epoch'],cat_rounds=tune['cat'][1]['rounds'],tuning_summary_sha256={f:base.fingerprint(run/stem('tune',0,f,42)/'summary.json') for f in tune})
        write_json(run/'fit_lock.json',lock)
    print(f'Nested fit lock: epochs={lock["epochs"]}, cat rounds={lock["cat_rounds"]}',flush=True)
    executor=None
    try:
        if not nconfig.test_only_cpu:executor=ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'))
        def nn_jobs(jobs,stage):
            futures=[]
            for i,seed,slot in jobs:
                args=(str(data),str(run),config.to_dict(),asdict(nconfig),asdict(ref['protocol']),stage,i,seed,lock,slot,ctx['hashes'])
                if executor is None:nn_worker(*args)
                else:futures.append(executor.submit(nn_worker,*args))
            for future in futures:future.result()
            for i,seed,slot in jobs:cache[stage,i,'nn',seed]=checked_fit(run,ctx,config,nconfig,stage,i,'nn',seed,lock,slot)
        for i in range(config.n_splits):
            if cache.get(('calibration',i,'cat',42)) is None:
                if not budget_allows(90):return save_partial()
                cache['calibration',i,'cat',42]=create_tree(run,ctx,config,nconfig,'calibration',i,'cat',42,lock)
            jobs=[(i,seed,slot_for('calibration',i,seed!=42,nconfig)) for seed in (42,SEEDS[i]) if cache.get(('calibration',i,'nn',seed)) is None]
            if jobs:
                if not budget_allows(lock['epochs']*12+45):return save_partial()
                nn_jobs(jobs,'calibration')
        if selection is None:
            _,_,_,cache=gpu_state(run,ref)
            selection=derive_selection(run,ref,cache);write_json(run/'selection.json',selection)
        print('Locked seed selection:',selection,flush=True)
        for i in range(config.n_splits):
            if cache.get(('final',i,'cat',42)) is None:
                if not budget_allows(90):return save_partial()
                cache['final',i,'cat',42]=create_tree(run,ctx,config,nconfig,'final',i,'cat',42,lock)
        for first in range(0,config.n_splits,2):
            jobs=[(i,selected_seed(selection,i),slot_for('final',i,False,nconfig)) for i in range(first,min(first+2,config.n_splits)) if cache.get(('final',i,'nn',selected_seed(selection,i))) is None]
            if jobs:
                if not budget_allows(lock['epochs']*18+45):return save_partial()
                nn_jobs(jobs,'final')
    finally:
        if executor is not None:executor.shutdown(wait=True)
    a,s=gpu_aggregate(run,ref,selection,cache)
    if s['status']=='complete':
        result=ctx['sample'].copy();result[base.TARGET]=a['predictions'];base.nn.probability(a['predictions'],len(result))
        tmp=run/'submission.csv.tmp';tmp.write_bytes(result.to_csv(index=False,lineterminator='\n').encode('utf-8'));tmp.replace(run/'submission.csv')
        a,s=gpu_aggregate(run,ref,selection,cache);csv_check(run,ref,a)
    s['current_invocation_seconds']=time.perf_counter()-begin
    result=publication(run,a,s);gpu_state(run,ref)
    return result


def checked_gpu(data,cpu_run,output,expected_hashes=None,require_complete=True):
    ref=checked_cpu(data,cpu_run,expected_hashes);run=Path(output).resolve();m=base.nn.read(run/'manifest.json')
    if m!=gpu_manifest(ref,m['versions'],m['compute']):raise ValueError('GPU manifest differs')
    if ref['manifest']['versions']!={k:m['versions'].get(k) for k in ref['manifest']['versions']}:raise ValueError('Arithmetic runtime differs')
    if (set(m['versions'])!=set(ref['manifest']['versions'])|{'torch','tabm','rtdl_num_embeddings'}
            or any(not isinstance(v,str) or not v for v in m['versions'].values())
            or m['versions']['tabm']!='0.0.3' or m['versions']['rtdl_num_embeddings']!='0.0.12'):
        raise ValueError('GPU package provenance differs')
    if not ref['nconfig'].test_only_cpu and (m['compute'].get('gpu_count',0)<2 or m['compute'].get('amp')!='float16' or m['compute'].get('device')!='cuda:0' or m['compute'].get('deterministic_gpu') is not False):raise ValueError('GPU provenance differs')
    compute=m['compute'];cat=compute.get('cat',{})
    if set(compute)!={'device','amp','cuda_version','gpu_count','gpu_name','gpu_total_memory_bytes','deterministic_gpu','cat'}:
        raise ValueError('Compute fields differ')
    if ref['nconfig'].test_only_cpu:
        if compute['gpu_count']!=0 or compute['amp']!='disabled' or compute['device']!='cpu' or cat!={'cat_device':'CPU','lgb_device':'CPU','meta_device':'CPU'}:raise ValueError('CPU fixture provenance differs')
    elif (not compute['cuda_version'] or not compute['gpu_name'] or not base.nn.positive(compute['gpu_total_memory_bytes'])
            or set(cat)!={'cat_device','devices','gpu_count','gpu_hardware_driver','gpu_schema_smoke','lgb_device','meta_device','deterministic_gpu'}
            or cat['cat_device']!='GPU' or cat['devices']!='0' or cat['gpu_count']<2 or cat['gpu_schema_smoke'] is not True
            or cat['lgb_device']!='CPU' or cat['meta_device']!='CPU' or cat['deterministic_gpu'] is not False
            or not isinstance(cat['gpu_hardware_driver'],str) or not cat['gpu_hardware_driver']):
        raise ValueError('GPU hardware/driver provenance differs')
    tune,lock,selection,cache=gpu_state(run,ref);a,s=gpu_aggregate(run,ref,selection,cache);check_publication(run,a,s)
    if not (run/'summary.json').is_file() or require_complete and s['status']!='complete':raise ValueError('Complete saved producer required')
    if s['status']=='complete':csv_check(run,ref,a)
    elif (run/'submission.csv').exists():raise ValueError('Partial CSV forbidden')
    return dict(reference=ref,manifest=m,arrays=a,selection=selection,summary=s,artifact_sha256=digest(run))
