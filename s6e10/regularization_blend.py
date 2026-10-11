"""Arithmetic-only paired regularization/Cat evaluation from checked producers."""
import hashlib
import math
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from . import capacity127_comparison as capacity
from . import regularization_comparison as regularization
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .cat_cross_comparison import checked_prediction, identity, read
from .data import load_data
from .diversity import choose_weight
from .models import BaselineConfig
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .split import make_splits

EXPERIMENT = 'regularization_shared_cat_arithmetic_v1'
COLUMNS = (*regularization.VARIANTS,'selected')
NOTE = ('Arithmetic-only evaluation of all three frozen stage45 LGB63 variants with '
        'stage44 GPU/CPU Cat predictions on identical verified partitions. Producer '
        'source/data/parameters/rounds/locks/predictions and full summaries are audited. '
        'Different producer runtimes are recorded explicitly; no fitting caches are '
        'imported into a new training run. The control inner LGB average selects Cat '
        'view/weight, shared by all regularization arms. Best inner challenger gain '
        '> min_inner_gain selects it; otherwise control. No outer weight or parameter '
        'selection, fitting, sealed scoring, test prediction or submission. Historical '
        'development remains exploratory; deployment requires a new global inner lock.')


def source_fingerprint():
    return hashlib.sha256((capacity.source_fingerprint()+regularization.source_fingerprint()
        +Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def equivalent(actual, expected, location='root'):
    """Exact structure/decisions; AUC arithmetic may round across sklearn runtimes."""
    if isinstance(actual,dict):
        if not isinstance(expected,dict) or set(actual)!=set(expected):
            raise ValueError(f'{location}: keys differ')
        return max((equivalent(actual[k],expected[k],location+'.'+str(k)) for k in actual),default=0.)
    if isinstance(actual,list):
        if not isinstance(expected,list) or len(actual)!=len(expected):
            raise ValueError(f'{location}: list differs')
        return max((equivalent(a,b,location+f'[{i}]') for i,(a,b) in enumerate(zip(actual,expected))),default=0.)
    if isinstance(actual,float):
        if type(expected) not in (float,int) or not math.isfinite(actual) or not math.isfinite(expected):
            raise ValueError(f'{location}: nonfinite/type differs')
        error=abs(actual-expected)
        if error>1e-15:raise ValueError(f'{location}: numeric value differs')
        return error
    if type(actual)!=type(expected) or actual!=expected:raise ValueError(f'{location}: value differs')
    return 0.


def checked_producer(run, stage, ids, dev, sealed, train, y, hashes):
    """Read a complete producer; never fit or repair any missing checkpoint."""
    run=Path(run).resolve()
    manifest=read(run/'manifest.json')
    if (manifest.get('schema_version')!=1 or manifest.get('experiment')!=stage.EXPERIMENT
            or manifest.get('source_sha256')!=stage.source_fingerprint()
            or manifest.get('input_sha256')!=hashes or manifest.get('note')!=stage.NOTE):
        raise ValueError('Producer source/data/experiment differs')
    config=BaselineConfig(**manifest['config'])
    protocol=SelectionProtocol(**{k:v for k,v in manifest['protocol'].items() if k in SelectionProtocol.__dataclass_fields__})
    if (config.seed!=42 or manifest['protocol']!={k:v for k,v in protocol.to_dict().items() if k not in ('candidates','tie_break')}
            or manifest.get('outer_early_stopping') is not False or manifest.get('sealed_evaluated') is not False
            or manifest.get('submission_written') is not False or manifest.get('lgb_seeds')!=list(stage.SEEDS)
            or manifest.get('lgb_seed_weights')!=[1/3]*3 or manifest.get('lgb_representation')!=stage.REPRESENTATION
            or manifest['compute'].get('lgb_device')!='CPU'):
        raise ValueError('Producer protocol/compute differs')
    if stage is capacity:
        variants,parameters=stage.CAPACITIES,stage.capacity_parameters
        device=manifest['compute'].get('cat_device')
        if (device not in ('CPU','GPU') or manifest.get('capacities')!=list(variants)
                or manifest.get('cat_views')!=list(stage.VIEWS) or manifest.get('cat_weight_grid')!=list(stage.WEIGHTS)
                or manifest.get('cat_parameters')!=stage.stack_cat_parameters(config,device)):
            raise ValueError('Cat/capacity parameters differ')
        if device=='GPU' and (manifest['compute'].get('gpu_schema_smoke') is not True
                or manifest['compute'].get('devices')!='0' or manifest['compute'].get('gpu_count',0)<1
                or not manifest['compute'].get('gpu_hardware_driver')):
            raise ValueError('GPU producer preflight missing')
    else:
        variants,parameters=stage.VARIANTS,stage.regularization_parameters
        device=None
        if manifest.get('variants')!=list(variants):raise ValueError('Regularization variants differ')
    expected={v:{str(s):parameters(stage.replace(config,seed=s),v) for s in stage.SEEDS} for v in variants}
    if manifest.get('lgb_parameters')!=expected:raise ValueError('LGB parameters differ')
    version_keys={'python','numpy','pandas','lightgbm','sklearn','scipy','platform'}
    if stage is capacity:version_keys.add('catboost')
    if (not isinstance(manifest.get('versions'),dict) or set(manifest['versions'])!=version_keys
            or any(not isinstance(v,str) or not v for v in manifest['versions'].values())):
        raise ValueError('Producer runtime missing')
    actual_dev,actual_sealed=sealed_split(y,protocol)
    # y is full training data until the consumer establishes the shared split.
    if not np.array_equal(dev,actual_dev) or not np.array_equal(sealed,actual_sealed):
        raise ValueError('Producer development/sealed split differs')
    labels=y.iloc[dev].reset_index(drop=True)
    frames=train.iloc[dev].reset_index(drop=True)
    splits,fold_id=make_splits(labels,config.n_splits,protocol.outer_seed)
    digest=hashlib.sha256(ids.tobytes()+dev.tobytes()+sealed.tobytes()+fold_id.tobytes()).hexdigest()
    if manifest.get('split_sha256')!=digest:raise ValueError('Producer split digest differs')
    stage.check_arrays(run/'split.npz',dict(ids=ids,development=dev,sealed=sealed,development_fold_id=fold_id))
    allowed={'manifest.json','split.npz','predictions.npz','summary.json'}
    for f in range(config.n_splits):
        allowed.add(f'lock_{f}.json')
        allowed.update(f'{phase}_{f}_{family}_{key}{suffix}' for phase in ('inner','outer')
            for family,key,_ in stage.MODELS for suffix in ('.json','.npz'))
    if any(p.is_symlink() or not p.is_file() for p in run.iterdir()) or {p.name for p in run.iterdir()}!=allowed:
        raise ValueError('Complete producer files missing or unexpected')
    cached,max_rounding={},0.
    for fold,(outer_fit,outer_valid) in enumerate(splits):
        fit,valid=inner_split(outer_fit,labels,fold,protocol)
        inner,outer={},{}
        for family,key,seed in stage.MODELS:
            pred,meta=checked_prediction(run,f'inner_{fold}_{family}_{key}',identity(run,fold,family,key,seed,'inner'),fit,valid)
            if (type(meta.get('rounds')) is not int or type(meta.get('evaluated_rounds')) is not int
                    or not 1<=meta['rounds']<=meta['evaluated_rounds']<config.max_rounds):
                raise ValueError('Inner rounds/cap differ')
            max_rounding=max(max_rounding,equivalent(float(roc_auc_score(labels.iloc[valid],pred)),meta.get('auc')))
            inner[family,key]=pred,meta
        lock=read(run/f'lock_{fold}.json')
        max_rounding=max(max_rounding,equivalent(stage.derive_lock(run,fold,inner,labels.iloc[valid],protocol),lock))
        for family,key,seed in stage.MODELS:
            expected=dict(identity(run,fold,family,key,seed,'outer'),lock_sha256=fingerprint(run/f'lock_{fold}.json'),
                rounds=lock['rounds'][f'{family}_{key}'])
            outer[family,key]=checked_prediction(run,f'outer_{fold}_{family}_{key}',expected,outer_fit,outer_valid)
        cached[fold]=inner,lock,outer
    arguments=(run,cached,splits,labels,config)
    predictions,summary=stage.aggregate(*arguments,device) if stage is capacity else stage.aggregate(*arguments)
    saved=read(run/'summary.json')
    elapsed=saved.pop('current_invocation_seconds',None)
    if summary['status']!='complete' or type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<0:
        raise ValueError('Producer incomplete/runtime invalid')
    max_rounding=max(max_rounding,equivalent(summary,saved))
    stage.check_arrays(run/'predictions.npz',dict(ids=frames.id.to_numpy(),y=labels.to_numpy(),fold_id=fold_id,
        columns=np.array(stage.COLUMNS),predictions=predictions))
    content=hashlib.sha256()
    for name in sorted(allowed):content.update((name+':'+fingerprint(run/name)+'\n').encode())
    return dict(run=run,manifest=manifest,manifest_sha256=fingerprint(run/'manifest.json'),artifact_sha256=content.hexdigest(),config=config,
        protocol=protocol,cached=cached,splits=splits,fold_id=fold_id,y=labels,train=frames,max_auc_rounding=max_rounding)


def derive_blend_lock(output, fold, a, b, labels, protocol):
    control=regularization.lgb_average(a,'control')
    weights,scores={},{}
    for view in capacity.VIEWS:
        weights[view],scores[view]=choose_weight(labels,control,b['cat',view][0],protocol.min_inner_gain)
    gain=scores[capacity.VIEWS[1]][str(weights[capacity.VIEWS[1]])]-scores[capacity.VIEWS[0]][str(weights[capacity.VIEWS[0]])]
    view=capacity.VIEWS[1] if gain>protocol.min_inner_gain else capacity.VIEWS[0]
    weight=weights[view]
    auc={v:float(roc_auc_score(labels,(1-weight)*regularization.lgb_average(a,v)+weight*b['cat',view][0]))
        for v in regularization.VARIANTS}
    challenger=max(regularization.VARIANTS[1:],key=lambda v:auc[v])
    selected=challenger if auc[challenger]-auc['control']>protocol.min_inner_gain else 'control'
    return dict(fold=fold,manifest_sha256=fingerprint(output/'manifest.json'),
        control_cat_weights=weights,control_cat_inner_scores=scores,view=view,cat_weight=weight,
        inner_blend_auc=auc,selected_variant=selected,selection_scope='inner only; control Cat view/weight shared by all arms',
        outer_labels_used=False,sealed_labels_used=False,leaderboard_used=False)


def run_regularization_blend(data, regularization_run, capacity_run, output, expected_hashes=None):
    started=time.perf_counter()
    data,output=Path(data).resolve(),Path(output).resolve()
    sources=[data,Path(regularization_run).resolve(),Path(capacity_run).resolve()]
    if any(output==p or output in p.parents or p in output.parents for p in sources):
        raise ValueError('Consumer output must be separate from producer/data folders')
    train,_,_,y,hashes=load_data(data)
    if expected_hashes is not None and hashes!=expected_hashes:raise ValueError('Competition hashes differ')
    ids=train.id.to_numpy()
    first=read(Path(regularization_run)/'manifest.json')
    protocol=SelectionProtocol(**{k:v for k,v in first['protocol'].items() if k in SelectionProtocol.__dataclass_fields__})
    dev,sealed=sealed_split(y,protocol)
    # Both complete producers are audited before creating any consumer artifacts.
    a=checked_producer(regularization_run,regularization,ids,dev,sealed,train,y,hashes)
    b=checked_producer(capacity_run,capacity,ids,dev,sealed,train,y,hashes)
    if a['config']!=b['config'] or a['protocol']!=b['protocol'] or not np.array_equal(a['fold_id'],b['fold_id']):
        raise ValueError('Paired producer config/protocol/folds differ')
    manifest=dict(schema_version=1,experiment=EXPERIMENT,input_sha256=hashes,source_sha256=source_fingerprint(),
        regularization_manifest_sha256=a['manifest_sha256'],capacity_manifest_sha256=b['manifest_sha256'],
        producer_artifact_sha256={'regularization':a['artifact_sha256'],'capacity':b['artifact_sha256']},
        producer_versions={'regularization':a['manifest']['versions'],'capacity':b['manifest']['versions']},
        producer_compute={'regularization':a['manifest']['compute'],'capacity':b['manifest']['compute']},
        arithmetic_versions=runtime_versions(),config=a['config'].to_dict(),protocol=first['protocol'],
        cross_runtime_arithmetic_only=True,fitting_performed=False,outer_labels_used_for_selection=False,
        sealed_evaluated=False,submission_written=False,note=NOTE)
    ensure_manifest(output,manifest)
    allowed={'manifest.json','predictions.npz','summary.json',*(f'lock_{f}.json' for f in range(a['config'].n_splits))}
    if any(p.name not in allowed or not p.is_file() or p.is_symlink() for p in output.iterdir()):
        raise ValueError('Unexpected consumer files')
    if (output/'summary.json').exists() and any(not (output/f'lock_{f}.json').is_file() for f in range(a['config'].n_splits)):
        raise ValueError('Published consumer lock missing')
    predictions=np.full((len(a['y']),len(COLUMNS)),np.nan)
    metrics=[]
    locks=[]
    for fold,(_,valid) in enumerate(a['splits']):
        _,inner_valid=inner_split(a['splits'][fold][0],a['y'],fold,a['protocol'])
        lock=derive_blend_lock(output,fold,a['cached'][fold][0],b['cached'][fold][0],a['y'].iloc[inner_valid],a['protocol'])
        path=output/f'lock_{fold}.json'
        if path.exists():equivalent(lock,read(path))
        locks.append(lock)
        cat=b['cached'][fold][2]['cat',lock['view']][0]
        values=[(1-lock['cat_weight'])*regularization.lgb_average(a['cached'][fold][2],v)+lock['cat_weight']*cat
            for v in regularization.VARIANTS]
        p=np.column_stack((*values,values[regularization.VARIANTS.index(lock['selected_variant'])]))
        predictions[valid]=p
        auc={k:float(roc_auc_score(a['y'].iloc[valid],p[:,i])) for i,k in enumerate(COLUMNS)}
        metrics.append(dict(fold=fold,auc=auc,selected_delta=auc['selected']-auc['control'],
            selected_variant=lock['selected_variant'],cat_view=lock['view'],cat_weight=lock['cat_weight']))
    auc={k:float(roc_auc_score(a['y'],predictions[:,i])) for i,k in enumerate(COLUMNS)}
    arrays=dict(ids=a['train'].id.to_numpy(),y=a['y'].to_numpy(),fold_id=a['fold_id'],columns=np.array(COLUMNS),predictions=predictions)
    summary=dict(status='complete',manifest_sha256=fingerprint(output/'manifest.json'),folds=metrics,
        pooled_auc=auc,variant_deltas={v:auc[v]-auc['control'] for v in regularization.VARIANTS[1:]},
        selected_delta=auc['selected']-auc['control'],fold_wins=sum(m['selected_delta']>0 for m in metrics),
        fold_losses=sum(m['selected_delta']<0 for m in metrics),fold_ties=sum(m['selected_delta']==0 for m in metrics),
        producer_max_auc_rounding=max(a['max_auc_rounding'],b['max_auc_rounding']),
        fitting_performed=False,sealed_evaluated=False,submission_written=False,note=NOTE)
    if (output/'predictions.npz').exists():regularization.check_arrays(output/'predictions.npz',arrays)
    if (output/'summary.json').exists():
        saved=read(output/'summary.json');saved.pop('current_invocation_seconds',None)
        equivalent(summary,saved)
        if not (output/'predictions.npz').exists():raise ValueError('Saved consumer arrays missing')
    # Only after all saved states pass do we publish locks and summary.
    for fold,lock in enumerate(locks):write_json(output/f'lock_{fold}.json',lock)
    summary['current_invocation_seconds']=time.perf_counter()-started
    write_npz(output/'predictions.npz',**arrays)
    write_json(output/'summary.json',summary)
    print(f'Checked arithmetic only; selected delta={summary["selected_delta"]}',flush=True)
    return summary
