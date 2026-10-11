"""Arithmetic-only learning-rate/Cat pair, including complete control provenance."""
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score

from . import capacity127_comparison as capacity
from . import learning_rate_comparison as learning_rate
from . import regularization_comparison as reference_stage
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .cat_cross_comparison import read
from .data import load_data
from .diversity import choose_weight
from .nested import SelectionProtocol, inner_split, runtime_versions, sealed_split
from .regularization_blend import checked_producer, equivalent

EXPERIMENT = 'learning_rate_shared_cat_arithmetic_v1'
COLUMNS = (*learning_rate.VARIANTS, 'selected')
NOTE = ('Arithmetic-only pairing of complete stage48 CPU LGB learning rates and '
        'stage44 Cat predictions. Audit both complete producers and any stage45 '
        'control reference before consumer writes. Control inner LGB selects the '
        'Cat view/weight shared by both rate arms; challenger inner blend gain '
        '> min_inner_gain adopts lr025, otherwise control. Different producer '
        'runtimes are explicit; only arithmetic crosses runtimes, no fitting cache '
        'import, model fitting, outer selection, sealed scoring, test prediction '
        'or submission. Historical development remains exploratory. Deployment '
        'requires a new global inner lock; Public scores do not tune this batch.')


def source_fingerprint():
    return hashlib.sha256((learning_rate.source_fingerprint()+capacity.source_fingerprint()
        +Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def checked_learning_rate_producer(run, reference_run, ids, dev, sealed, train, y, hashes):
    # The existing reader accepts a parameter-function adapter; never change a
    # producer module or relax its identity to consume a different experiment.
    names = ('EXPERIMENT', 'source_fingerprint', 'NOTE', 'SEEDS', 'REPRESENTATION',
             'VARIANTS', 'replace', 'check_arrays', 'MODELS', 'derive_lock', 'aggregate', 'COLUMNS')
    adapter = SimpleNamespace(**{k:getattr(learning_rate,k) for k in names},
                              regularization_parameters=learning_rate.learning_rate_parameters)
    a = checked_producer(run, adapter, ids, dev, sealed, train, y, hashes)
    m, cfg, protocol = a['manifest'], a['config'], a['protocol']
    reference = None
    if m.get('control_reference') is not None:
        if reference_run is None:
            raise ValueError('Stage48 control reference requires complete stage45 producer')
        reference = checked_producer(reference_run, reference_stage, ids, dev, sealed, train, y, hashes)
        if (reference['config'] != cfg or reference['protocol'] != protocol
                or reference['manifest']['versions'] != m['versions']):
            raise ValueError('Referenced stage45 config/protocol/runtime differs')
        for seed in learning_rate.SEEDS:
            scfg = learning_rate.replace(cfg, seed=seed)
            if learning_rate.learning_rate_parameters(scfg, 'control') != reference_stage.regularization_parameters(scfg, 'control'):
                raise ValueError('Control reference parameters differ')
        learning_rate.check_reference_controls(a['cached'], reference, cfg)
    elif reference_run is not None:
        raise ValueError('Standalone stage48 does not declare a control reference')
    reference_identity = None if reference is None else dict(
        experiment=reference_stage.EXPERIMENT, source_sha256=reference['manifest']['source_sha256'],
        manifest_sha256=reference['manifest_sha256'], artifact_sha256=reference['artifact_sha256'])
    expected = dict(schema_version=1, experiment=learning_rate.EXPERIMENT, input_sha256=hashes,
        source_sha256=learning_rate.source_fingerprint(), config=cfg.to_dict(), versions=m['versions'],
        compute={'lgb_device':'CPU'}, protocol={k:v for k,v in protocol.to_dict().items() if k not in ('candidates','tie_break')},
        split_sha256=m['split_sha256'], variants=list(learning_rate.VARIANTS), lgb_representation=learning_rate.REPRESENTATION,
        lgb_seeds=list(learning_rate.SEEDS), lgb_seed_weights=[1/3]*3,
        lgb_parameters={v:{str(s):learning_rate.learning_rate_parameters(learning_rate.replace(cfg,seed=s),v)
                          for s in learning_rate.SEEDS} for v in learning_rate.VARIANTS},
        adoption_rule='best inner challenger minus control > min_inner_gain; ties in variant order; otherwise control',
        round_rule='per-model shared inner holdout; lock before outer fitting',
        outer_early_stopping=False, sealed_evaluated=False, submission_written=False,
        note=learning_rate.NOTE, control_reference=reference_identity)
    if m != expected:
        raise ValueError('Complete stage48 manifest/reference identity differs')
    a['reference_identity'] = reference_identity
    return a


def derive_blend_lock(output, fold, a, b, labels, protocol):
    control=learning_rate.lgb_average(a,'control')
    weights,scores={},{}
    for view in capacity.VIEWS:
        weights[view],scores[view]=choose_weight(labels,control,b['cat',view][0],protocol.min_inner_gain)
    gain=scores[capacity.VIEWS[1]][str(weights[capacity.VIEWS[1]])]-scores[capacity.VIEWS[0]][str(weights[capacity.VIEWS[0]])]
    view=capacity.VIEWS[1] if gain>protocol.min_inner_gain else capacity.VIEWS[0]
    weight=weights[view]
    auc={v:float(roc_auc_score(labels,(1-weight)*learning_rate.lgb_average(a,v)+weight*b['cat',view][0]))
        for v in learning_rate.VARIANTS}
    challenger=max(learning_rate.VARIANTS[1:],key=lambda v:auc[v])
    selected=challenger if auc[challenger]-auc['control']>protocol.min_inner_gain else 'control'
    return dict(fold=fold,manifest_sha256=fingerprint(output/'manifest.json'),
        control_cat_weights=weights,control_cat_inner_scores=scores,view=view,cat_weight=weight,
        inner_blend_auc=auc,selected_variant=selected,selection_scope='inner only; control Cat view/weight shared by all arms',
        outer_labels_used=False,sealed_labels_used=False,leaderboard_used=False)


def run_learning_rate_blend(data, learning_rate_run, capacity_run, output, expected_hashes=None, reference_run=None):
    started=time.perf_counter()
    data,output=Path(data).resolve(),Path(output).resolve()
    sources=[data,Path(learning_rate_run).resolve(),Path(capacity_run).resolve()]
    if reference_run is not None: sources.append(Path(reference_run).resolve())
    if any(output==p or output in p.parents or p in output.parents for p in sources):
        raise ValueError('Consumer output must be separate from producer/data folders')
    train,_,_,y,hashes=load_data(data)
    if expected_hashes is not None and hashes!=expected_hashes:raise ValueError('Competition hashes differ')
    ids=train.id.to_numpy()
    first=read(Path(learning_rate_run)/'manifest.json')
    protocol=SelectionProtocol(**{k:v for k,v in first['protocol'].items() if k in SelectionProtocol.__dataclass_fields__})
    dev,sealed=sealed_split(y,protocol)
    # Both complete producers are audited before creating any consumer artifacts.
    a=checked_learning_rate_producer(learning_rate_run,reference_run,ids,dev,sealed,train,y,hashes)
    b=checked_producer(capacity_run,capacity,ids,dev,sealed,train,y,hashes)
    if a['config']!=b['config'] or a['protocol']!=b['protocol'] or not np.array_equal(a['fold_id'],b['fold_id']):
        raise ValueError('Paired producer config/protocol/folds differ')
    manifest=dict(schema_version=1,experiment=EXPERIMENT,input_sha256=hashes,source_sha256=source_fingerprint(),
        learning_rate_manifest_sha256=a['manifest_sha256'],capacity_manifest_sha256=b['manifest_sha256'],
        control_reference=a['reference_identity'],
        producer_artifact_sha256={'learning_rate':a['artifact_sha256'],'capacity':b['artifact_sha256']},
        producer_versions={'learning_rate':a['manifest']['versions'],'capacity':b['manifest']['versions']},
        producer_compute={'learning_rate':a['manifest']['compute'],'capacity':b['manifest']['compute']},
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
        values=[(1-lock['cat_weight'])*learning_rate.lgb_average(a['cached'][fold][2],v)+lock['cat_weight']*cat
            for v in learning_rate.VARIANTS]
        p=np.column_stack((*values,values[learning_rate.VARIANTS.index(lock['selected_variant'])]))
        predictions[valid]=p
        auc={k:float(roc_auc_score(a['y'].iloc[valid],p[:,i])) for i,k in enumerate(COLUMNS)}
        metrics.append(dict(fold=fold,auc=auc,selected_delta=auc['selected']-auc['control'],
            selected_variant=lock['selected_variant'],cat_view=lock['view'],cat_weight=lock['cat_weight']))
    auc={k:float(roc_auc_score(a['y'],predictions[:,i])) for i,k in enumerate(COLUMNS)}
    arrays=dict(ids=a['train'].id.to_numpy(),y=a['y'].to_numpy(),fold_id=a['fold_id'],columns=np.array(COLUMNS),predictions=predictions)
    summary=dict(status='complete',manifest_sha256=fingerprint(output/'manifest.json'),folds=metrics,
        pooled_auc=auc,variant_deltas={v:auc[v]-auc['control'] for v in learning_rate.VARIANTS[1:]},
        selected_delta=auc['selected']-auc['control'],fold_wins=sum(m['selected_delta']>0 for m in metrics),
        fold_losses=sum(m['selected_delta']<0 for m in metrics),fold_ties=sum(m['selected_delta']==0 for m in metrics),
        producer_max_auc_rounding=max(a['max_auc_rounding'],b['max_auc_rounding']),
        fitting_performed=False,sealed_evaluated=False,submission_written=False,note=NOTE)
    if (output/'predictions.npz').exists():learning_rate.check_arrays(output/'predictions.npz',arrays)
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
