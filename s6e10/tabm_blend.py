"""Audited arithmetic-only TabM contribution to the stage46 control blend."""
import hashlib
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

from . import capacity127_comparison as capacity
from . import regularization_comparison as regularization
from . import tabm_comparison as tabm
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint
from .data import load_data
from .diversity import choose_weight
from .nested import inner_split, runtime_versions
from .regularization_blend import checked_producer, equivalent

EXPERIMENT='tabm_shared_core_arithmetic_v1'
WEIGHTS=(0.,.1,.25,.5,1.)
COLUMNS=('lgb_control','tabm','core_blend','fixed_tabm25','selected')
NOTE=('Arithmetic-only comparison of complete audited53 TabM,45 CPU LGB63 equal seeds42/2026/3407 '
      'control and44 Cat predictions on identical partitions. The control-inner LGB selects '
      'Cat view/weight exactly as46; this baseline is shared. NN weight0/.1/.25/.5/1 uses inner '
      'AUC only, strict gain>0.00005 else0 and first/zero tie preference. Fixed25% diagnostic '
      'and standalone NN are reported without outer-based adoption. Runtime differences are '
      'explicit arithmetic only, never fitting-cache imports. No fitting, public OOF, sealed '
      'scoring, final test prediction or CSV; historical development remains exploratory.')


def source_fingerprint():
    return hashlib.sha256((tabm.source_fingerprint()+capacity.source_fingerprint()+regularization.source_fingerprint()
        +Path(__file__).with_name('regularization_blend.py').read_text(encoding='utf-8')
        +Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def choose_tabm_weight(y,core,nn,threshold):
    tabm.probability(np.asarray(core),len(y));tabm.probability(np.asarray(nn),len(y))
    scores={str(w):float(roc_auc_score(y,(1-w)*core+w*nn)) for w in WEIGHTS}
    w=max(WEIGHTS,key=lambda v:scores[str(v)])
    if scores[str(w)]-scores['0.0']<=threshold:w=0.
    return w,scores


def derive_lock(output,fold,a,b,nn,y,protocol):
    control=regularization.lgb_average(a,'control');weights={};scores={}
    for view in capacity.VIEWS:
        weights[view],scores[view]=choose_weight(y,control,b['cat',view][0],protocol.min_inner_gain)
    v0,v1=capacity.VIEWS
    gain=scores[v1][str(weights[v1])]-scores[v0][str(weights[v0])]
    view=v1 if gain>protocol.min_inner_gain else v0;cw=weights[view]
    core=(1-cw)*control+cw*b['cat',view][0]
    weight,nscores=choose_tabm_weight(y,core,nn,protocol.min_inner_gain)
    return dict(fold=fold,manifest_sha256=fingerprint(output/'manifest.json'),cat_weights=weights,
        cat_inner_scores=scores,cat_view=view,cat_weight=cw,tabm_weight=weight,tabm_inner_scores=nscores,
        selection_scope='inner only',outer_labels_used=False,sealed_labels_used=False,leaderboard_used=False)


def run_tabm_blend(data,tabm_run,regularization_run,capacity_run,output,expected_hashes=None):
    tick=time.perf_counter();output=Path(output).resolve()
    sources=[Path(p).resolve() for p in (data,tabm_run,regularization_run,capacity_run)]
    if any(p==output or p in output.parents or output in p.parents for p in sources):raise ValueError('Separate output required')
    n=tabm.checked_producer(data,tabm_run,expected_hashes)
    train,_,_,y,hashes=load_data(data)
    a=checked_producer(regularization_run,regularization,train.id.to_numpy(),n['dev'],n['sealed'],train,y,hashes)
    b=checked_producer(capacity_run,capacity,train.id.to_numpy(),n['dev'],n['sealed'],train,y,hashes)
    if (a['config']!=b['config'] or a['protocol']!=b['protocol'] or n['protocol']!=a['protocol']
            or n['config'].n_splits!=a['config'].n_splits or n['config'].seed!=a['config'].seed
            or not np.array_equal(n['fold_id'],a['fold_id']) or not np.array_equal(a['fold_id'],b['fold_id'])):
        raise ValueError('TabM/core producer partitions/protocol differ')
    producers={'tabm':n,'regularization':a,'capacity':b}
    manifest=dict(schema_version=1,experiment=EXPERIMENT,source_sha256=source_fingerprint(),input_sha256=hashes,
        producer_manifest_sha256={k:v['manifest_sha256'] for k,v in producers.items()},
        producer_artifact_sha256={k:v['artifact_sha256'] for k,v in producers.items()},
        producer_versions={k:v['manifest']['versions'] for k,v in producers.items()},
        producer_compute={k:v['manifest']['compute'] for k,v in producers.items()},
        arithmetic_versions=runtime_versions(),protocol=tabm.protocol_dict(n['protocol']),tabm_weight_grid=list(WEIGHTS),
        cross_runtime_arithmetic_only=True,fitting_performed=False,sealed_evaluated=False,submission_written=False,note=NOTE)
    ensure_manifest(output,manifest)
    allowed={'manifest.json','predictions.npz','summary.json',*(f'lock_{f}.json' for f in range(n['config'].n_splits))}
    if any(p.name not in allowed or p.is_symlink() or not p.is_file() for p in output.iterdir()):raise ValueError('Unexpected consumer files')
    pred=np.full((len(n['y']),len(COLUMNS)),np.nan);locks=[];metrics=[]
    for fold,(outer_fit,held) in enumerate(n['splits']):
        fit,valid=inner_split(outer_fit,n['y'],fold,n['protocol'])
        lock=derive_lock(output,fold,a['cached'][fold][0],b['cached'][fold][0],n['cached'][fold][0][0],
                         n['y'].iloc[valid],n['protocol'])
        path=output/f'lock_{fold}.json'
        if path.exists():equivalent(lock,tabm.read(path))
        locks.append(lock);lgb=regularization.lgb_average(a['cached'][fold][2],'control');nn=n['cached'][fold][1][0]
        cat=b['cached'][fold][2]['cat',lock['cat_view']][0];cw=lock['cat_weight'];nw=lock['tabm_weight']
        core=(1-cw)*lgb+cw*cat
        p=np.column_stack((lgb,nn,core,.75*core+.25*nn,(1-nw)*core+nw*nn));pred[held]=p
        auc={k:float(roc_auc_score(n['y'].iloc[held],p[:,i])) for i,k in enumerate(COLUMNS)}
        metrics.append(dict(fold=fold,auc=auc,selected_delta=auc['selected']-auc['core_blend'],
            fixed_delta=auc['fixed_tabm25']-auc['core_blend'],tabm_weight=nw,cat_view=lock['cat_view'],cat_weight=cw))
    auc={k:float(roc_auc_score(n['y'],pred[:,i])) for i,k in enumerate(COLUMNS)}
    arrays=dict(ids=n['train'].id.to_numpy(),y=n['y'].to_numpy(),fold_id=n['fold_id'],columns=np.array(COLUMNS),predictions=pred)
    summary=dict(status='complete',manifest_sha256=fingerprint(output/'manifest.json'),folds=metrics,pooled_auc=auc,
        standalone_delta=auc['tabm']-auc['lgb_control'],fixed_delta=auc['fixed_tabm25']-auc['core_blend'],
        selected_delta=auc['selected']-auc['core_blend'],fold_wins=sum(m['selected_delta']>0 for m in metrics),
        fold_losses=sum(m['selected_delta']<0 for m in metrics),fold_ties=sum(m['selected_delta']==0 for m in metrics),
        tabm_training_seconds=tabm.read(n['run']/'summary.json')['training_seconds'],
        development_prediction_diversity=dict(scope='development OOF only; diagnostic, never weight selection or final test evidence',
            tabm_core_pearson=float(np.corrcoef(pred[:,1],pred[:,2])[0,1]),
            tabm_core_spearman=float(spearmanr(pred[:,1],pred[:,2]).statistic)),
        fitting_performed=False,sealed_evaluated=False,submission_written=False,note=NOTE)
    if (output/'predictions.npz').exists():tabm.check_arrays(output/'predictions.npz',arrays)
    if (output/'summary.json').exists():
        saved=tabm.read(output/'summary.json');saved.pop('current_invocation_seconds',None);equivalent(saved,summary)
        if {p.name for p in output.iterdir()}!=allowed:raise ValueError('Published consumer incomplete')
    for fold,lock in enumerate(locks):write_json(output/f'lock_{fold}.json',lock)
    write_npz(output/'predictions.npz',**arrays)
    summary['current_invocation_seconds']=time.perf_counter()-tick;write_json(output/'summary.json',summary)
    return summary
