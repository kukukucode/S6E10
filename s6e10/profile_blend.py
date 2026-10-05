"""LGB-only ablation of the stage20 nested blend, with its original weights."""
import hashlib
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score

from .artifacts import ensure_manifest,write_json
from .cat_te_blend import choose_weight,find_cat_blend_inputs,load_checked_cat_te
from .diagnostics import CAT_EXPERIMENT,load_checked_oof,valid_predictions
from .distance_te_blend import load_checked_te,replace_lgb
from .dual_distance_te_blend import load_checked_xgb_te
from .profile_oof import find_profile_run,load_checked_profile

NOTE=('Read-only stage20 ablation: original blend, stage23 TE-reference blend and stage23 '
      'inner-selected profile blend. Only LGB predictions change; XGB/CatBoost predictions '
      'and weights are identical across all three. Replay the original stage20 weight rule '
      'on its original component inner predictions, then lock before new blend scoring. '
      'New profile predictions never enter weight fitting. No new weight search, training, '
      'sealed scoring, submission CSV or outer-selected winner. When stage14 chose raw, '
      'the TE-reference blend separates that baseline change from the profile comparison. '
      'This is not the stage22 globally locked submission ensemble; historically inspected '
      'development remains exploratory, not fresh independent evidence, zero selection bias '
      'or a Public/Private gain claim.')


def find_profile_blend_inputs(reference=None,lgb_te=None,xgb_te=None,cat_te=None,profiles=None,
                              roots=('/kaggle/input','/kaggle/working')):
    source=find_cat_blend_inputs(reference,lgb_te,xgb_te,cat_te,roots)
    profiles=find_profile_run(roots,profiles)
    print('Passenger profile OOF:',profiles)
    return (*source,profiles)


def run_profile_blend(data,reference,lgb_te,xgb_te,cat_te,profiles,output):
    started=time.perf_counter()
    reference,lgb_te,xgb_te,cat_te,profiles,output=map(lambda p:Path(p).resolve(),
        (reference,lgb_te,xgb_te,cat_te,profiles,output))
    for source in (reference,lgb_te,xgb_te,cat_te,profiles,Path(data).resolve()):
        if output==source or source in output.parents or output in source.parents:
            raise ValueError('Profile blend output must be separate from source OOF and competition Input.')
    rows,y,fold_id,pred,_,producer,identity=load_checked_oof(data,reference)
    if producer['experiment'] != CAT_EXPERIMENT:
        raise ValueError('Complete stage13/07 CatBoost OOF required.')
    lgb,ll,lm,li=load_checked_te(lgb_te,reference,rows,y,fold_id,pred)
    xgb,_,xl,xm,xi=load_checked_xgb_te(xgb_te,reference,rows,y,fold_id,pred,identity)
    cat,cl,cm,ci=load_checked_cat_te(cat_te,reference,rows,y,fold_id,pred,identity)
    te,profile,pl,pm,pi=load_checked_profile(profiles,lgb_te,rows,y,fold_id,lgb,ll,lm)
    weights=[]
    for fold in range(producer['config']['n_splits']):
        with (np.load(lgb_te/f'inner_{fold}.npz',allow_pickle=False) as a,
              np.load(xgb_te/f'inner_{fold}.npz',allow_pickle=False) as b,
              np.load(cat_te/f'inner_{fold}.npz',allow_pickle=False) as c):
            l,x,candidate=a[ll[fold]['selected_variant']],b[xl[fold]['selected_variant']],c[cl[fold]['selected_variant']]
            iv=c['valid_indices']
            if not (np.array_equal(a['valid_indices'],iv) and np.array_equal(b['valid_indices'],iv)):
                raise ValueError('Component inner indices are not aligned.')
            threshold=producer['protocol']['min_inner_gain']
            # Replay stage20 only; neither the profile nor its reference enters this decision.
            wx,base_scores=choose_weight(y[iv],l,x,threshold)
            wc,cat_scores=choose_weight(y[iv],(1-wx)*l+wx*x,candidate,threshold)
            weights.append(dict(fold=fold,xgb_weight=wx,cat_weight=wc,xgb_dtype=str(x.dtype),
                base_inner_auc=base_scores,cat_inner_auc=cat_scores,lgb_variant=ll[fold]['selected_variant'],
                profile_variant=pl[fold]['selected_variant'],xgb_variant=xl[fold]['selected_variant'],
                cat_variant=cl[fold]['selected_variant'],reference_lgb_identical=bool(np.array_equal(te[fold_id==fold],lgb[fold_id==fold]))))
    source=hashlib.sha256()
    for name in ('profile_blend','profile_oof','cat_te_blend','dual_distance_te_blend','distance_te_blend',
                 'diagnostics','oof_outputs','audit','data','split','artifacts'):
        source.update(f'{name}.py'.encode())
        source.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    manifests=dict(reference=producer,lgb=lm,xgb=xm,cat=cm,profiles=pm)
    artifacts=dict(reference=identity,lgb=li,xgb=xi,cat=ci,profiles=pi)
    ensure_manifest(output,dict(experiment='cpu_distance_profiles_frozen_blend_v1',source_sha256=source.hexdigest(),
        source_manifests=manifests,source_artifact_sha256=artifacts,frozen_fold_weights=weights,
        weight_source='stage20 original inner rule replayed from its original predictions',
        versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),
        original_weight_rule_replayed=True,new_weight_search_performed=False,
        profile_used_for_weight_selection=False,training_performed=False,sealed_evaluated=False,submission_written=False))
    write_json(output/'lock.json',dict(folds=weights,weight_source='stage20 original component inner predictions',
        new_weight_search_performed=False,profile_used_for_weight_selection=False,
        outer_labels_used=False,sealed_labels_used=False,leaderboard_used=False))
    predictions,folds=np.full((len(y),3),np.nan),[]
    for item in weights:
        fold,wx,wc=(item[k] for k in ('fold','xgb_weight','cat_weight'))
        mask=fold_id==fold
        for column,component in enumerate((lgb,te,profile)):
            predictions[mask,column]=replace_lgb(component[mask],xgb[mask],cat[mask],item['xgb_dtype'],wx,wc)
        auc=[float(roc_auc_score(y[mask],p)) for p in predictions[mask].T]
        folds.append(dict(item,original_auc=auc[0],reference_auc=auc[1],replacement_auc=auc[2],
                          delta_vs_original=auc[2]-auc[0],delta=auc[2]-auc[1]))
    valid_predictions(predictions,len(y),3)
    auc=[float(roc_auc_score(y,p)) for p in predictions.T]
    summary=dict(status='complete',rows=len(y),folds=folds,original_nested_oof_auc=auc[0],
        reference_nested_oof_auc=auc[1],replacement_nested_oof_auc=auc[2],
        pooled_delta=auc[2]-auc[1],delta_vs_original=auc[2]-auc[0],
        fold_wins=sum(f['delta']>0 for f in folds),fold_losses=sum(f['delta']<0 for f in folds),
        fold_ties=sum(f['delta']==0 for f in folds),reference_lgb_identical=all(f['reference_lgb_identical'] for f in folds),
        training_performed=False,original_weight_rule_replayed=True,new_weight_search_performed=False,
        profile_used_for_weight_selection=False,outer_winner_selected=False,sealed_evaluated=False,
        submission_written=False,row_level_output_written=False,seconds=time.perf_counter()-started,note=NOTE)
    write_json(output/'summary.json',summary)
    print(f'Checked {len(y):,} aligned OOF rows; frozen profile blend delta={auc[2]-auc[1]:+.9f}. No training.',flush=True)
    return summary
