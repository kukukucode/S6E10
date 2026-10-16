"""Fixed CPU256/4096 comparison and one predeclared 10%4096 submission."""
import argparse
import gc
import hashlib
import json
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from . import diversity
from . import rating_summary_poc as shared
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint

EXPERIMENT = 'xgb_high_bin_submission_poc_v1'
BINS = (256, 4096)
MAX_ROUNDS = 2000
PATIENCE = 100
WEIGHT = .1
N_MEMBERS = 5
NOTE = ('Prospective fixed CPU hist comparison; unchanged depth6/lr.05/min_child20/lambda5. '
        'Both bins use the existing LGB fit-only distance TE/profile/count feature recipe. '
        'Each bin tunes rounds on the same deeper fit-only split, excluding historical H/sealed; '
        'a 2000-round cap is binding, reported without expansion. Ten calibration fits predict '
        'the same historical H, not five independent outer folds. Only4096 has five final fits. '
        'Submit exactly .9*scored59+.1*mean(five4096members) irrespective of H/Public; '
        'one observed daily slot, no candidate/weight search, GPU, sealed scoring or final-slot change.')


def source_fingerprint():
    sources = shared.source_fingerprint()+Path(diversity.__file__).read_text(encoding='utf-8')
    return hashlib.sha256((sources+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def versions():
    return dict(shared.runtime_versions(), xgboost=xgb.__version__)


def parameters(bins, rounds=None):
    if bins not in BINS or (rounds is not None and (type(rounds) is not int or not 1 <= rounds <= MAX_ROUNDS)):
        raise ValueError('Frozen bin/round bounds required')
    cfg = replace(diversity.BaselineConfig(), max_rounds=MAX_ROUNDS)
    result = dict(diversity.xgb_parameters(cfg, rounds), max_bin=bins)
    if rounds is None:
        result['early_stopping_rounds'] = PATIENCE
    return result


def validate_plan(plan):
    expected = dict(experiment=EXPERIMENT, bins=list(BINS), max_rounds=MAX_ROUNDS,
        patience=PATIENCE, xgb_weight=WEIGHT, n_members=N_MEMBERS, new_xgb_fits=17,
        submission_bins=[4096], source_sha256=source_fingerprint(),
        producer_source_sha256=shared.saved.producer.source_fingerprint(),
        execution_versions=versions(), parameters={str(b):parameters(b) for b in BINS})
    if any(plan.get(k) != v for k,v in expected.items()):
        raise ValueError('Frozen source/plan/runtime differs')


def task_rows(ctx, phase, member):
    if phase == 'tune':
        fit, held = ctx['arrays']['tune_fit'], ctx['arrays']['tune_valid']
    elif phase in ('calibration', 'final'):
        fit, held = ctx['splits'][phase][member]
    else:
        raise ValueError('Invalid phase')
    if phase != 'final':
        for forbidden in ('selection','sealed'):
            if np.intersect1d(np.concatenate([fit,held]) if phase=='tune' else fit,
                              ctx['arrays'][forbidden]).size:
                raise ValueError('H/sealed entered tuning or calibration fitting')
    return fit, held


def identity(manifest_sha, ctx, phase, member, bins, rounds=None, lock_sha=None):
    if (bins not in BINS or type(member) is not int or not 0<=member<N_MEMBERS
            or (phase=='final' and bins!=4096) or (phase=='tune' and member!=0)):
        raise ValueError('Unplanned bin/final candidate')
    if ((phase=='tune') != (rounds is None)
            or (phase!='tune' and not isinstance(lock_sha,str)) or (phase=='tune' and lock_sha is not None)):
        raise ValueError('Member fits require locked rounds')
    fit, held = task_rows(ctx,phase,member)
    return dict(manifest_sha256=manifest_sha, phase=phase, member=member, max_bin=bins,
        rounds=rounds, lock_sha256=lock_sha, parameters=parameters(bins,rounds),
        model_seed=42,feature_seed=47 if phase=='tune' else 42+member,
        row_sha256={k:shared.array_hash(a) for k,a in dict(fit=fit,held=held,
            fit_ids=ctx['frames'].id.iloc[fit].to_numpy(),held_ids=ctx['frames'].id.iloc[held].to_numpy(),
            fit_y=ctx['labels'].iloc[fit].to_numpy(),
            held_y=ctx['labels'].iloc[held].to_numpy() if phase=='tune' else np.empty(0,dtype=np.int8)).items()})


def folder_name(phase, member, bins):
    return f'{phase}_{member}_bin{bins}'


def checked_fit(folder, expected, rows):
    if not folder.exists():
        return None
    required = {'identity.json','summary.json','predictions.npz','model.ubj'}
    if (folder.is_symlink() or {p.name for p in folder.iterdir()} != required
            or any(not p.is_file() or p.is_symlink() for p in folder.iterdir())):
        raise ValueError('Partial/corrupt fit; no implicit refit')
    read = shared.saved.producer.base.nn.read
    meta = read(folder/'summary.json')
    fields = {'identity','artifact_sha256','feature_names','feature_types','matrix_sha256',
              'rounds','evaluated_rounds','hit_round_cap','auc','seconds'}
    if (read(folder/'identity.json') != expected or set(meta)!=fields or meta['identity']!=expected
            or set(meta['artifact_sha256'])!=required-{'summary.json'}
            or any(fingerprint(folder/k)!=v for k,v in meta['artifact_sha256'].items())):
        raise ValueError('Fit identity/bytes differ')
    if (not meta['feature_names'] or len(set(meta['feature_names']))!=len(meta['feature_names'])
            or len(meta['feature_types'])!=len(meta['feature_names'])
            or any(t not in ('q','c') for t in meta['feature_types'])
            or set(meta['matrix_sha256'])!={'fit','held'}
            or any(not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v)
                   for v in meta['matrix_sha256'].values())):
        raise ValueError('Feature/matrix metadata differs')
    model = xgb.XGBClassifier()
    model.load_model(folder/'model.ubj')
    booster = model.get_booster()
    rounds = meta['rounds']
    if (type(rounds) is not int or not 1<=rounds<=MAX_ROUNDS
            or not np.isfinite(meta['seconds']) or meta['seconds']<0
            or booster.num_features()!=len(meta['feature_names'])
            or booster.feature_types!=meta['feature_types']):
        raise ValueError('Model shape/rounds/timing differs')
    if expected['phase']=='tune':
        evaluated=meta['evaluated_rounds']
        if (type(evaluated) is not int or not rounds<=evaluated<=MAX_ROUNDS
                or booster.num_boosted_rounds()!=evaluated
                or int(booster.attr('best_iteration'))+1!=rounds
                or meta['hit_round_cap']!=(evaluated==MAX_ROUNDS)
                or not isinstance(meta['auc'],float) or not 0<=meta['auc']<=1):
            raise ValueError('Tuning state differs')
    elif (rounds!=expected['rounds'] or booster.num_boosted_rounds()!=rounds
          or meta['evaluated_rounds'] is not None or meta['auc'] is not None
          or meta['hit_round_cap'] is not False):
        raise ValueError('Fixed member state differs')
    with np.load(folder/'predictions.npz',allow_pickle=False) as z:
        if set(z.files)!={'predictions'}:
            raise ValueError('Unexpected prediction arrays')
        p=shared.probability(z['predictions'].copy(),rows)
        if p.dtype!=np.dtype('float64'):
            raise ValueError('Prediction precision differs')
    return p,meta


def create_fit(folder, ident, xf, xh, yfit, yheld=None):
    tune=ident['phase']=='tune'
    if tune!=(yheld is not None):
        raise ValueError('Only tune may receive held labels')
    folder.mkdir()
    write_json(folder/'identity.json',ident)
    matrix,types=diversity.xgb_input(xf)
    held,held_types=diversity.xgb_input(xh)
    if types!=held_types or list(xf)!=list(xh):
        raise ValueError('Feature names/types differ')
    tick=time.perf_counter()
    model=xgb.XGBClassifier(**dict(ident['parameters'],feature_types=types))
    args=dict(eval_set=[(held,np.asarray(yheld))],verbose=100) if tune else dict(verbose=False)
    model.fit(matrix,np.asarray(yfit),**args)
    if not np.array_equal(model.classes_,[0,1]):
        raise ValueError('Unexpected class polarity')
    rounds=int(model.best_iteration)+1 if tune else ident['rounds']
    evaluated=len(model.evals_result()['validation_0']['auc']) if tune else None
    p=shared.probability(model.predict_proba(held,iteration_range=(0,rounds))[:,1].astype(np.float64),len(xh))
    model.save_model(folder/'model.ubj')
    write_npz(folder/'predictions.npz',predictions=p)
    meta=dict(identity=ident,rounds=rounds,evaluated_rounds=evaluated,
        hit_round_cap=(evaluated==MAX_ROUNDS) if tune else False,
        auc=float(roc_auc_score(yheld,p)) if tune else None,
        seconds=time.perf_counter()-tick,feature_names=list(xf),feature_types=types,
        matrix_sha256={'fit':shared.array_hash(matrix),'held':shared.array_hash(held)},
        artifact_sha256={k:fingerprint(folder/k) for k in ('identity.json','model.ubj','predictions.npz')})
    write_json(folder/'summary.json',meta)
    del model,matrix,held
    return checked_fit(folder,ident,len(xh))


def derive_lock(tunes):
    if set(tunes)!=set(BINS) or any(v is None for v in tunes.values()):
        raise ValueError('Both complete tuning fits required')
    return dict(rounds={str(b):tunes[b][1]['rounds'] for b in BINS},
        tuning_metadata_sha256={str(b):hashlib.sha256(
            json.dumps(tunes[b][1],sort_keys=True).encode()).hexdigest()
            for b in BINS})


def diagnostic(y, predictions, groups):
    def score(mask):
        target=y[mask]
        auc={k:float(roc_auc_score(target,p[mask])) if len(np.unique(target))==2 else None
             for k,p in predictions.items()}
        contrasts={a+' minus '+b:None if auc[a] is None else auc[a]-auc[b]
                   for a,b in [('xgb4096','xgb256'),('blend4096','blend256'),
                               ('blend256','baseline59'),('blend4096','baseline59')]}
        return dict(n=int(mask.sum()),positives=int(target.sum()),auc=auc,contrasts=contrasts)
    out=dict(overall=score(np.ones(len(y),dtype=bool)),groups={})
    for group in shared.GROUPS:
        col=groups[group].reset_index(drop=True)
        out['groups'][group]=[dict(value=None if value is None else str(value),
            **score(col.isna().to_numpy() if value is None else col.eq(value).fillna(False).to_numpy(dtype=bool)))
            for value in [*sorted(col.dropna().unique().tolist()),None]]
    return out


def run(data,cpu_run,gpu_run,output,plan_path):
    tick=time.perf_counter()
    output,plan_path=Path(output).resolve(),Path(plan_path).resolve()
    read=shared.saved.producer.base.nn.read
    plan=read(plan_path)
    validate_plan(plan)
    for original in (data,cpu_run,gpu_run):
        original=Path(original).resolve()
        if output==original or output.is_relative_to(original) or original.is_relative_to(output):
            raise ValueError('Output must be separate')
    print('Audit immutable58/59 before new CPU XGBoost fitting.',flush=True)
    checked,portability=shared.saved.checked_saved_gpu(data,cpu_run,gpu_run,plan['input_sha256'])
    ref=checked['reference'];ctx=ref['context']
    if (ref['artifact_sha256']!=plan['cpu_artifact_sha256']
            or checked['artifact_sha256']!=plan['gpu_artifact_sha256']):
        raise ValueError('Input artifacts differ')
    baseline={}
    for phase in ('calibration','final'):
        cats,nn=shared.common_components(checked,gpu_run,phase)
        baseline[phase]=shared.mix(ref['arrays'][phase+'_lgb_members'],cats,nn)
    if (fingerprint(Path(gpu_run)/'submission.csv')!=plan['baseline_csv_sha256']
            or shared.csv_bytes(ctx['sample'],baseline['final'])!=(Path(gpu_run)/'submission.csv').read_bytes()):
        raise ValueError('Scored59 not exactly reproduced')
    ensure_manifest(output,dict(experiment=EXPERIMENT,source_sha256=source_fingerprint(),
        plan_sha256=fingerprint(plan_path),versions=versions(),split_sha256=ref['manifest']['split_sha256'],
        cpu_artifact_sha256=ref['artifact_sha256'],gpu_artifact_sha256=checked['artifact_sha256'],
        selection_portability=portability,note=NOTE))
    manifest_sha=fingerprint(output/'manifest.json')
    tasks=[('calibration',m,b) for m in range(5) for b in BINS]+[('final',m,4096) for m in range(5)]
    allowed={'manifest.json','fit_lock.json','progress.json','summary.json','predictions.npz',
             'stage64_xgb4096.csv','stage64_xgb4096.zip'}
    allowed|={folder_name('tune',0,b) for b in BINS}|{folder_name(*key) for key in tasks}
    if any(p.name not in allowed or p.is_symlink() for p in output.iterdir()):
        raise ValueError('Unexpected run artifacts')
    tunes={b:checked_fit(output/folder_name('tune',0,b),identity(manifest_sha,ctx,'tune',0,b),
                         len(ctx['arrays']['tune_valid'])) for b in BINS}
    lock_path=output/'fit_lock.json'
    lock=read(lock_path) if lock_path.exists() else None
    cache={}
    if lock is not None:
        if lock!=derive_lock(tunes):
            raise ValueError('Lock differs from tuning')
        for phase,m,b in tasks:
            ident=identity(manifest_sha,ctx,phase,m,b,lock['rounds'][str(b)],fingerprint(lock_path))
            cache[phase,m,b]=checked_fit(output/folder_name(phase,m,b),ident,len(ctx['splits'][phase][m][1]))
    elif any((output/folder_name(*key)).exists() for key in tasks) or any(
            (output/name).exists() for name in ('summary.json','predictions.npz','stage64_xgb4096.csv','stage64_xgb4096.zip')):
        raise ValueError('Later cache/publication without round lock')
    # All existing later caches have been inspected before any missing fit.
    for b in BINS:
        if tunes[b] is None:
            fit,held=task_rows(ctx,'tune',0)
            xf,xh=shared.saved.producer.base.tree_features(ctx,'lgb','control_seed42',fit,held,47)
            print(f'Tune max_bin={b}: {len(fit)} fit/{len(held)} valid; cap2000/patience100.',flush=True)
            tunes[b]=create_fit(output/folder_name('tune',0,b),identity(manifest_sha,ctx,'tune',0,b),
                                xf,xh,ctx['labels'].iloc[fit],ctx['labels'].iloc[held])
            print(f'Tune bin{b} complete: rounds={tunes[b][1]["rounds"]}, {tunes[b][1]["seconds"]:.1f}s.',flush=True)
            del xf,xh
            gc.collect()
    derived=derive_lock(tunes)
    if lock is None:
        write_json(lock_path,derived)
        lock=derived
        cache={key:None for key in tasks}
    for phase in ('calibration','final'):
        for m in range(5):
            bins=BINS if phase=='calibration' else (4096,)
            if all(cache[phase,m,b] is not None for b in bins):
                continue
            fit,held=task_rows(ctx,phase,m)
            xf,xh=shared.saved.producer.base.tree_features(ctx,'lgb','control_seed42',fit,held,42+m)
            for b in bins:
                key=phase,m,b
                if cache[key] is None:
                    ident=identity(manifest_sha,ctx,*key,lock['rounds'][str(b)],fingerprint(lock_path))
                    cache[key]=create_fit(output/folder_name(*key),ident,xf,xh,ctx['labels'].iloc[fit])
                    complete=2+sum(v is not None for v in cache.values())
                    write_json(output/'progress.json',dict(completed_fits=complete,total_fits=17,last_fit=list(key),
                        last_fit_seconds=cache[key][1]['seconds'],elapsed_seconds=time.perf_counter()-tick))
                    print(f'{complete}/17 {phase} member{m} bin{b}: {cache[key][1]["seconds"]:.1f}s',flush=True)
            del xf,xh
            gc.collect()
    if (source_fingerprint()!=plan['source_sha256']
            or shared.saved.producer.digest(cpu_run)!=plan['cpu_artifact_sha256']
            or shared.saved.producer.digest(gpu_run)!=plan['gpu_artifact_sha256']):
        raise ValueError('Frozen inputs/source changed during fitting')
    cal={b:np.array([cache['calibration',m,b][0] for m in range(5)]) for b in BINS}
    final=np.array([cache['final',m,4096][0] for m in range(5)])
    predictions=dict(baseline59=baseline['calibration'],**{f'xgb{b}':cal[b].mean(0) for b in BINS},
        **{f'blend{b}':(1-WEIGHT)*baseline['calibration']+WEIGHT*cal[b].mean(0) for b in BINS})
    selected=ctx['arrays']['selection']
    diagnostics=diagnostic(ctx['y'].iloc[selected].to_numpy(),predictions,ctx['frames'].iloc[selected])
    p=(1-WEIGHT)*baseline['final']+WEIGHT*final.mean(0)
    raw=shared.csv_bytes(ctx['sample'],p)
    csv=output/'stage64_xgb4096.csv';archive=output/'stage64_xgb4096.zip'
    if csv.exists() and csv.read_bytes()!=raw:
        raise ValueError('Published CSV differs')
    if not csv.exists():csv.write_bytes(raw)
    if not archive.exists():
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr(csv.name,raw)
    with zipfile.ZipFile(archive) as z:
        if z.namelist()!=[csv.name] or z.read(csv.name)!=raw:raise ValueError('ZIP differs')
    arrays=dict(test_ids=ctx['sample'].id.to_numpy(),selection_indices=selected,
        calibration_bin256_members=cal[256],calibration_bin4096_members=cal[4096],
        final_bin4096_members=final,final_predictions=p,**predictions)
    if (output/'predictions.npz').exists():shared.saved.producer.base.check_arrays(output/'predictions.npz',arrays)
    else:write_npz(output/'predictions.npz',**arrays)
    result=dict(status='complete; one fixed audited CSV; submission pending',source_sha256=source_fingerprint(),
        manifest_sha256=manifest_sha,round_lock=lock,round_lock_sha256=fingerprint(lock_path),
        predictions_sha256=fingerprint(output/'predictions.npz'),historical_h_diagnostics=diagnostics,
        candidate=dict(filename=csv.name,csv_sha256=fingerprint(csv),zip_filename=archive.name,
            zip_sha256=fingerprint(archive),rows=len(p),public_lb=None),new_xgb_fits=17,
        invocation_seconds=time.perf_counter()-tick,gpu_allocated=False,sealed_evaluated=False,
        final_slots_changed=False,note=NOTE)
    if (output/'summary.json').exists():
        old=read(output/'summary.json')
        if {k:v for k,v in old.items() if k!='invocation_seconds'}!={k:v for k,v in result.items() if k!='invocation_seconds'}:
            raise ValueError('Existing summary differs')
        return old
    write_json(output/'summary.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('data','cpu-run','gpu-run','output','plan'):parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.cpu_run,args.gpu_run,args.output,args.plan)
