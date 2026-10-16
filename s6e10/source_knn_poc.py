"""Fixed source-only kNN and log-delay CPU ablations beside audited Stage62 control."""
import argparse
import gc
import hashlib
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import rating_summary_poc as base
from . import original_model, original_distance, original_audit
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import RATINGS, TARGET, fingerprint

EXPERIMENT = 'source_knn_log_delay_cpu_poc_v1'
CELLS = ('baseline', 'source_knn', 'log_delay')
K, SOURCE_CAP, SOURCE_SEED, SMOOTHING = 32, 32768, 42, 16.0
NOTE = ('Two fixed CPU feature ablations, no H/Public selector. Reuse the exact same-runtime '
        'Stage62 control after all30 model caches are audited;60 new fixed-round LGB fits. '
        'Cat/TabM bytes and50% blend are unchanged. Source-only kNN uses original labels only, '
        'after all21/20-of21 competition predictor overlap exclusions. H/sealed labels never '
        'enter feature construction; sealed fitting only. Historical H is not fresh or five '
        'independent folds. Prepare both CSVs regardless of results; submit in declared order '
        'only when daily slots exist; retain59/V18 final selections.')


def source_fingerprint():
    text = base.source_fingerprint()
    for module in (original_model, original_distance, original_audit):
        text += Path(module.__file__).read_text(encoding='utf-8')
    return hashlib.sha256((text+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def recipe():
    return dict(k=K, source_cap=SOURCE_CAP, source_seed=SOURCE_SEED, smoothing=SMOOTHING,
        metric='Euclidean13rawratings/5; zero retained; source-only medians and missing indicators',
        ties='Exact cKDTree query, fixed source row order and pinned SciPy runtime; arbitrary boundary ties',
        leafsize=32, workers=4, query_batch=8192,
        delay='Two log1p nonnegative delays, preserve NaN and both original columns')


def rating_matrix(frame, medians=None):
    a = frame[list(RATINGS)].to_numpy(dtype=np.float64, na_value=np.nan)
    present = ~np.isnan(a)
    if np.isinf(a).any() or ((a[present] < 0) | (a[present] > 5) | (a[present] != np.floor(a[present]))).any():
        raise ValueError('Ratings must be missing or integer0..5')
    if medians is None:
        medians = np.array([np.median(a[present[:,i],i]) if present[:,i].any() else 0
                            for i in range(a.shape[1])], dtype=np.float64)
    if medians.shape != (len(RATINGS),) or not np.isfinite(medians).all():
        raise ValueError('Invalid source medians')
    return np.column_stack((np.where(present,a,medians)/5, (~present).astype(float))), medians


def source_features(retained, labels, queries):
    """No competition labels or fit-wide competition statistics are accepted."""
    labels = np.asarray(labels)
    if len(retained) < K or labels.shape != (len(retained),) or not np.isin(labels,[0,1]).all():
        raise ValueError('At least32 aligned binary source rows required')
    selected = np.sort(np.random.default_rng(SOURCE_SEED).choice(len(retained),min(SOURCE_CAP,len(retained)),replace=False))
    matrix, medians = rating_matrix(retained.iloc[selected])
    selected_y = labels[selected].astype(np.float64)
    prior = float(selected_y.mean())
    tree = cKDTree(matrix, leafsize=32)
    predictions = []
    for start in range(0,len(queries),8192):
        q,_ = rating_matrix(queries.iloc[start:start+8192],medians)
        distances,indices = tree.query(q,k=K,workers=4)
        if not np.isfinite(distances).all(): raise ValueError('Nonfinite neighbors')
        predictions.append(((selected_y[indices].sum(1)+SMOOTHING*prior)/(K+SMOOTHING)).astype(np.float32))
    p = np.concatenate(predictions) if predictions else np.empty(0,dtype=np.float32)
    state = dict(selected_retained_positions=selected, source_matrix=matrix, source_labels=selected_y,
                 medians=medians, knn_probability=p)
    return pd.DataFrame({'source_knn_probability':p},index=queries.index), state


def log_delays(frame):
    result = {}
    for field,name in [('Departure Delay in Minutes','log_departure_delay'),
                       ('Arrival Delay in Minutes','log_arrival_delay')]:
        a = frame[field].to_numpy(dtype=np.float64,na_value=np.nan)
        if np.isinf(a).any() or (a[~np.isnan(a)]<0).any(): raise ValueError('Nonnegative finite delays required')
        result[name] = np.log1p(a).astype(np.float32)
    return pd.DataFrame(result,index=frame.index)


def validate_plan(plan):
    expected = dict(experiment=EXPERIMENT,cells=list(CELLS),source_sha256=source_fingerprint(),
        producer_source_sha256=base.saved.producer.source_fingerprint(),execution_versions=base.runtime_versions(),
        recipe=recipe(),rounds=base.ROUNDS,new_lgb_fits=60,nn_weight=.5,submission_order=list(CELLS[1:]))
    if any(plan.get(k)!=v for k,v in expected.items()): raise ValueError('Frozen source/runtime/recipe differs')


def feature_cache(output, original, ctx, expected):
    folder = output/'source_features'
    required = {'state.npz','features.npz','summary.json'}
    if folder.exists():
        if folder.is_symlink() or {p.name for p in folder.iterdir()}!=required or any(not p.is_file() or p.is_symlink() for p in folder.iterdir()):
            raise ValueError('Partial feature cache; no implicit rebuild')
        meta = base.saved.producer.base.nn.read(folder/'summary.json')
        if meta['identity']!=expected or any(fingerprint(folder/k)!=v for k,v in meta['artifact_sha256'].items()):
            raise ValueError('Source feature identity/bytes differ')
        if set(meta['artifact_sha256'])!={'state.npz','features.npz'}: raise ValueError('Feature files differ')
        with np.load(folder/'features.npz',allow_pickle=False) as z:
            if set(z.files)!={'knn','delay'}: raise ValueError('Feature arrays differ')
            knn,delay = z['knn'].copy(),z['delay'].copy()
        if knn.shape!=(len(ctx['frames']),1) or delay.shape!=(len(ctx['frames']),2): raise ValueError('Feature row count differs')
        base.probability(knn[:,0],len(knn))
        if np.isinf(delay).any(): raise ValueError('Invalid log delay')
        return {'source_knn':pd.DataFrame(knn,index=ctx['frames'].index,columns=['source_knn_probability']),
                'log_delay':pd.DataFrame(delay,index=ctx['frames'].index,columns=['log_departure_delay','log_arrival_delay'])},meta
    retained,labels,purge = original_model.purge_source(original,ctx['frames'])
    knn,state = source_features(retained,labels,ctx['frames'])
    delay = log_delays(ctx['frames'])
    folder.mkdir()
    write_npz(folder/'state.npz',**state)
    write_npz(folder/'features.npz',knn=knn.to_numpy(),delay=delay.to_numpy())
    meta = dict(identity=expected,purge=purge,indexed_source_rows=len(state['source_labels']),
        source_prior=float(state['source_labels'].mean()),
        artifact_sha256={k:fingerprint(folder/k) for k in ('state.npz','features.npz')})
    write_json(folder/'summary.json',meta)
    return {'source_knn':knn,'log_delay':delay},meta


def run(data,cpu_run,gpu_run,baseline_run,original_path,output,plan_path):
    tick = time.perf_counter()
    output,baseline_run,plan_path = map(lambda p:Path(p).resolve(),(output,baseline_run,plan_path))
    read = base.saved.producer.base.nn.read
    plan = read(plan_path); validate_plan(plan)
    for path in (data,cpu_run,gpu_run,baseline_run,original_path):
        path=Path(path).resolve()
        if output==path or output.is_relative_to(path) or path.is_relative_to(output): raise ValueError('Output overlaps input')
    original_audit.find_original_data(override=original_path)
    print('Auditing immutable58/59 and same-runtime62 control before new fits.',flush=True)
    checked,portability = base.saved.checked_saved_gpu(data,cpu_run,gpu_run,plan['input_sha256'])
    ref=checked['reference']; ctx=ref['context']; config=ref['config']
    if (ref['artifact_sha256']!=plan['cpu_artifact_sha256'] or checked['artifact_sha256']!=plan['gpu_artifact_sha256']
        or fingerprint(Path(gpu_run)/'submission.csv')!=plan['baseline_csv_sha256']): raise ValueError('Saved59 identity differs')
    baseline_manifest=read(baseline_run/'manifest.json')
    baseline_summary=read(baseline_run/'summary.json')
    if (fingerprint(baseline_run/'manifest.json')!=plan['baseline62_manifest_sha256']
        or fingerprint(baseline_run/'summary.json')!=plan['baseline62_summary_sha256']
        or baseline_manifest['source_sha256']!=base.source_fingerprint()
        or baseline_manifest['versions']!=base.runtime_versions()
        or baseline_summary['manifest_sha256']!=plan['baseline62_manifest_sha256']
        or baseline_manifest['cpu_artifact_sha256']!=ref['artifact_sha256']
        or baseline_manifest['gpu_artifact_sha256']!=checked['artifact_sha256']): raise ValueError('Stage62 control identity differs')
    for seed in base.SEEDS:
        if read(Path(cpu_run)/'fit_lock.json')[str(seed)]!=base.ROUNDS[str(seed)]: raise ValueError('Round lock differs')
    if config.threads!=4 or config.n_splits!=5: raise ValueError('CPU recipe differs')
    manifest=dict(experiment=EXPERIMENT,source_sha256=source_fingerprint(),plan_sha256=fingerprint(plan_path),
        versions=base.runtime_versions(),cpu_artifact_sha256=ref['artifact_sha256'],gpu_artifact_sha256=checked['artifact_sha256'],
        baseline62_manifest_sha256=plan['baseline62_manifest_sha256'],baseline62_summary_sha256=plan['baseline62_summary_sha256'],
        split_sha256=ref['manifest']['split_sha256'],source_data_sha256=fingerprint(original_path),recipe=recipe(),note=NOTE)
    ensure_manifest(output,manifest)
    allowed={'manifest.json','source_features','progress.json','summary.json','predictions.npz'}|{
        base.cache_path(output,phase,i,s,c).name for phase in ('calibration','final') for i in range(5) for s in base.SEEDS for c in CELLS[1:]
    }|{f'stage65_{c}.{ext}' for c in CELLS[1:] for ext in ('csv','zip')}
    if {p.name for p in output.iterdir()}-allowed: raise ValueError('Unexpected run files')
    original=pd.read_csv(original_path)
    features,feature_meta=feature_cache(output,original,ctx,dict(manifest_sha256=fingerprint(output/'manifest.json'),
        original_sha256=fingerprint(original_path),query_predictors_sha256=base.array_hash(ctx['frames'].id.to_numpy())))
    feature_sha=fingerprint(output/'source_features/summary.json')
    cache={};identities={}
    # Audit every old/new later cache before starting the first missing model.
    for phase in ('calibration','final'):
        for i in range(5):
            rows=len(ctx['splits'][phase][i][1])
            for seed in base.SEEDS:
                ident=base.task_identity(plan['baseline62_manifest_sha256'],ctx,config,phase,i,seed,'baseline')
                old=base.checked_fit(base.cache_path(baseline_run,phase,i,seed,'baseline'),ident,rows)
                if old is None: raise ValueError('Stage62 control missing; no refit')
                cache[phase,i,seed,'baseline']=old
                for cell in CELLS[1:]:
                    key=phase,i,seed,cell
                    ident=base.task_identity(fingerprint(output/'manifest.json'),ctx,config,*key)
                    ident['source_feature_summary_sha256']=feature_sha
                    identities[key]=ident
                    cache[key]=base.checked_fit(base.cache_path(output,*key),ident,rows)
    for phase in ('calibration','final'):
        for i in range(5):
            fit,held=ctx['splits'][phase][i]
            for seed in base.SEEDS:
                if all(cache[phase,i,seed,c] is not None for c in CELLS[1:]): continue
                xf,xh=base.saved.producer.base.tree_features(ctx,'lgb',f'control_seed{seed}',fit,held,seed+i)
                for cell in CELLS[1:]:
                    key=phase,i,seed,cell
                    if cache[key] is not None: continue
                    af,ah=(base.append_summary(xf,features[cell],fit),base.append_summary(xh,features[cell],held))
                    cache[key]=base.create_fit(base.cache_path(output,*key),identities[key],af,ah,ctx['labels'].iloc[fit])
                    done=sum(v is not None for k,v in cache.items() if k[-1]!='baseline')
                    write_json(output/'progress.json',dict(completed_new_fits=done,total_new_fits=60,last_fit=list(key)))
                    print(f'{done}/60 {phase} member{i} seed{seed} {cell}: {cache[key][1]["seconds"]:.1f}s',flush=True)
                    del af,ah;gc.collect()
                del xf,xh;gc.collect()
    for path,expected in [(Path(cpu_run),plan['cpu_artifact_sha256']),(Path(gpu_run),plan['gpu_artifact_sha256'])]:
        if base.saved.producer.digest(path)!=expected: raise ValueError('Saved input changed')
    # Recheck every model and feature file again before publishing any diagnostics/CSV.
    for key,value in cache.items():
        phase,i,seed,cell=key
        folder=base.cache_path(baseline_run if cell=='baseline' else output,*key)
        ident=(base.task_identity(plan['baseline62_manifest_sha256'],ctx,config,*key)
               if cell=='baseline' else identities[key])
        replay=base.checked_fit(folder,ident,len(value[0]))
        np.testing.assert_array_equal(replay[0],value[0])
    if fingerprint(output/'source_features/summary.json')!=feature_sha: raise ValueError('Feature summary changed')
    for name,value in feature_meta['artifact_sha256'].items():
        if fingerprint(output/'source_features'/name)!=value: raise ValueError('Feature bytes changed')
    if (source_fingerprint()!=plan['source_sha256'] or fingerprint(original_path)!=original_audit.ORIGINAL_SHA256
        or fingerprint(baseline_run/'summary.json')!=plan['baseline62_summary_sha256']): raise ValueError('Source/control changed')
    members={phase:{c:np.array([np.column_stack([cache[phase,i,s,c][0] for s in base.SEEDS]).mean(1) for i in range(5)])
                    for c in CELLS} for phase in ('calibration','final')}
    predictions={}; arrays={};candidates=[]
    for phase in ('calibration','final'):
        cat,nn=base.common_components(checked,gpu_run,phase)
        predictions[phase]={c:base.mix(members[phase][c],cat,nn) for c in CELLS}
        arrays.update({f'{phase}_{c}':p for c,p in predictions[phase].items()})
    # Control must reproduce the previously scored Windows Stage62 CSV exactly.
    if base.csv_bytes(ctx['sample'],predictions['final']['baseline'])!=(baseline_run/'stage62_baseline.csv').read_bytes():
        raise ValueError('Scored control CSV differs')
    selection=ctx['arrays']['selection']
    from sklearn.metrics import roc_auc_score
    auc={c:float(roc_auc_score(ctx['y'].iloc[selection],p)) for c,p in predictions['calibration'].items()}
    for cell in CELLS[1:]:
        raw=base.csv_bytes(ctx['sample'],predictions['final'][cell]);filename=f'stage65_{cell}.csv'
        path=output/filename
        if path.exists() and path.read_bytes()!=raw: raise ValueError('Published CSV differs')
        if not path.exists(): path.write_bytes(raw)
        zipped=path.with_suffix('.zip')
        if not zipped.exists():
            with zipfile.ZipFile(zipped,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr(filename,raw)
        with zipfile.ZipFile(zipped) as z:
            if z.namelist()!=[filename] or z.read(filename)!=raw: raise ValueError('ZIP differs')
        candidates.append(dict(cell=cell,filename=filename,csv_sha256=fingerprint(path),zip_filename=zipped.name,
            zip_sha256=fingerprint(zipped),rows=len(ctx['sample']),public_lb=None))
    predpath=output/'predictions.npz'
    if predpath.exists():
        with np.load(predpath,allow_pickle=False) as z:
            if set(z.files)!=set(arrays): raise ValueError('Prediction keys differ')
            for k,v in arrays.items():np.testing.assert_array_equal(z[k],v)
    else:write_npz(predpath,**arrays)
    result=dict(status='complete; two fixed CSVs ready; submission pending quota check',
        manifest_sha256=fingerprint(output/'manifest.json'),source_sha256=source_fingerprint(),
        feature_summary_sha256=feature_sha,source_provenance=feature_meta['purge'],
        baseline62_manifest_sha256=plan['baseline62_manifest_sha256'],historical_h_auc=auc,
        historical_h_delta={c:auc[c]-auc['baseline'] for c in CELLS[1:]},candidates=candidates,
        new_lgb_fits=60,reused_baseline_lgb_fits=30,predictions_sha256=fingerprint(predpath),
        invocation_seconds=time.perf_counter()-tick,gpu_allocated=False,sealed_evaluated=False,final_slots_changed=False,note=NOTE)
    if (output/'summary.json').exists():
        old=read(output/'summary.json')
        if {k:v for k,v in old.items() if k!='invocation_seconds'}!={k:v for k,v in result.items() if k!='invocation_seconds'}:
            raise ValueError('Published summary differs')
        return old
    write_json(output/'summary.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','cpu-run','gpu-run','baseline-run','original','output','plan'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.cpu_run,args.gpu_run,args.baseline_run,args.original,args.output,args.plan)
