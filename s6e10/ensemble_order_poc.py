"""Two fixed saved-prediction probes: Cat removal and rank-after-averaging."""
import argparse
import hashlib
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from . import rating_summary_poc as shared
from .artifacts import write_json, write_npz
from .audit import fingerprint

EXPERIMENT = 'saved_ensemble_order_submission_poc_v1'
NAMES = ('p50', 'p75', 'rank_member75', 'rank_average75', 'no_cat75')
SUBMISSIONS = ('rank_average75', 'no_cat75')
CONTRASTS = (('p75','p50'), ('rank_member75','p75'),
             ('rank_average75','rank_member75'), ('no_cat75','p75'))


def source_fingerprint():
    text = Path(__file__).read_text(encoding='utf-8').replace('\r\n','\n')
    return hashlib.sha256((shared.source_fingerprint()+text).encode()).hexdigest()


def midrank(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim not in (1,2) or not a.size or not np.isfinite(a).all():
        raise ValueError('Finite nonempty full-query scores required')
    return (rankdata(a, method='average', axis=-1)-.5)/a.shape[-1]


def recipes(lgb, cat, network):
    lgb,cat,network = (np.asarray(a, dtype=np.float64) for a in (lgb,cat,network))
    shared.mix(lgb,cat,network)  # full shape/probability validation
    core = .75*lgb+.25*cat
    return dict(p50=(.5*core+.5*network).mean(0),
        p75=(.25*core+.75*network).mean(0),
        rank_member75=(.25*midrank(core)+.75*midrank(network)).mean(0),
        rank_average75=.25*midrank(core.mean(0))+.75*midrank(network.mean(0)),
        no_cat75=(.25*lgb+.75*network).mean(0))


def scores(y, predictions):
    auc = {k:float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None for k,p in predictions.items()}
    return dict(n=len(y),positives=int(y.sum()),negatives=int(len(y)-y.sum()),auc=auc,
        contrasts={a+' minus '+b:None if auc[a] is None else auc[a]-auc[b] for a,b in CONTRASTS})


def run(data,cpu_run,gpu_run,output,plan_path):
    output,plan_path = Path(output).resolve(),Path(plan_path).resolve()
    saved = shared.saved
    plan = saved.producer.base.nn.read(plan_path)
    if (plan['experiment']!=EXPERIMENT or plan['source_sha256']!=source_fingerprint()
            or plan['names']!=list(NAMES) or plan['submissions']!=list(SUBMISSIONS)
            or plan['contrasts']!=[list(x) for x in CONTRASTS]
            or plan['producer_source_sha256']!=saved.producer.source_fingerprint()):
        raise ValueError('Frozen source/plan differs')
    for path in (data,cpu_run,gpu_run):
        path=Path(path).resolve()
        if output==path or output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError('Separate output required')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Existing output immutable; use empty directory')
    print('Audit immutable58/59 for two fixed no-fit probes.',flush=True)
    checked,portability=saved.checked_saved_gpu(data,cpu_run,gpu_run,plan['input_sha256'])
    ref=checked['reference'];ctx=ref['context']
    if ref['artifact_sha256']!=plan['cpu_artifact_sha256'] or checked['artifact_sha256']!=plan['gpu_artifact_sha256']:
        raise ValueError('Whole saved artifacts differ')
    values={}
    for phase in ('calibration','final'):
        cat,network=shared.common_components(checked,gpu_run,phase)
        values[phase]=recipes(ref['arrays'][phase+'_lgb_members'],cat,network)
    for name,sha in plan['existing_csv_sha256'].items():
        raw=shared.csv_bytes(ctx['sample'],values['final'][name])
        if hashlib.sha256(raw).hexdigest()!=sha:
            raise ValueError('Existing scored recipe not exactly reproduced: '+name)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'manifest.json',dict(experiment=EXPERIMENT,source_sha256=source_fingerprint(),
        plan_sha256=fingerprint(plan_path),cpu_artifact_sha256=ref['artifact_sha256'],
        gpu_artifact_sha256=checked['artifact_sha256'],selection_portability=portability,
        fitting_performed=False,gpu_allocated=False,existing_three_scored_csvs_exact=True))
    selected=ctx['arrays']['selection'];y=ctx['y'].iloc[selected].to_numpy()
    diagnostics=dict(overall=scores(y,values['calibration']),groups={})
    for name in shared.GROUPS:
        column=ctx['frames'].iloc[selected][name].reset_index(drop=True)
        entries=[]
        for value in [*sorted(column.dropna().unique().tolist()),None]:
            mask=column.isna().to_numpy() if value is None else column.eq(value).fillna(False).to_numpy(dtype=bool)
            entries.append(dict(value=None if value is None else str(value),
                **scores(y[mask],{k:p[mask] for k,p in values['calibration'].items()})))
        diagnostics['groups'][name]=entries
    candidates=[]
    for name in SUBMISSIONS:
        filename=f'stage63_{name}.csv'
        raw=shared.csv_bytes(ctx['sample'],values['final'][name])
        (output/filename).write_bytes(raw)
        archive=output/f'stage63_{name}.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr(filename,raw)
        with zipfile.ZipFile(archive) as z:
            if z.namelist()!=[filename] or z.read(filename)!=raw:raise ValueError('ZIP identity differs')
        candidates.append(dict(recipe=name,filename=filename,csv_sha256=fingerprint(output/filename),
            zip_filename=archive.name,zip_sha256=fingerprint(archive),rows=len(ctx['sample']),public_lb=None))
    arrays={phase+'_'+name:p for phase,items in values.items() for name,p in items.items()}
    write_npz(output/'predictions.npz',test_ids=ctx['sample'].id.to_numpy(),selection_indices=selected,**arrays)
    result=dict(status='complete; two fixed audited CSVs; submission pending',candidates=candidates,
        historical_h_diagnostics=diagnostics,manifest_sha256=fingerprint(output/'manifest.json'),
        predictions_sha256=fingerprint(output/'predictions.npz'),new_fits=0,gpu_allocated=False,
        sealed_evaluated=False,final_slots_changed=False,
        note='Five-predictor union reconciles the earlier finite diagnostic scopes. Both new fixed probes '
             'are submitted irrespective of historical-H/Public, with no new weight/seed/transform search. '
             'Full-query ranks before grouping, float64, average ties. H is historically selected, not fresh '
             'independent validation. Existing final pair remains fixed.')
    write_json(output/'summary.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','cpu-run','gpu-run','output','plan'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.cpu_run,args.gpu_run,args.output,args.plan)
