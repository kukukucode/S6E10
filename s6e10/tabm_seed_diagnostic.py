"""One fixed-lock model-RNG diagnostic against the complete stage55 producer."""
import hashlib
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score

from . import tabm_deployment as base
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import fingerprint

EXPERIMENT = 'tabm_member_seed_diagnostic_v1'
SEEDS = (9001, 9002, 9003, 9004, 9005)
REFERENCE_MANIFEST = '928cf9bc4d587fe49e0d3a089e8e0d96b18996bee5c4b9f09c7d7bb574a70265'
REFERENCE_ARTIFACT = 'd7422fcc7ed0f37da6a530281d44708e69c2a95106f609479fbaa721c4b0650e'
NOTE = ('One schedule9001..9005 changes only model/init/dropout/batch RNG. '
        'Stage55 partitions, feature seeds42+i, architecture, epoch38 and mixture lock stay fixed. '
        'Five-member probability means share the same development-held rows. '
        'Complete reference and all later candidate caches are checked before missing fits. '
        'No new tuning, tree fitting, fitting-cache import, optimizer resume, automatic refit, '
        'sealed/test scoring, submission or adoption from held AUC. '
        'GPU runtime must match reference; arithmetic reuse is explicit. '
        'Historical development is exploratory; CPU permits small fixtures only.')


def source_fingerprint():
    return hashlib.sha256((base.source_fingerprint()+Path(__file__).read_text(encoding='utf-8')).encode()).hexdigest()


def find_reference(override=None,root='/kaggle/input'):
    candidates=[Path(override)] if override is not None else [p.parent for p in Path(root).rglob('manifest.json')]
    matches=[p for p in candidates if (p/'manifest.json').is_file()
             and fingerprint(p/'manifest.json')==REFERENCE_MANIFEST]
    if len(matches)!=1:
        raise FileNotFoundError('Attach stage55 Version3 saved Output; exact reference missing or ambiguous')
    return matches[0]


def reference(data, run, expected_hashes=None):
    checked = base.checked_producer(data, run, expected_hashes=expected_hashes)
    m = checked['manifest']; c = checked['context']; lock = checked['lock']
    config = base.nn.TabMConfig(**m['nn_config'])
    if m['mode'] != 'development' or lock['tabm_weight'] <= 0:
        raise ValueError('Complete development reference with active TabM required')
    if not config.test_only_cpu and (checked['manifest_sha256'] != REFERENCE_MANIFEST
            or checked['artifact_sha256'] != REFERENCE_ARTIFACT
            or (lock['epochs'],lock['cat_view'],lock['cat_weight'],lock['tabm_weight'])
            != (38,'numeric_ratings',.25,.5)):
        raise ValueError('Expected immutable stage55 Version3 reference required')
    if config.n_splits > len(SEEDS): raise ValueError('Seed schedule is fixed')
    for fit,_ in c['splits']:
        if np.intersect1d(fit,c['arrays']['evaluation']).size or np.intersect1d(fit,c['arrays']['sealed']).size:
            raise ValueError('Held/sealed rows entered diagnostic fit')
    return checked, config


def lock_for(ref, config):
    return dict(reference_manifest_sha256=ref['manifest_sha256'],reference_artifact_sha256=ref['artifact_sha256'],
        epochs=ref['lock']['epochs'],cat_view=ref['lock']['cat_view'],cat_weight=ref['lock']['cat_weight'],
        tabm_weight=ref['lock']['tabm_weight'],model_seeds=list(SEEDS[:config.n_splits]),
        feature_seeds=[42+i for i in range(config.n_splits)],selection_scope='none; fixed-lock diagnostic',
        adoption_allowed=False,held_labels_used_for_fitting=False)


def manifest_for(ref, config):
    return dict(schema_version=1,experiment=EXPERIMENT,source_sha256=source_fingerprint(),
        input_sha256=ref['manifest']['input_sha256'],reference_manifest_sha256=ref['manifest_sha256'],
        reference_artifact_sha256=ref['artifact_sha256'],reference_source_sha256=base.source_fingerprint(),
        nn_config=asdict(config),versions=ref['manifest']['versions'],compute=ref['manifest']['compute']['tabm'],
        reference_runtime_required=True,lock=lock_for(ref,config),sealed_evaluated=False,
        submission_written=False,note=NOTE)


def identity(run, ref, config, member):
    return dict(manifest_sha256=fingerprint(run/'manifest.json'),lock_sha256=fingerprint(run/'lock.json'),
        phase='member',fold=member,model_seed=SEEDS[member],feature_seed=42+member,
        epochs=ref['lock']['epochs'],reference_member_summary_sha256=fingerprint(
            Path(ref['run'])/f'member_{member}_tabm_tabm/summary.json'))


def preprocessing_equal(folder, reference_folder):
    if base.nn.read(folder/'preprocessing.json') != base.nn.read(reference_folder/'preprocessing.json'):
        raise ValueError('Diagnostic preprocessing metadata changed')
    with np.load(reference_folder/'preprocessing.npz',allow_pickle=False) as a:
        base.check_arrays(folder/'preprocessing.npz',{k:a[k] for k in a.files})


def checked_member(run, ref, config, member):
    c=ref['context'];folder=run/f'member_{member}'
    value=base.nn.checked_fit(folder,identity(run,ref,config,member),c['splits'][member][0],
        c['held'],c['frames'],c['labels'],config)
    if value is not None:
        preprocessing_equal(folder,Path(ref['run'])/f'member_{member}_tabm_tabm')
    return value


def create_member(run, ref, config, member, modules):
    c=ref['context'];fit=c['splits'][member][0];held=c['held'];folder=run/f'member_{member}'
    folder.mkdir();ident=identity(run,ref,config,member);write_json(folder/'identity.json',ident)
    tick=time.perf_counter()
    processor,xf,xh=base.nn.prepare_tabm_pair(c['frames'].iloc[fit],c['frames'].iloc[held],
        c['labels'].iloc[fit],ident['feature_seed'])
    elapsed=time.perf_counter()-tick;meta,arrays=processor.state()
    write_json(folder/'preprocessing.json',meta);write_npz(folder/'preprocessing.npz',**arrays)
    preprocessing_equal(folder,Path(ref['run'])/f'member_{member}_tabm_tabm')
    # Keep the old frozen modules byte-identical. Only the RNG field passed to their
    # low-level fixed-epoch trainer changes; feature preparation uses the original seed.
    values=asdict(config);values['seed']=ident['model_seed'];training_config=SimpleNamespace(**values)
    print(f'Member {member}: model seed={ident["model_seed"]}, feature seed={ident["feature_seed"]}, '
          f'fixed epochs={ident["epochs"]}; {len(fit)} fit / {len(held)} held',flush=True)
    p,state,m=base.nn.train_network(processor,xf,xh,c['labels'].iloc[fit],training_config,*modules,
        tune_y=None,fixed_epochs=ident['epochs'])
    temporary=folder/'model.pt.tmp';modules[0].save(state,temporary);temporary.replace(folder/'model.pt')
    write_npz(folder/'predictions.npz',fit=fit,held=held,fit_ids=c['frames'].id.iloc[fit].to_numpy(),
        held_ids=c['frames'].id.iloc[held].to_numpy(),fit_y=c['labels'].iloc[fit].to_numpy(),
        held_y=np.empty(0,dtype=c['labels'].dtype),predictions=p)
    m.update(identity=ident,preprocessing_seconds=elapsed,
        artifact_sha256={k:fingerprint(folder/k) for k in sorted(base.nn.FIT_FILES-{'summary.json'})})
    write_json(folder/'summary.json',m)
    return checked_member(run,ref,config,member)


def aggregate(run,ref,config,cache):
    a=ref['arrays'];weight=ref['lock']['tabm_weight'];rows=len(a['prediction_ids'])
    ready=[i for i,v in enumerate(cache) if v is not None]
    nn=np.full((config.n_splits,rows),np.nan)
    for i in ready: nn[i]=cache[i][0]
    candidate=(1-weight)*a['member_predictions'][:,:,0]+weight*nn
    complete=len(ready)==config.n_splits
    means=candidate.mean(0) if complete else np.full(rows,np.nan)
    arrays=dict(prediction_ids=a['prediction_ids'],reference_member_predictions=a['member_predictions'][:,:,1],
        reference_predictions=a['predictions'][:,1],candidate_tabm_members=nn,
        candidate_member_predictions=candidate,candidate_predictions=means)
    summary=dict(status='complete' if complete else 'partial',manifest_sha256=fingerprint(run/'manifest.json'),
        lock_sha256=fingerprint(run/'lock.json'),completed_members=ready,model_seeds=list(SEEDS[:config.n_splits]),
        epochs=ref['lock']['epochs'],member_seconds={str(i):base.fit_seconds(cache[i]) for i in ready},
        prediction_rows=rows,adoption_allowed=False,sealed_evaluated=False,submission_written=False,note=NOTE)
    if complete:
        y=ref['context']['y'].iloc[ref['context']['arrays']['evaluation']].to_numpy()
        arrays['evaluation_y']=y
        scores={k:float(roc_auc_score(y,v)) for k,v in (
            ('reference_blend',arrays['reference_predictions']),('candidate_blend',means),
            ('reference_tabm',a['tabm_members'].mean(0)),('candidate_tabm',nn.mean(0)))}
        summary.update(averaged_auc=scores,blend_delta=scores['candidate_blend']-scores['reference_blend'],
            tabm_delta=scores['candidate_tabm']-scores['reference_tabm'],
            individual_blend_deltas=[float(roc_auc_score(y,candidate[i])-roc_auc_score(y,arrays[
                'reference_member_predictions'][i])) for i in ready],
            evaluation_scope='one repeatedly inspected held set; not five independent fold confirmations')
    return arrays,summary


def audit_existing(run,ref,config):
    allowed={'manifest.json','lock.json','predictions.npz','summary.json'}|{f'member_{i}' for i in range(config.n_splits)}
    if any(p.name not in allowed or p.is_symlink() for p in run.iterdir()):raise ValueError('Unexpected diagnostic files')
    if base.nn.read(run/'lock.json') != lock_for(ref,config):raise ValueError('Diagnostic lock changed')
    cache=[checked_member(run,ref,config,i) for i in range(config.n_splits)]
    if (run/'summary.json').exists() or (run/'predictions.npz').exists():
        if not all((run/k).is_file() for k in ('summary.json','predictions.npz')):
            raise ValueError('Interrupted diagnostic publication; inspect before recovery')
        arrays,summary=aggregate(run,ref,config,cache)
        saved=base.nn.read(run/'summary.json');elapsed=saved.pop('current_invocation_seconds',None)
        sha=saved.pop('prediction_sha256',None)
        if not base.nn.positive(elapsed) or sha!=fingerprint(run/'predictions.npz'):
            raise ValueError('Diagnostic duration/prediction bytes differ')
        base.nn.equivalent(saved,summary);base.check_arrays(run/'predictions.npz',arrays)
    return cache


def run_seed_diagnostic(data,reference_run,output,folds=None,expected_hashes=None):
    begin=time.perf_counter();ref,config=reference(data,reference_run,expected_hashes)
    ref['run']=str(Path(reference_run).resolve());run=Path(output).resolve()
    if run==Path(ref['run']) or run.is_relative_to(Path(ref['run'])) or Path(ref['run']).is_relative_to(run):
        raise ValueError('Output must be separate from immutable reference')
    requested=list(range(config.n_splits)) if folds is None else list(folds)
    if not requested or len(set(requested))!=len(requested) or any(
            type(i) is not int or not 0<=i<config.n_splits for i in requested):raise ValueError('Invalid member request')
    torch,tabm,embeddings,compute,versions=base.nn.torch_preflight(config)
    versions=dict(versions,catboost=base.cb.__version__)
    if versions!=ref['manifest']['versions'] or compute!=ref['manifest']['compute']['tabm']:
        raise ValueError('Diagnostic runtime must match reference; no silent cross-runtime comparison')
    ensure_manifest(run,manifest_for(ref,config))
    lock=run/'lock.json'
    if not lock.exists():
        if {p.name for p in run.iterdir()}!={'manifest.json'}:raise ValueError('Fit before diagnostic lock')
        write_json(lock,lock_for(ref,config))
    cache=audit_existing(run,ref,config)
    if (run/'summary.json').exists() and base.nn.read(run/'summary.json')['status']=='complete':
        return base.nn.read(run/'summary.json')
    for i in requested:
        if cache[i] is None:cache[i]=create_member(run,ref,config,i,(torch,tabm,embeddings))
    arrays,summary=aggregate(run,ref,config,cache);write_npz(run/'predictions.npz',**arrays)
    summary.update(current_invocation_seconds=time.perf_counter()-begin,prediction_sha256=fingerprint(run/'predictions.npz'))
    write_json(run/'summary.json',summary)
    audit_existing(run,ref,config)
    return summary


def checked_result(data,reference_run,output,expected_hashes=None):
    """Portable whole-byte/array/state reader; no GPU forward replay or fitting."""
    ref,config=reference(data,reference_run,expected_hashes);ref['run']=str(Path(reference_run).resolve())
    run=Path(output).resolve()
    if base.nn.read(run/'manifest.json')!=manifest_for(ref,config):raise ValueError('Diagnostic manifest differs')
    if not all((run/k).is_file() for k in ('summary.json','predictions.npz')):
        raise ValueError('Complete diagnostic publication required')
    cache=audit_existing(run,ref,config)
    if any(v is None for v in cache):raise ValueError('Complete diagnostic required')
    arrays,summary=aggregate(run,ref,config,cache)
    return dict(reference=ref,arrays=arrays,summary=summary,manifest_sha256=fingerprint(run/'manifest.json'))
