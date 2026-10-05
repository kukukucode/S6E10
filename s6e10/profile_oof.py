"""Read checked stage23 predictions without importing training libraries."""
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .audit import fingerprint
from .diagnostics import PRODUCER_FILES, read_json, valid_predictions

EXPERIMENT = 'cpu_distance_profiles_nested_v1'
VARIANTS = ('distance_target_encoding', 'distance_profiles')
DEFINITION = dict(profile_columns=['distance_age_mean','distance_business_class_share','distance_business_travel_share'],
    group_key='exact Flight Distance', fit_scope='current fit predictors only',
    missing_predictors='excluded from means; no observations stay missing',
    fallback='current fit observed global mean', missing_distance='separate group',
    test_validation_statistics_used=False, te_folds=5, smoothing=100.,
    te_splitter='shuffled KFold, label independent', te_seed_rule='config.seed + outer fold')


def same_metric(actual, expected):
    return isinstance(actual,(int,float)) and np.isfinite(actual) and abs(actual-expected) <= 1e-12


def profile_producer_source():
    root = Path(__file__).parent
    core = hashlib.sha256()
    for name in PRODUCER_FILES[:7]:
        core.update(f'{name}.py'.encode())
        core.update((root/f'{name}.py').read_text(encoding='utf-8').encode())
    nested = hashlib.sha256(core.hexdigest().encode())
    for name in ('rating_features','nested','sealed'):
        nested.update(f'{name}.py'.encode())
        nested.update((root/f'{name}.py').read_text(encoding='utf-8').encode())
    profiles = hashlib.sha256(nested.hexdigest().encode())
    for name in ('distance_te_features','distance_profiles','profile_comparison'):
        profiles.update(f'{name}.py'.encode())
        profiles.update((root/f'{name}.py').read_text(encoding='utf-8').encode())
    return profiles.hexdigest()


def inspect_profile_run(folder):
    folder = Path(folder).resolve()
    manifest,summary = (read_json(folder/name) for name in ('manifest.json','summary.json'))
    n = manifest.get('config',{}).get('n_splits')
    if (manifest.get('experiment') != EXPERIMENT or type(n) is not int or n < 2
            or summary.get('status') != 'complete' or summary.get('completed_folds') != n
            or summary.get('n_splits') != n):
        raise ValueError(f'Complete stage23 OOF required: {folder}. No automatic training.')
    names = ['split.npz','predictions.npz'] + [f'{kind}_{f}.{ext}' for f in range(n)
        for kind,ext in (('fold','npz'),('fold','json'),('lock','json'),('inner','npz'))]
    missing = [name for name in names if not (folder/name).is_file()]
    if missing:
        raise ValueError('Incomplete stage23 OOF: '+', '.join(missing)+'. No automatic training.')
    return folder


def find_profile_run(roots=('/kaggle/input','/kaggle/working'), override=None):
    if override is not None:
        return inspect_profile_run(override)
    candidates,issues = set(),[]
    for root in map(Path,roots):
        if root.is_dir():
            for path in sorted(root.rglob('manifest.json')):
                try:
                    if read_json(path).get('experiment') == EXPERIMENT:
                        candidates.add(inspect_profile_run(path.parent))
                except (OSError,ValueError,AttributeError) as error:
                    issues.append(str(error))
    if len(candidates) == 1:
        return candidates.pop()
    if candidates:
        raise ValueError('Multiple complete stage23 runs; set PROFILE_RUN to one exact folder:\n'
                         +'\n'.join(map(str,sorted(candidates))))
    raise FileNotFoundError('Complete stage23 Output not found. Add its saved 5-fold Notebook Output. '
                            'Logs and submission CSV are not OOF. No automatic training.\n'+'\n'.join(issues))


def load_checked_profile(run,lgb_te,rows,y,fold_id,lgb,lgb_locks,lgb_manifest):
    run,lgb_te = inspect_profile_run(run),Path(lgb_te)
    provenance = {}
    def record(name):
        path=run/name
        provenance[name]=fingerprint(path)
        return path
    manifest=read_json(record('manifest.json'))
    config,protocol=manifest['config'],manifest['protocol']
    if (manifest.get('schema_version') != 1 or manifest.get('source_sha256') != profile_producer_source()
            or manifest.get('feature_definition') != DEFINITION or manifest.get('candidates') != list(VARIANTS)
            or manifest.get('scope') != 'LightGBM component only'
            or manifest.get('tie_break') != 'prefer distance TE for tied or small inner gains'
            or any(manifest.get(k) is not False for k in ('ensemble_weights_changed','sealed_evaluated','submission_written'))
            or any(manifest.get(k) != lgb_manifest.get(k) for k in
                   ('input_sha256','config','protocol','model_parameters','split_sha256','versions'))):
        raise ValueError('Stage23 data/source/config/runtime/protocol/feature identity differs from stage14.')
    with np.load(lgb_te/'split.npz',allow_pickle=False) as a:
        expected={key:a[key].copy() for key in ('ids','development','sealed','development_fold_id')}
    with np.load(record('split.npz'),allow_pickle=False) as a:
        if any(not np.array_equal(a[k],v) for k,v in expected.items()):
            raise ValueError('Stage23 split arrays differ from stage14.')
    summary=read_json(record('summary.json'))
    reference,selected=np.full(len(y),np.nan),np.full(len(y),np.nan)
    locks=[]
    for fold in range(config['n_splits']):
        valid,outer_fit=np.flatnonzero(fold_id==fold),np.flatnonzero(fold_id!=fold)
        fit,iv=train_test_split(outer_fit,test_size=protocol['inner_valid_fraction'],
            random_state=protocol['inner_seed']+fold,stratify=y[outer_fit])
        fit,iv=np.sort(fit),np.sort(iv)
        meta,lock=(read_json(record(f'{kind}_{fold}.json')) for kind in ('fold','lock'))
        inner,binary=record(f'inner_{fold}.npz'),record(f'fold_{fold}.npz')
        if (meta['prediction_sha256'] != provenance[f'fold_{fold}.npz']
                or meta['lock_sha256'] != provenance[f'lock_{fold}.json']
                or lock['inner_prediction_sha256'] != provenance[f'inner_{fold}.npz']
                or lock['manifest_sha256'] != provenance['manifest.json']):
            raise ValueError('Stage23 prediction/inner/lock/manifest hash mismatch.')
        if (any(meta.get(k)!=v for k,v in lock.items()) or lock['fold'] != fold
                or lock.get('te_seed') != config['seed']+fold or set(lock['inner']) != set(VARIANTS)
                or lock.get('selection_scope') != 'inner development only'
                or any(lock.get(k) is not False for k in ('outer_labels_used','sealed_labels_used','leaderboard_used'))):
            raise ValueError('Stage23 selection scope/metadata differs.')
        with np.load(inner,allow_pickle=False) as a:
            if not (np.array_equal(a['fit_indices'],fit) and np.array_equal(a['valid_indices'],iv)):
                raise ValueError('Stage23 inner partition differs.')
            for name in VARIANTS:
                p,info=a[name],lock['inner'][name]
                valid_predictions(p.reshape(-1,1),len(iv),1)
                if (p.shape != (len(iv),) or p.dtype != np.float64 or info['hit_round_cap'] is not False
                        or type(info['best_iteration']) is not int or type(info['evaluated_rounds']) is not int
                        or not 1 <= info['best_iteration'] <= info['evaluated_rounds'] < config['max_rounds']
                        or not np.isfinite(info['auc']) or abs(roc_auc_score(y[iv],p)-info['auc']) > 1e-12):
                    raise ValueError('Stage23 inner scores/rounds/dtype differ.')
            with np.load(lgb_te/f'inner_{fold}.npz',allow_pickle=False) as b:
                if (not np.array_equal(a[VARIANTS[0]],b[VARIANTS[0]])
                        or lock['inner'][VARIANTS[0]] != lgb_locks[fold]['inner'][VARIANTS[0]]):
                    raise ValueError('Stage23 reference inner TE differs from stage14.')
        chosen = VARIANTS[1] if (lock['inner'][VARIANTS[1]]['auc']-lock['inner'][VARIANTS[0]]['auc']
                                > protocol['min_inner_gain']) else VARIANTS[0]
        if lock['selected_variant'] != chosen or lock['selected_rounds'] != lock['inner'][chosen]['best_iteration']:
            raise ValueError('Stage23 decision differs from frozen inner rule.')
        with np.load(binary,allow_pickle=False) as a:
            r,p=a['reference_pred'],a['selected_pred']
            valid_predictions(np.column_stack((r,p)),len(valid),2)
            if (not np.array_equal(a['valid_indices'],valid) or r.dtype != np.float64 or p.dtype != np.float64
                    or (chosen==VARIANTS[0] and not np.array_equal(r,p))):
                raise ValueError('Stage23 outer partition/reference/dtype differs.')
            if lgb_locks[fold]['selected_variant']==VARIANTS[0] and not np.array_equal(r,lgb[valid]):
                raise ValueError('Stage23 reference outer TE differs from stage14.')
            reference[valid],selected[valid]=r,p
        auc=[float(roc_auc_score(y[valid],p)) for p in (reference[valid],selected[valid])]
        if (not same_metric(meta['reference_auc'],auc[0]) or not same_metric(meta['selected_auc'],auc[1])
                or not same_metric(meta['delta'],auc[1]-auc[0])):
            raise ValueError('Stage23 outer metrics differ from checked predictions.')
        locks.append(lock)
    with np.load(record('predictions.npz'),allow_pickle=False) as a:
        if not (np.array_equal(a['ids'],rows['id']) and np.array_equal(a['y'],y)
                and np.array_equal(a['fold_id'],fold_id) and np.array_equal(a['reference_oof'],reference)
                and np.array_equal(a['selected_oof'],selected)):
            raise ValueError('Stage23 aggregate predictions differ from checked folds.')
    auc=[float(roc_auc_score(y,p)) for p in (reference,selected)]
    if (not same_metric(summary['reference_nested_oof_auc'],auc[0])
            or not same_metric(summary['selected_nested_oof_auc'],auc[1])
            or not same_metric(summary['pooled_delta'],auc[1]-auc[0])
            or summary.get('sealed_evaluated') is not False or summary.get('submission_written') is not False):
        raise ValueError('Stage23 summary differs from checked predictions.')
    return reference,selected,locks,manifest,provenance
