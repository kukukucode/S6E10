"""Verify source-probability OOF and unchanged seed42 controls without training imports."""
import hashlib
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .audit import fingerprint
from .diagnostics import read_json, valid_predictions
from .capacity_oof import capacity_producer_source, same_metric
from .original_audit import ORIGINAL_SHA256

EXPERIMENT = 'cpu_original_model_probability_nested_v1'
VARIANTS = ('distance_profiles_frequency', 'original_model_probability')
PURGE_RULE = ('Exclude each original row matching any competition train/test row on all21 '
              'predictors or on20 after omitting any one field. All competition predictors, '
              'including sealed/test, are used only for exclusion; their labels are never used.')


def original_model_producer_source():
    h = hashlib.sha256(capacity_producer_source().encode())
    for name in ('original_model', 'original_model_comparison', 'original_audit', 'original_distance'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def check_source_recipe(recipe, parameters, input_hashes):
    expected = dict(model_parameters=dict(parameters, n_estimators=500, random_state=42),
        input_sha256=input_hashes, original_sha256=ORIGINAL_SHA256, fixed_rounds=500,
        early_stopping=False, validation_scoring=False, competition_labels_used=False,
        independence_proven=False, rule=PURGE_RULE)
    if any(recipe.get(k) != v for k,v in expected.items()):
        raise ValueError('Stage37 frozen source recipe or pinned data identity differs.')
    counts = [recipe.get(k) for k in ('original_rows', 'query_predictor_rows',
        'exact_excluded_original_rows', 'extra_one_field_excluded_original_rows',
        'retained_original_rows', 'retained_positive_rows')]
    if (any(type(v) is not int or v < 0 for v in counts)
            or counts[0] != counts[2]+counts[3]+counts[4] or counts[1] < 1
            or not 0 < counts[5] < counts[4]):
        raise ValueError('Invalid stage37 source exclusion counts.')
    for key in ('exclusion_mask_sha256', 'category_sha256', 'model_sha256'):
        if not isinstance(recipe.get(key), str) or not re.fullmatch('[0-9a-f]{64}', recipe[key]):
            raise ValueError('Invalid stage37 source model/category/purge identity.')
    if set(recipe) != set(expected) | {'original_rows', 'query_predictor_rows',
            'exact_excluded_original_rows', 'extra_one_field_excluded_original_rows',
            'retained_original_rows', 'retained_positive_rows', 'exclusion_mask_sha256',
            'category_sha256', 'model_sha256'}:
        raise ValueError('Unexpected stage37 source recipe fields.')


def inspect_original_model_run(folder):
    folder = Path(folder).resolve()
    manifest,summary = (read_json(folder/name) for name in ('manifest.json','summary.json'))
    n = manifest.get('config',{}).get('n_splits')
    if (manifest.get('experiment') != EXPERIMENT or type(n) is not int or n < 2
            or summary.get('status') != 'complete' or summary.get('completed_folds') != n
            or summary.get('n_splits') != n):
        raise ValueError(f'Complete stage37 OOF required: {folder}. No automatic training.')
    names = ['split.npz','predictions.npz','original_model_summary.json'] + [f'{kind}_{f}.{ext}' for f in range(n)
        for kind,ext in (('fold','npz'),('fold','json'),('lock','json'),('inner','npz'))]
    missing = [name for name in names if not (folder/name).is_file()]
    if missing:
        raise ValueError('Incomplete stage37 OOF: '+', '.join(missing)+'. No automatic training.')
    return folder


def find_original_model_run(roots=('/kaggle/input','/kaggle/working'), override=None):
    if override is not None:
        return inspect_original_model_run(override)
    candidates,issues = set(),[]
    for root in map(Path,roots):
        if root.is_dir():
            for path in sorted(root.rglob('manifest.json')):
                try:
                    if read_json(path).get('experiment') == EXPERIMENT:
                        candidates.add(inspect_original_model_run(path.parent))
                except (OSError,ValueError,AttributeError) as error:
                    issues.append(str(error))
    if len(candidates) == 1:
        return candidates.pop()
    if candidates:
        raise ValueError('Multiple complete stage37 runs; set ORIGINAL_MODEL_RUN to one exact folder:\n'
                         +'\n'.join(map(str,sorted(candidates))))
    raise FileNotFoundError('Complete stage37 Output not found. Add its saved 5-fold Notebook Output. '
                            'Logs and submission CSV are not OOF. No automatic training.\n'+'\n'.join(issues))


def load_checked_original_model(run, seeds, rows, y, fold_id, seed_manifest, seed_locks, single, producer):
    run, seeds = inspect_original_model_run(run), Path(seeds)
    provenance = {}
    def record(name):
        path = run/name
        provenance[name] = fingerprint(path)
        return path
    manifest = read_json(record('manifest.json'))
    config = seed_manifest['config']
    protocol = {k:v for k,v in producer['protocol'].items() if k not in ('candidates','tie_break')}
    parameters = seed_manifest['model_parameters']['42']
    recipe = manifest.get('feature_definition', {}).get('source_provenance', {})
    check_source_recipe(recipe, parameters, seed_manifest['input_sha256'])
    definition = dict(reference='63-leaf distance_profiles_frequency', columns_added=['f26'],
        source_provenance=recipe, source_labels_joined=False, original_rows_added=False,
        source_recipe_selection='fixed before fitting; no validation or tuning',
        competition_statistics='current fit only; five label-independent TE folds')
    required = dict(schema_version=1, experiment=EXPERIMENT, source_sha256=original_model_producer_source(),
        config=config, protocol=protocol, input_sha256=seed_manifest['input_sha256'],
        split_sha256=seed_manifest['split_sha256'], feature_definition=definition,
        candidates=list(VARIANTS), model_parameters={v:parameters for v in VARIANTS},
        scope='LightGBM component only', tie_break='prefer first capacity for tied or small inner gains',
        ensemble_weights_changed=False, sealed_evaluated=False, submission_written=False)
    if any(manifest.get(k) != v for k,v in required.items()):
        raise ValueError('Stage37 data/source/config/protocol/feature identity differs from stage32.')
    versions = manifest.get('versions', {})
    if (set(versions) != {'python','numpy','pandas','lightgbm','sklearn','scipy','platform'}
            or versions.get('platform') not in ('Linux','Windows','Darwin')
            or any(not isinstance(versions.get(k),str) or not re.fullmatch(r'\d+\.\d+\.\d+(?:[a-zA-Z0-9.+-]*)', versions[k])
                   for k in ('python','numpy','pandas','lightgbm','sklearn','scipy'))):
        raise ValueError('Invalid stage37 producer runtime identity.')
    with np.load(seeds/'split.npz',allow_pickle=False) as a:
        expected={key:a[key].copy() for key in ('ids','development','sealed','development_fold_id')}
    with np.load(record('split.npz'),allow_pickle=False) as a:
        if any(not np.array_equal(a[k],v) for k,v in expected.items()):
            raise ValueError('Stage37 split arrays differ from stage32.')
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
            raise ValueError('Stage37 prediction/inner/lock/manifest hash mismatch.')
        if (any(meta.get(k)!=v for k,v in lock.items()) or lock['fold'] != fold
                or lock.get('te_seed') != config['seed']+fold or set(lock['inner']) != set(VARIANTS)
                or lock.get('selection_scope') != 'inner development only'
                or any(lock.get(k) is not False for k in ('outer_labels_used','sealed_labels_used','leaderboard_used'))):
            raise ValueError('Stage37 selection scope/metadata differs.')
        with np.load(inner,allow_pickle=False) as a:
            if not (np.array_equal(a['fit_indices'],fit) and np.array_equal(a['valid_indices'],iv)):
                raise ValueError('Stage37 inner partition differs.')
            for name in VARIANTS:
                p,info=a[name],lock['inner'][name]
                valid_predictions(p.reshape(-1,1),len(iv),1)
                if (p.shape != (len(iv),) or p.dtype != np.float64 or info['hit_round_cap'] is not False
                        or type(info['best_iteration']) is not int or type(info['evaluated_rounds']) is not int
                        or not 1 <= info['best_iteration'] <= info['evaluated_rounds'] < config['max_rounds']
                        or not np.isfinite(info['auc']) or abs(roc_auc_score(y[iv],p)-info['auc']) > 1e-12):
                    raise ValueError('Stage37 inner scores/rounds/dtype differ.')
            with np.load(seeds/f'inner_{fold}.npz', allow_pickle=False) as b:
                control = seed_locks[fold]['inner']['42']
                raw = lock['inner'][VARIANTS[0]]
                if (not np.array_equal(a[VARIANTS[0]], b['predictions'][:,0])
                        or raw['best_iteration'] != control['rounds']
                        or raw['evaluated_rounds'] != control['evaluated_rounds']
                        or not same_metric(raw['auc'], control['auc'])):
                    raise ValueError('Stage37/32 raw inner controls differ; not a one-component ablation.')
        chosen = VARIANTS[1] if (lock['inner'][VARIANTS[1]]['auc']-lock['inner'][VARIANTS[0]]['auc']
                                > protocol['min_inner_gain']) else VARIANTS[0]
        if lock['selected_variant'] != chosen or lock['selected_rounds'] != lock['inner'][chosen]['best_iteration']:
            raise ValueError('Stage37 decision differs from frozen inner rule.')
        with np.load(binary,allow_pickle=False) as a:
            r,p=a['reference_pred'],a['selected_pred']
            valid_predictions(np.column_stack((r,p)),len(valid),2)
            if (not np.array_equal(a['valid_indices'],valid) or r.dtype != np.float64 or p.dtype != np.float64
                    or (chosen==VARIANTS[0] and not np.array_equal(r,p))):
                raise ValueError('Stage37 outer partition/reference/dtype differs.')
            if not np.array_equal(r, single[valid]):
                raise ValueError('Stage37/32 raw outer controls differ; not a one-component ablation.')
            reference[valid],selected[valid]=r,p
        auc=[float(roc_auc_score(y[valid],p)) for p in (reference[valid],selected[valid])]
        if (not same_metric(meta['reference_auc'],auc[0]) or not same_metric(meta['selected_auc'],auc[1])
                or not same_metric(meta['delta'],auc[1]-auc[0])):
            raise ValueError('Stage37 outer metrics differ from checked predictions.')
        locks.append(lock)
    with np.load(record('predictions.npz'),allow_pickle=False) as a:
        if not (np.array_equal(a['ids'],rows['id']) and np.array_equal(a['y'],y)
                and np.array_equal(a['fold_id'],fold_id) and np.array_equal(a['reference_oof'],reference)
                and np.array_equal(a['selected_oof'],selected)):
            raise ValueError('Stage37 aggregate predictions differ from checked folds.')
    auc=[float(roc_auc_score(y,p)) for p in (reference,selected)]
    if (not same_metric(summary['reference_nested_oof_auc'],auc[0])
            or not same_metric(summary['selected_nested_oof_auc'],auc[1])
            or not same_metric(summary['pooled_delta'],auc[1]-auc[0])
            or summary.get('sealed_evaluated') is not False or summary.get('submission_written') is not False):
        raise ValueError('Stage37 summary differs from checked predictions.')
    deltas = [read_json(run/f'fold_{f}.json')['delta'] for f in range(config['n_splits'])]
    if (summary.get('fold_wins') != sum(d>0 for d in deltas)
            or summary.get('fold_losses') != sum(d<0 for d in deltas)
            or summary.get('fold_ties') != sum(d==0 for d in deltas)):
        raise ValueError('Stage37 summary fold counts differ.')
    if summary.get('folds') != [read_json(run/f'fold_{f}.json') for f in range(config['n_splits'])]:
        raise ValueError('Stage37 summary fold metadata differs.')
    for key in ('current_invocation_seconds','sum_fold_seconds','source_model_seconds','total_invocation_seconds'):
        value = summary.get(key)
        if not same_metric(value, value if isinstance(value, (int,float)) else np.nan) or value < 0:
            raise ValueError('Invalid stage37 timing.')
    times = [read_json(run/f'fold_{f}.json')['seconds'] for f in range(config['n_splits'])]
    if (any(not same_metric(t,t) or t < 0 for t in times)
            or not same_metric(summary['sum_fold_seconds'], sum(times))
            or summary.get('partial_auc') is not None or summary.get('device') != 'cpu'
            or summary.get('original_source') != recipe
            or read_json(record('original_model_summary.json')) != recipe
            or summary.get('original_source_summary_sha256') != provenance['original_model_summary.json']):
        raise ValueError('Stage37 source report or summary differs from checked artifacts.')
    # Stored recipe/model hashes are checked; this reader does not refit or prove source independence.
    return reference,selected,locks,manifest,provenance
