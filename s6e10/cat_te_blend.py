"""Read-only nested CatBoost addition to checked distance-TE LGB/XGB predictions."""
import hashlib
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .artifacts import ensure_manifest, write_json
from .audit import fingerprint
from .diagnostics import CAT_EXPERIMENT, load_checked_oof, producer_sources, read_json, valid_predictions
from .distance_te_blend import VARIANTS, load_checked_te
from .dual_distance_te_blend import find_dual_blend_inputs, load_checked_xgb_te

EXPERIMENT = 'cpu_cat_distance_target_encoding_nested_v1'
WEIGHTS = (0., .25, .5, .75, 1.)
DEFINITION = dict(added_features=['distance_target_encoding'], raw_columns_kept=True,
    smoothing=100., te_folds=5, seed_rule='config.seed + outer fold',
    te_splitter='shuffled KFold, label independent', training_encoding='exclude entire TE held partition',
    validation_encoding='current model fit partition only', output_dtype='float32')
NOTE = ('Read-only evaluation of three frozen nested procedures: TE LGB/XGB base, base plus raw '
        'CatBoost, and base plus stage19 inner-selected CatBoost. Each outer fold uses only its own '
        'inner labels to choose coarse XGB and CatBoost weights, after the source-locked inner '
        'representation choices. Weights are locked before new blend scoring; report all three '
        'without an outer-selected winner or averaged outer weights. No training, submission CSV '
        'or sealed scoring. This is not the stage18 fixed submission procedure. Previously inspected '
        'development rows remain exploratory; no independent evaluation, zero historical selection '
        'bias or Public/Private gain claim. Do not refine the grid or features from these outer scores.')


def cat_te_producer_source():
    h = hashlib.sha256(producer_sources()[CAT_EXPERIMENT].encode())
    for name in ('distance_te_features', 'feature_comparison', 'diagnostics', 'oof_outputs',
                 'cat_distance_te_comparison'):
        h.update(f'{name}.py'.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def inspect_cat_te_run(folder):
    folder = Path(folder).resolve()
    manifest, summary = (read_json(folder / n) for n in ('manifest.json', 'summary.json'))
    n = manifest.get('config', {}).get('n_splits')
    if (manifest.get('experiment') != EXPERIMENT or type(n) is not int or n < 2
            or summary.get('status') != 'complete' or summary.get('completed_folds') != n
            or summary.get('n_splits') != n):
        raise ValueError(f'Complete stage19 OOF required: {folder}. No automatic training.')
    required = ['split.npz', 'predictions.npz'] + [f'{kind}_{f}.{ext}' for f in range(n)
        for kind, ext in (('fold', 'npz'), ('fold', 'json'), ('lock', 'json'), ('inner', 'npz'))]
    missing = [name for name in required if not (folder/name).is_file()]
    if missing:
        raise ValueError('Incomplete stage19 OOF: ' + ', '.join(missing) + '. No automatic training.')
    return folder


def find_cat_te_run(roots=('/kaggle/input', '/kaggle/working'), override=None):
    if override is not None:
        return inspect_cat_te_run(override)
    candidates, issues = set(), []
    for root in map(Path, roots):
        if root.is_dir():
            for path in sorted(root.rglob('manifest.json')):
                try:
                    if read_json(path).get('experiment') == EXPERIMENT:
                        candidates.add(inspect_cat_te_run(path.parent))
                except (OSError, ValueError, AttributeError) as error:
                    issues.append(str(error))
    if len(candidates) == 1:
        return candidates.pop()
    if candidates:
        raise ValueError('Multiple complete stage19 runs; set CAT_TE_RUN to one exact folder:\n'
                         + '\n'.join(map(str, sorted(candidates))))
    raise FileNotFoundError('Complete stage19 Output not found. Keep same-Session working files or '
                           'attach its saved Notebook Output. No automatic training.\n'+'\n'.join(issues))


def find_cat_blend_inputs(reference=None, lgb_te=None, xgb_te=None, cat_te=None,
                          roots=('/kaggle/input', '/kaggle/working')):
    reference, lgb_te, xgb_te = find_dual_blend_inputs(reference, lgb_te, xgb_te, roots)
    cat_te = find_cat_te_run(roots, cat_te)
    print('CatBoost distance TE OOF:', cat_te)
    return reference, lgb_te, xgb_te, cat_te


def load_checked_cat_te(run, reference, rows, y, fold_id, pred, identity):
    run, reference = inspect_cat_te_run(run), Path(reference)
    producer = read_json(reference/'manifest.json')
    base = read_json(reference/'base'/'manifest.json')
    config, protocol, provenance = producer['config'], base['selection_protocol'], {}
    def record(name):
        path = run/name
        provenance[name] = fingerprint(path)
        return path
    manifest = read_json(record('manifest.json'))
    if (manifest['input_sha256'] != producer['input_sha256'] or manifest['config'] != config
            or manifest['protocol'] != producer['protocol'] or manifest['model_parameters'] != producer['cat_parameters']
            or manifest['source_sha256'] != cat_te_producer_source() or manifest['feature_definition'] != DEFINITION
            or manifest.get('schema_version') != 1 or manifest.get('scope') != 'CatBoost component only'
            or manifest.get('candidates') != list(VARIANTS)
            or manifest.get('tie_break') != 'raw for tied or small inner gains'
            or any(manifest.get(k) is not False for k in
                   ('raw_inner_reference_reused', 'ensemble_weights_changed', 'outer_early_stopping',
                    'sealed_evaluated', 'submission_written'))):
        raise ValueError('Stage19 data/source/config/protocol/feature identity differs from reference.')
    if any(manifest['versions'].get(k) != producer['versions'].get(k)
           for k in ('python', 'numpy', 'pandas', 'lightgbm', 'catboost', 'sklearn', 'scipy', 'platform')):
        raise ValueError('Stage19/reference producer runtime differs.')
    raw_identity = manifest.get('raw_reference_artifact_sha256')
    if not isinstance(raw_identity, dict) or (raw_identity and raw_identity != identity):
        raise ValueError('Stage19 reused raw reference artifact identity differs.')
    with np.load(reference/'split.npz', allow_pickle=False) as a:
        expected = {key: a[key].copy() for key in ('ids','development','sealed','development_fold_id')}
    split_sha = hashlib.sha256(expected['ids'].tobytes()+expected['development'].tobytes()
                              +expected['sealed'].tobytes()+fold_id.tobytes()).hexdigest()
    if manifest['split_sha256'] != split_sha:
        raise ValueError('Stage19 split hash differs.')
    with np.load(record('split.npz'), allow_pickle=False) as a:
        if any(not np.array_equal(a[k], v) for k, v in expected.items()):
            raise ValueError('Stage19 split arrays differ.')
    record('summary.json')
    selected, locks = np.full(len(y), np.nan), []
    for fold in range(config['n_splits']):
        valid, outer_fit = np.flatnonzero(fold_id == fold), np.flatnonzero(fold_id != fold)
        fit, iv = train_test_split(outer_fit, test_size=protocol['inner_valid_fraction'],
            random_state=protocol['inner_seed']+fold, stratify=y[outer_fit])
        fit, iv = np.sort(fit), np.sort(iv)
        meta, lock = (read_json(record(f'{kind}_{fold}.json')) for kind in ('fold','lock'))
        binary, inner = record(f'fold_{fold}.npz'), record(f'inner_{fold}.npz')
        if (meta['prediction_sha256'] != provenance[f'fold_{fold}.npz']
                or meta['lock_sha256'] != provenance[f'lock_{fold}.json']
                or lock['inner_prediction_sha256'] != provenance[f'inner_{fold}.npz']):
            raise ValueError('Stage19 prediction/inner/lock hash mismatch.')
        if (any(meta.get(k) != v for k, v in lock.items()) or lock['fold'] != fold
                or lock['te_seed'] != config['seed']+fold or set(lock['inner']) != set(VARIANTS)
                or lock.get('selection_scope') != 'inner development only'
                or any(lock.get(k) is not False for k in ('outer_labels_used','sealed_labels_used','leaderboard_used'))):
            raise ValueError('Stage19 selection scope/metadata differs.')
        with np.load(inner, allow_pickle=False) as a:
            if not (np.array_equal(a['fit_indices'], fit) and np.array_equal(a['valid_indices'], iv)):
                raise ValueError('Stage19 inner partition differs.')
            for name in VARIANTS:
                p, info = a[name], lock['inner'][name]
                valid_predictions(p.reshape(-1,1), len(iv), 1)
                if (p.shape != (len(iv),) or p.dtype != np.float64
                        or not isinstance(info['auc'], (int, float))
                        or not np.isfinite(info['auc']) or not 0 <= info['auc'] <= 1
                        or abs(roc_auc_score(y[iv],p)-info['auc']) > 1e-12 or info['hit_round_cap'] is not False
                        or type(info['best_iteration']) is not int or type(info['evaluated_rounds']) is not int
                        or not 1 <= info['best_iteration'] <= info['evaluated_rounds'] < config['max_rounds']):
                    raise ValueError('Stage19 inner scores/rounds/dtype differ.')
        chosen = max(VARIANTS,key=lambda name:lock['inner'][name]['auc'])
        if lock['inner'][chosen]['auc']-lock['inner']['raw']['auc'] <= protocol['min_inner_gain']:
            chosen = 'raw'
        if lock['selected_variant'] != chosen or lock['selected_rounds'] != lock['inner'][chosen]['best_iteration']:
            raise ValueError('Stage19 decision differs from frozen inner rule.')
        legacy = read_json(reference/f'lock_{fold}.json')
        raw_info = lock['inner']['raw']
        if (legacy['cat_rounds'] != raw_info['best_iteration']
                or legacy['cat_evaluated_rounds'] != raw_info['evaluated_rounds']
                or abs(legacy['inner_auc']['1.0']-raw_info['auc']) > 1e-12):
            raise ValueError('Stage19 raw inner control differs from stage13.')
        with np.load(binary,allow_pickle=False) as a:
            raw, p = a['raw_pred'], a['selected_pred']
            valid_predictions(np.column_stack((raw,p)),len(valid),2)
            if (not np.array_equal(a['valid_indices'],valid) or not np.array_equal(raw,pred[valid,3])
                    or raw.dtype != np.float64 or p.dtype != np.float64
                    or (chosen == 'raw' and not np.array_equal(raw,p))):
                raise ValueError('Stage19 raw outer control/partition/dtype differs from stage13.')
            selected[valid] = p
        locks.append(lock)
    with np.load(record('predictions.npz'),allow_pickle=False) as a:
        if not (np.array_equal(a['ids'],rows['id']) and np.array_equal(a['y'],y)
                and np.array_equal(a['fold_id'],fold_id) and np.array_equal(a['raw_oof'],pred[:,3])
                and np.array_equal(a['selected_oof'],selected)):
            raise ValueError('Stage19 aggregate predictions differ from checked folds.')
    return selected, locks, manifest, provenance


def choose_weight(y, base, candidate, threshold):
    scores = {str(w):float(roc_auc_score(y,(1-w)*base+w*candidate)) for w in WEIGHTS}
    chosen = max(WEIGHTS,key=lambda w:scores[str(w)])
    if scores[str(chosen)]-scores['0.0'] <= threshold:
        chosen = 0.
    return chosen, scores


def run_cat_te_blend(data, reference, lgb_te, xgb_te, cat_te, output):
    started = time.perf_counter()
    reference,lgb_te,xgb_te,cat_te,output = map(lambda p:Path(p).resolve(),(reference,lgb_te,xgb_te,cat_te,output))
    for source in (reference,lgb_te,xgb_te,cat_te,Path(data).resolve()):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Blend output must be separate from source OOF and competition Input.')
    rows,y,fold_id,pred,_,producer,identity = load_checked_oof(data,reference)
    if producer['experiment'] != CAT_EXPERIMENT:
        raise ValueError('Complete stage13/07 CatBoost OOF required.')
    lgb,ll,lm,li = load_checked_te(lgb_te,reference,rows,y,fold_id,pred)
    xgb,_,xl,xm,xi = load_checked_xgb_te(xgb_te,reference,rows,y,fold_id,pred,identity)
    cat,cl,cm,ci = load_checked_cat_te(cat_te,reference,rows,y,fold_id,pred,identity)
    threshold = producer['protocol']['min_inner_gain']
    weights = []
    for fold in range(producer['config']['n_splits']):
        with (np.load(lgb_te/f'inner_{fold}.npz',allow_pickle=False) as a,
              np.load(xgb_te/f'inner_{fold}.npz',allow_pickle=False) as b,
              np.load(cat_te/f'inner_{fold}.npz',allow_pickle=False) as c):
            # Keep each producer's native prediction dtype to preserve AUC ties.
            l,x = a[ll[fold]['selected_variant']],b[xl[fold]['selected_variant']]
            raw,selected = c['raw'],c[cl[fold]['selected_variant']]
            iv = c['valid_indices']
            if not (np.array_equal(a['valid_indices'],iv) and np.array_equal(b['valid_indices'],iv)):
                raise ValueError('Component inner indices are not aligned.')
            wx,base_scores = choose_weight(y[iv],l,x,threshold)
            base = (1-wx)*l+wx*x
            wr,raw_scores = choose_weight(y[iv],base,raw,threshold)
            wc,cat_scores = choose_weight(y[iv],base,selected,threshold)
            weights.append(dict(fold=fold,lgb_variant=ll[fold]['selected_variant'],
                xgb_variant=xl[fold]['selected_variant'],cat_variant=cl[fold]['selected_variant'],
                xgb_weight=wx,raw_cat_weight=wr,selected_cat_weight=wc,xgb_dtype=str(x.dtype),
                base_inner_auc=base_scores,raw_cat_inner_auc=raw_scores,selected_cat_inner_auc=cat_scores))
    h = hashlib.sha256()
    for name in ('cat_te_blend','dual_distance_te_blend','distance_te_blend','diagnostics','oof_outputs',
                 'audit','data','split','artifacts'):
        h.update(f'{name}.py'.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    ensure_manifest(output,dict(experiment='cpu_te_ensemble_cat_addition_inner_blend_v1',
        source_sha256=h.hexdigest(),reference_manifest=producer,lgb_te_manifest=lm,xgb_te_manifest=xm,
        cat_te_manifest=cm,reference_artifact_sha256=identity,lgb_te_artifact_sha256=li,
        xgb_te_artifact_sha256=xi,cat_te_artifact_sha256=ci,weight_grid=list(WEIGHTS),min_inner_gain=threshold,
        versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),
        training_performed=False,sealed_evaluated=False,submission_written=False))
    write_json(output/'lock.json',dict(folds=weights,selection_scope='each outer training partition inner labels only',
        outer_labels_used=False,sealed_labels_used=False,leaderboard_used=False))
    predictions,folds = np.full((len(y),3),np.nan),[]
    for item in weights:
        fold,wx,wr,wc = (item[k] for k in ('fold','xgb_weight','raw_cat_weight','selected_cat_weight'))
        mask = fold_id == fold
        # XGB's scalar multiplication occurs in its original float32 dtype.
        base = (1-wx)*lgb[mask]+wx*xgb[mask].astype(item['xgb_dtype'])
        predictions[mask] = np.column_stack((base,(1-wr)*base+wr*pred[mask,3],(1-wc)*base+wc*cat[mask]))
        auc = [float(roc_auc_score(y[mask],p)) for p in predictions[mask].T]
        folds.append(dict(item,base_auc=auc[0],raw_cat_auc=auc[1],selected_cat_auc=auc[2],
                          delta_vs_base=auc[2]-auc[0],delta_vs_raw_cat=auc[2]-auc[1]))
    valid_predictions(predictions,len(y),3)
    auc = [float(roc_auc_score(y,p)) for p in predictions.T]
    summary = dict(status='complete',rows=len(y),folds=folds,base_nested_oof_auc=auc[0],
        raw_cat_nested_oof_auc=auc[1],selected_cat_nested_oof_auc=auc[2],pooled_delta=auc[2]-auc[0],
        delta_vs_raw_cat=auc[2]-auc[1],fold_wins=sum(f['delta_vs_base']>0 for f in folds),
        fold_wins_vs_raw_cat=sum(f['delta_vs_raw_cat']>0 for f in folds),seconds=time.perf_counter()-started,
        training_performed=False,weight_selection_scope='inner only',outer_winner_selected=False,
        sealed_evaluated=False,submission_written=False,row_level_output_written=False,note=NOTE)
    write_json(output/'summary.json',summary)
    print(f'Checked {len(y):,} aligned OOF rows; inner-only Cat addition delta={auc[2]-auc[0]:+.9f}. No training.',flush=True)
    return summary
