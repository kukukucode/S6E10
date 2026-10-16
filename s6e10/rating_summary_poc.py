"""Seven fixed CPU rating-summary recipes; reuse audited Cat/TabM predictions."""
import argparse
import gc
import hashlib
import io
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import tabm_blend_poc as saved
from .artifacts import ensure_manifest, write_json, write_npz
from .audit import RATINGS, fingerprint
from .nested import runtime_versions

EXPERIMENT = 'rating_summary_submission_poc_v1'
CELLS = ('baseline', 'a_include0', 'a_exclude0', 'b_include0', 'b_exclude0',
         'ab_include0', 'ab_exclude0')
ROUNDS = {'42': 354, '2026': 349, '3407': 322}
SEEDS = (42, 2026, 3407)
GROUPS = ('Class', 'Customer Type', 'Type of Travel')
NOTE = ('Fixed-lock exploratory ablation and seven prospectively declared submissions. '
        'Historical H is descriptive, never a candidate selector. Fresh same-runtime '
        'LGB baseline and six feature cells; immutable59 Cat/NN bytes fixed. '
        'All seven final fits are authorized in advance, including sealed fitting only. '
        'No sealed scoring, H early stopping, new weight search or final-slot replacement.')


def source_fingerprint():
    source = Path(__file__).read_text(encoding='utf-8').replace('\r\n', '\n')
    return hashlib.sha256((saved.source_fingerprint()+source).encode()).hexdigest()


def rating_summaries(frame):
    """Row-only float64 statistics -> float32; counts always use raw ratings."""
    raw = frame[list(RATINGS)].to_numpy(dtype=np.float64, na_value=np.nan)
    observed = ~np.isnan(raw)
    if (np.isinf(raw).any() or ((raw[observed] < 0) | (raw[observed] > 5)
                              | (raw[observed] != np.floor(raw[observed]))).any()):
        raise ValueError('Ratings must be missing or integer0..5')
    counts = (np.sum((raw >= 1) & (raw <= 2), axis=1),
              np.sum(raw >= 4, axis=1), np.sum(raw == 0, axis=1))
    result = {}
    for mode in ('include0', 'exclude0'):
        values = pd.DataFrame(np.where(observed & ((raw > 0) if mode == 'exclude0' else True), raw, np.nan),
                              index=frame.index)
        a = pd.DataFrame({'rs_mean': values.mean(axis=1), 'rs_min': values.min(axis=1),
                          'rs_max': values.max(axis=1)}, index=frame.index).astype('float32')
        b = pd.DataFrame({'rs_std': values.std(axis=1, ddof=0), 'rs_low': counts[0],
                          'rs_high': counts[1], 'rs_zero': counts[2]}, index=frame.index).astype('float32')
        result['a_'+mode] = a
        result['b_'+mode] = b
        result['ab_'+mode] = pd.concat([a, b], axis=1)
    return result


def probability(values, rows):
    a = np.asarray(values)
    if a.shape != (rows,) or not np.isfinite(a).all() or ((a < 0) | (a > 1)).any():
        raise ValueError('Invalid aligned probability vector')
    return a


def mix(lgb_members, cat_members, nn_members, weight=.5):
    arrays = [np.asarray(a, dtype=np.float64) for a in (lgb_members, cat_members, nn_members)]
    if (weight not in (.5, .75) or any(a.ndim != 2 for a in arrays)
            or len({a.shape for a in arrays}) != 1 or arrays[0].shape[0] != 5):
        raise ValueError('Five aligned members and a declared mixture required')
    for a in arrays:
        probability(a.reshape(-1), a.size)
    core = .75*arrays[0]+.25*arrays[1]
    return ((1-weight)*core+weight*arrays[2]).mean(axis=0)


def csv_bytes(sample, predictions):
    p = probability(predictions, len(sample))
    if list(sample) != ['id', 'satisfaction'] or sample.id.isna().any() or sample.id.duplicated().any():
        raise ValueError('Sample schema or ID identity differs')
    raw = sample.assign(satisfaction=p).to_csv(index=False, lineterminator='\n').encode()
    parsed = pd.read_csv(io.BytesIO(raw), float_precision='round_trip')
    np.testing.assert_array_equal(parsed.id, sample.id)
    np.testing.assert_array_equal(parsed.satisfaction, p)
    return raw


def array_hash(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256((array.dtype.str+str(array.shape)).encode()+array.tobytes()).hexdigest()


def task_identity(manifest_sha, ctx, config, stage, member, seed, cell):
    fit, held = ctx['splits'][stage][member]
    if stage == 'calibration' and any(np.intersect1d(fit, ctx['arrays'][k]).size for k in ('selection', 'sealed')):
        raise ValueError('Calibration fit includes H or sealed rows')
    if not np.isin(ctx['labels'].iloc[fit], [0, 1]).all():
        raise ValueError('Invalid fitting labels')
    return dict(manifest_sha256=manifest_sha, stage=stage, member=member, seed=seed,
        feature_seed=seed+member, cell=cell, rounds=ROUNDS[str(seed)],
        parameters=dict(saved.producer.base.regularization_parameters(replace(config, seed=seed), 'control'),
                        n_estimators=ROUNDS[str(seed)]),
        row_sha256={k:array_hash(a) for k,a in {
            'fit':fit, 'held':held, 'fit_ids':ctx['frames'].id.iloc[fit].to_numpy(),
            'held_ids':ctx['frames'].id.iloc[held].to_numpy(), 'fit_y':ctx['labels'].iloc[fit].to_numpy()}.items()})


def cache_path(output, stage, member, seed, cell):
    return output/f'{stage}_{member}_{seed}_{cell}'


def checked_fit(folder, identity, rows):
    if not folder.exists():
        return None
    required = {'identity.json', 'summary.json', 'model.txt', 'predictions.npz'}
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != required or any(
            not p.is_file() or p.is_symlink() for p in folder.iterdir()):
        raise ValueError('Incomplete/corrupt fit; no implicit refit')
    if saved.producer.base.nn.read(folder/'identity.json') != identity:
        raise ValueError('Fit identity differs')
    meta = saved.producer.base.nn.read(folder/'summary.json')
    if set(meta) != {'identity', 'artifact_sha256', 'feature_names', 'seconds'} or meta['identity'] != identity:
        raise ValueError('Fit metadata differs')
    if set(meta['artifact_sha256']) != required-{'summary.json'} or any(
            fingerprint(folder/k) != v for k,v in meta['artifact_sha256'].items()):
        raise ValueError('Fit bytes differ')
    if type(meta['seconds']) not in (float, int) or not np.isfinite(meta['seconds']) or meta['seconds'] < 0:
        raise ValueError('Invalid fit timing')
    model = lgb.Booster(model_file=str(folder/'model.txt'))
    if model.num_trees() != identity['rounds'] or model.feature_name() != meta['feature_names']:
        raise ValueError('Model tree count/feature names differ')
    with np.load(folder/'predictions.npz', allow_pickle=False) as arrays:
        if set(arrays.files) != {'predictions'}:
            raise ValueError('Unexpected fit arrays')
        p = probability(arrays['predictions'].copy(), rows)
    return p, meta


def append_summary(common, summary, rows):
    extra = summary.iloc[rows].copy()
    extra.index = common.index
    if not common.columns.is_unique or set(common.columns) & set(extra.columns):
        raise ValueError('Summary column collision')
    return pd.concat([common, extra], axis=1)


def create_fit(folder, identity, xf, xh, labels):
    folder.mkdir()
    write_json(folder/'identity.json', identity)
    tick = time.perf_counter()
    model = lgb.LGBMClassifier(**identity['parameters'])
    model.fit(xf, labels)
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('Unexpected class polarity')
    p = probability(model.predict_proba(xh)[:, 1].astype(np.float64), len(xh))
    model.booster_.save_model(str(folder/'model.txt'), num_iteration=identity['rounds'])
    write_npz(folder/'predictions.npz', predictions=p)
    meta = dict(identity=identity, feature_names=list(xf), seconds=time.perf_counter()-tick,
                artifact_sha256={k:fingerprint(folder/k) for k in ('identity.json', 'model.txt', 'predictions.npz')})
    write_json(folder/'summary.json', meta)
    del model
    return checked_fit(folder, identity, len(xh))


def common_components(checked, gpu_run, stage):
    cats, networks = [], []
    for member in range(5):
        for family, seed, target in [('cat', 42, cats), ('nn', saved.producer.selected_seed(checked['selection'], member), networks)]:
            with np.load(Path(gpu_run)/saved.producer.stem(stage, member, family, seed)/'predictions.npz', allow_pickle=False) as a:
                target.append(a['predictions'].copy())
    return np.array(cats, dtype=np.float64), np.array(networks, dtype=np.float64)


def validate_plan(plan):
    if (plan['experiment'] != EXPERIMENT or plan['cells'] != list(CELLS) or plan['rounds'] != ROUNDS
            or plan['source_sha256'] != source_fingerprint()
            or plan['producer_source_sha256'] != saved.producer.source_fingerprint()
            or plan['nn_weight'] != .5 or plan['n_members'] != 5 or plan['new_lgb_fits'] != 210
            or plan['diagnostic_weights'] != [.5, .75] or plan['groups'] != list(GROUPS)
            or plan['execution_versions'] != runtime_versions()):
        raise ValueError('Frozen plan/source differs')


def metrics(y, predictions, groups):
    def score(mask):
        target = y[mask]
        values = {cell:float(roc_auc_score(target, p[mask])) if len(np.unique(target)) == 2 else None
                  for cell,p in predictions.items()}
        return dict(n=int(mask.sum()), positives=int(target.sum()), negatives=int(len(target)-target.sum()),
            auc=values, delta_vs_baseline={c:None if values[c] is None else values[c]-values['baseline'] for c in CELLS[1:]})
    result = dict(overall=score(np.ones(len(y), dtype=bool)), groups={})
    for name in GROUPS:
        column = groups[name].reset_index(drop=True)
        entries = []
        for value in sorted(column.dropna().unique().tolist()):
            entries.append(dict(value=str(value), **score(column.eq(value).to_numpy())))
        entries.append(dict(value=None, **score(column.isna().to_numpy())))
        result['groups'][name] = entries
    return result


def run(data, cpu_run, gpu_run, output, plan_path):
    tick = time.perf_counter()
    output, plan_path = Path(output).resolve(), Path(plan_path).resolve()
    plan = saved.producer.base.nn.read(plan_path)
    validate_plan(plan)
    for original in (data, cpu_run, gpu_run):
        original = Path(original).resolve()
        if output == original or output.is_relative_to(original) or original.is_relative_to(output):
            raise ValueError('Output must be separate from every input')
    print('Auditing complete immutable58/59 producer; no fitting/GPU during this audit.', flush=True)
    checked, portability = saved.checked_saved_gpu(data, cpu_run, gpu_run, plan['input_sha256'])
    ref = checked['reference'];ctx = ref['context'];config = ref['config']
    if (ref['artifact_sha256'] != plan['cpu_artifact_sha256'] or checked['artifact_sha256'] != plan['gpu_artifact_sha256']
            or fingerprint(Path(gpu_run)/'submission.csv') != plan['baseline_csv_sha256']):
        raise ValueError('Frozen input artifacts differ')
    lock = saved.producer.base.nn.read(Path(cpu_run)/'fit_lock.json')
    if any(lock[str(s)] != ROUNDS[str(s)] for s in SEEDS) or config.n_splits != 5 or config.threads != 4:
        raise ValueError('Round lock/member count/threads differ')
    cats, networks = {}, {}
    for phase in ('calibration', 'final'):
        cats[phase], networks[phase] = common_components(checked, gpu_run, phase)
    old = mix(ref['arrays']['final_lgb_members'], cats['final'], networks['final'])
    if csv_bytes(ctx['sample'], old) != (Path(gpu_run)/'submission.csv').read_bytes():
        raise ValueError('Scored59 CSV not exactly reproduced')
    summaries = rating_summaries(ctx['frames'])  # Validate all rating values before any new fit.
    current_manifest = dict(experiment=EXPERIMENT, source_sha256=source_fingerprint(),
        plan_sha256=fingerprint(plan_path), cpu_artifact_sha256=ref['artifact_sha256'],
        gpu_artifact_sha256=checked['artifact_sha256'], versions=runtime_versions(),
        cells=list(CELLS), rounds=ROUNDS, configuration=config.to_dict(),
        split_sha256=ref['manifest']['split_sha256'], note=NOTE, selection_portability=portability)
    ensure_manifest(output, current_manifest)
    manifest_sha = fingerprint(output/'manifest.json')
    allowed = {'manifest.json', 'progress.json', 'summary.json'} | {
        cache_path(output, phase, member, seed, cell).name
        for phase in ('calibration', 'final') for member in range(5) for seed in SEEDS for cell in CELLS
    } | {f'stage62_{cell}.{extension}' for cell in CELLS for extension in ('csv', 'zip')}
    if {p.name for p in output.iterdir()} - allowed:
        raise ValueError('Unexpected run artifacts; no implicit repair')
    cache = {}
    # Inspect ALL later caches before creating any missing fit.
    for phase in ('calibration', 'final'):
        for member in range(5):
            for seed in SEEDS:
                rows = len(ctx['splits'][phase][member][1])
                for cell in CELLS:
                    key = phase, member, seed, cell
                    ident = task_identity(manifest_sha, ctx, config, *key)
                    cache[key] = checked_fit(cache_path(output, *key), ident, rows)
    for phase in ('calibration', 'final'):
        for member in range(5):
            fit, held = ctx['splits'][phase][member]
            for seed in SEEDS:
                if all(cache[phase, member, seed, c] is not None for c in CELLS):
                    continue
                common_fit, common_held = saved.producer.base.tree_features(ctx, 'lgb', f'control_seed{seed}', fit, held, seed+member)
                for cell in CELLS:
                    key = phase, member, seed, cell
                    if cache[key] is not None:
                        continue
                    xf, xh = ((common_fit, common_held) if cell == 'baseline' else
                              (append_summary(common_fit, summaries[cell], fit), append_summary(common_held, summaries[cell], held)))
                    ident = task_identity(manifest_sha, ctx, config, *key)
                    cache[key] = create_fit(cache_path(output, *key), ident, xf, xh, ctx['labels'].iloc[fit])
                    complete = sum(v is not None for v in cache.values())
                    write_json(output/'progress.json', dict(completed_fits=complete, total_fits=210,
                        last_fit=list(key), last_fit_seconds=cache[key][1]['seconds'], elapsed_seconds=time.perf_counter()-tick))
                    print(f'{complete}/210 {phase} member{member} seed{seed} {cell}: {cache[key][1]["seconds"]:.1f}s', flush=True)
                    del xf, xh
                    gc.collect()
                del common_fit, common_held
                gc.collect()
    if (saved.producer.digest(cpu_run) != plan['cpu_artifact_sha256']
            or saved.producer.digest(gpu_run) != plan['gpu_artifact_sha256']
            or source_fingerprint() != plan['source_sha256']):
        raise ValueError('Immutable dependencies changed during fitting')
    members = {phase:{cell:np.array([np.column_stack([cache[phase, i, s, cell][0] for s in SEEDS]).mean(1)
                                       for i in range(5)]) for cell in CELLS} for phase in ('calibration', 'final')}
    selection = ctx['arrays']['selection']
    y = ctx['y'].iloc[selection].to_numpy()
    group_frame = ctx['frames'].iloc[selection]
    diagnostics = {'lgb':metrics(y, {c:members['calibration'][c].mean(0) for c in CELLS}, group_frame)}
    for weight in (.5, .75):
        diagnostics[f'blend{int(weight*100)}'] = metrics(y,
            {c:mix(members['calibration'][c], cats['calibration'], networks['calibration'], weight) for c in CELLS}, group_frame)
    candidates = []
    for cell in CELLS:
        pred = mix(members['final'][cell], cats['final'], networks['final'])
        raw = csv_bytes(ctx['sample'], pred)
        filename = f'stage62_{cell}.csv'
        path = output/filename
        if path.exists() and path.read_bytes() != raw:
            raise ValueError('Published CSV differs; no overwrite')
        if not path.exists():
            path.write_bytes(raw)
        zipped = output/f'stage62_{cell}.zip'
        if not zipped.exists():
            with zipfile.ZipFile(zipped, 'w', compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr(filename, raw)
        with zipfile.ZipFile(zipped) as z:
            if z.namelist() != [filename] or z.read(filename) != raw:
                raise ValueError('Submission archive differs')
        candidates.append(dict(cell=cell, filename=filename, csv_sha256=fingerprint(path),
            zip_filename=zipped.name, zip_sha256=fingerprint(zipped), rows=len(pred), public_lb=None))
    result = dict(status='complete; seven fixed CSVs audited; submission pending',
        manifest_sha256=manifest_sha, source_sha256=source_fingerprint(), candidates=candidates,
        historical_h_diagnostics=diagnostics, new_lgb_fits=210, gpu_allocated=False,
        sum_fit_seconds=sum(v[1]['seconds'] for v in cache.values()),
        invocation_seconds=time.perf_counter()-tick, sealed_evaluated=False, final_slots_changed=False, note=NOTE)
    if (output/'summary.json').exists():
        previous = saved.producer.base.nn.read(output/'summary.json')
        if {k:v for k,v in previous.items() if k != 'invocation_seconds'} != {k:v for k,v in result.items() if k != 'invocation_seconds'}:
            raise ValueError('Summary differs')
        return previous
    write_json(output/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'cpu-run', 'gpu-run', 'output', 'plan'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.cpu_run, args.gpu_run, args.output, args.plan)
