"""Finite submission PoC from complete immutable58/59 predictions; no fitting."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import tabm_seed_finalize as producer
from .artifacts import write_json, write_npz

WEIGHTS = (.25, .75)
EXPERIMENT = 'saved_tabm_weight_submission_poc_v1'


def source_fingerprint():
    text = Path(__file__).read_text(encoding='utf-8').replace('\r\n', '\n')
    return hashlib.sha256((producer.source_fingerprint()+text).encode()).hexdigest()


def portable_selection(saved, recalculated):
    # The Linux/sklearn1.6 saved AUC differs by one ULP on Windows/sklearn1.7.
    # Keep delta, decision, threshold and dependency hashes exact. Do not mutate
    # the frozen producer or saved lock. This is a scoped offline reader only.
    if set(saved) != set(recalculated) or (
        {k:v for k,v in saved.items() if k != 'auc'} !=
        {k:v for k,v in recalculated.items() if k != 'auc'}
    ):
        raise ValueError('Non-AUC selection lock differs')
    if set(saved['auc']) != {'control', 'diversified'} or set(saved['auc']) != set(recalculated['auc']):
        raise ValueError('AUC fields differ')
    for key, value in saved['auc'].items():
        other = recalculated['auc'][key]
        if type(value) is not float or type(other) is not float or not 0 <= value <= 1 or not 0 <= other <= 1:
            raise ValueError('Invalid AUC scalar')
        producer.base.nn.equivalent(value, other)
    return dict(recalculated, auc=saved['auc'])


def checked_saved_gpu(data, cpu_run, gpu_run, hashes):
    original = producer.derive_selection
    comparisons = []

    def derive(folder, ref, cache):
        actual = original(folder, ref, cache)
        if actual is None:
            return None
        saved = producer.base.nn.read(folder/'selection.json')
        result = portable_selection(saved, actual)
        comparisons.append(dict(saved_auc=saved['auc'], recalculated_auc=actual['auc'],
            maximum_absolute_difference=max(abs(saved['auc'][k]-actual['auc'][k]) for k in saved['auc']),
            tolerance=1e-15, all_non_auc_fields_exact=True, saved_bytes_modified=False))
        return result

    # Standalone, synchronous, offline audit; no fitting or GPU allocation.
    with (patch.object(producer, 'derive_selection', side_effect=derive),
          patch.object(producer, 'create_tree', side_effect=AssertionError('PoC forbids fitting')),
          patch.object(producer, 'create_nn', side_effect=AssertionError('PoC forbids fitting')),
          patch.object(producer.base.nn, 'torch_preflight', side_effect=AssertionError('No GPU allocation')),
          patch.object(producer.base, 'compute_preflight', side_effect=AssertionError('No GPU allocation'))):
        saved = producer.checked_gpu(data, cpu_run, gpu_run, hashes)
    return saved, comparisons


def component_members(checked, gpu_run, stage):
    ref = checked['reference']
    cats, networks = [], []
    for i in range(ref['config'].n_splits):
        for family, seed, target in (
            ('cat', 42, cats), ('nn', producer.selected_seed(checked['selection'], i), networks),
        ):
            with np.load(Path(gpu_run)/producer.stem(stage, i, family, seed)/'predictions.npz', allow_pickle=False) as file:
                target.append(file['predictions'].copy())
    core = .75*ref['arrays'][stage+'_lgb_members']+.25*np.array(cats)
    return core, np.array(networks)


def run_poc(data, cpu_run, gpu_run, output, plan_path):
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    plan = producer.base.nn.read(plan_path)
    if plan['experiment'] != EXPERIMENT or plan['weights'] != list(WEIGHTS) or plan['source_sha256'] != source_fingerprint():
        raise ValueError('Frozen PoC plan/source differs')
    if plan['producer_source_sha256'] != producer.source_fingerprint():
        raise ValueError('Frozen producer source differs')
    for input_path in (data, cpu_run, gpu_run):
        input_path = Path(input_path).resolve()
        if output == input_path or output.is_relative_to(input_path) or input_path.is_relative_to(output):
            raise ValueError('PoC output must be separate from every input')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output folder; existing PoC bytes are immutable')
    checked, comparisons = checked_saved_gpu(data, cpu_run, gpu_run, plan['input_sha256'])
    ref = checked['reference']
    if (checked['artifact_sha256'] != plan['gpu_artifact_sha256'] or
        ref['artifact_sha256'] != plan['cpu_artifact_sha256']):
        raise ValueError('Complete producer artifact differs')
    if producer.base.fingerprint(Path(gpu_run)/'submission.csv') != plan['baseline_csv_sha256']:
        raise ValueError('Scored baseline CSV differs')
    core, network = component_members(checked, gpu_run, 'final')
    baseline = (.5*core+.5*network).mean(0)
    np.testing.assert_array_equal(baseline, checked['arrays']['predictions'])
    sample = ref['context']['sample']
    baseline_frame = sample.assign(**{producer.base.TARGET:baseline})
    if baseline_frame.to_csv(index=False, lineterminator='\n').encode() != (Path(gpu_run)/'submission.csv').read_bytes():
        raise ValueError('50% baseline CSV not exactly reproduced')
    cal_core, cal_network = component_members(checked, gpu_run, 'calibration')
    y = ref['context']['y'].iloc[ref['context']['arrays']['selection']]
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(experiment=EXPERIMENT, source_sha256=source_fingerprint(),
        plan_sha256=producer.base.fingerprint(plan_path), producer_source_sha256=producer.source_fingerprint(),
        gpu_artifact_sha256=checked['artifact_sha256'], cpu_artifact_sha256=ref['artifact_sha256'],
        input_sha256=plan['input_sha256'], weights=list(WEIGHTS), fitting_performed=False,
        gpu_allocated=False, selection_portability=comparisons, baseline_csv_exact=True)
    write_json(output/'manifest.json', manifest)
    candidates, predictions = [], {}
    for weight in WEIGHTS:
        mean = ((1-weight)*core+weight*network).mean(0)
        producer.base.nn.probability(mean, len(sample))
        filename = f'stage60_tabm{int(weight*100)}.csv'
        frame = sample.assign(**{producer.base.TARGET:mean})
        raw = frame.to_csv(index=False, lineterminator='\n').encode()
        (output/filename).write_bytes(raw)
        parsed = pd.read_csv(output/filename, float_precision='round_trip')
        np.testing.assert_array_equal(parsed.id, sample.id)
        np.testing.assert_array_equal(parsed[producer.base.TARGET], mean)
        if list(parsed) != ['id', producer.base.TARGET] or len(parsed) != 299844:
            raise ValueError('Competition CSV schema/row count differs')
        predictions[str(weight)] = mean
        candidates.append(dict(tabm_weight=weight, lgb_weight=.75*(1-weight), cat_weight=.25*(1-weight),
            filename=filename, csv_sha256=producer.base.fingerprint(output/filename), rows=len(sample),
            historical_calibration_auc=float(roc_auc_score(y, ((1-weight)*cal_core+weight*cal_network).mean(0))),
            probability_min=float(mean.min()), probability_max=float(mean.max()), public_lb=None))
    write_npz(output/'predictions.npz', test_ids=sample.id.to_numpy(), **predictions)
    result = dict(status='complete; two fixed CSVs audited; submission pending',
        manifest_sha256=producer.base.fingerprint(output/'manifest.json'), candidates=candidates,
        predictions_sha256=producer.base.fingerprint(output/'predictions.npz'),
        sealed_evaluated=False, fitting_performed=False, gpu_allocated=False,
        note='Exploratory submission PoC authorized by the user. Historical calibration is descriptive; '
             'both fixed candidates are submitted without local-score elimination. No independent '
             'nested/Private gain claim, Public-driven ratio refinement or additional fitting.')
    write_json(output/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'cpu-run', 'gpu-run', 'output', 'plan'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    print(run_poc(args.data, args.cpu_run, args.gpu_run, args.output, args.plan))
