"""Five predeclared, GPU-free submissions from the same complete58/59 fits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata

from . import tabm_blend_poc as prior
from .artifacts import write_json, write_npz

EXPERIMENT = 'saved_tabm_more_submission_poc_v1'
RECIPES = (
    ('prob0625', 'probability', .625),
    ('prob0875', 'probability', .875),
    ('tabm100', 'probability', 1.),
    ('rank075', 'query_midrank', .75),
    ('logit075', 'logit', .75),
)
EPSILON = 1e-6


def source_fingerprint():
    text = Path(__file__).read_text(encoding='utf-8')
    return hashlib.sha256((prior.source_fingerprint()+text).encode()).hexdigest()


def mix_members(core, networks, recipe):
    if recipe not in RECIPES:
        raise ValueError('Recipe was not predeclared')
    core, networks = np.asarray(core), np.asarray(networks)
    if core.ndim != 2 or core.shape != networks.shape or not all(core.shape):
        raise ValueError('Expected matching nonempty member-by-query arrays')
    if not (np.isfinite(core).all() and np.isfinite(networks).all() and
            (core >= 0).all() and (core <= 1).all() and
            (networks >= 0).all() and (networks <= 1).all()):
        raise ValueError('Invalid component probabilities')
    _, method, weight = recipe
    if method == 'query_midrank':
        # Each member/family is ranked over this query population, without labels.
        # Average ties, (rank-.5)/N; test-batch dependent, not probability calibration.
        core = (rankdata(core, axis=1, method='average')-.5)/core.shape[1]
        networks = (rankdata(networks, axis=1, method='average')-.5)/networks.shape[1]
    if method == 'logit':
        members = expit((1-weight)*logit(np.clip(core, EPSILON, 1-EPSILON))+
                        weight*logit(np.clip(networks, EPSILON, 1-EPSILON)))
    else:
        members = (1-weight)*core+weight*networks
    return members.mean(0)


def run_poc(data, cpu_run, gpu_run, output, plan_path):
    producer = prior.producer
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    plan = producer.base.nn.read(plan_path)
    if (plan['experiment'] != EXPERIMENT or plan['recipes'] != [list(r) for r in RECIPES]
            or plan['source_sha256'] != source_fingerprint() or plan['logit_epsilon'] != EPSILON):
        raise ValueError('Frozen plan/source/formulas differ')
    for value in (data, cpu_run, gpu_run):
        value = Path(value).resolve()
        if value == output or output.is_relative_to(value) or value.is_relative_to(output):
            raise ValueError('Output must be separate from inputs')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Existing output is immutable; use an empty folder')
    checked, comparisons = prior.checked_saved_gpu(data, cpu_run, gpu_run, plan['input_sha256'])
    ref = checked['reference']
    if (checked['artifact_sha256'] != plan['gpu_artifact_sha256'] or
            ref['artifact_sha256'] != plan['cpu_artifact_sha256']):
        raise ValueError('Complete producer artifact differs')
    core, networks = prior.component_members(checked, gpu_run, 'final')
    np.testing.assert_array_equal((.5*core+.5*networks).mean(0), checked['arrays']['predictions'])
    sample = ref['context']['sample']
    baseline = sample.assign(**{producer.base.TARGET:checked['arrays']['predictions']})
    if baseline.to_csv(index=False, lineterminator='\n').encode() != (Path(gpu_run)/'submission.csv').read_bytes():
        raise ValueError('Exact scored50% baseline failed')
    current = sample.assign(**{producer.base.TARGET:(.25*core+.75*networks).mean(0)})
    current_bytes = current.to_csv(index=False, lineterminator='\n').encode()
    if hashlib.sha256(current_bytes).hexdigest() != plan['current_best_csv_sha256']:
        raise ValueError('Exact scored75% current best failed')
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(experiment=EXPERIMENT, source_sha256=source_fingerprint(),
        plan_sha256=producer.base.fingerprint(plan_path), producer_source_sha256=producer.source_fingerprint(),
        gpu_artifact_sha256=checked['artifact_sha256'], cpu_artifact_sha256=ref['artifact_sha256'],
        input_sha256=plan['input_sha256'], recipes=plan['recipes'], logit_epsilon=EPSILON,
        baseline50_csv_exact=True, current75_csv_exact=True, selection_portability=comparisons,
        fitting_performed=False, gpu_allocated=False, sealed_evaluated=False)
    write_json(output/'manifest.json', manifest)
    arrays, candidates, hashes = {}, [], set()
    for recipe in RECIPES:
        name, method, weight = recipe
        values = mix_members(core, networks, recipe)
        producer.base.nn.probability(values, len(sample))
        filename = f'stage61_{name}.csv'
        frame = sample.assign(**{producer.base.TARGET:values})
        (output/filename).write_bytes(frame.to_csv(index=False, lineterminator='\n').encode())
        parsed = pd.read_csv(output/filename, float_precision='round_trip')
        if list(parsed) != ['id', producer.base.TARGET] or len(parsed) != 299844:
            raise ValueError('Competition schema/count mismatch')
        np.testing.assert_array_equal(parsed.id, sample.id)
        np.testing.assert_array_equal(parsed[producer.base.TARGET], values)
        digest = producer.base.fingerprint(output/filename)
        if digest in hashes or digest in plan['already_scored_csv_sha256']:
            raise ValueError('Duplicate submission bytes')
        hashes.add(digest)
        arrays[name] = values
        candidates.append(dict(name=name, method=method, tabm_weight=weight,
            filename=filename, csv_sha256=digest, rows=len(sample),
            probability_min=float(values.min()), probability_max=float(values.max()), public_lb=None))
    write_npz(output/'predictions.npz', test_ids=sample.id.to_numpy(), **arrays)
    result = dict(status='complete; five fixed CSVs audited; submissions pending',
        manifest_sha256=producer.base.fingerprint(output/'manifest.json'), candidates=candidates,
        predictions_sha256=producer.base.fingerprint(output/'predictions.npz'),
        new_fits=0, gpu_allocated=False, sealed_evaluated=False,
        note='A new finite Public-guided exploratory batch after Stage60. Submit all five without within-batch '
             'adaptation. Rank is query-population and member-wise; logit uses fixed1e-6 clipping before '
             'member averaging. No held AUC search, new model fits or independent/Private gain claim.')
    write_json(output/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'cpu-run', 'gpu-run', 'output', 'plan'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    print(run_poc(args.data, args.cpu_run, args.gpu_run, args.output, args.plan))
