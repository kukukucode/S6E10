"""One equal rank blend of hash-pinned, already scored submission files."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def source_fingerprint():
    return hashlib.sha256(Path(__file__).read_text(encoding='utf-8').encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_scores(path, expected_sha, ids):
    if sha(path) != expected_sha:
        raise ValueError('Scored CSV hash differs')
    frame = pd.read_csv(path, float_precision='round_trip')
    if (list(frame) != ['id', 'satisfaction'] or not frame.id.is_unique
            or frame.id.isna().any() or not np.array_equal(frame.id, ids)):
        raise ValueError('Submission schema or ordered IDs differ')
    values = frame.satisfaction.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Invalid submission scores')
    return values


def equal_rank_mean(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or min(scores.shape) < 1 or not np.isfinite(scores).all():
        raise ValueError('Finite member-by-row matrix required')
    ranks = (rankdata(scores, method='average', axis=1) - .5) / scores.shape[1]
    return ranks.mean(axis=0, dtype=np.float64)


def run(plan_path, inputs, sample_path, output):
    plan_path, output = Path(plan_path), Path(output)
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    names = [c['name'] for c in plan['components']]
    if (plan['source_sha256'] != source_fingerprint() or len(names) != 5
            or len(set(names)) != 5 or set(inputs) != set(names)
            or plan['method'] != 'equal_mean_of_full_query_midrank'
            or plan['weights'] != [.2] * 5 or plan['maximum_submissions'] != 1):
        raise ValueError('Frozen recipe/source differs')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new empty output folder')
    if any(Path(p).resolve().is_relative_to(output.resolve()) for p in [*inputs.values(), sample_path, plan_path]):
        raise ValueError('Output overlaps an input')
    if sha(sample_path) != plan['sample_sha256']:
        raise ValueError('Sample hash differs')
    sample = pd.read_csv(sample_path, float_precision='round_trip')
    if list(sample) != ['id', 'satisfaction'] or not sample.id.is_unique or sample.id.isna().any():
        raise ValueError('Invalid sample schema/IDs')
    if len(sample) != plan['rows']:
        raise ValueError('Unexpected row count')
    values = np.array([checked_scores(inputs[c['name']], c['csv_sha256'], sample.id)
                       for c in plan['components']])
    prediction = equal_rank_mean(values)
    raw = sample.assign(satisfaction=prediction).to_csv(index=False, lineterminator='\n').encode()
    parsed = pd.read_csv(io.BytesIO(raw), float_precision='round_trip')
    np.testing.assert_array_equal(parsed.id, sample.id)
    np.testing.assert_array_equal(parsed.satisfaction, prediction)
    output.mkdir(parents=True, exist_ok=True)
    csv = output/'stage68_top5_rank_blend.csv'; csv.write_bytes(raw)
    archive = output/'stage68_top5_rank_blend.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(csv.name, raw)
    result = dict(stage=68, plan_sha256=sha(plan_path), source_sha256=source_fingerprint(),
                  rows=len(sample), components=plan['components'], method=plan['method'],
                  weights=plan['weights'], csv_sha256=sha(csv), zip_sha256=sha(archive),
                  new_fits=0, gpu_allocated=False, sealed_evaluated=False,
                  public_selected_components=True, final_pair_changed=False)
    (output/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('plan', 'inputs', 'sample', 'output'):
        p.add_argument('--' + name, required=True)
    args = p.parse_args()
    print(json.dumps(run(args.plan, json.loads(Path(args.inputs).read_text(encoding='utf-8')),
                         args.sample, args.output), indent=2))
