"""Nested comparison of two fixed63-leaf views, not source-label copying."""
import gc
import hashlib
import time
from pathlib import Path

import pandas as pd

from .artifacts import write_json
from .audit import fingerprint
from .capacity_comparison import (capacity_parameters, fit_inner, fit_outer,
                                  source_fingerprint as capacity_source)
from .data import load_data
from .original_audit import ORIGINAL_SHA256, find_original_data
from .original_distance import (PURGE_RULE, SMOOTHING, SOURCE_COLUMNS, VARIANTS,
                                build_original_pair, purged_distance_statistics)
from .paired_lgb_models import FrozenLGBModelPair, run_model_pair

NOTE = ('LightGBM component only; both candidates use the same fixed63-leaf parameters. '
        'Add only source-only smoothed exact-distance mean and log1p source count after '
        'globally excluding exact/all-field-one-difference original overlaps with all '
        'competition predictors. Sealed/test predictors enter exclusion only; their '
        'labels never enter source statistics, fit-local features or selection. This '
        'conservative predictor-dependent purge is not proof of independence. Source '
        'labels are never joined onto competition rows. Source smoothing100, exclusion '
        'rule and two columns are frozen. Competition TE/profile/count features remain '
        'fit-local, TE uses five label-independent folds. Inner labels select view and '
        'rounds; outer labels score fixed fits only. Pilot measures convergence/time, '
        'not elimination. No XGB/Cat fitting, weight search, submission or sealed '
        'scoring. This does not evaluate stage31 or34; historical development remains '
        'exploratory, not independent evidence, zero selection bias or a Public/Private '
        'gain claim. Do not refine smoothing, exclusion or columns from outer scores.')


def source_fingerprint():
    h = hashlib.sha256(capacity_source().encode())
    for name in ('original_distance', 'original_comparison', 'original_audit'):
        h.update(f'{name}.py'.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def parameters(config, variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown frozen original-distance view')
    return capacity_parameters(config, 'leaves63')


def inner_fit(xf, yf, xv, yv, config, variant):
    parameters(config, variant)
    return fit_inner(xf, yf, xv, yv, config, 'leaves63')


def outer_fit(xf, yf, config, rounds, variant):
    parameters(config, variant)
    return fit_outer(xf, yf, config, rounds, 'leaves63')


def run_original_comparison(data, original_path, output, config=None, protocol=None, folds=None,
                            expected_hashes=None, expected_original=ORIGINAL_SHA256, progress=print):
    started = time.perf_counter()
    data, original_path, output = (Path(p).resolve() for p in (data, original_path, output))
    for source in (data, original_path):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Original comparison output must be separate from inputs')
    original_path = find_original_data(override=original_path, expected_sha256=expected_original)
    train, test, sample, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data hash differs; no source screening or fitting started')
    original = pd.read_csv(original_path)
    statistics = purged_distance_statistics(original, train, test, progress=progress)
    original_hash = fingerprint(original_path)
    if original_hash != expected_original:
        raise ValueError('Original data changed during source preparation; no fitting started')
    provenance = dict(statistics.provenance, original_sha256=original_hash, input_sha256=hashes)
    del train, test, sample, y, original
    gc.collect()
    if progress is not None:
        progress(f'Source retained {provenance["retained_original_rows"]:,}/{provenance["original_rows"]:,} rows; '
                 f'prior={statistics.prior:.6f}. No competition labels used in source prior.', flush=True)
    experiment = FrozenLGBModelPair(
        name='cpu_original_distance_prior_nested_v1', variants=VARIANTS,
        build_features=lambda f,v,t,y,s: build_original_pair(f,v,t,y,s,statistics),
        fit_inner=inner_fit, fit_outer=outer_fit, model_parameters=parameters,
        source_fingerprint=source_fingerprint, note=NOTE,
        feature_definition=dict(reference='63-leaf distance_profiles_frequency', columns_added=list(SOURCE_COLUMNS),
            added_values=['source-only smoothed distance target mean', 'log1p retained-source distance count'],
            source_smoothing=SMOOTHING, unseen_source_mean='retained-source prior', unseen_source_count=0,
            source_provenance=provenance, source_removal_rule=PURGE_RULE,
            source_labels_joined=False, competition_statistics='current fit only; five label-independent TE folds'))
    summary = run_model_pair(data, output, experiment, config, protocol, folds, hashes)
    source_report = output/'original_source_summary.json'
    write_json(source_report, provenance)
    summary.update(original_source_summary_sha256=fingerprint(source_report), original_source=provenance,
                   total_invocation_seconds=time.perf_counter()-started)
    write_json(output/'summary.json', summary)
    return summary
