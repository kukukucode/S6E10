"""A frozen source probability challenger to the existing LGB63 reference."""
import gc
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from .artifacts import write_json
from .audit import fingerprint
from .capacity_comparison import capacity_parameters, fit_inner, fit_outer, source_fingerprint as prior_source
from .data import load_data
from .models import BaselineConfig
from .nested import SelectionProtocol, runtime_versions
from .original_audit import ORIGINAL_SHA256, find_original_data
from .original_model import (SOURCE_COLUMN, SOURCE_ROUNDS, VARIANTS, build_probability_pair,
                             fit_source_model, purge_source, source_parameters)
from .paired_lgb_models import FrozenLGBModelPair, run_model_pair

EXPERIMENT = 'cpu_original_model_probability_nested_v1'
NOTE = ('LightGBM component only; add one source-only model probability to the unchanged '
        '63-leaf distance TE/profile/frequency reference. Source preprocessing and labels '
        'use only retained original rows, after the same predictor-only all21/all20 overlap '
        'purge as stage35. Source LGB63 seed42 and500 rounds are fixed, without early '
        'stopping, validation scoring or source/competition tuning. The source model is '
        'fitted once per invocation, shared across folds; its category/model identity is '
        'locked. Competition labels never train it. Competition TE remains fit-local '
        'with five label-independent folds. Inner labels select the added view and rounds; '
        'outer labels score fixed fits only. No source labels joined, source rows appended, '
        'XGB/Cat fitting, blend tuning, submission or sealed scoring. Predictor-dependent '
        'purging does not prove source independence; historical development is exploratory. '
        'This does not evaluate stage31/34 or establish Public/Private gain. Pilot measures '
        'convergence/runtime, not elimination; do not refine the recipe from outer scores.')


def source_fingerprint():
    h = hashlib.sha256(prior_source().encode())
    for name in ('original_model', 'original_model_comparison', 'original_audit', 'original_distance'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def parameters(config, variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown frozen source-model view')
    return capacity_parameters(config, 'leaves63')


def inner_fit(xf, yf, xv, yv, config, variant):
    parameters(config, variant)
    return fit_inner(xf, yf, xv, yv, config, 'leaves63')


def outer_fit(xf, yf, config, rounds, variant):
    parameters(config, variant)
    return fit_outer(xf, yf, config, rounds, 'leaves63')


def check_resume(output, identity, provenance=None):
    path = output/'manifest.json'
    if not path.is_file():
        if output.exists() and any(output.iterdir()):
            raise ValueError('Output folder has files but no manifest')
        return
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if any(manifest.get(k) != v for k,v in identity.items()):
        raise ValueError('Run manifest mismatch; no source fitting started')
    if provenance is not None:
        previous = manifest.get('feature_definition', {}).get('source_provenance', {})
        if any(previous.get(k) != v for k,v in provenance.items()):
            raise ValueError('Source provenance mismatch; no source fitting started')


def run_original_model_comparison(data, original_path, output, config=None, protocol=None,
                                  folds=None, expected_hashes=None, expected_original=ORIGINAL_SHA256,
                                  progress=print):
    started = time.perf_counter()
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    selected = list(range(config.n_splits)) if folds is None else list(folds)
    if not selected or len(set(selected)) != len(selected) or any(type(f) is not int or not 0 <= f < config.n_splits for f in selected):
        raise ValueError('Select distinct valid folds')
    data, original_path, output = (Path(p).resolve() for p in (data, original_path, output))
    for source in (data, original_path):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Source-model output must be separate from inputs')
    original_path = find_original_data(override=original_path, expected_sha256=expected_original)
    train, test, sample, y, hashes = load_data(data)
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data hash differs; no source fitting started')
    identity = dict(experiment=EXPERIMENT, input_sha256=hashes, source_sha256=source_fingerprint(),
        config=config.to_dict(), versions=runtime_versions(), candidates=list(VARIANTS),
        protocol={k:v for k,v in protocol.to_dict().items() if k not in ('candidates','tie_break')},
        model_parameters={v:parameters(config,v) for v in VARIANTS})
    check_resume(output, identity)
    retained, labels, provenance = purge_source(pd.read_csv(original_path), train, test, progress=progress)
    if fingerprint(original_path) != expected_original:
        raise ValueError('Original data changed; no source fitting started')
    provenance.update(original_sha256=expected_original, input_sha256=hashes,
                      model_parameters=source_parameters(config.threads), fixed_rounds=SOURCE_ROUNDS,
                      early_stopping=False, validation_scoring=False)
    check_resume(output, identity, provenance)
    del train, test, sample, y
    gc.collect()
    source_started = time.perf_counter()
    if progress is not None:
        progress(f'Source-only CPU LGB: {len(retained):,} retained rows, fixed500 rounds.', flush=True)
    source = fit_source_model(retained, labels, config.threads, provenance)
    source_seconds = time.perf_counter()-source_started
    del retained, labels
    gc.collect()
    experiment = FrozenLGBModelPair(name=EXPERIMENT, variants=VARIANTS,
        build_features=lambda f,v,t,y,s: build_probability_pair(f,v,t,y,s,source),
        fit_inner=inner_fit, fit_outer=outer_fit, model_parameters=parameters,
        source_fingerprint=source_fingerprint, note=NOTE,
        feature_definition=dict(reference='63-leaf distance_profiles_frequency',
            columns_added=[SOURCE_COLUMN], source_provenance=source.provenance,
            source_labels_joined=False, original_rows_added=False,
            source_recipe_selection='fixed before fitting; no validation or tuning',
            competition_statistics='current fit only; five label-independent TE folds'))
    summary = run_model_pair(data, output, experiment, config, protocol, selected, hashes)
    report = output/'original_model_summary.json'
    write_json(report, source.provenance)
    summary.update(original_source=source.provenance, source_model_seconds=source_seconds,
        original_source_summary_sha256=fingerprint(report), total_invocation_seconds=time.perf_counter()-started)
    write_json(output/'summary.json', summary)
    return summary
