"""Nested LGB63 comparison of two prescribed compound distance target means."""
import hashlib
from pathlib import Path

from .capacity_comparison import (capacity_parameters, fit_inner, fit_outer,
                                  source_fingerprint as capacity_source)
from .compound_distance import COMPOUND_COLUMNS, KEY_FIELDS, VARIANTS, build_compound_pair
from .distance_te_features import SMOOTHING, TE_FOLDS
from .paired_lgb_models import FrozenLGBModelPair, run_model_pair

NOTE = ('LightGBM component only; same fixed63-leaf parameters and distance TE/profile/frequency reference. '
        'Add only Distance x Class and Distance x Type of Travel conditional target means. '
        'Child means shrink toward fit-local smoothed distance means, which shrink toward a fit-local global prior; '
        'both smoothing strengths are frozen at100. All target statistics and priors for training rows exclude '
        'their label-independent five-fold held partition; validation uses current fit labels only. '
        'Inner labels select representation and rounds; outer labels score fixed fits only. '
        'Pilot measures convergence/runtime, not elimination. No original data, XGB/Cat fitting, '
        'blend fitting, sealed scoring or submission CSV. This does not evaluate stage31 or34. '
        'Historical development and experiment choices remain exploratory, not independent evidence, '
        'zero selection bias or a Public/Private gain claim. Do not refine keys, smoothing or thresholds from outer scores.')


def source_fingerprint():
    h = hashlib.sha256(capacity_source().encode())
    for name in ('compound_distance', 'compound_comparison'):
        h.update(f'{name}.py'.encode())
        h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    return h.hexdigest()


def parameters(config, variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown frozen compound-distance view')
    return capacity_parameters(config, 'leaves63')


def inner_fit(xf, yf, xv, yv, config, variant):
    parameters(config, variant)
    return fit_inner(xf, yf, xv, yv, config, 'leaves63')


def outer_fit(xf, yf, config, rounds, variant):
    parameters(config, variant)
    return fit_outer(xf, yf, config, rounds, 'leaves63')


def run_compound_comparison(data, output, config=None, protocol=None, folds=None, expected_hashes=None):
    experiment = FrozenLGBModelPair(
        name='cpu_compound_distance_te_nested_v1', variants=VARIANTS,
        build_features=build_compound_pair, fit_inner=inner_fit, fit_outer=outer_fit,
        model_parameters=parameters, source_fingerprint=source_fingerprint, note=NOTE,
        feature_definition=dict(reference='63-leaf distance_profiles_frequency',
            columns_added=list(COMPOUND_COLUMNS), compound_keys=[['Flight Distance', field] for field in KEY_FIELDS],
            parent='fit-local exact-distance target mean', parent_smoothing=SMOOTHING,
            child_smoothing=SMOOTHING, unseen_child='distance parent', unseen_distance='fit global prior',
            te_folds=TE_FOLDS, te_splits='label-independent KFold; model seed plus outer fold',
            statistics='current learn labels only; full current fit for validation/test', external_data=False))
    return run_model_pair(data, output, experiment, config, protocol, folds, expected_hashes)
