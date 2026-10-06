"""Compare exactly 31 and 63 leaves on the same distance-frequency features."""
import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .distance_frequency import FREQUENCY_COLUMN, build_frequency_pair
from .distance_profiles import PROFILE_NAMES
from .distance_te_features import SMOOTHING, TE_FOLDS
from .frequency_comparison import source_fingerprint as prior_source
from .models import fit_baseline, model_parameters
from .nested import fit_fixed
from .paired_lgb_models import FrozenLGBModelPair, run_model_pair

VARIANTS = ('leaves31', 'leaves63')
LEAVES = dict(zip(VARIANTS, (31, 63)))
NOTE = ('LightGBM component comparison on frozen distance TE/profile/frequency features. '
        'Only num_leaves differs (31 versus 63); all other model parameters, splits, '
        'smoothing100 and the minimum inner gain are unchanged. Current-fit predictors '
        'supply profiles/counts; TE uses fit-local priors and five label-independent '
        'cross-fitting folds. Inner labels select capacity and rounds; outer labels '
        'score fixed fits only. Pilot measures convergence/runtime, not elimination. '
        'No XGB/Cat fitting, blend fitting, sealed scoring, submission CSV or '
        'outer/leaderboard refinement. This does not evaluate the stage28 submission '
        'ensemble. Historical development remains exploratory, not fresh independent '
        'evidence, zero experiment selection bias or a Public/Private gain claim.')


def capacity_parameters(config, variant):
    if variant not in LEAVES:
        raise ValueError('Unknown frozen LightGBM capacity')
    parameters = model_parameters(config)
    parameters['num_leaves'] = LEAVES[variant]
    return parameters


def fit_inner(xfit, yfit, xvalid, yvalid, config, variant):
    parameters = capacity_parameters(config, variant)
    if variant == VARIANTS[0]:
        return fit_baseline(xfit, yfit, xvalid, yvalid, config)
    model = lgb.LGBMClassifier(**parameters)
    model.fit(xfit, yfit, eval_set=[(xvalid, yvalid)], eval_names=['validation'],
              eval_metric='auc', callbacks=[
                  lgb.early_stopping(config.early_stopping, first_metric_only=True, verbose=True),
                  lgb.log_evaluation(config.log_period)])
    return model


def fit_outer(xfit, yfit, config, rounds, variant):
    parameters = capacity_parameters(config, variant)
    if not 1 <= rounds <= config.max_rounds:
        raise ValueError('Invalid inner-selected iteration count')
    if variant == VARIANTS[0]:
        return fit_fixed(xfit, yfit, config, rounds)
    parameters['n_estimators'] = rounds
    model = lgb.LGBMClassifier(**parameters)
    model.fit(xfit, yfit)
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('Unexpected class polarity')
    return model


def build_fixed_pair(fit, valid, test, fit_y, seed):
    frames = build_frequency_pair(fit, valid, test, fit_y, seed)['distance_profiles_frequency']
    # Both capacities receive the same frames and TE split; build them once.
    return {variant: frames for variant in VARIANTS}


def source_fingerprint():
    h = hashlib.sha256(prior_source().encode())
    for name in ('capacity_comparison.py', 'paired_lgb_models.py'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


EXPERIMENT = FrozenLGBModelPair(
    name='cpu_lgb_capacity_nested_v1', variants=VARIANTS, build_features=build_fixed_pair,
    fit_inner=fit_inner, fit_outer=fit_outer, model_parameters=capacity_parameters,
    source_fingerprint=source_fingerprint, note=NOTE,
    feature_definition=dict(representation='distance_profiles_frequency',
        profile_columns=list(PROFILE_NAMES), frequency_column=FREQUENCY_COLUMN,
        profiles_counts_scope='current fit predictors only', validation_test_statistics_used=False,
        unknown_frequency=0, te_folds=TE_FOLDS, smoothing=SMOOTHING,
        te_splitter='shuffled KFold, label independent', te_seed_rule='config.seed + outer fold'))


def run_capacity_comparison(data, output, config=None, protocol=None, folds=None, expected_hashes=None):
    return run_model_pair(data, output, EXPERIMENT, config, protocol, folds, expected_hashes)
