"""Frozen passenger-profile baseline versus one exact-distance frequency column."""
import hashlib
from pathlib import Path

from .distance_frequency import VARIANTS, build_frequency_pair
from .distance_profiles import PROFILE_NAMES
from .distance_te_features import SMOOTHING, TE_FOLDS
from .paired_lgb import FrozenLGBPair, run_pair
from .profile_comparison import source_fingerprint as profile_fingerprint

NOTE = ('LightGBM component only; benefit to the stage25 submission ensemble is unmeasured. '
        'Passenger profiles and distance TE are held constant; add one log1p exact-distance '
        'count from current fit predictors only, including a training row itself. '
        'Missing distance is a separate group; unseen count is zero. No validation/test counts. '
        'TE uses five label-independent cross-fitting folds, fit-local priors and smoothing100. '
        'Inner labels select representation and rounds; outer labels score fixed fits only. '
        'No ensemble weight changes, sealed scoring, submission CSV or outer/leaderboard refinement. '
        'Previously inspected development remains exploratory, not fresh independent evidence '
        'or zero experiment selection bias.')


def source_fingerprint():
    h = hashlib.sha256(profile_fingerprint().encode())
    for name in ('distance_frequency.py', 'frequency_comparison.py', 'paired_lgb.py'):
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


EXPERIMENT = FrozenLGBPair(
    name='cpu_distance_frequency_nested_v1', variants=VARIANTS,
    build_features=build_frequency_pair, source_fingerprint=source_fingerprint, note=NOTE,
    feature_definition=dict(
        columns_added=1, frequency='log1p current fit exact-distance count',
        fit_scope='current fit predictors only', training_row_counts_itself=True,
        unknown_count=0, missing_distance='separate group',
        test_validation_statistics_used=False, profile_columns=list(PROFILE_NAMES),
        profiles='unchanged current-fit means; observed global-mean fallback',
        te_folds=TE_FOLDS, smoothing=SMOOTHING,
        te_splitter='shuffled KFold, label independent', te_seed_rule='config.seed + outer fold'))


def run_frequency_comparison(data, output, config=None, protocol=None, folds=None, expected_hashes=None):
    return run_pair(data, output, EXPERIMENT, config, protocol, folds, expected_hashes)
