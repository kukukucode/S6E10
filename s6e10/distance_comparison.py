"""Frozen distance hypothesis for the reusable feature comparison runner."""
import hashlib
from pathlib import Path

from .distance_features import ADDED_FEATURES, VARIANTS, distance_features
from .feature_comparison import run_feature_comparison
from .nested import experiment_fingerprint


def source_fingerprint():
    h = hashlib.sha256(experiment_fingerprint().encode())
    for name in ('distance_features.py', 'feature_comparison.py', 'distance_comparison.py'):
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def run_distances(data, output, config=None, protocol=None, folds=None):
    return run_feature_comparison(
        data, output, variants=VARIANTS, build_features=distance_features,
        experiment='cpu_distance_representation_nested_v1',
        definition={'added_features': list(ADDED_FEATURES), 'raw_columns_kept': True,
                    'vocabulary_and_frequency_scope': 'current fit partition only',
                    'frequency_denominator': 'number of fit rows, including missing distance',
                    'unknown_distance_category': 'missing', 'unknown_distance_frequency': 0.,
                    'missing_distance_frequency': 'missing', 'distance_rounding': False},
        source_sha256=source_fingerprint(), config=config, protocol=protocol, folds=folds)
