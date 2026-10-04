"""Frozen delay hypothesis for the reusable feature comparison runner."""
import hashlib
from pathlib import Path

from .delay_features import ADDED_FEATURES, VARIANTS, delay_features
from .feature_comparison import run_feature_comparison
from .nested import experiment_fingerprint


def source_fingerprint():
    h = hashlib.sha256(experiment_fingerprint().encode())
    for name in ('delay_features.py', 'feature_comparison.py', 'delay_comparison.py'):
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').encode())
    return h.hexdigest()


def run_delays(data, output, config=None, protocol=None, folds=None):
    return run_feature_comparison(
        data, output, variants=VARIANTS, build_features=delay_features,
        experiment='cpu_delay_structure_nested_v1',
        definition={'added_features': list(ADDED_FEATURES), 'raw_columns_kept': True,
                    'row_local_only': True, 'missing_delays_are_not_no_delay': True},
        source_sha256=source_fingerprint(), config=config, protocol=protocol, folds=folds)
