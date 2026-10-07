"""Source-only fixed model; competition labels never enter its fitting."""
import hashlib
import json
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from .audit import CATEGORICAL, FEATURES, TARGET, encode_target
from .capacity_comparison import capacity_parameters
from .distance_frequency import build_frequency_pair
from .original_audit import joint_codes, row_keys
from .original_distance import PURGE_RULE, source_matches

VARIANTS = ('distance_profiles_frequency', 'original_model_probability')
SOURCE_COLUMN = f'f{len(FEATURES)+5:02d}'
SOURCE_ROUNDS = 500
SOURCE_SEED = 42


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def purge_source(original, *queries, progress=print):
    if not queries or not len(original):
        raise ValueError('Nonempty original and competition predictor frames are required')
    codes = joint_codes(original, *queries)
    source, query = codes[0], np.concatenate(codes[1:])
    removed = source_matches(row_keys(source), row_keys(query))
    exact = int(removed.sum())
    for col, field in enumerate(FEATURES):
        removed |= source_matches(row_keys(source, col), row_keys(query, col))
        if progress is not None:
            progress(f'Source exclusion {col+1}/{len(FEATURES)}: {field}', flush=True)
    # Predictor-only exclusion is complete before any source label is accessed.
    retained = original.loc[~removed, FEATURES+[TARGET]].copy()
    labels = encode_target(original[TARGET]).loc[~removed]
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError('Overlap purge leaves no binary source signal; no fitting started')
    provenance = dict(original_rows=len(original), query_predictor_rows=len(query),
        exact_excluded_original_rows=exact, extra_one_field_excluded_original_rows=int(removed.sum())-exact,
        retained_original_rows=len(retained), retained_positive_rows=int(labels.sum()),
        exclusion_mask_sha256=hashlib.sha256(removed.tobytes()).hexdigest(),
        rule=PURGE_RULE, competition_labels_used=False, independence_proven=False)
    return retained, labels, provenance


def source_parameters(threads):
    from .models import BaselineConfig
    return capacity_parameters(BaselineConfig(seed=SOURCE_SEED, threads=threads,
                               max_rounds=SOURCE_ROUNDS), 'leaves63')


@dataclass(frozen=True)
class SourceProbability:
    model: object
    categories: dict
    provenance: dict

    def transform(self, frame):
        x = frame[FEATURES].copy()
        for col, categories in self.categories.items():
            values = x[col].astype('string')
            x[col] = values.where(values.isin(categories)).astype(pd.CategoricalDtype(categories))
        x.columns = [f'f{i:02d}' for i in range(len(FEATURES))]
        return x

    def predict(self, frame):
        if not len(frame):
            return np.empty(0, dtype=np.float32)
        probability = self.model.predict_proba(self.transform(frame))[:, 1]
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError('Invalid source-model probabilities')
        return probability.astype(np.float32)


def fit_source_model(retained, labels, threads, provenance):
    categories = {col: sorted(retained[col].dropna().astype(str).unique().tolist()) for col in CATEGORICAL}
    parameters = source_parameters(threads)
    recipe = dict(provenance, model_parameters=parameters, category_sha256=digest(categories),
                  fixed_rounds=SOURCE_ROUNDS, early_stopping=False, validation_scoring=False)
    model = lgb.LGBMClassifier(**parameters)
    predictor = SourceProbability(model, categories, recipe)
    model.fit(predictor.transform(retained), labels)
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('Unexpected source class polarity')
    recipe['model_sha256'] = hashlib.sha256(model.booster_.model_to_string().encode()).hexdigest()
    return predictor


def build_probability_pair(fit, valid, test, fit_y, seed, source):
    reference = build_frequency_pair(fit, valid, test, fit_y, seed)[VARIANTS[0]]
    augmented = []
    for query, frame in zip((fit, valid, test), reference):
        x = frame.copy()
        x[SOURCE_COLUMN] = source.predict(query)
        augmented.append(x)
    return {VARIANTS[0]: reference, VARIANTS[1]: tuple(augmented)}
