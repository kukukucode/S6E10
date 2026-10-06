"""One source-only distance prior after a frozen, predictor-only overlap purge."""
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .audit import FEATURES, TARGET, encode_target
from .distance_frequency import build_frequency_pair
from .original_audit import joint_codes, row_keys

VARIANTS = ('distance_profiles_frequency', 'original_distance_prior')
SOURCE_COLUMNS = (f'f{len(FEATURES)+5:02d}', f'f{len(FEATURES)+6:02d}')
SMOOTHING = 100.0
PURGE_RULE = ('Exclude each original row matching any competition train/test row on all21 '
              'predictors or on20 after omitting any one field. All competition predictors, '
              'including sealed/test, are used only for exclusion; their labels are never used.')


@dataclass(frozen=True)
class OriginalDistanceStatistics:
    means: pd.Series
    counts: pd.Series
    prior: float
    provenance: dict


def source_matches(source_keys, query_keys):
    # Sort the smaller original table, then mark every member of each matched group.
    unique, inverse = np.unique(source_keys, return_inverse=True)
    if not len(unique):
        return np.zeros(len(source_keys), dtype=bool)
    indices = np.searchsorted(unique, query_keys)
    matched = (indices < len(unique)) & (unique[np.minimum(indices, len(unique)-1)] == query_keys)
    groups = np.zeros(len(unique), dtype=bool)
    groups[indices[matched]] = True
    return groups[inverse]


def purged_distance_statistics(original, *query_frames, progress=print):
    if not query_frames or not len(original):
        raise ValueError('Nonempty original and competition predictor frames are required')
    codes = joint_codes(original, *query_frames)
    original_codes, query_codes = codes[0], np.concatenate(codes[1:])
    removed = source_matches(row_keys(original_codes), row_keys(query_codes))
    exact = int(removed.sum())
    for col, field in enumerate(FEATURES):
        removed |= source_matches(row_keys(original_codes, col), row_keys(query_codes, col))
        if progress is not None:
            progress(f'Source exclusion {col+1}/{len(FEATURES)}: {field}', flush=True)
    kept = ~removed
    # The removal mask is fully determined before accessing any source labels.
    labels = encode_target(original[TARGET]).to_numpy()[kept]
    if not kept.any() or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError('Overlap purge leaves no binary source signal; no fitting started')
    table = pd.DataFrame({'distance': original.loc[kept, 'Flight Distance'].to_numpy(), 'y': labels})
    grouped = table.groupby('distance', dropna=False)['y'].agg(['sum', 'count'])
    prior = float(labels.mean())
    means = (grouped['sum'] + SMOOTHING*prior) / (grouped['count'] + SMOOTHING)
    records = []
    for distance, total, count in grouped.itertuples():
        if pd.isna(distance):
            distance = None
        elif isinstance(distance, np.generic):
            distance = distance.item()
        records.append([distance, int(total), int(count)])
    signature = hashlib.sha256(json.dumps(records, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
    provenance = dict(original_rows=len(original), query_predictor_rows=len(query_codes),
        exact_excluded_original_rows=exact, extra_one_field_excluded_original_rows=int(removed.sum())-exact,
        retained_original_rows=int(kept.sum()), retained_positive_rows=int(labels.sum()),
        retained_distance_values=len(grouped), prior=prior, smoothing=SMOOTHING,
        exclusion_mask_sha256=hashlib.sha256(removed.tobytes()).hexdigest(),
        statistics_sha256=signature, rule=PURGE_RULE, competition_labels_used=False,
        independence_proven=False)
    return OriginalDistanceStatistics(means, grouped['count'], prior, provenance)


def build_original_pair(fit, valid, test, fit_y, seed, statistics):
    reference = build_frequency_pair(fit, valid, test, fit_y, seed)[VARIANTS[0]]
    augmented = []
    for source, frame in zip((fit, valid, test), reference):
        frame = frame.copy()
        distance = pd.Series(source['Flight Distance'].to_numpy())
        frame[SOURCE_COLUMNS[0]] = distance.map(statistics.means).fillna(statistics.prior).to_numpy(dtype=np.float32)
        counts = distance.map(statistics.counts).fillna(0).to_numpy(dtype=float)
        frame[SOURCE_COLUMNS[1]] = np.log1p(counts).astype(np.float32)
        augmented.append(frame)
    return {VARIANTS[0]: reference, VARIANTS[1]: tuple(augmented)}
