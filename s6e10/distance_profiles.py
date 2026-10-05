"""Fit-only passenger composition alongside the frozen distance TE baseline."""
import numpy as np
import pandas as pd

from .audit import FEATURES
from .distance_te_features import distance_te_features

VARIANTS = ('distance_target_encoding', 'distance_profiles')
PROFILE_COLUMNS = tuple(f'f{i:02d}' for i in range(len(FEATURES)+1, len(FEATURES)+4))
PROFILE_NAMES = ('distance_age_mean', 'distance_business_class_share', 'distance_business_travel_share')


def passenger_statistics(fit):
    # Missing predictor values do not count as negative responses. Group means
    # with no observed values fall back to the current fit's observed mean.
    table = pd.DataFrame({
        'distance': fit['Flight Distance'].to_numpy(),
        PROFILE_NAMES[0]: fit['Age'].to_numpy(dtype=float),
    })
    for column, value, name in (('Class', 'Business', PROFILE_NAMES[1]),
                                ('Type of Travel', 'Business travel', PROFILE_NAMES[2])):
        values = fit[column]
        table[name] = np.where(values.notna(), values.eq(value).fillna(False), np.nan).astype(float)
    stats = table.groupby('distance', dropna=False)[list(PROFILE_NAMES)].mean()
    prior = table[list(PROFILE_NAMES)].mean()
    return stats, prior


def build_profile_pair(fit, valid, test, fit_y, seed):
    reference = distance_te_features(fit, valid, test, VARIANTS[0], fit_y, seed)
    stats, prior = passenger_statistics(fit)
    profiled = []
    for source, frame in zip((fit, valid, test), reference):
        frame = frame.copy()
        distance = pd.Series(source['Flight Distance'].to_numpy())
        for column, name in zip(PROFILE_COLUMNS, PROFILE_NAMES):
            frame[column] = distance.map(stats[name]).fillna(prior[name]).to_numpy(dtype=np.float32)
        profiled.append(frame)
    return {VARIANTS[0]: reference, VARIANTS[1]: tuple(profiled)}
