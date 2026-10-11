"""Frozen predictor-only distance means, dispersion and row residuals."""
import numpy as np
import pandas as pd

from .audit import FEATURES, RATINGS
from .distance_frequency import build_frequency_pair
from .seed_comparison import REPRESENTATION

VARIANTS = ('control', 'profiles')
PROFILE_INPUTS = (*RATINGS, 'Departure Delay in Minutes', 'Arrival Delay in Minutes')
STATISTICS = ('mean', 'std', 'residual')
ADDED_COLUMNS = tuple(f'f{i:02d}' for i in range(len(FEATURES)+5, len(FEATURES)+5+3*len(PROFILE_INPUTS)))
FEATURE_RECIPE = dict(
    inputs=list(PROFILE_INPUTS), statistics=list(STATISTICS), columns=list(ADDED_COLUMNS),
    grouping='exact Flight Distance; missing distance is a separate group',
    scope='current fit predictors only; training rows may contribute their own predictors',
    mean='observed values; missing/unseen group falls back to observed fit mean',
    std='population ddof0; singleton observed group=0; missing/unseen group uses fit population std',
    residual='row predictor minus mapped group mean; missing row predictor remains missing',
    all_missing='mean/std/residual remain NaN when fit has no observed values',
    rating_zero='numeric zero retained as observed, same as baseline', dtype='float32')


def build_expanded_pair(fit, valid, test, fit_y, seed):
    baseline = build_frequency_pair(fit, valid, test, fit_y, seed)[REPRESENTATION]
    values = fit[list(PROFILE_INPUTS)].astype(float)
    groups = values.groupby(fit['Flight Distance'].to_numpy(), dropna=False)
    means, deviations = groups.mean(), groups.std(ddof=0)
    prior_mean, prior_std = values.mean(), values.std(ddof=0)
    expanded = []
    for source, frame in zip((fit, valid, test), baseline):
        frame = frame.copy()
        distance = pd.Series(source['Flight Distance'].to_numpy())
        for i, name in enumerate(PROFILE_INPUTS):
            mean = distance.map(means[name]).fillna(prior_mean[name]).to_numpy(dtype=float)
            std = distance.map(deviations[name]).fillna(prior_std[name]).to_numpy(dtype=float)
            residual = source[name].to_numpy(dtype=float) - mean
            for column, statistic in zip(ADDED_COLUMNS[3*i:3*i+3], (mean, std, residual)):
                frame[column] = statistic.astype(np.float32)
        expanded.append(frame)
    return dict(control=baseline, profiles=tuple(expanded))
