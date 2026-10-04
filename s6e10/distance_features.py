"""Fold-local distance identity and frequency, alongside the original magnitude."""
import pandas as pd

from .audit import FEATURES
from .features import raw_features

VARIANTS = ('raw', 'distance_representation')
ADDED_FEATURES = ('distance_category', 'distance_fit_frequency')


def distance_features(fit, valid, test, variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown distance variant')
    frames = raw_features(fit, valid, test)
    if variant == 'raw':
        return frames
    distances = fit['Flight Distance']
    categories = sorted(distances.dropna().unique().tolist())
    dtype = pd.CategoricalDtype(categories=categories, ordered=False)
    frequency = distances.value_counts(dropna=True) / len(fit)
    for source, frame in zip((fit, valid, test), frames):
        values = source['Flight Distance']
        # Neither validation/test support nor labels determine the vocabulary or counts.
        frame[f'f{len(FEATURES):02d}'] = values.where(values.isin(categories)).astype(dtype)
        frame[f'f{len(FEATURES)+1:02d}'] = values.map(frequency).fillna(0.).mask(values.isna()).astype('float32')
    return frames
