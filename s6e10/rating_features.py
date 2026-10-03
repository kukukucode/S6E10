"""Three fixed rating representations; no labels or global statistics are used."""
import pandas as pd

from .audit import FEATURES, RATINGS
from .features import raw_features

VARIANTS = ('raw', 'rating_categories', 'rating_zero_missing_flags')


def feature_names(variant):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown rating representation: {variant}')
    return FEATURES + ([f'{c}__not_rated' for c in RATINGS]
                       if variant == 'rating_zero_missing_flags' else [])


def rating_features(fit, valid, test, variant):
    names = feature_names(variant)
    frames = raw_features(fit, valid, test)
    if variant == 'rating_categories':
        for col in RATINGS:
            name = f'f{FEATURES.index(col):02d}'
            categories = sorted(fit[col].dropna().unique().tolist())
            dtype = pd.CategoricalDtype(categories=categories, ordered=False)
            for frame in frames:
                values = frame[name]
                frame[name] = values.where(values.isin(categories)).astype(dtype)
    elif variant == 'rating_zero_missing_flags':
        for i, col in enumerate(RATINGS, start=len(FEATURES)):
            name = f'f{FEATURES.index(col):02d}'
            for frame in frames:
                zero = frame[name].eq(0)
                frame[f'f{i:02d}'] = zero.astype('int8')
                frame[name] = frame[name].mask(zero)
    assert all(frame.shape[1] == len(names) for frame in frames)
    return frames
