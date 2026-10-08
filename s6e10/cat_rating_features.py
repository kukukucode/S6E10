"""Replace the 13 numeric ratings with fit-vocabulary categories; keep distance TE."""
import pandas as pd

from .audit import FEATURES, RATINGS
from .distance_te_features import distance_te_features

VIEWS = ('numeric_ratings', 'categorical_ratings')
RATING_COLUMNS = tuple(f'f{FEATURES.index(c):02d}' for c in RATINGS)


def rating_features(fit, valid, test, labels, seed, view):
    if view not in VIEWS:
        raise ValueError('Unknown frozen CatBoost rating view')
    frames = distance_te_features(fit, valid, test, 'distance_target_encoding', labels, seed)
    if view == VIEWS[1]:
        for original, safe in zip(RATINGS, RATING_COLUMNS):
            # No query vocabulary or target is used. Missing/unseen share code -1.
            dtype = pd.CategoricalDtype(sorted(fit[original].dropna().unique()), ordered=False)
            for source, frame in zip((fit, valid, test), frames):
                values = source[original]
                frame[safe] = values.where(values.isin(dtype.categories)).astype(dtype)
    return frames
