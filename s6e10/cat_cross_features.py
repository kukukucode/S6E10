"""Add exactly 39 fit-vocabulary rating-context categories to numeric ratings + TE."""
import pandas as pd

from .audit import FEATURES, RATINGS
from .distance_te_features import distance_te_features

VIEWS = ('numeric_ratings', 'numeric_ratings_crosses')
CONTEXTS = ('Class', 'Type of Travel', 'Customer Type')
CROSSES = tuple((rating, context) for rating in RATINGS for context in CONTEXTS)
CROSS_COLUMNS = tuple(f'f{len(FEATURES)+1+i:02d}' for i in range(len(CROSSES)))


def cross_features(fit, valid, test, labels, seed, view):
    if view not in VIEWS:
        raise ValueError('Unknown frozen CatBoost cross view')
    frames = distance_te_features(fit, valid, test, 'distance_target_encoding', labels, seed)
    if view == VIEWS[1]:
        for pair, safe in zip(CROSSES, CROSS_COLUMNS):
            # Joint tuples avoid string collisions. No held-out vocabulary or labels.
            observed = fit[list(pair)].notna().all(axis=1)
            vocabulary = pd.MultiIndex.from_frame(fit.loc[observed, list(pair)]).unique()
            for source, frame in zip((fit, valid, test), frames):
                keys = pd.MultiIndex.from_frame(source[list(pair)])
                codes = vocabulary.get_indexer(keys)
                # Missing components and unseen combinations share CatBoost code -1.
                codes[~source[list(pair)].notna().all(axis=1).to_numpy()] = -1
                frame[safe] = pd.Categorical.from_codes(codes, categories=range(len(vocabulary)))
    return frames
