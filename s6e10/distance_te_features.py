"""One frozen, smoothed, cross-fitted distance TE alongside all raw features."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .audit import FEATURES
from .features import raw_features

VARIANTS = ('raw', 'distance_target_encoding')
TE_COLUMN = f'f{len(FEATURES):02d}'
TE_FOLDS = 5
SMOOTHING = 100.0


def smoothed_encoding(fit_distance, fit_y, values):
    # The prior and every category statistic use this fit partition only.
    table = pd.DataFrame({'distance': np.asarray(fit_distance), 'y': np.asarray(fit_y)})
    prior = float(table['y'].mean())
    stats = table.groupby('distance', dropna=False)['y'].agg(['sum', 'count'])
    means = (stats['sum'] + SMOOTHING * prior) / (stats['count'] + SMOOTHING)
    return pd.Series(np.asarray(values)).map(means).fillna(prior).to_numpy(dtype=np.float32)


def distance_te_features(fit, valid, test, variant, fit_y, seed):
    if variant not in VARIANTS:
        raise ValueError('Unknown distance TE variant')
    frames = raw_features(fit, valid, test)
    if variant == 'raw':
        return frames
    labels = np.asarray(fit_y)
    if (labels.shape != (len(fit),) or not np.isin(labels, [0, 1]).all()
            or len(fit) < TE_FOLDS):
        raise ValueError('Distance TE requires aligned binary labels and at least five fit rows')
    distance = fit['Flight Distance'].to_numpy()
    encoded = np.empty(len(fit), dtype=np.float32)
    # Label-independent splits also prevent a row's label from changing its TE partition.
    for learn, held in KFold(TE_FOLDS, shuffle=True, random_state=seed).split(distance):
        encoded[held] = smoothed_encoding(distance[learn], labels[learn], distance[held])
    frames[0][TE_COLUMN] = encoded
    for source, frame in zip((valid, test), frames[1:]):
        frame[TE_COLUMN] = smoothed_encoding(distance, labels, source['Flight Distance'])
    return frames
