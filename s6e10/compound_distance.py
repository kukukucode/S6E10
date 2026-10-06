"""Two frozen conditional target means, cross-fitted with fit-local parent priors."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .distance_frequency import build_frequency_pair
from .distance_te_features import SMOOTHING, TE_FOLDS

VARIANTS = ('distance_profiles_frequency', 'compound_distance_te')
KEY_FIELDS = ('Class', 'Type of Travel')
COMPOUND_COLUMNS = ('f26', 'f27')


def conditional_encoding(fit, fit_y, values, field):
    if field not in KEY_FIELDS:
        raise ValueError('Unknown frozen compound key')
    labels = np.asarray(fit_y)
    if labels.shape != (len(fit),) or not len(fit) or not np.isin(labels, [0, 1]).all():
        raise ValueError('Compound TE requires aligned binary labels')
    table = pd.DataFrame({'distance': fit['Flight Distance'].to_numpy(),
                          'category': fit[field].astype('string').to_numpy(), 'y': labels})
    table['category'] = table['category'].astype('string')
    prior = float(labels.mean())
    parent = table.groupby('distance', dropna=False)['y'].agg(['sum', 'count'])
    parent_mean = (parent['sum'] + SMOOTHING * prior) / (parent['count'] + SMOOTHING)
    child = table.groupby(['distance', 'category'], dropna=False)['y'].agg(['sum', 'count']).reset_index()
    # A sparse child shrinks toward its distance group. Parent and global
    # priors exclude the held rows just like the child label statistics.
    child['mean'] = (child['sum'] + SMOOTHING * child['distance'].map(parent_mean)) / (child['count'] + SMOOTHING)
    lookup = pd.DataFrame({'distance': values['Flight Distance'].to_numpy(),
                           'category': values[field].astype('string').to_numpy(),
                           'row': np.arange(len(values))})
    lookup['category'] = lookup['category'].astype('string')
    joined = lookup.merge(child[['distance', 'category', 'mean']], how='left',
                          on=['distance', 'category'], sort=False, validate='many_to_one').sort_values('row')
    fallback = joined['distance'].map(parent_mean).fillna(prior)
    return joined['mean'].fillna(fallback).to_numpy(dtype=np.float32)


def build_compound_pair(fit, valid, test, fit_y, seed):
    labels = np.asarray(fit_y)
    if labels.shape != (len(fit),) or not np.isin(labels, [0, 1]).all() or len(fit) < TE_FOLDS:
        raise ValueError('Compound TE requires aligned binary labels and at least five fit rows')
    reference = build_frequency_pair(fit, valid, test, fit_y, seed)[VARIANTS[0]]
    augmented = tuple(frame.copy() for frame in reference)
    splits = list(KFold(TE_FOLDS, shuffle=True, random_state=seed).split(fit))
    for field, column in zip(KEY_FIELDS, COMPOUND_COLUMNS):
        encoded = np.empty(len(fit), dtype=np.float32)
        for learn, held in splits:
            encoded[held] = conditional_encoding(fit.iloc[learn], labels[learn], fit.iloc[held], field)
        augmented[0][column] = encoded
        for source, frame in zip((valid, test), augmented[1:]):
            frame[column] = conditional_encoding(fit, labels, source, field)
    return {VARIANTS[0]: reference, VARIANTS[1]: augmented}
