import numpy as np
from sklearn.model_selection import StratifiedKFold


def make_splits(y, n_splits=5, seed=42):
    counts = np.bincount(np.asarray(y, dtype=int), minlength=2)
    if n_splits < 2 or counts.min() < n_splits:
        raise ValueError('Each class needs at least n_splits rows')
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(y)), y))
    fold_id = np.full(len(y), -1, dtype=np.int16)
    for fold, (_, valid) in enumerate(splits):
        fold_id[valid] = fold
    return splits, fold_id
