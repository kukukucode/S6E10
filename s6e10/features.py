import pandas as pd

from .audit import CATEGORICAL, FEATURES


def raw_features(fit, valid, test):
    """Fit category vocabularies on the training fold; unseen values become missing."""
    frames = [frame[FEATURES].copy() for frame in (fit, valid, test)]
    for col in CATEGORICAL:
        categories = sorted(fit[col].dropna().astype(str).unique().tolist())
        dtype = pd.CategoricalDtype(categories=categories, ordered=False)
        for frame in frames:
            values = frame[col].astype('string')
            frame[col] = values.where(values.isin(categories)).astype(dtype)
    # Stable safe names avoid LightGBM's whitespace normalization; order remains FEATURES.
    for frame in frames:
        frame.columns = [f'f{i:02d}' for i in range(len(FEATURES))]
    return tuple(frames)
