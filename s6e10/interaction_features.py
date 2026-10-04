"""Four frozen passenger/rating crosses, with fold-local categorical support."""
import numpy as np
import pandas as pd

from .audit import FEATURES
from .features import raw_features

VARIANTS = ('raw', 'passenger_interactions')
PAIRS = (
    ('Type of Travel', 'Online boarding'),
    ('Customer Type', 'Inflight wifi service'),
    ('Class', 'Seat comfort'),
    ('Class', 'Inflight entertainment'),
)


def interaction_features(fit, valid, test, variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown interaction variant')
    frames = raw_features(fit, valid, test)
    if variant == 'raw':
        return frames
    for i, (context, rating) in enumerate(PAIRS, start=len(FEATURES)):
        keys = []
        for frame in frames:
            context_codes = frame[f'f{FEATURES.index(context):02d}'].cat.codes.to_numpy()
            values = frame[f'f{FEATURES.index(rating):02d}'].to_numpy(dtype=np.float64, na_value=np.nan)
            # Rating support is the fixed 0..5 scale. Codes represent categories,
            # not a new ordered numeric scale; unseen pairs remain missing.
            allowed = ((context_codes >= 0) & np.isfinite(values)
                       & (values >= 0) & (values <= 5) & (values == np.floor(values)))
            keys.append(pd.Series(np.where(allowed, 6 * context_codes.astype(np.int64) + values, np.nan),
                                  index=frame.index))
        dtype = pd.CategoricalDtype(categories=sorted(keys[0].dropna().unique().tolist()), ordered=False)
        for frame, key in zip(frames, keys):
            frame[f'f{i:02d}'] = key.where(key.isin(dtype.categories)).astype(dtype)
    return frames
