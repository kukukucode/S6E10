"""One fit-only support feature, with TE and passenger profiles held constant."""
import numpy as np
import pandas as pd

from .audit import FEATURES
from .distance_profiles import build_profile_pair

VARIANTS = ('distance_profiles', 'distance_profiles_frequency')
FREQUENCY_COLUMN = f'f{len(FEATURES)+4:02d}'


def build_frequency_pair(fit, valid, test, fit_y, seed):
    reference = build_profile_pair(fit, valid, test, fit_y, seed)[VARIANTS[0]]
    counts = fit['Flight Distance'].value_counts(dropna=False)
    augmented = []
    for source, frame in zip((fit, valid, test), reference):
        frame = frame.copy()
        distance = pd.Series(source['Flight Distance'].to_numpy())
        # Each training row counts itself: this is predictor support, not a
        # label statistic. Held-out rows never contribute to these counts.
        support = distance.map(counts).fillna(0).to_numpy(dtype=float)
        frame[FREQUENCY_COLUMN] = np.log1p(support).astype(np.float32)
        augmented.append(frame)
    return {VARIANTS[0]: reference, VARIANTS[1]: tuple(augmented)}
