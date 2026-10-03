from pathlib import Path

import pandas as pd

from .audit import fingerprint, validate_frames


def load_data(folder):
    folder = Path(folder)
    paths = {key: folder / f'{key}.csv' for key in ('train', 'test', 'sample_submission')}
    frames = {key: pd.read_csv(path) for key, path in paths.items()}
    y = validate_frames(frames['train'], frames['test'], frames['sample_submission'])
    hashes = {key: fingerprint(path) for key, path in paths.items()}
    return frames['train'], frames['test'], frames['sample_submission'], y, hashes
