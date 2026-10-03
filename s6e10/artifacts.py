import json
import os
from pathlib import Path

import numpy as np

from .audit import fingerprint


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def write_npz(path, **arrays):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as handle:
        np.savez(handle, **arrays)
    os.replace(temp, path)


def ensure_manifest(folder, manifest):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'manifest.json'
    if path.is_file():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Run manifest mismatch. Use a new output folder for changed data/code/settings.')
    else:
        if any(folder.iterdir()):
            raise ValueError('Output folder has files but no manifest; use a new output folder.')
        write_json(path, manifest)


def save_fold(folder, fold, valid_indices, valid_pred, test_pred, metrics):
    folder = Path(folder)
    path = folder / f'fold_{fold}.npz'
    write_npz(path, valid_indices=valid_indices, valid_pred=valid_pred, test_pred=test_pred)
    metrics = dict(metrics, prediction_sha256=fingerprint(path))
    write_json(folder / f'fold_{fold}.json', metrics)


def load_fold(folder, fold, expected_indices, test_rows):
    folder = Path(folder)
    meta, path = folder / f'fold_{fold}.json', folder / f'fold_{fold}.npz'
    # A binary file without its committed metadata is an interrupted save, not a cache hit.
    if not meta.is_file():
        return None
    metrics = json.loads(meta.read_text(encoding='utf-8'))
    if not path.is_file() or fingerprint(path) != metrics['prediction_sha256']:
        raise ValueError(f'Corrupt fold {fold} prediction cache')
    with np.load(path, allow_pickle=False) as arrays:
        indices = arrays['valid_indices'].copy()
        valid_pred = arrays['valid_pred'].copy()
        test_pred = arrays['test_pred'].copy()
    if not np.array_equal(indices, expected_indices):
        raise ValueError(f'Fold {fold} cached validation indices differ')
    for predictions, rows in ((valid_pred, len(indices)), (test_pred, test_rows)):
        if (predictions.shape != (rows,) or not np.isfinite(predictions).all()
                or ((predictions < 0) | (predictions > 1)).any()):
            raise ValueError(f'Invalid fold {fold} predictions')
    return valid_pred, test_pred, metrics
