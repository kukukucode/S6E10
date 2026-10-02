"""CPU-only data audit. No model fitting or leaderboard-dependent selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = 'satisfaction'
RATINGS = [
    'Inflight wifi service', 'Departure/Arrival time convenient',
    'Ease of Online booking', 'Gate location', 'Food and drink',
    'Online boarding', 'Seat comfort', 'Inflight entertainment',
    'On-board service', 'Leg room service', 'Baggage handling',
    'Checkin service', 'Cleanliness',
]
NUMERIC = ['Age', 'Flight Distance', *RATINGS,
           'Departure Delay in Minutes', 'Arrival Delay in Minutes']
CATEGORICAL = ['Gender', 'Customer Type', 'Type of Travel', 'Class']
FEATURES = NUMERIC + CATEGORICAL
ORIGINAL_URL = 'https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k'


def encode_target(series: pd.Series) -> pd.Series:
    """Accept only explicit binary labels; never infer polarity by sorted labels."""
    if series.isna().any():
        raise ValueError('satisfaction contains missing labels')
    mapping = {'true': 1, 'false': 0, '1': 1, '0': 0,
               '1.0': 1, '0.0': 0, 'satisfied': 1,
               'neutral or dissatisfied': 0}
    encoded = series.astype(str).str.strip().str.lower().map(mapping)
    if encoded.isna().any():
        raise ValueError('Unrecognized satisfaction labels')
    if encoded.nunique() != 2:
        raise ValueError('Both satisfaction classes are required')
    return encoded.astype('int8')


def validate_frames(train, test, sample):
    required = {'id', TARGET, *FEATURES}
    if set(train.columns) != required or set(test.columns) != required - {TARGET}:
        raise ValueError('Unexpected S6E10 train/test schema')
    if list(sample.columns) != ['id', TARGET]:
        raise ValueError('Expected sample submission columns: id,satisfaction')
    if len(sample) != len(test) or not sample['id'].equals(test['id']):
        raise ValueError('Sample submission IDs/order differ from test')
    if train['id'].isna().any() or test['id'].isna().any():
        raise ValueError('Train/test IDs must not be missing')
    if not train['id'].is_unique or not test['id'].is_unique:
        raise ValueError('Train/test IDs must be unique')
    if np.intersect1d(train['id'], test['id']).size:
        raise ValueError('Train/test IDs overlap')
    for c in NUMERIC:
        for frame in (train, test):
            if not pd.api.types.is_numeric_dtype(frame[c]):
                raise ValueError(f'Non-numeric feature: {c}')
            if np.isinf(frame[c].dropna().to_numpy()).any():
                raise ValueError(f'Infinite feature: {c}')
    return encode_target(train[TARGET])


def find_competition_data(root='/kaggle/input', override=None):
    def valid(folder):
        try:
            return (set(pd.read_csv(folder / 'train.csv', nrows=0).columns)
                    == {'id', TARGET, *FEATURES}
                    and set(pd.read_csv(folder / 'test.csv', nrows=0).columns)
                    == {'id', *FEATURES}
                    and (folder / 'sample_submission.csv').is_file())
        except (OSError, ValueError):
            return False
    if override is not None:
        folder = Path(override)
        if not valid(folder):
            raise FileNotFoundError(f'Invalid S6E10 data folder: {folder}')
        return folder
    matches = sorted({p.parent for p in Path(root).rglob('train.csv') if valid(p.parent)})
    if len(matches) != 1:
        raise FileNotFoundError(
            'Add the S6E10 competition train/test/sample_submission as Input. '
            f'Found {len(matches)} matching folders; set DATA_OVERRIDE if ambiguous.')
    return matches[0]


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def counts(series):
    return series.astype('string').fillna('<MISSING>').value_counts()


def total_variation(a, b):
    ca, cb = counts(a), counts(b)
    keys = ca.index.union(cb.index)
    pa = ca.reindex(keys, fill_value=0).to_numpy(float) / len(a)
    pb = cb.reindex(keys, fill_value=0).to_numpy(float) / len(b)
    return float(np.abs(pa - pb).sum() / 2)


def numeric_shift(a, b):
    av, bv = a.dropna().to_numpy(float), b.dropna().to_numpy(float)
    if not len(av) or not len(bv):
        return {'ks': None, 'psi': None}
    sa, sb = np.sort(av), np.sort(bv)
    support = np.union1d(sa, sb)
    ks = float(np.max(np.abs(np.searchsorted(sa, support, side='right') / len(sa)
                             - np.searchsorted(sb, support, side='right') / len(sb))))
    # Edges are determined only by the reference data. Missingness has its own bin.
    cuts = np.unique(np.quantile(av, np.linspace(0, 1, 11)[1:-1]))
    edges = np.r_[-np.inf, cuts, np.inf]
    ca = np.r_[np.histogram(av, edges)[0], a.isna().sum()].astype(float)
    cb = np.r_[np.histogram(bv, edges)[0], b.isna().sum()].astype(float)
    pa, pb = np.maximum(ca / len(a), 1e-6), np.maximum(cb / len(b), 1e-6)
    pa, pb = pa / pa.sum(), pb / pb.sum()
    return {'ks': ks, 'psi': float(np.sum((pa - pb) * np.log(pa / pb)))}


def column_summary(series):
    result = {'dtype': str(series.dtype), 'missing': int(series.isna().sum()),
              'unique_nonmissing': int(series.nunique())}
    if pd.api.types.is_numeric_dtype(series):
        def finite(value):
            return float(value) if pd.notna(value) else None
        result.update(min=finite(series.min()), max=finite(series.max()),
                      mean=finite(series.mean()), std=finite(series.std()),
                      zero_rate=float(series.eq(0).mean()),
                      quantiles={str(q): finite(series.quantile(q))
                                 for q in (0.01, 0.1, 0.5, 0.9, 0.99)})
    if series.nunique() <= 50:
        result['counts'] = {str(k): int(v) for k, v in counts(series).items()}
    return result


def compare(reference, other):
    result = {}
    for c in FEATURES:
        a, b = reference[c], other[c]
        row = {'missing_rate_delta': float(b.isna().mean() - a.isna().mean()),
               'unseen_nonmissing_rate': float((b.notna() & ~b.isin(a.dropna())).mean())}
        if c in NUMERIC:
            row.update(numeric_shift(a, b))
            delta = b.mean() - a.mean()
            row['mean_delta'] = float(delta) if pd.notna(delta) else None
        if c in CATEGORICAL or c in RATINGS:
            row['total_variation'] = total_variation(a, b)
        result[c] = row
    return result


def label_rates(values, y):
    frame = pd.DataFrame({'value': values.astype('string').fillna('<MISSING>'), 'y': y})
    groups = frame.groupby('value', sort=True, observed=True)['y'].agg(['size', 'mean'])
    return {str(k): {'rows': int(v['size']), 'positive_rate': float(v['mean'])}
            for k, v in groups.iterrows()}


def hash_rows(frame):
    # Common feature order and numeric dtype allow comparison against the original.
    normalized = frame[FEATURES].copy()
    for c in NUMERIC:
        normalized[c] = normalized[c].astype('float64')
    for c in CATEGORICAL:
        normalized[c] = normalized[c].astype('string').fillna('<MISSING>')
    return pd.util.hash_pandas_object(normalized, index=False).to_numpy('uint64')


def correlations(frame):
    result = frame[NUMERIC].corr().astype(object)
    return result.where(pd.notna(result), None).to_dict()


def duplicate_report(train, test, y, original=None):
    ht, he = hash_rows(train), hash_rows(test)
    grouped = pd.DataFrame({'hash': ht, 'y': y.to_numpy()}).groupby('hash')['y']
    sizes, classes = grouped.size(), grouped.nunique()
    result = {
        'method': '64-bit pandas feature-row hash; matches are candidates, not identity proof',
        'train_extra_rows': int(len(ht) - len(np.unique(ht))),
        'test_extra_rows': int(len(he) - len(np.unique(he))),
        'train_conflicting_groups': int((classes > 1).sum()),
        'train_rows_in_repeated_groups': int(sizes[sizes > 1].sum()),
        'test_rows_matching_train_hash': int(np.isin(he, ht).sum()),
    }
    if original is not None:
        ho = hash_rows(original)
        result.update(original_extra_rows=int(len(ho) - len(np.unique(ho))),
                      train_rows_matching_original_hash=int(np.isin(ht, ho).sum()),
                      test_rows_matching_original_hash=int(np.isin(he, ho).sum()))
    return result


def build_report(train, test, sample, original=None):
    y = validate_frames(train, test, sample)
    if original is not None and not {'satisfaction', *FEATURES}.issubset(original.columns):
        raise ValueError('Original data is missing S6E10 columns')
    report = {
        'schema_version': 1,
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                    'pandas': pd.__version__, 'device': 'cpu'},
        'train_rows': len(train), 'test_rows': len(test), 'feature_count': len(FEATURES),
        'target': {'positive_label': 'True / satisfied', 'positive_rows': int(y.sum()),
                   'positive_rate': float(y.mean())},
        'columns': {c: {'train': column_summary(train[c]), 'test': column_summary(test[c])}
                    for c in FEATURES},
        'train_to_test': compare(train, test),
        'label_rates': {c: label_rates(train[c], y) for c in RATINGS + CATEGORICAL},
        'rating_zero_count_label_rates': label_rates(train[RATINGS].eq(0).sum(axis=1), y),
        'numeric_correlations': correlations(train),
        'id_decile_label_rates': label_rates(pd.qcut(train['id'], 10, duplicates='drop').astype(str), y),
        'duplicates': duplicate_report(train, test, y, original),
        'notes': [
            'Descriptive label rates are hypotheses, not validated feature improvements.',
            'Original data card states service-rating 0 means not rated.',
            'KS/PSI/TV are descriptive distribution distances, not significance tests.',
            'No model fitted, no validation score or submission produced.',
        ],
        'original_source': ORIGINAL_URL,
    }
    if original is not None:
        oy = encode_target(original[TARGET])
        report['original'] = {
            'rows': len(original), 'positive_rate': float(oy.mean()),
            'columns': {c: column_summary(original[c]) for c in FEATURES},
            'to_train': compare(original, train),
            'to_test': compare(original, test),
            'label_rates': {c: label_rates(original[c], oy) for c in RATINGS + CATEGORICAL},
            'numeric_correlations': correlations(original),
        }
    return report


def render_summary(report):
    r = report
    lines = ['# S6E10 data audit', '',
             f"Train {r['train_rows']:,} / test {r['test_rows']:,}; {r['feature_count']} features.",
             f"Positive label: True; rate {r['target']['positive_rate']:.4%}.", '',
             '## Missingness and duplicates', '',
             f"Arrival delay missing: train {r['columns']['Arrival Delay in Minutes']['train']['missing']:,}, "
             f"test {r['columns']['Arrival Delay in Minutes']['test']['missing']:,}.",
             f"Feature hash duplicates: train {r['duplicates']['train_extra_rows']:,}, "
             f"test {r['duplicates']['test_extra_rows']:,}; "
             f"test/train matches {r['duplicates']['test_rows_matching_train_hash']:,}.", '',
             '## Largest marginal distribution differences', '',
             '| Feature | Train/test KS or TV | Original/train KS or TV |',
             '|---|---:|---:|']
    def distance(row):
        return row.get('total_variation', row.get('ks', 0)) or 0
    ordered = sorted(FEATURES, key=lambda c: max(
        distance(r['train_to_test'][c]),
        distance(r.get('original', {}).get('to_train', {}).get(c, {}))), reverse=True)
    for c in ordered[:8]:
        original = r.get('original', {}).get('to_train', {}).get(c)
        od = f'{distance(original):.4f}' if original else 'not supplied'
        lines.append(f"| {c} | {distance(r['train_to_test'][c]):.4f} | {od} |")
    if 'original' in r:
        lines += ['', f"Original {r['original']['rows']:,} rows; positive rate {r['original']['positive_rate']:.4%}.",
                  f"Competition rows matching original feature hashes: train "
                  f"{r['duplicates']['train_rows_matching_original_hash']:,}, "
                  f"test {r['duplicates']['test_rows_matching_original_hash']:,}."]
    lines += ['', '## Service rating 0 (not rated)', '',
              '| Feature | Train rows | Positive rate |', '|---|---:|---:|']
    for c in RATINGS:
        zero = r['label_rates'][c].get('0')
        if zero:
            lines.append(f"| {c} | {zero['rows']:,} | {zero['positive_rate']:.2%} |")
    lines += ['', 'Distances and label rates are descriptive; they do not prove a feature gain.',
              'CPU only; no training or submission. Full metrics and input SHA-256: audit.json.', '',
              f'Original source: {ORIGINAL_URL}', '']
    return '\n'.join(lines)


def run_audit(data, output, original_path=None):
    started = time.perf_counter()
    data, output = Path(data), Path(output)
    paths = {name: data / f'{name}.csv' for name in ('train', 'test', 'sample_submission')}
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    original = pd.read_csv(original_path) if original_path else None
    report = build_report(frames['train'], frames['test'], frames['sample_submission'], original)
    report['input_sha256'] = {name: fingerprint(path) for name, path in paths.items()}
    if original_path:
        report['input_sha256']['original'] = fingerprint(original_path)
    report['elapsed_seconds'] = time.perf_counter() - started
    output.mkdir(parents=True, exist_ok=True)
    (output / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    (output / 'audit.md').write_text(render_summary(report), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/audit'))
    parser.add_argument('--original', type=Path)
    args = parser.parse_args()
    result = run_audit(args.data, args.output, args.original)
    print(render_summary(result))
    print(f"CPU audit finished in {result['elapsed_seconds']:.1f}s")


if __name__ == '__main__':
    main()
