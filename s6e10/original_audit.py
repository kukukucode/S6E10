"""Exact-value and one-field external-source audit; no training or TE output."""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from .artifacts import ensure_manifest, write_json
from .audit import FEATURES, NUMERIC, TARGET, compare, encode_target, fingerprint, validate_frames

ORIGINAL_SHA256 = '2ad76465f6115f93d16121891a6b1235acb8007a4ab065cae0dc46b60ad116e3'
SEALED_SEED, SEALED_FRACTION = 3407, 0.2
RULES_URL = 'https://www.kaggle.com/competitions/playground-series-s6e10/rules'
ORIGINAL_URL = 'https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k'
NOTE = ('Predictor matches use joint exact-value codes, including equal missingness, not row-hash candidates. '
        'One-field screening excludes query rows with any exact source match. Remaining neighbours differ '
        'in exactly one of the 21 features; they may differ by a large numeric '
        'amount and are screening candidates, not proof of common identity. All fields are screened, not '
        'selected from outcomes. Source-label correspondence is reported for development only. '
        'Competition labels reproduce the existing stratified sealed split; sealed labels are not scored '
        'or reported. Distance overlap alone does not identify a passenger or route. No training, external '
        'TE/model features, joined labels, submission CSV, row-level output or performance claim. '
        'Any later supervised source experiment needs a frozen overlap-exclusion and nested fitting plan. '
        'An audit cannot prove independence or remove historical selection bias.')


def find_original_data(roots=('/kaggle/input',), override=None, expected_sha256=ORIGINAL_SHA256):
    def checked(path):
        path = Path(path).resolve()
        if set(pd.read_csv(path, nrows=0).columns) != {*FEATURES, TARGET}:
            raise ValueError(f'Original schema differs: {path}')
        if fingerprint(path) != expected_sha256:
            raise ValueError(f'Original data hash differs: {path}. No automatic source substitution.')
        return path
    if override is not None:
        return checked(override)
    matches, issues = set(), []
    for root in map(Path, roots):
        if root.is_dir():
            for path in sorted(root.rglob('data.csv')):
                try:
                    matches.add(checked(path))
                except (OSError, ValueError) as error:
                    issues.append(str(error))
    if len(matches) == 1:
        return matches.pop()
    if matches:
        raise ValueError('Multiple matching originals; set ORIGINAL_OVERRIDE to one exact data.csv:\n'
                         +'\n'.join(map(str, sorted(matches))))
    raise FileNotFoundError('Add Dataset arseniyshutko/binary-aviation-satisfaction-129k as Input. '
        'Original data.csv is required; prior Notebook Output and submission CSV are not substitutes. '
        'No download or training is started.\n'+'\n'.join(issues))


def joint_codes(*frames):
    sizes = [len(frame) for frame in frames]
    codes = np.empty((sum(sizes), len(FEATURES)), dtype=np.int32)
    for col, name in enumerate(FEATURES):
        if name in NUMERIC:
            for frame in frames:
                series = frame[name]
                if not pd.api.types.is_numeric_dtype(series) or np.isinf(series.dropna().to_numpy()).any():
                    raise ValueError(f'Invalid original numeric feature: {name}')
            # Avoid int/float concatenation rounding large integers before comparison.
            series = pd.concat([frame[name].astype(object) for frame in frames], ignore_index=True)
        else:
            series = pd.concat([frame[name].astype('string') for frame in frames], ignore_index=True)
        codes[:, col] = pd.factorize(series, sort=False)[0]
    return np.split(codes, np.cumsum(sizes)[:-1])


def row_keys(codes, omit=None):
    if omit is not None:
        codes = np.delete(codes, omit, axis=1)
    codes = np.ascontiguousarray(codes, dtype=np.int32)
    return codes.view(np.dtype((np.void, codes.shape[1]*codes.dtype.itemsize))).ravel()


def membership(values, source):
    source = np.unique(source)
    if not len(source):
        return np.zeros(len(values), dtype=bool)
    indices = np.searchsorted(source, values)
    return (indices < len(source)) & (source[np.minimum(indices, len(source)-1)] == values)


def match_counts(positive, negative, labels=None):
    matched, ambiguous = positive | negative, positive & negative
    result = dict(matched_rows=int(matched.sum()), matched_source_labels_ambiguous_rows=int(ambiguous.sum()))
    if labels is not None:
        unambiguous = matched & ~ambiguous
        result.update(unambiguous_label_agreements=int((unambiguous & (positive == labels)).sum()),
                      unambiguous_label_disagreements=int((unambiguous & (positive != labels)).sum()))
    return result


def overlap_report(original, train, test, oy, development, sealed, development_y, progress=None):
    oc, tc, ec = joint_codes(original, train, test)
    ok, tk, ek = map(row_keys, (oc, tc, ec))
    query = np.concatenate((tc, ec))
    partitions = {'development': development, 'sealed_predictors_only': sealed,
                  'test_predictors_only': np.arange(len(train), len(train)+len(test))}
    labels = {'development': np.asarray(development_y)}
    qk = row_keys(query)
    positive, negative = membership(qk, ok[oy == 1]), membership(qk, ok[oy == 0])
    exact = positive | negative
    exact_report = {name: match_counts(positive[idx], negative[idx], labels.get(name)) for name,idx in partitions.items()}
    source_conflict = np.intersect1d(np.unique(ok[oy == 1]), np.unique(ok[oy == 0]))
    near_positive, near_negative = np.zeros(len(query), bool), np.zeros(len(query), bool)
    fields = []
    for col, name in enumerate(FEATURES):
        a, b = row_keys(oc, col), row_keys(query, col)
        p, n = membership(b, a[oy == 1]) & ~exact, membership(b, a[oy == 0]) & ~exact
        near_positive |= p
        near_negative |= n
        fields.append(dict(omitted_feature=name, partitions={key: match_counts(p[idx], n[idx], labels.get(key))
                      for key,idx in partitions.items()}))
        if progress is not None:
            progress(f'One-field screening {col+1}/{len(FEATURES)}: {name}', flush=True)
    return dict(method='Equality of joint factorized feature vectors; IDs/targets excluded, missing equals missing',
        original_extra_rows=int(len(ok)-len(np.unique(ok))),
        original_conflicting_exact_groups=int(len(source_conflict)),
        original_rows_exactly_matching_any_train=int(membership(ok, tk).sum()),
        original_rows_exactly_matching_any_test=int(membership(ok, ek).sum()), exact=exact_report,
        one_field_definition='Query rows without any exact source match; exactly one feature differs. No numeric tolerance, distance metric or probabilistic identity claim',
        one_field={name: match_counts(near_positive[idx], near_negative[idx], labels.get(name)) for name,idx in partitions.items()},
        one_field_by_omitted_feature=fields)


def distance_report(original, train, test, oy):
    name = 'Flight Distance'
    source = original[name]
    grouped = pd.DataFrame({'distance': source, 'y': oy}).groupby('distance', dropna=False)['y'].agg(['size','nunique'])
    counts = grouped['size']
    return dict(source_distinct_values=int(source.nunique(dropna=False)), source_singleton_values=int((counts == 1).sum()),
        source_values_with_both_labels=int((grouped['nunique'] == 2).sum()),
        source_group_size_quantiles={str(q): float(counts.quantile(q)) for q in (0,.1,.5,.9,1)},
        train_rows_with_source_distance=int(train[name].isin(source).sum()),
        test_rows_with_source_distance=int(test[name].isin(source).sum()),
        identity_warning='Shared exact distance is a grouping signal, not proof of a common route/passenger or permission to copy labels')


def run_original_audit(data, original_path, output, expected_hashes=None, expected_original=ORIGINAL_SHA256, progress=print):
    started = time.perf_counter()
    data, original_path, output = map(lambda p: Path(p).resolve(), (data, original_path, output))
    for source in (data, original_path):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Original audit output must be separate from inputs.')
    paths = {name: data/f'{name}.csv' for name in ('train','test','sample_submission')}
    hashes = {name: fingerprint(path) for name,path in paths.items()}
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError('Competition data hash differs; no audit performed.')
    if fingerprint(original_path) != expected_original:
        raise ValueError('Original data hash differs; no audit performed.')
    train, test, sample = (pd.read_csv(paths[name]) for name in ('train','test','sample_submission'))
    original = pd.read_csv(original_path)
    if set(original.columns) != {*FEATURES, TARGET} or not len(original):
        raise ValueError('Original schema is not the pinned 21 features plus target.')
    y, oy = validate_frames(train, test, sample), encode_target(original[TARGET]).to_numpy()
    development, sealed = train_test_split(np.arange(len(train)), test_size=SEALED_FRACTION,
        random_state=SEALED_SEED, stratify=y)
    development, sealed = np.sort(development), np.sort(sealed)
    h = hashlib.sha256()
    for name in ('original_audit', 'audit', 'artifacts'):
        h.update(f'{name}.py'.encode()); h.update(Path(__file__).with_name(f'{name}.py').read_text(encoding='utf-8').encode())
    manifest = dict(schema_version=1, experiment='cpu_original_data_audit_v1', input_sha256=hashes,
        original_sha256=expected_original, source_sha256=h.hexdigest(), original_url=ORIGINAL_URL,
        rules_url=RULES_URL, source_review_date='2026-10-07', displayed_source_license='CC0: Public Domain',
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      sklearn=sklearn.__version__, platform=platform.system()),
        split_sha256=hashlib.sha256(train['id'].to_numpy().tobytes()+development.tobytes()+sealed.tobytes()).hexdigest(),
        sealed_seed=SEALED_SEED, sealed_fraction=SEALED_FRACTION, screened_fields=list(FEATURES),
        matching_scope='predictors only; correspondence uses development labels only', training_performed=False,
        sealed_scored=False, row_level_output_written=False, submission_written=False)
    # Refuse a changed run before the potentially expensive complete neighbour screen.
    if (output/'manifest.json').is_file():
        if json.loads((output/'manifest.json').read_text(encoding='utf-8')) != manifest:
            raise ValueError('Original audit manifest mismatch; use a new output folder.')
    elif output.is_dir() and any(output.iterdir()):
        raise ValueError('Original audit output has files but no manifest; use a new output folder.')
    overlaps = overlap_report(original, train, test, oy, development, sealed, y.iloc[development].to_numpy(), progress)
    summary = dict(status='complete', original_rows=len(original), development_rows=len(development),
        sealed_predictor_rows=len(sealed), test_predictor_rows=len(test), source_positive_rate=float(oy.mean()),
        overlaps=overlaps, distance=distance_report(original, train, test, oy),
        original_to_development=compare(original, train.iloc[development]),
        original_to_test_predictors=compare(original, test), training_performed=False, sealed_scored=False,
        row_level_output_written=False, submission_written=False, performance_evaluated=False,
        source_feature_experiment_ready=False,
        next_requirement='Freeze supervised source features and overlap exclusion before nested experiments; exact or one-field matches cannot be treated as independent rows or joined labels.',
        seconds=time.perf_counter()-started, note=NOTE)
    ensure_manifest(output, manifest)
    write_json(output/'summary.json', summary)
    if progress is not None:
        progress(f'Audit complete; CPU {summary["seconds"]:.1f}s. No training or submission.', flush=True)
    return summary
