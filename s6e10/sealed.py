"""Lock from development only, audit the sealed split once, then finalize without retuning."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .artifacts import write_json, write_npz
from .audit import TARGET, fingerprint
from .data import load_data
from .models import BaselineConfig, fit_baseline
from .nested import (SelectionProtocol, experiment_fingerprint, fit_fixed,
                     cached_fold, inner_split, runtime_versions, sealed_split, select_candidate)
from .rating_features import VARIANTS, rating_features
from .split import make_splits


def verified_run(data, output):
    output = Path(output)
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    train, test, sample, y, hashes = load_data(data)
    if hashes != manifest['input_sha256'] or experiment_fingerprint() != manifest['code_sha256']:
        raise ValueError('Run data/code identity differs')
    if runtime_versions() != manifest['versions']:
        raise ValueError('Run library/platform identity differs')
    config = BaselineConfig(**manifest['config'])
    protocol = SelectionProtocol(**{k: manifest['protocol'][k] for k in SelectionProtocol.__dataclass_fields__})
    development, sealed = sealed_split(y, protocol)
    with np.load(output / 'split.npz', allow_pickle=False) as saved:
        if not (np.array_equal(saved['development'], development) and np.array_equal(saved['sealed'], sealed)
                and np.array_equal(saved['ids'], train['id'].to_numpy())):
            raise ValueError('Sealed partition identity differs')
    return output, manifest, config, protocol, train, test, sample, y, development, sealed


def checked_lock(output):
    path = output / 'selection.json'
    lock = json.loads(path.read_text(encoding='utf-8'))
    if lock['manifest_sha256'] != fingerprint(output / 'manifest.json'):
        raise ValueError('Lock/manifest identity differs')
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    protocol = SelectionProtocol(**{k: manifest['protocol'][k] for k in SelectionProtocol.__dataclass_fields__})
    variant, rounds = select_candidate(lock['inner'], protocol)
    if (lock['variant'], lock['rounds'], lock['raw_rounds']) != (variant, rounds, lock['inner']['raw']['best_iteration']):
        raise ValueError('Lock differs from frozen selection rule')
    state = output / 'audit_state.json'
    if state.is_file() and json.loads(state.read_text(encoding='utf-8'))['selection_sha256'] != fingerprint(path):
        raise ValueError('Selection changed after sealed audit began')
    return lock


def lock_selection(data, output):
    output, _, config, protocol, train, test, _, y, development, _ = verified_run(data, output)
    if (output / 'selection.json').is_file():
        return checked_lock(output)
    summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    if summary['status'] != 'complete':
        raise ValueError('Complete development nested CV before locking')
    development_y = y.iloc[development].reset_index(drop=True)
    splits, _ = make_splits(development_y, config.n_splits, protocol.outer_seed)
    if any(cached_fold(output, fold, valid) is None for fold, (_, valid) in enumerate(splits)):
        raise ValueError('Missing development cross-fitting predictions')
    # Fixed inner selection on development; outer scores and sealed labels are not inputs.
    fit, valid = inner_split(development, y, config.n_splits, protocol)
    inner = {}
    for variant in VARIANTS:
        xfit, xvalid, _ = rating_features(train.iloc[fit], train.iloc[valid], test.iloc[:0], variant)
        model = fit_baseline(xfit, y.iloc[fit], xvalid, y.iloc[valid], config)
        if not np.array_equal(model.classes_, [0, 1]):
            raise ValueError('Unexpected class polarity')
        rounds = len(model.evals_result_['validation']['auc'])
        inner[variant] = {'auc': float(roc_auc_score(y.iloc[valid], model.predict_proba(xvalid)[:, 1])),
                          'best_iteration': int(model.best_iteration_), 'evaluated_rounds': rounds,
                          'hit_round_cap': rounds >= config.max_rounds}
        del model, xfit, xvalid
        gc.collect()
    variant, rounds = select_candidate(inner, protocol)
    lock = {'manifest_sha256': fingerprint(output / 'manifest.json'),
            'split_sha256': fingerprint(output / 'split.npz'),
            'variant': variant, 'rounds': rounds, 'raw_rounds': inner['raw']['best_iteration'],
            'inner': inner, 'selection_scope': 'development inner validation only',
            'outer_scores_used': False, 'sealed_scores_used': False, 'leaderboard_used': False}
    write_json(output / 'selection.json', lock)
    print(f'Locked: {variant}, {rounds} rounds. Sealed labels remain unscored.', flush=True)
    return lock


def audit_sealed(data, output):
    output, _, config, _, train, test, _, y, development, sealed = verified_run(data, output)
    lock = checked_lock(output)
    if lock['split_sha256'] != fingerprint(output / 'split.npz'):
        raise ValueError('Lock/split identity differs')
    path = output / 'sealed_audit.json'
    if path.is_file():
        result = json.loads(path.read_text(encoding='utf-8'))
        if result['selection_sha256'] != fingerprint(output / 'selection.json'):
            raise ValueError('Sealed audit/selection identity differs')
        if fingerprint(output / 'sealed_predictions.npz') != result['prediction_sha256']:
            raise ValueError('Corrupt sealed predictions')
        print('Reuse completed sealed audit; no new evaluation.', flush=True)
        return result
    state = {'selection_sha256': fingerprint(output / 'selection.json')}
    write_json(output / 'audit_state.json', state)
    started = time.perf_counter()
    predictions = {}
    for variant in dict.fromkeys(('raw', lock['variant'])):
        xfit, xvalid, _ = rating_features(train.iloc[development], train.iloc[sealed], test.iloc[:0], variant)
        rounds = lock['raw_rounds'] if variant == 'raw' else lock['rounds']
        model = fit_fixed(xfit, y.iloc[development], config, rounds)
        predictions[variant] = model.predict_proba(xvalid)[:, 1]
        del model, xfit, xvalid
        gc.collect()
    raw, selected = predictions['raw'], predictions[lock['variant']]
    raw_auc, selected_auc = float(roc_auc_score(y.iloc[sealed], raw)), float(roc_auc_score(y.iloc[sealed], selected))
    binary = output / 'sealed_predictions.npz'
    write_npz(binary, ids=train.iloc[sealed]['id'].to_numpy(), raw_pred=raw, selected_pred=selected)
    result = dict(state, variant=lock['variant'], rounds=lock['rounds'], rows=len(sealed),
                  raw_auc=raw_auc, selected_auc=selected_auc, delta=selected_auc - raw_auc,
                  seconds=time.perf_counter() - started, prediction_sha256=fingerprint(binary),
                  note='Fixed reference audit only. These rows were previously reviewed in baseline OOF; '
                       'this is not a fresh independent holdout. Do not retune or change the lock from this result.')
    write_json(path, result)
    print(f'Sealed reference: {result}', flush=True)
    return result


def finalize(data, output, submission):
    output, _, config, _, train, test, sample, y, _, _ = verified_run(data, output)
    lock = checked_lock(output)
    audit_path = output / 'sealed_audit.json'
    if not audit_path.is_file() or json.loads(audit_path.read_text(encoding='utf-8'))['selection_sha256'] != fingerprint(output / 'selection.json'):
        raise ValueError('A completed audit of the unchanged lock is required')
    if lock['split_sha256'] != fingerprint(output / 'split.npz'):
        raise ValueError('Lock/split identity differs')
    all_test = []
    splits, _ = make_splits(y, config.n_splits, config.seed)
    for fold, (fit, valid) in enumerate(splits):
        binary, meta_path = output / f'final_fold_{fold}.npz', output / f'final_fold_{fold}.json'
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if meta['selection_sha256'] != fingerprint(output / 'selection.json') or fingerprint(binary) != meta['prediction_sha256']:
                raise ValueError('Final prediction identity differs')
            with np.load(binary, allow_pickle=False) as arrays:
                pred = arrays['test_pred'].copy()
        else:
            xfit, _, xtest = rating_features(train.iloc[fit], train.iloc[valid], test, lock['variant'])
            model = fit_fixed(xfit, y.iloc[fit], config, lock['rounds'])
            pred = model.predict_proba(xtest)[:, 1]
            write_npz(binary, test_pred=pred)
            write_json(meta_path, {'selection_sha256': fingerprint(output / 'selection.json'),
                                  'prediction_sha256': fingerprint(binary)})
            del model, xfit, xtest
            gc.collect()
        if pred.shape != (len(test),) or not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
            raise ValueError('Invalid final predictions')
        all_test.append(pred)
    sample[TARGET] = np.mean(all_test, axis=0)
    submission = Path(submission)
    submission.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(submission, index=False)
    result = {'submission_sha256': fingerprint(submission), 'selection_sha256': fingerprint(output / 'selection.json'),
              'variant': lock['variant'], 'rounds': lock['rounds'], 'folds': config.n_splits,
              'note': 'All training rows participate in final five-fold ensemble fitting; '
                      'representation and iterations remain locked. No final OOF used for selection.', 'public_lb': None}
    write_json(output / 'final_summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['lock', 'audit', 'finalize'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--run', type=Path, default=Path('artifacts/nested_ratings_v1'))
    parser.add_argument('--submission', type=Path)
    args = parser.parse_args()
    if args.action == 'finalize':
        if args.submission is None:
            parser.error('finalize requires an explicit --submission path')
        finalize(args.data, args.run, args.submission)
    else:
        {'lock': lock_selection, 'audit': audit_sealed}[args.action](args.data, args.run)


if __name__ == '__main__':
    main()
