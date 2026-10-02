import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from s6e10.audit import (CATEGORICAL, FEATURES, NUMERIC, build_report, compare,
                         encode_target, find_competition_data, numeric_shift,
                         run_audit, total_variation, validate_frames)


def fixture():
    train = pd.DataFrame({c: [1, 2, 3, 4] for c in NUMERIC})
    for c in CATEGORICAL:
        train[c] = ['a', 'b', 'a', 'b']
    train['id'] = [0, 1, 2, 3]
    train['satisfaction'] = [False, True, False, True]
    test = train.drop(columns='satisfaction').copy()
    test['id'] += 4
    sample = pd.DataFrame({'id': test['id'], 'satisfaction': [0.5] * 4})
    return train, test, sample


class AuditTests(unittest.TestCase):
    def test_target_polarity_and_unknown_labels(self):
        for labels in ([False, True], ['False', 'True'], [0, 1],
                       ['neutral or dissatisfied', 'satisfied']):
            self.assertEqual(encode_target(pd.Series(labels)).tolist(), [0, 1])
        for labels in (['buy', 'skip'], [True, None], [True, True]):
            with self.assertRaises(ValueError):
                encode_target(pd.Series(labels))

    def test_submission_order_and_schema_are_strict(self):
        train, test, sample = fixture()
        validate_frames(train, test, sample)
        with self.assertRaisesRegex(ValueError, 'order'):
            validate_frames(train, test, sample.iloc[::-1].reset_index(drop=True))
        with self.assertRaisesRegex(ValueError, 'schema'):
            validate_frames(train, test.assign(satisfaction=False), sample)
        test['id'] = [0, 5, 6, 7]
        sample['id'] = test['id']
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_frames(train, test, sample)

    def test_distribution_distances_known_answers(self):
        a = pd.Series([0, 0, 1, 1])
        b = pd.Series([1, 1, 2, 2])
        self.assertEqual(total_variation(a, b), 0.5)
        self.assertEqual(numeric_shift(a, b)['ks'], 0.5)
        self.assertEqual(numeric_shift(a, a), {'ks': 0.0, 'psi': 0.0})
        self.assertGreater(numeric_shift(a, b)['psi'], 0)

    def test_nulls_duplicates_and_original_alignment(self):
        train, test, sample = fixture()
        # Feature overlap ignores IDs and original column order.
        original = train.drop(columns='id')[['satisfaction', *FEATURES[::-1]]]
        report = build_report(train, test, sample, original)
        self.assertEqual(report['duplicates']['train_rows_matching_original_hash'], 4)
        train.loc[1, FEATURES] = train.loc[0, FEATURES]
        report = build_report(train, test, sample)
        self.assertEqual(report['duplicates']['train_extra_rows'], 1)
        self.assertEqual(report['duplicates']['train_conflicting_groups'], 1)
        train['Arrival Delay in Minutes'] = np.nan
        report = build_report(train, test, sample)
        self.assertEqual(report['columns']['Arrival Delay in Minutes']['train']['missing'], 4)
        self.assertIsNone(report['columns']['Arrival Delay in Minutes']['train']['min'])
        # Constant fixture columns may yield undefined correlations; JSON uses null.
        json.dumps(report, allow_nan=False)

    def test_audit_end_to_end_and_ambiguous_input(self):
        train, test, sample = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'competition'
            data.mkdir()
            for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
                frame.to_csv(data / f'{name}.csv', index=False)
            self.assertEqual(find_competition_data(root), data)
            output = root / 'output'
            report = run_audit(data, output)
            loaded = json.loads((output / 'audit.json').read_text(encoding='utf-8'))
            self.assertEqual(loaded['target']['positive_rate'], 0.5)
            self.assertEqual(len(loaded['input_sha256']['train']), 64)
            self.assertTrue((output / 'audit.md').is_file())
            other = root / 'other'
            other.mkdir()
            for p in data.glob('*.csv'):
                (other / p.name).write_bytes(p.read_bytes())
            with self.assertRaisesRegex(FileNotFoundError, 'ambiguous'):
                find_competition_data(root)
            self.assertEqual(find_competition_data(root, override=data), data)


if __name__ == '__main__':
    unittest.main()
