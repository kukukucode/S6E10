import builtins
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from s6e10.audit import FEATURES, fingerprint
from s6e10.original_audit import (find_original_data, joint_codes, membership,
                                 overlap_report, row_keys, run_original_audit)
from test_audit import fixture


def write_inputs(root):
    train, test, sample = fixture()
    original = train.drop(columns='id')[['satisfaction', *FEATURES[::-1]]]
    train = pd.concat([train, train], ignore_index=True)
    train['id'] = np.arange(8)
    test['id'] = np.arange(8, 12)
    sample['id'] = test['id']
    data = root / 'competition'
    data.mkdir()
    for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
        frame.to_csv(data / f'{name}.csv', index=False)
    original_path = root / 'data.csv'
    original.to_csv(original_path, index=False)
    hashes = {name: fingerprint(data / f'{name}.csv') for name in ('train', 'test', 'sample_submission')}
    return data, original_path, hashes, fingerprint(original_path)


class OriginalAuditTests(unittest.TestCase):
    def test_exact_values_preserve_large_integers_and_missingness(self):
        train, _, _ = fixture()
        a, b = train[FEATURES].copy(), train[FEATURES].copy()
        a['Age'] = pd.Series([2**53 + 1, 1, None, 4], dtype='Int64')
        b['Age'] = [float(2**53), 1.0, np.nan, 4.0]
        a['Gender'] = [None, '<MISSING>', 'a', 'b']
        b['Gender'] = ['<MISSING>', '<MISSING>', 'a', 'b']
        ac, bc = joint_codes(a, b)
        self.assertNotEqual(ac[0, FEATURES.index('Age')], bc[0, FEATURES.index('Age')])
        self.assertNotEqual(ac[0, FEATURES.index('Gender')], bc[0, FEATURES.index('Gender')])
        self.assertEqual(membership(row_keys(ac), row_keys(bc)).tolist(), [False, True, True, True])
        self.assertFalse(membership(row_keys(ac), row_keys(bc[:0])).any())
        b.loc[0, 'Age'] = np.inf
        with self.assertRaisesRegex(ValueError, 'numeric'):
            joint_codes(a, b)

    def test_exact_and_one_field_counts_and_source_label_ambiguity(self):
        train, _, _ = fixture()
        original = train.iloc[[0, 0, 1]][FEATURES].reset_index(drop=True)
        query = train.iloc[[0, 1, 0, 0]][FEATURES].reset_index(drop=True)
        query.loc[2, 'Age'] = 100000
        query.loc[3, ['Age', 'Flight Distance']] = [100000, 200000]
        test = train.iloc[[1]][FEATURES].reset_index(drop=True)
        test.loc[0, 'Gender'] = 'c'
        result = overlap_report(original, query, test, np.array([0, 1, 1]),
                                np.array([0, 2]), np.array([1, 3]), np.array([0, 0]))
        self.assertEqual(result['original_extra_rows'], 1)
        self.assertEqual(result['original_conflicting_exact_groups'], 1)
        self.assertEqual(result['exact']['development']['matched_rows'], 1)
        self.assertEqual(result['exact']['development']['matched_source_labels_ambiguous_rows'], 1)
        self.assertEqual(result['one_field']['development']['matched_rows'], 1)
        self.assertEqual(result['one_field']['development']['matched_source_labels_ambiguous_rows'], 1)
        self.assertEqual(result['one_field']['sealed_predictors_only']['matched_rows'], 0)
        self.assertEqual(result['one_field']['test_predictors_only']['matched_rows'], 1)
        self.assertEqual(len(result['one_field_by_omitted_feature']), 21)
        for kind in ('exact', 'one_field'):
            for partition in ('sealed_predictors_only', 'test_predictors_only'):
                self.assertNotIn('unambiguous_label_agreements', result[kind][partition])
        by_field = {x['omitted_feature']: x['partitions'] for x in result['one_field_by_omitted_feature']}
        self.assertEqual(by_field['Age']['development']['matched_rows'], 1)
        self.assertEqual(by_field['Gender']['test_predictors_only']['matched_rows'], 1)

    def test_original_discovery_requires_pinned_bytes_and_unique_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source, _, sha = write_inputs(root)
            self.assertEqual(find_original_data((root,), expected_sha256=sha), source)
            with self.assertRaisesRegex(ValueError, 'hash'):
                find_original_data(override=source, expected_sha256='0' * 64)
            duplicate = root / 'other'
            duplicate.mkdir()
            (duplicate / 'data.csv').write_bytes(source.read_bytes())
            with self.assertRaisesRegex(ValueError, 'Multiple'):
                find_original_data((root,), expected_sha256=sha)
            self.assertEqual(find_original_data((root,), override=source, expected_sha256=sha), source)
            bad = root / 'bad.csv'
            pd.DataFrame({'satisfaction': [False, True]}).to_csv(bad, index=False)
            with self.assertRaisesRegex(ValueError, 'schema'):
                find_original_data(override=bad)
            with self.assertRaisesRegex(FileNotFoundError, 'No download or training'):
                find_original_data((root / 'missing',))

    def test_audit_outputs_only_aggregate_json_and_development_correspondence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, source, hashes, sha = write_inputs(root)
            output = root / 'audit'
            with patch('s6e10.original_audit.overlap_report', wraps=overlap_report) as screen:
                summary = run_original_audit(data, source, output, hashes, sha, progress=None)
            self.assertEqual(len(screen.call_args.args[6]), 6)
            self.assertEqual(summary['overlaps']['exact']['development']['matched_rows'], 6)
            self.assertEqual(summary['overlaps']['exact']['sealed_predictors_only']['matched_rows'], 2)
            self.assertEqual(summary['overlaps']['exact']['test_predictors_only']['matched_rows'], 4)
            self.assertEqual({p.name for p in output.iterdir()}, {'manifest.json', 'summary.json'})
            saved = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(saved, summary)
            json.dumps(summary, allow_nan=False)
            for name in ('training_performed', 'sealed_scored', 'row_level_output_written',
                         'submission_written', 'performance_evaluated', 'source_feature_experiment_ready'):
                self.assertFalse(summary[name])
            manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['input_sha256'], hashes)
            self.assertEqual(manifest['original_sha256'], sha)
            self.assertEqual(manifest['sealed_seed'], 3407)
            self.assertEqual(manifest['sealed_fraction'], 0.2)
            self.assertEqual(len(manifest['split_sha256']), 64)
            self.assertEqual(len(manifest['source_sha256']), 64)
            self.assertEqual(summary['distance']['source_distinct_values'], 4)

    def test_changed_data_manifest_and_overlapping_output_stop_before_screening(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, source, hashes, sha = write_inputs(root)
            output = root / 'audit'
            run_original_audit(data, source, output, hashes, sha, progress=None)
            path = output / 'manifest.json'
            manifest = json.loads(path.read_text(encoding='utf-8'))
            for field, value in [('source_sha256', 'changed'), ('split_sha256', 'changed'),
                                 ('versions', {}), ('original_sha256', 'changed')]:
                path.write_text(json.dumps(dict(manifest, **{field: value})), encoding='utf-8')
                with patch('s6e10.original_audit.overlap_report') as screen:
                    with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                        run_original_audit(data, source, output, hashes, sha, progress=None)
                    screen.assert_not_called()
            for invalid in (data, data / 'output', source, root):
                with self.assertRaisesRegex(ValueError, 'separate'):
                    run_original_audit(data, source, invalid, hashes, sha, progress=None)
            with patch('s6e10.original_audit.overlap_report') as screen:
                with self.assertRaisesRegex(ValueError, 'Competition data hash'):
                    run_original_audit(data, source, root / 'new', {}, sha, progress=None)
                with self.assertRaisesRegex(ValueError, 'Original data hash'):
                    run_original_audit(data, source, root / 'new', hashes, '0' * 64, progress=None)
                screen.assert_not_called()
            self.assertFalse((root / 'new').exists())
            orphan = root / 'orphan'
            orphan.mkdir()
            (orphan / 'file.txt').write_text('unowned', encoding='utf-8')
            with patch('s6e10.original_audit.overlap_report') as screen:
                with self.assertRaisesRegex(ValueError, 'no manifest'):
                    run_original_audit(data, source, orphan, hashes, sha, progress=None)
                screen.assert_not_called()

    def test_standalone_notebook_executes_without_model_imports(self):
        from build_notebooks import build_original_audit
        saved_modules = {k: v for k, v in sys.modules.items() if k == 's6e10' or k.startswith('s6e10.')}
        saved_path = sys.path[:]
        original_import = builtins.__import__

        def audit_only_import(name, *args, **kwargs):
            if name.split('.')[0] in {'lightgbm', 'xgboost', 'catboost', 'torch', 'pytabkit'}:
                raise AssertionError(f'Training dependency imported: {name}')
            return original_import(name, *args, **kwargs)

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                data, source, hashes, sha = write_inputs(root)
                namespace = {'__name__': '__main__', 'display': lambda _: None}
                with patch('builtins.__import__', side_effect=audit_only_import), contextlib.redirect_stdout(io.StringIO()):
                    for c in build_original_audit()['cells']:
                        if c['cell_type'] != 'code':
                            continue
                        code = ''.join(c['source']).replace('/kaggle/working', root.as_posix())
                        exec(compile(code, c['id'], 'exec'), namespace)
                        if c['id'] == 'settings':
                            namespace.update(DATA_OVERRIDE=data, ORIGINAL_OVERRIDE=source,
                                             EXPECTED_INPUT_SHA256=hashes, EXPECTED_ORIGINAL_SHA256=sha)
                self.assertEqual(namespace['summary']['status'], 'complete')
                for name in ('models', 'train', 'nested', 'diversity', 'catboost_comparison'):
                    self.assertNotIn(f's6e10.{name}', sys.modules)
                self.assertEqual({p.name for p in namespace['OUTPUT'].iterdir()}, {'manifest.json', 'summary.json'})
        finally:
            for key in list(sys.modules):
                if key == 's6e10' or key.startswith('s6e10.'):
                    del sys.modules[key]
            sys.modules.update(saved_modules)
            sys.path[:] = saved_path


if __name__ == '__main__':
    unittest.main()
