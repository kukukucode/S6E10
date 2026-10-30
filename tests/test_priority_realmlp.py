import copy
import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from s6e10 import priority_realmlp as m
from test_train import training_fixture

HAS_MODEL = all(importlib.util.find_spec(n) is not None for n in ('torch', 'pytabkit'))
if os.environ.get('REQUIRE_AUX_REALMLP_CPU_TEST') == '1' and not HAS_MODEL:
    raise RuntimeError('Required RealMLP CPU integration dependencies missing')


def fixture(root):
    train, test, sample = training_fixture()
    data, hashes = root/'data', {}
    data.mkdir()
    for name, frame in [('train', train), ('test', test), ('sample_submission', sample)]:
        path = data/f'{name}.csv'
        frame.to_csv(path, index=False)
        hashes[name] = m.fingerprint(path)
    split = m.base.layout(train.satisfaction.astype('int8'))
    plan = dict(experiment=m.EXPERIMENT, source_sha256=m.source_fingerprint(), recipe=m.RECIPE,
        dependencies=m.DEPENDENCIES, variants=list(m.VARIANTS), candidates=list(m.CANDIDATES),
        neural_fits=30, auxiliary_fits=480, maximum_submissions=4, input_sha256=hashes,
        split_sha256={k: m.base.array_hash(v) for k, v in split.items()})
    return data, train, test, split, plan


class BoundaryTests(unittest.TestCase):
    def test_held_label_cannot_influence_own_crossfit_te(self):
        train, test, _ = training_fixture()
        fit, y = train.iloc[:150], train.satisfaction.iloc[:150].astype('int8').to_numpy()
        # Freeze folds, then mutate only held labels: donor priors and mappings stay exact.
        folds = list(m.StratifiedKFold(5, shuffle=True, random_state=42).split(np.arange(len(fit)), y))
        tr, va = folds[0]
        original_class = m.StratifiedKFold
        class Frozen:
            def __init__(self, *args, **kwargs): pass
            def split(self, *args, **kwargs): return iter(folds)
        with patch.object(m, 'StratifiedKFold', Frozen):
            a, _, states = m.crossfit_te(fit, y, test)
            changed = y.copy()
            changed[va] = 1-changed[va]
            b, _, changed_states = m.crossfit_te(fit, changed, test)
        np.testing.assert_array_equal(a[va], b[va])
        for j in range(4):
            self.assertEqual(states[j]['inner'][0], changed_states[j]['inner'][0])
            self.assertAlmostEqual(states[j]['inner'][0]['prior'], float(y[tr].mean()))
        self.assertIs(m.StratifiedKFold, original_class)

    def test_query_unknown_fallback_and_fit_dictionary_immutable(self):
        train, test, _ = training_fixture()
        fit, query = train.iloc[:150], test.copy()
        state = m.fit_extra_state(fit)
        saved = copy.deepcopy(state)
        query['Class'] = 'query-only'
        query['Flight Distance'] = 999999
        extra = m.transform_extra(query, state)
        self.assertTrue((extra.fe_count3 == 0).all())
        self.assertTrue((extra.fe_count5 == 0).all())
        self.assertTrue((extra.fe_combo0.astype(int) == 0).all())
        _, q, states = m.crossfit_te(fit, train.satisfaction.iloc[:150].astype('int8'), query)
        np.testing.assert_array_equal(q[:, 0], np.float32(states[0]['query']['prior']))
        self.assertEqual(state, saved)

    def test_pinned_plan_and_cpu_guard_stop_before_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, train, test, split, plan = fixture(root)
            partial = root/'partial'
            partial.mkdir()
            (partial/'partial').write_bytes(b'x')
            bad = copy.deepcopy(plan)
            bad['candidates'].append('extra')
            with patch.object(m.aux, 'preflight', side_effect=AssertionError('must not fit')):
                with self.assertRaisesRegex(ValueError, 'Frozen76'):
                    m.run(data, None, root/'bad', bad, test_only_cpu=True)
                with self.assertRaisesRegex(ValueError, 'Existing/partial'):
                    m.run(data, None, partial, plan, test_only_cpu=True)
                with self.assertRaisesRegex(ValueError, 'fixture boundary'):
                    m.run(data, None, root/'no', plan, fixture_baseline=(None, None))
            for i in range(5):
                for blocked in ('historical_h', 'sealed'):
                    self.assertFalse(np.intersect1d(split[f'calibration_{i}'], split[blocked]).size)


@unittest.skipUnless(HAS_MODEL, 'Optional CPU integration environment')
class IntegrationTests(unittest.TestCase):
    def test_actual_two_scopes_96_aux_and_six_neural_models_and_fixed_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, train, test, split, plan = fixture(root)
            bh, bt = np.full(len(split['historical_h']), .4), np.full(len(test), .4)
            calls, real = [], m.fit_nn
            def guard(x, y, query, cats, folder, variant, deadline, **kw):
                mode = folder.parent.name
                np.testing.assert_array_equal(y, train.satisfaction.iloc[split[mode]].astype('int8'))
                self.assertEqual(len(x), len(split[mode]))
                self.assertEqual(x.shape[1], {'public3_raw': 38, 'public3_fe': 50, 'short6_aux': 68}[variant])
                calls.append((mode, variant))
                return real(x, y, query, cats, folder, variant, deadline, **kw)
            with patch.object(m, 'fit_nn', side_effect=guard):
                result = m.run(data, None, root/'output', plan, test_only_cpu=True,
                    fixture_baseline=(bh, bt), fixture_tasks=['calibration_0', 'final_0'])
            self.assertEqual(len(calls), 6)
            self.assertEqual(result['auxiliary_fits'], 96)
            self.assertEqual(len(list((root/'output').glob('*/aux_*/model.ubj'))), 96)
            self.assertEqual(result['neural_fits'], 6)
            self.assertEqual(len(result['submissions']), 4)
            self.assertFalse(result['sealed_evaluated'])
            self.assertFalse(result['final_pair_changed'])
            with np.load(root/'output/predictions.npz') as a:
                import pandas as pd
                for variant in m.CANDIDATES:
                    frame = pd.read_csv(root/'output'/result['submissions'][variant]['file'])
                    np.testing.assert_array_equal(frame.id, test.id)
                    np.testing.assert_allclose(frame.satisfaction, a[f'{variant}_blend_test'], atol=1e-15, rtol=0)
                expected = .9*bt + .1*np.stack([a[f'{v}_final'] for v in m.VARIANTS]).mean(0)
                np.testing.assert_array_equal(a['equal_three_blend_test'], expected)
            for file, pin in result['artifact_sha256'].items():
                self.assertEqual(m.fingerprint(root/'output'/file), pin)

    def test_auxiliary_replay_failure_has_no_complete_marker(self):
        train, test, _ = training_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'member'
            real, calls = m.aux.predict_aux, []
            def broken(*args):
                value = real(*args)
                calls.append(1)
                return value if len(calls) == 1 else np.roll(value, 1, axis=1)
            with patch.object(m.aux, 'predict_aux', side_effect=broken):
                with self.assertRaisesRegex(ValueError, 'serialization replay failed'):
                    m.aux_task(train.iloc[:90], train.iloc[90:100], test.iloc[:5], m.aux.TARGETS[0],
                        path, time.perf_counter()+60, test_only_cpu=True)
            self.assertFalse((path/'complete.json').exists())

    def test_neural_replay_failure_stops_before_completion(self):
        train, _, _ = training_fixture()
        state = m.base.fit_preprocessor(train.iloc[:90])
        fit, cats = m.base.transform(train.iloc[:90], state)
        query, _ = m.base.transform(train.iloc[90:95], state)
        with tempfile.TemporaryDirectory() as tmp, patch.object(m.aux, 'saved_nn_prediction', return_value=np.zeros(5)):
            with self.assertRaisesRegex(ValueError, 'NN serialized CPU replay failed'):
                m.fit_nn(fit, train.satisfaction.iloc[:90].astype('int8'), query, cats, Path(tmp)/'nn',
                         'public3_raw', time.perf_counter()+60, test_only_cpu=True)
            self.assertFalse((Path(tmp)/'nn/complete.json').exists())
