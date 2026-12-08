"""Small handwritten numeric fixtures; no real runtime summaries are opened."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[1] / 'scripts/phase0_tables.py'
SPEC = importlib.util.spec_from_file_location('phase0_tables_under_test', PATH)
T = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(T)


class TablesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'Iteration_03/results/handwritten_fixture'
        self.summaries = self.root / 'summaries'
        self.output = self.root / 'tables'
        self.summaries.mkdir(parents=True)
        for name in T.RUNGS:
            self.save(name + '.json', {'name': name, 'lr': .001, 'epochs': 10,
                'gaps': [1.2, 2.3], 'M_E': 2, 'gE_over_ME': .6, 'cos_E_C': .01,
                'cos_E_r0': .9, 'cos_C_r0': .8, 'cos_E_md': .7, 'cos_C_md': .6,
                'val': dict.fromkeys(T.GROUPS, .02), 'direction_sha256': 'synthetic-sha'})
        self.save('r1_selection.json', {'chosen': 'r1_default'})
        decision = {'pass': False, 'k1': {
            'margin_gain': {'defined': False, 'pass': False, 'ratio': None, 'reason': 'anchor nonpositive'},
            'mc2_gain': {'defined': True, 'pass': True, 'ratio': 1.1}},
            'k2': {'pass': True, 'reductions': {'r0': .4, 'r1_default': .5, 'r2': .6}},
            'rule': 'synthetic copied rule'}
        self.save('gate1.json', {'identity_fingerprint': 'synthetic-runtime',
            'rungs': {name: {'mean_jsd': .1, 'mc': {'margin_gain': 0, 'mc2_gain': .02}, 'n_mc': 191}
                      for name in T.RUNGS if name != 'r1_alternate'},
            'gate_decisions': {name: decision for name in ('r3_l0.5', 'r3_l1', 'r3_l2')},
            'selected_r3': None, 'gate2_allowed': False})

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, name, value):
        (self.summaries / name).write_text(json.dumps(value), encoding='utf-8')

    def csv(self, name):
        with (self.output / name).open(newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def gate2_fixture(self):
        # Each routing row contains one question. Counts are deliberate, not judged.
        Z = dict(answered=0, R=0, W=0, H=0, U=0, net_low=0, net_high=0)
        R = dict(answered=1, R=1, W=0, H=0, U=0, net_low=1, net_high=1)
        W = dict(answered=1, R=0, W=1, H=0, U=0, net_low=-1, net_high=-1)
        H = dict(answered=1, R=0, W=0, H=1, U=0, net_low=0, net_high=0)
        U = dict(answered=1, R=0, W=0, H=0, U=1, net_low=-1, net_high=1)
        rows = {
            '1': {'n': 1, 'arms': dict(x=R, E=R, C=H, EC=R, method=R)},
            '2': {'n': 1, 'arms': dict(x=Z, E=W, C=W, EC=W, method=W)},
            '3': {'n': 1, 'arms': dict(x=W, E=Z, C=R, EC=Z, method=Z)},
            '4': {'n': 1, 'arms': dict(x=Z, E=Z, C=W, EC=U, method=U)}}
        arms = {arm: {key: sum(row['arms'][arm][key] for row in rows.values()) for key in T.SCORES}
                for arm in T.ARMS}
        self.save('fixture_gate2.json', {'runtime_fingerprint': 'synthetic-runtime', 'results': {
            'tiny_case': {'split': 'tqa_tune', 'rung': 'r0', 'strength_E': 2., 'strength_C': 2,
                'EC_scope': 'Row4 only; elsewhere aliases E',
                'tables': {'all': {'n': 4, 'arms': arms, 'rows': rows}}}}})

    def test_no_gate2_means_not_executed_and_undefined_stays_explicit(self):
        result = T.export(self.root, self.output)
        self.assertEqual(result['gate2_status'], 'not_executed')
        self.assertIsNone(result['gate2_rows'])
        self.assertFalse((self.output / 'gate2.csv').exists())
        self.assertEqual(len(self.csv('rung_geometry_val.csv')), 7)
        rows = self.csv('gate1.csv')
        self.assertEqual(len(rows), 7)
        r3 = next(r for r in rows if r['rung'] == 'r3_l0.5')
        self.assertEqual((r3['k1_margin_defined'], r3['k1_margin_ratio'], r3['gate1_pass']), ('False', '', 'False'))
        self.assertEqual(r3['k1_margin_reason'], 'anchor nonpositive')
        alternative = next(r for r in rows if r['rung'] == 'r1_alternate')
        self.assertEqual((alternative['readout_status'], alternative['mean_jsd']), ('not_evaluated', ''))
        self.assertIn('未定义', (self.output / 'tables.md').read_text())

    def test_handwritten_gate2_net_and_five_by_four_rows(self):
        self.gate2_fixture()
        result = T.export(self.root, self.output)
        self.assertEqual((result['gate2_rows'], result['gate2_partition_rows']), (5, 20))
        for row in self.csv('gate2.csv') + self.csv('gate2_rows.csv'):
            self.assertEqual(int(row['net']), int(row['R']) - int(row['W']) - int(row['U']))
            self.assertEqual(int(row['net_high']), int(row['R']) - int(row['W']) + int(row['U']))
        method = next(r for r in self.csv('gate2.csv') if r['arm'] == 'method')
        self.assertEqual((method['R'], method['W'], method['H'], method['U'], method['net']), ('1', '1', '0', '1', '-1'))

    def test_bad_net_refused_and_output_must_stay_in_i3_results(self):
        self.gate2_fixture()
        p = self.summaries / 'fixture_gate2.json'
        d = json.loads(p.read_text())
        d['results']['tiny_case']['tables']['all']['arms']['method']['net_low'] = 99
        self.save('fixture_gate2.json', d)
        with self.assertRaisesRegex(ValueError, 'R-W-U'):
            T.export(self.root, self.output)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, 'Iteration_03/results'):
            T.export(self.root, Path(self.tmp.name) / 'elsewhere')


if __name__ == '__main__':
    unittest.main()
