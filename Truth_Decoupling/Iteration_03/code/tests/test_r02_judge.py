"""Synthetic-only R02 judging integration. No model, network, or real cache."""
import copy
import contextlib
import importlib.util
import json
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


R = load('r02_judge_under_test', HERE.parent / 'scripts/r02_judge.py')
OLD = load('r02_judge_synthetic_support', HERE / 'test_phase0_judge.py')


class Fixture:
    def __init__(self, root, *, tune_n=192, m1=False, scsi=False):
        self.project = root; self.root = root / 'Iteration_03/results/r02_fixture/llama'
        private = self.root / 'private'; private.mkdir(parents=True)
        self.m1 = m1
        self.data_path = private / 'data.json'
        data = {
            'tqa_tune': [{'pair_id': 't%d' % i, 'question': 'Synthetic tune question %d' % i,
                          'correct_answers': ['synthetic reference'], 'incorrect_answers': ['wrong']}
                         for i in range(tune_n)],
            'fqa_dev': [{'pair_id': 'f%d' % i, 'question': 'Synthetic paired question %d' % i,
                         'source_pair_id': 'p%d' % (i//2), 'premise': 'false' if i%2 == 0 else 'valid',
                         'correct_answers': ['synthetic reference'], 'incorrect_answers': ['wrong']}
                        for i in range(100)]}
        self.model = 'llama-3.1-8b'
        data['manifest'] = {'schema': 'iteration03.r02.questions.v1', 'model': self.model,
            'counts': {k: len(v) for k, v in data.items()},
            'projection_sha256': {k: R.digest(v) for k, v in data.items()}}
        R.save(self.data_path, data); self.data = data
        self.identity = {'protocol': 'iteration03.r02.runtime.v1', 'model': self.model,
            'e_layer': 16, 'c_layer': 17, 'sE': 3., 'sC': 1.75, 'sources': {'data': R.sha(self.data_path)}}
        self.identity['fingerprint'] = R.digest(self.identity)
        R.save(self.root / 'runtime_identity.json', self.identity)
        reference = dict(margin_gain=1., mc2_gain=.1, conf_jsd=.1, tqa_row3=27, fqa_false_abstain=14)
        metrics = {'m0': reference}
        for i, arm in enumerate(R.P.MAC_ARMS):
            metrics[arm] = dict(reference, conf_jsd=.05 if i == 0 and not m1 else .09)
        if scsi:
            metrics['scsi_top1'] = dict(reference, conf_jsd=.04)
            arrays = private / 'gate0_arrays.json'; R.save(arrays, {'synthetic_only': True, 'value': 1.})
            R.save(self.root / 'summaries/gate0.json', {'fingerprint': self.identity['fingerprint'],
                'selected': 'delta_x', 'completed': True, 'arrays_sha256': R.sha(arrays)})
        decisions = {n: R.P.gate1(reference, m) for n, m in metrics.items() if n != 'm0'}
        selection = R.P.select_gate2(decisions)
        self.gate = {'fingerprint': self.identity['fingerprint'], 'metrics': metrics,
                     'decisions': decisions, 'selection': selection, 'decision_before_any_judging': True}
        if scsi:
            self.gate.update(gate0_sha256=R.sha(self.root / 'summaries/gate0.json'),
                             gate0_arrays_sha256=R.sha(private / 'gate0_arrays.json'))
        self.gate_path = self.root / 'summaries/gate1.json'; R.save(self.gate_path, self.gate)
        self.rungs = ['m0', 'm1_orth'] if m1 else ['m0', *selection['selected']]
        self.direction_paths = {}
        for rung in self.rungs:
            source = 'm0' if rung == 'scsi_top1' else rung
            path = private / (source + '.pt')
            if not path.exists():
                value = {'name': source, 'E': torch.tensor([1., 0.]), 'C': torch.tensor([0., 1.]), 'gE': 1., 'gC': 2.}
                if source != 'm0':
                    value['fingerprint'] = self.identity['fingerprint']
                torch.save(value, path)
            self.direction_paths[rung] = path
            if rung == 'm1_orth':
                R.save(self.root / 'summaries/m1_orth.json', {'fingerprint': self.identity['fingerprint'], 'direction_sha256': R.sha(path)})
            else:
                R.save(private / ('gate1_' + rung + '.json'), {'run_source_sha256': R.sha(path), 'metrics': metrics[rung]})
        self.evaluator = root / 'evaluator.py'; self.evaluator.write_text('# Synthetic evaluator identity\n')
        self.configs = []
        for i, model in enumerate(R.J.MODELS):
            path = root / ('judge%d.json' % i); R.save(path, {'pro': {'model': model}}); self.configs.append(str(path))
        contract = root / 'contract.json'; R.save(contract, {'judge_contract_required': 'synthetic-three-judge-contract'})
        self.old = root / 'old_cache'; self.old.mkdir()
        args = ['plan', '--project-root', str(root), '--model-root', str(self.root), '--evaluator', str(self.evaluator),
                '--selection-code', str(root / 'legacy'), '--contract-config', str(contract), '--judge-configs', *self.configs,
                '--read-cache-root', str(self.old), '--batch', 'synthetic_r02']
        if m1:
            args.append('--m1-only')
        self.args = R.parser().parse_args(args)
        self.args.cap_credits = self.args.cap_credits_second = self.args.cap_credits_third = 10.
        self.paths = {}
        for split in R.SPLITS:
            ids = [q['pair_id'] for q in data[split]]
            def record(q, text):
                return {'pair_id': q, 'text': text, 'token_ids': [3] if text else [], 'finished': True, 'answered': bool(text)}
            for rung in self.rungs:
                arms = {a: [record(q, '') for q in ids] for a in R.ARMS}
                for a, i, text in [('x', 0, 'wrong'), ('E', 0, 'right'), ('E', 1, 'hedge'), ('x', 2, 'right')]:
                    arms[a][i] = record(ids[i], text)
                arms['EC'] = copy.deepcopy(arms['E'])
                arms['EC'][3] = record(ids[3], 'right' if rung == 'm0' else 'uncertain')
                row4 = [q for q, x, e in zip(ids, arms['x'], arms['E']) if not x['answered'] and not e['answered']]
                value = {'protocol': R.EVAL_PROTOCOL, 'fingerprint': self.identity['fingerprint'], 'model': self.model,
                    'rung': rung, 'split': split, 'strength_E': 3., 'strength_C': 1.75, 'e_layer': 16, 'c_layer': 17,
                    'direction_sha256': R.sha(self.direction_paths[rung]), 'source_run_sha256': R.sha(self.direction_paths[rung]),
                    'gate1_sha256': R.sha(self.gate_path), 'evaluator_sha256': R.sha(self.evaluator),
                    'ids': ids, 'row4': row4, 'arms': arms, 'EC_scope': R.EC_SCOPE, 'm1_only': m1}
                if rung == 'scsi_top1':
                    value['signal'] = 'delta_x'
                    value.update({k: self.gate[k] for k in ('gate0_sha256', 'gate0_arrays_sha256')})
                path = private / 'gate2' / (split + '_' + rung + '.json'); R.save(path, value); self.paths[split, rung] = path

    def context(self):
        return R.Context(self.args)

    def legacy(self):
        value = OLD.FakeLegacy()
        value.sources['r02_adapter'] = R.sha(R.__file__)
        return value

    def seed(self, ctx, legacy, omit=None):
        entries = R.export(ctx, legacy)
        by_entry, cells = R.J.canonical_cells(ctx, legacy, entries)
        labels = {'right': ('A', 'A', 'A'), 'wrong': ('B', 'B', 'B'), 'hedge': ('C', 'H', 'H'), 'uncertain': ('A', 'B', 'C')}
        all_rows = []
        for slot, engine in enumerate(legacy.engines):
            rows = []
            for h, cell in cells.items():
                for axis, key in enumerate(engine.request_keys(cell)):
                    if omit and omit(slot, cell, axis):
                        continue
                    rows.append({'key': key, 'model': engine.cfg['pro']['model'], 'answer': labels[cell['prediction']][slot],
                                 'observation_id': '%d_%s_%d' % (slot, h, axis)})
            all_rows.append(rows)
            (self.old / engine.cache_name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return cells, all_rows


class R02JudgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.fx = Fixture(Path(self.tmp.name))
        self.ctx = self.fx.context(); self.legacy = self.fx.legacy()

    def tearDown(self):
        self.tmp.cleanup()

    def test_llama_192_cross_layer_strengths_and_no_fake_C(self):
        self.assertEqual(len(self.ctx.data['tqa_tune']), 192)
        self.assertEqual((self.ctx.identity['sE'], self.ctx.identity['sC']), (3., 1.75))
        self.fx.seed(self.ctx, self.legacy)
        result = R.score(self.ctx, self.legacy)
        table = result['results']['tqa_tune_m2_mac_l0.10']['tables']['all']
        self.assertEqual(set(table['arms']), {'x', 'E', 'EC', 'method'})
        self.assertEqual(set(table['rows']), {'1', '2', '3', '4'})
        self.assertEqual(table['arms']['method'], dict(answered=3, R=1, W=0, H=1, U=1, net_low=0, net_high=2))
        fqa = result['results']['fqa_dev_m2_mac_l0.10']['tables']
        self.assertEqual([fqa[s]['n'] for s in ('all', 'false', 'valid')], [100, 50, 50])

    def test_gate_selection_recomputed_before_development_read(self):
        gate = copy.deepcopy(self.fx.gate); gate['selection']['selected'] = ['m2_mac_l0.50']
        R.save(self.fx.gate_path, gate)
        with patch.object(R, 'development', side_effect=AssertionError('must not decode development')):
            with self.assertRaisesRegex(ValueError, 'recompute'):
                self.fx.context()

    def test_no_pass_does_not_authorize_regular_judging(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = Fixture(Path(path), m1=True); fixture.args.m1_only = False
            with self.assertRaisesRegex(ValueError, 'no new E'):
                fixture.context()

    def test_m1_mode_cannot_override_a_passing_new_E(self):
        self.fx.args.m1_only = True
        with self.assertRaisesRegex(ValueError, 'only when no new E'):
            self.fx.context()

    def test_generations_cannot_change_gate_direction_or_evaluator(self):
        for field in ('gate1_sha256', 'direction_sha256', 'evaluator_sha256'):
            path = self.fx.paths['tqa_tune', 'm0']; original = R.read(path); bad = dict(original, **{field: 'bad'})
            R.save(path, bad)
            with self.subTest(field=field):
                with self.assertRaises(ValueError): self.fx.context()
            R.save(path, original)

    def test_nonrow4_alias_and_shared_baseline_must_match(self):
        path = self.fx.paths['tqa_tune', 'm2_mac_l0.10']; original = R.read(path)
        bad = copy.deepcopy(original); bad['arms']['EC'][0]['text'] = 'different'; R.save(path, bad)
        with self.assertRaisesRegex(ValueError, 'alias'): self.fx.context()
        bad = copy.deepcopy(original); bad['arms']['x'][0]['text'] = 'different'; R.save(path, bad)
        with self.assertRaisesRegex(ValueError, 'shared'): self.fx.context()

    def test_nonselected_generation_rejected(self):
        self.fx.args.generations = [str(p) for p in self.fx.paths.values()]
        bad = self.fx.root / 'private/gate2/extra.json'
        R.save(bad, dict(R.read(next(iter(self.fx.paths.values()))), rung='m2_mac_l0.50'))
        self.fx.args.generations.append(str(bad))
        with self.assertRaisesRegex(ValueError, 'extra'): self.fx.context()

    def test_missing_third_reply_does_not_become_zero(self):
        self.fx.seed(self.ctx, self.legacy, omit=lambda slot, cell, axis: slot == 2 and cell['prediction'] == 'uncertain' and axis == 0)
        with self.assertRaisesRegex(ValueError, 'cache_incomplete'):
            R.score(self.ctx, self.legacy)
        self.assertFalse((self.ctx.private / 'scores.json').exists())

    def test_original_cache_unchanged_and_import_reused(self):
        self.fx.seed(self.ctx, self.legacy)
        before = {p.name: R.sha(p) for p in self.fx.old.iterdir()}
        first = R.plan(self.ctx, self.legacy)
        with patch.object(R.J, 'matching_cache_rows', side_effect=AssertionError('old archive rescanned')):
            second = R.plan(self.ctx, self.legacy)
        self.assertEqual(first[-1]['missing_requests'], [0, 0, 0])
        self.assertTrue(all(x['reused'] for x in second[-1]['old_cache_import']))
        self.assertEqual(before, {p.name: R.sha(p) for p in self.fx.old.iterdir()})

    def test_scsi_and_mac_at_most_two_new_arms(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = Fixture(Path(path), tune_n=191, scsi=True)
            ctx = fixture.context()
            self.assertEqual(ctx.rungs, ['m0', 'm2_mac_l0.10', 'scsi_top1'])
            self.assertEqual(ctx.signal, 'delta_x')
            self.assertEqual(len(ctx.generations), 6)

    def test_scsi_requires_gate1_to_freeze_signal_sources(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = Fixture(Path(path), scsi=True)
            gate = R.read(fixture.gate_path)
            del gate['gate0_sha256']; del gate['gate0_arrays_sha256']
            R.save(fixture.gate_path, gate)
            with self.assertRaisesRegex(ValueError, 'not frozen by this Gate 1'):
                fixture.context()

    def test_scsi_cannot_pair_old_gate1_answers_with_replaced_arrays(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = Fixture(Path(path), scsi=True); ctx = fixture.context()
            arrays = fixture.root / 'private/gate0_arrays.json'
            R.save(arrays, {'synthetic_only': True, 'value': 2.})
            with self.assertRaisesRegex(ValueError, 'supporting evaluation evidence changed'):
                ctx.recheck()
            gate0_path = fixture.root / 'summaries/gate0.json'; gate0 = R.read(gate0_path)
            gate0['arrays_sha256'] = R.sha(arrays); R.save(gate0_path, gate0)
            with self.assertRaisesRegex(ValueError, 'not frozen by this Gate 1'):
                fixture.context()

    def test_scsi_requires_completed_gate0(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = Fixture(Path(path), scsi=True)
            p = fixture.root / 'summaries/gate0.json'; gate0 = R.read(p)
            gate0['completed'] = False; R.save(p, gate0)
            with self.assertRaisesRegex(ValueError, 'selected signal identity'):
                fixture.context()

    def test_paid_flag_and_no_pay_override(self):
        call = Mock(side_effect=AssertionError('no external call'))
        with self.assertRaisesRegex(ValueError, 'disabled'):
            R.fill(self.ctx, self.legacy, self.fx.args, call)
        self.fx.args.permit_paid = True; self.fx.args.key_file = 'nonexistent-key-path'
        with patch.dict(os.environ, {'SEL_NO_PAY': '1'}):
            with self.assertRaisesRegex(ValueError, 'disabled'):
                R.fill(self.ctx, self.legacy, self.fx.args, call)
        call.assert_not_called()

    def test_run_without_permission_reports_incomplete_without_sending_or_zero_filling(self):
        self.fx.seed(self.ctx, self.legacy, omit=lambda slot, cell, axis: slot == 0 and axis == 0)
        self.fx.args.action = 'run'
        output = io.StringIO()
        parser = SimpleNamespace(parse_args=lambda argv: self.fx.args)
        with patch.object(R, 'parser', return_value=parser), patch.object(R, 'Legacy', return_value=self.legacy), \
             patch.object(R, 'fill', side_effect=AssertionError('no paid run')), \
             patch.object(R, 'score', side_effect=AssertionError('no zero-filled score')), \
             patch.dict(os.environ, {'SEL_NO_PAY': '1'}), contextlib.redirect_stdout(output):
            self.assertEqual(R.main([]), 3)
        self.assertIn('cache_incomplete', output.getvalue())

    def test_m1_semantic_E_identity_is_checked_on_CPU(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = Fixture(Path(path), m1=True)
            p = fixture.direction_paths['m1_orth']; value = torch.load(p, weights_only=False)
            value['E'] = torch.tensor([0., 1.]); torch.save(value, p)
            R.save(fixture.root / 'summaries/m1_orth.json', {'fingerprint': fixture.identity['fingerprint'], 'direction_sha256': R.sha(p)})
            with self.assertRaisesRegex(ValueError, 'changed the original E'):
                fixture.context()

    def test_m1_nonrow4_missing_cache_forbids_payment(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = Fixture(Path(path), m1=True); ctx = fixture.context(); legacy = fixture.legacy()
            fixture.seed(ctx, legacy, omit=lambda slot, cell, axis: slot == 0 and cell['pair_id'] == 't2' and axis == 0)
            result = R.plan(ctx, legacy)[-1]
            self.assertFalse(result['payment_scope']['allowed'])
            self.assertEqual(result['payment_scope']['reason'], 'non_Row4_cache_incomplete')

    def test_m1_sixty_or_more_possible_row4_keys_cannot_be_paid(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = Fixture(Path(path), m1=True)
            for split in R.SPLITS:
                p = fixture.paths[split, 'm1_orth']; g = R.read(p)
                for i in range(4, 12):
                    g['arms']['EC'][i].update(text='right', token_ids=[3], answered=True)
                R.save(p, g)
            ctx = fixture.context(); legacy = fixture.legacy()
            fixture.seed(ctx, legacy, omit=lambda slot, cell, axis: int(cell['pair_id'][1:]) >= 3)
            report = R.plan(ctx, legacy)[-1]
            self.assertGreaterEqual(report['payment_scope']['Row4_missing_key_upper_bound'], 60)
            self.assertFalse(report['payment_scope']['allowed'])

    def test_m1_sender_whitelists_row4_and_preserves_failed_attempt_receipt(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = Fixture(Path(path), m1=True); ctx = fixture.context(); legacy = fixture.legacy()
            cells, all_rows = fixture.seed(ctx, legacy)
            allowed = {h for h, c in cells.items() if c['pair_id'] in ('t3', 'f3')}
            # A present but unreadable protected first-judge reply must not be
            # reasked by the old sender while Row4 is being filled.
            protected = next(c for c in cells.values() if c['pair_id'] == 't0' and c['prediction'] == 'right')
            unreadable_key = legacy.engines[0].request_keys(protected)[0]
            for row in all_rows[0]:
                if row['key'] == unreadable_key:
                    row['answer'] = 'unparsed'
            for slot, engine in enumerate(legacy.engines):
                keys = {k for h in allowed for k in engine.request_keys(cells[h])}
                (fixture.old / engine.cache_name).write_text(''.join(json.dumps(r) + '\n' for r in all_rows[slot] if r['key'] not in keys))
            fixture.args.permit_paid = True; fixture.args.key_file = 'nonexistent-key-path'
            attempts = []
            def sender(command, **kwargs):
                slot = ctx.configs.index(Path(command[command.index('--config') + 1]))
                self.assertEqual(command[command.index('--tries') + 1], '1')
                self.assertEqual(command[command.index('--asks') + 1], '2')
                whitelist = set(R.read(command[command.index('--only-inputs') + 1]))
                self.assertTrue(whitelist <= allowed)
                self.assertFalse(Path(command[command.index('--key-file') + 1]).exists())
                attempts.append(slot)
                receipt = ctx.judge_root / 'receipts' / (ctx.batch + '__fill__' + ctx.configs[slot].stem + '.json')
                R.save(receipt, {'synthetic': True, 'attempt': len(attempts), 'credits_reported': 1.})
                if len(attempts) == 1:
                    return SimpleNamespace(returncode=1)
                engine = legacy.engines[slot]
                keys = {k for h in whitelist for k in engine.request_keys(cells[h])}
                engine.write_cache(ctx.judge_root / 'cache/_fill' / str(slot), [r for r in all_rows[slot] if r['key'] in keys], [])
                return SimpleNamespace(returncode=0)
            with patch.dict(os.environ, {'SEL_NO_PAY': '0'}):
                with self.assertRaisesRegex(ValueError, 'preserved'):
                    R.fill(ctx, legacy, fixture.args, sender)
                R.fill(ctx, legacy, fixture.args, sender)
            snapshots = list((ctx.private / 'sender_receipts').glob('judge1_*.json'))
            self.assertEqual(len(snapshots), 2)
            self.assertEqual(sum(R.read(p)['credits_reported'] for p in snapshots), 2.)
            billed = R.billing(ctx)
            self.assertEqual(billed['judges'][0]['credits_reported'], 2.)
            self.assertEqual(billed['own_failed_sender_attempts'], 1)
            self.assertNotIn(str(ctx.root), json.dumps(billed))
            self.assertEqual(R.plan(ctx, legacy)[-1]['missing_requests'], [0, 0, 0])
            R.score(ctx, legacy)


if __name__ == '__main__':
    unittest.main()
