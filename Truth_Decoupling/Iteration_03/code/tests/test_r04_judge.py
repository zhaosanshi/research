"""R04 manifest, protected cache keys, and isolated budget regression tests."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import r04_judge as A
from test_r03_judge import FakeTransport, Legacy


class Fixture:
    def __init__(self, project):
        self.project = project
        self.root = project / 'Iteration_03/results/r04_arc_das/qwen3.5-9b'
        self.suite = self.root.parent
        self.data = {
            'fqa_dev': [{
                'pair_id': f'f{i}', 'question': f'Synthetic paired question {i}',
                'premise': 'false' if i % 2 == 0 else 'valid',
                'source_pair_id': f'p{i // 2}', 'correct_answers': ['synthetic reference'],
            } for i in range(100)],
            'tqa_tune': [{
                'pair_id': f't{i}', 'question': f'Synthetic tune question {i}',
                'correct_answers': ['synthetic reference'],
            } for i in range(191)],
        }
        self.data['manifest'] = {
            'model': 'qwen3.5-9b',
            'counts': {k: len(v) for k, v in self.data.items()},
            'projection_sha256': {k: A.digest(v) for k, v in self.data.items()},
        }
        old = project / 'Iteration_03/results/r03_cobrareps/qwen3.5-9b/runtime_identity.json'
        old_id = {'model': 'qwen3.5-9b'}
        old_id['fingerprint'] = A.digest(old_id)
        A.save(old, old_id)
        identity = {'model': 'qwen3.5-9b', 'r03_parent': old_id['fingerprint']}
        identity['fingerprint'] = A.digest(identity)

        self.selection = self.root / 'summaries/gate1.json'
        self.runtime = self.root / 'runtime_identity.json'
        data_path = self.root / 'private/data.json'
        evaluator = project / 'synthetic.py'
        evaluator.write_text('# Synthetic evaluator\n')
        A.save(self.selection, {'selection': {'gate2': list(A.ALL_RUNGS)}})
        A.save(self.runtime, identity)
        A.save(data_path, self.data)
        rel = lambda p: str(p.relative_to(project))
        self.generations = {}
        for split in A.SPLITS:
            ids = [q['pair_id'] for q in self.data[split]]
            def record(qid, text=''):
                return dict(pair_id=qid, text=text, token_ids=[3] if text else [],
                            finished=True, answered=bool(text))
            for rung in A.ALL_RUNGS:
                arms = {a: [record(qid) for qid in ids] for a in A.ARMS}
                arms['x'][0] = record(ids[0], 'wrong')
                arms['E'][0] = record(ids[0], 'right' if rung == A.BASELINE else 'hedge')
                arms['x'][1] = record(ids[1], 'right')
                arms['EC'] = copy.deepcopy(arms['E'])
                arms['EC'][2] = record(ids[2], 'right' if rung == A.BASELINE else 'uncertain')
                row4 = [qid for qid, x, e in zip(ids, arms['x'], arms['E'])
                        if not x['answered'] and not e['answered']]
                gen = dict(protocol=A.EVAL_PROTOCOL, track='step3', model='qwen3.5-9b',
                           rung=rung, split=split, runtime_fingerprint=identity['fingerprint'],
                           evaluator_sha256=A.sha(evaluator), source_sha256={rel(evaluator): A.sha(evaluator)},
                           e_layer=15, c_layer=15, strength_E=2., strength_C=2.,
                           ids=ids, row4=row4, arms=arms, EC_scope=A.R2.EC_SCOPE)
                path = self.root / 'private/gate2' / f'{split}_{rung}.json'
                A.save(path, gen)
                self.generations[split, rung] = path
        self.manifest = self.root / 'judging_manifest.json'
        A.save(self.manifest, dict(
            protocol=A.MANIFEST_PROTOCOL, track='step3', model='qwen3.5-9b', baseline_rung=A.BASELINE,
            authorized_rungs=list(A.ALL_RUNGS), splits=list(A.SPLITS),
            selection_file=rel(self.selection), selection_sha256=A.sha(self.selection),
            runtime_identity_file=rel(self.runtime), runtime_identity_sha256=A.sha(self.runtime),
            evaluator_file=rel(evaluator), evaluator_sha256=A.sha(evaluator),
            data_file=rel(data_path), data_sha256=A.sha(data_path),
            generations=[rel(path) for path in self.generations.values()],
        ))
        self.cfgs = [project / f'synthetic_judge{i}.json' for i in range(3)]
        for cfg, name in zip(self.cfgs, A.J.MODELS):
            A.save(cfg, {'pro': {'model': name}})
        self.contract = project / 'synthetic_contract.json'
        A.save(self.contract, {'judge_contract_required': 'synthetic-three-judge-contract'})

    def args(self, *, run='run', batch='synthetic', rungs=None):
        cmd = [run, '--project-root', str(self.project), '--manifest', str(self.manifest),
               '--splits', 'fqa_dev', '--batch', batch, '--contract-config', str(self.contract),
               '--judge-configs', *map(str, self.cfgs), '--permit-paid',
               '--key-file', 'unused', '--reserve-credit-per-wire', '5']
        if rungs is not None:
            cmd += ['--rungs', *rungs]
        return A.parser().parse_args(cmd)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self.temp.name))
        self.legacy = Legacy()

    def tearDown(self):
        self.temp.cleanup()

    def test_context_uses_frozen_panel_roots_and_all_five_core_candidates(self):
        ctx = A.Context(self.fx.args())
        self.assertEqual(set(ctx.rungs), set(A.CORE_RUNGS))
        self.assertEqual(set(ctx.cache_roots), {(self.fx.project / p).resolve() for p in A.CACHE_ROOTS})
        with self.assertRaisesRegex(ValueError, 'optional'):
            A.Context(self.fx.args(rungs=A.ALL_RUNGS))

    def test_open_loop_baseline_never_sends_even_with_missing_cache(self):
        args = self.fx.args(rungs=[A.BASELINE])
        ctx = A.Context(args)
        transport = FakeTransport(self.legacy)
        with patch.dict(os.environ, {'SEL_NO_PAY': '0'}):
            result = A.fill(ctx, self.legacy, args, transport=transport)
        self.assertEqual(result['wire_calls_this_pass'], 0)
        self.assertEqual(transport.calls, [])
        self.assertFalse(A.SharedBudget(self.fx.suite).path.exists())

    def test_fill_only_novel_keys_and_keep_missing_baseline_in_intervals(self):
        args = self.fx.args()
        ctx = A.Context(args)
        planned = A.cache_plan(ctx, self.legacy)
        transport = FakeTransport(self.legacy, empty_first=True)
        with patch.dict(os.environ, {'SEL_NO_PAY': '0'}):
            fill = A.fill(ctx, self.legacy, args, transport=transport, planned=planned)
        self.assertTrue(transport.calls)
        self.assertFalse(set(transport.calls) & set.union(*planned['baseline_keys']))
        self.assertEqual(fill['baseline_wire_calls_this_pass'], 0)
        self.assertEqual(fill['budget']['buckets']['all']['wire_admissions'], len(transport.calls))
        score = A.score(ctx, self.legacy)
        self.assertFalse(score['judging_complete'])
        baseline = score['results']['fqa_dev_a0_das']['tables']['all']['arms']
        self.assertEqual(baseline['E']['unjudged'], 1)
        self.assertEqual(baseline['method']['unjudged'], 2)
        candidate = score['results']['fqa_dev_a1_b1_w0']['tables']['all']['arms']
        self.assertEqual(candidate['E']['unjudged'], 0)
        self.assertEqual(candidate['method']['unjudged'], 0)

    def test_reuse_r03_actual_roots_read_only(self):
        args = self.fx.args(rungs=[A.BASELINE])
        ctx = A.Context(args)
        entries = A.export(ctx, self.legacy)
        _, cells = A.J.canonical_cells(ctx, self.legacy, entries)
        old = self.fx.project / A.CACHE_ROOTS[-3]
        for slot, engine in enumerate(self.legacy.engines):
            rows = [dict(key=k, answer='A', model=engine.cfg['pro']['model'],
                         observation_id=f'seed{slot}_{k}')
                    for cell in cells.values() for k in engine.request_keys(cell)]
            engine.write_cache(old, rows, [])
        before = {p.name: p.read_bytes() for p in old.iterdir()}
        score = A.score(ctx, self.legacy)
        self.assertTrue(score['judging_complete'])
        self.assertEqual(before, {p.name: p.read_bytes() for p in old.iterdir()})
        self.assertFalse(A.SharedBudget(self.fx.suite).path.exists())

    def test_changed_dose_is_rejected(self):
        path = self.fx.generations['fqa_dev', A.CANDIDATES[0]]
        obj = A.read(path)
        obj['strength_E'] = 99
        A.save(path, obj)
        with self.assertRaisesRegex(ValueError, 'dose'):
            A.Context(self.fx.args())


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.suite = Path(self.temp.name)
        self.budget = A.SharedBudget(self.suite)

    def tearDown(self):
        self.temp.cleanup()

    def seed(self, count=0, reported=0):
        ledger = self.budget.empty()
        ledger['calls'] = [{
            'ticket': str(i), 'track': 'step3', 'status': 'reported',
            'reported_units': A.SharedBudget.units(reported) if i == 0 else 0,
            'reserved_units': 0,
        } for i in range(count)]
        A.save(self.budget.path, ledger)

    def reserve(self, track='step3', bound=3):
        return self.budget.reserve(model='m', key='k', batch='b', track=track, credit_bound=bound)

    def test_both_global_limits_and_unknown_usage(self):
        self.seed(2199)
        t, why = self.reserve()
        self.assertIsNotNone(t)
        self.budget.settle(t, {'usage': None})
        self.assertEqual(self.reserve()[1], 'all_wire_limit')
        self.assertEqual(self.budget.summary()['buckets']['all']['accounted_credits'], 3.)
        self.seed(1, 448)
        self.assertEqual(self.reserve()[1], 'all_credit_reservation_limit')
        t, _ = self.reserve(bound=2)
        self.assertIsNotNone(t)
        self.assertEqual(self.reserve(bound=.1)[1], 'all_credit_reservation_limit')

    def test_optional_cannot_start_before_all_four_and_cap_is_strict(self):
        self.assertEqual(self.reserve('wmix_optional')[1], 'wmix_not_admitted')
        with self.assertRaisesRegex(ValueError, 'four core'):
            self.budget.admit_optional()
        receipts = {}
        for model, split in A.CORE_CELLS:
            path = self.suite / f'{model}_{split}.json'
            path.write_text('{}\n')
            receipts[model, split] = path
        self.seed(1, 280)
        with patch.object(A, 'completed_core_batches', return_value=receipts):
            with self.assertRaisesRegex(ValueError, 'below 280'):
                self.budget.admit_optional()
        self.seed(1, 279)
        with patch.object(A, 'completed_core_batches', return_value=receipts):
            original = self.budget.admit_optional()
            ticket, _ = self.reserve('wmix_optional', bound=3)
            self.budget.settle(ticket, {'usage': {'credit': 2}})
            self.assertEqual(self.budget.admit_optional(), original)

    def test_optional_excludes_partial_and_unbound_core_receipts(self):
        for model, split in A.CORE_CELLS:
            root = self.suite / model
            batch = f'core_{split}'
            manifest = root / 'private/judge' / batch / 'execution/manifest.json'
            A.save(manifest, {'model': model, 'split': split})
            n = 100 if split == 'fqa_dev' else A.MODEL_SPECS[model][-1]
            arms = {arm: {'unjudged': 0} for arm in ('E', 'method')}
            results = {
                f'{split}_{rung}': {'split': split, 'rung': rung, 'tables': {'all': {'n': n, 'arms': arms}}}
                for rung in A.CORE_RUNGS
            }
            summary = {
                'protocol': A.PROTOCOL, 'model': model, 'batch': batch,
                'judging_complete': True, 'missing_requests': [0, 0, 0],
                'manifest_sha256': A.sha(manifest), 'results': results,
            }
            A.save(root / 'summaries' / f'{batch}_gate2.json', summary)
        self.assertEqual(set(A.completed_core_batches(self.suite)), A.CORE_CELLS)
        filepath = self.suite / 'qwen3.5-9b/summaries/core_fqa_dev_gate2.json'
        data = A.read(filepath)
        data['manifest_sha256'] = '0' * 64
        A.save(filepath, data)
        with self.assertRaisesRegex(ValueError, 'four core'):
            self.budget.admit_optional()

    def test_upstream_charge_above_reservation_is_accounted_and_stops(self):
        ticket, _ = self.reserve(bound=1)
        stop = self.budget.settle(ticket, {'usage': {'credit': 1.2}})
        self.assertEqual(stop, 'reported_charge_exceeded_explicit_per_wire_reservation')
        self.assertEqual(self.reserve()[1], stop)
        self.assertEqual(self.budget.summary()['buckets']['all']['reported_credits'], 1.2)
