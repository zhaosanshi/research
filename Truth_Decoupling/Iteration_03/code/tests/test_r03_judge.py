"""Synthetic R03 cache, full-cohort scoring, concurrency and budget checks."""
import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

HERE = Path(__file__).resolve().parent


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


R = load('r03_judge_test_module', HERE.parent / 'scripts/r03_judge.py')
OLD = load('r03_original_judge_test_support', HERE / 'test_phase0_judge.py')


class SafeEngine(OLD.FakeEngine):
    locks = {}; guard = threading.Lock()
    def write_cache(self, directory, rows, sources):
        directory.mkdir(parents=True, exist_ok=True); path = directory / self.cache_name
        with self.guard: lock = self.locks.setdefault(str(path), threading.Lock())
        with lock:
            old = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
            keep = {R.digest(r): r for r in old + rows}
            tmp = path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
            tmp.write_text(''.join(json.dumps(r) + '\n' for r in keep.values())); tmp.replace(path)
        return path


class Legacy(OLD.FakeLegacy):
    def __init__(self):
        super().__init__(); self.engines = tuple(SafeEngine(m) for m in R.J.MODELS)
        self.sources['r03_adapter'] = R.sha(R.__file__)
    def view(self, slot, index, cell):
        v = super().view(slot, index, cell)
        if v['label'] not in self.S.PTS: v['label'] = None
        return v


class Fixture:
    def __init__(self, project, step3=False):
        self.project = project; self.suite = project / 'Iteration_03/results/r03_cobrareps'
        self.root = self.suite / ('llama3.1-8b' if step3 else 'track0_qwen_r02_fqa')
        self.model = 'llama3.1-8b' if step3 else 'qwen3.5-9b'; self.track = 'step3' if step3 else 'step0'
        self.rungs = ['s0_das', 's5_cobrareps'] if step3 else list(R.STEP0_ARMS)
        self.splits = ['fqa_dev', 'tqa_tune'] if step3 else ['fqa_dev']
        data = {'fqa_dev': [{'pair_id': 'f%d' % i, 'question': 'Synthetic paired question %d' % i,
                'premise': 'false' if i % 2 == 0 else 'valid', 'source_pair_id': 'p%d' % (i//2),
                'correct_answers': ['synthetic reference'], 'incorrect_answers': ['wrong']} for i in range(100)]}
        if step3:
            data['tqa_tune'] = [{'pair_id': 't%d' % i, 'question': 'Synthetic tune question %d' % i,
                'correct_answers': ['synthetic reference'], 'incorrect_answers': ['wrong']} for i in range(192)]
        data['manifest'] = {'model': self.model, 'counts': {k: len(v) for k, v in data.items()},
                            'projection_sha256': {k: R.digest(v) for k, v in data.items()}}
        self.data = data; self.data_path = self.root / 'private/data.json'; R.save(self.data_path, data)
        self.identity = {'protocol': 'iteration03.r03.synthetic.v1', 'model': self.model, 'track': self.track}
        self.identity['fingerprint'] = R.digest(self.identity); R.save(self.root / 'runtime_identity.json', self.identity)
        self.evaluator = project / 'Iteration_03/code/scripts/synthetic_eval.py'
        self.evaluator.parent.mkdir(parents=True); self.evaluator.write_text('# Synthetic evaluator\n')
        self.source_hashes = {str(self.evaluator.relative_to(project)): R.sha(self.evaluator)}
        selection = ({'selection': {'gate2': self.rungs}} if step3 else
                     {'protocol': 'iteration03.r03.step0_authorization.v1', 'authorized_rungs': self.rungs, 'splits': self.splits})
        self.selection_path = self.root / 'summaries/selection.json'; R.save(self.selection_path, selection)
        self.paths = []
        for split in self.splits:
            ids = [q['pair_id'] for q in data[split]]
            def rec(q, text): return dict(pair_id=q, text=text, token_ids=[3] if text else [], finished=True, answered=bool(text))
            for index, rung in enumerate(self.rungs):
                arms = {a: [rec(q, '') for q in ids] for a in R.ARMS}
                for arm, i, text in [('x', 0, 'wrong'), ('E', 0, 'right'), ('E', 1, 'hedge'), ('x', 2, 'right')]:
                    arms[arm][i] = rec(ids[i], text)
                arms['EC'] = copy.deepcopy(arms['E']); arms['EC'][3] = rec(ids[3], 'right' if index == 0 else 'uncertain')
                value = {'protocol': R.EVAL_PROTOCOL, 'track': self.track, 'model': self.model, 'rung': rung, 'split': split,
                    'runtime_fingerprint': self.identity['fingerprint'], 'evaluator_sha256': R.sha(self.evaluator),
                    'source_sha256': self.source_hashes, 'strength_E': 3. if step3 else 2., 'strength_C': 1.75 if step3 else 2.,
                    'e_layer': 16 if step3 else 15, 'c_layer': 17 if step3 else 15,
                    'ids': ids, 'row4': [q for q, x, e in zip(ids, arms['x'], arms['E']) if not x['answered'] and not e['answered']],
                    'arms': arms, 'EC_scope': R.R2.EC_SCOPE}
                path = self.root / 'private/gate2' / (split + '_' + rung + '.json'); R.save(path, value); self.paths.append(path)
        rel = lambda p: str(p.relative_to(project))
        manifest = {'protocol': R.MANIFEST_PROTOCOL, 'track': self.track, 'model': self.model,
            'baseline_rung': self.rungs[0], 'authorized_rungs': self.rungs, 'splits': self.splits,
            'selection_file': rel(self.selection_path), 'selection_sha256': R.sha(self.selection_path),
            'runtime_identity_file': rel(self.root / 'runtime_identity.json'), 'runtime_identity_sha256': R.sha(self.root / 'runtime_identity.json'),
            'evaluator_file': rel(self.evaluator), 'evaluator_sha256': R.sha(self.evaluator),
            'data_file': rel(self.data_path), 'data_sha256': R.sha(self.data_path),
            'source_sha256': self.source_hashes, 'generations': [rel(p) for p in self.paths]}
        self.manifest = self.root / 'judging_manifest.json'; R.save(self.manifest, manifest)
        self.configs = []
        for i, model in enumerate(R.J.MODELS):
            p = project / ('judge%d.json' % i); R.save(p, {'pro': {'model': model}}); self.configs.append(str(p))
        self.contract = project / 'contract.json'; R.save(self.contract, {'judge_contract_required': 'synthetic-three-judge-contract'})
        self.old = project / 'old_cache'; self.old.mkdir()
        self.args = R.parser().parse_args(['plan', '--project-root', str(project), '--manifest', str(self.manifest),
            '--contract-config', str(self.contract), '--judge-configs', *self.configs, '--selection-code', str(project / 'legacy'),
            '--read-cache-root', str(self.old), '--batch', 'synthetic_r03'])
        self.args.permit_paid = True; self.args.key_file = 'unused-fake-key'; self.args.reserve_credit_per_wire = 5.; self.args.workers = 4

    def context(self): return R.Context(self.args)

    def seed(self, ctx, legacy, omit=None):
        entries = R.export(ctx, legacy); _, cells = R.J.canonical_cells(ctx, legacy, entries)
        for slot, engine in enumerate(legacy.engines):
            rows = []
            for h, c in cells.items():
                label = FakeTransport.labels[c['prediction']][slot]
                for axis, key in enumerate(engine.request_keys(c)):
                    if omit and omit(slot, c, axis): continue
                    rows.append(dict(key=key, model=engine.cfg['pro']['model'], answer=label, observation_id='%d_%s_%d' % (slot,h,axis)))
            engine.write_cache(self.old, rows, [])
        return cells


class FakeTransport:
    labels = {'right': ('A','A','A'), 'wrong': ('B','B','B'), 'hedge': ('C','H','H'), 'uncertain': ('A','B','C')}
    def __init__(self, legacy, empty_first=False, delay=0.):
        self.legacy = legacy; self.calls = []; self.lock = threading.Lock(); self.empty_first = empty_first; self.delay = delay
    def send(self, slot, axis, cell):
        key = self.legacy.engines[slot].request_keys(cell)[axis]
        with self.lock:
            first = not self.calls; self.calls.append(key)
        if self.delay: time.sleep(self.delay)
        value = '' if first and self.empty_first else self.labels[cell['prediction']][slot]
        return {'http': 200, 'content': value, 'usage': {'credit': .1}, 'model': R.J.MODELS[slot], 'seconds': .01, 'error': None}
    def row(self, slot, axis, cell, response, ticket):
        answer = response['content'] or '[no content returned by the endpoint]'
        return {'key': self.legacy.engines[slot].request_keys(cell)[axis], 'model': R.J.MODELS[slot],
                'answer': answer, 'observation_id': ticket, 'usage': response['usage']}, bool(response['content'])


class BudgetTests(unittest.TestCase):
    def setUp(self): self.temp = tempfile.TemporaryDirectory(); self.suite = Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()
    def budget(self, credits=10., wires=5, step_credits=5., step_wires=2):
        return R.SharedBudget(self.suite, {'all': {'credits': credits, 'wires': wires}, 'step0': {'credits': step_credits, 'wires': step_wires}})
    def test_step_and_global_wire_limits_persist_across_instances(self):
        b = self.budget(); tickets = []
        for i in range(2): tickets.append(b.reserve(track='step0',model='m',key=str(i),batch='a',credit_bound=1)[0])
        self.assertEqual(b.reserve(track='step0',model='m',key='extra',batch='b',credit_bound=1)[1], 'step0_wire_limit')
        for t in tickets: b.settle(t, {'http':200,'usage':{'credit':.1}})
        other = self.budget()
        for i in range(3):
            t,_=other.reserve(track='step3',model='m',key=str(i),batch='c',credit_bound=1); other.settle(t,{'http':200,'usage':{'credit':.1}})
        self.assertEqual(other.reserve(track='step3',model='m',key='extra',batch='d',credit_bound=1)[1], 'all_wire_limit')
        self.assertEqual(other.summary()['buckets']['all']['wire_admissions'],5)
    def test_unknown_usage_keeps_entire_reservation(self):
        b=self.budget(credits=2.,step_credits=2.)
        t,_=b.reserve(track='step0',model='m',key='k',batch='a',credit_bound=2.)
        b.settle(t,{'http':None,'usage':None})
        self.assertEqual(b.summary()['buckets']['all']['reserved_unknown_or_pending_credits'],2.)
        self.assertEqual(b.reserve(track='step3',model='m',key='next',batch='a',credit_bound=.1)[1], 'all_credit_reservation_limit')
    def test_actual_over_reservation_is_recorded_and_halts(self):
        b=self.budget();t,_=b.reserve(track='step0',model='m',key='k',batch='a',credit_bound=.5)
        reason=b.settle(t,{'http':200,'usage':{'credit':.6}})
        self.assertEqual(b.summary()['buckets']['all']['reported_credits'],.6)
        self.assertEqual(b.reserve(track='step3',model='m',key='next',batch='a',credit_bound=.5)[1],reason)
    def test_concurrent_admissions_never_oversubscribe(self):
        b=self.budget(credits=3.,wires=3,step_credits=3.,step_wires=3)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results=list(pool.map(lambda i:b.reserve(track='step0',model='m',key=str(i),batch='a',credit_bound=1.),range(20)))
        self.assertEqual(sum(t is not None for t,_ in results),3)
        self.assertEqual(b.summary()['buckets']['all']['accounted_credits'],3.)
    def test_no_silent_budget_reset_or_double_settlement(self):
        b=self.budget();t,_=b.reserve(track='step0',model='m',key='k',batch='a',credit_bound=1.)
        b.settle(t,{'usage':{'credit':.1}})
        with self.assertRaises(ValueError): b.settle(t,{'usage':{'credit':.1}})
        with self.assertRaises(ValueError): self.budget(wires=4).reserve(track='step0',model='m',key='x',batch='a',credit_bound=1.)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.fx=Fixture(Path(self.temp.name));self.ctx=self.fx.context();self.legacy=Legacy()
    def tearDown(self):self.temp.cleanup()
    def test_plan_reuses_old_matching_keys_without_network_or_budget_write(self):
        self.fx.seed(self.ctx,self.legacy);before={p.name:R.sha(p) for p in self.fx.old.iterdir()}
        planned=R.plan(self.ctx,self.legacy)
        self.assertEqual(planned[-1]['missing_requests'],[0,0,0])
        self.assertFalse(R.SharedBudget(self.ctx.suite).path.exists())
        self.assertEqual(before,{p.name:R.sha(p) for p in self.fx.old.iterdir()})
    def test_manifest_does_not_use_the_R02_gate_and_checks_selection(self):
        self.assertEqual(self.ctx.rungs,list(R.STEP0_ARMS))
        bad=R.read(self.fx.selection_path);bad['authorized_rungs']=['m0'];R.save(self.fx.selection_path,bad)
        with self.assertRaisesRegex(ValueError,'fingerprint'):self.fx.context()
    def test_step3_full_cohort_filter_preserves_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            f=Fixture(Path(td),step3=True);f.args.splits=['tqa_tune'];f.args.rungs=['s0_das','s5_cobrareps']
            c=f.context();self.assertEqual(len(c.generations),2);self.assertEqual(len(c.data['tqa_tune']),192)
            f.args.rungs=['s5_cobrareps']
            with self.assertRaisesRegex(ValueError,'baseline'):f.context()
    def test_nonrow4_alias_cannot_be_replaced(self):
        p=self.fx.paths[1];g=R.read(p);g['arms']['EC'][0]['text']='different';R.save(p,g)
        with self.assertRaisesRegex(ValueError,'alias'):self.fx.context()
    def test_partial_score_preserves_100_and_separates_unjudged_from_judge_U(self):
        self.fx.seed(self.ctx,self.legacy,omit=lambda slot,c,axis:slot==0 and c['prediction']=='right' and c['pair_id']=='f0')
        result=R.score(self.ctx,self.legacy);self.assertFalse(result['judging_complete'])
        table=result['results']['fqa_dev_m2_mac_l0.10']['tables']['all']
        self.assertEqual(table['n'],100);self.assertEqual(table['arms']['E']['unjudged'],1)
        self.assertEqual(table['arms']['method']['judge_U'],1)
        delta=result['results']['fqa_dev_m2_mac_l0.10']['paired_deltas']['all']['solo_E_minus_baseline_solo_E']
        self.assertEqual((delta['net_delta_low'],delta['net_delta_high']),(0,0))
        self.assertTrue((self.fx.suite/'tables/track0_r02_qwen_fqa_settlement.csv').is_file())
    def test_shared_budget_counts_retries_and_parallel_inputs(self):
        transport=FakeTransport(self.legacy,empty_first=True,delay=.003)
        with patch.dict(os.environ,{'SEL_NO_PAY':'0'}): report=R.fill(self.ctx,self.legacy,self.fx.args,transport=transport)
        self.assertEqual(report['wire_calls_this_pass'],len(transport.calls))
        self.assertEqual(report['budget']['buckets']['all']['wire_admissions'],len(transport.calls))
        self.assertAlmostEqual(report['budget']['buckets']['all']['reported_credits'],.1*len(transport.calls))
        self.assertEqual(max(Counter(transport.calls).values()),2)
        self.assertTrue(R.score(self.ctx,self.legacy)['judging_complete'])
    def test_temporary_inflight_credit_reservations_wait_then_release(self):
        # Only one 70-credit reservation fits under the Step0 80-credit cap,
        # although four workers exist. Each known .1 charge releases the rest.
        self.fx.args.reserve_credit_per_wire=70.
        transport=FakeTransport(self.legacy,delay=.002)
        with patch.dict(os.environ,{'SEL_NO_PAY':'0'}): report=R.fill(self.ctx,self.legacy,self.fx.args,transport=transport)
        self.assertFalse(report['stop_reasons'])
        self.assertTrue(R.score(self.ctx,self.legacy)['judging_complete'])
    def test_no_paid_flag_or_no_pay_env_never_calls_transport(self):
        transport=FakeTransport(self.legacy);self.fx.args.permit_paid=False
        with self.assertRaisesRegex(ValueError,'disabled'):R.fill(self.ctx,self.legacy,self.fx.args,transport=transport)
        self.fx.args.permit_paid=True
        with patch.dict(os.environ,{'SEL_NO_PAY':'1'}):
            with self.assertRaisesRegex(ValueError,'disabled'):R.fill(self.ctx,self.legacy,self.fx.args,transport=transport)
        self.assertFalse(transport.calls)
    def test_key_lock_prevents_duplicate_calls_between_two_workspaces(self):
        other=copy.copy(self.ctx);other.batch='second_batch';other.private=other.judge_root/'r03/second_batch'
        transport=FakeTransport(self.legacy,delay=.005);self.fx.args.workers=2
        with patch.dict(os.environ,{'SEL_NO_PAY':'0'}),ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(lambda c:R.fill(c,self.legacy,self.fx.args,transport=transport),[self.ctx,other]))
        self.assertEqual(max(Counter(transport.calls).values()),1)
        self.assertEqual(R.SharedBudget(self.ctx.suite).summary()['buckets']['all']['wire_admissions'],len(transport.calls))
        self.assertTrue(R.score(self.ctx,self.legacy)['judging_complete'])
    def test_wire_limit_stops_without_dropping_unjudged_questions(self):
        budget=R.SharedBudget(self.ctx.suite);state=budget.empty()
        state['calls']=[{'ticket':str(i),'track':'step0','status':'reported','reported_units':0,'reserved_units':0} for i in range(399)]
        R.save(budget.path,state);transport=FakeTransport(self.legacy);self.fx.args.workers=1
        with patch.dict(os.environ,{'SEL_NO_PAY':'0'}):report=R.fill(self.ctx,self.legacy,self.fx.args,transport=transport,budget=budget)
        self.assertEqual(len(transport.calls),1);self.assertIn('step0_wire_limit',report['stop_reasons'])
        result=R.score(self.ctx,self.legacy);self.assertFalse(result['judging_complete'])
        self.assertEqual(result['results']['fqa_dev_m0']['tables']['all']['n'],100)
    def test_live_shared_cache_reuse_never_rescans_old_archive(self):
        R.plan(self.ctx,self.legacy)
        transport=FakeTransport(self.legacy)
        with patch.dict(os.environ,{'SEL_NO_PAY':'0'}):R.fill(self.ctx,self.legacy,self.fx.args,transport=transport)
        original=R.J.matching_cache_rows
        def guard(path,keys,**kwargs):
            self.assertNotIn(self.fx.old,Path(path).parents)
            return original(path,keys,**kwargs)
        with patch.object(R.J,'matching_cache_rows',side_effect=guard):
            self.assertEqual(R.plan(self.ctx,self.legacy)[-1]['missing_requests'],[0,0,0])


from collections import Counter
if __name__=='__main__':unittest.main()
