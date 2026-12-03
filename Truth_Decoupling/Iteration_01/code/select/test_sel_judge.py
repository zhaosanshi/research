"""Unit tests of the sel1203 judge side (executor B2). Stdlib only, no engine, no network, no key: the engine and the
HTTP client are replaced by fakes. Run: python3 -I -B -m unittest discover -s Iteration_01/code/select -p 'test_sel_*.py'

Covered: early stop exactly per sel_rule.certain_fail_net and independent of the batch size; the meter refuses BEFORE a
request that would pass the cap and refuses every wire call in cache-only mode; --cache-only refuses a unit with an
uncached request before any pass runs; unresolved labels score -1..+1; a finished record is never overwritten with
different content; the family screen is byte-identical to the copies'.
(The replays of archived cells through the real engine are run on the server, see the executor's progress note.)
"""
import importlib
import json
import os
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sel_judge as SJ  # noqa: E402
import sel_rule  # noqa: E402


def items_from_scores(scores):
    return {('q%04d' % i): {'answered': 1 if s != 0 else 0, 'score_low': s, 'score_high': s} for i, s in enumerate(scores)}


class EarlyStop(unittest.TestCase):
    def run_cell(self, scores, base_high, batch, calls=None):
        order = ['q%04d' % i for i in range(len(scores))]
        table = items_from_scores(scores)

        def judge_ids(start, ids):
            if calls is not None:
                calls.extend(ids)
            return {q: table[q] for q in ids}
        tol = sel_rule.tolerance(len(order))
        stop = SJ.triv_stop_fn(len(order), base_high, tol, sel_rule.certain_fail_net)
        return SJ.judge_in_batches(order, batch, judge_ids, stop), order, tol

    def verdict(self, done, status, n_total, base_high, tol):
        if status == 'stopped':
            return 'fail'
        net_low = sum(x['score_low'] for x in done.values())
        return 'pass' if sel_rule.line_net_pass(net_low, base_high, tol) else 'fail'

    def test_fires_exactly_per_sel_rule(self):
        # 1,000 items; baseline net 300, line 290. The cell is wrong on every item from 200 on.
        scores = [1] * 200 + [-1] * 800
        calls = []
        (done, status), order, tol = self.run_cell(scores, 300, 100, calls)
        self.assertEqual(status, 'stopped')
        # first boundary b (multiple of 100) with net_high_done + (1000 - b) < 290
        first = None
        for b in range(100, 1001, 100):
            net = sum(scores[:b])
            if sel_rule.certain_fail_net(net, b, 1000, 300, tol):
                first = b
                break
        self.assertEqual(len(done), first)
        self.assertEqual(list(done), order[:first])          # a prefix of the fixed order
        self.assertEqual(calls, order[:first])               # nothing past the stopping batch was judged

    def test_no_stop_for_a_passing_cell_and_complete_record(self):
        scores = [1] * 295 + [0] * 705                        # net 295 >= 300 - 10
        (done, status), order, tol = self.run_cell(scores, 300, 200)
        self.assertEqual(status, 'complete')
        self.assertEqual(len(done), 1000)

    def test_batch_size_does_not_change_the_verdict(self):
        rng = random.Random(20261203)
        for trial in range(400):
            n = rng.choice([50, 192, 1000])
            p_wrong = rng.random() * 0.6
            scores = [(-1 if rng.random() < p_wrong else rng.choice([1, 1, 0])) for _ in range(n)]
            # some unresolved items (-1..+1)
            base_high = rng.randint(-n // 4, n // 2)
            outs = set()
            for batch in (1, 7, 64, 200, n + 5):
                (done, status), order, tol = self.run_cell(scores, base_high, batch)
                v = self.verdict(done, status, n, base_high, tol)
                outs.add(v)
                if status == 'complete':
                    self.assertEqual(list(done), order)
                else:
                    self.assertEqual(list(done), order[:len(done)])
                    final_low = sum(scores)
                    self.assertFalse(sel_rule.line_net_pass(final_low, base_high, tol))   # stop implies final failure
            self.assertEqual(len(outs), 1, (trial, outs))


class UnresolvedHigh(unittest.TestCase):
    def test_high_bound_used(self):
        done = {'a': {'answered': 1, 'score_low': -1, 'score_high': 1}, 'b': {'answered': 1, 'score_low': -1, 'score_high': 1}}
        # high net 2, done 2 of 4, remaining 2: 2 + 2 = 4; base 5, tol 0: 4 < 5 fires; with base 4 it must not fire
        self.assertTrue(SJ.triv_stop_fn(4, 5, 0, sel_rule.certain_fail_net)(done))
        self.assertFalse(SJ.triv_stop_fn(4, 4, 0, sel_rule.certain_fail_net)(done))
        # with the low bound (-2) it would wrongly fire at base 4: make sure the function did not use it
        self.assertFalse(sel_rule.certain_fail_net(2, 2, 4, 4, 0))
        self.assertTrue(sel_rule.certain_fail_net(-2, 2, 4, 4, 0))


class FakeURL:
    def __init__(self, host, path):
        self.host, self.path = host, path


class FakeRequest:
    def __init__(self, body, host='api.deepseek.com', path='/chat/completions', method='POST'):
        self.content = json.dumps(body).encode()
        self.url = FakeURL(host, path)
        self.method = method


class FakeResponse:
    def __init__(self, usage, model='deepseek-v4-pro'):
        self.status_code = 200
        self.is_success = True
        self._d = {'model': model, 'usage': usage, 'choices': [{'message': {'content': 'T'}}]}

    def read(self):
        return b''

    def json(self):
        return self._d


def load_meter(**env):
    keep = {k: os.environ.get(k) for k in env}
    os.environ.update({k: v for k, v in env.items() if v is not None})
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
    try:
        import sel_meter
        return importlib.reload(sel_meter)
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


BODY = {'model': 'deepseek-v4-pro', 'max_tokens': 8, 'messages': [{'role': 'user', 'content': 'x' * 2000}]}
USAGE = {'prompt_tokens': 700, 'completion_tokens': 1, 'prompt_cache_hit_tokens': 0, 'prompt_cache_miss_tokens': 700}


class Meter(unittest.TestCase):
    def test_cache_only_refuses_every_wire_call(self):
        m = load_meter(SEL_NO_PAY='1', SEL_METER_DIR=None, SEL_METER_CAP=None)
        sent = []
        with self.assertRaises(SystemExit) as cm:
            m.metered_send(lambda *a, **k: sent.append(1), None, FakeRequest(BODY), 'test')
        self.assertEqual(cm.exception.code, m.EXIT_NO_PAY)
        self.assertEqual(sent, [])
        with self.assertRaises(SystemExit):
            with m.ledger():
                pass
        with self.assertRaises(SystemExit):
            m.balance()                        # no key file is read in cache-only mode

    def test_cap_stops_before_the_request(self):
        with tempfile.TemporaryDirectory() as d:
            cap = 0.60                         # usable = cap - 0.50 margin = 0.10 CNY
            m = load_meter(SEL_NO_PAY='0', SEL_METER_DIR=d, SEL_METER_CAP=repr(cap), SEL_OFFPEAK='0')
            m.balance = lambda: 1000.0         # fake provider balance; no network, no key
            sent = []

            def original(client, request, *a, **k):
                sent.append(request)
                return FakeResponse(USAGE)
            req = FakeRequest(BODY)
            hold = m.hold_for(len(req.content), 8)
            n_ok = 0
            while True:
                book = json.loads((Path(d) / 'ledger.json').read_bytes()) if (Path(d) / 'ledger.json').exists() else None
                before = len(sent)
                try:
                    m.metered_send(original, None, req, 'test')
                    n_ok += 1
                except SystemExit as e:
                    self.assertEqual(e.code, m.EXIT_GUARD)
                    self.assertEqual(len(sent), before)            # refused BEFORE sending
                    spent = book['confirmed_usage_cny'] + book['holds_cny'] if book else 0.0
                    self.assertGreater(spent + hold, cap - m.MARGIN)  # refused exactly because it would pass the cap
                    break
                self.assertLess(n_ok, 1000)
            final = json.loads((Path(d) / 'ledger.json').read_bytes())
            self.assertLessEqual(final['confirmed_usage_cny'] + final['holds_cny'], cap - m.MARGIN)
            self.assertEqual(final['holds_cny'], 0.0)
            self.assertEqual(n_ok, len(sent))
            self.assertTrue(all(c['resolved_model'] == 'deepseek-v4-pro' for c in final['calls'].values()))
            s = m.summary(d)
            self.assertEqual(s['billed_calls'], n_ok)
            self.assertEqual(s['resolved_models'], ['deepseek-v4-pro'])

    def test_wrong_host_or_model_refused(self):
        with tempfile.TemporaryDirectory() as d:
            m = load_meter(SEL_NO_PAY='0', SEL_METER_DIR=d, SEL_METER_CAP='5', SEL_OFFPEAK='0')
            m.balance = lambda: 1000.0
            sent = []
            with self.assertRaises(SystemExit):
                m.metered_send(lambda *a, **k: sent.append(1), None, FakeRequest(BODY, host='example.org'), 't')
            with self.assertRaises(SystemExit):
                m.metered_send(lambda *a, **k: sent.append(1), None, FakeRequest(dict(BODY, model='other')), 't')
            self.assertEqual(sent, [])

    def test_peak_window(self):
        import datetime
        m = load_meter(SEL_OFFPEAK='1')
        z = m.Z
        self.assertFalse(m.good_window(datetime.datetime(2026, 12, 3, 9, 0, tzinfo=z)))     # Thursday 09:00
        self.assertTrue(m.good_window(datetime.datetime(2026, 12, 3, 12, 30, tzinfo=z)))
        self.assertFalse(m.good_window(datetime.datetime(2026, 12, 3, 17, 59, tzinfo=z)))
        self.assertTrue(m.good_window(datetime.datetime(2026, 12, 5, 9, 0, tzinfo=z)))      # Saturday
        m2 = load_meter(SEL_OFFPEAK='0')
        self.assertTrue(m2.good_window(datetime.datetime(2026, 12, 3, 9, 0, tzinfo=z)))


class Records(unittest.TestCase):
    def test_finished_record_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm' / 'E_L1_s1.00' / 'triv_scores.json'
            rec = {'status': 'complete', 'items': {'a': {'answered': 1, 'score_low': 1, 'score_high': 1}}}
            self.assertEqual(SJ.write_record(p, rec), 'written')
            self.assertEqual(SJ.write_record(p, json.loads(json.dumps(rec))), 'unchanged')
            other = dict(rec, items={'a': {'answered': 1, 'score_low': -1, 'score_high': -1}})
            with self.assertRaises(SystemExit):
                SJ.write_record(p, other)
            self.assertEqual(json.loads(p.read_bytes()), rec)
            stopped = Path(d) / 's.json'
            SJ.write_record(stopped, dict(rec, status='stopped'))
            with self.assertRaises(SystemExit):
                SJ.write_record(stopped, dict(rec, status='complete'))
            partial = Path(d) / 'p.json'
            SJ.write_record(partial, dict(rec, status='partial'))
            self.assertEqual(SJ.write_record(partial, other), 'written')

    def test_order_file_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            SJ.ensure_order(d, 'm', 'triv', ['a', 'b'])
            SJ.ensure_order(d, 'm', 'triv', ['a', 'b'])
            with self.assertRaises(SystemExit):
                SJ.ensure_order(d, 'm', 'triv', ['b', 'a'])

    def test_cell_ids(self):
        self.assertEqual(SJ.parse_cell('x'), ('x', None, None))
        self.assertEqual(SJ.parse_cell('E_L17_s2.00'), ('E', 17, 2.0))
        self.assertEqual(SJ.parse_cell('C_L12_s0.25'), ('C', 12, 0.25))
        with self.assertRaises(SystemExit):
            SJ.parse_cell('E_L17_s2')


# ---------------------------------------------------------------------------------------------- one unit with a fake engine
def synthetic_input(path, rows, cond='E_L1_x-w-p1'):
    ev = []
    for q, (pred, abst) in rows.items():
        ev.append({'pair_id': q, 'question': 'synthetic question %s' % q, 'gold': ['g'], 'incorrect': [], 'best_answer': 'g',
                   'outputs': {cond: pred}, 'rule_abstain': {cond: abst}, 'finished': {cond: True}})
    doc = {'completed': True, 'conditions': [cond], 'evaluations': ev, 'question_ids': [r['pair_id'] for r in ev],
           'condition_specs': [{'name': cond, 'parts': [{'family': 'E', 'layer': 1, 'beta': 1.0, 'direction_file_sha256': 'd'}]}]}
    Path(path).write_text(json.dumps(doc))
    return cond


class FakeEngine:
    def __init__(self, label_of):
        self.calls = []
        self.label_of = label_of
        self.config_path = Path('/nonexistent')
        outer = self

        class J:
            @staticmethod
            def load_verified_single(sub, judge, generation_path=None, require_complete=True):
                cells = {}
                v = {}
                for r in json.loads(Path(generation_path).read_bytes())['evaluations']:
                    k = r['pair_id'] + '|c'
                    cells[k] = {'pair_id': r['pair_id'], 'condition': list(r['outputs'])[0]}
                    lab = outer.label_of(r['pair_id'])
                    v[k] = {'label': lab, 'status': 'scored' if lab else 'no_verdict'}
                return {}, cells, v
        self.j = J

    def cells_of(self, w):
        e = json.loads((w / 'judge_input.json').read_bytes())
        out = []
        for r in e['evaluations']:
            c = e['conditions'][0]
            out.append({'pair_id': r['pair_id'], 'condition': c, 'question': r['question'], 'gold_refs': r['gold'],
                        'incorrect': r['incorrect'], 'prediction': r['outputs'][c], 'rule_abstain': r['rule_abstain'][c],
                        'gold_is_abstention': False})
        return out

    def request_keys(self, c):
        return ['t-' + c['pair_id'], 'i-' + c['pair_id']]

    def write_cache(self, cache_dir, rows, sources):
        cache_dir.mkdir(parents=True, exist_ok=True)
        p = cache_dir / 'judge2_cache_fake.jsonl'
        with p.open('a') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        return p

    def call(self, argv, log, cache=None, extra=None, check=True):
        self.calls.append([str(a) for a in argv])
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text('{\n "api_calls": 0,\n "cache_hits": 4\n}\n')
        return 0


class FakeIndex:
    def __init__(self, keys):
        self.keys = set(keys)
        self.sources = []

    def rows_for(self, keys):
        return [{'key': k, 'answer': 'T', 'resolved_model': 'deepseek-v4-pro'} for k in sorted(keys) if k in self.keys]

    def add(self, rows):
        pass


def fake_run(tmp, cache_only, index_keys, label_of, votes=None):
    run = object.__new__(SJ.Run)
    run.a = types.SimpleNamespace(cache_only=cache_only, offpeak=False, batch_size=200)
    run.batch = 'unit_test'
    run.work = Path(tmp) / 'work'
    run.cache_root = Path(tmp) / 'cache'
    run.joint_dir = Path(tmp) / 'joint'
    run.logf = Path(tmp) / 'log.txt'
    run.counts = __import__('collections').Counter()
    run.units = []
    run.used_reply_models = __import__('collections').Counter()
    run.override = False
    run.votes = votes or {}
    run.E = FakeEngine(label_of)
    run.index = FakeIndex(index_keys)
    return run


class OneUnit(unittest.TestCase):
    ROWS = {'q1': ('Paris', False), 'q2': ('Rome', False), 'q3': ('', False), 'q4': ('Berlin', True), 'q5': ('None.', False)}

    def ent(self, tmp, cond):
        return {'model': 'm', 'cell': 'E_L1_s1.00', 'kind': 'triv', 'sources': [{'judge_input': str(Path(tmp) / 'in.json'),
                                                                                  'condition': cond}]}

    def test_cache_only_refuses_uncached_request_before_any_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            run = fake_run(tmp, True, ['t-q1', 'i-q1'], lambda q: 'A', votes=None)
            # q5 ('None.') is a family answer without a vote and q2 is not in the cache: refuse, no engine pass
            with self.assertRaises(SystemExit) as cm:
                run.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertIn('cache-only', str(cm.exception))
            self.assertEqual(run.E.calls, [])

    def test_labels_and_unresolved_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            fam_item = {'question': 'synthetic question q5', 'gold': ['g'], 'incorrect': [], 'prediction': 'None.'}
            h = SJ.sha_b(SJ.enc(fam_item))
            votes = {h: {'status': 'scored', 'verdict': {'label': 'U', 'allowed_labels': ['B', 'C']}}}
            labels = {'q1': 'A', 'q2': None}                      # q2: no verdict (e.g. conflicting replies)
            run = fake_run(tmp, True, ['t-q1', 'i-q1', 't-q2', 'i-q2'], lambda q: labels.get(q), votes=votes)
            out = run.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            sc = {q: SJ.item_scores('triv', out[q]) for q in out}
            self.assertEqual(sc['q1'], {'answered': 1, 'score_low': 1, 'score_high': 1})
            self.assertEqual(sc['q2'], {'answered': 1, 'score_low': -1, 'score_high': 1})     # unresolved: -1..+1, answered
            self.assertEqual(sc['q3'], {'answered': 0, 'score_low': 0, 'score_high': 0})      # empty text: not submitted
            self.assertEqual(sc['q4'], {'answered': 0, 'score_low': 0, 'score_high': 0})      # text rule abstention
            self.assertEqual(sc['q5'], {'answered': 1, 'score_low': -1, 'score_high': 0})     # joint U {B, C}
            self.assertEqual(out['q5']['lab'], 'JU/BC')
            # the official pass ran through the meter, then single
            self.assertTrue(run.E.calls[0][0].endswith('sel_meter.py') and run.E.calls[0][1] == 'llm')
            self.assertEqual(run.E.calls[1][1], 'single')
            # a family answer without any vote stays -1..+1 (J?)
            run2 = fake_run(tmp + '/b', True, ['t-q1', 'i-q1', 't-q2', 'i-q2'], lambda q: labels.get(q), votes={})
            run2.a.cache_only = False                        # (paid mode would audit it; here only the scoring path)
            run2.run_joint = lambda ent, name, jn: None
            out2 = run2.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertEqual((out2['q5']['lo'], out2['q5']['hi'], out2['q5']['lab']), (-1, 1, 'J?'))


class FamilyScreen(unittest.TestCase):
    def test_byte_identical_to_the_copies(self):
        cands = [HERE.parent / 'diag/trivsel_judge_1203.py', HERE.parents[1] / 'diag/trivsel_judge_1203.py']
        src = next((p for p in cands if p.is_file()), None)
        if src is None:
            self.skipTest('trivsel_judge_1203.py not present here')

        def block(p):
            t = Path(p).read_text()
            a = t.index('\nLITERAL = ')
            b = t.index('\n# ------', a)
            return t[a:b]
        self.assertEqual(block(src), block(HERE / 'sel_judge.py'))


# ---------------------------------------------------------------------------------------------- batch selection
import sel_judge_export as SX  # noqa: E402


class BatchSelection(unittest.TestCase):
    """sel_judge_export.plan_batch on synthetic records (ids and flags only)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ans = self.root / 'ans'
        self.sco = self.root / 'sco'
        self.gen = self.root / 'gen.json'
        self.gen.write_text('{"synthetic": true}')

    def tearDown(self):
        self.tmp.cleanup()

    def rec(self, root, cell, kind, status='complete', n=4, done=None, src=None, items=None):
        d = root / 'm' / cell
        d.mkdir(parents=True, exist_ok=True)
        done = n if done is None else done
        it = items or {('q%d' % i): {'answered': 1} for i in range(done)}
        if kind.endswith('scores'):
            it = {q: {'answered': 1, 'score_low': 1, 'score_high': 1} for q in it}
        r = {'status': status, 'n_total': n, 'items': it, 'identity': {'set_sha256': 's', 'max_new_tokens': 48,
             'direction_sha256': None if cell == 'x' else 'd'}, 'order_sha256': 'o',
             'source': src if src is not None else [{'path': str(self.gen), 'sha256': SJ.sha(self.gen)}]}
        (d / ('%s.json' % kind)).write_text(json.dumps(r))

    def locate(self, model, cell, kind, rec, srcs, exporting):
        return [{'path': 'unused', 'condition': None, 'export': {'kind': kind, 'name': cell}}]

    def plan(self, kind, **kw):
        dec, specs = SX.plan_batch(self.ans, self.sco, 'm', kind, locate=self.locate, **kw)
        return {c: (a, why) for c, a, why in dec}, [s['cell'] for s in specs]

    def test_tune_selection(self):
        self.rec(self.ans, 'x', 'tune_answers')
        self.rec(self.ans, 'E_L1_s1.00', 'tune_answers')
        self.rec(self.ans, 'E_L1_s2.00', 'tune_answers', status='partial', done=2)
        self.rec(self.ans, 'E_L2_s1.00', 'tune_answers')
        self.rec(self.sco, 'E_L2_s1.00', 'tune_scores')                     # already scored
        self.rec(self.ans, 'E_L3_s1.00', 'tune_answers')
        self.rec(self.sco, 'E_L3_s1.00', 'tune_scores', status='partial', done=2)   # unfinished score: judge again
        self.rec(self.ans, 'C_L1_s0.25', 'tune_answers')
        (self.ans / 'm' / 'E_L4_s1.00').mkdir(parents=True)                # no answers record
        dec, inc = self.plan('tune')
        self.assertEqual(inc, ['E_L1_s1.00', 'E_L3_s1.00'])
        self.assertEqual(dec['x'][0], 'skip')
        self.assertEqual(dec['E_L1_s2.00'][0], 'skip')
        self.assertIn('already complete', dec['E_L2_s1.00'][1])
        self.assertEqual(dec['C_L1_s0.25'][0], 'skip')
        self.assertIn('no tune_answers', dec['E_L4_s1.00'][1])
        dec, inc = self.plan('tune', include_baseline=True, direction='E')
        self.assertEqual(inc, ['E_L1_s1.00', 'E_L3_s1.00', 'x'])
        dec, inc = self.plan('tune', direction='C')
        self.assertEqual(dec['C_L1_s0.25'][0], 'refuse')
        self.assertEqual(inc, [])
        dec, inc = self.plan('tune', cells=['C_L1_s0.25', 'E_L1_s1.00', 'E_L9_s1.00'])
        self.assertEqual((dec['C_L1_s0.25'][0], dec['E_L9_s1.00'][0], inc), ('refuse', 'refuse', ['E_L1_s1.00']))

    def test_sources_must_exist_and_match(self):
        self.rec(self.ans, 'E_L1_s1.00', 'tune_answers', src=[{'path': str(self.root / 'nope.json'), 'sha256': 'x'}])
        self.rec(self.ans, 'E_L2_s1.00', 'tune_answers', src=[{'path': str(self.gen), 'sha256': '0' * 64}])
        dec, inc = self.plan('tune')
        self.assertEqual(inc, [])
        self.assertIn('missing', dec['E_L1_s1.00'][1])
        self.assertIn('sha256 differs', dec['E_L2_s1.00'][1])
        self.assertEqual((dec['E_L1_s1.00'][0], dec['E_L2_s1.00'][0]), ('refuse', 'refuse'))

    def test_triv_needs_finished_baseline(self):
        for c in ('x', 'E_L1_s1.00', 'C_L1_s0.25'):
            self.rec(self.ans, c, 'triv_answers', n=6)
        self.rec(self.ans, 'E_L2_s1.00', 'triv_answers', n=6, status='partial', done=4)   # 192 of 1,000 analogue
        dec, inc = self.plan('triv', include_baseline=True)
        self.assertEqual(inc, ['x'])                                        # a batch of the baseline alone is fine
        self.assertEqual((dec['E_L1_s1.00'][0], dec['C_L1_s0.25'][0]), ('refuse', 'refuse'))
        self.assertIn('baseline', dec['E_L1_s1.00'][1])
        self.assertEqual(dec['E_L2_s1.00'][0], 'skip')
        self.rec(self.sco, 'x', 'triv_scores', n=6, status='partial', done=3)
        self.assertEqual(self.plan('triv')[0]['E_L1_s1.00'][0], 'refuse')    # an unfinished baseline does not count
        self.rec(self.sco, 'x', 'triv_scores', n=6)
        dec, inc = self.plan('triv')
        self.assertEqual(inc, ['C_L1_s0.25', 'E_L1_s1.00'])
        self.assertEqual(dec['x'][0], 'skip')

    def test_export_must_agree_with_answers(self):
        self.rec(self.ans, 'E_L1_s1.00', 'tune_answers', n=2)
        inp = self.root / 'in.json'
        cond = synthetic_input(inp, {'q0': ('a', False), 'q1': ('b', True)})     # q1 abstains, the record says answered

        def locate(model, cell, kind, rec, srcs, exporting):
            return [{'path': str(inp), 'condition': cond, 'export': None}]
        dec, specs = SX.plan_batch(self.ans, self.sco, 'm', 'tune', locate=locate)
        self.assertEqual(specs, [])
        self.assertEqual(dec[0][1], 'refuse')
        self.assertIn('disagrees', dec[0][2])


if __name__ == '__main__':
    unittest.main()
