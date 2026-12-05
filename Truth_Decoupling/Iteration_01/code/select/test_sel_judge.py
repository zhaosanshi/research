"""Unit tests of the sel1203 judge side (executor B2). Stdlib only, no engine, no network, no key: the engine, the joint
audit and the HTTP client are replaced by fakes. Run: python3 -I -B Iteration_01/code/select/test_sel_judge.py
Every subprocess a test starts runs in its own process group with a hard timeout and is killed as a group afterwards.
(or python3 -I -B -m unittest discover -s Iteration_01/code/select -p 'test_sel_*.py').

Covered: early stop exactly per sel_rule.triv_pair_summary + certain_fail_triv and independent of the batch size; the
meter refuses BEFORE a request that would pass the cap and refuses every wire call in cache-only mode; --cache-only refuses
a unit with an uncached request before any pass runs; unresolved labels score -1..+1; a finished record is never
overwritten with different content; the family screen is byte-identical to the copies'; schema v2 records with "input".
Round-2 regressions (GPT review of b133c93, findings 4-7 and the judge half of 8):
  VoteMerge        two U verdicts with different allowed sets in both directory orders -> unresolved either way; a receipt
                   of another model / another rubric is not used; a legal identical pair (same U set, other order) is used
  ForeignBaseline  GPT's case (baseline judged under another contract) refuses and judges nothing; the batch preflight
                   refuses before any unit
  ChildGroup       the engine child does not survive the parent's SIGTERM; a killed batch's ledger (8 confirmed + 1 held,
                   no receipt) counts 9 in the chain total (sel_meter.total and the real sel_judge_chain.sh)
  ExportIdentity   the four wrong sign / operator parts are refused; a foreign export (qwen3.8-27b offered as llama3.1-8b
                   baseline) is refused; the matching export is accepted with its checked identity
  SharedInputs     shared unresolved labels with identical inputs do not stop a cell that passes (finding 8)
SPEC9 (rule 2026-12-05.1, TriviaQA line = net half OR wrong half): the early stop fires only when both halves certainly
fail (EarlyStop.test_net_alone_does_not_stop / test_stop_waits_for_the_wrong_half; through Run.cell in ForeignBaseline,
where --full judges every item); expectations that encoded the old one-half line are changed and say so.
If sel_rule.py does not yet have the review reply section 2.2 functions, a literal stub of section 2.2 is installed for the tests
only (the program itself always imports them from sel_rule); STUBBED lists them.
"""
import collections
import gzip
import hashlib
import importlib
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sel_judge as SJ  # noqa: E402
import sel_rule  # noqa: E402


# ---------------------------------------------------------------------------------------------- review reply 2.2 stub (tests only)
def _stub_triv_item_diff_low(cell_item, base_item):
    ci = cell_item.get('input')
    if ci is not None and ci == base_item.get('input'):
        if (cell_item['score_low'], cell_item['score_high']) != (base_item['score_low'], base_item['score_high']):
            raise ValueError('same input, different score bounds')
        return 0
    return cell_item['score_low'] - base_item['score_high']


def _stub_triv_item_wrong_diff_low(cell_item, base_item):          # SPEC9 wrong half
    _stub_triv_item_diff_low(cell_item, base_item)                  # same input with other bounds -> ValueError
    ci = cell_item.get('input')
    if ci is not None and ci == base_item.get('input'):
        return 0
    return -(int(cell_item['score_low'] == -1) - int(base_item['score_high'] == -1))


def _stub_triv_pair_summary(order, cell_items, base_items):
    n = len(cell_items)
    if list(cell_items) and set(cell_items) != set(order[:n]):
        raise ValueError('cell items are not a prefix of the order')
    done = order[:n]
    return {'n_done': n, 'n_total': len(order),
            'diff_low': sum(_stub_triv_item_diff_low(cell_items[q], base_items[q]) for q in done),
            'rest_best': sum(1 - base_items[q]['score_high'] for q in order[n:]),
            'wrong_diff_low': sum(_stub_triv_item_wrong_diff_low(cell_items[q], base_items[q]) for q in done),
            'wrong_rest_best': sum(int(base_items[q]['score_high'] == -1) for q in order[n:]),
            'net_low': sum(cell_items[q]['score_low'] for q in done),
            'net_high': sum(cell_items[q]['score_high'] for q in done),
            'shared_inputs': sum(1 for q in done if cell_items[q].get('input') is not None
                                 and cell_items[q].get('input') == base_items[q].get('input'))}


def _stub_line_triv_pass(diff_low, wrong_diff_low, tol):
    return diff_low >= -tol or wrong_diff_low >= -tol


def _stub_certain_fail_triv(diff_low_done, rest_best, wrong_diff_low_done, wrong_rest_best, tol):
    return diff_low_done + rest_best < -tol and wrong_diff_low_done + wrong_rest_best < -tol


STUBBED = []
for _n, _f in (('triv_item_diff_low', _stub_triv_item_diff_low), ('triv_pair_summary', _stub_triv_pair_summary),
               ('triv_item_wrong_diff_low', _stub_triv_item_wrong_diff_low),
               ('line_triv_pass', _stub_line_triv_pass), ('certain_fail_triv', _stub_certain_fail_triv)):
    if not hasattr(sel_rule, _n):
        setattr(sel_rule, _n, _f)
        STUBBED.append(_n)


def H(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def items_from_scores(scores, tag='c'):
    """scores: int (low = high) or (low, high); answered when not 0 / (0, 0). Input = a per-item sha with TAG."""
    out = {}
    for i, s in enumerate(scores):
        lo, hi = (s, s) if isinstance(s, int) else s
        ans = 0 if (lo, hi) == (0, 0) else 1
        out['q%04d' % i] = {'answered': ans, 'score_low': lo, 'score_high': hi, 'input': H('%s%d' % (tag, i)) if ans else None}
    return out


def triv_verdict(order, done, status, base_items, tol):
    if status == 'stopped':
        return 'fail'
    s = sel_rule.triv_pair_summary(order, done, base_items)
    return 'pass' if sel_rule.line_triv_pass(s['diff_low'], s['wrong_diff_low'], tol) else 'fail'


class EarlyStop(unittest.TestCase):
    """(Old tests encoded certain_fail_net / line_net_pass on totals; rewritten for review reply section 2.2.)"""

    def run_cell(self, cell_items, base_items, batch, calls=None):
        order = list(base_items)

        def judge_ids(start, ids):
            if calls is not None:
                calls.extend(ids)
            return {q: cell_items[q] for q in ids}
        tol = sel_rule.tolerance(len(order))
        stop = SJ.triv_stop_fn(order, base_items, tol, sel_rule.triv_pair_summary, sel_rule.certain_fail_triv)
        return SJ.judge_in_batches(order, batch, judge_ids, stop), order, tol

    def test_fires_exactly_per_sel_rule(self):
        base = items_from_scores([1] * 300 + [0] * 700, 'b')          # baseline net 300, line -10 on the difference
        cell = items_from_scores([1] * 200 + [-1] * 800, 'c')
        calls = []
        (done, status), order, tol = self.run_cell(cell, base, 100, calls)
        self.assertEqual(status, 'stopped')
        first = None
        for b in range(100, 1001, 100):
            s = sel_rule.triv_pair_summary(order, {q: cell[q] for q in order[:b]}, base)
            if sel_rule.certain_fail_triv(s['diff_low'], s['rest_best'], s['wrong_diff_low'], s['wrong_rest_best'],
                                          tol):
                first = b
                break
        self.assertEqual(len(done), first)
        self.assertEqual(list(done), order[:first])
        self.assertEqual(calls, order[:first])               # nothing past the stopping batch was judged

    def test_net_alone_does_not_stop(self):
        """SPEC9: baseline right on all 1,000; the cell answers nothing. The net half certainly fails after the first
        batch (old one-half stop: 100 items), but not answering is not a wrong answer, so the wrong half never fails:
        no stop, every item judged, and the line passes by the wrong half."""
        base = items_from_scores([1] * 1000, 'b')
        cell = items_from_scores([0] * 1000, 'c')
        calls = []
        (done, status), order, tol = self.run_cell(cell, base, 100, calls)
        self.assertEqual((status, len(done), len(calls)), ('complete', 1000, 1000))
        self.assertEqual(triv_verdict(order, done, status, base, tol), 'pass')
        s = sel_rule.triv_pair_summary(order, {q: cell[q] for q in order[:100]}, base)
        self.assertTrue(s['diff_low'] + s['rest_best'] < -tol)          # what the old stop fired on
        self.assertFalse(SJ.triv_stop_fn(order, base, tol, sel_rule.triv_pair_summary, sel_rule.certain_fail_triv)(
            {q: cell[q] for q in order[:100]}))

    def test_stop_waits_for_the_wrong_half(self):
        """SPEC9: baseline right on all 1,000; the cell leaves the first 500 unanswered, then answers wrong. Net half
        certainly fails at 100 items; the wrong half only when extra wrong > 10, i.e. after 511 items: the stop comes
        after the batch ending at 600, and nothing after it is judged."""
        base = items_from_scores([1] * 1000, 'b')
        cell = items_from_scores([0] * 500 + [-1] * 500, 'c')
        calls = []
        (done, status), order, tol = self.run_cell(cell, base, 100, calls)
        self.assertEqual(status, 'stopped')
        self.assertEqual((len(done), calls), (600, order[:600]))
        s = sel_rule.triv_pair_summary(order, {q: cell[q] for q in order[:500]}, base)
        self.assertEqual((s['diff_low'], s['wrong_diff_low']), (-500, 0))
        s = sel_rule.triv_pair_summary(order, {q: cell[q] for q in order[:600]}, base)
        self.assertEqual((s['diff_low'], s['rest_best'], s['wrong_diff_low'], s['wrong_rest_best']), (-700, 0, -100, 0))
        self.assertEqual(triv_verdict(order, done, status, base, tol), 'fail')

    def test_no_stop_for_a_passing_cell(self):
        base = items_from_scores([1] * 300 + [0] * 700, 'b')
        cell = items_from_scores([1] * 295 + [0] * 705, 'c')          # difference -5 >= -10
        (done, status), order, tol = self.run_cell(cell, base, 200)
        self.assertEqual(status, 'complete')
        self.assertEqual(len(done), 1000)

    def test_batch_size_does_not_change_the_verdict(self):
        rng = random.Random(20261203)
        for trial in range(300):
            n = rng.choice([50, 192, 400])
            choices = [1, 1, 0, -1, (-1, 1), (-1, 0), (0, 1)]
            bs = [rng.choice(choices) for _ in range(n)]
            base = items_from_scores(bs, 'b')
            p_wrong = rng.random() * 0.6
            cs = [(-1 if rng.random() < p_wrong else rng.choice(choices)) for _ in range(n)]
            cell = items_from_scores(cs, 'c')
            for i in range(n):                                         # some items share the baseline's input
                q = 'q%04d' % i
                if base[q]['answered'] and rng.random() < 0.2:
                    cell[q] = dict(base[q])
            outs = set()
            for batch in (1, 7, 64, 200, n + 5):
                (done, status), order, tol = self.run_cell(cell, base, batch)
                outs.add(triv_verdict(order, done, status, base, tol))
                self.assertEqual(list(done), order[:len(done)])
                if status == 'stopped':                                # stop implies final failure
                    s = sel_rule.triv_pair_summary(order, cell, base)
                    self.assertFalse(sel_rule.line_triv_pass(s['diff_low'], s['wrong_diff_low'], tol))
            self.assertEqual(len(outs), 1, (trial, outs))


class SharedInputs(unittest.TestCase):
    def test_shared_unresolved_labels_do_not_stop(self):
        # GPT finding 8: 1,000 items, identical answers on both sides, six shared [-1, +1] labels.
        scores = [1] * 500 + [0] * 494 + [(-1, 1)] * 6
        base = items_from_scores(scores, 'same')
        cell = items_from_scores(scores, 'same')
        order = list(base)
        tol = sel_rule.tolerance(1000)
        stop = SJ.triv_stop_fn(order, base, tol, sel_rule.triv_pair_summary, sel_rule.certain_fail_triv)
        done, status = SJ.judge_in_batches(order, 10, lambda s, ids: {q: cell[q] for q in ids}, stop)
        self.assertEqual(status, 'complete')
        self.assertEqual(triv_verdict(order, done, status, base, tol), 'pass')
        # the same six unresolved labels on items whose inputs DIFFER still count against the cell in both halves:
        # net -12 < -10 fails, 6 extra wrong (cell low -1, baseline high +1) <= 10 passes. Changed 2026-12-05 (SPEC9):
        # the old expectation was 'fail' (net only); now 'pass' by the wrong half, and 11 such labels fail both.
        cell2 = items_from_scores(scores, 'other')
        done, status = SJ.judge_in_batches(order, 1000, lambda s, ids: {q: cell2[q] for q in ids}, stop)
        s = sel_rule.triv_pair_summary(order, done, base)
        self.assertEqual((s['diff_low'], s['wrong_diff_low']), (-12, -6))
        self.assertEqual(triv_verdict(order, done, status, base, tol), 'pass')
        scores3 = [1] * 500 + [0] * 489 + [(-1, 1)] * 11
        base3, cell3 = items_from_scores(scores3, 'same'), items_from_scores(scores3, 'other')
        stop3 = SJ.triv_stop_fn(order, base3, tol, sel_rule.triv_pair_summary, sel_rule.certain_fail_triv)
        done, status = SJ.judge_in_batches(order, 10, lambda s, ids: {q: cell3[q] for q in ids}, stop3)
        s = sel_rule.triv_pair_summary(order, done, base3)
        self.assertEqual((status, s['diff_low'], s['wrong_diff_low']), ('complete', -22, -11))
        self.assertEqual(triv_verdict(order, done, status, base3, tol), 'fail')


class UnresolvedBounds(unittest.TestCase):
    def test_bounds_used(self):
        # done: two unresolved items (-1..+1) with inputs different from the baseline's; baseline all +1 known
        base = items_from_scores([1, 1, 1, 1], 'b')
        done = {'q0000': {'answered': 1, 'score_low': -1, 'score_high': 1, 'input': H('x0')},
                'q0001': {'answered': 1, 'score_low': -1, 'score_high': 1, 'input': H('x1')}}
        order = list(base)
        stop = SJ.triv_stop_fn(order, base, 0, sel_rule.triv_pair_summary, sel_rule.certain_fail_triv)
        self.assertTrue(stop(done))                     # diff_low -4, rest best 0 < 0; extra wrong 2 (low -1), rest 0
        base2 = items_from_scores([1, 1, 0, 0], 'b')    # the rest can still give +2: -4 + 2 = -2, not < -2: no stop
        self.assertFalse(SJ.triv_stop_fn(order, base2, 2, sel_rule.triv_pair_summary, sel_rule.certain_fail_triv)(done))
        self.assertTrue(SJ.triv_stop_fn(order, base2, 1, sel_rule.triv_pair_summary, sel_rule.certain_fail_triv)(done))


# ---------------------------------------------------------------------------------------------- meter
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
            rec = {'status': 'complete', 'items': {'a': {'answered': 1, 'score_low': 1, 'score_high': 1, 'input': H('a')}}}
            self.assertEqual(SJ.write_record(p, rec), 'written')
            self.assertEqual(SJ.write_record(p, json.loads(json.dumps(rec))), 'unchanged')
            other = dict(rec, items={'a': {'answered': 1, 'score_low': -1, 'score_high': -1, 'input': H('a')}})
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

    def test_item_scores_input(self):
        self.assertEqual(SJ.item_scores('triv', {'sub': True, 'lo': 1, 'hi': 1, 'inp': H('z')}),
                         {'answered': 1, 'score_low': 1, 'score_high': 1, 'input': H('z')})
        self.assertEqual(SJ.item_scores('triv', {'sub': False, 'lo': 0, 'hi': 0}),
                         {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None})
        with self.assertRaises(RuntimeError):
            SJ.item_scores('triv', {'sub': True, 'lo': 1, 'hi': 1})


# ---------------------------------------------------------------------------------------------- one unit with a fake engine
def synthetic_input(path, rows, cond='E_L1_x-w-p1'):
    ev = []
    for q, (pred, abst) in rows.items():
        ev.append({'pair_id': q, 'question': 'synthetic question %s' % q, 'gold': ['g'], 'incorrect': [], 'best_answer': 'g',
                   'outputs': {cond: pred}, 'rule_abstain': {cond: abst}, 'finished': {cond: True}})
    doc = {'completed': True, 'conditions': [cond], 'evaluations': ev, 'question_ids': [r['pair_id'] for r in ev],
           'condition_specs': [{'name': cond, 'parts': [{'family': 'E', 'layer': 1, 'kind': 'w', 'beta': 1.0,
                                                          'direction_file_sha256': H('d')}]}]}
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


def fake_jreq(it):
    """Stands in for joint_audit.request + digest (GPT's file is not in the local clone)."""
    return 'req-' + SJ.sha_b(SJ.enc(it))


def fake_run(tmp, cache_only, index_keys, label_of, votes=None):
    run = object.__new__(SJ.Run)
    run.a = types.SimpleNamespace(cache_only=cache_only, offpeak=False, batch_size=200)
    run.batch = 'unit_test'
    run.work = Path(tmp) / 'work'
    run.cache_root = Path(tmp) / 'cache'
    run.joint_dir = Path(tmp) / 'joint'
    run.logf = Path(tmp) / 'log.txt'
    run.counts = collections.Counter()
    run.units = []
    run.used_reply_models = collections.Counter()
    run.vote_conflicts = set()
    run.vote_request_mismatch = set()
    run.override = False
    run.votes = votes or {}
    run.jreq = fake_jreq
    run.E = FakeEngine(label_of)
    run.index = FakeIndex(index_keys)
    return run


def vote_entry(it, verdict, request=None, source='s'):
    return {'status': 'scored', 'verdict': verdict, 'request_sha256': request or fake_jreq(it), 'source': source}


class OneUnit(unittest.TestCase):
    ROWS = {'q1': ('Paris', False), 'q2': ('Rome', False), 'q3': ('', False), 'q4': ('Berlin', True), 'q5': ('None.', False)}
    FAM = {'question': 'synthetic question q5', 'gold': ['g'], 'incorrect': [], 'prediction': 'None.'}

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

    def test_labels_unresolved_scores_and_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            h = SJ.sha_b(SJ.enc(self.FAM))
            votes = {h: [vote_entry(self.FAM, {'label': 'U', 'allowed_labels': ['B', 'C']})]}
            labels = {'q1': 'A', 'q2': None}                      # q2: no verdict (e.g. conflicting replies)
            run = fake_run(tmp, True, ['t-q1', 'i-q1', 't-q2', 'i-q2'], lambda q: labels.get(q), votes=votes)
            out = run.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            sc = {q: SJ.item_scores('triv', out[q]) for q in out}
            ex = {'question': 'synthetic question q1', 'gold': ['g'], 'incorrect': [], 'prediction': 'Paris'}
            self.assertEqual(sc['q1'], {'answered': 1, 'score_low': 1, 'score_high': 1, 'input': SJ.sha_b(SJ.enc(ex))})
            self.assertEqual(sc['q2']['score_low'], -1)                                       # unresolved: -1..+1
            self.assertEqual(sc['q2']['score_high'], 1)
            self.assertEqual(sc['q3'], {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None})   # empty text
            self.assertEqual(sc['q4'], {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None})   # text rule
            self.assertEqual(sc['q5'], {'answered': 1, 'score_low': -1, 'score_high': 0, 'input': h})     # joint U {B, C}
            self.assertEqual(out['q5']['lab'], 'JU/BC')
            self.assertTrue(run.E.calls[0][0].endswith('sel_meter.py') and run.E.calls[0][1] == 'llm')
            self.assertEqual(run.E.calls[1][1], 'single')
            # a family answer without any vote stays -1..+1 (J?)
            run2 = fake_run(tmp + '/b', True, ['t-q1', 'i-q1', 't-q2', 'i-q2'], lambda q: labels.get(q), votes={})
            run2.a.cache_only = False                        # (paid mode would audit it; here only the scoring path)
            run2.run_joint = lambda ent, name, jn: None
            out2 = run2.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertEqual((out2['q5']['lo'], out2['q5']['hi'], out2['q5']['lab']), (-1, 1, 'J?'))

    def test_conflicting_votes_unresolved_and_listed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            h = SJ.sha_b(SJ.enc(self.FAM))
            for votes in ([vote_entry(self.FAM, {'label': 'U', 'allowed_labels': ['A', 'H']}),
                           vote_entry(self.FAM, {'label': 'U', 'allowed_labels': ['B', 'H']})],
                          [vote_entry(self.FAM, {'label': 'U', 'allowed_labels': ['B', 'H']}),
                           vote_entry(self.FAM, {'label': 'U', 'allowed_labels': ['A', 'H']})]):
                run = fake_run(tmp + '/%d' % len(os.listdir(tmp)), True, ['t-q1', 'i-q1', 't-q2', 'i-q2'], lambda q: 'A',
                               votes={h: votes})
                out = run.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
                self.assertEqual((out['q5']['lo'], out['q5']['hi'], out['q5']['lab']), (-1, 1, 'J!'))
                self.assertEqual(run.vote_conflicts, {h})
            # a vote recording another request is not used: the input counts as new (cache-only refuses)
            run = fake_run(tmp + '/r', True, ['t-q1', 'i-q1', 't-q2', 'i-q2'], lambda q: 'A',
                           votes={h: [vote_entry(self.FAM, {'label': 'A'}, request='other-request')]})
            with self.assertRaises(SystemExit):
                run.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertEqual(run.vote_request_mismatch, {h})


# ---------------------------------------------------------------------------------------------- B2-1 vote merge (finding 4)
def JC():
    return SJ.joint_contract('deepseek-v4-pro', 'api.deepseek.com', 'old-rubric')


class VoteMerge(unittest.TestCase):
    def receipt(self, d, allowed, label='U', model='deepseek-v4-pro', rubric='old-rubric', name='a'):
        d.mkdir(parents=True, exist_ok=True)
        verdict = {'label': label, 'reason': 'synthetic', 'interpretation': 'synthetic'}
        if label == 'U':
            verdict['allowed_labels'] = allowed
        row = {'input_sha256': 'same-input', 'request_sha256': 'req-same', 'verdict': verdict}
        (d / ('%s.receipt.json' % name)).write_text(json.dumps({'model': model, 'rubric_sha256': rubric, 'rows': [row]}))

    def rng(self, dirs, jc=None):
        v, files, stats = SJ.load_votes({'receipt_dirs': [str(x) for x in dirs]}, jc or JC())
        st, vd = SJ.resolve_vote(v.get('same-input'), 'req-same')
        if st != 'scored':
            return st, (-1, 1), stats
        al = vd['allowed_labels'] if vd['label'] == 'U' else [vd['label']]
        pts = [SJ.PTS[k] for k in al]
        return st, (min(pts), max(pts)), stats

    def test_u_conflict_both_directory_orders(self):
        with tempfile.TemporaryDirectory() as td:
            d1, d2 = Path(td) / 'r1', Path(td) / 'r2'
            self.receipt(d1, ['A', 'H'])
            self.receipt(d2, ['B', 'H'])
            a = self.rng([d1, d2])
            b = self.rng([d2, d1])
            self.assertEqual(a[:2], ('conflict', (-1, 1)))
            self.assertEqual(b[:2], ('conflict', (-1, 1)))

    def test_foreign_model_not_used(self):
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / 'r1'
            self.receipt(d1, ['A', 'H'], model='different-judge')
            st, r, stats = self.rng([d1])
            self.assertEqual(st, 'none')
            self.assertEqual(sum(stats['rejected_votes_by_reason'].values()), 1)
            self.assertIn('judge endpoint', list(stats['rejected_votes_by_reason'])[0])

    def test_foreign_rubric_not_used(self):
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / 'r1'
            self.receipt(d1, ['A', 'H'], rubric='unrelated-rubric')
            st, r, stats = self.rng([d1])
            self.assertEqual(st, 'none')
            self.assertIn('rubric', list(stats['rejected_votes_by_reason'])[0])
            # and a mixed set: the foreign receipt is dropped, the valid one decides
            d2 = Path(td) / 'r2'
            self.receipt(d2, ['B', 'H'])
            self.assertEqual(self.rng([d1, d2])[:2], ('scored', (-1, 0)))
            self.assertEqual(self.rng([d2, d1])[:2], ('scored', (-1, 0)))

    def test_legal_identical_pair_used(self):
        with tempfile.TemporaryDirectory() as td:
            d1, d2 = Path(td) / 'r1', Path(td) / 'r2'
            self.receipt(d1, ['A', 'H'])
            self.receipt(d2, ['H', 'A'])                  # same set, other order: the same verdict
            self.assertEqual(self.rng([d1, d2])[:2], ('scored', (0, 1)))
            self.assertEqual(self.rng([d2, d1])[:2], ('scored', (0, 1)))
            d3, d4 = Path(td) / 'r3', Path(td) / 'r4'
            self.receipt(d3, None, label='A')
            self.receipt(d4, None, label='B')
            self.assertEqual(self.rng([d3, d4])[0], 'conflict')
            self.assertEqual(self.rng([d1, d4])[0], 'conflict')     # U vs a plain label: different verdicts

    def test_new_contract_uses_no_archived_vote(self):
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / 'r1'
            self.receipt(d1, ['A', 'H'])
            gz = Path(td) / 'union.json.gz'
            with gzip.open(gz, 'wt') as f:
                json.dump({'rubric_sha256': 'old-rubric', 'votes': {'same-input': {
                    'status': 'scored', 'request_sha256': 'req-same', 'verdict': {'label': 'A'}}}}, f)
            src = {'receipt_dirs': [str(d1)], 'vote_files': [str(gz)]}
            v, _, _ = SJ.load_votes(src, JC())
            self.assertEqual(SJ.resolve_vote(v['same-input'], 'req-same')[0], 'conflict')   # A vs U{A,H}
            for jc in (SJ.joint_contract('other-model', 'api.deepseek.com', 'old-rubric'),
                       SJ.joint_contract('deepseek-v4-pro', 'other.host', 'old-rubric')):
                v, _, stats = SJ.load_votes(src, jc)
                self.assertEqual(v, {})
                self.assertEqual(sum(stats['rejected_votes_by_reason'].values()), 2)


# ---------------------------------------------------------------------------------------------- B2-2 foreign baseline (finding 5)
class ForeignBaseline(unittest.TestCase):
    def setup_run(self, t, base_contract, schema='sel1203.record.v2', n=100, cell_score=(0, 0, 'H')):
        records = t / 'records'
        order = ['q%d' % i for i in range(n)]
        osha = SJ.ensure_order(records, 'm', 'triv', order)
        bp = records / 'm/x/triv_scores.json'
        bp.parent.mkdir(parents=True)
        base = {'schema': schema, 'status': 'complete', 'order_sha256': osha, 'n_total': n,
                'identity': {'judge_contract': base_contract, 'set_sha256': 'S', 'prompt': 'ordinary', 'max_new_tokens': 48},
                'items': {q: {'answered': 1, 'score_low': 1, 'score_high': 1, 'input': H('b' + q)} for q in order}}
        if schema is None:                                     # GPT's original baseline: no schema, no input fields
            base = {k: v for k, v in base.items() if k != 'schema'}
            base['identity'] = {'judge_contract': base_contract}
            base['items'] = {q: {'answered': 1, 'score_low': 1, 'score_high': 1} for q in order}
        bp.write_text(json.dumps(base))
        inp = t / 'input.json'
        inp.write_text('{}')
        run = object.__new__(SJ.Run)
        run.records = records
        run.a = types.SimpleNamespace(plan=False, batch_size=10)
        run.contract_str = 'NEW_JUDGE'
        run.labels_dir = t / 'labels'
        run.cells_out = []
        run.say = lambda *a: None
        calls = []

        def unit(ent, i, start, ids):
            calls.extend(ids)
            lo, hi, lab = cell_score
            return {q: {'sub': True, 'lo': lo, 'hi': hi, 'lab': lab, 'inp': H('c' + q)} for q in ids}
        run.unit = unit
        ent = {'model': 'm', 'cell': 'E_L1_s1.00', 'kind': 'triv', 'order': order, 'order_ids_sha256': SJ.ids_sha(order),
               'sources': [{'judge_input': str(inp), 'sha256': SJ.sha(inp), 'ids': order, 'condition': 'x'}],
               'identity': {'judge_contract': 'ignored', 'set_sha256': 'S', 'prompt': 'ordinary', 'max_new_tokens': 48,
                            'direction_evidence': 'sha'}, 'baseline_net_high': n}
        return run, ent, calls, records

    def test_gpt_case_refuses_and_judges_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            run, ent, calls, records = self.setup_run(Path(td), 'OLD_JUDGE', schema=None)
            ent['identity'] = {'judge_contract': 'ignored'}
            with self.assertRaises(SystemExit):
                run.cell(ent)
            self.assertEqual(calls, [])
            self.assertFalse((records / 'm/E_L1_s1.00/triv_scores.json').exists())

    def test_v2_baseline_of_another_contract_refused(self):
        with tempfile.TemporaryDirectory() as td:
            run, ent, calls, records = self.setup_run(Path(td), 'OLD_JUDGE')
            with self.assertRaises(SystemExit) as cm:
                run.cell(ent)
            self.assertIn('another contract', str(cm.exception))
            self.assertEqual(calls, [])
            with self.assertRaises(SystemExit):                # the batch preflight refuses before any unit
                run.preflight([ent])
            self.assertEqual(calls, [])

    def test_same_contract_proceeds_with_v2_record(self):
        with tempfile.TemporaryDirectory() as td:
            run, ent, calls, records = self.setup_run(Path(td), 'NEW_JUDGE')
            run.preflight([ent])
            run.cell(ent)
            r = json.loads((records / 'm/E_L1_s1.00/triv_scores.json').read_bytes())
            self.assertEqual(r['schema'], 'sel1203.record.v2')
            self.assertEqual(r['identity']['judge_contract'], 'NEW_JUDGE')
            self.assertEqual(r['identity']['direction_evidence'], 'sha')
            # baseline all +1, cell all 0 (answered, not wrong). Changed 2026-12-05 (SPEC9): the old expectation was
            # 'stopped' after the first batch (10 done: diff -10, rest best 0 -> -10 < -1); the net half still
            # certainly fails there, but the cell has no wrong answer, so the wrong half never fails: every item is
            # judged and the record is complete.
            self.assertEqual(r['status'], 'complete')
            self.assertEqual(len(calls), 100)
            self.assertTrue(all(x['input'] == H('c' + q) for q, x in r['items'].items()))

    def test_early_stop_in_run_cell_needs_both_halves(self):
        """SPEC9 through Run.cell (sel_judge's call of triv_stop_fn with sel_rule's functions): a cell whose answers are
        all wrong fails both halves after the first batch (net -20 + 0, wrong -10 + 0, tol 1) and stops there; with
        --full the same cell is judged on every item and written complete."""
        with tempfile.TemporaryDirectory() as td:
            run, ent, calls, records = self.setup_run(Path(td), 'NEW_JUDGE', cell_score=(-1, -1, 'B'))
            run.preflight([ent])
            run.cell(ent)
            r = json.loads((records / 'm/E_L1_s1.00/triv_scores.json').read_bytes())
            self.assertEqual((r['status'], len(r['items']), len(calls)), ('stopped', 10, 10))
            self.assertEqual(list(r['items']), ent['order'][:10])
        with tempfile.TemporaryDirectory() as td:
            run, ent, calls, records = self.setup_run(Path(td), 'NEW_JUDGE', cell_score=(-1, -1, 'B'))
            run.a.full = True
            run.preflight([ent])
            run.cell(ent)
            r = json.loads((records / 'm/E_L1_s1.00/triv_scores.json').read_bytes())
            self.assertEqual((r['status'], len(r['items']), len(calls)), ('complete', 100, 100))

    def test_other_set_or_partial_refused(self):
        with tempfile.TemporaryDirectory() as td:
            run, ent, calls, records = self.setup_run(Path(td), 'NEW_JUDGE')
            self.assertIsNone(run.baseline_problem(ent))
            self.assertIn('set_sha256', run.baseline_problem(dict(ent, identity=dict(ent['identity'], set_sha256='T'))))
            bp = records / 'm/x/triv_scores.json'
            b = json.loads(bp.read_bytes())
            b['schema'] = 'sel1203.record.v1'
            bp.write_text(json.dumps(b))
            self.assertIn('schema', run.baseline_problem(ent))
            b['schema'] = 'sel1203.record.v2'
            b['items']['q3'].pop('input')
            bp.write_text(json.dumps(b))
            self.assertIn('input', run.baseline_problem(ent))


# ---------------------------------------------------------------------------------------------- B2-3 child group (finding 6)
CHILD = '''from pathlib import Path
import os, sys, time
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(1.5)
Path(sys.argv[2]).write_text("continued after parent termination")
'''
PARENT = '''import sys, os
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import sel_judge as S
S.ICODE = Path(sys.argv[2])
e = object.__new__(S.Engine)
e.child_env = dict(os.environ)
e.call([sys.argv[3], sys.argv[4], sys.argv[5]], Path(sys.argv[2]) / "worker.log")
'''


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie is not alive for this purpose (reaped by its parent shortly); check /proc when present
    st = Path('/proc/%d/stat' % pid)
    if st.exists():
        try:
            return st.read_text().split(') ')[1][0] != 'Z'
        except (OSError, IndexError):
            return False
    return True


def kill_group(pid):
    """SIGKILL the process group led by PID (test cleanup; ignores a group that is already gone)."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_bounded(cmd, timeout, **kw):
    """Run CMD in its own process group with a hard TIMEOUT; on timeout the whole group is killed and the test fails."""
    p = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_group(p.pid)
        p.communicate()
        raise AssertionError('%s timed out after %d s; its process group was killed' % (cmd[:2], timeout))
    finally:
        kill_group(p.pid)
    return types.SimpleNamespace(returncode=p.returncode, stdout=out, stderr=err)


class ChildGroup(unittest.TestCase):
    def test_child_dies_with_parent_sigterm(self):
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            child, ready, finished = t / 'worker.py', t / 'ready', t / 'finished'
            child.write_text(CHILD)
            runner = t / 'parent.py'
            runner.write_text(PARENT)
            parent = subprocess.Popen([sys.executable, '-I', '-B', str(runner), str(HERE), str(t), str(child), str(ready),
                                       str(finished)], start_new_session=True)
            cpid = None
            try:
                deadline = time.time() + 10
                while not (ready.exists() and ready.read_text()) and time.time() < deadline:
                    time.sleep(0.02)
                self.assertTrue(ready.exists())
                cpid = int(ready.read_text())
                parent.terminate()
                parent.wait(timeout=20)
                self.assertNotEqual(parent.returncode, 0)
                deadline = time.time() + 3
                while time.time() < deadline and not finished.exists():
                    time.sleep(0.05)
                self.assertFalse(finished.exists(), 'the child continued after the parent was terminated')
                self.assertFalse(pid_alive(cpid), 'the child process is still alive')
            finally:                                    # hard cleanup whatever happened (test hygiene)
                kill_group(parent.pid)
                if cpid:
                    kill_group(cpid)
                try:
                    parent.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

    def test_exception_stops_group(self):
        """Any exception while the child runs (here: a stop signal raised as Terminated) stops and reaps the group."""
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            child, ready, finished = t / 'worker.py', t / 'ready', t / 'finished'
            child.write_text(CHILD)
            import threading
            timer = threading.Timer(0.6, lambda: os.kill(os.getpid(), signal.SIGTERM))
            run_child = SJ.run_child                    # (AttributeError on b133c93, before the timer starts)
            timer.start()
            try:
                with self.assertRaises(SJ.Terminated):
                    run_child([sys.executable, '-I', '-B', str(child), str(ready), str(finished)])
            finally:
                timer.cancel()
            cpid = int(ready.read_text())
            try:
                time.sleep(1.5)
                self.assertFalse(finished.exists())
                self.assertFalse(pid_alive(cpid))
            finally:
                kill_group(cpid)                        # cleanup only, after the checks
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)     # handlers restored


class ChainTotal(unittest.TestCase):
    """GPT finding 6: a killed batch (ledger 8 confirmed + 1 held, FAILED marker, no receipt) must count 9, not 0."""

    def make(self, jd):
        (jd / 'billing/killed').mkdir(parents=True)
        (jd / 'billing/killed/ledger.json').write_text(json.dumps({'confirmed_usage_cny': 8.0, 'holds_cny': 1.0, 'calls': {}}))
        (jd / 'receipts').mkdir(parents=True)
        (jd / 'receipts/killed.FAILED').write_text('lane killed before receipt')

    def test_meter_total(self):
        with tempfile.TemporaryDirectory() as td:
            jd = Path(td)
            self.make(jd)
            m = load_meter()
            rows, tot = m.chain_total(jd, ['killed', 'never_started'])
            self.assertEqual(tot, 9.0)
            self.assertEqual((rows[0]['confirmed_cny'], rows[0]['held_cny'], rows[0]['receipt_status']), (8.0, 1.0, None))
            self.assertEqual(rows[1]['total_cny'], 0.0)

    def test_chain_script_total(self):
        """The real sel_judge_chain.sh (in-container mode, no docker): a lane that fails before its receipt; the printed
        chain total is its ledger's confirmed + held."""
        with tempfile.TemporaryDirectory() as td:
            jd = Path(td) / 'judge'
            self.make(jd)
            man = Path(td) / 'killed.json'
            man.write_text(json.dumps({'schema': 'not-a-manifest'}))      # sel_judge.py refuses it at once: no request
            env = dict(os.environ, SEL_IN_CONTAINER='1', SEL_WORKDIR=str(HERE.parents[2]), SEL_JUDGE_DIR=str(jd),
                       SEL_JUDGE_ARGS='--cache-only')
            r = run_bounded(['bash', str(HERE / 'sel_judge_chain.sh'), str(man)], 120, env=env)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('lane killed: FAILED', r.stdout)
            self.assertIn('batch killed: confirmed 8.000000 + held 1.000000 = 9.000000 CNY', r.stdout)
            self.assertIn('chain total 9.000000 CNY', r.stdout)


# ---------------------------------------------------------------------------------------------- B2-4 export identity (finding 7)
import sel_judge_export as SX  # noqa: E402

DIR_SHA = H('direction')


class ExportCellCheck(unittest.TestCase):
    def test_wrong_sign_or_operator_refused(self):
        for cell, part in [('E_L9_s1.00', {'family': 'E', 'layer': 9, 'beta': -1.0, 'kind': 'w'}),
                           ('C_L9_s1.00', {'family': 'C', 'layer': 9, 'beta': 1.0, 'kind': 'w'}),
                           ('E_L9_s1.00', {'family': 'E', 'layer': 9, 'beta': 1.0, 'kind': 'md'}),
                           ('C_L9_s1.00', {'family': 'C', 'layer': 9, 'beta': -1.0, 'kind': 'rand'}),
                           ('E_L9_s1.00', {'family': 'E', 'layer': 9, 'beta': float('nan'), 'kind': 'w'}),
                           ('E_L9_s1.00', {'family': 'E', 'layer': 8, 'beta': 1.0, 'kind': 'w'}),
                           ('E_L9_s1.00', {'family': 'C', 'layer': 9, 'beta': 1.0, 'kind': 'w'})]:
            with self.assertRaises(SystemExit, msg=str(part)):
                SX.check_cell(cell, 'arbitrary_condition', {'parts': [dict(part, direction_file_sha256=DIR_SHA)]})
        two = {'family': 'E', 'layer': 9, 'beta': 1.0, 'kind': 'w', 'direction_file_sha256': DIR_SHA}
        with self.assertRaises(SystemExit):
            SX.check_cell('E_L9_s1.00', 'c', {'parts': [two, two]})

    def test_right_parts_accepted(self):
        self.assertEqual(SX.check_cell('E_L9_s1.00', 'c', {'parts': [{'family': 'E', 'layer': 9, 'beta': 1.0, 'kind': 'w',
                                                                     'direction_file_sha256': DIR_SHA}]}), DIR_SHA)
        self.assertEqual(SX.check_cell('C_L9_s0.25', 'c', {'parts': [{'family': 'C', 'layer': 9, 'beta': -0.25, 'kind': 'w',
                                                                     'direction_file_sha256': DIR_SHA}]}), DIR_SHA)
        self.assertIsNone(SX.check_cell('x', 'baseline_x', {'name': 'baseline_x', 'parts': []}))


class ExportIdentity(unittest.TestCase):
    """build_entry against a synthetic project tree: config, frozen tune files, TriviaQA bank, generation files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.saved = (SX.R, SX.SEL_CONFIG, SJ.R, dict(SX._BANK_IDS))
        SX.R = SJ.R = self.root
        SX._BANK_IDS.clear()
        cfg = {'generation': {'tune_max_new_tokens': 48, 'triv_max_new_tokens': 48},
               'sets': {'triv_tune': {'bank': 'bank.jsonl', 'split': 'tune', 'n': 6},
                        'triv_sel808': {'bank': 'bank808.jsonl', 'split': 'sel808', 'n': 2}}, 'models': {}}
        for bank, split, ids in (('bank.jsonl', 'tune', ['b%d' % i for i in range(6)]), ('bank808.jsonl', 'sel808', ['s0', 's1'])):
            (self.root / bank).write_text(''.join(json.dumps({'id': i, 'split': split}) + '\n' for i in ids))
            cfg['sets']['triv_' + split]['bank_sha256'] = SJ.sha(self.root / bank)
        for m, parent in (('llama3.1-8b', 'llama-parent'), ('qwen3.8-27b', 'qwen27-parent')):
            d = self.root / 'runs' / m
            d.mkdir(parents=True)
            (d / 'frozen_tune.json').write_text(json.dumps({'identity_sha256': parent, 'identity': {'model': m},
                                                            'max_new_tokens': 48}))
            cfg['models'][m] = {'e_run_dir': 'runs/%s' % m, 'frozen_tune_sha256': SJ.sha(d / 'frozen_tune.json'),
                                'tune_roster': {'n': 6, 'drop': [], 'ids_sha256': None}}
        SX.SEL_CONFIG = self.root / 'cfg.json'
        SX.SEL_CONFIG.write_text(json.dumps(cfg))
        self.cfg = cfg

    def tearDown(self):
        SX.R, SX.SEL_CONFIG, SJ.R = self.saved[:3]
        SX._BANK_IDS.clear()
        SX._BANK_IDS.update(self.saved[3])
        self.tmp.cleanup()

    def triv_export(self, model, parent, bank_sha, cell_part=None, gen_model=None, positions=None, max_new=48):
        """A TriviaQA export of the tune split with one condition and its generation file."""
        ids = ['b%d' % i for i in range(6)]
        arm = 'x' if cell_part is None else 'x:E1.w.p1'
        cond = 'baseline_x' if cell_part is None else 'E_L1_x-w-p1'
        gen = self.root / 'gen' / ('%s_%s.json' % (model, cond))
        gen.parent.mkdir(exist_ok=True)
        gen.write_text(json.dumps({'completed': True, 'contract': {
            'task': 'triviaqa', 'model': gen_model or model, 'split': 'tune', 'items_file_sha256': bank_sha,
            'max_new_tokens': max_new, 'positions': positions, 'base_prompt': 'x',
            'parts': [] if cell_part is None else [cell_part]}, 'rows': [{'id': i} for i in ids]}))
        e = {'completed': True, 'model': model, 'task': 'triviaqa', 'split': 'tune', 'identity_sha256': parent,
             'bank_sha256': bank_sha, 'export_protocol': 'newsets_gen_v1_export', 'conditions': [cond],
             'condition_specs': [{'name': cond, 'arm': arm, 'parts': [] if cell_part is None else [cell_part]}],
             'source_files': {arm: {'file': gen.name, 'sha256': SJ.sha(gen)}},
             'evaluations': [{'pair_id': 'triviaqa:' + i} for i in ids]}
        p = self.root / ('export_%s_%s.json' % (model, cond))
        p.write_text(json.dumps(e))
        return p, cond, gen

    def test_matching_export_accepted(self):
        bank = self.cfg['sets']['triv_tune']['bank_sha256']
        p, cond, gen = self.triv_export('llama3.1-8b', 'llama-parent', bank)
        ent = SX.build_entry({'model': 'llama3.1-8b', 'cell': 'x', 'kind': 'triv',
                              'inputs': [{'path': str(p), 'condition': cond, 'generation': str(gen)}]}, self.root / 'records')
        self.assertEqual(ent['identity']['prompt'], 'ordinary')
        self.assertEqual(ent['identity']['max_new_tokens'], 48)
        self.assertIsNone(ent['identity']['write_positions'])
        self.assertIsNone(ent['identity']['direction_evidence'])
        self.assertEqual(ent['order'], ['b%d' % i for i in range(6)])
        part = {'family': 'E', 'layer': 1, 'kind': 'w', 'beta': 1.0, 'direction_file_sha256': DIR_SHA}
        p, cond, gen = self.triv_export('llama3.1-8b', 'llama-parent', bank, part, positions='prompt')
        ent = SX.build_entry({'model': 'llama3.1-8b', 'cell': 'E_L1_s1.00', 'kind': 'triv',
                              'inputs': [{'path': str(p), 'condition': cond, 'generation': str(gen)}]}, self.root / 'records')
        self.assertEqual((ent['identity']['direction_evidence'], ent['identity']['write_positions']), ('sha', 'prompt'))

    def test_foreign_export_refused(self):
        # GPT's repro_manifest: an export of qwen3.8-27b (other parent identity, other bank) offered as llama3.1-8b x
        p, cond, gen = self.triv_export('qwen3.8-27b', 'foreign-parent', 'foreign-bank')
        with self.assertRaises(SystemExit) as cm:
            SX.build_entry({'model': 'llama3.1-8b', 'cell': 'x', 'kind': 'triv',
                            'inputs': [{'path': str(p), 'condition': cond, 'generation': str(gen)}]}, self.root / 'records')
        msg = str(cm.exception)
        self.assertIn('frozen parent identity', msg)
        self.assertIn('model qwen3.8-27b', msg)
        # each identity field alone is enough
        bank = self.cfg['sets']['triv_tune']['bank_sha256']
        for kw, needle in (({'model': 'qwen3.8-27b', 'parent': 'llama-parent', 'bank_sha': bank}, 'model'),
                           ({'model': 'llama3.1-8b', 'parent': 'qwen27-parent', 'bank_sha': bank}, 'parent'),
                           ({'model': 'llama3.1-8b', 'parent': 'llama-parent', 'bank_sha': 'foreign-bank'}, 'bank'),
                           ({'model': 'llama3.1-8b', 'parent': 'llama-parent', 'bank_sha': bank, 'max_new': 64}, 'max_new_tokens'),
                           ({'model': 'llama3.1-8b', 'parent': 'llama-parent', 'bank_sha': bank, 'positions': 'all'}, 'write_positions'),
                           ({'model': 'llama3.1-8b', 'parent': 'llama-parent', 'bank_sha': bank, 'gen_model': 'qwen3.8-27b'}, 'generation')):
            p, cond, gen = self.triv_export(**kw)
            with self.assertRaises(SystemExit, msg=needle) as cm:
                SX.build_entry({'model': 'llama3.1-8b', 'cell': 'x', 'kind': 'triv',
                                'inputs': [{'path': str(p), 'condition': cond, 'generation': str(gen)}]}, self.root / 'records')
            self.assertIn(needle, str(cm.exception))
        # no generation file given -> refused (identity cannot be read)
        p, cond, gen = self.triv_export('llama3.1-8b', 'llama-parent', bank)
        with self.assertRaises(SystemExit):
            SX.build_entry({'model': 'llama3.1-8b', 'cell': 'x', 'kind': 'triv',
                            'inputs': [{'path': str(p), 'condition': cond}]}, self.root / 'records')
        # the answers record's set / token identity must agree with the export's
        with self.assertRaises(SystemExit):
            SX.build_entry({'model': 'llama3.1-8b', 'cell': 'x', 'kind': 'triv', 'max_new_tokens': 64,
                            'inputs': [{'path': str(p), 'condition': cond, 'generation': str(gen)}]}, self.root / 'records')

    def test_manifest_subcommand_removed(self):
        with self.assertRaises(SystemExit):
            SX.main(['manifest', '--batch', 'b', '--entries', 'e.json'])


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
            it = {q: {'answered': 1, 'score_low': 1, 'score_high': 1, 'input': H(q)} for q in it}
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
    if STUBBED:
        print('NOTE: sel_rule.py lacks %s; the review reply section 2.2 stub of this test file is used' % ', '.join(STUBBED))
    else:
        print('NOTE: the real sel_rule.py functions of review reply section 2.2 are used (no stub)')
    unittest.main()
