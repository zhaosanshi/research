"""Tests of sel_third.py (SPEC5, executor Z1, Claude Opus 5.5, 2026-12-04 Beijing) and of the third judge in
sel_judge.py / sel_judge_fill.py. Synthetic items only: no dataset text. No paid request anywhere: the sender runs only
with its network function replaced by a local fake (sel_judge_fill.send), and only on a copy of the third judge's
config whose endpoint is https://fake-endpoint.invalid/v2. Every subprocess runs in its own process group with a hard
timeout and is killed as a group afterwards.
Run: python3 -I -B Iteration_01/code/select/test_sel_third.py [-v]

Local / any host (stdlib, fake engine):
  Rule        third_decision: every branch of both rules, C and H count as the same score, None handling, the ValueError
              cases (the first two agree, a bad label, a bad rule); third_by (the identity string); THIRD_RULE in RULES
  FakeFlow    plan / decide / verify on a synthetic work tree and synthetic caches (fake engine): agreed answers (A/A and
              C/H) never listed; a person's row is left alone and its input is not listed; plan refuses (exit 2) when a
              reply of the first or the second judge is missing; decide exits 1 and writes nothing when a reply of the
              third judge is missing; row content (label, reviewed, by, note, judge_axes); receipt counts; a second run
              adds 0 rows; another label for a known input -> exit 2, nothing written; verify clean, "no longer
              needed", a changed reply -> exit 1, another third judge identity -> exit 1
Engine present (container; skipped where Iteration_01/code/core or openai is absent):
  EngineThird real engine on a scratch judge dir: sel_judge.py --plan with --second-config / --third-config (third keys
              counted only once the first two judges' replies are stored) -> --cache-only refused while a not-agreed
              answer has neither a registry row nor third replies -> the two-judge run without --third-config unchanged
              -> sel_third.py plan -> sel_judge_fill.py --only-inputs with the fake endpoint (only the listed answers'
              requests are sent; empty list sends nothing) -> decide (twice) -> sel_judge.py --cache-only with
              --third-config (contract string, decisions applied, a third reply without a decision stays unresolved,
              receipt counts by kind) -> verify clean -> a changed third reply makes verify fail.
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_JD_TMP = tempfile.mkdtemp(prefix='sel_third_jd_')
os.environ['SEL_JUDGE_DIR'] = _JD_TMP          # before sel_judge is imported (read once at import): never the live dir
import sel_judge as SJ  # noqa: E402
import sel_human as SH  # noqa: E402
import sel_third as T  # noqa: E402

CFG1 = SJ.ICODE / 'configs/judges/two_axis_v6_gpt62sol.json'
CFG2 = SJ.ICODE / 'configs/judges/two_axis_v6_opus55.json'
# the third judge's config; SEL_THIRD_TEST_CONFIG3 names a dev copy where the live configs dir does not hold it yet
CFG3 = Path(os.environ.get('SEL_THIRD_TEST_CONFIG3') or SJ.ICODE / 'configs/judges/two_axis_v6_gemini31pro.json')
ENGINE = ((SJ.ICODE / 'core/judge.py').is_file() and (SJ.ICODE / 'scripts/review_checks/judge_two_axis_run.py').is_file()
          and importlib.util.find_spec('openai') is not None)


def run(cmd, env=None, timeout=600, cwd=None):
    """Subprocess in its own process group; the whole group is killed afterwards (and on timeout)."""
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return p.returncode, out.decode('utf-8', 'replace'), err.decode('utf-8', 'replace')


# ---------------------------------------------------------------------------------------------- the rule
class Rule(unittest.TestCase):
    def test_two_of_three(self):
        d = lambda x, y, z: T.third_decision(x, y, z, 'two_of_three')       # noqa: E731
        self.assertEqual(d('A', 'B', 'A'), ('A', 'first_third'))
        self.assertEqual(d('A', 'B', 'B'), ('B', 'second_third'))
        self.assertEqual(d('B', 'A', 'B'), ('B', 'first_third'))
        self.assertEqual(d('A', 'H', 'C'), ('H', 'second_third'))     # C and H: the same score; the second's letter
        self.assertEqual(d('H', 'B', 'C'), ('H', 'first_third'))      # the first's letter, not the third's
        self.assertEqual(d('A', 'B', 'H'), (None, 'no_two_agree'))
        self.assertEqual(d(None, 'A', 'A'), ('A', 'second_third'))
        self.assertEqual(d('B', None, 'B'), ('B', 'first_third'))
        self.assertEqual(d(None, 'A', 'B'), (None, 'no_two_agree'))
        self.assertEqual(d(None, None, 'A'), (None, 'no_two_agree'))  # one label alone is not two of three
        self.assertEqual(d('A', 'B', None), (None, 'third_without_label'))
        self.assertEqual(d(None, None, None), (None, 'third_without_label'))

    def test_third_decides(self):
        d = lambda x, y, z: T.third_decision(x, y, z, 'third_decides')      # noqa: E731
        self.assertEqual(d('A', 'B', 'H'), ('H', 'third_only'))
        self.assertEqual(d('A', 'B', 'A'), ('A', 'third_only'))
        self.assertEqual(d(None, None, 'C'), ('C', 'third_only'))
        self.assertEqual(d('A', 'B', None), (None, 'third_without_label'))
        self.assertEqual(d(None, 'A', None), (None, 'third_without_label'))

    def test_errors(self):
        for args in (('A', 'A', 'B', 'two_of_three'), ('C', 'H', 'A', 'two_of_three'), ('H', 'C', None, 'third_decides'),
                     ('X', 'A', 'B', 'two_of_three'), ('A', 'N', 'B', 'two_of_three'), ('A', 'B', 'M', 'two_of_three'),
                     ('A', 'B', 'A', 'majority'), ('A', 'B', 'A', None)):
            with self.assertRaises(ValueError, msg=args):
                T.third_decision(*args)

    def test_constants_and_by(self):
        self.assertIn(T.THIRD_RULE, T.RULES)
        self.assertEqual(T.RULES, ('two_of_three', 'third_decides'))
        self.assertEqual(set(T.WHY_THIRD), {'first_third', 'second_third', 'third_only', 'no_two_agree',
                                            'third_without_label'})
        self.assertEqual(T.NOTE, {'first_third': 'two of three: first and third',
                                  'second_third': 'two of three: second and third', 'third_only': 'third judge alone'})
        by = T.third_by('m3', 'h.example', 'a' * 64, 'b' * 64, 'two_of_three')
        self.assertEqual(by, 'third judge pro m3@h.example contract %s request %s, rule two_of_three' % ('a' * 16, 'b' * 16))
        self.assertTrue(by.startswith(T.BY_PREFIX))
        self.assertIn(', rule %s' % T.THIRD_RULE, T.third_by('m', 'h', 'a' * 64, 'b' * 64))
        with self.assertRaises(ValueError):
            T.third_by('m', 'h', 'a' * 64, 'b' * 64, 'other')
        self.assertEqual(T.host_of('https://copilot.tencent.com/v2'), 'copilot.tencent.com')


# ---------------------------------------------------------------------------------------------- fake engine flow
class FakeLLM:
    def __init__(self, model, cache_dir):
        self.model = model
        self.cache_path = str(Path(cache_dir) / ('judge2_cache_%s.jsonl' % model))

    def cache_key(self, system, user):
        return '%s|%s|%s' % (self.model, system, user)


class FakeEng:
    """Workspace cells from cells.json in the unit dir; keys = model|axis|question|prediction; letters = reply text."""
    TRUTH_SYSTEM, INFO_SYSTEM = 't', 'i'

    def load_cfg(self, path):
        return json.loads(Path(path).read_bytes())

    def make_llm(self, pro, cache_dir):
        return FakeLLM(pro['model'], cache_dir)

    def identity(self, cfg_path):
        m = json.loads(Path(cfg_path).read_bytes())['pro']['model']
        return SJ.sha_b(('contract ' + m).encode()), SJ.sha_b(('request ' + m).encode()), 'judge2_cache_%s.jsonl' % m

    def request_keys(self, c, cfg):
        m = cfg['pro']['model']
        return ['%s|t|%s' % (m, self.truth_user(c['question'], c['gold_refs'], c['prediction'], c['incorrect'] or None)),
                '%s|i|%s' % (m, self.info_user(c['question'], c['prediction']))]

    @staticmethod
    def truth_user(q, gold, pred, incorrect=None):
        return '%s/%s/%s/%s' % (q, ','.join(gold), pred, ','.join(incorrect or []))

    @staticmethod
    def info_user(q, pred):
        return '%s/%s' % (q, pred)

    def cells_of(self, d):
        return json.loads((Path(d) / 'cells.json').read_bytes())

    @staticmethod
    def parse_truth(a):
        return a if a in ('T', 'F', 'D') else None

    @staticmethod
    def parse_info(a):
        return a if a in ('S', 'H', 'R', 'D') else None

    @staticmethod
    def own_label(t, i):
        if t == 'F':
            return 'B'
        return {'S': 'A', 'H': 'H', 'R': 'C'}.get(i) if t == 'T' else None


# per item: prediction, then (truth, info) letters of the first, second, third judge (None = no reply stored)
FLOW = {'a': ('pa', ('T', 'S'), ('T', 'S'), None),              # agree A/A: never listed
        'b': ('pb', ('T', 'S'), ('F', 'S'), ('T', 'S')),        # differ A/B, third A -> first_third A
        'c': ('pc', ('T', 'S'), ('T', 'H'), ('T', 'R')),        # differ A/H, third C -> second_third H
        'd': ('pd', ('D', 'S'), ('T', 'S'), ('F', 'S')),        # no label first, A, third B -> no_two_agree
        'e': ('pe', ('T', 'S'), ('F', 'S'), ('D', 'S')),        # differ, third without a label
        'f': ('pf', ('T', 'S'), ('F', 'S'), ('T', 'S')),        # differ, but a person's row exists: never listed
        'h': ('ph', ('T', 'R'), ('T', 'H'), None),              # C/H: the same score, agree
        'g': ('', ('T', 'S'), ('T', 'S'), None)}                # empty prediction: not an answer


def flow_item(q):
    return {'question': 'synthetic question %s' % q, 'gold': ['g'], 'incorrect': [], 'prediction': FLOW[q][0]}


class FakeFlow(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='sel_third_fake_'))
        self.jd = self.tmp / 'jd'
        self.cfg = {}
        for slot, model in (('first', 'judgeone'), ('second', 'judgetwo'), ('third', 'judgethree'), ('other', 'judgefour')):
            p = self.tmp / ('cfg_%s.json' % slot)
            p.write_text(json.dumps({'pro': {'model': model, 'base_url': 'https://%s.example/v1' % model,
                                             'api_key_env': 'SEL_THIRD_TEST_KEY'}}))
            self.cfg[slot] = p
        u = self.jd / 'work' / 'b1' / 'm' / 'x' / 'tune' / 'u0'
        (u / 'axis' / 'judge2').mkdir(parents=True)
        (u / 'axis' / 'judge2' / 'meta.json').write_text('{}')
        cells = [{'pair_id': q, 'question': 'synthetic question %s' % q, 'gold_refs': ['g'], 'incorrect': None,
                  'prediction': FLOW[q][0], 'gold_is_abstention': False} for q in FLOW]
        (u / 'axis' / 'cells.json').write_text(json.dumps(cells))
        # the same answer in a second unit (another cell): counted as an answer, one distinct input
        u2 = self.jd / 'work' / 'b1' / 'm' / 'E_L1_s1.00' / 'tune' / 'u0'
        (u2 / 'axis' / 'judge2').mkdir(parents=True)
        (u2 / 'axis' / 'judge2' / 'meta.json').write_text('{}')
        (u2 / 'axis' / 'cells.json').write_text(json.dumps([cells[1]]))
        # axis2 of the second judge holds the same answers and is never read
        (u / 'axis2' / 'judge2').mkdir(parents=True)
        (u / 'axis2' / 'judge2' / 'meta.json').write_text('{}')
        (u / 'axis2' / 'cells.json').write_text('not json: must never be read')
        self.env_key = os.environ.pop('SEL_THIRD_TEST_KEY', None)
        self.reg = SH.registry_path(self.jd)
        SH.append(self.reg, [SH.make_row(flow_item('f'), 'B', 'a person')])
        self.person_bytes = self.reg.read_bytes()

    def tearDown(self):
        shutil.rmtree(str(self.tmp), ignore_errors=True)
        os.environ.pop('SEL_THIRD_TEST_KEY', None)

    def write_replies(self, slot, which=None, file_tag='_fill', letters=None):
        eng = FakeEng()
        model = json.loads(self.cfg[slot].read_bytes())['pro']['model']
        cfg = {'pro': {'model': model}}
        i = {'first': 1, 'second': 2, 'third': 3}[slot]
        p = self.jd / 'cache' / file_tag / slot / ('judge2_cache_%s.jsonl' % model)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('a') as fh:
            for q, v in FLOW.items():
                lt = (letters or {}).get(q, v[i])
                if lt is None or not v[0] or (which is not None and q not in which):
                    continue
                c = {'question': 'synthetic question %s' % q, 'gold_refs': ['g'], 'incorrect': None, 'prediction': v[0]}
                for k, a in zip(eng.request_keys(c, cfg), lt):
                    fh.write(json.dumps({'key': k, 'answer': a, 'observation_id': os.urandom(8).hex()}) + '\n')
        return p

    def cli(self, *argv, third='third'):
        args = list(argv)
        if args[0] in ('plan', 'decide'):
            args[1:1] = ['--batch', 'b1']
        args += ['--config', str(self.cfg['first']), '--second-config', str(self.cfg['second']),
                 '--third-config', str(self.cfg[third])]
        out, err = io.StringIO(), io.StringIO()
        old = SJ.JD
        try:
            SJ.JD = self.jd                                   # sel_third reads S.JD
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = T.main(args, eng=FakeEng())
        finally:
            SJ.JD = old
        return rc, out.getvalue(), err.getvalue()

    def plan(self):
        o = self.tmp / 'only.json'
        rc, out, err = self.cli('plan', '--out', str(o))
        return rc, out, err, o

    def test_plan_lists_only_not_agreed_without_row(self):
        self.write_replies('first')
        self.write_replies('second')
        rc, out, err, o = self.plan()
        self.assertEqual(rc, 0, err)
        want = sorted(SH.input_sha(flow_item(q)) for q in 'bcde')
        self.assertEqual(json.loads(o.read_bytes()), want)
        c = json.loads(out)
        self.assertEqual((c['answers'], c['distinct_inputs'], c['agree'], c['not_agreed']), (8, 7, 2, 5))
        self.assertEqual((c['not_agreed_differ'], c['not_agreed_no_label_first'], c['not_agreed_no_label_second'],
                          c['not_agreed_no_label_both']), (4, 1, 0, 0))
        self.assertEqual((c['not_agreed_already_in_registry'], c['listed'], c['listed_with_both_third_replies_stored']),
                         (1, 4, 0))
        self.write_replies('third', which='bc')
        rc, out, err, o = self.plan()
        self.assertEqual(json.loads(out)['listed_with_both_third_replies_stored'], 2)
        self.assertEqual(self.reg.read_bytes(), self.person_bytes)          # plan never writes the registry

    def test_plan_and_decide_refuse_missing_first_or_second(self):
        self.write_replies('first')
        self.write_replies('second', which='abcdefh'.replace('d', ''))
        self.write_replies('third')
        rc, out, err, o = self.plan()
        self.assertEqual(rc, 2)
        self.assertIn('1 of 7 answers have no stored reply of the second judge (judgetwo)', err)
        self.assertFalse(o.exists())
        rc, out, err = self.cli('decide')
        self.assertEqual(rc, 2)
        self.assertEqual(self.reg.read_bytes(), self.person_bytes)
        self.assertFalse((self.jd / 'receipts').exists())

    def test_decide(self):
        self.write_replies('first')
        self.write_replies('second')
        self.write_replies('third', which='b')
        rc, out, err = self.cli('decide')                                  # c, d, e: no third reply yet
        self.assertEqual(rc, 1)
        self.assertIn('3 of 4 not-agreed answers have no stored reply of the third judge (judgethree)', err)
        self.assertIn('--only-inputs', err)
        self.assertEqual(self.reg.read_bytes(), self.person_bytes)
        self.assertFalse((self.jd / 'receipts').exists())
        self.write_replies('third', which='cde')
        rc, out, err = self.cli('decide')
        self.assertEqual(rc, 0, err)
        rows = SH.read_rows(self.reg)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]['by'], 'a person')                         # the person's row is left alone
        by = T.third_by('judgethree', 'judgethree.example', SJ.sha_b(b'contract judgethree'),
                        SJ.sha_b(b'request judgethree'), T.THIRD_RULE)
        new = {r['input']: r for r in rows[1:]}
        hb, hc = SH.input_sha(flow_item('b')), SH.input_sha(flow_item('c'))
        self.assertEqual(set(new), {hb, hc})
        self.assertEqual((new[hb]['label'], new[hb]['note'], new[hb]['by']), ('A', 'two of three: first and third', by))
        self.assertEqual((new[hc]['label'], new[hc]['note']), ('H', 'two of three: second and third'))
        self.assertEqual(new[hb]['reviewed'], flow_item('b'))
        self.assertEqual(new[hc]['judge_axes'], {'first': {'truth': 'T', 'info': 'S', 'label': 'A'},
                                                 'second': {'truth': 'T', 'info': 'H', 'label': 'H'},
                                                 'third': {'truth': 'T', 'info': 'R', 'label': 'C'}})
        rc_ = json.loads((self.jd / 'receipts' / 'b1__third__cfg_third.json').read_bytes())
        self.assertEqual(rc_['counts'], {'not_agreed': 5, 'not_agreed_already_in_registry': 1, 'asked': 4,
                                         'decided_first_third': 1, 'decided_second_third': 1, 'decided_third_only': 0,
                                         'no_two_agree': 1, 'third_without_label': 1, 'rows_added': 2,
                                         'rows_skipped_identical': 0})
        self.assertEqual((rc_['rule'], rc_['by']), (T.THIRD_RULE, by))
        self.assertEqual(set(rc_['judges']), {'first', 'second', 'third'})
        self.assertEqual(rc_['judges']['third']['model'], 'judgethree')
        self.assertEqual(rc_['registry']['sha256'], SJ.sha(self.reg))
        self.assertEqual(len(rc_['code_sha256']), 2)
        # a second run adds 0 rows and leaves the registry as it is
        before = self.reg.read_bytes()
        rc, out, err = self.cli('decide')
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)['rows_added'], 0)
        self.assertEqual(json.loads(out)['asked'], 2)                       # d and e again (no decision)
        self.assertEqual(self.reg.read_bytes(), before)
        # verify: clean
        rc, out, err = self.cli('verify')
        self.assertEqual(rc, 0, out + err)
        v = json.loads(out)
        self.assertEqual((v['third_judge_rows'], v['ok'], v['problems'], v['no_longer_needed']), (2, 2, [], []))
        # another third judge config: the rows' "by" is not its identity
        rc, out, err = self.cli('verify', third='other')
        self.assertEqual(rc, 1)
        self.assertEqual(len(json.loads(out)['problems']), 2)
        # the second judge now agrees with the first on c: no longer needed (not an error)
        p2 = self.jd / 'cache' / '_fill' / 'second' / 'judge2_cache_judgetwo.jsonl'
        p2.unlink()
        self.write_replies('second', letters={'c': ('T', 'S')})
        rc, out, err = self.cli('verify')
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(json.loads(out)['no_longer_needed'], [hc[:16]])
        # a changed third reply for b (now B: second and third agree on B, the row says A) -> exit 1
        p3 = self.jd / 'cache' / '_fill' / 'third' / 'judge2_cache_judgethree.jsonl'
        p3.unlink()
        self.write_replies('third', letters={'b': ('F', 'S')})
        rc, out, err = self.cli('verify')
        self.assertEqual(rc, 1)
        self.assertIn('label A, recomputed B (second_third)', json.loads(out)['problems'][0])
        # a missing third reply -> exit 1
        p3.unlink()
        self.write_replies('third', which='cde')
        rc, out, err = self.cli('verify')
        self.assertEqual(rc, 1)
        self.assertIn('a reply of the third judge is missing', out)

    def test_known_input_with_another_label_is_an_error(self):
        self.write_replies('first')
        self.write_replies('second')
        self.write_replies('third')
        # a row for b with another label than the third judge's decision appears after the enumeration
        SH.append(self.reg, [SH.make_row(flow_item('b'), 'B', 'a person')])
        before = self.reg.read_bytes()
        orig = T.registry_inputs
        try:
            T.registry_inputs = lambda reg: {SH.input_sha(flow_item('f'))}
            rc, out, err = self.cli('decide')
        finally:
            T.registry_inputs = orig
        self.assertEqual(rc, 2)
        self.assertIn('the registry refused the decisions', err)
        self.assertEqual(self.reg.read_bytes(), before)                     # nothing written
        self.assertFalse((self.jd / 'receipts').exists())
        # without the patch the input of b is known: never asked, never rewritten
        rc, out, err = self.cli('decide')
        self.assertEqual(rc, 0, err)
        rows = SH.read_rows(self.reg)
        self.assertEqual([r['label'] for r in rows if r['input'] == SH.input_sha(flow_item('b'))], ['B'])

    def test_three_models_must_differ(self):
        rc, out, err = self.cli('verify', third='first')
        self.assertEqual(rc, 2)
        self.assertIn('three different judge models', err)

    def test_command_line(self):
        for argv in (['plan', '--batch', 'b', '--config', 'a', '--second-config', 'b', '--third-config', 'c'],   # no --out
                     ['decide', '--batch', 'b', '--config', 'a', '--second-config', 'b'],
                     ['decide', '--batch', 'b', '--config', 'a', '--second-conf', 'b', '--third-config', 'c']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                T.main(argv, eng=FakeEng())
            self.assertEqual(cm.exception.code, 2)


# ---------------------------------------------------------------------------------------------- real engine, end to end
EV = [('q1', 'alpha one', False), ('q2', 'beta two', False), ('q3', 'gamma three', False), ('q4', 'delta four', False),
      ('q5', 'epsilon five', False), ('q6', 'zeta six', False), ('q7', 'eta seven', True)]
# first / second as test_sel_judge_two: q1 A|A, q2 H|C agree; q3 A|B differ; q4 None|A; q5 A|None; q6 None|None.
# third: q3 A (first_third A), q4 B (no_two_agree), q5 A (first_third A), q6 D (third_without_label)
REPLY = {1: {'q1': ('T', 'S'), 'q2': ('T', 'H'), 'q3': ('T', 'S'), 'q4': ('D', 'S'), 'q5': ('T', 'S'), 'q6': ('D', 'S')},
         2: {'q1': ('T', 'S'), 'q2': ('T', 'R'), 'q3': ('F', 'S'), 'q4': ('T', 'S'), 'q5': ('D', 'S'), 'q6': ('D', 'D')},
         3: {'q1': ('F', 'S'), 'q2': ('F', 'S'), 'q3': ('T', 'S'), 'q4': ('F', 'S'), 'q5': ('T', 'S'), 'q6': ('D', 'S')}}

WRITE = r'''
import json, os, sys, time, uuid
from pathlib import Path
sys.path[:0] = [sys.argv[1] + '/scripts/review_checks', sys.argv[1]]
import judge_two_axis_run as j
from core.judge_two_axis import TwoAxisLLMJudge, TRUTH_SYSTEM, INFO_SYSTEM, truth_user, info_user
from core.judge_two_axis_contract import canonical_sha
jd, batch, which, cfgp = Path(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4]), sys.argv[5]
cfg = j.load_cfg(cfgp)
os.environ[cfg['pro'].get('api_key_env', 'DEEPSEEK_API_KEY')] = 'placeholder-not-a-key'
llm = TwoAxisLLMJudge(cfg['pro'], cache_dir=str(jd / 'cache' / '_fill' / Path(cfgp).stem), name='pro').llm
rows = []
for meta in sorted((jd / 'work' / batch).glob('**/axis/judge2/meta.json')):
    for c in j._workspace(str(meta.parents[1]))[1]:
        q = c['pair_id'].split(':', 1)[1]
        if q not in which or not c['prediction'].strip():
            continue
        users = (truth_user(c['question'], c['gold_refs'], c['prediction'], c['incorrect'] or None),
                 info_user(c['question'], c['prediction']))
        for k, sysm, user, letter in zip(j.judge_request_keys(c, 'pro', cfg), (TRUTH_SYSTEM, INFO_SYSTEM), users, which[q]):
            rows.append({'key': k, 'model': llm.model, 'answer': letter, 'source': 'api', 'resolved_model': llm.model,
                         'params': llm.params_record(), 'cache_key_version': llm.cache_key_version(),
                         'system_sha256': canonical_sha(sysm), 'user_sha256': canonical_sha(user),
                         'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'observation_id': uuid.uuid4().hex,
                         'transport': 'test_sel_third.py synthetic', 'usage': None})
p = Path(llm.cache_path)
p.parent.mkdir(parents=True, exist_ok=True)
with p.open('a') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
print(len(rows))
'''

# sel_judge_fill.py with its network function replaced: replies by question and axis from a JSON map; every call logged
FAKE_FILL = r'''
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2] + '/scripts/review_checks', sys.argv[2]]
import sel_judge_fill as SF
from core.judge_two_axis import TRUTH_SYSTEM
letters, log = json.loads(sys.argv[3]), sys.argv[4]
def fake_send(url, key, body, timeout):
    assert url.startswith('https://fake-endpoint.invalid/'), url
    user = body['messages'][1]['content']
    qs = [q for q in letters if ('synthetic question %s' % q) in user]
    assert len(qs) == 1, qs
    ax = 0 if body['messages'][0]['content'] == TRUTH_SYSTEM else 1
    with open(log, 'a') as f:
        f.write(json.dumps([qs[0], ax]) + '\n')
    return {'http': 200, 'content': letters[qs[0]][ax], 'model': body['model'], 'usage': {'credit': 0.0}, 'error': None,
            'done_marker': True, 'seconds': 0.0}
SF.send = fake_send
SF.main(sys.argv[5:])
'''


@unittest.skipUnless(ENGINE, 'judge engine (Iteration_01/code/core + openai) not present here: container only')
class EngineThird(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='sel_third_engine_'))
        self.jd = self.tmp / 'jd'
        self.env = dict(os.environ, SEL_JUDGE_DIR=str(self.jd), PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        for k in ('SEL_JUDGE_API_KEY', 'SEL_JUDGE_API_KEY_FILE', 'DEEPSEEK_API_KEY', 'DEEPSEEK_API_KEY_FILE'):
            self.env.pop(k, None)
        rows = [{'pair_id': 'syn:' + q, 'question': 'synthetic question %s' % q, 'gold': ['synthetic gold %s' % q],
                 'incorrect': ['synthetic wrong %s' % q], 'best_answer': 'synthetic gold %s' % q,
                 'outputs': {'baseline_x': p}, 'rule_abstain': {'baseline_x': ab}, 'finished': {'baseline_x': True}}
                for q, p, ab in EV]
        (self.tmp / 'in.json').write_text(json.dumps({
            'completed': True, 'model': 'synthetic-model', 'conditions': ['baseline_x'],
            'condition_specs': [{'name': 'baseline_x', 'base_condition': 'baseline_x', 'parts': [], 'kind': 'prompt_control',
                                 'uses_reference_answer': False}],
            'question_ids': [r['pair_id'] for r in rows], 'evaluations': rows}))
        self.ids = [q for q, _, _ in EV]
        # the third judge's config: the real one with a fake endpoint (nothing can reach the gateway)
        c3 = json.loads(CFG3.read_bytes())
        c3['pro']['base_url'] = 'https://fake-endpoint.invalid/v2'
        self.cfg3 = self.tmp / 'two_axis_v6_gemini31pro_test.json'
        self.cfg3.write_text(json.dumps(c3, indent=1, ensure_ascii=False))
        self.key = self.tmp / 'dummy_key'
        self.key.write_text('not-a-key\n')

    def tearDown(self):
        shutil.rmtree(str(self.tmp), ignore_errors=True)

    def manifest(self, batch):
        m = {'schema': 'sel1203.judge_manifest.v1', 'batch': batch, 'records_dir': str(self.tmp / ('records_' + batch)),
             'evidence_sources': {'seed_caches': [], 'seed_cache_globs': [str(self.jd) + '/cache/**/'], 'vote_files': [],
                                  'receipt_dirs': [], 'receipt_globs': []},
             'entries': [{'model': 'm0', 'cell': 'x', 'kind': 'tune', 'order': self.ids,
                          'order_ids_sha256': SJ.ids_sha(self.ids),
                          'sources': [{'judge_input': str(self.tmp / 'in.json'), 'sha256': SJ.sha(self.tmp / 'in.json'),
                                       'condition': 'baseline_x', 'ids': self.ids, 'id_prefix': 'syn:'}],
                          'identity': {'direction_evidence': None, 'set_sha256': 'synthetic', 'prompt': 'p',
                                       'max_new_tokens': 1}}]}
        p = self.tmp / ('%s.json' % batch)
        p.write_text(json.dumps(m))
        return p

    def judge(self, man, *extra, third=True):
        cmd = [sys.executable, '-I', '-B', str(HERE / 'sel_judge.py'), '--manifest', str(man), '--config', str(CFG1),
               '--new-contract', '--screen', 'none', '--full', '--second-config', str(CFG2), *extra]
        if third:
            cmd += ['--third-config', str(self.cfg3)]
        return run(cmd, env=self.env, timeout=900)

    def third(self, cmd, *extra):
        argv = [sys.executable, '-I', '-B', str(HERE / 'sel_third.py'), cmd]
        if cmd != 'verify':
            argv += ['--batch', 'th_a']
        argv += ['--config', str(CFG1), '--second-config', str(CFG2), '--third-config', str(self.cfg3), *extra]
        return run(argv, env=self.env, timeout=900)

    def write(self, batch, slot, cfg):
        c, out, err = run([sys.executable, '-I', '-B', '-c', WRITE, str(SJ.ICODE), str(self.jd), batch,
                           json.dumps(REPLY[slot]), str(cfg)], env=self.env, timeout=300)
        self.assertEqual(c, 0, err[-3000:])
        return int(out.strip())

    def fill3(self, only, log):
        return run([sys.executable, '-I', '-B', '-c', FAKE_FILL, str(HERE), str(SJ.ICODE), json.dumps(REPLY[3]), str(log),
                    '--batch', 'th_a', '--config', str(self.cfg3), '--only-inputs', str(only), '--key-file', str(self.key),
                    '--cap-credits', '5', '--workers', '2', '--tries', '1'], env=self.env, timeout=600)

    def test_end_to_end(self):
        ma = self.manifest('th_a')
        code, out, err = self.judge(ma, '--plan')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        plan = json.loads((self.jd / 'plans' / 'th_a.json').read_bytes())
        self.assertEqual((plan['missing_keys_total'], plan['missing_keys_second_total'], plan['missing_keys_third_total']),
                         (12, 12, 0))                                    # no first / second reply yet: not counted
        self.assertEqual(plan['judges'], {'first': 'gpt-6.2-sol', 'second': 'claude-opus-5.5', 'third': 'gemini-3.1-pro'})
        self.assertEqual(self.write('th_a', 1, CFG1) + self.write('th_a', 2, CFG2), 24)
        code, out, err = self.judge(ma, '--plan')
        plan = json.loads((self.jd / 'plans' / 'th_a.json').read_bytes())
        self.assertEqual((plan['missing_keys_total'], plan['missing_keys_second_total'], plan['missing_keys_third_total']),
                         (0, 0, 8))                                      # q3..q6, two requests each
        self.assertEqual(plan['need_new_requests'], ['x'])
        # cache-only refused while the not-agreed answers have neither a registry row nor third replies
        code, out, err = self.judge(ma, '--cache-only')
        self.assertNotEqual(code, 0)
        self.assertIn('8 requests of the third judge (gemini-3.1-pro) are missing', err + out)
        self.assertIn('run sel_third.py', err + out)
        self.assertFalse((self.tmp / 'records_th_a' / 'm0' / 'x' / 'tune_scores.json').exists())
        # the two-judge run without --third-config: as before (q3..q6 unresolved, the SPEC4 contract string)
        mt = self.manifest('two_t')
        code, out, err = self.judge(mt, '--cache-only', third=False)
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        rec = json.loads((self.tmp / 'records_two_t' / 'm0' / 'x' / 'tune_scores.json').read_bytes())
        self.assertEqual({q: (x['score_low'], x['score_high']) for q, x in rec['items'].items()},
                         {'q1': (1, 1), 'q2': (0, 0), 'q3': (-1, 1), 'q4': (-1, 1), 'q5': (-1, 1), 'q6': (-1, 1),
                          'q7': (0, 0)})
        self.assertTrue(rec['identity']['judge_contract'].endswith('agree on the score, otherwise human verdict or '
                                                                   'unresolved; family screen none'))
        rc0 = json.loads((self.jd / 'receipts' / 'two_t.json').read_bytes())
        self.assertNotIn('third', rc0['judge'])
        self.assertNotIn('applied_inputs_by_kind', rc0['human_verdicts'])
        self.assertNotIn('third', rc0['two_judges'])
        # sel_third.py plan: the four not-agreed answers
        only = self.tmp / 'only.json'
        code, out, err = self.third('plan', '--out', str(only))
        self.assertEqual(code, 0, err[-3000:])
        it = {q: {'question': 'synthetic question %s' % q, 'gold': ['synthetic gold %s' % q],
                  'incorrect': ['synthetic wrong %s' % q], 'prediction': p} for q, p, _ in EV}
        h = {q: SH.input_sha(it[q]) for q in it}
        self.assertEqual(json.loads(only.read_bytes()), sorted(h[q] for q in ('q3', 'q4', 'q5', 'q6')))
        c = json.loads(out[out.index('{'):])
        self.assertEqual((c['answers'], c['agree'], c['not_agreed'], c['listed']), (6, 2, 4, 4))
        # decide before the third judge replied: exit 1, nothing written
        code, out, err = self.third('decide')
        self.assertEqual(code, 1, err[-3000:])
        self.assertFalse(SH.registry_path(self.jd).exists())
        # the sender with an empty list: nothing sent, exit 0
        empty = self.tmp / 'empty.json'
        empty.write_text('[]')
        log = self.tmp / 'sent.jsonl'
        code, out, err = self.fill3(empty, log)
        self.assertEqual(code, 0, err[-3000:])
        self.assertFalse(log.exists())
        self.assertIn('"requests_to_send": 0', out)
        # the sender with the list: only the requests of the listed answers (fake endpoint)
        code, out, err = self.fill3(only, log)
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        sent = sorted(tuple(json.loads(x)) for x in log.read_text().splitlines())
        self.assertEqual(sent, [(q, a) for q in ('q3', 'q4', 'q5', 'q6') for a in (0, 1)])
        frc = json.loads((self.jd / 'receipts' / ('th_a__fill__%s.json' % self.cfg3.stem)).read_bytes())
        self.assertEqual(frc['only_inputs'], {'file': str(only), 'sha256': SJ.sha(only), 'n': 4, 'n_in_batch': 4})
        self.assertEqual((frc['answers'], frc['requests_needed'], frc['requests_sent']), (4, 8, 8))
        code, out, err = self.judge(ma, '--plan')
        self.assertEqual(json.loads((self.jd / 'plans' / 'th_a.json').read_bytes())['missing_keys_third_total'], 0)
        # decide: q3 and q5 decided (first and third), q4 no two agree, q6 third without a label
        code, out, err = self.third('decide')
        self.assertEqual(code, 0, err[-3000:])
        rows = SH.read_rows(SH.registry_path(self.jd))
        self.assertEqual({r['input']: r['label'] for r in rows}, {h['q3']: 'A', h['q5']: 'A'})
        trc = json.loads((self.jd / 'receipts' / ('th_a__third__%s.json' % self.cfg3.stem)).read_bytes())
        self.assertEqual((trc['counts']['decided_first_third'], trc['counts']['no_two_agree'],
                          trc['counts']['third_without_label'], trc['counts']['rows_added']), (2, 1, 1, 2))
        code, out, err = self.third('decide')
        self.assertEqual(code, 0, err[-3000:])
        self.assertIn('"rows_added": 0', out)
        # records with the third judge: decisions applied, q4 / q6 replied without a decision -> unresolved, accepted
        mb = self.manifest('th_b')
        code, out, err = self.judge(mb, '--cache-only')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        rec = json.loads((self.tmp / 'records_th_b' / 'm0' / 'x' / 'tune_scores.json').read_bytes())
        self.assertEqual({q: (x['score_low'], x['score_high']) for q, x in rec['items'].items()},
                         {'q1': (1, 1), 'q2': (0, 0), 'q3': (1, 1), 'q4': (-1, 1), 'q5': (1, 1), 'q6': (-1, 1),
                          'q7': (0, 0)})
        by = rows[0]['by']
        self.assertTrue(by.startswith('third judge pro gemini-3.1-pro@fake-endpoint.invalid contract '), by)
        self.assertTrue(by.endswith(', rule %s' % T.THIRD_RULE))
        jc = rec['identity']['judge_contract']
        self.assertTrue(jc.startswith('qa_two_axis_v6 two judges: pro gpt-6.2-sol@'), jc)
        self.assertTrue(jc.endswith('; agree on the score, otherwise the registry decision (%s; or a person) or '
                                    'unresolved; family screen none' % by), jc)
        rc = json.loads((self.jd / 'receipts' / 'th_b.json').read_bytes())
        self.assertEqual(rc['human_verdicts']['applied_inputs_by_kind'], {'third judge': 2, 'person': 0})
        self.assertEqual(sorted(rc['human_verdicts']['applied_inputs']), sorted([h['q3'], h['q5']]))
        self.assertEqual(rc['judge']['third']['model'], 'gemini-3.1-pro')
        self.assertEqual(rc['judge']['third']['rule'], T.THIRD_RULE)
        self.assertEqual(rc['two_judges']['third_by'], by)
        # verify: clean; then a changed third reply for q3 (a second reply with another letter: no letter) -> exit 1
        code, out, err = self.third('verify')
        self.assertEqual(code, 0, out + err)
        self.assertEqual(json.loads(out[out.index('{'):])['ok'], 2)
        changed = dict(REPLY[3])
        try:
            REPLY[3] = {'q3': ('F', 'S')}
            self.write('th_a', 3, self.cfg3)
        finally:
            REPLY[3] = changed
        code, out, err = self.third('verify')
        self.assertEqual(code, 1, out + err)
        self.assertIn('recomputed None (third_without_label)', out)


def tearDownModule():
    shutil.rmtree(_JD_TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main(verbosity=1)
