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
              needed", a changed reply -> exit 1, another third judge identity -> refused, exit 2 (SPEC8; was exit 1)
              SPEC8 (executor V1, 2026-12-05 Beijing), sel_judge.Run.setup run in-process with SetupEngine for the
              engine: fix 1 -- the third judge's index holds exactly the files sel_third.py reads (<JD>/cache/**/<name>),
              not a seed dir outside <JD>/cache (the archive of the same config); fix 2 -- a registry row of another
              third judge (other contract / rule / model, also for an input of no batch) makes sel_third.py plan /
              decide / verify refuse (exit 2, one line, nothing written); in sel_judge.py's setup rows of exactly this
              third judge and a person's row are used, a row of another third judge or any third-judge row without
              --third-config (two judges, one judge) is refused (exit 2, one line on stderr) before any index
Engine present (container; skipped where Iteration_01/code/core or openai is absent):
  EngineThird real engine on a scratch judge dir: sel_judge.py --plan with --second-config / --third-config (third keys
              counted only once the first two judges' replies are stored) -> --cache-only refused while a not-agreed
              answer has neither a registry row nor third replies -> the two-judge run without --third-config unchanged
              -> sel_third.py plan -> sel_judge_fill.py --only-inputs with the fake endpoint (only the listed answers'
              requests are sent; empty list sends nothing) -> decide (twice) -> sel_judge.py --cache-only with
              --third-config (contract string, decisions applied, a third reply without a decision stays unresolved,
              receipt counts by kind) -> verify clean -> a changed third reply makes verify fail.
              SPEC8 fix 1 (archive): the third judge's replies only in a seed dir outside <JD>/cache -> sel_judge.py
              --plan counts them missing (8), --cache-only refuses, sel_third.py decide exit 1; with the replies under
              <JD>/cache and the rows of decide -> accepted; the receipt's third-judge files = sel_third.py's list.
              SPEC8 fix 2 (registry): rows of this third judge and a person's row used; a row of another third judge ->
              sel_judge.py --cache-only and --plan exit 2 (no work unit, no record), without --third-config (two
              judges, one judge) exit 2, sel_third.py plan / decide / verify exit 2; nothing written.
              SPEC10 (executor T1, 2026-12-05): after the changed third reply, sel_judge.py --cache-only refuses the
              stale row before any record (exit 2) and decide refuses; with every third reply gone, --plan counts all
              four answers (the rows of q3 / q5 do not exempt them) and --cache-only refuses; --print-contract prints
              exactly the records' identity.judge_contract.
SPEC10 (executor T1, 2026-12-05 Beijing), local:
  FakeFlow    a stale row of this third judge (GPT repro_stale_third.py path 1): plan lists it again, decide refuses
              (exit 2, one line, nothing written), decide runs again once the stale row is archived; rows of this third
              judge without third replies (path 2): listed, decide exit 1; sel_judge.py --print-contract in-process
              (= Run.setup's contract string; no manifest; nothing written; --config required). Pinned SPEC8 / SPEC5
              expectations changed: the count key not_agreed_already_in_registry is not_agreed_with_person_row; decide's
              second run asks 4 (b, c recomputed, machine_rows_confirmed 2), was 2; plan lists b, c, d, e, was d, e.
  SharedDecision  sel_judge.Run.third_pass and sel_third.py's decide functions give the same decision on one synthetic
              tree for every combination of first / second / third label (A, B, C, H, None; third also None by two
              letters and no reply), the same missing inputs; decide's rows = sel_judge's decisions, none stale.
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
import types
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


class SetupEngine:
    """Stands in for sel_judge.Engine in Run.setup (SPEC8 tests; no engine import, never called): the identity and the
    cache file name FakeEng gives sel_third.py for the same config, so both programs name a judge the same way."""

    def __init__(self, config_path, child_env, log):
        self.contract_sha, self.request_sha, self.cache_name = FakeEng().identity(config_path)


def outside_item():
    """A synthetic judged content that is in no batch of the tests (the registry is checked as a whole)."""
    return {'question': 'synthetic question outside', 'gold': ['g'], 'incorrect': [], 'prediction': 'p outside'}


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
        self.assertEqual((c['not_agreed_with_person_row'], c['listed'], c['listed_with_both_third_replies_stored'],
                          c['listed_with_machine_row']), (1, 4, 0, 0))       # SPEC10: key renamed, new count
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
        self.assertEqual(rc_['counts'], {'not_agreed': 5, 'not_agreed_with_person_row': 1, 'asked': 4,
                                         'decided_first_third': 1, 'decided_second_third': 1, 'decided_third_only': 0,
                                         'no_two_agree': 1, 'third_without_label': 1, 'machine_rows_confirmed': 0,
                                         'rows_added': 2, 'rows_skipped_identical': 0})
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
        # SPEC10 (was 2, d and e only): b and c have rows of this third judge and are recomputed (the same labels)
        self.assertEqual((json.loads(out)['asked'], json.loads(out)['machine_rows_confirmed']), (4, 2))
        self.assertEqual(self.reg.read_bytes(), before)
        # verify: clean
        rc, out, err = self.cli('verify')
        self.assertEqual(rc, 0, out + err)
        v = json.loads(out)
        self.assertEqual((v['third_judge_rows'], v['ok'], v['problems'], v['no_longer_needed']), (2, 2, [], []))
        # another third judge config: the rows' "by" is not its identity -> refused before anything (SPEC8: exit 2; it
        # was exit 1 with two "problems" before)
        rc, out, err = self.cli('verify', third='other')
        self.assertEqual(rc, 2, out + err)
        self.assertEqual(out, '')
        self.assertIn('the registry holds 2 rows of a third judge other than this one (first differing by: %r' % by, err)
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
        # SPEC10: decide recomputes b (its row says A, the current replies say B) -> refused, nothing written
        before = self.reg.read_bytes()
        rc, out, err = self.cli('decide')
        self.assertEqual((rc, out), (2, ''), err)
        self.assertIn('row label A, recomputed B (second_third)', err)
        self.assertEqual(self.reg.read_bytes(), before)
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

    # ---- SPEC8 (executor V1, 2026-12-05 Beijing)
    def cur_by(self, model='judgethree', rule=None, contract=None):
        return T.third_by(model, '%s.example' % model, SJ.sha_b(('contract ' + (contract or model)).encode()),
                          SJ.sha_b(('request ' + model).encode()), rule)

    def judge_setup(self, third='third', second=True, seeds=(), globs=()):
        """sel_judge.Run.setup on this tree (output root = self.jd) with SetupEngine for the engine: -> (run, the
        SystemExit it raised or None, stdout, stderr)."""
        man = self.tmp / 'manifest_b1.json'
        man.write_text(json.dumps({'schema': 'sel1203.judge_manifest.v1', 'batch': 'b1',
                                   'records_dir': str(self.tmp / 'records'), 'entries': [],
                                   'evidence_sources': {'seed_caches': [str(s) for s in seeds],
                                                        'seed_cache_globs': list(globs), 'vote_files': [],
                                                        'receipt_dirs': [], 'receipt_globs': []}}))
        a = types.SimpleNamespace(manifest=str(man), config=str(self.cfg['first']),
                                  second_config=str(self.cfg['second']) if second else None,
                                  third_config=str(self.cfg[third]) if third else None, new_contract=True,
                                  screen='none', cache_only=True, plan=True, model=None, base_url=None, key_file=None,
                                  cap_cny=None, offpeak=False, batch_size=200, full=True)
        out, err, exc = io.StringIO(), io.StringIO(), None
        old = SJ.JD, SJ.Engine
        try:
            SJ.JD, SJ.Engine = self.jd, SetupEngine
            r = SJ.Run(a)
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    r.setup()
                except SystemExit as e:
                    exc = e
        finally:
            SJ.JD, SJ.Engine = old
        return r, exc, out.getvalue(), err.getvalue()

    def test_judge_third_index_is_the_files_sel_third_reads(self):
        """Fix 1: sel_judge.py's third index = every <JD>/cache/**/<third cache name>, the list sel_third.py reads;
        a seed dir outside <JD>/cache (the archive of the same config) is never read for the third judge."""
        self.write_replies('first')
        self.write_replies('second')
        arch = self.tmp / 'archive' / 'old'
        p = self.write_replies('third')                                   # every third reply, then moved away
        arch.mkdir(parents=True)
        shutil.move(str(p), str(arch / p.name))
        src = dict(seeds=[arch], globs=[str(self.jd) + '/cache/**/'])    # the archive and <JD>/cache are both seeds
        r, exc, out, err = self.judge_setup(**src)
        self.assertIsNone(exc, err)
        J3 = T.Judge(FakeEng(), self.cfg['third'], self.jd)
        J3.load([])
        self.assertEqual(J3.files, [])
        self.assertEqual((r.index3.sources, dict(r.index3.rows)), ([], {}))        # before SPEC8: the archive's rows
        self.assertTrue(r.index.rows and r.index2.rows)                    # the first two indexes: the seed dirs, as before
        self.assertIn('seed index (third judge) 0 keys from 0 caches read from %s/**/judge2_cache_judgethree.jsonl '
                      '(the files sel_third.py reads; not the seed dirs)' % SJ.rel(self.jd / 'cache'), out)
        # replies in both places: two files under <JD>/cache (b, c in the fill layout; d in a unit-cache layout) and the
        # archive (every answer): both programs read exactly the two files
        pa = self.write_replies('third', which='bc')
        pb = self.write_replies('third', which='d', file_tag='b1/m/x/tune/u00000_00008_s0__j3')
        r, exc, out, err = self.judge_setup(**src)
        self.assertIsNone(exc, err)
        J3.load([])
        self.assertEqual(J3.files, sorted([pa, pb]))
        self.assertEqual([s['path'] for s in r.index3.sources], [SJ.rel(x) for x in J3.files])
        eng, cfg3 = FakeEng(), {'pro': {'model': 'judgethree'}}
        want = {k for q in 'bcd' for k in eng.request_keys({'question': 'synthetic question %s' % q, 'gold_refs': ['g'],
                                                             'incorrect': None, 'prediction': FLOW[q][0]}, cfg3)}
        self.assertEqual(set(r.index3.rows), want)                         # e and f: only in the archive, not seen
        self.assertEqual(SJ.judge_dir_cache_files(self.jd, 'judge2_cache_judgethree.jsonl'), J3.files)

    def test_rows_of_another_third_judge_refused_by_sel_third(self):
        """Fix 2 in sel_third.py: a registry row of another third judge (other contract, other rule, other model) ->
        plan / decide / verify refuse with exit 2 and one line; nothing written."""
        self.write_replies('first')
        self.write_replies('second')
        self.write_replies('third')
        rc, out, err = self.cli('decide')
        self.assertEqual(rc, 0, err)                                       # b and c: rows of this third judge
        base = self.reg.read_bytes()
        rcp = self.jd / 'receipts' / 'b1__third__cfg_third.json'
        rc_bytes = rcp.read_bytes()
        cur = self.cur_by()
        others = (self.cur_by(contract='another'), self.cur_by(rule=[x for x in T.RULES if x != T.THIRD_RULE][0]),
                  self.cur_by(model='judgefour'))
        only = self.tmp / 'only.json'
        for other in others:
            self.assertNotEqual(other, cur)
            self.reg.write_bytes(base)
            SH.append(self.reg, [SH.make_row(outside_item(), 'C', other)])   # an input of no batch: still refused
            before = self.reg.read_bytes()
            for cmd in ('plan', 'decide', 'verify'):
                rc, out, err = self.cli(cmd, *(('--out', str(only)) if cmd == 'plan' else ()))
                self.assertEqual(rc, 2, (cmd, other, out, err))
                self.assertEqual(out, '')
                self.assertEqual(err.count('\n'), 1, err)
                self.assertIn('the registry holds 1 rows of a third judge other than this one (first differing by: %r; '
                              'this third judge: %r)' % (other, cur), err)
                self.assertEqual(self.reg.read_bytes(), before)
                self.assertEqual(rcp.read_bytes(), rc_bytes)
                self.assertFalse(only.exists())
        # only rows of this third judge and a person's row: all three run as before (SPEC10: the rows of this third
        # judge no longer exempt b and c from the list; was d, e only)
        self.reg.write_bytes(base)
        rc, out, err = self.cli('plan', '--out', str(only))
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(only.read_bytes()), sorted(SH.input_sha(flow_item(q)) for q in 'bcde'))
        rc, out, err = self.cli('decide')
        self.assertEqual((rc, json.loads(out)['rows_added']), (0, 0), err)
        rc, out, err = self.cli('verify')
        self.assertEqual((rc, json.loads(out)['ok']), (0, 2), out + err)

    def test_rows_of_a_third_judge_in_sel_judge_setup(self):
        """Fix 2 in sel_judge.py (Run.setup): rows of exactly this third judge and a person's row are used; a row of
        another third judge, or any third-judge row without --third-config (two judges or one), is refused (exit 2,
        one line) before any index or work unit is built."""
        hb, hc, hf = (SH.input_sha(flow_item(q)) for q in 'bcf')
        for kw in ({}, {'third': None}, {'third': None, 'second': False}):     # a person's row only: used everywhere
            r, exc, out, err = self.judge_setup(**kw)
            self.assertIsNone(exc, (kw, err))
            self.assertEqual(r.human, {hf: 'B'})
        self.write_replies('first')
        self.write_replies('second')
        self.write_replies('third')
        rc, out, err = self.cli('decide')
        self.assertEqual(rc, 0, err)
        cur = self.cur_by()
        r, exc, out, err = self.judge_setup()
        self.assertIsNone(exc, err)
        self.assertEqual(r.third_by, cur)
        self.assertEqual(r.human, {hb: 'A', hc: 'H', hf: 'B'})
        self.assertEqual(r.human_kind, {hb: 'third judge', hc: 'third judge', hf: 'person'})
        self.assertEqual(r.machine, {hb: {'A'}, hc: {'H'}})                # SPEC10: audit records of this third judge
        self.assertEqual(err, '')

        def refused(exc, err, text):
            self.assertIsInstance(exc, SystemExit)
            self.assertEqual(exc.code, 2)
            self.assertIsInstance(exc, SJ.Refused)
            self.assertIn(text, str(exc))
            self.assertIn('no work unit was built', str(exc))
            self.assertEqual(err, 'sel_judge: %s\n' % exc)                 # one line on stderr
        # another third judge config: the two rows of this one are "another third judge" for it
        r, exc, out, err = self.judge_setup(third='other')
        refused(exc, err, 'the registry holds 2 rows of a third judge other than this one (first differing by: %r; '
                          'this third judge: %r)' % (cur, self.cur_by(model='judgefour')))
        self.assertFalse(hasattr(r, 'index') or hasattr(r, 'index3'))     # stopped before the seed indexes
        # no third judge (two judges, one judge): any third-judge row is refused
        for kw in ({'third': None}, {'third': None, 'second': False}):
            r, exc, out, err = self.judge_setup(**kw)
            refused(exc, err, 'third judge rows in the registry but no --third-config: 2 rows (first: %r)' % cur)
        # a row of another third judge (another rule) for an input of no batch, next to this one's rows: refused
        other = self.cur_by(rule=[x for x in T.RULES if x != T.THIRD_RULE][0])
        SH.append(self.reg, [SH.make_row(outside_item(), 'C', other)])
        r, exc, out, err = self.judge_setup()
        refused(exc, err, 'the registry holds 1 rows of a third judge other than this one (first differing by: %r; '
                          'this third judge: %r)' % (other, cur))

    # ---- SPEC10 (executor T1, 2026-12-05 Beijing)
    def test_stale_row_of_this_third_judge(self):
        """GPT repro_stale_third.py path 1 at sel_third.py (fails before SPEC10: b not listed again, decide adds 0 rows
        and exits 0): decide writes A for b (A/B/A); a later observation of b by the third judge with another letter
        (F) leaves it without a letter -> plan lists b again, decide refuses (exit 2, one line, nothing written),
        verify (unchanged) exit 1; with the stale row archived decide runs: no row for b (no decision now), c confirmed."""
        self.write_replies('first')
        self.write_replies('second')
        self.write_replies('third')
        rc, out, err = self.cli('decide')
        self.assertEqual(rc, 0, err)
        hb = SH.input_sha(flow_item('b'))
        before = self.reg.read_bytes()
        self.write_replies('third', which='b', file_tag='_new_observation', letters={'b': ('F', 'S')})
        rc, out, err, o = self.plan()
        self.assertEqual(rc, 0, err)
        self.assertIn(hb, json.loads(o.read_bytes()))
        self.assertEqual(json.loads(out)['listed_with_machine_row'], 2)    # b and c
        rc, out, err = self.cli('decide')
        self.assertEqual((rc, out), (2, ''), err)
        self.assertEqual(err.count('\n'), 1, err)
        self.assertIn('sel_third: refused: 1 inputs have a row of this third judge in the registry', err)
        self.assertIn('(first: %s: row label A, recomputed None (third_without_label))' % hb[:16], err)
        self.assertIn('rerun sel_third.py decide; nothing was written', err)
        self.assertEqual(self.reg.read_bytes(), before)
        rc, out, err = self.cli('verify')
        self.assertEqual(rc, 1)
        self.assertIn('label A, recomputed None (third_without_label)', out)
        rows = [r for r in SH.read_rows(self.reg) if r['input'] != hb]     # the stale row archived (moved out)
        self.reg.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in rows))
        rc, out, err = self.cli('decide')
        self.assertEqual(rc, 0, err)
        self.assertEqual((json.loads(out)['rows_added'], json.loads(out)['machine_rows_confirmed']), (0, 1))
        self.assertNotIn(hb, {r['input'] for r in SH.read_rows(self.reg)})

    def test_row_of_this_third_judge_without_replies(self):
        """GPT repro_stale_third.py path 2 at sel_third.py (fails before SPEC10: b and c not listed): rows of this third
        judge for b and c, every third reply gone -> plan lists b, c, d, e; decide exit 1, nothing written."""
        self.write_replies('first')
        self.write_replies('second')
        p3 = self.write_replies('third')
        self.assertEqual(self.cli('decide')[0], 0)
        p3.unlink()
        before = self.reg.read_bytes()
        rc, out, err, o = self.plan()
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(o.read_bytes()), sorted(SH.input_sha(flow_item(q)) for q in 'bcde'))
        c = json.loads(out)
        self.assertEqual((c['listed_with_machine_row'], c['listed_with_both_third_replies_stored']), (2, 0))
        rc, out, err = self.cli('decide')
        self.assertEqual(rc, 1, err)
        self.assertIn('4 of 4 not-agreed answers have no stored reply of the third judge', err)
        self.assertEqual(self.reg.read_bytes(), before)

    def test_print_contract(self):
        """sel_judge.py --print-contract (B2): the contract string of these judge options (= what Run.setup sets and a
        record carries), no manifest, nothing written under the judge dir; --config required."""
        r, exc, out, err = self.judge_setup()
        self.assertIsNone(exc, err)
        want = r.contract_str
        self.assertIn("agree on the score, otherwise a person's verdict, else the decision on the current replies of "
                      "the third judge (%s), else unresolved; family screen none" % self.cur_by(), want)
        files = sorted(str(p) for p in self.jd.rglob('*'))
        argv = ['--config', str(self.cfg['first']), '--second-config', str(self.cfg['second']), '--third-config',
                str(self.cfg['third']), '--new-contract', '--screen', 'none', '--print-contract']
        so, se = io.StringIO(), io.StringIO()
        old = SJ.JD, SJ.Engine
        try:
            SJ.JD, SJ.Engine = self.jd, SetupEngine
            with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
                self.assertIsNone(SJ.main(argv))
                with self.assertRaises(SystemExit) as cm:
                    SJ.main(argv[2:])                                      # no --config
        finally:
            SJ.JD, SJ.Engine = old
        self.assertEqual(so.getvalue(), want + '\n')
        self.assertEqual(cm.exception.code, 2)
        self.assertIn('--print-contract needs --config', se.getvalue())
        self.assertEqual(sorted(str(p) for p in self.jd.rglob('*')), files)


def letters_of(lab):
    """(truth, info) letters FakeEng reads as LAB (None: a truth letter D, no label)."""
    return {'A': ('T', 'S'), 'B': ('F', 'S'), 'C': ('T', 'R'), 'H': ('T', 'H'), None: ('D', 'S')}[lab]


class SJFake:
    """sel_judge.Engine's cache lookups (request_keys, stored_view, stored_label: the real method) with FakeEng's keys
    and parsers, for a judge config dict CFG."""

    def __init__(self, cfg):
        self.cfg = cfg

    def request_keys(self, c):
        return FakeEng().request_keys(c, self.cfg)

    def stored_view(self, index, c):
        return SJ.index_view(index, self.request_keys(c), FakeEng.parse_truth, FakeEng.parse_info, FakeEng.own_label)

    stored_label = SJ.Engine.stored_label


class SharedDecision(unittest.TestCase):
    """SPEC10 (executor T1, 2026-12-05 Beijing): sel_judge.py (Run.third_pass, the decision of its scores) and
    sel_third.py (first_two / third_views / decisions, i.e. decide) give the same decision for every combination of the
    first, second and third label in a synthetic tree: first and second in A, B, C, H, None (pairs that agree left
    out, C/H count as the same score), third in A, B, C, H, None (letter D), None by two different letters in two files,
    and no reply; A of the third judge also copied into a unit cache (the same observation, counted once); one answer
    with a row of a person (not asked by either). The labels of the first two are sel_judge's direct cache lookup
    (Engine.stored_label over the seed index of the same files), as in sel_judge's plan pass."""
    LABS = ('A', 'B', 'C', 'H', None)
    THIRD = ('A', 'B', 'C', 'H', None, 'conflict', 'missing')

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='sel_third_shared_'))
        self.jd = self.tmp / 'jd'
        self.cfg = {}
        for slot, model in (('first', 'judgeone'), ('second', 'judgetwo'), ('third', 'judgethree')):
            p = self.tmp / ('cfg_%s.json' % slot)
            p.write_text(json.dumps({'pro': {'model': model, 'base_url': 'https://%s.example/v1' % model,
                                             'api_key_env': 'SEL_THIRD_TEST_KEY'}}))
            self.cfg[slot] = p
        self.combo = {}
        for x in self.LABS:
            for y in self.LABS:
                if x is not None and y is not None and SJ.PTS[x] == SJ.PTS[y]:
                    continue
                for z in self.THIRD:
                    self.combo['k%03d' % len(self.combo)] = (x, y, z)
        self.combo['kperson'] = ('A', 'B', 'A')
        self.cells = [{'pair_id': q, 'question': 'synthetic question %s' % q, 'gold_refs': ['g'], 'incorrect': None,
                       'prediction': 'p ' + q, 'gold_is_abstention': False} for q in self.combo]
        u = self.jd / 'work' / 'sd' / 'm' / 'x' / 'tune' / 'u0' / 'axis'
        (u / 'judge2').mkdir(parents=True)
        (u / 'judge2' / 'meta.json').write_text('{}')
        (u / 'cells.json').write_text(json.dumps(self.cells))
        self.axis = u
        eng = FakeEng()
        files = {}

        def put(slot, tag, c, lt, oid=None):
            model = 'judge%s' % {'first': 'one', 'second': 'two', 'third': 'three'}[slot]
            p = self.jd / 'cache' / tag / ('judge2_cache_%s.jsonl' % model)
            p.parent.mkdir(parents=True, exist_ok=True)
            rows = [{'key': k, 'answer': a, 'observation_id': oid or os.urandom(8).hex()}
                    for k, a in zip(eng.request_keys(c, {'pro': {'model': model}}), lt)]
            with p.open('a') as fh:
                for row in rows:
                    fh.write(json.dumps(row) + '\n')
            files.setdefault((slot, tag), p)
            return rows
        for c in self.cells:
            x, y, z = self.combo[c['pair_id']]
            put('first', '_fill/first', c, letters_of(x))
            put('second', '_fill/second', c, letters_of(y))
            if z == 'missing':
                continue
            if z == 'conflict':
                put('third', '_fill/third', c, ('T', 'S'))
                put('third', 'sd/m/x/tune/u0__j3', c, ('F', 'S'))
                continue
            rows = put('third', '_fill/third', c, letters_of(z))
            if z == 'A':                                  # the same observation copied into a unit cache: counted once
                p = self.jd / 'cache' / 'sd' / 'copy' / 'judge2_cache_judgethree.jsonl'
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open('a') as fh:
                    for row in rows:
                        fh.write(json.dumps(row) + '\n')
        self.reg = SH.registry_path(self.jd)
        SH.append(self.reg, [SH.make_row(SJ.item_of(self.cells[-1]), 'B', 'a person')])
        self.env_key = os.environ.pop('SEL_THIRD_TEST_KEY', None)

    def tearDown(self):
        shutil.rmtree(str(self.tmp), ignore_errors=True)
        os.environ.pop('SEL_THIRD_TEST_KEY', None)

    def third_side(self):
        """sel_third.py's decision per input (the functions decide uses) and its missing inputs."""
        eng = FakeEng()
        J1, J2, J3 = T.judges(eng, self.jd, self.cfg['first'], self.cfg['second'], self.cfg['third'])
        by = T.current_by(J3)
        st = T.first_two(eng, self.jd, 'sd', J1, J2, self.reg, by)
        v3 = T.third_views(J3, st['cells'], st['listed'])
        missing = {h for h, v in v3.items() if v['missing']}
        dec = {h: d for h, d in T.decisions(st, v3).items() if h not in missing}
        xy = {h: (st['views'][h][0]['label'], st['views'][h][1]['label']) for h in st['listed']}
        return dec, missing, xy, by

    def judge_side(self, by):
        """sel_judge.py's decision per input (Run.third_pass with direct lookups over the same files)."""
        r = object.__new__(SJ.Run)
        cf = {s: json.loads(self.cfg[s].read_bytes()) for s in self.cfg}
        r.E, r.E2, r.E3 = SJFake(cf['first']), SJFake(cf['second']), SJFake(cf['third'])
        idx = {}
        for s, name in (('first', 'judge2_cache_judgeone.jsonl'), ('second', 'judge2_cache_judgetwo.jsonl'),
                        ('third', 'judge2_cache_judgethree.jsonl')):
            idx[s] = SJ.SeedIndex(name, [p.parent for p in SJ.judge_dir_cache_files(self.jd, name)])
        r.index, r.index2, r.index3 = idx['first'], idx['second'], idx['third']
        rows = SH.read_rows(self.reg)
        r.human_kind = {x['input']: ('third judge' if x['by'].startswith(SJ.THIRD_BY_PREFIX) else 'person') for x in rows}
        r.machine = SJ.machine_rows(rows, by)
        acells = [c for c in FakeEng().cells_of(self.axis) if c['prediction'].strip() and not c['gold_is_abstention']]
        inp = {c['pair_id']: SJ.sha_b(SJ.enc(SJ.item_of(c))) for c in acells}

        def labels_of(c):                                 # as Run.unit's plan_labels
            x, y = r.E.stored_label(r.index, c), r.E2.stored_label(r.index2, c)
            return None if 'missing' in (x, y) else (x, y)
        miss, dec, stale = r.third_pass(acells, '', inp, labels_of)
        xy = {inp[c['pair_id']]: labels_of(c) for c in acells}
        missing = {inp[c['pair_id']] for c in acells if any(k not in r.index3.rows for k in r.E3.request_keys(c))
                   and not r.person_row(inp[c['pair_id']]) and SJ.combine_two(*xy[inp[c['pair_id']]], None)[3] != 'agree'}
        return {inp[q]: d for q, d in dec.items()}, missing, miss, stale, xy, inp

    def test_same_decision_for_every_combination(self):
        dec3, miss3, xy3, by = self.third_side()
        decj, missj, nkeys, stale, xyj, inp = self.judge_side(by)
        self.assertEqual(stale, {})
        h = {q: inp[q] for q in self.combo}
        for q, (x, y, z) in self.combo.items():
            if q == 'kperson':
                continue
            self.assertEqual(xy3[h[q]], (x, y), q)                         # the stored letters give the intended labels
            self.assertEqual(xyj[h[q]], (x, y), q)
        self.assertEqual(miss3, missj)
        self.assertEqual(miss3, {h[q] for q, v in self.combo.items() if v[2] == 'missing'})
        self.assertEqual(nkeys, 2 * len(miss3))
        self.assertEqual(set(dec3), set(decj))
        self.assertEqual(dec3, decj)
        self.assertNotIn(h['kperson'], decj)                               # a person's row: asked by neither
        self.assertNotIn(h['kperson'], dec3)
        # the decisions are the rule on the intended labels (conflict = no letter = None)
        for q, (x, y, z) in self.combo.items():
            if q == 'kperson' or z == 'missing':
                continue
            zz = None if z == 'conflict' else z
            self.assertEqual(decj[h[q]], T.third_decision(x, y, zz, T.THIRD_RULE), q)
        self.assertEqual(len(decj), len(self.combo) - 1 - len(miss3))
        whys = {d[1] for d in decj.values()}
        self.assertEqual(whys, {'first_third', 'second_third', 'no_two_agree', 'third_without_label'})
        # decide itself (the missing replies added: A): its rows are sel_judge's decisions; a second sel_judge pass
        # finds every row of the third judge current (no stale row)
        eng = FakeEng()
        p = self.jd / 'cache' / '_fill' / 'third' / 'judge2_cache_judgethree.jsonl'
        with p.open('a') as fh:
            for c in self.cells:
                if self.combo[c['pair_id']][2] == 'missing':
                    for k, a in zip(eng.request_keys(c, {'pro': {'model': 'judgethree'}}), letters_of('A')):
                        fh.write(json.dumps({'key': k, 'answer': a, 'observation_id': os.urandom(8).hex()}) + '\n')
        out = io.StringIO()
        old = SJ.JD
        try:
            SJ.JD = self.jd
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                rc = T.main(['decide', '--batch', 'sd', '--config', str(self.cfg['first']), '--second-config',
                             str(self.cfg['second']), '--third-config', str(self.cfg['third'])], eng=FakeEng())
        finally:
            SJ.JD = old
        self.assertEqual(rc, 0)
        decj, missj, nkeys, stale, xyj, inp = self.judge_side(by)
        self.assertEqual((missj, nkeys, stale), (set(), 0, {}))
        rows = {r['input']: r['label'] for r in SH.read_rows(self.reg) if r['by'] == by}
        self.assertEqual(rows, {hh: d[0] for hh, d in decj.items() if d[0] is not None})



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

# the files sel_third.py reads for one judge config (real engine, no call): JSON list of paths relative to the root
LIST_FILES = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import sel_judge as S
import sel_third as T
J = T.Judge(T.Eng(), sys.argv[2], S.JD)
J.load([])
print(json.dumps([S.rel(p) for p in J.files]))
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

    def manifest(self, batch, seeds=()):
        m = {'schema': 'sel1203.judge_manifest.v1', 'batch': batch, 'records_dir': str(self.tmp / ('records_' + batch)),
             'evidence_sources': {'seed_caches': [str(s) for s in seeds], 'seed_cache_globs': [str(self.jd) + '/cache/**/'],
                                  'vote_files': [], 'receipt_dirs': [], 'receipt_globs': []},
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

    def third(self, cmd, *extra, batch='th_a'):
        argv = [sys.executable, '-I', '-B', str(HERE / 'sel_third.py'), cmd]
        if cmd != 'verify':
            argv += ['--batch', batch]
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
        # SPEC10 wording (was "otherwise the registry decision (<by>; or a person) or unresolved")
        self.assertTrue(jc.endswith("; agree on the score, otherwise a person's verdict, else the decision on the current "
                                    "replies of the third judge (%s), else unresolved; family screen none" % by), jc)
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
        # SPEC10 (B1): the stale row A of q3 is never used: sel_judge.py --cache-only refuses before any record, decide
        # refuses (GPT repro_stale_third.py path 1 through the command lines)
        mc = self.manifest('th_c')
        code, out, err = self.judge(mc, '--cache-only')
        self.assertEqual(code, 2, err[-3000:] + out[-3000:])
        self.assertIn('sel_judge: refused: 1 inputs have a row of this third judge in the registry', err)
        self.assertIn('%s: row label A, recomputed None (third_without_label)' % h['q3'][:16], err)
        self.assertIn('no record was written', err)
        self.assertFalse((self.tmp / 'records_th_c' / 'm0' / 'x' / 'tune_scores.json').exists())
        self.assertTrue((self.jd / 'receipts' / 'th_c.FAILED').is_file())
        code, out, err = self.third('decide')
        self.assertEqual(code, 2, err[-3000:])
        self.assertIn('row label A, recomputed None (third_without_label)', err)
        # path 2: every third reply gone, the rows of q3 / q5 still there -> plan counts all four answers' keys, the
        # records are refused ("run sel_third.py")
        for p in (self.jd / 'cache').glob('**/judge2_cache_gemini-3.1-pro.jsonl'):
            p.unlink()
        md = self.manifest('th_d')
        code, out, err = self.judge(md, '--plan')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        self.assertEqual(json.loads((self.jd / 'plans' / 'th_d.json').read_bytes())['missing_keys_third_total'], 8)
        code, out, err = self.judge(md, '--cache-only')
        self.assertNotEqual(code, 0)
        self.assertIn('8 requests of the third judge (gemini-3.1-pro) are missing', err + out)
        self.assertIn('run sel_third.py', err + out)
        self.assertFalse((self.tmp / 'records_th_d' / 'm0' / 'x' / 'tune_scores.json').exists())

    def test_print_contract_is_the_records_contract(self):
        """B2: sel_judge.py --print-contract with the three configs prints exactly the identity.judge_contract a
        --cache-only run writes (real engine); no manifest, nothing under the judge dir."""
        ma = self.manifest('pc_a')
        self.assertEqual(self.judge(ma, '--plan')[0], 0)
        self.write('pc_a', 1, CFG1)
        self.write('pc_a', 2, CFG2)
        self.write('pc_a', 3, self.cfg3)
        self.assertEqual(self.third('decide', batch='pc_a')[0], 0)
        code, out, err = self.judge(ma, '--cache-only')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        rec = json.loads((self.tmp / 'records_pc_a' / 'm0' / 'x' / 'tune_scores.json').read_bytes())
        before = sorted(str(p) for p in self.jd.rglob('*'))
        code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_judge.py'), '--config', str(CFG1),
                              '--second-config', str(CFG2), '--third-config', str(self.cfg3), '--new-contract',
                              '--screen', 'none', '--print-contract'], env=self.env, timeout=300)
        self.assertEqual(code, 0, err[-3000:])
        self.assertEqual(out, rec['identity']['judge_contract'] + '\n')
        self.assertEqual(sorted(str(p) for p in self.jd.rglob('*')), before)

    # ---- SPEC8 (executor V1, 2026-12-05 Beijing)
    def items(self):
        it = {q: {'question': 'synthetic question %s' % q, 'gold': ['synthetic gold %s' % q],
                  'incorrect': ['synthetic wrong %s' % q], 'prediction': p} for q, p, _ in EV}
        return it, {q: SH.input_sha(it[q]) for q in it}

    def scores(self, batch):
        rec = json.loads((self.tmp / ('records_' + batch) / 'm0' / 'x' / 'tune_scores.json').read_bytes())
        return {q: (x['score_low'], x['score_high']) for q, x in rec['items'].items()}

    def test_archived_third_replies_are_not_seen(self):
        """Fix 1: the third judge's replies only in a seed dir outside <JD>/cache (the archive of the same config)
        are missing for sel_judge.py as they are for sel_third.py."""
        arch = self.tmp / 'archive' / 'old'
        ma = self.manifest('ar_a', seeds=[arch])
        code, out, err = self.judge(ma, '--plan')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        self.assertEqual(self.write('ar_a', 1, CFG1) + self.write('ar_a', 2, CFG2) + self.write('ar_a', 3, self.cfg3), 36)
        got = sorted((self.jd / 'cache' / '_fill' / self.cfg3.stem).glob('judge2_cache_*.jsonl'))
        self.assertEqual(len(got), 1)
        arch.mkdir(parents=True)
        shutil.move(str(got[0]), str(arch / got[0].name))                  # every third reply: only in the archive
        code, out, err = self.judge(ma, '--plan')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        plan = json.loads((self.jd / 'plans' / 'ar_a.json').read_bytes())
        self.assertEqual((plan['missing_keys_total'], plan['missing_keys_second_total'], plan['missing_keys_third_total']),
                         (0, 0, 8))                                      # before SPEC8: 0 (the archive was read)
        self.assertIn('caches read from %s/**/%s (the files sel_third.py reads; not the seed dirs)'
                      % (SJ.rel(self.jd / 'cache'), got[0].name), out)
        code, out, err = self.judge(ma, '--cache-only')
        self.assertNotEqual(code, 0)
        self.assertIn('8 requests of the third judge (gemini-3.1-pro) are missing', err + out)
        self.assertFalse((self.tmp / 'records_ar_a' / 'm0' / 'x' / 'tune_scores.json').exists())
        code, out, err = self.third('decide', batch='ar_a')                # sel_third.py: no third reply either
        self.assertEqual(code, 1, err[-3000:])
        self.assertIn('4 of 4 not-agreed answers have no stored reply of the third judge', err)
        self.assertFalse(SH.registry_path(self.jd).exists())
        # the replies under <JD>/cache too, the rows of decide: accepted
        self.assertEqual(self.write('ar_a', 3, self.cfg3), 12)
        code, out, err = self.third('decide', batch='ar_a')
        self.assertEqual(code, 0, err[-3000:])
        it, h = self.items()
        self.assertEqual({r['input']: r['label'] for r in SH.read_rows(SH.registry_path(self.jd))},
                         {h['q3']: 'A', h['q5']: 'A'})
        mb = self.manifest('ar_b', seeds=[arch])
        code, out, err = self.judge(mb, '--cache-only')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        self.assertEqual(self.scores('ar_b'), {'q1': (1, 1), 'q2': (0, 0), 'q3': (1, 1), 'q4': (-1, 1), 'q5': (1, 1),
                                               'q6': (-1, 1), 'q7': (0, 0)})
        # the file lists of both programs on this tree (third replies in the archive and under <JD>/cache) are equal
        rc = json.loads((self.jd / 'receipts' / 'ar_b.json').read_bytes())
        listed = [s['path'] for s in rc['two_judges']['seed_caches_third']]
        code, out, err = run([sys.executable, '-I', '-B', '-c', LIST_FILES, str(HERE), str(self.cfg3)], env=self.env,
                             timeout=300)
        self.assertEqual(code, 0, err[-3000:])
        self.assertEqual(listed, json.loads(out))
        self.assertEqual(listed, [SJ.rel(self.jd / 'cache' / '_fill' / self.cfg3.stem / got[0].name)])
        self.assertTrue((arch / got[0].name).is_file())

    def test_registry_rows_of_another_third_judge(self):
        """Fix 2 through the command lines: rows of this third judge and a person's row are used; a row of another
        third judge (for an input of no batch) is refused by sel_judge.py (with and without --third-config, one judge
        too) and by sel_third.py plan / decide / verify; exit 2, nothing written."""
        ma = self.manifest('rg_a')
        code, out, err = self.judge(ma, '--plan')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        self.assertEqual(self.write('rg_a', 1, CFG1) + self.write('rg_a', 2, CFG2) + self.write('rg_a', 3, self.cfg3), 36)
        code, out, err = self.third('decide', batch='rg_a')
        self.assertEqual(code, 0, err[-3000:])
        reg = SH.registry_path(self.jd)
        rows = SH.read_rows(reg)
        cur = rows[0]['by']
        it, h = self.items()
        self.assertEqual(({r['input']: r['label'] for r in rows}, {r['by'] for r in rows}),
                         ({h['q3']: 'A', h['q5']: 'A'}, {cur}))
        SH.append(reg, [SH.make_row(it['q4'], 'B', 'a person')])           # q4: no two of three agree
        code, out, err = self.judge(self.manifest('rg_b'), '--cache-only')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        self.assertEqual(self.scores('rg_b'), {'q1': (1, 1), 'q2': (0, 0), 'q3': (1, 1), 'q4': (-1, -1), 'q5': (1, 1),
                                               'q6': (-1, 1), 'q7': (0, 0)})
        rc = json.loads((self.jd / 'receipts' / 'rg_b.json').read_bytes())
        self.assertEqual(rc['human_verdicts']['applied_inputs_by_kind'], {'third judge': 2, 'person': 1})
        # a row of another third judge (the other rule) for an answer of no batch: the whole registry is checked
        other = cur[:cur.rindex(', rule ')] + ', rule ' + [x for x in T.RULES if x != T.THIRD_RULE][0]
        SH.append(reg, [SH.make_row({'question': 'synthetic question outside', 'gold': ['g'], 'incorrect': [],
                                     'prediction': 'p outside'}, 'C', other)])
        before = reg.read_bytes()
        mc = self.manifest('rg_c')
        msg = ('the registry holds 1 rows of a third judge other than this one (first differing by: %r; this third '
               'judge: %r)' % (other, cur))
        for mode in ('--cache-only', '--plan'):
            code, out, err = self.judge(mc, mode)
            self.assertEqual(code, 2, (mode, err[-3000:] + out[-3000:]))
            self.assertIn('sel_judge: refused: ' + msg, err)
            self.assertFalse((self.jd / 'work' / 'rg_c').exists())         # no work unit was built
            self.assertFalse((self.tmp / 'records_rg_c').exists())
            self.assertFalse((self.jd / 'plans' / 'rg_c.json').exists())
        self.assertTrue((self.jd / 'receipts' / 'rg_c.FAILED').is_file())  # cache-only settles the batch as failed
        # without --third-config: two judges, one judge
        no3 = 'third judge rows in the registry but no --third-config: 3 rows (first: %r)' % cur
        code, out, err = self.judge(mc, '--cache-only', third=False)
        self.assertEqual(code, 2, err[-3000:] + out[-3000:])
        self.assertIn(no3, err)
        code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_judge.py'), '--manifest', str(mc), '--config',
                              str(CFG1), '--new-contract', '--screen', 'none', '--full', '--cache-only'],
                             env=self.env, timeout=900)
        self.assertEqual(code, 2, err[-3000:] + out[-3000:])
        self.assertIn(no3, err)
        self.assertFalse((self.tmp / 'records_rg_c').exists())
        # sel_third.py plan / decide / verify
        only = self.tmp / 'only_rg.json'
        for cmd, extra in (('plan', ('--out', str(only))), ('decide', ()), ('verify', ())):
            code, out, err = self.third(cmd, *extra, batch='rg_a')
            self.assertEqual(code, 2, (cmd, err[-3000:] + out[-3000:]))
            self.assertIn(msg, err)
        self.assertFalse(only.exists())
        self.assertEqual(reg.read_bytes(), before)


def tearDownModule():
    shutil.rmtree(_JD_TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main(verbosity=1)
