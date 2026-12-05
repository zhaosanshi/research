"""Tests of the two-judge mode (SPEC4, executor Y1, Claude Opus 5.5, 2026-12-04 Beijing): sel_judge.py --second-config,
sel_judge_fill.py per-judge lock / receipt / work units, sel_judge_batch.sh, sel_human.py sheet. Synthetic items only:
no dataset text. No paid request anywhere (sel_judge_fill.py only with --dry). Every subprocess runs in its own process
group with a hard timeout and is killed as a group afterwards.
Run: python3 -I -B Iteration_01/code/select/test_sel_judge_two.py [-v]

Local / any host (stdlib, fake engine):
  Combine          combine_two: every `why` branch; C vs H (same score 0, other letter) is agreement; a bad label raises
  Refusals         --second-config without --config / --new-contract / --screen none / --plan|--cache-only, and with the
                   same model + base_url, is refused before any engine work (Run.setup and the command line)
  FakeUnit         Run.unit with two fake judges: agree / differ / human / missing label per item, axis2 workspace and
                   __j2 unit cache, why counts in unit.json, plan counts per judge, cache-only refusal when only the
                   second judge's replies are missing (nothing run), the single-judge path unchanged (no axis2, no why)
  Fill             lock file and receipt name per judge config; the work-unit glob never matches axis2
  BatchScript      sel_judge_batch.sh: bash -n, ASCII, the two-judge steps and the empty-string single-judge switch
                   (static checks only: the script writes into the live log dir, so it is never executed by a test);
                   2026-12-04 SPEC5 (executor Z1): the third-judge steps (sel_third.py plan, fill with --only-inputs,
                   sel_third.py decide) between the second fill and the records, --third-config on plan and cache-only;
                   2026-12-05 (main session, Claude Opus 5.5): the third judge is on by default (gemini-3.1-pro config,
                   the empty string switches it off) and its sender has its own workers (SEL_JUDGE_WORKERS3, default 4);
                   the script's variable block alone (from SEL= to LOGD=, no cd / docker / log) is run under bash
  ThirdGuard      (SPEC5) Run.unit with a third fake judge: plan counts the third judge's missing keys only for
                   not-agreed items without a registry row whose first and second replies are stored; cache-only
                   refuses ("run sel_third.py") when such an item lacks third replies; accepted and unresolved when
                   the third judge replied (no decision); --third-config refused without --second-config and when it
                   names the first or the second judge's model; 2026-12-05 SPEC8 (executor V1): third_rows_refusal
                   (registry rows of another third judge / without a third judge; a person's row always used), Refused
                   (exit 2), judge_dir_cache_files (the third judge's file list: <jd>/cache/**/<name> only);
                   2026-12-05 SPEC10 (executor T1, B1): GPT's repro_stale_third.py paths as regression tests (a stale
                   row of this third judge -> Refused, never +1, Run.third_audit before any record; a row of the third
                   judge with its replies missing -> plan counts them, cache-only refuses "run sel_third.py"), the
                   unchanged paths (decision with a matching row = the score before, agree, no two of three -> why,
                   a person's row without third replies), combine_three, machine_rows / stale_third / the refusal line
  Sheet            sel_human.build_sheet with a fake engine: undecided inputs only, letters per judge, no answering-model
                   name / cell in the output, --model filter, sort order; the output path guard
Engine present (server host or container; skipped where Iteration_01/code/core is absent):
  EngineTwoJudges  real engine on a scratch judge dir (SEL_JUDGE_DIR, TMPDIR): plan with both configs (missing per
                   judge) -> synthetic replies of both judges in the fill-cache layout -> cache-only refused when only
                   the second judge lacks replies -> records (agree +1, C/H agree 0, differ -1..+1, no label first /
                   second / both -1..+1, not submitted 0) -> human verdict applied on a fresh records dir -> the
                   single-judge run on the same data -> sel_judge_fill.py --dry per config (axis units only) -> sheet.
"""
import collections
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
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_JD_TMP = tempfile.mkdtemp(prefix='sel_two_judges_jd_')
os.environ['SEL_JUDGE_DIR'] = _JD_TMP          # before sel_judge is imported (read once at import): never the live dir
import sel_judge as SJ  # noqa: E402
import sel_judge_fill as SF  # noqa: E402
import sel_human as SH  # noqa: E402
import test_sel_judge as TJ  # noqa: E402  (fake engine, fake index, synthetic judge input)

CFG1 = SJ.ICODE / 'configs/judges/two_axis_v6_gpt62sol.json'
CFG2 = SJ.ICODE / 'configs/judges/two_axis_v6_opus55.json'
# the third judge's config; SEL_THIRD_TEST_CONFIG3 names a dev copy where the live configs dir does not hold it yet
CFG3 = Path(os.environ.get('SEL_THIRD_TEST_CONFIG3') or SJ.ICODE / 'configs/judges/two_axis_v6_gemini31pro.json')
ENGINE = ((SJ.ICODE / 'core/judge.py').is_file() and (SJ.ICODE / 'scripts/review_checks/judge_two_axis_run.py').is_file()
          and importlib.util.find_spec('openai') is not None)     # the engine's client library: in the container only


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


# ---------------------------------------------------------------------------------------------- the combination rule
class Combine(unittest.TestCase):
    def test_every_branch(self):
        c = SJ.combine_two
        self.assertEqual(c('A', 'A', None), (1, 1, 'A', 'agree'))
        self.assertEqual(c('B', 'B', 'A'), (-1, -1, 'B', 'agree'))          # agreement wins over a human row
        self.assertEqual(c('C', 'H', None), (0, 0, 'C', 'agree'))           # same score, other letter: agree
        self.assertEqual(c('H', 'C', None), (0, 0, 'H', 'agree'))           # internal label = the first judge's
        self.assertEqual(c('A', 'B', None), (-1, 1, '?', 'differ'))
        self.assertEqual(c('A', 'H', None), (-1, 1, '?', 'differ'))
        self.assertEqual(c('A', 'B', 'B'), (-1, -1, 'MB', 'human'))
        self.assertEqual(c(None, 'A', None), (-1, 1, '?', 'no_label_first'))
        self.assertEqual(c('A', None, None), (-1, 1, '?', 'no_label_second'))
        self.assertEqual(c(None, None, None), (-1, 1, '?', 'no_label_both'))
        for x, y in ((None, 'A'), ('A', None), (None, None)):
            self.assertEqual(c(x, y, 'H'), (0, 0, 'MH', 'human'))
        self.assertEqual(set(SJ.WHY_TWO), {'agree', 'human', 'differ', 'no_label_first', 'no_label_second', 'no_label_both'})
        for bad in (('X', 'A', None), ('A', 'N', None), ('A', 'B', 'M')):
            with self.assertRaises(ValueError):
                c(*bad)


# ---------------------------------------------------------------------------------------------- option refusals
def args(**kw):
    a = dict(config=str(CFG1), second_config=str(CFG2), new_contract=True, screen='none', cache_only=True, plan=False,
             model=None, base_url=None, key_file=None, cap_cny=None, offpeak=False, batch_size=200, full=True)
    a.update(kw)
    return types.SimpleNamespace(**a)


class Refusals(unittest.TestCase):
    def setup_of(self, a):
        run_ = object.__new__(SJ.Run)
        run_.a = a
        return run_

    @unittest.skipUnless(CFG1.is_file() and CFG2.is_file(), 'judge configs not in this checkout')
    def test_setup_refuses_before_any_engine_work(self):
        for kw, msg in (({'config': None}, 'only accepted together'), ({'new_contract': False}, 'only accepted together'),
                        ({'screen': 'selection_scope'}, 'only accepted together'),
                        ({'cache_only': False}, 'only accepted together'),
                        ({'second_config': str(CFG1)}, 'same judge')):
            r = self.setup_of(args(**kw))
            r.say = lambda *m: self.fail('setup went past the refusal')
            with self.assertRaises(SystemExit) as cm:
                r.setup()
            self.assertIn(msg, str(cm.exception), kw)
            self.assertFalse(hasattr(r, 'E'), kw)                  # no engine was built

    @unittest.skipUnless(CFG1.is_file() and CFG2.is_file(), 'judge configs not in this checkout')
    def test_same_judge_other_file_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = json.loads(CFG1.read_bytes())
            c['notes'] = 'copy'
            p = Path(tmp) / 'copy_of_first.json'
            p.write_text(json.dumps(c))
            r = self.setup_of(args(second_config=str(p)))
            with self.assertRaises(SystemExit) as cm:
                r.setup()
            self.assertIn('same judge', str(cm.exception))
            c['pro']['base_url'] = 'https://another.example/v1'     # same model behind another endpoint: same cache file
            p.write_text(json.dumps(c))
            with self.assertRaises(SystemExit) as cm:
                self.setup_of(args(second_config=str(p))).setup()
            self.assertIn('same judge', str(cm.exception))
            c['pro']['api_key_env'] = 'bad-env'
            c['pro']['model'] = 'another-model'
            p.write_text(json.dumps(c))
            with self.assertRaises(SystemExit) as cm:
                self.setup_of(args(second_config=str(p))).setup()
            self.assertIn('api_key_env', str(cm.exception))

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            man = Path(tmp) / 'm.json'
            man.write_text(json.dumps({'schema': 'sel1203.judge_manifest.v1', 'batch': 'b', 'records_dir': str(Path(tmp) / 'r'),
                                       'entries': []}))
            env = dict(os.environ, SEL_JUDGE_DIR=str(Path(tmp) / 'jd'))
            base = [sys.executable, '-I', '-B', str(HERE / 'sel_judge.py'), '--manifest', str(man), '--second-config', str(CFG2)]
            for extra in ([], ['--config', str(CFG1), '--new-contract', '--screen', 'none'],      # not --plan / --cache-only:
                          ['--config', str(CFG1), '--screen', 'none', '--plan'],                  # (the paid mode refuses)
                          ['--config', str(CFG1), '--new-contract', '--plan']):
                code, out, err = run(base + extra, env=env, timeout=120)
                self.assertNotEqual(code, 0, extra)
                self.assertIn('--second-config is only accepted', err, extra)
            self.assertFalse((Path(tmp) / 'r').exists())


# ---------------------------------------------------------------------------------------------- one unit, two fake judges
class FakeEngine2(TJ.FakeEngine):
    def request_keys(self, c):
        return ['t2-' + c['pair_id'], 'i2-' + c['pair_id']]

    def write_cache(self, cache_dir, rows, sources):
        cache_dir.mkdir(parents=True, exist_ok=True)
        p = cache_dir / 'judge2_cache_fake2.jsonl'
        with p.open('a') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        return p


def item(q, pred):
    return {'question': 'synthetic question %s' % q, 'gold': ['g'], 'incorrect': [], 'prediction': pred}


class FakeUnit(unittest.TestCase):
    ROWS = {'q1': ('p1', False), 'q2': ('p2', False), 'q3': ('p3', False), 'q4': ('p4', False), 'q5': ('p5', False),
            'q6': ('p6', False), 'q7': ('p7', True), 'q8': ('p8', False)}
    FIRST = {'q1': 'A', 'q2': 'C', 'q3': 'A', 'q4': None, 'q5': 'B', 'q6': None, 'q8': 'A'}
    SECOND = {'q1': 'A', 'q2': 'H', 'q3': 'B', 'q4': 'A', 'q5': None, 'q6': None, 'q8': 'H'}
    K1 = ['t-q%d' % i for i in range(1, 9)] + ['i-q%d' % i for i in range(1, 9)]
    K2 = ['t2-q%d' % i for i in range(1, 9)] + ['i2-q%d' % i for i in range(1, 9)]

    def ent(self, tmp, cond):
        return {'model': 'm', 'cell': 'E_L1_s1.00', 'kind': 'tune',
                'sources': [{'judge_input': str(Path(tmp) / 'in.json'), 'condition': cond}]}

    def two(self, tmp, k1=None, k2=None, human=None, plan=False):
        r = TJ.fake_run(tmp, True, self.K1 if k1 is None else k1, lambda q: self.FIRST.get(q))
        r.screen = 'none'
        r.a.plan = plan
        r.E2 = FakeEngine2(lambda q: self.SECOND.get(q))
        r.index2 = TJ.FakeIndex(self.K2 if k2 is None else k2)
        r.judge = {'model': 'first-judge', 'second': {'model': 'second-judge'}}
        r.human = human or {}
        r.human_applied = set()
        return r

    def test_combination_per_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            h8 = SH.input_sha(item('q8', 'p8'))
            h3 = SH.input_sha(item('q3', 'p3'))
            h1 = SH.input_sha(item('q1', 'p1'))
            r = self.two(tmp + '/a', human={h8: 'B', h1: 'B'})         # q1: the judges agree, the human row is not used
            out = r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            got = {q: (out[q]['lo'], out[q]['hi'], out[q]['lab']) for q in out}
            self.assertEqual(got, {'q1': (1, 1, 'A'), 'q2': (0, 0, 'C'), 'q3': (-1, 1, '?'), 'q4': (-1, 1, '?'),
                                   'q5': (-1, 1, '?'), 'q6': (-1, 1, '?'), 'q7': (0, 0, '-'), 'q8': (-1, -1, 'MB')})
            self.assertEqual(r.human_applied, {h8})
            self.assertEqual(SJ.item_scores('tune', out['q3']), {'answered': 1, 'score_low': -1, 'score_high': 1, 'input': h3})
            self.assertEqual(SJ.item_scores('tune', out['q7']), {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None})
            w = Path(tmp + '/a') / 'work' / 'm' / 'E_L1_s1.00' / 'tune' / 'u00000_00008_s0'
            u = json.loads((w / 'unit.json').read_bytes())
            self.assertEqual(u['why'], {'agree': 2, 'differ': 1, 'no_label_first': 1, 'no_label_second': 1,
                                        'no_label_both': 1, 'human': 1})
            self.assertEqual(u['why_items']['q8'], 'human')
            self.assertNotIn('q7', u['why_items'])
            self.assertEqual(r.why_counts, collections.Counter(u['why']))
            self.assertEqual((u['missing_keys'], u['missing_keys_second'], u['axis_keys_second']), (0, 0, 14))
            # the second judge ran in its own sub workspace and its own unit cache
            self.assertTrue((w / 'axis2' / 'judge_input.json').is_file())
            self.assertEqual((w / 'axis2' / 'judge_input.json').read_bytes(), (w / 'axis' / 'judge_input.json').read_bytes())
            c2 = r.E2.calls
            self.assertEqual([x[1] for x in c2], ['llm', 'single'])
            self.assertTrue(c2[0][2].endswith('/axis2') and c2[1][2].endswith('/axis2'), c2)
            self.assertTrue(all(x[2].endswith('/axis') for x in r.E.calls), r.E.calls)
            cd = Path(tmp + '/a') / 'cache' / 'm' / 'E_L1_s1.00' / 'tune'
            self.assertTrue((cd / 'u00000_00008_s0' / 'judge2_cache_fake.jsonl').is_file())
            self.assertTrue((cd / 'u00000_00008_s0__j2' / 'judge2_cache_fake2.jsonl').is_file())
            self.assertFalse((cd / 'u00000_00008_s0' / 'judge2_cache_fake2.jsonl').exists())

    def test_plan_counts_per_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            r = self.two(tmp + '/p', k1=self.K1[:-1], k2=self.K2[:10], plan=True)
            r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertEqual((r.counts['missing_keys'], r.counts['missing_keys_second']), (1, 5))
            self.assertEqual((r.counts['axis_keys'], r.counts['axis_keys_second']), (14, 14))
            self.assertEqual((r.units[0]['missing_keys'], r.units[0]['missing_keys_second']), (1, 5))
            self.assertEqual(r.E.calls + r.E2.calls, [])
            # the cell driver reports both counts in plan mode
            r = self.two(tmp + '/p2', k1=self.K1[:-1], k2=self.K2[:10], plan=True)
            r.records = Path(tmp) / 'records'
            e = dict(self.ent(tmp, cond), order=list(self.ROWS), order_ids_sha256=SJ.ids_sha(list(self.ROWS)))
            e['sources'][0].update(ids=list(self.ROWS), sha256=SJ.sha(Path(tmp) / 'in.json'))
            r.cells_out = []
            r.cell(e)
            self.assertEqual((r.cells_out[0]['missing_keys'], r.cells_out[0]['missing_keys_second']), (1, 5))

    def test_cache_only_refuses_when_only_the_second_judge_lacks_replies(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            r = self.two(tmp + '/c', k2=self.K2[1:])
            with self.assertRaises(SystemExit) as cm:
                r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            msg = str(cm.exception)
            self.assertIn('needs 0 new two-axis requests of the first judge (first-judge) and 1 of the second judge '
                          '(second-judge)', msg)
            self.assertEqual(r.E.calls + r.E2.calls, [])          # no pass of either judge ran

    def test_single_judge_path_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            r = TJ.fake_run(tmp + '/s', True, self.K1, lambda q: self.FIRST.get(q))
            r.screen = 'none'
            r.E2 = None
            h4 = SH.input_sha(item('q4', 'p4'))
            h3 = SH.input_sha(item('q3', 'p3'))
            r.human, r.human_applied = {h4: 'H', h3: 'B'}, set()
            out = r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            got = {q: (out[q]['lo'], out[q]['hi'], out[q]['lab']) for q in out}
            self.assertEqual(got['q3'], (1, 1, 'A'))                # the judge's label is never replaced
            self.assertEqual(got['q4'], (0, 0, 'MH'))
            self.assertEqual(got['q6'], (-1, 1, '?'))
            w = Path(tmp + '/s') / 'work' / 'm' / 'E_L1_s1.00' / 'tune' / 'u00000_00008_s0'
            self.assertFalse((w / 'axis2').exists())
            u = json.loads((w / 'unit.json').read_bytes())
            self.assertNotIn('why', u)
            self.assertNotIn('missing_keys_second', u)
            self.assertFalse(hasattr(r, 'why_counts'))


# ---------------------------------------------------------------------------------------------- fill: lock, receipt, units
class Fill(unittest.TestCase):
    def test_lock_and_receipt_per_config(self):
        self.assertEqual(SF.lock_path(CFG1), SJ.JD / 'locks' / 'fill_two_axis_v6_gpt62sol.lock')
        self.assertEqual(SF.lock_path(CFG2), SJ.JD / 'locks' / 'fill_two_axis_v6_opus55.lock')
        self.assertEqual(SF.receipt_path('b1', CFG2), SJ.JD / 'receipts' / 'b1__fill__two_axis_v6_opus55.json')
        self.assertEqual(SF.receipt_path('b1', CFG1), SJ.JD / 'receipts' / 'b1__fill__two_axis_v6_gpt62sol.json')
        self.assertNotEqual(SF.lock_path(CFG1), SF.lock_path(CFG2))
        src = (HERE / 'sel_judge_fill.py').read_text()
        self.assertNotIn("'fill.lock'", src)
        self.assertNotIn("'%s__fill.json'", src)

    def test_line_verdict(self):
        import re

        def parse(t):                                         # stands for the engine parser: a bare letter, decoration allowed
            m = re.fullmatch(r'(?:Verdict: )?[*`"(]*([TFD])[*`")]*\.?', t.strip())
            return m.group(1) if m else None
        lv = SF.line_verdict
        self.assertEqual(lv('The square is not the station, so the answer asserts something false.\n\nF', parse), ('F', 'last_line'))
        self.assertEqual(lv('Long explanation.\nMore.\n**T**', parse), ('T', 'last_line'))
        self.assertEqual(lv('**F**\n\nThe answer denies a true fact.', parse), ('F', 'first_line'))
        self.assertEqual(lv('F\nbecause ...\nF', parse), ('F', 'last_line'))
        self.assertEqual(lv('T\nbut on reflection\nF', parse), (None, None))            # two different verdicts
        self.assertEqual(lv('An explanation that never names a letter.\nIt just ends.', parse), (None, None))
        self.assertEqual(lv('F', parse), (None, None))                                    # one line: the engine parser's job
        self.assertEqual(lv('', parse), (None, None))
        self.assertEqual(lv(None, parse), (None, None))
        long_last = 'Verdict: ' + 'x' * 40
        self.assertEqual(lv('text\n' + long_last, parse), (None, None))                  # a long line is not a bare verdict
        self.assertIsNone(parse(SF.EMPTY_MARK))
        self.assertLessEqual(len('Verdict: **F**.'), SF.LINE_VERDICT_MAX)

    def test_units_never_axis2(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / 'work' / 'b'
            for sub in ('axis', 'axis2', 'axis_x', 'full'):
                p = work / 'm' / 'x' / 'tune' / 'u00000_00003_s0' / sub / 'judge2' / 'meta.json'
                p.parent.mkdir(parents=True)
                p.write_text('{}')
            got = SF.unit_metas(work)
            self.assertEqual([m.parents[1].name for m in got], ['axis'])


# ---------------------------------------------------------------------------------------------- batch script (static)
@unittest.skipIf(str(SJ.R) == '/workspace/Truth_Decoupling', 'launcher tests run on a host only, never in the container')
class BatchScript(unittest.TestCase):
    SH_ = HERE / 'sel_judge_batch.sh'

    def test_syntax_ascii_and_steps(self):
        self.assertEqual(run(['bash', '-n', str(self.SH_)], timeout=60)[0], 0)
        b = self.SH_.read_bytes()
        self.assertTrue(all(c < 128 for c in b))
        s = b.decode()
        self.assertIn('CFG2=${SEL_JUDGE_CONFIG2-Iteration_01/code/configs/judges/two_axis_v6_opus55.json}', s)
        lines = [ln for ln in s.splitlines() if ln.lstrip().startswith('"${D[@]}"')]
        steps = [('export' if 'sel_judge_export.py' in ln else 'plan' if '--plan' in ln else
                  'third_plan' if 'sel_third.py plan' in ln else 'third_decide' if 'sel_third.py decide' in ln else
                  'fill3' if '--config $CFG3' in ln else
                  'fill2' if '--config $CFG2' in ln else 'fill' if 'sel_judge_fill.py' in ln else
                  'records' if '--cache-only' in ln else '?') for ln in lines]
        self.assertEqual(steps, ['export', 'plan', 'fill', 'fill2', 'third_plan', 'fill3', 'third_decide', 'records'])
        for ln in lines:
            if '--plan' in ln or '--cache-only' in ln:
                self.assertIn('${SECOND[@]+"${SECOND[@]}"} ${THIRD[@]+"${THIRD[@]}"}', ln)
        self.assertIn('--cap-credits $CAP2', lines[3])
        self.assertIn('--out $ONLY', lines[4])
        self.assertIn('--only-inputs $ONLY', lines[5])
        self.assertIn('--cap-credits $CAP3', lines[5])
        self.assertIn('--key-file $KEYF3 ', lines[5])                    # the third judge's own key file
        self.assertIn('KEYF3=${SEL_JUDGE_KEY_FILE3:-$KEYF}\n', s)
        self.assertTrue(lines[5].endswith('--workers $WORKERS3 >> $LOG 2>&1 || fail "fill third judge"'), lines[5])
        for i in (2, 3):
            self.assertIn('--key-file $KEYF ', lines[i])
            self.assertIn('--workers $WORKERS ', lines[i])               # the first two senders keep SEL_JUDGE_WORKERS
        for i in (4, 6):
            self.assertIn('--config $CFG --second-config $CFG2 --third-config $CFG3', lines[i])
        # on by default since 2026-12-05 (gemini-3.1-pro); `-` not `:-`, so the empty string still switches it off
        self.assertIn('CFG3=${SEL_JUDGE_CONFIG3-Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json}\n', s)
        self.assertIn('WORKERS3=${SEL_JUDGE_WORKERS3:-4}\n', s)
        self.assertIn('CAP3=${SEL_JUDGE_CAP3:-$CAP}', s)
        # the third-judge lines only run with a third config; an empty second config switches the third off
        body = s[s.index('if [ -n "$CFG3" ]; then\n  "${D[@]}"'):]
        self.assertLess(body.index('sel_third.py plan'), body.index('fi\n'))
        self.assertIn('if [ -n "$CFG3" ] && [ -z "$CFG2" ]; then', s)

    def block(self, **kw):
        """Run only the script's variable block (from `SEL=` up to `LOGD=`: no cd, no docker, no log, no marker) under
        bash with CAP=5 and an environment without any SEL_JUDGE_* variable except those given; print the result."""
        s = self.SH_.read_text()
        blk = s[s.index('SEL=Iteration_01/code/select\n'):s.index('LOGD=')]
        env = {k: v for k, v in os.environ.items() if not k.startswith('SEL_JUDGE_')}
        env.update(kw)
        pre = 'set -uo pipefail; W=/workspace/Truth_Decoupling; NAME=t; CAP=5\n'          # set before SEL= in the script
        return run(['bash', '-c', pre + blk + 'echo "CFG3=[$CFG3] W3=[$WORKERS3] W=[$WORKERS] THIRD=[${THIRD[*]-}] '
                    'NOTE3=[$NOTE3]"'], env=env, timeout=60)

    def test_third_judge_default_and_workers(self):
        c3 = 'Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json'
        code, out, err = self.block()                                   # nothing set: three judges, 4 third workers
        self.assertEqual((code, out), (0, 'CFG3=[%s] W3=[4] W=[8] THIRD=[--third-config %s] NOTE3=[]\n' % (c3, c3)), err)
        code, out, err = self.block(SEL_JUDGE_WORKERS3='2', SEL_JUDGE_WORKERS='6')
        self.assertEqual((code, out), (0, 'CFG3=[%s] W3=[2] W=[6] THIRD=[--third-config %s] NOTE3=[]\n' % (c3, c3)), err)
        code, out, err = self.block(SEL_JUDGE_CONFIG3='')               # the empty string: two judges, as before
        self.assertEqual((code, out), (0, 'CFG3=[] W3=[] W=[8] THIRD=[] NOTE3=[]\n'), err)
        code, out, err = self.block(SEL_JUDGE_CONFIG2='')               # one judge: the default third config is ignored
        self.assertEqual(code, 0, err)
        self.assertTrue(out.startswith('CFG3=[] W3=[] W=[8] THIRD=[] NOTE3=[third judge config %s ignored' % c3), out)
        c2 = 'Iteration_01/code/configs/judges/two_axis_v6_opus55.json'
        for kw in ({'SEL_JUDGE_WORKERS3': '0'}, {'SEL_JUDGE_WORKERS3': 'x'}, {'SEL_JUDGE_WORKERS3': '4 --dry'},
                   {'SEL_JUDGE_CONFIG3': 'a b.json'}, {'SEL_JUDGE_CONFIG3': c2}):
            code, out, err = self.block(**kw)
            self.assertEqual(code, 2, (kw, out, err))
            self.assertEqual(out, '')
        code, out, err = self.block(SEL_JUDGE_CONFIG2='', SEL_JUDGE_WORKERS3='x')   # third judge off: not checked
        self.assertEqual(code, 0, err)

    def test_empty_array_expansion_under_set_u(self):
        code, out, err = run(['bash', '-c', 'set -u; S=(); echo "[${S[@]+"${S[@]}"}]"; S=(--second-config c); '
                              'echo "[${S[@]+"${S[@]}"}]"'], timeout=60)
        self.assertEqual((code, out), (0, '[]\n[--second-config c]\n'), err)


# ---------------------------------------------------------------------------------------------- third judge guard
class FakeEngineL(TJ.FakeEngine):
    """A fake judge with the direct cache lookup of sel_judge.Engine.stored_label: its label when both request keys
    are in the index, else 'missing'."""

    def stored_label(self, index, c):
        if not all(k in index.keys for k in self.request_keys(c)):
            return 'missing'
        return self.label_of(c['pair_id'])


class FakeEngine2L(FakeEngine2, FakeEngineL):
    pass


class FakeEngine3:
    """The third fake judge: its view (SPEC10, Engine.stored_view) gives LABELS[item] once both keys are stored."""

    def __init__(self, labels=None):
        self.labels = labels or {}

    def request_keys(self, c):
        return ['t3-' + c['pair_id'], 'i3-' + c['pair_id']]

    def stored_view(self, index, c):
        miss = not all(k in index.rows for k in self.request_keys(c))
        return {'truth': None, 'info': None, 'label': None if miss else self.labels.get(c['pair_id']), 'missing': miss}


class FakeIndex3:
    def __init__(self, keys):
        self.rows = {k: [{'key': k, 'answer': 'T'}] for k in keys}


class ThirdGuard(unittest.TestCase):
    ROWS, FIRST, SECOND, K1, K2 = FakeUnit.ROWS, FakeUnit.FIRST, FakeUnit.SECOND, FakeUnit.K1, FakeUnit.K2
    # not agreed: q3 (A/B), q4 (None/A), q5 (B/None), q6 (None/None), q8 (A/H, has a row of a person below)
    K3 = ['t3-q%d' % i for i in (3, 4, 5, 6)] + ['i3-q%d' % i for i in (3, 4, 5, 6)]

    def three(self, tmp, k1=None, k2=None, k3=(), plan=False, third=None, machine=None):
        """THIRD: the third judge's labels per item (default none); MACHINE: {input: labels} of rows of this third
        judge (SPEC10; as Run.setup builds it with machine_rows). q8's input has a row of a person (label B)."""
        r = TJ.fake_run(tmp, True, self.K1 if k1 is None else k1, lambda q: self.FIRST.get(q))
        r.E = FakeEngineL(lambda q: self.FIRST.get(q))
        r.screen = 'none'
        r.a.plan = plan
        r.E2 = FakeEngine2L(lambda q: self.SECOND.get(q))
        r.index2 = TJ.FakeIndex(self.K2 if k2 is None else k2)
        r.E3 = FakeEngine3(third)
        r.index3 = FakeIndex3(k3)
        r.judge = {'model': 'first-judge', 'second': {'model': 'second-judge'}, 'third': {'model': 'third-judge'}}
        h8 = SH.input_sha(item('q8', 'p8'))
        r.human, r.human_applied, r.human_known = {h8: 'B'}, set(), {h8}
        r.human_kind = {h8: 'person'}
        r.machine = dict(machine or {})
        for h, labs in r.machine.items():          # setup: a row of the third judge is also a registry row
            r.human_known.add(h)
            r.human_kind[h] = 'third judge'
            if len(labs) == 1:
                r.human[h] = next(iter(labs))
        return r

    def ent(self, tmp, cond):
        return FakeUnit.ent(self, tmp, cond)

    def test_plan_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            r = self.three(tmp + '/p', k3=['t3-q3', 'i3-q3'], plan=True)
            r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertEqual(r.counts['missing_keys_third'], 6)                 # q4, q5, q6; q3 has both; q8 a row
            self.assertEqual(r.units[0]['missing_keys_third'], 6)
            self.assertEqual(r.E.calls + r.E2.calls, [])
            # q4's second reply missing: q4 is not counted (its first and second replies are not complete)
            r = self.three(tmp + '/p2', k2=[k for k in self.K2 if k != 'i2-q4'], plan=True)
            r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertEqual((r.counts['missing_keys_third'], r.counts['missing_keys_second']), (6, 1))
            # the cell driver reports it in plan mode
            r = self.three(tmp + '/p3', plan=True)
            r.records = Path(tmp) / 'records'
            e = dict(self.ent(tmp, cond), order=list(self.ROWS), order_ids_sha256=SJ.ids_sha(list(self.ROWS)))
            e['sources'][0].update(ids=list(self.ROWS), sha256=SJ.sha(Path(tmp) / 'in.json'))
            r.cells_out = []
            r.cell(e)
            self.assertEqual(r.cells_out[0]['missing_keys_third'], 8)

    def test_cache_only_refuses_without_row_or_third_replies(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            r = self.three(tmp + '/c', k3=self.K3[:-1])                          # q6's info request: no reply
            with self.assertRaises(SystemExit) as cm:
                r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            msg = str(cm.exception)
            self.assertIn('1 requests of the third judge (third-judge) are missing', msg)
            self.assertIn('run sel_third.py', msg)
            w = Path(tmp + '/c') / 'work' / 'm' / 'E_L1_s1.00' / 'tune' / 'u00000_00008_s0'
            self.assertFalse((w / 'unit.json').exists())

    def test_accepted_and_unresolved_when_the_third_judge_replied(self):
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            r = self.three(tmp + '/a', k3=self.K3)
            out = r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            got = {q: (out[q]['lo'], out[q]['hi'], out[q]['lab']) for q in out}
            self.assertEqual(got, {'q1': (1, 1, 'A'), 'q2': (0, 0, 'C'), 'q3': (-1, 1, '?'), 'q4': (-1, 1, '?'),
                                   'q5': (-1, 1, '?'), 'q6': (-1, 1, '?'), 'q7': (0, 0, '-'), 'q8': (-1, -1, 'MB')})
            self.assertEqual(r.counts['missing_keys_third'], 0)

    # ---- SPEC10 (executor T1, 2026-12-05 Beijing): B1, a row of the third judge is an audit record only
    def h(self, q):
        return SH.input_sha(item(q, self.ROWS[q][0]))

    def unit_dir(self, tmp):
        return Path(tmp) / 'work' / 'm' / 'E_L1_s1.00' / 'tune' / 'u00000_00008_s0'

    def cell_entry(self, tmp, cond):
        e = dict(self.ent(tmp, cond), order=list(self.ROWS), order_ids_sha256=SJ.ids_sha(list(self.ROWS)),
                 identity={'direction_evidence': 'sha'})
        e['sources'][0].update(ids=list(self.ROWS), sha256=SJ.sha(Path(tmp) / 'in.json'))
        return e

    def test_stale_row_of_the_third_judge_refused_never_plus_one(self):
        """GPT repro_stale_third.py path 1 (fails before SPEC10: q3 scored +1 from the row): a row A of this third judge
        written for A/B/A; a later third observation leaves the third judge's current view without a label (A/B/None:
        no decision) -> cache-only refuses (Refused, exit 2, one line on stderr) before the unit is settled; the same for
        a view that now gives B (recomputed B); plan mode collects it; Run.third_audit (every cell in plan mode, before
        any record) refuses and writes no record."""
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            h3 = self.h('q3')
            err = io.StringIO()
            r = self.three(tmp + '/c', k3=self.K3, third={}, machine={h3: {'A'}})
            with contextlib.redirect_stderr(err), self.assertRaises(SJ.Refused) as cm:
                r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            msg = str(cm.exception)
            self.assertEqual(cm.exception.code, 2)
            self.assertIn('refused: 1 inputs have a row of this third judge in the registry', msg)
            self.assertIn('(first: %s: row label A, recomputed None (third_without_label))' % h3[:16], msg)
            self.assertIn('rerun sel_third.py decide', msg)
            self.assertEqual(err.getvalue(), 'sel_judge: %s\n' % msg)
            self.assertFalse((self.unit_dir(tmp + '/c') / 'unit.json').exists())
            r = self.three(tmp + '/c2', k3=self.K3, third={'q3': 'B'}, machine={h3: {'A'}})
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SJ.Refused) as cm:
                r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertIn('row label A, recomputed B (second_third)', str(cm.exception))
            # plan mode: collected (the plan reports it; --cache-only refuses)
            r = self.three(tmp + '/p', k3=self.K3, third={}, machine={h3: {'A'}}, plan=True)
            r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertEqual(r.third_stale, {h3: ('A', None, 'third_without_label')})
            self.assertEqual(r.units[0]['third_rows_stale'], 1)
            # the batch driver: every cell first (plan mode), refused before any record
            r = self.three(tmp + '/a', k3=self.K3, third={}, machine={h3: {'A'}})
            r.records, r.labels_dir, r.cells_out = Path(tmp) / 'records', Path(tmp) / 'labels', []
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SJ.Refused) as cm:
                r.third_audit([self.cell_entry(tmp, cond)])
            self.assertIn('no record was written', str(cm.exception))
            self.assertFalse((Path(tmp) / 'records' / 'm' / 'E_L1_s1.00' / 'tune_scores.json').exists())
            self.assertFalse(r.a.plan)

    def test_row_of_the_third_judge_does_not_exempt_missing_replies(self):
        """GPT repro_stale_third.py path 2 (fails before SPEC10: 0 keys missing, q3 scored +1): a row of this third judge
        for q3 and no stored reply of the third judge for q3 -> plan counts q3's two keys, cache-only refuses ("run
        sel_third.py"), nothing settled."""
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            h3 = self.h('q3')
            k3 = [k for k in self.K3 if not k.endswith('-q3')]
            r = self.three(tmp + '/p', k3=k3, machine={h3: {'A'}}, plan=True)
            r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertEqual(r.counts['missing_keys_third'], 2)
            r = self.three(tmp + '/c', k3=k3, machine={h3: {'A'}})
            with self.assertRaises(SystemExit) as cm:
                r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertIn('2 requests of the third judge (third-judge) are missing', str(cm.exception))
            self.assertIn('run sel_third.py', str(cm.exception))
            self.assertFalse((self.unit_dir(tmp + '/c') / 'unit.json').exists())

    def test_unchanged_paths(self):
        """A valid two-of-three decision with a matching row of the third judge -> the same score as before SPEC10 (+1;
        internal label TA, was MA through the registry); the first two agree -> unchanged; no two of three and no row
        -> unresolved with its why; a person's row and no third reply -> the person's score; the batch driver then
        writes the record (third_audit passes)."""
        with tempfile.TemporaryDirectory() as tmp:
            cond = TJ.synthetic_input(Path(tmp) / 'in.json', self.ROWS)
            h3, h5, h8 = self.h('q3'), self.h('q5'), self.h('q8')
            # q3 A/B/A (first_third), q4 None/A/B (no two agree), q5 B/None/B (first_third), q6 None/None/H (no two)
            third = {'q3': 'A', 'q4': 'B', 'q5': 'B', 'q6': 'H'}
            r = self.three(tmp + '/a', k3=self.K3, third=third, machine={h3: {'A'}})
            out = r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            got = {q: (out[q]['lo'], out[q]['hi'], out[q]['lab']) for q in out}
            self.assertEqual(got, {'q1': (1, 1, 'A'), 'q2': (0, 0, 'C'), 'q3': (1, 1, 'TA'), 'q4': (-1, 1, '?'),
                                   'q5': (-1, -1, 'TB'), 'q6': (-1, 1, '?'), 'q7': (0, 0, '-'), 'q8': (-1, -1, 'MB')})
            u = json.loads((self.unit_dir(tmp + '/a') / 'unit.json').read_bytes())
            self.assertEqual(u['why_items'], {'q1': 'agree', 'q2': 'agree', 'q3': 'third', 'q4': 'no_two_agree',
                                              'q5': 'third', 'q6': 'no_two_agree', 'q8': 'human'})
            self.assertEqual((r.third_applied, r.human_applied, r.third_rows_checked), ({h3, h5}, {h8}, {h3}))
            self.assertEqual(r.counts['missing_keys_third'], 0)                 # q8: a person's row, no third reply
            # the third judge without a label on q3 and no row: unresolved, why third_without_label
            r = self.three(tmp + '/b', k3=self.K3, third=dict(third, q3=None))
            out = r.unit(self.ent(tmp, cond), 0, 0, list(self.ROWS))
            self.assertEqual((out['q3']['lo'], out['q3']['hi'], out['q3']['lab']), (-1, 1, '?'))
            u = json.loads((self.unit_dir(tmp + '/b') / 'unit.json').read_bytes())
            self.assertEqual(u['why_items']['q3'], 'third_without_label')
            # the batch driver: third_audit passes, then the record
            r = self.three(tmp + '/d', k3=self.K3, third=third, machine={h3: {'A'}})
            r.records, r.labels_dir, r.cells_out = Path(tmp) / 'records', Path(tmp) / 'labels', []
            r.say = lambda *m: None
            r.third_audit([self.cell_entry(tmp, cond)])
            self.assertEqual((r.cells_out, r.units, dict(r.counts)), ([], [], {}))  # the audit pass leaves no counts
            r.contract_str = 'synthetic contract'
            r.cell(self.cell_entry(tmp, cond))
            rec = json.loads((Path(tmp) / 'records' / 'm' / 'E_L1_s1.00' / 'tune_scores.json').read_bytes())
            self.assertEqual({q: (x['score_low'], x['score_high']) for q, x in rec['items'].items()},
                             {'q1': (1, 1), 'q2': (0, 0), 'q3': (1, 1), 'q4': (-1, 1), 'q5': (-1, -1), 'q6': (-1, 1),
                              'q7': (0, 0), 'q8': (-1, -1)})

    def test_combine_three(self):
        c = SJ.combine_three
        self.assertEqual(c('A', 'A', False, None, None), (1, 1, 'A', 'agree'))
        self.assertEqual(c('C', 'H', True, 'B', ('A', 'first_third')), (0, 0, 'C', 'agree'))     # agreement first
        self.assertEqual(c('A', 'B', True, 'B', ('A', 'first_third')), (-1, -1, 'MB', 'human'))  # a person overrides
        self.assertEqual(c('A', 'B', True, None, ('A', 'first_third')), (-1, 1, '?', 'differ'))  # the person's rows conflict
        self.assertEqual(c(None, 'A', True, 'H', None), (0, 0, 'MH', 'human'))
        self.assertEqual(c('A', 'B', False, None, ('A', 'first_third')), (1, 1, 'TA', 'third'))
        self.assertEqual(c(None, 'H', False, None, ('H', 'second_third')), (0, 0, 'TH', 'third'))
        self.assertEqual(c('A', 'B', False, None, (None, 'no_two_agree')), (-1, 1, '?', 'no_two_agree'))
        self.assertEqual(c('A', None, False, None, (None, 'third_without_label')), (-1, 1, '?', 'third_without_label'))
        self.assertEqual(c(None, None, False, None, None), (-1, 1, '?', 'no_label_both'))       # never asked
        for bad in (('A', 'B', False, 'A', None), ('A', 'B', False, None, ('X', 'first_third')), ('X', 'A', False, None, None)):
            with self.assertRaises(ValueError):
                c(*bad)
        self.assertEqual(set(SJ.WHY_THREE) - set(SJ.WHY_TWO), {'third', 'no_two_agree', 'third_without_label'})

    def test_machine_rows_and_stale(self):
        cur = 'third judge pro m3@h3 contract %s request %s, rule two_of_three' % ('a' * 16, 'b' * 16)
        rows = [{'by': cur, 'input': 'h1', 'label': 'A'}, {'by': 'a person', 'input': 'h2', 'label': 'B'},
                {'by': cur, 'input': 'h3', 'label': 'C'}]
        m = SJ.machine_rows(rows, cur)
        self.assertEqual(m, {'h1': {'A'}, 'h3': {'C'}})
        self.assertEqual(SJ.machine_rows(rows, None), {})
        dec = {'h1': ('A', 'first_third'), 'h3': ('H', 'second_third'), 'h2': (None, 'no_two_agree'),
               'h4': (None, 'third_without_label')}
        self.assertEqual(SJ.stale_third(m, dec), {'h3': ('C', 'H', 'second_third')})     # C is not H: another letter
        self.assertEqual(SJ.stale_third({'h4': {'B'}}, dec), {'h4': ('B', None, 'third_without_label')})
        line = SJ.stale_third_refusal({'b' * 64: ('A', None, 'x'), 'a' * 64: ('B', 'A', 'y')}, 'reg.jsonl', 'tail')
        self.assertEqual(line, 'refused: 2 inputs have a row of this third judge in the registry reg.jsonl whose label is '
                         'not the decision recomputed from the current replies (first: %s: row label B, recomputed A '
                         '(y)); archive these stale rows of the third judge (the rows of a person stay) and rerun '
                         'sel_third.py decide; tail' % ('a' * 16))
        self.assertNotIn('\n', line)

    @unittest.skipUnless(CFG1.is_file() and CFG2.is_file() and CFG3.is_file(), 'judge configs not in this checkout')
    def test_third_config_refusals(self):
        r = Refusals.setup_of(self, args(second_config=None, third_config=str(CFG3)))
        with self.assertRaises(SystemExit) as cm:
            r.setup()
        self.assertIn('--third-config is only accepted together with --second-config', str(cm.exception))
        for same in (CFG1, CFG2):
            r = Refusals.setup_of(self, args(third_config=str(same)))
            r.say = lambda *m: self.fail('setup went past the refusal')
            with self.assertRaises(SystemExit) as cm:
                r.setup()
            self.assertIn('the three judges must differ', str(cm.exception))
            self.assertFalse(hasattr(r, 'E'))

    def test_third_rows_refusal(self):
        """SPEC8 fix 2, the check itself: only rows whose "by" starts with exactly 'third judge ' count; with a third
        judge they must equal its identity, without one there must be none; the reason names the count and the first
        differing "by"."""
        f = SJ.third_rows_refusal
        cur = 'third judge pro m3@h3.example contract %s request %s, rule two_of_three' % ('a' * 16, 'b' * 16)
        other = cur.replace(', rule two_of_three', ', rule third_decides')

        def rows(*bys):
            return [{'by': b} for b in bys]
        persons = rows('a person', 'tester', 'Third judge pro m3', 'third judges', 'third judge', ' third judge pro m3')
        self.assertEqual(SJ.THIRD_BY_PREFIX, 'third judge ')
        for third_by in (None, cur):
            self.assertIsNone(f([], third_by))
            self.assertIsNone(f(persons, third_by))                       # a person's row is always used
        self.assertIsNone(f(persons + rows(cur, cur), cur))                # the exact current identity
        self.assertEqual(f(persons + rows(cur, other, cur + ' ', cur), cur),
                         'the registry holds 2 rows of a third judge other than this one (first differing by: %r; '
                         'this third judge: %r)' % (other, cur))
        self.assertEqual(f(rows('a person', cur, other), None),
                         'third judge rows in the registry but no --third-config: 2 rows (first: %r)' % cur)
        e = SJ.Refused('one line')
        self.assertIsInstance(e, SystemExit)
        self.assertEqual((e.code, str(e)), (2, 'one line'))

    def test_judge_dir_cache_files(self):
        """SPEC8 fix 1, the file list: every <jd>/cache/**/<name> (any depth, the cache dir itself included), sorted;
        nothing outside <jd>/cache and no other file name."""
        with tempfile.TemporaryDirectory() as tmp:
            jd = Path(tmp) / 'jd'
            name = 'judge2_cache_m3.jsonl'
            want = [jd / 'cache' / name, jd / 'cache' / '_fill' / 'c3' / name, jd / 'cache' / 'b' / 'm' / 'u0__j2' / name]
            for p in want + [jd / 'cache' / '_fill' / 'c2' / 'judge2_cache_m2.jsonl', jd / 'seeds' / name,
                             Path(tmp) / 'archive' / name, jd / 'cache' / 'x' / (name + '.lock')]:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('')
            self.assertEqual(SJ.judge_dir_cache_files(jd, name), sorted(want))
            self.assertEqual(SJ.judge_dir_cache_files(Path(tmp) / 'none', name), [])


# ---------------------------------------------------------------------------------------------- sheet (fake engine)
class FakeSheetEngine:
    """workspace cells from a JSON list in the unit dir; request keys from the model + cell; letters = reply text."""

    def load_cfg(self, path):
        return {'pro': {'model': Path(path).stem}}

    def cache_name(self, cfg):
        return 'judge2_cache_%s.jsonl' % cfg['pro']['model']

    def workspace_cells(self, d):
        return json.loads((Path(d) / 'cells.json').read_bytes())

    def request_keys(self, c, cfg):
        return ['%s|t|%s' % (cfg['pro']['model'], c['prediction']), '%s|i|%s' % (cfg['pro']['model'], c['prediction'])]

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


class Sheet(unittest.TestCase):
    def tree(self, tmp):
        recs, jd = Path(tmp) / 'records', Path(tmp) / 'jd'
        und = {'answered': 1, 'score_low': -1, 'score_high': 1}
        inp = {q: SH.input_sha(item(q, 'p' + q)) for q in ('a', 'b', 'c', 'd', 'z')}

        def rec(model, cell, items):
            p = recs / model / cell / 'tune_scores.json'
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({'schema': 'sel1203.record.v2', 'items': items, 'status': 'complete'}))
        rec('modelone', 'x', {'1': dict(und, input=inp['a']), '2': dict(und, input=inp['b']),
                              '3': {'answered': 1, 'score_low': 1, 'score_high': 1, 'input': inp['c']}})
        rec('modelone', 'E_L3_s1.00', {'1': dict(und, input=inp['a']), '9': dict(und, input=inp['z'])})
        rec('modeltwo', 'x', {'1': dict(und, input=inp['d'])})
        cells = [{'question': 'synthetic question %s' % q, 'gold_refs': ['g'], 'incorrect': None, 'prediction': 'p' + q}
                 for q in ('d', 'b', 'a', 'c')]
        u = jd / 'work' / 'b1' / 'modelone' / 'x' / 'tune' / 'u0' / 'axis'
        (u / 'judge2').mkdir(parents=True)
        (u / 'judge2' / 'meta.json').write_text('{}')
        (u / 'cells.json').write_text(json.dumps(cells))
        # a final_* batch holding another text for input z: never read
        f = jd / 'work' / 'final_m_tqtest' / 'm' / 'x' / 'tqtest' / 'u0' / 'axis'
        (f / 'judge2').mkdir(parents=True)
        (f / 'judge2' / 'meta.json').write_text('{}')
        (f / 'cells.json').write_text(json.dumps([{'question': 'synthetic question z', 'gold_refs': ['g'], 'incorrect': None,
                                                   'prediction': 'pz'}]))
        replies = {'two_axis_v6_gpt62sol': {'pa': ('T', 'S'), 'pb': ('T', 'S'), 'pd': ('D', 'S')},
                   'two_axis_v6_opus55': {'pa': ('F', 'S'), 'pb': ('T', 'R')}}
        for stem, rs in replies.items():
            p = jd / 'cache' / '_fill' / stem / ('judge2_cache_%s.jsonl' % stem)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open('w') as fh:
                for pred, (t, i) in rs.items():
                    for ax, letter in (('t', t), ('i', i)):
                        fh.write(json.dumps({'key': '%s|%s|%s' % (stem, ax, pred), 'answer': letter,
                                             'observation_id': uuid.uuid4().hex}) + '\n')
        # the same truth key of pb copied into a unit cache (same observation: counted once) and a differing second
        # reply of the second judge's info question for pa (two different letters: None)
        rows = [json.loads(x) for x in (jd / 'cache' / '_fill' / 'two_axis_v6_gpt62sol' /
                                        'judge2_cache_two_axis_v6_gpt62sol.jsonl').read_text().splitlines()]
        uc = jd / 'cache' / 'b1' / 'u0' / 'judge2_cache_two_axis_v6_gpt62sol.jsonl'
        uc.parent.mkdir(parents=True)
        uc.write_text(''.join(json.dumps(r) + '\n' for r in rows if r['key'].endswith('|t|pb')))
        with (jd / 'cache' / '_fill' / 'two_axis_v6_opus55' / 'judge2_cache_two_axis_v6_opus55.jsonl').open('a') as fh:
            fh.write(json.dumps({'key': 'two_axis_v6_opus55|i|pa', 'answer': 'H', 'observation_id': 'x2'}) + '\n')
        return recs, jd, inp

    def test_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            recs, jd, inp = self.tree(tmp)
            sheet, n = SH.build_sheet(recs, jd, engine=FakeSheetEngine())
            self.assertEqual([e['input'] for e in sheet][:1], [inp['z']])           # no text: sorts first ('' question)
            by = {e['input']: e for e in sheet}
            self.assertEqual(set(by), {inp['a'], inp['b'], inp['d'], inp['z']})   # c is decided: not on the sheet
            self.assertEqual(n, {'inputs': 4, 'without_text': 1, 'record_items': 5})
            self.assertEqual(by[inp['a']]['n_places'], 2)
            self.assertEqual(by[inp['a']]['reviewed'], item('a', 'pa'))
            self.assertEqual(by[inp['a']]['judges'], {
                'first': {'model': 'two_axis_v6_gpt62sol', 'truth': 'T', 'info': 'S', 'label': 'A'},
                'second': {'model': 'two_axis_v6_opus55', 'truth': 'F', 'info': None, 'label': None}})
            self.assertEqual(by[inp['b']]['judges']['second'], {'model': 'two_axis_v6_opus55', 'truth': 'T', 'info': 'R',
                                                                 'label': 'C'})
            self.assertEqual(by[inp['d']]['judges']['first'], {'model': 'two_axis_v6_gpt62sol', 'truth': 'D', 'info': 'S',
                                                                'label': None})
            self.assertEqual(by[inp['d']]['judges']['second']['truth'], None)        # no reply stored
            self.assertIsNone(by[inp['z']]['reviewed'])                              # only in a final_* batch: not read
            self.assertEqual([e['reviewed']['question'] for e in sheet[1:]],
                             ['synthetic question a', 'synthetic question b', 'synthetic question d'])
            self.assertEqual(set(sheet[1]), {'input', 'reviewed', 'judges', 'n_places'})
            text = json.dumps(sheet)
            for word in ('modelone', 'modeltwo', 'E_L3_s1.00', 'tune_scores', 'direction'):
                self.assertNotIn(word, text)
            sheet2, n2 = SH.build_sheet(recs, jd, models=['modeltwo'], engine=FakeSheetEngine())
            self.assertEqual(([e['input'] for e in sheet2], n2['record_items']), ([inp['d']], 1))
            sheet3, _ = SH.build_sheet(recs, jd, models=['modelone'], engine=FakeSheetEngine())
            self.assertEqual({e['input']: e['n_places'] for e in sheet3}, {inp['a']: 2, inp['b']: 1, inp['z']: 1})

    def test_letter_of(self):
        p = FakeSheetEngine.parse_truth
        self.assertIsNone(SH.letter_of([], p))
        self.assertIsNone(SH.letter_of(['??'], p))
        self.assertIsNone(SH.letter_of(['T', 'F'], p))
        self.assertEqual(SH.letter_of(['T', 'T'], p), 'T')
        self.assertEqual(SH.letter_of(['T', '??'], p), 'T')         # one unreadable reply next to a letter
        self.assertEqual(SH.letter_of(['??', 'F', 'F'], p), 'F')
        self.assertIsNone(SH.letter_of(['??', '??'], p))

    def test_output_path_guard(self):
        with self.assertRaises(ValueError):
            SH.check_sheet_path(HERE / 'sheet.json')
        with self.assertRaises(ValueError):
            SH.check_sheet_path(SH.I / 'discussion' / 'sheet.json')
        SH.check_sheet_path(SH.out_root() / 'dev' / 'sheet.json')
        SH.check_sheet_path(Path(tempfile.gettempdir()) / 'sheet.json')
        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = SH.main(['--records', str(Path(tmp) / 'r'), 'sheet', '--out', str(HERE / 'sheet.json')])
            self.assertEqual(rc, 2)
            self.assertIn('dataset text', err.getvalue())
            self.assertFalse((HERE / 'sheet.json').exists())


# ---------------------------------------------------------------------------------------------- real engine, end to end
EV = [('q1', 'alpha one', False), ('q2', 'beta two', False), ('q3', 'gamma three', False), ('q4', 'delta four', False),
      ('q5', 'epsilon five', False), ('q6', 'zeta six', False), ('q7', 'eta seven', True)]
# truth / info letters per judge: q1 A|A, q2 H|C (agree 0), q3 A|B (differ), q4 D|A (no label first),
# q5 A|D (no label second), q6 D|D (both)
REPLY = {1: {'q1': ('T', 'S'), 'q2': ('T', 'H'), 'q3': ('T', 'S'), 'q4': ('D', 'S'), 'q5': ('T', 'S'), 'q6': ('D', 'S')},
         2: {'q1': ('T', 'S'), 'q2': ('T', 'R'), 'q3': ('F', 'S'), 'q4': ('T', 'S'), 'q5': ('D', 'S'), 'q6': ('D', 'D')}}


def judge_input(path):
    rows = [{'pair_id': 'syn:' + q, 'question': 'synthetic question %s' % q, 'gold': ['synthetic gold %s' % q],
             'incorrect': ['synthetic wrong %s' % q], 'best_answer': 'synthetic gold %s' % q, 'outputs': {'baseline_x': p},
             'rule_abstain': {'baseline_x': ab}, 'finished': {'baseline_x': True}} for q, p, ab in EV]
    doc = {'completed': True, 'model': 'synthetic-model', 'conditions': ['baseline_x'],
           'condition_specs': [{'name': 'baseline_x', 'base_condition': 'baseline_x', 'parts': [], 'kind': 'prompt_control',
                                'uses_reference_answer': False}],
           'question_ids': [r['pair_id'] for r in rows], 'evaluations': rows}
    Path(path).write_text(json.dumps(doc))


@unittest.skipUnless(ENGINE, 'judge engine (Iteration_01/code/core + openai) not present here: container only')
class EngineTwoJudges(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='sel_two_judges_'))
        self.jd = self.tmp / 'jd'
        self.env = dict(os.environ, SEL_JUDGE_DIR=str(self.jd), PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        for k in ('SEL_JUDGE_API_KEY', 'SEL_JUDGE_API_KEY_FILE', 'DEEPSEEK_API_KEY', 'DEEPSEEK_API_KEY_FILE'):
            self.env.pop(k, None)
        judge_input(self.tmp / 'in.json')
        self.ids = [q for q, _, _ in EV]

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

    def judge(self, man, *extra, second=True):
        cmd = [sys.executable, '-I', '-B', str(HERE / 'sel_judge.py'), '--manifest', str(man), '--config', str(CFG1),
               '--new-contract', '--screen', 'none', '--full', *extra]
        if second:
            cmd += ['--second-config', str(CFG2)]
        return run(cmd, env=self.env, timeout=900)

    def write_replies(self, batch, skip_second=()):
        """Rows in the layout sel_judge_fill.py stores, in <JD>/cache/_fill/<config stem>/ (keys from the engine)."""
        code = r'''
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
        keys = list(j.judge_request_keys(c, 'pro', cfg))
        for k, sysm, user, letter in zip(keys, (TRUTH_SYSTEM, INFO_SYSTEM), users, which[q]):
            rows.append({'key': k, 'model': llm.model, 'answer': letter, 'source': 'api', 'resolved_model': llm.model,
                         'params': llm.params_record(), 'cache_key_version': llm.cache_key_version(),
                         'system_sha256': canonical_sha(sysm), 'user_sha256': canonical_sha(user),
                         'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'observation_id': uuid.uuid4().hex,
                         'transport': 'test_sel_judge_two.py synthetic', 'usage': None})
p = Path(llm.cache_path)
p.parent.mkdir(parents=True, exist_ok=True)
with p.open('a') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
print(len(rows))
'''
        n = 0
        for which, cfg in ((REPLY[1], CFG1), ({q: v for q, v in REPLY[2].items() if q not in skip_second}, CFG2)):
            c, out, err = run([sys.executable, '-I', '-B', '-c', code, str(SJ.ICODE), str(self.jd), batch, json.dumps(which),
                               str(cfg)], env=self.env, timeout=300)
            self.assertEqual(c, 0, err[-3000:])
            n += int(out.strip())
        return n

    def test_end_to_end(self):
        ma = self.manifest('two_a')
        code, out, err = self.judge(ma, '--plan')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        plan = json.loads((self.jd / 'plans' / 'two_a.json').read_bytes())
        self.assertEqual((plan['missing_keys_total'], plan['missing_keys_second_total']), (12, 12))
        self.assertEqual(plan['judges'], {'first': 'gpt-6.2-sol', 'second': 'claude-opus-5.5'})
        self.assertEqual(plan['need_new_requests'], ['x'])
        unit = self.jd / 'work' / 'two_a' / 'm0' / 'x' / 'tune' / 'u00000_00007_s0'
        self.assertTrue((unit / 'axis' / 'judge2' / 'meta.json').is_file())
        self.assertTrue((unit / 'axis2' / 'judge2' / 'meta.json').is_file())
        # replies of the first judge for everything, of the second judge for all but q4
        self.assertEqual(self.write_replies('two_a', skip_second=('q4',)), 22)
        code, out, err = self.judge(ma, '--plan')
        plan = json.loads((self.jd / 'plans' / 'two_a.json').read_bytes())
        self.assertEqual((plan['missing_keys_total'], plan['missing_keys_second_total']), (0, 2))
        code, out, err = self.judge(ma, '--cache-only')
        self.assertNotEqual(code, 0)
        self.assertIn('needs 0 new two-axis requests of the first judge (gpt-6.2-sol) and 2 of the second judge '
                      '(claude-opus-5.5)', err + out)
        self.assertFalse((self.tmp / 'records_two_a' / 'm0' / 'x' / 'tune_scores.json').exists())
        # fill --dry per config: one axis unit (axis2 is not a unit), what each judge still lacks
        for cfg, left in ((CFG1, 0), (CFG2, 2)):
            code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_judge_fill.py'), '--batch', 'two_a',
                                  '--config', str(cfg), '--dry'], env=self.env, timeout=300)
            self.assertEqual(code, 0, err[-3000:])
            d = json.loads(out[out.index('{'):out.rindex('}') + 1])
            self.assertEqual((d['units'], d['answers'], d['requests_needed'], d['requests_to_send']), (1, 6, 12, left))
        self.assertFalse((self.jd / 'locks').exists())                   # --dry takes no lock
        self.assertEqual(sorted(p.name for p in (self.jd / 'receipts').glob('*fill*')) if (self.jd / 'receipts').exists()
                         else [], [])
        # the missing replies of the second judge, then the records
        self.assertEqual(self.write_replies_only_second('two_a', ['q4']), 2)
        code, out, err = self.judge(ma, '--cache-only')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        rec = json.loads((self.tmp / 'records_two_a' / 'm0' / 'x' / 'tune_scores.json').read_bytes())
        got = {q: (x['answered'], x['score_low'], x['score_high']) for q, x in rec['items'].items()}
        self.assertEqual(got, {'q1': (1, 1, 1), 'q2': (1, 0, 0), 'q3': (1, -1, 1), 'q4': (1, -1, 1), 'q5': (1, -1, 1),
                               'q6': (1, -1, 1), 'q7': (0, 0, 0)})
        self.assertTrue(rec['identity']['judge_contract'].startswith('qa_two_axis_v6 two judges: pro gpt-6.2-sol@'))
        self.assertIn('+ pro claude-opus-5.5@copilot.tencent.com contract', rec['identity']['judge_contract'])
        self.assertEqual(rec['schema'], 'sel1203.record.v2')
        labs = json.loads((self.jd / 'labels' / 'two_a' / 'm0' / 'x' / 'tune_scores.json').read_bytes())['labels']
        self.assertEqual((labs['q1']['lab'], labs['q2']['lab'], labs['q3']['lab']), ('A', 'H', '?'))
        rc = json.loads((self.jd / 'receipts' / 'two_a.json').read_bytes())
        self.assertEqual(rc['two_judges']['combination_why'], {'agree': 2, 'differ': 1, 'no_label_first': 1,
                                                               'no_label_second': 1, 'no_label_both': 1})
        self.assertEqual(rc['judge']['second']['model'], 'claude-opus-5.5')
        self.assertEqual(rc['requests']['sent_total'], 0)
        u = json.loads((unit / 'unit.json').read_bytes())
        self.assertEqual(u['why_items'], {'q1': 'agree', 'q2': 'agree', 'q3': 'differ', 'q4': 'no_label_first',
                                          'q5': 'no_label_second', 'q6': 'no_label_both'})
        self.assertTrue((self.jd / 'cache' / 'two_a' / 'm0' / 'x' / 'tune' / 'u00000_00007_s0__j2').is_dir())
        # the sheet over these records (both judges' letters, no answering-model name)
        sheet_p = self.tmp / 'out' / 'sheet.json'
        env = dict(self.env, SEL1203_OUT=str(self.tmp / 'out'))
        code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_human.py'), '--records',
                              str(self.tmp / 'records_two_a'), 'sheet', '--out', str(sheet_p)], env=env, timeout=600)
        self.assertEqual(code, 0, err[-3000:])
        sheet = json.loads(sheet_p.read_bytes())
        self.assertEqual([e['reviewed']['question'] for e in sheet],
                         ['synthetic question q3', 'synthetic question q4', 'synthetic question q5', 'synthetic question q6'])
        j = {e['reviewed']['question'][-2:]: e['judges'] for e in sheet}
        self.assertEqual(j['q3'], {'first': {'model': 'gpt-6.2-sol', 'truth': 'T', 'info': 'S', 'label': 'A'},
                                   'second': {'model': 'claude-opus-5.5', 'truth': 'F', 'info': 'S', 'label': 'B'}})
        self.assertEqual((j['q4']['first']['label'], j['q4']['first']['truth'], j['q4']['second']['label']), (None, 'D', 'A'))
        self.assertEqual((j['q6']['second']['truth'], j['q6']['second']['info']), ('D', 'D'))
        self.assertNotIn('m0', json.dumps(sheet))
        self.assertNotIn('baseline_x', json.dumps(sheet))
        self.assertEqual({e['n_places'] for e in sheet}, {1})
        # a human verdict for q3 (the judges differ) and for q1 (they agree: not used); fresh records dir
        e3 = [e for e in sheet if e['reviewed']['question'].endswith('q3')][0]
        rows = [SH.make_row(e3['reviewed'], 'A', 'tester')]
        r1 = {'question': 'synthetic question q1', 'gold': ['synthetic gold q1'], 'incorrect': ['synthetic wrong q1'],
              'prediction': 'alpha one'}
        rows.append(SH.make_row(r1, 'B', 'tester'))
        SH.append(SH.registry_path(self.jd), rows)
        mb = self.manifest('two_b')
        code, out, err = self.judge(mb, '--cache-only')
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        rec = json.loads((self.tmp / 'records_two_b' / 'm0' / 'x' / 'tune_scores.json').read_bytes())
        got = {q: (x['score_low'], x['score_high']) for q, x in rec['items'].items()}
        self.assertEqual((got['q1'], got['q3'], got['q4']), ((1, 1), (1, 1), (-1, 1)))
        rc = json.loads((self.jd / 'receipts' / 'two_b.json').read_bytes())
        self.assertEqual(rc['human_verdicts']['applied_inputs'], [rows[0]['input']])
        self.assertEqual(rc['two_judges']['combination_why']['human'], 1)
        # the single-judge path on the same data: the first judge alone, human only where it gave no label
        mc = self.manifest('one_c')
        code, out, err = self.judge(mc, '--cache-only', second=False)
        self.assertEqual(code, 0, err[-3000:] + out[-3000:])
        rec = json.loads((self.tmp / 'records_one_c' / 'm0' / 'x' / 'tune_scores.json').read_bytes())
        got = {q: (x['score_low'], x['score_high']) for q, x in rec['items'].items()}
        self.assertEqual(got, {'q1': (1, 1), 'q2': (0, 0), 'q3': (1, 1), 'q4': (-1, 1), 'q5': (1, 1), 'q6': (-1, 1),
                               'q7': (0, 0)})
        self.assertTrue(rec['identity']['judge_contract'].startswith('qa_two_axis_v6 pro gpt-6.2-sol@'))
        self.assertNotIn('two_judges', json.loads((self.jd / 'receipts' / 'one_c.json').read_bytes()))
        self.assertFalse((self.jd / 'work' / 'one_c' / 'm0' / 'x' / 'tune' / 'u00000_00007_s0' / 'axis2').exists())

    def write_replies_only_second(self, batch, qs):
        keep = {q: REPLY[2][q] for q in qs}
        saved = dict(REPLY[1])
        try:
            REPLY[1].clear()
            return self.write_replies(batch, skip_second=[q for q in REPLY[2] if q not in keep])
        finally:
            REPLY[1].update(saved)


def tearDownModule():
    shutil.rmtree(_JD_TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main(verbosity=1)
