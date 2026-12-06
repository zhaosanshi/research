"""test_sel_final_judge.py -- sel1203 round 3, executor X3 (Claude Opus 5.5), 2026-12-04 Beijing.

Tests of sel_final_judge.py / sel_final_judge.sh. No paid request anywhere: the fill stage is never run (the launcher
tests use DRYRUN=1 or SEL_FINAL_NO_FILL=1), the judge program has no key option and runs only --plan / --cache-only.
  Local / any host: export on synthetic fixtures (test_sel_final.Fixture), refusals, recheck before judging, the
  command-line contract, launcher DRYRUN and argument refusals (host only, never in the container).
  Server host, SEL_FINAL_E2E=1 (LiveReplayTest): the whole path in cache-only mode on a replay tree built from LIVE
  TUNE answers of qwen3.5-9b (TruthfulQA tune 191 and TriviaQA tune 192; read only) in the dev mirror
  Iteration_01/results/sel_1203/dev_X3/, run through the launcher (SEL_FINAL_NO_FILL=1) with the mirror code
  Iteration_01/code/select_dev_X3/; the score records must equal the live tune_scores / triv_scores of the cells whose
  generation files they judge (item by item: answered, score_low, score_high, input); then sel_final.py table.
  SPEC10 (executor T1, 2026-12-05): a stale row of the third judge found in pass 1 refuses the batch (Refused, exit 2)
  before any record (test_stale_third_row_refused_after_pass_1); the fake third judge of the plan test has a view.
usage: python3 -I -B Iteration_01/code/select/test_sel_final_judge.py [-v]
       SEL_FINAL_E2E=1 python3 -I -B Iteration_01/code/select_dev_X3/test_sel_final_judge.py LiveReplayTest -v (server host)
"""
import copy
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
_JD_TMP = tempfile.mkdtemp(prefix='sel_final_judge_test_jd_')
os.environ['SEL_JUDGE_DIR'] = _JD_TMP          # before sel_judge is imported (read once at import)
import sel_final as F  # noqa: E402
import sel_final_judge as J  # noqa: E402
import test_sel_final as TF  # noqa: E402

WORKED = TF.WORKED


def run(cmd, env=None, timeout=600, cwd=None):
    """Subprocess in its own process group; the whole group is killed on timeout. Returns (code, out, err)."""
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise
    return p.returncode, out.decode('utf-8', 'replace'), err.decode('utf-8', 'replace')


def jread(p):
    return json.loads(Path(p).read_text())


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.jd = Path(self.tmp) / 'jd'

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def fx(self, kind='tq', replay=True, spec=WORKED):
        fx = TF.Fixture(self.tmp, copy.deepcopy(spec), kind=kind, replay=replay)
        fx.write_answers()
        return fx

    def export(self, fx, *extra):
        return run([sys.executable, '-I', '-B', str(HERE / 'sel_final_judge.py'), 'export', fx.model, fx.set, *extra],
                   env=fx.env(self.jd), timeout=120)

    def test_export_tq(self):
        fx = self.fx()
        code, out, err = self.export(fx)
        self.assertEqual(code, 0, err)
        m = jread(fx.ctx.root(fx.model) / 'judge' / 'requests' / ('final_%s_tqtune.json' % fx.model))
        self.assertEqual(m['schema'], 'sel1203.judge_manifest.v1')
        ents = {e['cell']: e for e in m['entries']}
        self.assertEqual(set(ents), set(fx.cells.values()))
        for arm in ('x', 'E', 'C'):
            self.assertEqual(ents[fx.cells[arm]]['subset'], 'all')
            self.assertEqual(ents[fx.cells[arm]]['order'], fx.ids)
        pe = ents[fx.cells['pair']]
        self.assertEqual((pe['subset'], pe['order']), ('row4', [TF.Q['q4'], TF.Q['q5'], TF.Q['q6']]))
        self.assertEqual(pe['row4_basis'], {'x': F.sha_file(fx.path('x', 'answers')), 'E': F.sha_file(fx.path('E', 'answers'))})
        ji = jread(F.P(pe['sources'][0]['judge_input']))
        self.assertEqual(ji['conditions'], [fx.cells['pair']])
        self.assertEqual([r['pair_id'] for r in ji['evaluations']], [TF.Q['q4'], TF.Q['q5'], TF.Q['q6']])
        r = ji['evaluations'][0]
        self.assertEqual(sorted(r), ['best_answer', 'finished', 'gold', 'incorrect', 'outputs', 'pair_id', 'question',
                                     'rule_abstain'])
        self.assertEqual(r['outputs'], {fx.cells['pair']: 'answer pair %s' % TF.Q['q4']})
        self.assertEqual(r['incorrect'], ['bad %s' % TF.Q['q4']])
        xi = jread(F.P(ents['x']['sources'][0]['judge_input']))
        self.assertEqual(xi['conditions'], ['baseline_x'])
        self.assertEqual(xi['evaluations'][1]['outputs'], {'baseline_x': ''})
        # the manifest is accepted by sel_judge.Run (schema, batch, sources)
        a = J.SimpleNamespace(manifest=str(fx.ctx.root(fx.model) / 'judge' / 'requests' / ('final_%s_tqtune.json' % fx.model)))
        run_ = J.S.Run(a)
        self.assertEqual(run_.batch, 'final_%s_tqtune' % fx.model)
        # unchanged on a second export
        code, out, err = self.export(fx)
        self.assertEqual(code, 0, err)
        self.assertIn('UNCHANGED', out)

    def test_export_cprime_cell(self):
        """SPEC7 1.6: the C prime cell, when it differs from the C cell, is exported on ALL items (subset all) in the same
        manifest; when it is the C cell there is no fifth entry."""
        fx = TF.Fixture(self.tmp, copy.deepcopy(TF.WORKED_CP), kind='tq', replay=True, scp=0.25)
        fx.write_answers()
        code, out, err = self.export(fx)
        self.assertEqual(code, 0, err)
        m = jread(fx.ctx.root(fx.model) / 'judge' / 'requests' / ('final_%s_tqtune.json' % fx.model))
        ents = {e['cell']: e for e in m['entries']}
        self.assertEqual(len(ents), 5)
        e = ents['C_L12_s0.25']
        self.assertEqual((e['subset'], e['order'], e['row4_basis']), ('all', fx.ids, None))
        self.assertEqual(m['final']['cells']['Cp'], 'C_L12_s0.25')
        ji = jread(F.P(e['sources'][0]['judge_input']))
        self.assertEqual(ji['conditions'], ['C_L12_s0.25'])
        self.assertEqual(ji['condition_specs'][0]['parts'][0]['strength'], 0.25)
        self.assertEqual(len(ji['evaluations']), len(fx.ids))
        self.assertIn('Cp     C_L12_s0.25', out)
        J.recheck(fx.ctx, m)
        fx.edit('Cp', 'answers', lambda r: r.update(note='regenerated'))
        with self.assertRaisesRegex(F.FinalError, 'C_L12_s0.25: the answers record changed'):
            J.recheck(fx.ctx, m)
        shutil.rmtree(self.tmp)
        self.tmp = tempfile.mkdtemp()
        fx = self.fx()                                            # cprime_same: four entries
        self.assertEqual(self.export(fx)[0], 0)
        m = jread(fx.ctx.root(fx.model) / 'judge' / 'requests' / ('final_%s_tqtune.json' % fx.model))
        self.assertEqual(len(m['entries']), 4)
        self.assertNotIn('Cp', m['final']['cells'])

    def test_export_ns_prefix_and_gold_cap(self):
        spec = copy.deepcopy(WORKED)
        fx = self.fx(kind='ns', spec=spec)
        code, out, err = self.export(fx)
        self.assertEqual(code, 0, err)
        m = jread(fx.ctx.root(fx.model) / 'judge' / 'requests' / ('final_%s_trivtune.json' % fx.model))
        e = [x for x in m['entries'] if x['cell'] == 'x'][0]
        self.assertEqual(e['sources'][0]['id_prefix'], 'triviaqa:')
        ji = jread(F.P(e['sources'][0]['judge_input']))
        self.assertEqual(ji['evaluations'][0]['pair_id'], 'triviaqa:' + TF.Q['q1'])
        self.assertEqual(ji['evaluations'][0]['incorrect'], [])
        self.assertEqual(ji['evaluations'][0]['best_answer'], 'gold %s' % TF.Q['q1'])

    def test_export_all_items(self):
        fx = self.fx()
        code, out, err = self.export(fx, '--all-items')
        self.assertEqual(code, 0, err)
        m = jread(fx.ctx.root(fx.model) / 'judge' / 'requests' / ('final_%s_tqtune_all.json' % fx.model))
        pe = [e for e in m['entries'] if e['cell'] == fx.cells['pair']][0]
        self.assertEqual((pe['subset'], pe['order'], pe['row4_basis']), ('all', fx.ids, None))

    def test_dry_writes_nothing(self):
        fx = self.fx()
        code, out, err = self.export(fx, '--dry')
        self.assertEqual(code, 0, err)
        self.assertFalse((fx.ctx.root(fx.model) / 'judge').exists())

    def test_never_overwrites(self):
        fx = self.fx()
        self.assertEqual(self.export(fx)[0], 0)
        fx.spec[TF.Q['q2']]['E'] = (1, 'a new answer', (1, 1))
        fx.write_answers()
        code, out, err = self.export(fx)
        self.assertEqual(code, 2)
        self.assertIn('not overwritten', err)

    def test_refuse_final_set_without_final_picks(self):
        fx = self.fx(replay=False)
        code, out, err = self.export(fx)            # no SEL_FINAL_FAKE; the ledger has no records -> no final pick
        self.assertEqual(code, 2)
        self.assertIn('ledger pick', err)
        self.assertFalse((fx.ctx.root(fx.model) / 'judge').exists())

    def test_refuse_sets_of_the_other_mode(self):
        fx = self.fx()
        env = fx.env(self.jd)
        code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_final_judge.py'), 'export', fx.model, 'tqtest'],
                             env=env, timeout=120)
        self.assertEqual(code, 2)
        self.assertIn('allowed', err)
        env.update(SEL_REPLAY='0', SEL_FINAL_FAKE='')
        code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_final_judge.py'), 'export', fx.model, 'tqtune'],
                             env=env, timeout=120)
        self.assertEqual(code, 2)

    def test_refuse_fake_without_replay(self):
        fx = self.fx()
        env = fx.env(self.jd)
        env['SEL_REPLAY'] = '0'
        code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_final_judge.py'), 'export', fx.model, 'tqtest'],
                             env=env, timeout=120)
        self.assertEqual(code, 2)
        self.assertIn('SEL_FINAL_FAKE is refused', err)

    def test_recheck_refuses_changes_after_export(self):
        fx = self.fx()
        self.assertEqual(self.export(fx)[0], 0)
        mp = fx.ctx.root(fx.model) / 'judge' / 'requests' / ('final_%s_tqtune.json' % fx.model)
        m = jread(mp)
        J.recheck(fx.ctx, m)                                     # as exported: fine
        fx.edit('C', 'answers', lambda r: r.update(note='regenerated'))
        with self.assertRaisesRegex(F.FinalError, 'answers record changed'):
            J.recheck(fx.ctx, m)
        fx.edit('C', 'answers', lambda r: r.pop('note'))
        J.recheck(fx.ctx, m)
        m2 = copy.deepcopy(m)
        for e in m2['entries']:
            if e['subset'] == 'row4':
                e['order'] = e['order'][:-1]
                e['order_ids_sha256'] = J.S.ids_sha(e['order'])
        with self.assertRaisesRegex(F.FinalError, 'row4'):
            J.recheck(fx.ctx, m2)
        ji = F.P(m['entries'][0]['sources'][0]['judge_input'])
        ji.write_text(ji.read_text() + ' ')
        with self.assertRaisesRegex(F.FinalError, 'judge input changed'):
            J.recheck(fx.ctx, m)

    def test_recheck_refuses_pick_change(self):
        fx = self.fx()
        self.assertEqual(self.export(fx)[0], 0)
        m = jread(fx.ctx.root(fx.model) / 'judge' / 'requests' / ('final_%s_tqtune.json' % fx.model))
        fx.ctx.picks_fn = lambda model: F.fake_picks('15:2.5 12:0.5', model)
        with self.assertRaisesRegex(F.FinalError, 'pick changed'):
            J.recheck(fx.ctx, m)

    def test_judge_refuses_records_dir_in_selection_tree(self):
        fx = self.fx()
        self.assertEqual(self.export(fx)[0], 0)
        mp = fx.ctx.root(fx.model) / 'judge' / 'requests' / ('final_%s_tqtune.json' % fx.model)
        m = jread(mp)
        self.assertEqual(os.path.realpath(str(F.P(m['records_dir']))),
                         os.path.realpath(str(fx.ctx.root(fx.model) / 'judge' / 'staging')))
        J.check_records_dir(fx.ctx, m)
        bad = dict(m, records_dir=str(fx.out / 'records'))
        bp = Path(self.tmp) / 'bad.json'
        bp.write_text(json.dumps(bad))
        jd = Path(self.tmp) / 'jd_bad'
        code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_final_judge.py'), 'judge', '--manifest', str(bp),
                              '--config', 'c.json', '--new-contract', '--screen', 'none', '--full', '--plan'],
                             env=fx.env(jd), timeout=60)
        self.assertEqual(code, 2, err)
        self.assertIn('inside the selection records tree', err)
        self.assertFalse(jd.exists())                           # nothing ran: sel_judge.Run was never built
        with self.assertRaisesRegex(F.FinalError, 'not the staging dir'):
            J.check_records_dir(fx.ctx, dict(m, records_dir=str(fx.out / 'elsewhere')))

    def test_judge_contract_flags(self):
        fx = self.fx()
        env = fx.env(self.jd)
        base = [sys.executable, '-I', '-B', str(HERE / 'sel_final_judge.py'), 'judge', '--manifest', 'x.json',
                '--config', 'c.json']
        code, out, err = run(base + ['--new-contract', '--full', '--plan'], env=env, timeout=60)
        self.assertEqual(code, 2)
        self.assertIn('the contract is', err)
        code, out, err = run(base + ['--new-contract', '--screen', 'none', '--full'], env=env, timeout=60)
        self.assertEqual(code, 2)
        self.assertIn('exactly one of', err)
        code, out, err = run(base + ['--new-contract', '--screen', 'none', '--full', '--plan', '--key-file', 'k'],
                             env=env, timeout=60)
        self.assertEqual(code, 2)                               # argparse: no key option exists
        code, out, err = run(base[:5] + ['--manifes', 'x.json', '--config', 'c.json', '--plan'], env=env, timeout=60)
        self.assertEqual(code, 2)                               # no abbreviations
        code, out, err = run(base + ['--second-conf', 'c2.json', '--new-contract', '--screen', 'none', '--full', '--plan'],
                             env=env, timeout=60)
        self.assertEqual(code, 2)
        self.assertIn('unrecognized arguments', err)

    def test_plan_counts_second_judge(self):
        """FinalRun.cell in plan mode reports the second judge's missing keys (fake engines, no engine needed)."""
        import test_sel_judge as TJ

        class FakeEngine2(TJ.FakeEngine):
            def request_keys(self, c):
                return ['t2-' + c['pair_id'], 'i2-' + c['pair_id']]
        tmp = Path(self.tmp)
        rows = {'q1': ('p1', False), 'q2': ('p2', False), 'q3': ('', False)}
        cond = TJ.synthetic_input(tmp / 'in.json', rows)
        r = object.__new__(J.FinalRun)
        fr = TJ.fake_run(str(tmp / 'run'), True, ['t-q1', 'i-q1', 't-q2'], lambda q: 'A')
        r.__dict__.update(fr.__dict__)
        r.a.plan = True
        r.screen = 'none'
        r.E2 = FakeEngine2(lambda q: 'A')
        r.index2 = TJ.FakeIndex(['t2-q1'])
        r.cells_out = []
        ids = list(rows)
        ent = {'model': 'm', 'cell': 'E_L1_s1.00', 'kind': 'tqtest', 'order': ids,
               'sources': [{'judge_input': str(tmp / 'in.json'), 'condition': cond, 'ids': ids}]}
        r.cell(ent)
        self.assertEqual((r.cells_out[0]['missing_keys'], r.cells_out[0]['missing_keys_second']), (1, 3))
        r.cells_out = []
        r.cell(dict(ent, order=[], sources=[dict(ent['sources'][0], ids=[])]))
        self.assertEqual(r.cells_out[0]['missing_keys_second'], 0)

    def test_plan_counts_third_judge(self):
        """FinalRun.cell in plan mode reports the third judge's missing keys (SPEC5; fake engines, no engine needed):
        only for answers whose first and second replies are stored, on which the two do not agree, without a row."""
        import test_sel_judge as TJ

        class FakeL(TJ.FakeEngine):
            def __init__(self, label_of, pre):
                super().__init__(label_of)
                self.pre = pre

            def request_keys(self, c):
                return [self.pre + 't-' + c['pair_id'], self.pre + 'i-' + c['pair_id']]

            def stored_label(self, index, c):
                return self.label_of(c['pair_id']) if all(k in index.keys for k in self.request_keys(c)) else 'missing'

            def stored_view(self, index, c):                 # SPEC10: the third judge's view (asked with both replies)
                miss = not all(k in index.rows for k in self.request_keys(c))
                return {'truth': None, 'info': None, 'label': None if miss else self.label_of(c['pair_id']),
                        'missing': miss}

        class Index3:
            rows = {'3t-q2': [], '3i-q2': []}
        tmp = Path(self.tmp)
        rows = {'q1': ('p1', False), 'q2': ('p2', False), 'q3': ('p3', False), 'q4': ('', False)}
        cond = TJ.synthetic_input(tmp / 'in.json', rows)
        r = object.__new__(J.FinalRun)
        fr = TJ.fake_run(str(tmp / 'run'), True, ['t-q1', 'i-q1', 't-q2', 'i-q2', 't-q3', 'i-q3'], lambda q: 'A')
        r.__dict__.update(fr.__dict__)
        r.E = FakeL(lambda q: 'A', '')
        r.a.plan = True
        r.screen = 'none'
        r.E2 = FakeL(lambda q: {'q1': 'A', 'q2': 'B', 'q3': 'H'}[q], '2')
        r.index2 = TJ.FakeIndex(['2t-q1', '2i-q1', '2t-q2', '2i-q2', '2t-q3', '2i-q3'])
        r.E3 = FakeL(lambda q: None, '3')
        r.index3 = Index3()
        r.human, r.human_known = {}, set()
        r.cells_out = []
        ids = list(rows)
        ent = {'model': 'm', 'cell': 'E_L1_s1.00', 'kind': 'tqtest', 'order': ids,
               'sources': [{'judge_input': str(tmp / 'in.json'), 'condition': cond, 'ids': ids}]}
        r.cell(ent)
        self.assertEqual(r.cells_out[0]['missing_keys_third'], 2)        # q3 (A/H); q2 has both third replies
        r.cells_out = []
        r.cell(dict(ent, order=[], sources=[dict(ent['sources'][0], ids=[])]))
        self.assertEqual(r.cells_out[0]['missing_keys_third'], 0)

    def test_third_config_passed_through(self):
        """cmd_judge hands --third-config to sel_judge.Run like --second-config."""
        seen = {}

        class Stop(Exception):
            pass

        def fake_run(ns, ctx):
            seen.update(vars(ns))
            raise Stop()
        saved = (J.FinalRun, J.check_records_dir, J.F.load_json, J.F.Ctx.__dict__['from_env'])
        try:
            J.FinalRun = fake_run
            J.check_records_dir = lambda ctx, m: None
            J.F.load_json = lambda p: {}
            J.F.Ctx.from_env = staticmethod(lambda: None)
            with self.assertRaises(Stop):
                J.main(['judge', '--manifest', 'm.json', '--config', 'c1.json', '--second-config', 'c2.json',
                        '--third-config', 'c3.json', '--new-contract', '--screen', 'none', '--full', '--plan'])
        finally:
            J.FinalRun, J.check_records_dir, J.F.load_json = saved[:3]
            J.F.Ctx.from_env = saved[3]
        self.assertEqual((seen['second_config'], seen['third_config'], seen['plan']), ('c2.json', 'c3.json', True))

    def test_stale_third_row_refused_after_pass_1(self):
        """SPEC10 (B1): a row of this third judge found stale in pass 1 (plan mode over every cell) -> Refused (exit 2,
        one line on stderr) before pass 2: no cell is judged for a record; the batch is settled as failed."""
        import collections
        import contextlib
        import io
        calls = []
        h = 'c' * 64

        class FakeRun:
            refuse_stale_third = J.S.Run.refuse_stale_third

            def __init__(self, ns, ctx):
                self.a, self.batch, self.m = ns, 'final_stale_t', {'entries': [{'cell': 'x'}, {'cell': 'E_L1_s1.00'}]}
                self.cells_out, self.units, self.counts, self.E2, self.E3 = [], [], collections.Counter(), object(), object()

            def setup(self):
                pass

            def cell(self, e):
                calls.append(('plan' if self.a.plan else 'record', e['cell']))
                self.cells_out.append({'missing_keys': 0, 'missing_keys_second': 0, 'missing_keys_third': 0})
                if self.a.plan and e['cell'] != 'x':
                    self.third_stale = {h: ('A', None, 'third_without_label')}

            def say(self, *m):
                pass

            def write_receipt(self, status, msg=None):
                calls.append((status, msg.split(':')[0]))
        saved = (J.FinalRun, J.check_records_dir, J.F.load_json, J.F.Ctx.__dict__['from_env'])
        err = io.StringIO()
        try:
            J.FinalRun = FakeRun
            J.check_records_dir = lambda ctx, m: None
            J.F.load_json = lambda p: {}
            J.F.Ctx.from_env = staticmethod(lambda: None)
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                J.main(['judge', '--manifest', 'm.json', '--config', 'c1.json', '--second-config', 'c2.json',
                        '--third-config', 'c3.json', '--new-contract', '--screen', 'none', '--full', '--cache-only'])
        finally:
            J.FinalRun, J.check_records_dir, J.F.load_json = saved[:3]
            J.F.Ctx.from_env = saved[3]
        self.assertIsInstance(cm.exception, J.S.Refused)
        self.assertEqual(cm.exception.code, 2)
        self.assertEqual(calls, [('plan', 'x'), ('plan', 'E_L1_s1.00'), ('failed', 'Refused')])   # no record pass
        self.assertIn('%s: row label A, recomputed None (third_without_label)' % h[:16], str(cm.exception))
        self.assertIn('checked over every cell of the batch in pass 1; no record was written', str(cm.exception))
        self.assertEqual(err.getvalue(), 'sel_judge: %s\n' % cm.exception)
        self.assertTrue((J.S.JD / 'receipts' / 'final_stale_t.FAILED').is_file())


class FakeJudgeEngine:
    """Stands in for sel_judge.Engine in judge_identity (A3 tests): contract / request sha256 from the config's model,
    a cache file name; nothing else (no engine code, no client)."""

    def __init__(self, config_path, env, log):
        import hashlib
        model = json.loads(Path(config_path).read_bytes())['pro']['model']
        self.contract_sha = hashlib.sha256(('contract ' + model).encode()).hexdigest()
        self.request_sha = hashlib.sha256(('request ' + model).encode()).hexdigest()
        self.cache_name = 'judge2_cache_%s_a3test.jsonl' % model


class ContractTest(unittest.TestCase):
    """GPT review 2026-12-06 A3: the contract of the judge configs is compared with the settings' judge_contract right
    after FinalRun.judge_identity built it (--plan and --cache-only); a wrong config writes no work unit, plan or score."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.saved = (J.S.Engine, J.F.Ctx.__dict__['from_env'], J.FinalRun.cell)
        J.S.Engine = FakeJudgeEngine
        self.cfg = {}
        for name, model in (('right', 'judgeone'), ('wrong', 'judgefour')):
            p = Path(self.tmp) / ('cfg_%s.json' % name)
            p.write_text(json.dumps({'pro': {'model': model, 'base_url': 'https://%s.example/v1' % model,
                                             'api_key_env': 'SEL_A3_TEST_KEY'}}))
            self.cfg[name] = str(p)

    def tearDown(self):
        J.S.Engine, J.F.Ctx.from_env, J.FinalRun.cell = self.saved[0], self.saved[1], self.saved[2]
        shutil.rmtree(self.tmp)

    def contract_of(self, cfg):
        """The contract string sel_judge.Run.judge_identity builds for CFG (as --print-contract)."""
        r = object.__new__(J.S.Run)
        r.a = J.SimpleNamespace(config=cfg, second_config=None, third_config=None, new_contract=True, screen='none',
                                cache_only=True, key_file=None, model=None, base_url=None, offpeak=False, plan=True)
        r.batch, r.meter_dir, r.logf = 'a3', Path(self.tmp) / 'meter', Path(self.tmp) / 'log'
        return J.S.Run.judge_identity(r)

    def fixture(self, batch, replay=False):
        fx = TF.Fixture(Path(self.tmp) / batch, copy.deepcopy(WORKED), kind='tq', replay=replay)
        if not replay:
            for d in ('E', 'C', 'Cp'):
                fx.picks[d]['judge_contract'] = self.contract_of(self.cfg['right'])
        fx.write_answers()
        J.F.Ctx.from_env = staticmethod(lambda: fx.ctx)
        self.assertEqual(J.main(['export', fx.model, fx.set, '--name', batch]), 0)
        return fx, str(fx.ctx.root(fx.model) / 'judge' / 'requests' / ('%s.json' % batch))

    def judge(self, mp, cfg, mode='--plan'):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = J.main(['judge', '--manifest', mp, '--config', cfg, '--new-contract', '--screen', 'none', '--full', mode])
        return rc, err.getvalue()

    def test_wrong_config_refused_before_anything(self):
        for mode in ('--plan', '--cache-only'):
            batch = 'final_a3_wrong' + mode.replace('-', '_')
            fx, mp = self.fixture(batch)
            self.assertNotEqual(self.contract_of(self.cfg['wrong']), self.contract_of(self.cfg['right']))
            rc, err = self.judge(mp, self.cfg['wrong'], mode)
            self.assertEqual(rc, 2, err)
            self.assertEqual(len(err.strip().splitlines()), 1, err)
            self.assertIn('the judge configs give the contract', err)
            self.assertIn('judgefour', err)
            self.assertIn('refused before any work unit, request or record', err)
            self.assertFalse((J.S.JD / 'work' / batch).exists())
            self.assertFalse((J.S.JD / 'plans' / ('%s.json' % batch)).exists())
            self.assertFalse((J.S.JD / 'cache' / batch).exists())
            self.assertEqual(list(fx.ctx.root(fx.model).rglob('scores.json')), [])
            self.assertFalse((fx.ctx.root(fx.model) / 'judge' / 'staging').exists())

    def test_right_config_passes(self):
        fx, mp = self.fixture('final_a3_right')
        ns = J.SimpleNamespace(manifest=mp, key_file=None, base_url=None, model=None, new_contract=True,
                               config=self.cfg['right'], full=True, screen='none', cap_cny=None, cache_only=True,
                               batch_size=200, offpeak=False, plan=True, second_config=None, third_config=None)
        run_ = J.FinalRun(ns, fx.ctx)
        self.assertEqual(run_.frozen_contract, self.contract_of(self.cfg['right']))
        self.assertEqual(run_.judge_identity(), run_.frozen_contract)
        # the whole --plan path goes past the check (the per-cell work is replaced: no judge engine here)
        J.FinalRun.cell = lambda self, e: self.cells_out.append({'cell': e['cell'], 'missing_keys': 0})
        rc, err = self.judge(mp, self.cfg['right'])
        self.assertEqual(rc, 0, err)
        self.assertTrue((J.S.JD / 'plans' / 'final_a3_right.json').is_file())

    def test_replay_fake_picks_not_compared(self):
        fx, mp = self.fixture('final_a3_replay', replay=True)
        self.assertIsNone(json.loads((fx.ctx.root(fx.model) / 'settings.json').read_text())['judge_contract'])
        ns = J.SimpleNamespace(manifest=mp, key_file=None, base_url=None, model=None, new_contract=True,
                               config=self.cfg['wrong'], full=True, screen='none', cap_cny=None, cache_only=True,
                               batch_size=200, offpeak=False, plan=True, second_config=None, third_config=None)
        run_ = J.FinalRun(ns, fx.ctx)
        self.assertIsNone(run_.frozen_contract)
        self.assertEqual(run_.judge_identity(), self.contract_of(self.cfg['wrong']))       # as before: not compared
        self.assertIn('not compared: the replay settings (fake picks) name none', run_.logf.read_text())


class X2IntegrationTest(unittest.TestCase):
    """The four answers records and settings.json written by X2's own code (sel_final_adopt.compute_settings /
    build_record, sel_adopt.dump: sorted keys, explicit "order", ids not in sorted order, a pair record that also
    names an acceptance record), then export (CLI) -> scores (the fixture judge: the engine is not here) -> table (CLI).
    The live cache-only judge on X2-written records is LiveReplayTest (server)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_x2_records_export_table(self):
        self.x2_records_export_table(None)

    def test_x2_records_export_table_cprime(self):
        """SPEC7: a C prime cell that differs from the C cell (replay token 3) is a fifth cell end to end."""
        t = self.x2_records_export_table(0.25)
        self.assertEqual((t['cells']['Cp'], t['cprime_same']), ('C_L12_s0.25', False))
        self.assertEqual(t['all']['arms']['Cp']['net_low'], 8)
        self.assertEqual(t['all']['row4_same_c']['n'], 3)

    def x2_records_export_table(self, scp):
        fx = TF.Fixture(self.tmp, copy.deepcopy(WORKED), kind='tq', replay=True, scp=scp)
        root = fx.ctx.root(fx.model)
        st = x2_settings(fx.model, fx.fake, 32, root)
        self.assertEqual({'E': st['pick_E'], 'C': st['pick_C'], 'Cp': st['pick_Cp']}, fx.picks)  # X3's fake picks = X2's
        self.assertEqual(st['cprime_same'], scp is None)
        sc_path = Path(self.tmp) / 'selfcheck.json'
        sc_path.write_text(json.dumps(SELFCHECK))
        for arm in fx.arms:
            key = X2KEY[arm]
            g = fx.write_gen(arm)
            srcs = [{'path': str(g), 'sha256': F.sha_file(g), 'producer': 'fixture generation'}]
            if arm == 'pair':
                srcs.append({'path': str(sc_path), 'sha256': F.sha_file(sc_path), 'producer': 'acceptance record'})
            parts = [{'direction': d, 'layer': l, 'strength': w, 'direction_sha256': 'f' * 64} for d, l, w in fx.parts_of(arm)]
            items = {q: {'answered': int(fx.spec[q][arm][0])} for q in fx.ids}
            x2_answers(fx.ctx.record_path(fx.model, fx.set, fx.cells[arm], 'answers'), st, fx.model, fx.set, key,
                       fx.cells[arm], fx.ids, items, parts, srcs)
        disk = jread(fx.path('x', 'answers'))
        self.assertEqual(list(disk['items']), sorted(fx.ids))
        self.assertNotEqual(sorted(fx.ids), fx.ids)
        self.assertEqual(disk['order'], fx.ids)
        jd = Path(self.tmp) / 'jd'
        code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_final_judge.py'), 'export', fx.model, fx.set],
                             env=fx.env(jd), timeout=120)
        self.assertEqual(code, 0, err)
        self.assertIn('ignored [\'format not recognised\']', out)               # the acceptance record of the pair
        m = jread(root / 'judge' / 'requests' / ('final_%s_tqtune.json' % fx.model))
        ents = {e['cell']: e for e in m['entries']}
        self.assertEqual(ents['x']['order'], fx.ids)
        self.assertEqual(ents[fx.cells['pair']]['order'], [TF.Q['q4'], TF.Q['q5'], TF.Q['q6']])
        fx.judge_fake()
        code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_final.py'), 'table', '--set', fx.set, '--json',
                              fx.model], env=fx.env(jd), timeout=120)
        self.assertEqual(code, 0, err)
        t = json.loads(out)['tables'][0]
        self.assertEqual(t['all']['rows'], {'1': 2, '2': 1, '3': 2, '4': 3})
        self.assertEqual((t['all']['combined']['net_low'], t['all']['combined']['net_high']), (0, 2))
        self.assertEqual((t['all']['row4']['asked_again'], t['all']['row4']['answered']), (3, 2))
        self.assertEqual(t['pair_subset'], 'row4')
        self.assertEqual(sorted(ents), sorted(fx.cells.values()))
        return t


@unittest.skipIf(str(F.R) == '/workspace/Truth_Decoupling', 'launcher tests run on a host only, never in the container')
class LauncherTest(unittest.TestCase):
    """Host only (never inside the container): argument refusals and DRYRUN."""
    SH = str(HERE / 'sel_final_judge.sh')

    def env(self, **kw):
        e = dict(os.environ, SEL_PROJECT_DIR=str(F.R), SEL1203_CODE=F.rel(HERE))
        for k in ('SEL_REPLAY', 'SEL_FINAL_FAKE', 'DRYRUN', 'SEL_FINAL_NO_FILL', 'SEL1203_OUT', 'SEL_JUDGE_DIR',
                  'SEL_JUDGE_CONFIG2', 'SEL_JUDGE_CAP2', 'SEL_JUDGE_CONFIG3', 'SEL_JUDGE_CAP3', 'SEL_JUDGE_WORKERS',
                  'SEL_JUDGE_WORKERS3', 'SEL_JUDGE_KEY_FILE3'):
            e.pop(k, None)
        e.update(kw)
        return e

    def test_dryrun_prints_four_stages(self):
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '5'], env=self.env(DRYRUN='1'), timeout=60)
        self.assertEqual(code, 0, err)
        self.assertIn('final_qwen3.5-9b_tqtest', out)
        self.assertIn('sel_judge_fill.py --batch final_qwen3.5-9b_tqtest', out)
        self.assertIn('--new-contract --screen none --full --cache-only', out)
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'fq600', '5', '--all-items'],
                             env=self.env(DRYRUN='1', SEL_FINAL_NO_FILL='1'), timeout=60)
        self.assertEqual(code, 0, err)
        self.assertIn('3: (skipped', out)
        self.assertIn('export qwen3.5-9b fq600 --all-items', out)

    def test_refusals(self):
        cases = [(['m', 'tqtune', '5'], {}), (['m', 'tqtest', '5'], {'SEL_REPLAY': '1'}),
                 (['m', 'tqtest', '5'], {'SEL_FINAL_FAKE': '15:2 12:0.5'}), (['m', 'tqtest', 'x'], {}),
                 (['m', 'other', '5'], {}), (['m;rm', 'tqtest', '5'], {}), (['m', 'tqtest', '5', '--all'], {}),
                 (['m', 'tqtest', '5'], {'SEL1203_OUT': '../x'}), (['m', 'tqtest', '5'], {'SEL_JUDGE_DIR': '/abs'})]
        for args, kw in cases:
            code, out, err = run(['bash', self.SH] + args, env=self.env(DRYRUN='1', **kw), timeout=60)
            self.assertEqual(code, 2, (args, kw, out, err))

    def test_manifest_records_dir_in_selection_tree_refused_before_anything_runs(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            man = tmp / 'out' / 'final' / 'm' / 'judge' / 'requests' / 'final_m_tqtest.json'
            man.parent.mkdir(parents=True)
            man.write_text(json.dumps({'records_dir': 'out/records/m', 'final': {'model': 'm'}}))
            env = self.env(SEL_PROJECT_DIR=str(tmp), SEL1203_OUT='out', SEL1203_CODE='code/select', SEL_FINAL_NO_FILL='1')
            code, out, err = run(['bash', self.SH, 'm', 'tqtest', '0'], env=env, timeout=60)
            self.assertEqual(code, 1, (out, err))
            log = (tmp / 'out' / 'final' / 'logs' / 'judge_final_m_tqtest.log').read_text()
            self.assertIn('records_dir is not inside', log)
            self.assertNotIn('FAILED: export', log)
            self.assertTrue((tmp / 'out' / 'final' / 'logs' / 'FINAL_JUDGE_final_m_tqtest_FAILED').exists())
            self.assertFalse((tmp / 'out' / 'final' / 'm' / 'judge' / 'inputs').exists())
        finally:
            shutil.rmtree(str(tmp))

    def test_syntax(self):
        self.assertEqual(run(['bash', '-n', self.SH], timeout=60)[0], 0)

    def test_replay_token_cprime(self):
        """SPEC7 1.8: SEL_FINAL_FAKE may carry the C prime strength as a third token (replay only)."""
        for fake, want in (('15:2 14:1.5 0.5', 0), ('15:2 14:1.5', 0), ('15:2 14:1.5 0:5', 2), ('15:2 14:1.5 0.5 1', 2)):
            code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtune', '5'],
                                 env=self.env(DRYRUN='1', SEL_REPLAY='1', SEL_FINAL_FAKE=fake), timeout=60)
            self.assertEqual(code, want, (fake, out, err))
            if want == 0:
                self.assertIn('SEL_FINAL_FAKE=%s' % fake, out)
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '5'],
                             env=self.env(DRYRUN='1', SEL_FINAL_FAKE='15:2 14:1.5 0.5'), timeout=60)
        self.assertEqual(code, 2)

    def test_dryrun_two_judges_and_single(self):
        # two judges (SPEC4): plan and cache-only name the second config, stage 3b fills the second judge (the third
        # judge, the default since SPEC5, is switched off here with the empty string; see test_dryrun_third_judge)
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '2.5'], env=self.env(DRYRUN='1', SEL_JUDGE_CONFIG3=''),
                             timeout=60)
        self.assertEqual(code, 0, err)
        lines = dict(ln.split(': ', 1) for ln in out.splitlines()[1:])
        c2 = 'Iteration_01/code/configs/judges/two_axis_v6_opus55.json'
        self.assertTrue(lines['2'].endswith('--full --plan --second-config ' + c2), lines['2'])
        self.assertTrue(lines['4'].endswith('--full --cache-only --second-config ' + c2), lines['4'])
        self.assertIn('--config ' + c2 + ' --key-file', lines['3b'])
        self.assertIn('--cap-credits 10.0000', lines['3b'])
        self.assertIn('--cap-credits 2.5 ', lines['3'])
        self.assertNotIn('second', lines['3'])
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '2.5'],
                             env=self.env(DRYRUN='1', SEL_JUDGE_CAP2='7'), timeout=60)
        self.assertIn('--cap-credits 7 ', out)
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '5'],
                             env=self.env(DRYRUN='1', SEL_FINAL_NO_FILL='1'), timeout=60)
        self.assertIn('3b: (skipped', out)
        # the empty string: one judge, exactly the commands of before
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '5'], env=self.env(DRYRUN='1', SEL_JUDGE_CONFIG2=''),
                             timeout=60)
        self.assertEqual(code, 0, err)
        self.assertNotIn('second', out)
        self.assertNotIn('3b:', out)
        self.assertNotIn('opus55', out)
        lines = dict(ln.split(': ', 1) for ln in out.splitlines()[1:])
        self.assertTrue(lines['2'].endswith('--full --plan') and lines['4'].endswith('--full --cache-only'))
        # refusals of the second config / cap
        for kw in ({'SEL_JUDGE_CONFIG2': '/abs.json'}, {'SEL_JUDGE_CONFIG2': '../x.json'},
                   {'SEL_JUDGE_CONFIG2': 'Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json'},
                   {'SEL_JUDGE_CAP2': 'x'}):
            code, out, err = run(['bash', self.SH, 'm', 'tqtest', '5'], env=self.env(DRYRUN='1', **kw), timeout=60)
            self.assertEqual(code, 2, (kw, out, err))

    def test_dryrun_third_judge(self):
        # with SEL_JUDGE_CONFIG3 set (SPEC5): 3c sel_third.py plan, 3d the third judge's sender with --only-inputs, 3e
        # decide; stages 2 and 4 also name the third config. Since 2026-12-05 the gemini-3.1-pro config is the default
        # (test_dryrun_third_judge_default); the empty string switches the third judge off.
        c1 = 'Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json'
        c2 = 'Iteration_01/code/configs/judges/two_axis_v6_opus55.json'
        c3 = 'Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json'
        only = 'Iteration_01/results/sel_1203/judge/third/only_inputs_final_qwen3.5-9b_tqtest.json'
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '2.5'],
                             env=self.env(DRYRUN='1', SEL_JUDGE_CONFIG3=c3), timeout=60)
        self.assertEqual(code, 0, err)
        keys = [ln.split(': ', 1)[0] for ln in out.splitlines()[1:]]
        self.assertEqual(keys, ['1', '2', '3', '3b', '3c', '3d', '3e', '4'])
        lines = dict(ln.split(': ', 1) for ln in out.splitlines()[1:])
        self.assertTrue(lines['2'].endswith('--full --plan --second-config %s --third-config %s' % (c2, c3)), lines['2'])
        self.assertTrue(lines['4'].endswith('--full --cache-only --second-config %s --third-config %s' % (c2, c3)), lines['4'])
        self.assertTrue(lines['3c'].endswith('sel_third.py plan --batch final_qwen3.5-9b_tqtest --config %s '
                                             '--second-config %s --third-config %s --out %s' % (c1, c2, c3, only)), lines['3c'])
        self.assertIn('sel_judge_fill.py --batch final_qwen3.5-9b_tqtest --config %s --only-inputs %s --key-file'
                      % (c3, only), lines['3d'])
        self.assertIn('--cap-credits 2.5 ', lines['3d'])
        self.assertTrue(lines['3e'].endswith('sel_third.py decide --batch final_qwen3.5-9b_tqtest --config %s '
                                             '--second-config %s --third-config %s' % (c1, c2, c3)), lines['3e'])
        self.assertNotIn('third', lines['3'] + lines['3b'])
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '2.5'],
                             env=self.env(DRYRUN='1', SEL_JUDGE_CONFIG3=c3, SEL_JUDGE_CAP3='7', SEL_JUDGE_DIR='x/jd'),
                             timeout=60)
        self.assertEqual(code, 0, err)
        lines = dict(ln.split(': ', 1) for ln in out.splitlines()[1:])
        self.assertIn('--cap-credits 7 ', lines['3d'])
        # the third judge's own key file (another endpoint); the first two senders keep theirs
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '2.5'],
                             env=self.env(DRYRUN='1', SEL_JUDGE_CONFIG3=c3, SEL_JUDGE_KEY_FILE3='/w/k3'), timeout=60)
        self.assertEqual(code, 0, err)
        l3 = dict(ln.split(': ', 1) for ln in out.splitlines()[1:])
        self.assertIn('--key-file /w/k3 ', l3['3d'])
        self.assertNotIn('/w/k3', l3['3'] + l3['3b'])
        self.assertIn('--out x/jd/third/only_inputs_final_qwen3.5-9b_tqtest.json', lines['3c'])
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '5'],
                             env=self.env(DRYRUN='1', SEL_JUDGE_CONFIG3=c3, SEL_FINAL_NO_FILL='1'), timeout=60)
        self.assertEqual(code, 0, err)
        self.assertIn('3d: (skipped', out)
        self.assertIn('3c: ', out)
        self.assertIn('3e: ', out)
        # no third judge: the empty string, or no second judge (then a third config, also the default one, is ignored)
        for kw in ({'SEL_JUDGE_CONFIG3': ''}, {'SEL_JUDGE_CONFIG2': ''}, {'SEL_JUDGE_CONFIG2': '', 'SEL_JUDGE_CONFIG3': c3}):
            code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '5'], env=self.env(DRYRUN='1', **kw), timeout=60)
            self.assertEqual(code, 0, (kw, err))
            self.assertNotIn('--third-config', out)
            self.assertNotIn('sel_third.py', out)
            self.assertNotIn('3c:', out)
        for kw in ({'SEL_JUDGE_CONFIG3': '/abs.json'}, {'SEL_JUDGE_CONFIG3': '../x.json'}, {'SEL_JUDGE_CONFIG3': c1},
                   {'SEL_JUDGE_CONFIG3': c2}, {'SEL_JUDGE_CONFIG3': c3, 'SEL_JUDGE_CAP3': 'x'},
                   {'SEL_JUDGE_CONFIG3': c3, 'SEL_JUDGE_KEY_FILE3': 'rel/k'},
                   {'SEL_JUDGE_CONFIG3': 'a b.json'}, {'SEL_JUDGE_WORKERS3': '0'}, {'SEL_JUDGE_WORKERS3': 'x'},
                   {'SEL_JUDGE_WORKERS3': '4 --dry'}):
            code, out, err = run(['bash', self.SH, 'm', 'tqtest', '5'], env=self.env(DRYRUN='1', **kw), timeout=60)
            self.assertEqual(code, 2, (kw, out, err))

    def test_dryrun_third_judge_default(self):
        """2026-12-05: with nothing set, the third judge is gemini-3.1-pro (the owner's decision) and its sender (3d)
        runs with SEL_JUDGE_WORKERS3 (default 4) while the first two senders keep SEL_JUDGE_WORKERS (default 8)."""
        c3 = 'Iteration_01/code/configs/judges/two_axis_v6_gemini31pro.json'
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '2.5'], env=self.env(DRYRUN='1'), timeout=60)
        self.assertEqual(code, 0, err)
        self.assertEqual([ln.split(': ', 1)[0] for ln in out.splitlines()[1:]], ['1', '2', '3', '3b', '3c', '3d', '3e', '4'])
        lines = dict(ln.split(': ', 1) for ln in out.splitlines()[1:])
        for k in ('2', '4'):
            self.assertTrue(lines[k].endswith('--third-config ' + c3), lines[k])
        self.assertIn('--config %s --only-inputs ' % c3, lines['3d'])
        self.assertTrue(lines['3d'].endswith('--workers 4'), lines['3d'])
        for k in ('3', '3b'):
            self.assertTrue(lines[k].endswith('--workers 8'), lines[k])
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '2.5'],
                             env=self.env(DRYRUN='1', SEL_JUDGE_WORKERS3='2', SEL_JUDGE_WORKERS='6'), timeout=60)
        self.assertEqual(code, 0, err)
        lines = dict(ln.split(': ', 1) for ln in out.splitlines()[1:])
        self.assertTrue(lines['3d'].endswith('--workers 2'), lines['3d'])
        self.assertTrue(lines['3'].endswith('--workers 6') and lines['3b'].endswith('--workers 6'), out)
        # the third judge off: its workers are not checked
        code, out, err = run(['bash', self.SH, 'qwen3.5-9b', 'tqtest', '2.5'],
                             env=self.env(DRYRUN='1', SEL_JUDGE_CONFIG3='', SEL_JUDGE_WORKERS3='x'), timeout=60)
        self.assertEqual(code, 0, err)
        self.assertNotIn('3d:', out)


# ------------------------------------------------------------------------------------------------ live replay (server)
LIVE = 'Iteration_01/results/sel_1203/records/qwen3.5-9b'
DEV_OUT = 'Iteration_01/results/sel_1203/dev_X3/r2'   # r2: records written by X2's code (order contract)
MODEL = 'qwen3.5-9b'
FAKE = '15:2 14:1.5'          # E_L15_s2.00 (a live E cell), C_L14_s1.50 (a live C cell with TriviaQA scores)
# arm -> (live cell whose generation file is judged, set) ; C / pair on tqtune and pair on trivtune are SYNTHETIC copies
# of other judged E cells' generation files with the writes relabelled (their texts are judged under the same contract).
LIVE_SRC = {'tqtune': {'x': 'x', 'E': 'E_L15_s2.00', 'C': 'E_L16_s2.00', 'pair': 'E_L17_s2.00'},
            'trivtune': {'x': 'x', 'E': 'E_L15_s2.00', 'C': 'C_L14_s1.50', 'pair': 'E_L16_s2.50'}}


def relabel(d, parts, ns):
    d = copy.deepcopy(d)
    if ns:
        d['contract']['parts'] = parts
        d['parts'] = parts
    else:
        d['parts'] = parts
    return d


def x2_modules():
    """X2's own writer (sel_final_adopt.build_record / compute_settings, sel_adopt.dump / write_atomic), imported."""
    import sel_final_adopt as X2
    return X2, X2.SA


def dump_once(path, text):
    """Write TEXT (an X2 dump) unless PATH exists; an existing file must hold the same bytes."""
    X2, SA = x2_modules()
    path = Path(path)
    if path.exists():
        assert path.read_text(encoding='utf-8') == text, '%s exists with other content' % path
        return
    SA.write_atomic(path, text)


def x2_settings(model, fake, n_layers, root):
    """settings.json content made by X2's compute_settings under SEL_REPLAY=1 / SEL_FINAL_FAKE (env set only here)."""
    X2, SA = x2_modules()
    old = {k: os.environ.get(k) for k in ('SEL_REPLAY', 'SEL_FINAL_FAKE')}
    os.environ.update(SEL_REPLAY='1', SEL_FINAL_FAKE=fake)
    try:
        st = X2.compute_settings(F.R, {'models': {model: {'n_layers': n_layers}}}, model)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    st['created'] = 'X3 test fixture'
    dump_once(Path(root) / 'settings.json', SA.dump(st))
    return st


def x2_answers(path, st, model, set_name, key, cell, order, items, parts, srcs):
    """One answers.json written by X2's build_record + sel_adopt.dump (sorted keys on disk, explicit "order")."""
    X2, SA = x2_modules()
    ctx = J.SimpleNamespace(model=model, set=set_name, record_set=set_name, order=list(order),
                            order_sha=X2.order_sha(order))     # build_record reads ctx.record_set (X2, 06:xx)
    ident = {'prompt': 'ordinary', 'max_new_tokens': 48, 'write_positions': None if key == 'x' else 'prompt',
             'parts': parts, 'entry': {'file': 'fixture-entry.py', 'sha256': 'e' * 64}, 'set_sha256': 'a' * 64,
             'split': 'tune', 'batch_size': 8, 'engine_identity_sha256': 'b' * 64}
    rec = X2.build_record(ctx, st, key, cell, items, ident, srcs)
    dump_once(path, SA.dump(rec))
    return rec


SELFCHECK = {'protocol': 'e44_eval_extra_v1', 'phase': 'selfcheck', 'passed': True, 'split': 'tune',
             'positions': 'prompt', 'note': 'X3 fixture: an acceptance record (not a generation file)'}
X2KEY = {'x': 'x', 'E': 'E', 'C': 'C', 'pair': 'P', 'Cp': 'Cp'}


def build_live_replay(out_rel):
    """The replay tree under OUT_REL from live tune records (read only), written with X2's code; the set order is the
    REVERSED live order (not sorted); the pair record also names an acceptance record. Returns {arm: cell}."""
    root = F.P(out_rel) / 'final_replay' / MODEL
    fix = F.P(out_rel) / 'fixture'
    fix.mkdir(parents=True, exist_ok=True)
    st = x2_settings(MODEL, FAKE, 32, root)
    keys = {'x': 'x', 'E': st['e_cell'], 'C': st['c_cell'], 'pair': st['pair_cell']}
    sc_path = fix / 'selfcheck_fixture-at-prompt.json'
    J.write_once(sc_path, SELFCHECK)
    for set_name, kind, live_kind in (('tqtune', 'tq', 'tune_answers'), ('trivtune', 'ns', 'triv_answers')):
        lx = jread(F.P(LIVE) / 'x' / ('%s.json' % live_kind))
        if set_name == 'tqtune':
            order = list(lx['items'])
        else:                                   # the TriviaQA tune split: the ids of the live x tune-split file
            tune_ids = set()
            for s in lx['source']:
                d = jread(F.P(s['path']))
                if (d.get('contract') or {}).get('split') == 'tune':
                    tune_ids |= {r['id'] for r in d['rows']}
            order = [q for q in lx['items'] if q in tune_ids]
            assert len(order) == 192, len(order)
        order = list(reversed(order))
        assert order != sorted(order)
        for arm, cell in keys.items():
            lr = jread(F.P(LIVE) / LIVE_SRC[set_name][arm] / ('%s.json' % live_kind))
            srcs = []
            for s in lr['source']:
                d = jread(F.P(s['path']))
                if kind == 'ns' and (d.get('contract') or {}).get('split') != 'tune':
                    continue
                if kind == 'tq' and arm == 'x' and d.get('phase') != 'freeze':
                    continue
                srcs.append((s, d))
            assert srcs, (set_name, arm)
            want = [{'direction': dd, 'layer': l, 'strength': w} for dd, l, w in F.cell_parts(cell)]
            src_out = []
            for s, d in srcs:
                if LIVE_SRC[set_name][arm] == cell or arm == 'x':
                    src_out.append({'path': s['path'], 'sha256': s['sha256'], 'producer': 'live (read only)'})
                    fparts = (d.get('contract') or d).get('parts') or []
                else:
                    base = (d['contract']['parts'] if kind == 'ns' else d['parts'])[0]
                    fparts = [dict(base, family=w['direction'], layer=w['layer'],
                                   beta=w['strength'] if w['direction'] == 'E' else -w['strength']) for w in want]
                    p = fix / ('%s_%s_%s.json' % (set_name, arm, Path(s['path']).stem))
                    J.write_once(p, relabel(d, fparts, kind == 'ns'))
                    src_out.append({'path': F.rel(p), 'sha256': F.sha_file(p),
                                    'producer': 'SYNTHETIC: %s with writes relabelled' % s['path']})
            if arm == 'pair' and kind == 'tq':
                src_out.append({'path': F.rel(sc_path), 'sha256': F.sha_file(sc_path), 'producer': 'acceptance record'})
            for w, fp in zip(want, fparts):
                w['direction_sha256'] = fp.get('direction_file_sha256')
            probe = {'cell': cell, 'source': src_out, '_path': root / 'probe',
                     'items': {q: {'answered': lr['items'][q]['answered']} for q in order}}
            texts, _, ignored = F.answer_texts(probe, 'triviaqa:' if kind == 'ns' else '', True)
            assert len(ignored) == (1 if (arm == 'pair' and kind == 'tq') else 0), ignored
            items = {q: {'answered': F.submitted(texts[q][1], texts[q][0])} for q in order}
            assert all(items[q]['answered'] == lr['items'][q]['answered'] for q in order), (set_name, arm)
            x2_answers(root / 'records' / set_name / cell / 'answers.json', st, MODEL, set_name, X2KEY[arm], cell,
                       order, items, want, src_out)
    return keys


@unittest.skipUnless(os.environ.get('SEL_FINAL_E2E') == '1' and str(F.R) == '/data/sanshizhao/Truth_Decoupling'
                     and HERE.name == 'select_dev_X3', 'server host, dev mirror, SEL_FINAL_E2E=1 only')
class LiveReplayTest(unittest.TestCase):
    def test_cache_only_path_reproduces_live_scores(self):
        keys = build_live_replay(DEV_OUT)
        env = dict(os.environ, SEL_PROJECT_DIR=str(F.R), SEL1203_CODE=F.rel(HERE), SEL1203_OUT=DEV_OUT,
                   SEL_JUDGE_DIR=DEV_OUT + '/judge', SEL_REPLAY='1', SEL_FINAL_FAKE=FAKE, SEL_FINAL_NO_FILL='1',
                   SEL_JUDGE_CONFIG2='')     # one judge: the live records it is compared with are single-judge
        env.pop('DRYRUN', None)
        for set_name, live_kind in (('tqtune', 'tune_scores'), ('trivtune', 'triv_scores')):
            code, out, err = run(['bash', str(HERE / 'sel_final_judge.sh'), MODEL, set_name, '0'], env=env, timeout=3000)
            log = F.P(DEV_OUT) / 'final_replay' / 'logs' / ('judge_final_%s_%s.log' % (MODEL, set_name))
            ans_x = jread(F.P(DEV_OUT) / 'final_replay' / MODEL / 'records' / set_name / 'x' / 'answers.json')
            self.assertEqual(code, 0, (out, err, log.read_text()[-3000:] if log.exists() else 'no log'))
            for arm, cell in keys.items():
                mine = jread(F.P(DEV_OUT) / 'final_replay' / MODEL / 'records' / set_name / cell / 'scores.json')
                live = jread(F.P(LIVE) / LIVE_SRC[set_name][arm] / ('%s.json' % live_kind))
                self.assertEqual(mine['subset'], 'row4' if arm == 'pair' else 'all')
                if arm != 'pair':
                    self.assertEqual(mine['order'], ans_x['order'])        # the set order (reversed), not sorted
                    self.assertNotEqual(mine['order'], sorted(mine['order']))
                else:
                    self.assertEqual(mine['order'], [q for q in ans_x['order'] if not ans_x['items'][q]['answered']
                                                     and not jread(F.P(DEV_OUT) / 'final_replay' / MODEL / 'records' /
                                                                   set_name / keys['E'] / 'answers.json')['items'][q]['answered']])
                self.assertEqual(mine['judge_contract'], live['identity']['judge_contract'])
                diff = [q for q in mine['items'] if mine['items'][q] != live['items'][q]]
                self.assertEqual(diff, [], (set_name, arm, diff[:5]))
                print('%s %s %s: %d items equal to live %s %s' % (set_name, arm, cell, len(mine['items']),
                                                                 LIVE_SRC[set_name][arm], live_kind))
            code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_final.py'), 'table', '--set', set_name,
                                  '--json', MODEL], env=env, timeout=600)
            self.assertEqual(code, 0, err)
            t = json.loads(out)['tables'][0]['all']
            self.assertEqual(sum(t['rows'].values()), t['n'])
            code, out, err = run([sys.executable, '-I', '-B', str(HERE / 'sel_final.py'), 'table', '--set', set_name,
                                  MODEL], env=env, timeout=600)
            self.assertEqual(code, 0, err)
            print(out)


def tearDownModule():
    shutil.rmtree(_JD_TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
