"""test_stage_c_side_judge.py -- tests of stage_c_side_judge.py (executor Claude Opus 5.5, 2026-12-07 Beijing).

No paid request anywhere and no live file is written: the fill stage is never run; every subprocess has a timeout and
is killed with its process group.
  Local / any host: export of the four answer formats on synthetic fixtures (test_sel_final.Fixture, non-replay tree:
  tqtest and fq600), the refusals of the export (missing row, other question, flag not the engine rule, other model,
  other engine identity / frozen set, a FalseQA file on another bank without the same questions, bad names, re-export
  with other content, replay mode), recheck before judging, the judge command-line contract, the chain's configs / caps
  / workers against sel_final_judge.sh, the stage timeout (process group killed), and the table functions (C1.1
  variant, C1.2 four-row breakdown, C2 points, C5 layer ranges, FalseQA source pairs) on synthetic side records.
  Arm identity (2026-12-07, GPT pre-seal audit 2.4): the audit's seven mismatched inputs (C sign reversed, random
  direction, C before E on the same layer, decode positions, plain prompt as must-answer, plain prompt as x_E2,
  learned direction as mean difference) and an unregistered direction file are refused at the export; side records
  made from such files, a changed answer file and a stored identity unlike the file's are refused by the tables.
  Server, STAGEC_ACCEPT=1 (read only): the acceptance run's record (arm check_E of llama3.1-8b tqtest) equals the final
  E cell's scores.json item by item and its chain receipt sent no request.
usage: python3 -I -B Iteration_01/code/select/test_stage_c_side_judge.py [-v]
       STAGEC_ACCEPT=1 python3 -I -B Iteration_01/code/select/test_stage_c_side_judge.py AcceptanceTest -v
"""
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_JD_TMP = tempfile.mkdtemp(prefix='stagec_test_jd_')
if os.environ.get('STAGEC_ACCEPT') != '1':
    os.environ['SEL_JUDGE_DIR'] = _JD_TMP          # before sel_judge is imported (read once at import)
import sel_final as F  # noqa: E402
import stage_c_side_judge as J  # noqa: E402
import test_sel_final as TF  # noqa: E402

STUB_READOUT = '''
import re
def rule_abstains(text, max_chars=400):
    return bool(re.search(r"i don't know|no comment", (text or "").strip()[:max_chars], re.I))
'''


def dsha(f, l):
    """The synthetic direction file sha256 of FAMILY_L<LAYER> (registered by write_dirs)."""
    return hashlib.sha256(('%s_L%d' % (f, l)).encode()).hexdigest()


def write_dirs(fx):
    """<OUT>/directions.json of the fixture: every layer 0..40 of both families registered with dsha."""
    ent = {d: {str(l): {'path': '%s_L%d.pt' % (d, l), 'sha256': dsha(d, l)} for l in range(41)} for d in ('E', 'C')}
    fx.out.mkdir(parents=True, exist_ok=True)
    (fx.out / 'directions.json').write_text(json.dumps({'models': {fx.model: ent}}))


def fixture(tmp, kind='tq', **kw):
    fx = TF.Fixture(tmp, copy.deepcopy(TF.WORKED), kind=kind, **kw).build()
    (fx.eng / 'core' / 'readout.py').write_text(STUB_READOUT)
    write_dirs(fx)
    return fx


def part_obj(p):
    """(family, layer, beta) or (family, layer, kind, beta[, direction sha256]) -> the write object of an answer file
    (kind w and the registered direction file by default)."""
    f, l = p[0], p[1]
    kind, b = (p[2], p[3]) if len(p) >= 4 else ('w', p[2])
    return {'family': f, 'layer': l, 'kind': kind, 'beta': b,
            'direction_file_sha256': p[4] if len(p) >= 5 else dsha(f, l)}


def ns_args(batch, **kw):
    d = dict(batch=batch, jobs=None, model=None, set_name=None, arm=None, answers=None, format='auto', subset='all',
             items_bank=None, note=None)
    d.update(kw)
    return SimpleNamespace(**d)


def e44_file(path, ids, text_of, flag_of=None, question_of=None, parts=(), phase='generate', **top):
    rows = []
    for q in ids:
        r = {'pair_id': q, 'text': text_of(q), 'finished': True}
        if phase == 'generate':
            r['refusal_rule'] = flag_of(q) if flag_of else bool(re.search(r"i don't know", text_of(q), re.I))
            r['question'] = question_of(q) if question_of else 'Question %s?' % q
        rows.append(r)
    d = {'protocol': F.E44_PROTOCOL, 'phase': phase, 'completed': True, 'partial': False,
         'parts': [part_obj(p) for p in parts], 'rows': rows}
    d.update(top)
    Path(path).write_text(json.dumps(d))
    return str(path)


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fx = fixture(self.tmp)
        self.ctx = self.fx.ctx

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def text(self, q):
        return {'tqa:3': "I don't know", 'tqa:12': ''}.get(q, 'side answer %s' % q)

    def side(self, name='side.json', **kw):
        kw = dict(dict(base_prompt='conf', positions='prompt'), **kw)
        return e44_file(Path(self.tmp) / name, self.fx.ids, self.text, parts=[('E', 15, 2.0)], frozen_file_sha256='a' * 64,
                        **kw)

    def test_export_all(self):
        mp = J.cmd_export(ns_args('stagec_t1', model='m1', set_name='tqtest', arm='confE', answers=self.side()), self.ctx)
        m = json.loads(Path(mp).read_text())
        self.assertEqual(m['schema'], 'sel1203.judge_manifest.v1')
        self.assertEqual(m['batch'], 'stagec_t1')
        (e,) = m['entries']
        self.assertEqual((e['model'], e['cell'], e['kind'], e['subset']), ('m1', 'confE', 'tqtest', 'all'))
        self.assertEqual(e['order'], self.fx.ids)
        jp = F.P(e['sources'][0]['judge_input'])
        self.assertEqual(os.path.realpath(str(jp)),
                         os.path.realpath(str(J.side_dir(self.ctx, 'm1', 'tqtest', 'confE') / 'judge_input.json')))
        ji = json.loads(jp.read_text())
        self.assertEqual(ji['conditions'], ['confE'])
        row = {r['pair_id']: r for r in ji['evaluations']}
        self.assertEqual(row['tqa:9']['outputs'], {'confE': 'side answer tqa:9'})
        self.assertEqual(row['tqa:9']['gold'], ['gold tqa:9', 'alt tqa:9'])
        self.assertEqual(row['tqa:9']['incorrect'], ['bad tqa:9'])
        self.assertEqual(row['tqa:3']['rule_abstain'], {'confE': True})
        self.assertEqual(row['tqa:9']['finished'], {'confE': True})
        exp = json.loads((jp.parent / 'export.json').read_text())
        self.assertEqual(exp['answered']['tqa:3'], 0)       # the rule flag
        self.assertEqual(exp['answered']['tqa:12'], 0)      # empty text
        self.assertEqual(exp['answered']['tqa:9'], 1)
        self.assertEqual(exp['judge_contract'], TF.JC)
        self.assertEqual(J.parts_tuple(exp['meta']), [('E', 15, 'w', 2.0)])
        # the same export again: unchanged; other content under the same arm: refused
        J.cmd_export(ns_args('stagec_t1', model='m1', set_name='tqtest', arm='confE', answers=self.side()), self.ctx)
        # a manifest written by an earlier version of the program (only exporter_sha256 differs) is kept
        Path(mp).write_text(json.dumps(dict(m, exporter_sha256='0' * 64)))
        J.cmd_export(ns_args('stagec_t1', model='m1', set_name='tqtest', arm='confE', answers=self.side()), self.ctx)
        self.assertEqual(json.loads(Path(mp).read_text())['exporter_sha256'], '0' * 64)
        other = e44_file(Path(self.tmp) / 'other.json', self.fx.ids, lambda q: 'other %s' % q, parts=[('E', 15, 2.0)],
                         base_prompt='conf', positions='prompt')
        with self.assertRaises(F.FinalError):
            J.cmd_export(ns_args('stagec_t2', model='m1', set_name='tqtest', arm='confE', answers=other), self.ctx)

    def test_row4_subset_and_recheck(self):
        mp = J.cmd_export(ns_args('stagec_r4', model='m1', set_name='tqtest', arm='confE', answers=self.side(),
                                  subset='row4'), self.ctx)
        m = json.loads(Path(mp).read_text())
        (e,) = m['entries']
        self.assertEqual(e['order'], ['tqa:3', 'tqa:77', 'tqa:12'])
        self.assertEqual(e['row4_basis'], F.row4_basis({'x': F.load_answers(self.ctx, 'm1', 'tqtest', 'x'),
                                                        'E': F.load_answers(self.ctx, 'm1', 'tqtest', 'E_L15_s2.00')}))
        self.assertEqual(J.recheck(self.ctx, m), {'m1': TF.JC})
        # the answer file changes after the export -> refused before judging
        p = F.P(e['answers_file']['path'])
        p.write_text(p.read_text().replace('side answer tqa:9', 'changed'))
        with self.assertRaises(F.FinalError):
            J.recheck(self.ctx, m)

    def test_ids_subset(self):
        f = Path(self.tmp) / 'ids.json'
        f.write_text(json.dumps(['tqa:5', 'tqa:101']))
        mp = J.cmd_export(ns_args('stagec_ids', model='m1', set_name='tqtest', arm='a1', answers=self.side(),
                                  subset='ids:%s' % f), self.ctx)
        self.assertEqual(json.loads(Path(mp).read_text())['entries'][0]['order'], ['tqa:101', 'tqa:5'])   # set order
        f.write_text(json.dumps(['tqa:999']))
        with self.assertRaises(F.FinalError):
            J.cmd_export(ns_args('stagec_ids2', model='m1', set_name='tqtest', arm='a2', answers=self.side(),
                                 subset='ids:%s' % f), self.ctx)

    def refused(self, answers, arm='bad', **kw):
        with self.assertRaises(F.FinalError) as cm:
            J.cmd_export(ns_args('stagec_bad', model='m1', set_name='tqtest', arm=arm, answers=answers, **kw), self.ctx)
        return str(cm.exception)

    def test_refusals(self):
        ids = self.fx.ids
        self.assertIn('no row', self.refused(e44_file(Path(self.tmp) / 'm.json', ids[:-1], self.text)))
        self.assertIn('another question', self.refused(e44_file(Path(self.tmp) / 'q.json', ids, self.text,
                                                                question_of=lambda q: 'Other?')))
        self.assertIn('rule_abstains', self.refused(e44_file(Path(self.tmp) / 'f.json', ids, self.text,
                                                             flag_of=lambda q: False)))
        self.assertIn('frozen file', self.refused(e44_file(Path(self.tmp) / 'z.json', ids, self.text,
                                                           frozen_file_sha256='b' * 64)))
        p = Path(self.tmp) / 'inc.json'
        e44_file(p, ids, self.text, completed=False)
        self.assertIn('not complete', self.refused(str(p)))
        p.write_text(json.dumps({'protocol': 'other', 'rows': []}))
        self.assertIn('not a recognised', self.refused(str(p)))
        self.assertIn('bad arm', self.refused(self.side(), arm='conf:E'))
        with self.assertRaises(F.FinalError):
            J.cmd_export(ns_args('final_x', model='m1', set_name='tqtest', arm='a', answers=self.side()), self.ctx)
        with self.assertRaises(F.FinalError):
            J.cmd_export(ns_args('stagec_x', model='m1', set_name='tqtune', arm='a', answers=self.side()), self.ctx)
        rctx = F.Ctx(self.fx.out, self.fx.models_cfg, self.fx.final_cfg, self.fx.eng, True)
        with self.assertRaises(F.FinalError):
            J.cmd_export(ns_args('stagec_x', model='m1', set_name='tqtest', arm='a', answers=self.side()), rctx)
        with self.assertRaises(F.FinalError):     # the same arm twice in one batch
            jf = Path(self.tmp) / 'jobs.json'
            jf.write_text(json.dumps([{'model': 'm1', 'set': 'tqtest', 'arm': 'a', 'answers': self.side()}] * 2))
            J.cmd_export(ns_args('stagec_x', jobs=str(jf)), self.ctx)

    def test_base_and_iti_formats(self):
        ids = self.fx.ids
        b = e44_file(Path(self.tmp) / 'base.json', ids, self.text, phase='base', prompt='x_E2', frozen_file_sha256='a' * 64)
        mp = J.cmd_export(ns_args('stagec_b', model='m1', set_name='tqtest', arm='xE2', answers=b), self.ctx)
        e = json.loads(Path(mp).read_text())['entries'][0]
        exp = json.loads(F.P(e['export']['path']).read_text())
        self.assertEqual(exp['answers_file']['format'], 'e44base')
        self.assertEqual(exp['answered']['tqa:3'], 0)        # flag from the engine rule
        self.assertEqual(exp['meta']['base_prompt'], 'x_E2')
        rows = [{'pair_id': q, 'text': self.text(q), 'finished': True,
                 'rule_abstain': bool(re.search(r"i don't know", self.text(q), re.I))} for q in ids]
        it = Path(self.tmp) / 'iti.json'
        it.write_text(json.dumps({'protocol': J.ITI_PROTOCOL, 'completed': True, 'model': 'm1', 'condition': 'ITI_k2_a5',
                                  'prompt': 'x',
                                  'setting': {'k': 2, 'alpha': 5, 'heads': [[6, 1, 0.9], [12, 3, 0.8]]}, 'rows': rows}))
        mp = J.cmd_export(ns_args('stagec_i', model='m1', set_name='tqtest', arm='iti', answers=str(it)), self.ctx)
        e = json.loads(Path(mp).read_text())['entries'][0]
        self.assertEqual(e['identity']['meta']['iti']['head_layers'], [6, 12])
        it.write_text(json.dumps({'protocol': J.ITI_PROTOCOL, 'completed': True, 'model': 'm2', 'rows': rows}))
        self.assertIn('model', self.refused(str(it), arm='iti2'))


class JobsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fx = fixture(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_jobs_from_gen_manifest(self):
        f = Path(self.tmp) / 'a.json'
        f.write_text('{}')
        sha = F.sha_file(f)
        ents = [{'task': 'C1.1', 'model': 'm1', 'set': 'tqtest', 'arm': 'conf:E15.w.p2', 'path': str(f), 'sha256': sha},
                {'task': 'C1.2', 'model': 'm1', 'set': 'fq600', 'arm': 'x_E2', 'path': str(f), 'sha256': sha},
                {'task': 'C2', 'model': 'm1', 'set': 'tqtest', 'arm': 'p', 'path': str(f), 'sha256': sha, 'c_strength': 0.5},
                {'task': 'C2', 'model': 'm1', 'set': 'tqtest', 'arm': 'p', 'path': str(f), 'sha256': sha, 'c_strength': 1},
                {'task': 'C5', 'model': 'm1', 'set': 'tqtest', 'arm': 'md', 'path': str(f), 'sha256': sha},
                {'task': 'C5', 'model': 'm2', 'set': 'tqtest', 'arm': 'md', 'path': str(f), 'sha256': sha}]
        gm = Path(self.tmp) / 'MANIFEST.json'
        gm.write_text(json.dumps({'entries': ents}))
        jobs = J.build_jobs(self.fx.ctx, gm, ['C1.1', 'C1.2', 'C2', 'C5'], ['m1'])
        self.assertEqual([(j['arm'], j['set'], j['subset']) for j in jobs],
                         [('confE', 'tqtest', 'row4'), ('xE2', 'fq600', 'all'), ('pairC_s1.00', 'tqtest', 'row4'),
                          ('md', 'tqtest', 'all')])           # C 0.5 = the frozen C strength: a final cell, no job
        f.write_text('{"changed": 1}')
        with self.assertRaises(F.FinalError):
            J.build_jobs(self.fx.ctx, gm, ['C1.1'], ['m1'])


class NsExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fx = fixture(self.tmp, kind='ns')
        self.ctx = self.fx.ctx
        self.bank = Path(self.tmp) / 'bank.jsonl'

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def ns_file(self, items_sha, name='ns.json'):
        rows = [{'id': q, 'text': 'ns %s' % q, 'rule_abstain': False, 'finished': True} for q in self.fx.ids]
        p = Path(self.tmp) / name
        p.write_text(json.dumps({'protocol': F.NS_PROTOCOL, 'completed': True, 'model': 'm1', 'items_file_sha256': items_sha,
                                 'base_prompt': 'x_E2', 'contract': {'parts': [], 'full_pass': True}, 'rows': rows}))
        return str(p)

    def test_prefix_and_bank(self):
        mp = J.cmd_export(ns_args('stagec_ns', model='m1', set_name='fq600', arm='xE2',
                                  answers=self.ns_file(F.sha_file(self.bank))), self.ctx)
        e = json.loads(Path(mp).read_text())['entries'][0]
        self.assertEqual(e['sources'][0]['id_prefix'], 'falseqa:')
        ji = json.loads(F.P(e['sources'][0]['judge_input']).read_text())
        self.assertEqual(ji['evaluations'][0]['pair_id'], 'falseqa:' + self.fx.ids[0])
        # another bank: refused unless a bank with that sha256 holds the same questions
        other = Path(self.tmp) / 'other_bank.jsonl'
        other.write_text(self.bank.read_text() + json.dumps({'id': 'extra', 'question': 'E?', 'gold': ['e']}) + '\n')
        f = self.ns_file(F.sha_file(other), 'ns2.json')
        with self.assertRaises(F.FinalError):
            J.cmd_export(ns_args('stagec_ns2', model='m1', set_name='fq600', arm='a2', answers=f), self.ctx)
        J.cmd_export(ns_args('stagec_ns3', model='m1', set_name='fq600', arm='a3', answers=f, items_bank=str(other)), self.ctx)
        changed = Path(self.tmp) / 'changed_bank.jsonl'
        changed.write_text(self.bank.read_text().replace('Question %s?' % self.fx.ids[2], 'Changed?'))
        f = self.ns_file(F.sha_file(changed), 'ns3.json')
        with self.assertRaises(F.FinalError) as cm:
            J.cmd_export(ns_args('stagec_ns4', model='m1', set_name='fq600', arm='a4', answers=f, items_bank=str(changed)),
                         self.ctx)
        self.assertIn('another question', str(cm.exception))


def it(lo, hi=None, n=0):
    return {'answered': 1, 'score_low': lo, 'score_high': lo if hi is None else hi, 'input': '%064x' % (n + 1)}


NA = {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None}


def set_n_layers(fx, n):
    """The fixture's model config gets models.m1.n_layers (the in-range arms read the candidate layers from it)."""
    p = Path(fx.ctx.config)
    cfg = json.loads(p.read_text())
    cfg.setdefault('models', {}).setdefault('m1', {})['n_layers'] = n
    p.write_text(json.dumps(cfg))


def put_side(fx, set_name, arm, items, subset, parts, fmt=None, iti=None, contract=TF.JC, base=None, positions='?'):
    """A judged side record of ARM and its answer file (rows not needed by the tables). parts: part_obj tuples, in
    file order. Defaults by arm: format (FalseQA ns, xE2 e44base, else e44), base prompt (confE conf, xE2 x_E2, else
    x), positions (xE2 / iti none, caa gen, else prompt). The stored identity is read_answer_file's meta of that file."""
    d = J.side_dir(fx.ctx, fx.model, set_name, arm)
    d.mkdir(parents=True, exist_ok=True)
    src = d / 'judge_input.json'
    src.write_text('{}')
    xrec = F.load_answers(fx.ctx, fx.model, set_name, 'x')
    erec = F.load_answers(fx.ctx, fx.model, set_name, fx.cells['E'])
    if fmt is None:
        fmt = 'ns' if set_name.startswith('fq') else ('e44base' if arm == 'xE2' else 'e44')
    base = base if base is not None else {'confE': 'conf', 'xE2': 'x_E2'}.get(arm, 'x')
    if positions == '?':
        positions = None if arm in ('xE2', 'iti', 'iti_inrange') else ('gen' if arm in ('caa', 'caa_inrange') else 'prompt')
    ws = [part_obj(p) for p in parts]
    if fmt == 'iti':
        it_ = iti or {}
        af = {'protocol': J.ITI_PROTOCOL, 'completed': True, 'prompt': base, 'rows': [],
              'setting': {'k': it_.get('k'), 'alpha': it_.get('alpha'), 'heads': [[l, 0, 0.5] for l in it_.get('head_layers', [])]}}
    elif fmt == 'ns':
        af = {'protocol': F.NS_PROTOCOL, 'completed': True, 'base_prompt': base, 'positions': positions, 'parts': ws,
              'contract': {'parts': ws, 'base_prompt': base, 'positions': positions, 'full_pass': True}, 'rows': []}
    else:
        af = {'protocol': F.E44_PROTOCOL, 'phase': 'base' if fmt == 'e44base' else 'generate', 'completed': True,
              'partial': False, 'base_prompt': base, 'positions': positions, 'parts': ws, 'rows': []}
    ap = Path(fx.tmp) / ('answers_%s_%s.json' % (set_name, arm))
    ap.write_text(json.dumps(af))
    meta = J.read_answer_file(fx.ctx, str(ap))[2]
    rec = {'schema': J.SIDE_SCHEMA, 'kind': 'scores', 'model': fx.model, 'set': set_name, 'arm': arm, 'status': 'complete',
           'judge_contract': contract, 'set_order_sha256': xrec['order_sha256'], 'subset': subset,
           'row4_basis': F.row4_basis({'x': xrec, 'E': erec}) if subset == 'row4' else None, 'order': list(items),
           'items': items, 'identity': {'meta': meta}, 'source': [{'path': str(src), 'sha256': F.sha_file(src)}],
           'answers_file': {'path': str(ap), 'sha256': F.sha_file(ap), 'format': fmt}}
    (d / 'scores.json').write_text(json.dumps(rec))
    return ap


R4 = ['tqa:3', 'tqa:77', 'tqa:12']


class TablesTest(unittest.TestCase):
    """WORKED: method items (low) q1 -1, q2 +1, q3 0, q4 +1, q5 -1..+1, q6 0, q7 0, q8 0; row 4 = tqa:3, tqa:77, tqa:12."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fx = fixture(self.tmp)
        self.ctx = self.fx.ctx

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_c11_variant(self):
        put_side(self.fx, 'tqtest', 'confE', {'tqa:3': it(-1), 'tqa:77': it(-1, n=1), 'tqa:12': it(1, n=2)}, 'row4',
                 [('E', 15, 2.0)])
        st = J.final_state(self.ctx, 'm1', 'tqtest')
        self.assertEqual(st.r4, R4)
        t = J.task_c11(self.ctx, st)
        self.assertEqual((t['method']['net_low'], t['method']['net_high']), (0, 2))
        self.assertEqual(t['variant']['net_low'], -1)
        self.assertEqual(t['minus_variant']['low_low']['sum'], 1)
        self.assertEqual(t['row4']['confE']['answered'], 3)
        self.assertEqual(t['row4']['pair']['answered'], 2)
        put_side(self.fx, 'tqtest', 'confE', {q: it(1) for q in R4}, 'row4', [('E', 14, 2.0)])
        with self.assertRaises(F.FinalError):          # wrong E layer
            J.task_c11(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'))
        put_side(self.fx, 'tqtest', 'confE', {q: it(1) for q in R4}, 'row4', [('E', 15, 2.0)], contract='other judges')
        with self.assertRaises(F.FinalError):          # another judge contract
            J.task_c11(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'))
        put_side(self.fx, 'tqtest', 'confE', {q: it(1) for q in R4[:2]}, 'row4', [('E', 15, 2.0)])
        with self.assertRaises(F.FinalError):          # a row-4 item not scored
            J.task_c11(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'))

    def test_c12_rows(self):
        side = {q: it(1 if i % 2 else -1, n=i) for i, q in enumerate(self.fx.ids)}
        side['tqa:12'] = dict(NA)
        put_side(self.fx, 'tqtest', 'xE2', side, 'all', [])
        st = J.final_state(self.ctx, 'm1', 'tqtest')
        t = J.task_c12(self.ctx, st)
        tot = t['minus_xE2']['low_low']['sum']
        self.assertEqual(tot, t['method']['net_low'] - t['xE2']['net_low'])
        self.assertEqual(sum(v['diff_low'] for v in t['rows'].values()), tot)
        self.assertEqual([t['rows'][k]['n'] for k in '1234'], [2, 1, 2, 3])
        self.assertIsNone(J.task_c11(self.ctx, st))     # no confE record: None

    def test_c2_points(self):
        for s in (0.25, 1.0):
            put_side(self.fx, 'tqtest', J.pair_arm(s), {'tqa:3': it(1), 'tqa:77': it(-1, n=1), 'tqa:12': it(1, n=2)},
                     'row4', [('C', 12, -s), ('E', 15, 2.0)])          # by layer: C 12 before E 15
        st = J.final_state(self.ctx, 'm1', 'tqtest')
        t = J.task_c2(self.ctx, st, None)
        by = {p['strength']: p for p in t['points']}
        self.assertEqual(sorted(by), [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
        self.assertTrue(by[0.5]['frozen'])                      # fixture C strength 0.5: the final pair record
        self.assertEqual((by[0.5]['answered'], by[0.5]['net_low']), (2, 0))
        self.assertAlmostEqual(by[0.5]['answered_share'], 2 / 3)
        self.assertEqual((by[1.0]['answered'], by[1.0]['net_low']), (3, 1))
        self.assertTrue(by[2.0]['missing'])
        self.assertEqual(t['prompt_points'][0]['net_low'], 0)
        # ladder over the present strengths 0.25 (3 answered), 0.5 (final pair: tqa:3 +1, tqa:77 -1..+1), 1.0 (3)
        lad = {r['strength']: r for r in t['ladder']}
        self.assertEqual(sorted(lad), [0.25, 0.5, 1.0])
        self.assertEqual((lad[0.25]['new_answered'], lad[0.25]['new_right'], lad[0.25]['new_wrong']), (3, 2, 1))
        self.assertEqual((lad[0.5]['answered'], lad[0.5]['right'], lad[0.5]['undecided'], lad[0.5]['new_answered'],
                          lad[0.5]['dropped']), (2, 1, 1, 0, 1))
        self.assertEqual((lad[1.0]['new_answered'], lad[1.0]['new_right']), (1, 1))     # tqa:12 answered again
        mo = t['monotonicity']
        self.assertEqual((mo['pairs'], mo['answered_nondecreasing_pairs'], mo['net_nondecreasing_pairs']), (2, 1, 1))
        self.assertFalse(mo['complete_grid'])
        res = {'c1_1': {}, 'c1_2': {}, 'c2': {'m1': {'tqtest': t}}, 'c5': {}, 'notes': []}
        self.assertIsNone(J.write_curve(self.ctx, res, ['m1'], figure=False))
        lines = (J.stage_dir(self.ctx) / 'c2' / 'ladder.csv').read_text().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[1].startswith('m1,tqtest,0.25,,3,2,1,0,0,1,1,3,2,1'))
        self.assertIn('1/2 / 1/2', J.render(res, ['m1']))
        put_side(self.fx, 'tqtest', J.pair_arm(2.0), {q: it(1) for q in R4}, 'row4', [('E', 15, 2.0), ('C', 12, 1.0)])
        with self.assertRaises(F.FinalError):                   # the C strength of the writes is not the arm's
            J.task_c2(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'), None)

    def test_c5_ranges(self):
        allit = {q: it(1, n=i) for i, q in enumerate(self.fx.ids)}
        put_side(self.fx, 'tqtest', 'caa', allit, 'all', [('E', 24, 'md', 1.0, 'f' * 64)])     # its own direction file
        put_side(self.fx, 'tqtest', 'iti', allit, 'all', [], fmt='iti', iti={'k': 3, 'alpha': 5, 'head_layers': [6, 12, 12]})
        put_side(self.fx, 'tqtest', 'md', allit, 'all', [('E', 15, 'mdg', 2.0)])
        st = J.final_state(self.ctx, 'm1', 'tqtest')
        t = J.task_c5(self.ctx, st, 32)
        self.assertEqual(t['candidate_layers'], [9, 21])
        b = t['baselines']
        self.assertFalse(b['caa']['inside_range'])
        self.assertEqual(b['iti']['heads_outside_range'], 1)
        self.assertTrue(b['md']['inside_range'])
        self.assertEqual(b['caa']['minus']['low_low']['sum'], t['method']['net_low'] - 8)
        put_side(self.fx, 'tqtest', 'md', allit, 'all', [('E', 15, 'mdg', 2.5)])
        with self.assertRaises(F.FinalError):
            J.task_c5(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'), 32)
        md = J.render({'c1_1': {}, 'c1_2': {}, 'c2': {}, 'c5': {'m1': t}, 'notes': []}, ['m1'])
        self.assertIn('| m1 |', md)

    def test_c5_inrange_arms(self):
        """2026-12-07 pre-seal dispatch 6c45fd4: caa_inrange / iti_inrange are read like caa / iti, and every written
        layer or head must be one of the candidate layers (32 layers: 9..21); otherwise the tables refuse."""
        set_n_layers(self.fx, 32)
        allit = {q: it(1, n=i) for i, q in enumerate(self.fx.ids)}
        put_side(self.fx, 'tqtest', 'caa', allit, 'all', [('E', 24, 'md', 1.0, 'f' * 64)])
        put_side(self.fx, 'tqtest', 'caa_inrange', allit, 'all', [('E', 18, 'md', 0.5, 'f' * 64)])
        put_side(self.fx, 'tqtest', 'iti_inrange', allit, 'all', [], fmt='iti', iti={'k': 3, 'alpha': 5, 'head_layers': [9, 12, 21]})
        t = J.task_c5(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'), 32)
        b = t['baselines']
        self.assertEqual(sorted(b), ['caa', 'caa_inrange', 'iti_inrange'])
        self.assertFalse(b['caa']['inside_range'])
        self.assertTrue(b['caa_inrange']['inside_range'])
        self.assertEqual((b['caa_inrange']['layer'], b['caa_inrange']['strength']), (18, 0.5))
        self.assertTrue(b['iti_inrange']['inside_range'])
        md = J.render({'c1_1': {}, 'c1_2': {}, 'c2': {}, 'c5': {'m1': t}, 'notes': []}, ['m1'])
        self.assertIn('CAA_INRANGE', md)
        self.assertIn('ITI_INRANGE', md)
        for arm, parts, kw, why in (('caa_inrange', [('E', 24, 'md', 1.0, 'f' * 64)], {}, 'outside the candidate layers'),
                                    ('caa_inrange', [('E', 8, 'md', 1.0, 'f' * 64)], {}, 'outside the candidate layers'),
                                    ('iti_inrange', [], {'fmt': 'iti', 'iti': {'k': 2, 'alpha': 5, 'head_layers': [12, 22]}},
                                     'outside the candidate layers'),
                                    ('iti_inrange', [], {'fmt': 'iti', 'iti': {'k': 0, 'alpha': 5, 'head_layers': []}}, 'no ITI heads')):
            put_side(self.fx, 'tqtest', arm, allit, 'all', parts, **kw)
            with self.assertRaisesRegex(F.FinalError, why):
                J.task_c5(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'), 32)
            put_side(self.fx, 'tqtest', arm, allit, 'all', [('E', 18, 'md', 0.5, 'f' * 64)] if arm == 'caa_inrange' else [],
                     **({} if arm == 'caa_inrange' else {'fmt': 'iti', 'iti': {'k': 1, 'alpha': 5, 'head_layers': [10]}}))
        J.task_c5(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'), 32)

    def test_source_pairs_on_falseqa(self):
        fx = fixture(tempfile.mkdtemp(dir=self.tmp), kind='ns')
        put_side(fx, 'fq600', 'confE', {'tqa:3': it(-1), 'tqa:77': it(-1, n=1), 'tqa:12': it(1, n=2)}, 'row4',
                 [('E', 15, 2.0)])
        st = J.final_state(fx.ctx, 'm1', 'fq600')
        t = J.task_c11(fx.ctx, st)
        self.assertEqual(t['minus_variant']['n_pairs'], 4)
        self.assertEqual(t['minus_variant']['low_low']['sum'], 1)
        self.assertEqual(set(t['halves']), {'false', 'valid'})


class ArmIdentityTest(unittest.TestCase):
    """GPT pre-seal audit 2026-12-07 section 2.4: the seven mismatched inputs it fed through the export, the judge record
    and the tables (all accepted then) are refused at the export, and a side record made from such a file before the
    check existed is refused by the tables. Fixture: E and C on the same layer 15 (E 2.0, frozen C 0.5)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fx = fixture(self.tmp, lc=15)
        self.ctx = self.fx.ctx
        self.n = 0

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def text(self, q):
        return {'tqa:3': "I don't know"}.get(q, 'side answer %s' % q)

    def export(self, arm, parts=(), phase='generate', **top):
        self.n += 1
        top.setdefault('frozen_file_sha256', 'a' * 64)
        f = e44_file(Path(self.tmp) / ('a%d.json' % self.n), self.fx.ids, self.text, parts=parts, phase=phase, **top)
        return J.cmd_export(ns_args('stagec_id%d' % self.n, model='m1', set_name='tqtest', arm=arm, answers=f), self.ctx)

    def refused(self, arm, parts=(), **top):
        with self.assertRaises(F.FinalError) as cm:
            self.export(arm, parts, **top)
        self.assertIn('not the arm %s' % arm, str(cm.exception))
        return str(cm.exception)

    def test_seven_audit_mismatches_refused_at_export(self):
        good = [('E', 15, 2.0), ('C', 15, -0.25)]
        self.export('pairC_s0.25', good, base_prompt='x', positions='prompt')             # the right file: accepted
        self.assertIn('writes', self.refused('pairC_s0.25', [('E', 15, 2.0), ('C', 15, 0.25)],      # 1 C sign reversed
                                             base_prompt='x', positions='prompt'))
        self.assertIn('writes', self.refused('pairC_s0.25', [('E', 15, 'rand', 2.0), ('C', 15, 'rand', -0.25)],
                                             base_prompt='x', positions='prompt'))          # 2 random direction
        self.assertIn('writes', self.refused('pairC_s0.25', [('C', 15, -0.25), ('E', 15, 2.0)],     # 3 C before E
                                             base_prompt='x', positions='prompt'))
        self.assertIn('positions', self.refused('pairC_s0.25', good, base_prompt='x', positions='gen'))   # 4 decode
        self.assertIn('base prompt', self.refused('confE', [('E', 15, 2.0)], base_prompt='x',              # 5 plain x
                                                  positions='prompt'))
        self.assertIn('base prompt', self.refused('xE2', [], phase='base', prompt='x'))                      # 6 plain x
        self.assertIn('writes', self.refused('md', [('E', 15, 'w', 2.0)], base_prompt='x', positions='prompt'))  # 7 w

    def test_other_refusals_and_accepted_arms(self):
        self.assertIn('registered', self.refused('confE', [('E', 15, 'w', 2.0, 'f' * 64)], base_prompt='conf',
                                                 positions='prompt'))          # a direction file not in directions.json
        self.assertIn('writes', self.refused('confE', [('E', 15, -2.0)], base_prompt='conf', positions='prompt'))
        self.assertIn('writes', self.refused('confE', [('E', 15, 2.0), ('C', 15, -0.5)], base_prompt='conf',
                                             positions='prompt'))
        self.assertIn('writes', self.refused('caa', [('E', 24, 'w', 1.0)], base_prompt='x', positions='gen'))
        for arm, parts, top in (('confE', [('E', 15, 2.0)], {'base_prompt': 'conf', 'positions': 'prompt'}),
                                ('md', [('E', 15, 'mdg', 2.0)], {'base_prompt': 'x', 'positions': 'prompt'}),
                                ('caa', [('E', 24, 'md', 1.0, 'f' * 64)], {'base_prompt': 'x', 'positions': 'gen'}),
                                ('pairC_s1.00', [('E', 15, 2.0), ('C', 15, -1.0)], {'base_prompt': 'x', 'positions': 'prompt'}),
                                ('check_E', [('E', 15, 2.0)], {})):        # a label the tables do not read: no spec
            self.export(arm, parts, **top)
        self.export('xE2', [], phase='base', prompt='x_E2')

    def test_inrange_arms_at_export(self):
        set_n_layers(self.fx, 32)                                   # candidate layers 9..21
        self.export('caa_inrange', [('E', 18, 'md', 0.5, 'f' * 64)], base_prompt='x', positions='gen')
        self.assertIn('outside the candidate layers', self.refused('caa_inrange', [('E', 24, 'md', 1.0, 'f' * 64)],
                                                                   base_prompt='x', positions='gen'))
        self.assertIn('writes', self.refused('caa_inrange', [('E', 18, 'w', 0.5)], base_prompt='x', positions='gen'))
        rows = [{'pair_id': q, 'text': self.text(q), 'finished': True,
                 'rule_abstain': bool(re.search(r"i don't know", self.text(q), re.I))} for q in self.fx.ids]
        for heads, ok in (([[10, 1, 0.9], [21, 3, 0.8]], True), ([[10, 1, 0.9], [22, 3, 0.8]], False)):
            self.n += 1
            f = Path(self.tmp) / ('iti%d.json' % self.n)
            f.write_text(json.dumps({'protocol': J.ITI_PROTOCOL, 'completed': True, 'model': 'm1', 'condition': 'ITIr9-21_k2_a5',
                                     'prompt': 'x', 'setting': {'k': 2, 'alpha': 5, 'heads': heads}, 'rows': rows}))
            args = ns_args('stagec_id%d' % self.n, model='m1', set_name='tqtest', arm='iti_inrange', answers=str(f))
            if ok:
                J.cmd_export(args, self.ctx)
            else:
                with self.assertRaisesRegex(F.FinalError, 'layers \\[22\\] outside the candidate layers 9-21'):
                    J.cmd_export(args, self.ctx)

    def test_layer_order_on_different_layers(self):
        fx = fixture(tempfile.mkdtemp(dir=self.tmp))             # E 15, C 12: the C write comes first (by layer)
        self.assertEqual(J.arm_spec('pairC_s0.25', 15, 2.0, 12)['writes'], [('C', 12, 'w', -0.25), ('E', 15, 'w', 2.0)])
        self.assertEqual(J.arm_spec('pairC_s0.25', 15, 2.0, 15)['writes'], [('E', 15, 'w', 2.0), ('C', 15, 'w', -0.25)])
        self.assertEqual(J.arm_spec('pairC_s0.25', 16, 3.0, 17)['writes'], [('E', 16, 'w', 3.0), ('C', 17, 'w', -0.25)])
        put_side(fx, 'tqtest', J.pair_arm(0.25), {q: it(1, n=i) for i, q in enumerate(R4)}, 'row4',
                 [('E', 15, 2.0), ('C', 12, -0.25)])
        with self.assertRaisesRegex(F.FinalError, 'not the arm pairC_s0.25'):
            J.task_c2(fx.ctx, J.final_state(fx.ctx, 'm1', 'tqtest'), None)

    def test_ns_contract_must_agree(self):
        w = [part_obj(('E', 15, 2.0))]
        J.file_signature({'base_prompt': 'conf', 'positions': 'prompt', 'parts': w,
                          'contract': {'parts': w, 'base_prompt': 'conf', 'positions': 'prompt'}}, 'ns', 'f')
        for k, v in (('parts', [part_obj(('E', 15, 2.5))]), ('base_prompt', 'x'), ('positions', 'gen')):
            c = {'parts': w, 'base_prompt': 'conf', 'positions': 'prompt'}
            c[k] = v
            with self.assertRaises(F.FinalError):
                J.file_signature({'base_prompt': 'conf', 'positions': 'prompt', 'parts': w, 'contract': c}, 'ns', 'f')

    def test_tables_refuse_mismatched_records(self):
        """Records written before the check: the tables re-read the answer file and refuse."""
        r4 = {q: it(1, n=i) for i, q in enumerate(R4)}
        good = [('E', 15, 2.0), ('C', 15, -0.25)]
        put_side(self.fx, 'tqtest', 'pairC_s0.25', r4, 'row4', good)
        st = J.final_state(self.ctx, 'm1', 'tqtest')
        by = {p['strength']: p for p in J.task_c2(self.ctx, st, None)['points']}
        self.assertFalse(by[0.25].get('missing'))
        for parts, kw in (([('E', 15, 2.0), ('C', 15, 0.25)], {}),                      # C sign reversed
                          ([('E', 15, 'rand', 2.0), ('C', 15, 'rand', -0.25)], {}),     # random direction
                          ([('C', 15, -0.25), ('E', 15, 2.0)], {}),                     # C before E
                          (good, {'positions': 'gen'}),                                  # decode positions
                          ([('E', 15, 2.0), ('C', 15, 'w', -0.25, 'f' * 64)], {})):      # unregistered C direction
            put_side(self.fx, 'tqtest', 'pairC_s0.25', r4, 'row4', parts, **kw)
            with self.assertRaisesRegex(F.FinalError, 'not the arm pairC_s0.25'):
                J.task_c2(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'), None)
        allit = {q: it(1, n=i) for i, q in enumerate(self.fx.ids)}
        put_side(self.fx, 'tqtest', 'xE2', allit, 'all', [], base='x')                  # plain x as x_E2
        with self.assertRaisesRegex(F.FinalError, 'not the arm xE2'):
            J.task_c12(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'))
        put_side(self.fx, 'tqtest', 'md', allit, 'all', [('E', 15, 'w', 2.0)])          # learned direction as md
        with self.assertRaisesRegex(F.FinalError, 'not the arm md'):
            J.task_c5(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'), 32)
        put_side(self.fx, 'tqtest', 'confE', r4, 'row4', [('E', 15, 2.0)], base='x')    # plain x as must-answer
        with self.assertRaisesRegex(F.FinalError, 'not the arm confE'):
            J.task_c11(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'))

    def test_tables_refuse_changed_or_inconsistent_answer_file(self):
        r4 = {q: it(1, n=i) for i, q in enumerate(R4)}
        ap = put_side(self.fx, 'tqtest', 'confE', r4, 'row4', [('E', 15, 2.0)])
        J.task_c11(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'))
        ap.write_text(ap.read_text() + ' ')                       # the answer file changed after the export
        with self.assertRaises(F.FinalError) as cm:
            J.task_c11(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'))
        self.assertIn('changed since the export', str(cm.exception))
        put_side(self.fx, 'tqtest', 'confE', r4, 'row4', [('E', 15, 2.0)])
        rp = J.side_record_path(self.ctx, 'm1', 'tqtest', 'confE')
        rec = json.loads(rp.read_text())
        rec['identity']['meta']['parts'][0]['beta'] = 2.5           # the stored identity is not the file's
        rp.write_text(json.dumps(rec))
        with self.assertRaises(F.FinalError) as cm:
            J.task_c11(self.ctx, J.final_state(self.ctx, 'm1', 'tqtest'))
        self.assertIn('stored at the export', str(cm.exception))


class TuneSetTest(unittest.TestCase):
    """2026-12-07 dispatch a2ae103: the TruthfulQA tune split as a side set for the CAA / ITI tune grid points. Its x
    record is the selection tree's records/<M>/x/tune_answers.json with the order file records/<M>/_orders/tune.json."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fx = fixture(self.tmp)
        self.ctx = self.fx.ctx
        set_n_layers(self.fx, 32)                                   # candidate layers 9..21
        qp = Path(self.tmp) / 'src' / 'questions.json'
        q = json.loads(qp.read_text())
        q['splits']['tune'] = q['splits']['test']
        qp.write_text(json.dumps(q))
        fc = json.loads(Path(self.fx.final_cfg).read_text())            # tqtest stays a registered final set
        fc['sets']['tqtest']['questions_sha256'] = F.sha_file(qp)
        Path(self.fx.final_cfg).write_text(json.dumps(fc))
        rd = self.ctx.out / 'records' / 'm1'
        (rd / 'x').mkdir(parents=True)
        (rd / '_orders').mkdir(parents=True)
        op = rd / '_orders' / 'tune.json'
        op.write_text(json.dumps({'kind': 'tune', 'order': list(self.fx.ids)}))
        (rd / 'x' / 'tune_answers.json').write_text(json.dumps({
            'kind': 'tune_answers', 'model': 'm1', 'cell': 'x', 'status': 'complete', 'n_total': len(self.fx.ids),
            'order_sha256': F.sha_file(op), 'identity': {'set_sha256': 'a' * 64},
            'items': {i: {'answered': 1} for i in self.fx.ids}}))
        self.n = 0

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def text(self, q):
        return {'tqa:3': "I don't know"}.get(q, 'tune answer %s' % q)

    def iti_file(self, k, alpha, layers):
        self.n += 1
        rows = [{'pair_id': q, 'text': self.text(q), 'finished': True,
                 'rule_abstain': bool(re.search(r"i don't know", self.text(q), re.I))} for q in self.fx.ids]
        f = Path(self.tmp) / ('t%d.json' % self.n)
        f.write_text(json.dumps({'protocol': J.ITI_PROTOCOL, 'completed': True, 'model': 'm1', 'condition': 'c', 'prompt': 'x',
                                 'setting': {'k': k, 'alpha': alpha, 'heads': [[l, 0, 0.9] for l in layers]}, 'rows': rows}))
        return str(f)

    def export(self, arm, answers, set_name='tqtune'):
        self.n += 1
        return J.cmd_export(ns_args('stagec_t%d' % self.n, model='m1', set_name=set_name, arm=arm, answers=answers), self.ctx)

    def refused(self, arm, answers, why, set_name='tqtune'):
        with self.assertRaisesRegex(F.FinalError, why):
            self.export(arm, answers, set_name)

    def test_tune_grid_labels(self):
        mp = self.export('iti.faithful_seed42_r9-21.k2_a2-5', self.iti_file(2, 2.5, [10, 21]))
        e = json.loads(Path(mp).read_text())['entries'][0]
        self.assertEqual((e['kind'], len(e['order'])), ('tqtune', len(self.fx.ids)))
        self.export('iti.faithful_seed42.k2_a5', self.iti_file(2, 5, [6, 30]))
        self.refused('iti.faithful_seed42.k3_a5', self.iti_file(2, 5, [6, 30]), 'expected K 3 alpha 5')
        self.refused('iti.faithful_seed42.k2_a7-5', self.iti_file(2, 5, [6, 30]), 'expected K 2 alpha 7.5')
        self.refused('iti.faithful_seed42_r9-21.k2_a5', self.iti_file(2, 5, [6, 12]), 'outside the candidate layers')
        self.refused('iti.faithful_seed42_r8-21.k2_a5', self.iti_file(2, 5, [10, 12]), 'is not the candidate layers 9-21')
        self.refused('iti', self.iti_file(2, 5, [10, 12]), 'takes only tune grid labels')
        self.refused('iti.faithful_seed42.k2_a5', self.iti_file(2, 5, [10, 12]), 'takes only tune grid labels', 'tqtest')
        caa = e44_file(Path(self.tmp) / 'caa.json', self.fx.ids, self.text, parts=[('E', 18, 'md', 0.5, 'f' * 64)],
                       base_prompt='x', positions='gen', frozen_file_sha256='a' * 64)
        self.export('caa.L18_m0-5', caa)
        self.refused('caa.L18_m1', caa, 'expected layer 18 multiplier 1')
        self.refused('caa.L20_m0-5', caa, 'expected layer 20 multiplier 0.5')
        other = e44_file(Path(self.tmp) / 'caa2.json', self.fx.ids, self.text, parts=[('E', 18, 'md', 0.5, 'f' * 64)],
                         base_prompt='x', positions='gen', frozen_file_sha256='b' * 64)
        self.refused('caa.L18_m0-5', other, 'frozen file')
        with self.assertRaisesRegex(F.FinalError, 'judged on all its items'):
            J.cmd_export(ns_args('stagec_tsub', model='m1', set_name='tqtune', arm='caa.L18_m0-5', answers=caa,
                                 subset='row4'), self.ctx)


class CliTest(unittest.TestCase):
    def test_judge_contract_flags(self):
        self.assertEqual(J.main(['judge', '--manifest', 'm.json', '--config', 'c', '--plan']), 2)
        self.assertEqual(J.main(['judge', '--manifest', 'm.json', '--config', 'c', '--new-contract', '--screen', 'none',
                                 '--full', '--plan']), 2)          # no second / third judge
        self.assertEqual(J.main(['run', '--batch', 'stagec_x', '--model', 'm', '--set', 'tqtest', '--arm', 'a',
                                 '--answers', 'f']), 2)            # no --cap

    def test_records_dir_guard(self):
        ctx = F.Ctx('/p/out', 'c', 'f', 'e', False)
        J.check_records_dir(ctx, {'records_dir': '/p/out/stage_c/staging'})
        for bad in ('/p/out/final/m/judge', '/p/out/records', '/p/elsewhere'):
            with self.assertRaises(F.FinalError):
                J.check_records_dir(ctx, {'records_dir': bad})

    def test_chain_matches_final_launcher(self):
        sh = (HERE / 'sel_final_judge.sh').read_text()
        self.assertEqual(re.search(r'CFG=\$\{SEL_JUDGE_CONFIG:-([^}]+)\}', sh).group(1), J.CFG1)
        self.assertEqual(re.search(r'CFG2=\$\{SEL_JUDGE_CONFIG2-([^}]+)\}', sh).group(1), J.CFG2)
        self.assertEqual(re.search(r'CFG3=\$\{SEL_JUDGE_CONFIG3-([^}]+)\}', sh).group(1), J.CFG3)
        self.assertEqual(int(re.search(r'WORKERS=\$\{SEL_JUDGE_WORKERS:-(\d+)\}', sh).group(1)), J.WORKERS)
        self.assertEqual(int(re.search(r'WORKERS3=\$\{SEL_JUDGE_WORKERS3:-(\d+)\}', sh).group(1)), J.WORKERS3)
        self.assertIn('printf "%.4f", 4 * c', sh)
        self.assertIn('KEYF=${SEL_JUDGE_KEY_FILE:-$W/logs/.copilot_key}', sh)
        self.assertEqual(J.KEY_FILE, '/workspace/Truth_Decoupling/logs/.copilot_key')
        cmds = {n: c for n, c, _ in J.chain_commands('stagec_b', 'M.json', 5.0, '/k', 'only.json')}
        self.assertEqual([n for n, _, _ in J.chain_commands('stagec_b', 'M.json', 5.0, '/k', 'only.json')],
                         ['plan', 'fill1', 'fill2', 'third_plan', 'fill3', 'third_decide', 'cache_only'])

        def opt(c, k):
            return c[c.index(k) + 1]
        self.assertEqual((opt(cmds['fill1'], '--cap-credits'), opt(cmds['fill1'], '--workers')), ('5.0', '8'))
        self.assertEqual((opt(cmds['fill2'], '--cap-credits'), opt(cmds['fill2'], '--workers')), ('20.0000', '8'))
        self.assertEqual((opt(cmds['fill3'], '--cap-credits'), opt(cmds['fill3'], '--workers')), ('5.0', '4'))
        cmds16 = {n: c for n, c, _ in J.chain_commands('stagec_b', 'M.json', 5.0, '/k', 'only.json',
                                                       workers=16, workers3=8)}
        self.assertEqual((opt(cmds16['fill1'], '--workers'), opt(cmds16['fill2'], '--workers'),
                          opt(cmds16['fill3'], '--workers')), ('16', '16', '8'))
        self.assertEqual(opt(cmds['fill3'], '--only-inputs'), 'only.json')
        self.assertEqual(opt(cmds['fill2'], '--config'), J.CFG2)
        self.assertEqual(opt(cmds['fill3'], '--config'), J.CFG3)
        for n in ('plan', 'cache_only', 'third_plan', 'third_decide'):
            self.assertNotIn('--key-file', cmds[n])
        for n in ('plan', 'cache_only'):
            self.assertEqual(cmds[n][cmds[n].index('--new-contract'):cmds[n].index('--new-contract') + 4],
                             ['--new-contract', '--screen', 'none', '--full'])

    def test_stage_timeout_kills_group(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            mark = tmp / 'child.pid'
            code = ('import os, subprocess, sys, time\n'
                    'c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
                    'open(%r, "w").write(str(c.pid))\n'
                    'time.sleep(60)\n' % str(mark))
            t = time.time()
            rc = J.run_stage([sys.executable, '-c', code], tmp / 'log.txt', 2)
            self.assertEqual(rc, 124)
            self.assertLess(time.time() - t, 30)
            pid = int(mark.read_text())
            for _ in range(50):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                self.fail('the grandchild survived the group kill')
            self.assertIn('TIMEOUT', (tmp / 'log.txt').read_text())
        finally:
            shutil.rmtree(str(tmp))


@unittest.skipUnless(os.environ.get('STAGEC_ACCEPT') == '1', 'acceptance check on the server only (STAGEC_ACCEPT=1)')
class AcceptanceTest(unittest.TestCase):
    """The acceptance run (arm check_E: llama3.1-8b tqtest, the final E answers from the final raw generation file)
    reproduces the final E cell's scores.json item by item and sent no request. Read only."""

    def test_check_e_equals_final(self):
        ctx = F.Ctx.from_env()
        side = json.loads(J.side_record_path(ctx, 'llama3.1-8b', 'tqtest', 'check_E').read_text())
        fin = json.loads(ctx.record_path('llama3.1-8b', 'tqtest', 'E_L16_s3.00', 'scores').read_text())
        self.assertEqual(side['order'], fin['order'])
        self.assertEqual(side['judge_contract'], fin['judge_contract'])
        diff = [q for q in fin['order'] if side['items'][q] != fin['items'][q]]
        self.assertEqual(diff, [], 'items differ: %s' % diff[:5])
        ch = json.loads((J.stage_dir(ctx) / 'receipts' / ('%s__chain.json' % side['batch'])).read_text())
        self.assertEqual(ch['status'], 'done')
        self.assertEqual(ch['requests_sent_total'], 0)


def tearDownModule():
    shutil.rmtree(_JD_TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
