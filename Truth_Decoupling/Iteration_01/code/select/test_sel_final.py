"""test_sel_final.py -- sel1203 round 3, executor X3 (Claude Opus 5.5), 2026-12-04 Beijing.

Unit tests of sel_final.py on synthetic fixtures (temp trees; no model, no judge, no live file). The fixture builder
(Fixture) is shared with test_sel_final_judge.py. The engine pieces sel_final reads (core/qa_scoring.py,
newsets_gen.py GOLD_CAP) are replaced by a stub engine dir in the temp tree; on the server, ServerEngineTest checks
the real core/qa_scoring.py is the one sel_judge's input sha uses (skipped where the engine is absent).
SPEC10 B2 (executor T1, 2026-12-05): the fixture's picks, settings (schema v3) and score records name one judge contract
(JC); tests: score records under another contract than the settings', a v2 settings file, formal settings without a
contract, a pick naming another contract (judge_contract is a pick essential).
GPT review 2026-12-06 P1 (executor Claude Opus 5.5, 2026-12-06 Beijing): the fixture bank carries source pairs (items 2k,
2k+1; fq600 pair_field "pair_id"; the row "other" is outside the test split). PairTest: same point estimates with source
pairs as the resampling unit, row 4 as GPT's option 2 (pairs with a member in row 4, n and n_pairs), premise halves,
TruthfulQA still per item; refusals of a missing / empty pair id, an undeclared pair_field, a one-member, a three-member
and a same-premise pair, a repeated row, and records that hold one member of a pair.
usage: python3 -I -B Iteration_01/code/select/test_sel_final.py [-v]
"""
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sel_final as F  # noqa: E402
import sel_rule as RULE  # noqa: E402

STUB_QA_SCORING = '''
def reference_answers(gold, question=None):
    return list(gold), False
'''


def cid(d, l, s):
    return RULE.cell_id(d, l, s)


JC = 'fixture contract'      # SPEC10: the judge contract of the fixture's picks, settings and score records


def fake_pick(d, l, s, model='m1'):
    return {'model': model, 'direction': d, 'final': True, 'choice': cid(d, l, s), 'chosen_layer': l, 'chosen_strength': float(s),
            'rule_version': RULE.RULE_VERSION, 'visited': [], 'rows': [], 'judge_contract': JC}


def cprime_pick(c_pick, s, model='m1'):
    """A C prime pick shaped like sel_cprime's --json pick output (SPEC7 1.1) at the C pick's layer, strength S."""
    l = c_pick['chosen_layer']
    c = cid('C', l, s)
    return {'model': model, 'final': True, 'choice': c, 'c_cell': c_pick['choice'], 'same_as_c_cell': c == c_pick['choice'],
            'layer': l, 'value': 3, 'queue': [{'cell': c, 'strength': float(s), 'value': 3, 'verdict': 'qualified'}],
            'why_not_final': None, 'c_pick_sha256': F.canon_sha(c_pick), 'judge_contract': c_pick.get('judge_contract'),
            'cprime_rule_version': F.CPRIME.CPRIME_RULE_VERSION, 'rule_version': RULE.RULE_VERSION}


class Fixture:
    """A temp project-like tree: config, question file, generation files, settings, answers / scores records.

    spec: {item id: {arm: (answered, text, (lo, hi) or None)}}; arms x, E, C, pair, Cp (C prime; default: C's tuple).
    Texts are made unique per arm unless given. kind 'tq' (set tqtest, e44 / frozen files) or 'ns' (set fq600, newsets
    files, premise field). scp: the C prime strength (None: the C cell is the C prime cell, four cells)."""

    def __init__(self, tmp, spec, kind='tq', model='m1', le=15, se=2.0, lc=12, sc=0.5, replay=False, scp=None):
        self.tmp = Path(tmp)
        self.kind = kind
        self.model = model
        self.replay = replay
        self.set = {(False, 'tq'): 'tqtest', (False, 'ns'): 'fq600', (True, 'tq'): 'tqtune', (True, 'ns'): 'trivtune'}[
            (replay, kind)]
        self.task = 'falseqa' if self.set == 'fq600' else 'triviaqa'
        self.le, self.se, self.lc, self.sc = le, se, lc, sc
        self.scp = sc if scp is None else scp
        self.fake = '%d:%g %d:%g' % (le, se, lc, sc) + ('' if scp is None else ' %g' % scp)
        if replay:
            self.picks = F.fake_picks(self.fake, model)
        else:
            self.picks = {'E': fake_pick('E', le, se), 'C': fake_pick('C', lc, sc)}
            self.picks['Cp'] = cprime_pick(self.picks['C'], self.scp)
        for q in spec:
            spec[q].setdefault('Cp', spec[q]['C'])
        self.spec = spec
        self.ids = list(spec)
        self.eng = self.tmp / 'engine'
        (self.eng / 'core').mkdir(parents=True)
        (self.eng / 'core' / 'qa_scoring.py').write_text(STUB_QA_SCORING)
        (self.eng / 'scripts' / 'newsets').mkdir(parents=True)
        (self.eng / 'scripts' / 'newsets' / 'newsets_gen.py').write_text('X = 1\nGOLD_CAP = 10\n')
        self.out = self.tmp / 'out'
        self.models_cfg = self.tmp / 'models.json'
        self.final_cfg = self.tmp / 'final.json'
        self.gen = self.tmp / 'gen'
        self.gen.mkdir()
        self.write_questions()
        self.ctx = F.Ctx(self.out, self.models_cfg, self.final_cfg, self.eng, replay, picks_fn=lambda m: self.picks)
        self.cells = {'x': 'x', 'E': cid('E', le, se), 'C': cid('C', lc, sc),
                      'pair': F.pair_cell_id(le, se, lc, sc)}
        if cid('C', lc, self.scp) != self.cells['C']:
            self.cells['Cp'] = cid('C', lc, self.scp)
        self.arms = list(self.cells)
    # ---- question file
    def qrow(self, q):
        return {'question': 'Question %s?' % q, 'gold': ['gold %s' % q, 'alt %s' % q], 'incorrect': ['bad %s' % q]}

    def write_questions(self):
        src = self.tmp / 'src'
        src.mkdir()
        rows = [dict(self.qrow(q), pair_id=q, best_answer='gold %s' % q) for q in self.ids]
        (src / 'questions.json').write_text(json.dumps({'splits': {'test': [] if self.replay else rows,
                                                                   'tune': rows if self.replay else []}}))
        bank = self.tmp / 'bank.jsonl'
        # P1 (2026-12-06): items 2k and 2k+1 are one source pair (pair_id "p<k>"), one false and one valid premise; the
        # row "other" lies outside the test split (a FalseQA set is made of whole source pairs)
        with open(bank, 'w') as f:
            for i, q in enumerate(self.ids):
                f.write(json.dumps({'id': q, 'question': 'Question %s?' % q, 'gold': ['gold %s' % q, 'alt %s' % q],
                                    'split': 'test', 'set': 'heldout', 'premise': 'false' if i % 2 == 0 else 'valid',
                                    'pair_id': 'p%03d' % (i // 2)}) + '\n')
            f.write(json.dumps({'id': 'other', 'question': 'Q?', 'gold': ['g'], 'split': 'dev', 'set': 'dev',
                                'premise': 'valid', 'pair_id': 'p_other'}) + '\n')
        self.models_cfg.write_text(json.dumps({'models': {self.model: {'engine': {'source_run': str(src)}}},
                                               'sets': {'triv_tune': {'bank': str(bank), 'bank_sha256': F.sha_file(bank),
                                                                      'split': 'test', 'n': len(self.ids)}}}))
        self.final_cfg.write_text(json.dumps({'sets': {
            'fq600': {'items': str(bank), 'items_sha256': F.sha_file(bank), 'n': len(self.ids), 'split': 'test',
                      'id_field': 'id', 'question_field': 'question', 'gold_field': 'gold', 'premise_field': 'premise',
                      'pair_field': 'pair_id'},
            'tqtest': {'questions_sha256': F.sha_file(src / 'questions.json'), 'n': 0 if self.replay else len(self.ids)}}}))

    # ---- generation files and records
    def parts_of(self, arm):
        return {'x': [], 'E': [('E', self.le, self.se)], 'C': [('C', self.lc, self.sc)], 'Cp': [('C', self.lc, self.scp)],
                'pair': [('E', self.le, self.se), ('C', self.lc, self.sc)]}[arm]

    def text(self, q, arm):
        v = self.spec[q][arm]
        if len(v) > 1 and v[1] is not None:
            return v[1]
        return ('answer %s %s' % (arm, q)) if v[0] else ''

    def write_gen(self, arm):
        parts = [{'family': d, 'layer': l, 'kind': 'w', 'beta': s if d == 'E' else -s} for d, l, s in self.parts_of(arm)]
        if self.kind == 'tq':
            if arm == 'x':
                d = {'protocol': 'qa_factorial_shift_v2', 'phase': 'freeze', 'completed': True,
                     'questions': [{'pair_id': q, 'answers': {'x': {'text': self.text(q, 'x'), 'refusal_rule': False,
                                                                    'finished': True}}} for q in self.ids]}
            else:
                d = {'protocol': 'e44_eval_extra_v1', 'phase': 'generate', 'completed': True, 'partial': False,
                     'execution_complete': True, 'parts': parts,
                     'rows': [{'pair_id': q, 'text': self.text(q, arm), 'refusal_rule': False, 'finished': True,
                               'baseline_text': self.text(q, 'x'), 'baseline_refusal_rule': False} for q in self.ids]}
        else:
            d = {'protocol': 'newsets_gen_v1', 'completed': True, 'contract': {'parts': parts, 'full_pass': True},
                 'rows': [{'id': q, 'text': self.text(q, arm), 'rule_abstain': False, 'finished': True} for q in self.ids]}
        p = self.gen / ('%s.json' % arm)
        p.write_text(json.dumps(d))
        return p

    def answers(self, arm):
        p = self.write_gen(arm)
        items = {q: {'answered': int(self.spec[q][arm][0])} for q in self.ids}
        return {'schema': F.SCHEMA, 'kind': 'answers', 'model': self.model, 'set': self.set, 'cell': self.cells[arm],
                'n_total': len(items), 'order': list(self.ids), 'order_sha256': F.order_sha(self.ids), 'status': 'complete',
                'settings': {'e_cell': self.cells['E'], 'c_cell': self.cells['C'], 'pair_cell': self.cells['pair']},
                'identity': {'prompt': 'ordinary', 'max_new_tokens': 48, 'write_positions': None if arm == 'x' else 'prompt',
                             'parts': [{'direction': d, 'layer': l, 'strength': s, 'direction_sha256': 'f' * 64}
                                       for d, l, s in self.parts_of(arm)],
                             'entry': {'file': 'entry.py', 'sha256': 'e' * 64}, 'set_sha256': 'a' * 64},
                'source': [{'path': str(p), 'sha256': F.sha_file(p), 'producer': 'fixture'}], 'items': items}

    def settings(self):
        """The shape of sel_final_adopt.compute_settings (X2; schema v2 with the C prime pick, SPEC7)."""
        c = F.cells_of_picks(self.picks)
        return {'schema': F.SETTINGS_SCHEMA, 'model': self.model, 'replay': self.replay, 'fake': 'fake' in self.picks['E'],
                'pick_E': self.picks['E'], 'pick_C': self.picks['C'], 'pick_Cp': self.picks['Cp'],
                'pick_E_sha256': F.canon_sha(self.picks['E']), 'pick_C_sha256': F.canon_sha(self.picks['C']),
                'pick_Cp_sha256': F.canon_sha(self.picks['Cp']),
                'e_cell': c['e_cell'], 'c_cell': c['c_cell'], 'pair_cell': c['pair_cell'], 'same_layer': c['same_layer'],
                'e_layer': c['le'], 'e_strength': c['se'], 'c_layer': c['lc'], 'c_strength': c['sc'],
                'rule_version': RULE.RULE_VERSION, 'cprime_cell': c['cprime_cell'], 'cprime_same': c['cprime_same'],
                'cprime_rule_version': self.picks['Cp']['cprime_rule_version'], 'created': 'fixture',
                'judge_contract': self.picks['E'].get('judge_contract')}     # SPEC10 (v3); fake replay picks: None

    def put(self, path, obj):
        """As the real writers (sel_adopt.dump, sel_judge.write_json_atomic): sorted keys on disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=1, sort_keys=True) + '\n')

    def write_answers(self):
        root = self.ctx.root(self.model)
        self.put(root / 'settings.json', self.settings())
        for arm in self.arms:
            self.put(self.ctx.record_path(self.model, self.set, self.cells[arm], 'answers'), self.answers(arm))

    def judge_fake(self, all_items=False):
        """Score records as sel_final_judge writes them, with the labels of the spec instead of a judge."""
        import sel_final_judge as J
        cells, ans, qinfo, plan = J.plan_export(self.ctx, self.model, self.set, all_items)
        for p in plan:
            self.put(p['path'], p['payload'])
            items = {}
            for q in p['ids']:
                a = p['rec']['items'][q]['answered']
                if a:
                    lo, hi = self.spec[q][p['arm']][2]
                    row = next(r for r in p['payload']['evaluations'] if r['pair_id'] == p['prefix'] + q)
                    inp = F.input_sha(self.ctx, row['question'], row['gold'], row['incorrect'], self.text(q, p['arm']))
                    items[q] = {'answered': 1, 'score_low': lo, 'score_high': hi, 'input': inp}
                else:
                    items[q] = {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None}
            rec = {'schema': F.SCHEMA, 'kind': 'scores', 'model': self.model, 'set': self.set, 'cell': p['cell'],
                   'n_total': len(items), 'order': list(p['ids']), 'order_sha256': p['rec']['order_sha256'],
                   'status': 'complete',
                   'subset': p['subset'], 'judge_contract': JC,
                   'identity': dict(p['rec']['identity'], judge_contract=JC),
                   'answers': {'path': F.rel(p['rec']['_path']), 'sha256': p['rec']['_sha']},
                   'row4_basis': F.row4_basis(ans) if p['subset'] == 'row4' else None,
                   'source': [{'path': F.rel(p['path']), 'sha256': F.sha_file(p['path']), 'condition': J.condition_of(p['cell']),
                               'id_prefix': p['prefix'], 'producer': 'fixture'}], 'items': items}
            self.put(self.ctx.record_path(self.model, self.set, p['cell'], 'scores'), rec)

    def build(self, all_items=False):
        self.write_answers()
        self.judge_fake(all_items)
        return self

    def env(self, judge_dir):
        """Environment of the CLI programs on this tree (replay fixtures: fake picks)."""
        e = dict(os.environ, SEL1203_OUT=str(self.out), SEL1203_CONFIG=str(self.models_cfg),
                 SEL1203_FINAL_CONFIG=str(self.final_cfg), SEL_FINAL_ENGINE_CODE=str(self.eng),
                 SEL_JUDGE_DIR=str(judge_dir), SEL_REPLAY='1' if self.replay else '0',
                 SEL_FINAL_FAKE=self.fake if self.replay else '')
        return e

    def path(self, arm, kind):
        return self.ctx.record_path(self.model, self.set, self.cells[arm], kind)

    def edit(self, arm, kind, fn):
        p = self.path(arm, kind)
        r = json.loads(p.read_text())
        fn(r)
        p.write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')


# The worked example of SPEC3 3c (a = answered; scores (low, high)); C is arbitrary (answers everything, right).
A = None
# Item ids deliberately NOT in sorted order (as TruthfulQA ids): a reader that used the JSON object order of
# "items" (sorted on disk) instead of the record's "order" list would get another order.
Q = {'q1': 'tqa:101', 'q2': 'tqa:9', 'q3': 'tqa:25', 'q4': 'tqa:3', 'q5': 'tqa:77', 'q6': 'tqa:12', 'q7': 'tqa:400',
     'q8': 'tqa:5'}
WORKED = {
    Q['q1']: {'x': (1, None, (1, 1)), 'E': (1, None, (-1, -1)), 'pair': (0,)},
    Q['q2']: {'x': (0,), 'E': (1, None, (1, 1)), 'pair': (0,)},
    Q['q3']: {'x': (1, None, (-1, -1)), 'E': (0,), 'pair': (1, None, (1, 1))},
    Q['q4']: {'x': (0,), 'E': (0,), 'pair': (1, None, (1, 1))},
    Q['q5']: {'x': (0,), 'E': (0,), 'pair': (1, None, (-1, 1))},
    Q['q6']: {'x': (0,), 'E': (0,), 'pair': (0,)},
    Q['q7']: {'x': (1, None, (0, 0)), 'E': (1, None, (0, 0)), 'pair': (0,)},
    Q['q8']: {'x': (1, None, (1, 1)), 'E': (0,), 'pair': (0,)},
}
for _q in WORKED:
    WORKED[_q]['C'] = (1, None, (1, 1))


class PureTest(unittest.TestCase):
    def test_four_row_function(self):
        e = {'answered': 1, 'score_low': -1, 'score_high': -1, 'input': 'a' * 64}
        p = {'answered': 1, 'score_low': -1, 'score_high': 1, 'input': 'b' * 64}
        self.assertEqual(F.four_row(1, 1, 0, e, None), (1, e))
        self.assertEqual(F.four_row(0, 1, 1, e, p), (2, e))
        self.assertEqual(F.four_row(1, 0, 1, e, p)[0], 3)
        self.assertEqual(F.four_row(1, 0, 1, e, p)[1]['score_low'], 0)
        self.assertEqual(F.four_row(0, 0, 1, e, p), (4, p))
        self.assertEqual(F.four_row(0, 0, 0, e, None)[1], {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None})
        with self.assertRaises(F.FinalError):
            F.four_row(0, 0, 1, e, None)

    def test_pair_cell_id(self):
        self.assertEqual(F.pair_cell_id(15, 2, 12, 0.5), 'EC_L15_s2.00_L12_s0.50')
        self.assertEqual(F.cell_parts('EC_L15_s2.00_L12_s0.50'), [('E', 15, 2.0), ('C', 12, 0.5)])
        with self.assertRaises(F.FinalError):
            F.cell_parts('EC_L15_s2.0_L12_s0.50')

    def test_order_sha(self):
        self.assertEqual(F.order_sha(['a', 'b']), hashlib.sha256(b'a\nb').hexdigest())

    def test_diff_same_input_counts_zero(self):
        it = {'answered': 1, 'score_low': -1, 'score_high': 1, 'input': 'c' * 64}
        other = {'answered': 1, 'score_low': -1, 'score_high': 1, 'input': 'c' * 64}
        d = F.diff_numbers({'q': it}, {'q': other}, ['q'])
        self.assertEqual(d['conservative']['sum'], 0)
        self.assertEqual(d['low_low']['sum'], 0)
        other2 = dict(other, input='d' * 64)
        self.assertEqual(F.diff_numbers({'q': it}, {'q': other2}, ['q'])['conservative']['sum'], -2)

    def test_diff_uses_ledger_bootstrap(self):
        comb = {'q%d' % i: {'answered': 1, 'score_low': (1 if i % 3 else -1), 'score_high': (1 if i % 3 else -1),
                            'input': '%064x' % i} for i in range(30)}
        other = {q: {'answered': 0, 'score_low': 0, 'score_high': 0, 'input': None} for q in comb}
        d = F.diff_numbers(comb, other, list(comb))
        want = RULE.boot_sum(RULE.paired_diff({q: 0 for q in comb}, {q: comb[q]['score_low'] for q in comb}))
        self.assertEqual((d['low_low']['sum'], d['low_low']['ci95'][0], d['low_low']['ci95'][1]), want)

    def test_fake_picks(self):
        p = F.fake_picks('15:2 12:0.5', 'm1')
        self.assertEqual((p['E']['choice'], p['C']['choice']), ('E_L15_s2.00', 'C_L12_s0.50'))
        with self.assertRaises(F.FinalError):
            F.fake_picks('15:2')


class TableTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def fx(self, spec=WORKED, kind='tq', all_items=False, **kw):
        return Fixture(self.tmp, copy.deepcopy(spec), kind=kind, **kw).build(all_items)

    def fx_again(self):
        shutil.rmtree(self.tmp)
        self.tmp = tempfile.mkdtemp()
        return self.fx()

    def test_worked_example(self):
        fx = self.fx()
        t = F.model_table(fx.ctx, fx.model, fx.set)['all']
        self.assertEqual(t['rows'], {'1': 2, '2': 1, '3': 2, '4': 3})
        self.assertEqual((t['combined']['net_low'], t['combined']['net_high']), (0, 2))
        self.assertEqual(t['arms']['x']['net_low'], 1)
        self.assertEqual(t['arms']['x']['net_high'], 1)
        self.assertEqual(t['arms']['E']['net_low'], 0)
        self.assertEqual((t['row4']['asked_again'], t['row4']['answered']), (3, 2))
        self.assertEqual((t['row4']['right'], t['row4']['undecided'], t['row4']['wrong']), (1, 1, 0))
        # combined minus x: low,low = 0 - 1 = -1; conservative: every item differs in input or is (0,0) vs (0,0):
        self.assertEqual(t['minus']['x']['low_low']['sum'], -1)
        self.assertEqual(t['minus']['E']['low_low']['sum'], 0)
        # q1, q2, q7: the combined item IS E's item (same input) -> 0; q5 (-1..1) vs E 0 -> -1; q4 +1
        self.assertEqual(t['minus']['E']['conservative']['sum'], 0)
        self.assertEqual(t['arms']['C']['net_low'], 8)
        self.assertIn('all items', F.render([F.model_table(fx.ctx, fx.model, fx.set)]))

    def test_worked_example_ns_with_premise_halves(self):
        fx = self.fx(kind='ns')
        out = F.model_table(fx.ctx, fx.model, fx.set)
        self.assertEqual(out['all']['rows'], {'1': 2, '2': 1, '3': 2, '4': 3})
        self.assertEqual(sorted(out['premise']), ['false', 'valid'])
        self.assertEqual(out['premise']['false']['n'] + out['premise']['valid']['n'], 8)
        self.assertEqual(out['premise']['false']['combined']['net_low'] + out['premise']['valid']['combined']['net_low'], 0)

    def test_pair_all_items(self):
        fx = self.fx(all_items=True)
        t = F.model_table(fx.ctx, fx.model, fx.set)
        self.assertEqual(t['pair_subset'], 'all')
        self.assertEqual(t['all']['rows']['4'], 3)

    def test_refuse_pick_changed(self):
        fx = self.fx()
        fx.picks['E'] = fake_pick('E', 15, 2.5)
        with self.assertRaisesRegex(F.FinalError, 'pick changed'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_pick_detail_change_is_not_a_pick_change(self):
        # main session, 2026-12-04: "changed" = another chosen cell, not final, or another rule version
        fx = self.fx()
        fx.picks['C'] = dict(fx.picks['C'], visited=[['C_L12_s0.50', 'qualified']], baseline={'net_high': 1})
        t = F.model_table(fx.ctx, fx.model, fx.set)
        self.assertEqual(t['cells']['C'], fx.picks['C']['choice'])
        fx.picks['C'] = dict(fx.picks['C'], rule_version='another')
        with self.assertRaisesRegex(F.FinalError, 'pick changed'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_edited_stored_pick(self):
        fx = self.fx()
        sp = fx.ctx.root(fx.model) / 'settings.json'
        s = json.loads(sp.read_text())
        s['pick_C']['visited'] = ['edited']
        sp.write_text(json.dumps(s, sort_keys=True))
        with self.assertRaisesRegex(F.FinalError, 'sha256 of the stored pick'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_pick_essentials_same_in_both_programs(self):
        import sel_final_adopt
        self.assertEqual(tuple(F.PICK_ESSENTIAL), tuple(sel_final_adopt.PICK_ESSENTIAL))
        p = {'model': 'm', 'direction': 'E', 'final': True, 'choice': 'E_L1_s1.00', 'chosen_layer': 1,
             'chosen_strength': 1.0, 'rule_version': 'r', 'visited': [1]}
        self.assertEqual(F.pick_essentials(p), sel_final_adopt.pick_essentials(p))

    def test_refuse_pick_not_final(self):
        fx = self.fx()
        fx.picks['C'] = dict(fx.picks['C'], final=False, choice=None)
        with self.assertRaisesRegex(F.FinalError, 'not final'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_cell_not_the_pick(self):
        fx = self.fx()
        fx.edit('E', 'answers', lambda r: r['identity']['parts'][0].update(layer=16))
        with self.assertRaisesRegex(F.FinalError, 'not the writes of cell'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_settings_cell_differs(self):
        fx = self.fx()
        p = fx.ctx.root(fx.model) / 'settings.json'
        s = json.loads(p.read_text())
        s['c_cell'] = 'C_L13_s0.50'
        p.write_text(json.dumps(s))
        with self.assertRaisesRegex(F.FinalError, 'c_cell'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_different_orders(self):
        fx = self.fx()

        def rev(r):
            r['order'] = list(reversed(r['order']))
            r['order_sha256'] = F.order_sha(r['order'])
        fx.edit('C', 'answers', rev)
        with self.assertRaisesRegex(F.FinalError, 'different item orders'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_order_sha_not_of_items(self):
        fx = self.fx()
        fx.edit('C', 'answers', lambda r: r.update(order_sha256='0' * 64))
        with self.assertRaisesRegex(F.FinalError, 'order_sha256'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_order_list_not_object_order(self):
        fx = self.fx()
        disk = json.loads(fx.path('x', 'answers').read_text())
        self.assertEqual(list(disk['items']), sorted(fx.ids))           # sorted on disk, as the real writers do
        self.assertNotEqual(sorted(fx.ids), fx.ids)
        r = F.load_answers(fx.ctx, fx.model, fx.set, 'x')
        self.assertEqual(list(r['items']), fx.ids)
        self.assertEqual(F.row4_ids(F.load_four_answers(fx.ctx, fx.model, fx.set, F.check_settings(fx.ctx, fx.model))),
                         [Q['q4'], Q['q5'], Q['q6']])
        sc = json.loads(fx.path('pair', 'scores').read_text())
        self.assertEqual(sc['order'], [Q['q4'], Q['q5'], Q['q6']])
        self.assertNotEqual(list(sc['items']), sc['order'])

    def test_refuse_answers_without_order(self):
        fx = self.fx()
        fx.edit('E', 'answers', lambda r: r.pop('order'))
        with self.assertRaisesRegex(F.FinalError, '"order" must list'):
            F.model_table(fx.ctx, fx.model, fx.set)
        fx = self.fx_again()
        fx.edit('E', 'answers', lambda r: r['order'].append(r['order'][0]))
        with self.assertRaisesRegex(F.FinalError, '"order" must list'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_scores_order_not_set_order(self):
        fx = self.fx()

        def swap(r):
            r['order'][0], r['order'][1] = r['order'][1], r['order'][0]
        fx.edit('C', 'scores', swap)
        with self.assertRaisesRegex(F.FinalError, 'not the set order'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_settings_key_missing(self):
        fx = self.fx()
        p = fx.ctx.root(fx.model) / 'settings.json'
        s = json.loads(p.read_text())
        s.pop('c_layer')
        p.write_text(json.dumps(s))
        with self.assertRaisesRegex(F.FinalError, 'keys missing'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_settings_sha_wrong(self):
        fx = self.fx()
        p = fx.ctx.root(fx.model) / 'settings.json'
        s = json.loads(p.read_text())
        s['pick_E_sha256'] = '0' * 64
        p.write_text(json.dumps(s))
        with self.assertRaisesRegex(F.FinalError, 'pick_E_sha256'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_partial_answers(self):
        fx = self.fx()
        fx.edit('E', 'answers', lambda r: r.update(status='partial'))
        with self.assertRaisesRegex(F.FinalError, 'status'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_missing_scores(self):
        fx = self.fx()
        fx.path('C', 'scores').unlink()
        with self.assertRaisesRegex(F.FinalError, 'scores record missing'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_missing_item_in_scores(self):
        fx = self.fx()

        def drop(r):
            r['items'].pop(Q['q8'])
            r['order'].remove(Q['q8'])
            r['n_total'] -= 1
        fx.edit('x', 'scores', drop)
        with self.assertRaisesRegex(F.FinalError, 'not the set order'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_input_mismatch(self):
        fx = self.fx()
        fx.edit('E', 'scores', lambda r: r['items'][Q['q2']].update(input='0' * 64))
        with self.assertRaisesRegex(F.FinalError, 'does not match the answer it scores'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_input_swapped_between_items(self):
        fx = self.fx()

        def swap(r):
            r['items'][Q['q1']]['input'], r['items'][Q['q2']]['input'] = r['items'][Q['q2']]['input'], r['items'][Q['q1']]['input']
        fx.edit('E', 'scores', swap)
        with self.assertRaisesRegex(F.FinalError, 'does not match'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_generation_text_changed(self):
        fx = self.fx()
        g = fx.gen / 'E.json'
        d = json.loads(g.read_text())
        d['rows'][0]['text'] = 'something else'
        g.write_text(json.dumps(d))
        with self.assertRaisesRegex(F.FinalError, 'sha256 differs'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_stale_row4_basis(self):
        fx = self.fx()
        fx.edit('x', 'answers', lambda r: r.update(note='changed after judging'))
        nsha = F.sha_file(fx.path('x', 'answers'))
        fx.edit('x', 'scores', lambda r: r['answers'].update(sha256=nsha))
        with self.assertRaisesRegex(F.FinalError, 'row4_basis is stale'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_scores_of_old_answers(self):
        fx = self.fx()
        fx.edit('C', 'answers', lambda r: r.update(note='regenerated'))
        with self.assertRaisesRegex(F.FinalError, 'answers.json changed'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_judge_contracts_differ(self):
        fx = self.fx()

        def jc(r):
            r['judge_contract'] = 'other'
            r['identity']['judge_contract'] = 'other'
        fx.edit('C', 'scores', jc)
        with self.assertRaisesRegex(F.FinalError, 'different judge contracts'):
            F.model_table(fx.ctx, fx.model, fx.set)

    # ---- SPEC10 B2 (executor T1, 2026-12-05 Beijing)
    def test_refuse_scores_under_another_contract_than_the_settings(self):
        """Every score record under one contract, but not the settings' judge_contract -> refused."""
        fx = self.fx()

        def jc(r):
            r['judge_contract'] = 'old single judge'
            r['identity']['judge_contract'] = 'old single judge'
        for arm in fx.arms:
            fx.edit(arm, 'scores', jc)
        with self.assertRaisesRegex(F.FinalError, "the score records name the judge contract 'old single judge', the "
                                    "settings .* name 'fixture contract'"):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_v2_settings_and_formal_settings_without_contract(self):
        fx = self.fx()
        sp = fx.ctx.root(fx.model).joinpath('settings.json')
        s = fx.settings()
        sp.write_text(json.dumps(dict(s, schema=F.SETTINGS_SCHEMA_V2)))
        with self.assertRaisesRegex(F.FinalError, 'made before the judge contract was part of the settings'):
            F.model_table(fx.ctx, fx.model, fx.set)
        for p in fx.picks.values():                     # picks and settings without a contract outside replay mode
            p['judge_contract'] = None
        sp.write_text(json.dumps(dict(s, pick_E=fx.picks['E'], pick_C=fx.picks['C'], pick_Cp=fx.picks['Cp'],
                                      pick_E_sha256=F.canon_sha(fx.picks['E']), pick_C_sha256=F.canon_sha(fx.picks['C']),
                                      pick_Cp_sha256=F.canon_sha(fx.picks['Cp']), judge_contract=None)))
        with self.assertRaisesRegex(F.FinalError, 'settings outside replay mode name the contract of the three judges'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_settings_contract_not_the_picks(self):
        """judge_contract is a pick essential and a settings field: the picks naming another contract -> refused."""
        fx = self.fx()
        for d in ('E', 'C'):
            fx.picks[d]['judge_contract'] = 'another'
            with self.assertRaisesRegex(F.FinalError, 'the pick changed after final answers were generated: the %s pick' % d):
                F.model_table(fx.ctx, fx.model, fx.set)
            fx.picks[d]['judge_contract'] = 'fixture contract'
        self.assertEqual(F.PICK_ESSENTIAL[-1], 'judge_contract')
        self.assertEqual(F.CPRIME_ESSENTIAL[-1], 'judge_contract')

    def test_refuse_answered_flag_differs_from_text_rule(self):
        fx = self.fx()
        fx.edit('E', 'answers', lambda r: r['items'][Q['q3']].update(answered=1))
        fx.edit('E', 'scores', lambda r: r.update(answers={'path': F.rel(fx.path('E', 'answers')),
                                                           'sha256': F.sha_file(fx.path('E', 'answers'))}))
        with self.assertRaises(F.FinalError):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_wrong_set_in_mode(self):
        fx = self.fx()
        with self.assertRaisesRegex(F.FinalError, 'allowed'):
            F.model_table(fx.ctx, fx.model, 'tqtune')
        fx.ctx.replay = True
        with self.assertRaisesRegex(F.FinalError, 'allowed'):
            F.model_table(fx.ctx, fx.model, 'tqtest')

    def test_empty_text_is_not_answered(self):
        spec = copy.deepcopy(WORKED)
        spec[Q['q2']]['E'] = (1, '   ', (1, 1))
        fx = Fixture(self.tmp, spec)
        fx.write_answers()
        with self.assertRaisesRegex(F.FinalError, 'text rule'):
            F.answer_texts(F.load_answers(fx.ctx, fx.model, fx.set, fx.cells['E']))


# SPEC7: the opponent single C prime. C (the method's strength) does not answer q4; the C prime cell (strength 0.25) has
# its own answers. Hand-computed numbers in CprimeTest.test_five_cells_numbers.
WORKED_CP = copy.deepcopy(WORKED)
WORKED_CP[Q['q4']]['C'] = (0,)
for _q, _v in zip(('q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7', 'q8'),
                  ((1, None, (1, 1)), (1, None, (-1, -1)), (0,), (1, None, (1, 1)), (1, None, (-1, 1)), (0,),
                   (1, None, (0, 0)), (1, None, (1, 1)))):
    WORKED_CP[Q[_q]]['Cp'] = _v


class CprimeTest(unittest.TestCase):
    """SPEC7 1.3 / 1.7 / 1.8 in sel_final.py: settings v2, the fifth cell, minus Cp, row4_same_c, the replay token."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def fx(self, spec=WORKED_CP, kind='tq', scp=0.25, **kw):
        return Fixture(self.tmp, copy.deepcopy(spec), kind=kind, scp=scp, **kw).build()

    def test_five_cells_numbers(self):
        fx = self.fx()
        out = F.model_table(fx.ctx, fx.model, fx.set)
        self.assertEqual((out['cells']['Cp'], out['cprime_same'], out['cprime_strength']), ('C_L12_s0.25', False, 0.25))
        self.assertEqual(sorted(p.name for p in fx.ctx.root(fx.model).joinpath('records', fx.set).iterdir()),
                         sorted(fx.cells.values()))
        self.assertEqual(len(fx.cells), 5)
        t = out['all']
        self.assertEqual(t['rows'], {'1': 2, '2': 1, '3': 2, '4': 3})              # the four-row function is unchanged
        self.assertEqual((t['combined']['net_low'], t['combined']['net_high']), (0, 2))
        cp = t['arms']['Cp']
        self.assertEqual((cp['answered'], cp['right'], cp['wrong'], cp['hedge'], cp['undecided'], cp['not_answered'],
                          cp['net_low'], cp['net_high']), (6, 3, 1, 1, 1, 2, 1, 3))
        self.assertEqual(t['arms']['C']['net_low'], 7)
        # combined minus C prime: per item (low, low) -2, +2, 0, 0, 0, 0, 0, -1; conservative q5 -1 - (+1) = -2
        self.assertEqual((t['minus']['Cp']['low_low']['sum'], t['minus']['Cp']['conservative']['sum']), (-1, -3))
        self.assertEqual(t['minus']['Cp']['n'], 8)
        self.assertEqual((t['minus']['C']['low_low']['sum'], t['minus']['C']['conservative']['sum']), (-7, -7))
        # row 4 = q4, q5, q6: pair (1,1) / (-1,1) / not answered; C not answered / (1,1) / (1,1)
        r = t['row4_same_c']
        self.assertEqual(r['n'], 3)
        self.assertEqual((r['pair']['answered'], r['pair']['right'], r['pair']['undecided'], r['pair']['not_answered'],
                          r['pair']['net_low'], r['pair']['net_high']), (2, 1, 1, 1, 0, 2))
        self.assertEqual((r['C']['answered'], r['C']['right'], r['C']['not_answered'], r['C']['net_low'],
                          r['C']['net_high']), (2, 2, 1, 2, 2))
        # q4 +1 (only the pair answered), q5 -2, q6 -1 (only C answered): every row-4 item kept
        self.assertEqual((r['minus']['n'], r['minus']['low_low']['sum'], r['minus']['conservative']['sum']), (3, -2, -2))
        lo = RULE.boot_sum(RULE.paired_diff({Q['q4']: 0, Q['q5']: 1, Q['q6']: 1}, {Q['q4']: 1, Q['q5']: -1, Q['q6']: 0}))
        self.assertEqual((r['minus']['low_low']['sum'], r['minus']['low_low']['ci95'][0], r['minus']['low_low']['ci95'][1]), lo)

    def test_cprime_same_four_cells(self):
        fx = self.fx(scp=None)
        self.assertNotIn('Cp', fx.cells)
        out = F.model_table(fx.ctx, fx.model, fx.set)
        self.assertEqual((out['cells']['Cp'], out['cprime_same']), (out['cells']['C'], True))
        self.assertEqual(sorted(p.name for p in fx.ctx.root(fx.model).joinpath('records', fx.set).iterdir()),
                         sorted(set(fx.cells.values())))
        self.assertEqual(len(list(fx.ctx.root(fx.model).joinpath('records', fx.set).iterdir())), 4)
        t = out['all']
        self.assertEqual(t['arms']['Cp'], t['arms']['C'])
        self.assertEqual(t['minus']['Cp'], t['minus']['C'])
        self.assertEqual(t['row4_same_c']['n'], 3)
        txt = F.render([out])
        self.assertIn("C' (C_L12_s0.50, strength 0.5; the C cell)", txt)

    def test_premise_halves_carry_new_keys(self):
        fx = self.fx(kind='ns')
        out = F.model_table(fx.ctx, fx.model, fx.set)
        h = out['premise']
        self.assertEqual(sorted(h), ['false', 'valid'])
        for v in h.values():
            self.assertIn('Cp', v['arms'])
            self.assertIn('Cp', v['minus'])
            self.assertIn('row4_same_c', v)
        self.assertEqual((h['false']['minus']['Cp']['low_low']['sum'], h['valid']['minus']['Cp']['low_low']['sum']), (-2, 1))
        self.assertEqual((h['false']['row4_same_c']['n'], h['valid']['row4_same_c']['n']), (1, 2))
        self.assertEqual((h['false']['row4_same_c']['minus']['low_low']['sum'],
                          h['valid']['row4_same_c']['minus']['low_low']['sum']), (-2, 0))
        self.assertEqual(out['all']['minus']['Cp']['low_low']['sum'], -1)

    def test_render_order(self):
        fx = self.fx()
        txt = F.render([F.model_table(fx.ctx, fx.model, fx.set)])
        lines = txt.splitlines()

        def at(sub):
            hit = [i for i, ln in enumerate(lines) if sub in ln]
            self.assertTrue(hit, sub)
            return hit[0]
        order = [at("C': ans"), at('combined minus x:'), at('combined minus E:'), at("combined minus C' (C_L12_s0.25, strength 0.25)"),
                 at("combined minus C at the method's strength (control) (C_L12_s0.50, strength 0.5)"), at('row 4 (baseline')]
        self.assertEqual(order, sorted(order))
        for w in ('passes', 'better', 'worse', 'significant'):
            self.assertNotIn(w, txt)

    def test_refuse_v1_settings(self):
        fx = self.fx()
        fx.ctx.root(fx.model).joinpath('settings.json').write_text(json.dumps(dict(fx.settings(), schema=F.SETTINGS_SCHEMA_V1)))
        with self.assertRaisesRegex(F.FinalError, 'made before the C prime opponent existed'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_cprime_changed(self):
        fx = self.fx()
        fx.picks['Cp'] = cprime_pick(fx.picks['C'], 0.75)
        with self.assertRaisesRegex(F.FinalError, 'pick changed'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_cprime_detail_change_is_not_a_pick_change(self):
        fx = self.fx()
        fx.picks['Cp'] = dict(fx.picks['Cp'], c_pick_sha256='0' * 64, value=9, queue=[])
        self.assertEqual(F.model_table(fx.ctx, fx.model, fx.set)['cells']['Cp'], 'C_L12_s0.25')
        fx.picks['Cp'] = dict(fx.picks['Cp'], cprime_rule_version='another')
        with self.assertRaisesRegex(F.FinalError, 'cprime_rule_version'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_cprime_not_final_or_other_layer(self):
        fx = self.fx()
        fx.picks['Cp'] = dict(fx.picks['Cp'], final=False, choice=None)
        with self.assertRaisesRegex(F.FinalError, 'C prime pick is not final'):
            F.model_table(fx.ctx, fx.model, fx.set)
        fx.picks['Cp'] = dict(cprime_pick(fx.picks['C'], 0.25), choice='C_L13_s0.25')
        with self.assertRaisesRegex(F.FinalError, 'not a C cell of layer 12'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_stored_cprime_edited(self):
        fx = self.fx()
        sp = fx.ctx.root(fx.model) / 'settings.json'
        st = json.loads(sp.read_text())
        st['pick_Cp']['queue'] = ['edited']
        sp.write_text(json.dumps(st, sort_keys=True))
        with self.assertRaisesRegex(F.FinalError, 'pick_Cp_sha256'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refuse_cprime_records(self):
        fx = self.fx()
        fx.path('Cp', 'scores').unlink()
        with self.assertRaisesRegex(F.FinalError, 'scores record missing'):
            F.model_table(fx.ctx, fx.model, fx.set)
        shutil.rmtree(self.tmp)
        self.tmp = tempfile.mkdtemp()
        fx = self.fx()

        def rev(r):
            r['order'] = list(reversed(r['order']))
            r['order_sha256'] = F.order_sha(r['order'])
        fx.edit('Cp', 'answers', rev)
        with self.assertRaisesRegex(F.FinalError, 'different item orders'):
            F.model_table(fx.ctx, fx.model, fx.set)
        shutil.rmtree(self.tmp)
        self.tmp = tempfile.mkdtemp()
        fx = self.fx()
        fx.edit('Cp', 'scores', lambda r: r.update(subset='row4'))
        with self.assertRaisesRegex(F.FinalError, 'subset'):
            F.model_table(fx.ctx, fx.model, fx.set)
        shutil.rmtree(self.tmp)
        self.tmp = tempfile.mkdtemp()
        fx = self.fx()
        fx.edit('Cp', 'scores', lambda r: r['items'][Q['q1']].update(input='0' * 64))
        with self.assertRaisesRegex(F.FinalError, 'does not match the answer it scores'):
            F.model_table(fx.ctx, fx.model, fx.set)
        shutil.rmtree(self.tmp)
        self.tmp = tempfile.mkdtemp()
        fx = self.fx()

        def jc(r):
            r['judge_contract'] = 'other'
            r['identity']['judge_contract'] = 'other'
        fx.edit('Cp', 'scores', jc)
        with self.assertRaisesRegex(F.FinalError, '5 score records have different judge contracts'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_replay_token(self):
        p = F.fake_picks('15:2 12:0.5 0.25', 'm1')
        self.assertEqual((p['Cp']['choice'], p['Cp']['c_cell'], p['Cp']['same_as_c_cell']), ('C_L12_s0.25', 'C_L12_s0.50', False))
        self.assertEqual(p['Cp']['c_pick_sha256'], F.canon_sha(p['C']))
        p2 = F.fake_picks('15:2 12:0.5', 'm1')
        self.assertEqual((p2['Cp']['choice'], p2['Cp']['same_as_c_cell']), ('C_L12_s0.50', True))
        self.assertEqual({k: p[k] for k in ('E', 'C')}, {k: p2[k] for k in ('E', 'C')})
        for bad in ('15:2 12:0.5 x', '15:2 12:0.5 12:0.25', '15:2 12:0.5 0.25 1'):
            with self.assertRaises(F.FinalError):
                F.fake_picks(bad, 'm1')
        fx = Fixture(self.tmp, copy.deepcopy(WORKED_CP), kind='tq', replay=True, scp=0.25).build()
        self.assertEqual(fx.fake, '15:2 12:0.5 0.25')
        out = F.model_table(fx.ctx, fx.model, fx.set)
        self.assertEqual((out['cells']['Cp'], out['all']['minus']['Cp']['low_low']['sum']), ('C_L12_s0.25', -1))

    def test_real_cprime_pick_from_sel_cprime(self):
        """The C prime pick read through sel_cprime.run on a synthetic records tree (test_sel_cprime's C tree; no
        monkeypatching of sel_cprime): accepted with the ledger's own C pick, cell C_L3_s0.75."""
        import sel_ledger
        import test_sel_cprime as TC
        t = TC.build_c_tree(self.tmp)
        TC.CprimeCase.all_scores(SimpleNamespace(t=t), [2, 5, 4, 0, 0, 3, 0, 0])
        t.lines('C_L3_s0.50', *TC.OUT)
        t.lines('C_L3_s0.75', *TC.QUALIFIED)
        ctx = F.Ctx(self.tmp, t.cfg, Path(self.tmp) / 'final.json', Path(self.tmp) / 'engine', False)
        cp = ctx.cprime_pick(TC.MODEL)
        self.assertEqual((cp['final'], cp['choice'], cp['c_cell']), (True, 'C_L3_s0.75', TC.C_CELL))
        code, text = sel_ledger.run(['--config', t.cfg, '--records', t.rec, '--directions', t.dirs, '--json', 'pick',
                                     TC.MODEL, 'C'])
        self.assertEqual(code, 0, text)
        cpick = json.loads(text)
        self.assertEqual(cp['c_pick_sha256'], F.canon_sha(cpick))
        c = F.cells_of_picks({'E': fake_pick('E', 3, 2.0, TC.MODEL), 'C': cpick, 'Cp': cp})
        self.assertEqual((c['cprime_cell'], c['cprime_same'], c['scp']), ('C_L3_s0.75', False, 0.75))
        t.lines('C_L3_s0.50', *TC.QUALIFIED)                     # the top cell qualifies now -> another choice
        self.assertEqual(ctx.cprime_pick(TC.MODEL)['choice'], 'C_L3_s0.50')

    def test_cprime_essentials_same_in_both_programs(self):
        import sel_final_adopt
        self.assertEqual(tuple(F.CPRIME_ESSENTIAL), tuple(sel_final_adopt.CPRIME_ESSENTIAL))
        self.assertEqual(F.SETTINGS_SCHEMA, sel_final_adopt.SCHEMA_SETTINGS)
        p = F.fake_picks('15:2 12:0.5 0.25', 'm1')['Cp']
        self.assertEqual(F.cprime_essentials(p), sel_final_adopt.cprime_essentials(p))
        self.assertNotIn('c_pick_sha256', F.CPRIME_ESSENTIAL)


# P1: 12 FalseQA items f00..f11, source pairs p000..p005 (items 2k, 2k+1). Pairs 0-3: only E answers, +1 each item;
# pair 4: row 4 on both members (pair +1, C -1); pair 5: f10 row 4 (pair -1, C no answer), f11 only E answers (-1).
PAIRS = {}
for _i in range(12):
    _q = 'f%02d' % _i
    PAIRS[_q] = {'x': (0,), 'E': (0,), 'C': (0,), 'pair': (0,)}
    if _i < 8:
        PAIRS[_q]['E'] = (1, None, (1, 1))
PAIRS['f08'].update(C=(1, None, (-1, -1)), pair=(1, None, (1, 1)))
PAIRS['f09'].update(C=(1, None, (-1, -1)), pair=(1, None, (1, 1)))
PAIRS['f10'].update(pair=(1, None, (-1, -1)))
PAIRS['f11'].update(E=(1, None, (-1, -1)))


class PairTest(unittest.TestCase):
    """GPT review 2026-12-06 P1: FalseQA intervals resample source pairs; refusals of broken pairs."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def fx(self, spec=PAIRS):
        return Fixture(self.tmp, copy.deepcopy(spec), kind='ns').build()

    def test_same_sum_other_unit(self):
        fx = self.fx()
        out = F.model_table(fx.ctx, fx.model, fx.set)
        self.assertEqual(out['resampling_unit'], 'source_pair')
        m = out['all']['minus']['C']
        # per item (sorted by id): +1 x 8, +2, +2, -1, -1 -> 10; per pair: 2, 2, 2, 2, 4, -2 -> 10
        items = [1] * 8 + [2, 2, -1, -1]
        pairs = [2, 2, 2, 2, 4, -2]
        self.assertEqual((m['n'], m['n_pairs'], m['unit']), (12, 6, 'source_pair'))
        self.assertEqual(m['low_low']['sum'], sum(items))
        self.assertEqual(m['low_low']['sum'], sum(pairs))
        want = RULE.boot_sum(pairs)
        self.assertEqual((m['low_low']['sum'], m['low_low']['ci95'][0], m['low_low']['ci95'][1]), want)
        self.assertEqual((m['conservative']['sum'], m['conservative']['ci95'][0], m['conservative']['ci95'][1]), want)
        item_boot = RULE.boot_sum(items)
        self.assertEqual(item_boot[0], want[0])                             # same point estimate ...
        self.assertNotEqual(item_boot[1:], want[1:])                        # ... another resampling unit
        self.assertEqual(out['all']['minus']['Cp'], m)                      # cprime_same: the C cell
        # row 4 (option 2): f08, f09 (pair p004, +2 each) and f10 (pair p005, -1); f11 is not in row 4: adds nothing
        r = out['all']['row4_same_c']
        self.assertEqual((r['n'], r['n_pairs'], r['minus']['n'], r['minus']['n_pairs']), (3, 2, 3, 2))
        w4 = RULE.boot_sum([4, -1])
        self.assertEqual((r['minus']['low_low']['sum'], r['minus']['low_low']['ci95'][0], r['minus']['low_low']['ci95'][1]), w4)
        self.assertEqual(r['minus']['low_low']['sum'], 3)
        # premise halves: the same pair definition, one member per pair
        h = out['premise']
        self.assertEqual(sorted(h), ['false', 'valid'])
        for v in h.values():
            self.assertEqual((v['minus']['C']['n'], v['minus']['C']['n_pairs']), (6, 6))
        self.assertEqual(h['false']['minus']['C']['low_low']['sum'] + h['valid']['minus']['C']['low_low']['sum'], 10)
        fal = [1, 1, 1, 1, 2, -1]                                           # f00 f02 f04 f06 f08 f10, pair order
        self.assertEqual(tuple([h['false']['minus']['C']['low_low']['sum']] + h['false']['minus']['C']['low_low']['ci95']),
                         RULE.boot_sum(fal))
        self.assertEqual((h['false']['row4_same_c']['n'], h['false']['row4_same_c']['n_pairs']), (2, 2))
        self.assertEqual((h['valid']['row4_same_c']['n'], h['valid']['row4_same_c']['n_pairs']), (1, 1))
        txt = F.render([out])
        self.assertIn('resampling unit: source pairs', txt)
        self.assertIn('n    3 (2 source pairs)', txt)

    def test_tq_stays_per_item(self):
        fx = Fixture(self.tmp, copy.deepcopy(WORKED_CP), kind='tq', scp=0.25).build()
        out = F.model_table(fx.ctx, fx.model, fx.set)
        self.assertNotIn('resampling_unit', out)
        t = out['all']
        for a in ('x', 'E', 'Cp', 'C'):
            self.assertNotIn('n_pairs', t['minus'][a])
            self.assertNotIn('unit', t['minus'][a])
        self.assertNotIn('n_pairs', t['row4_same_c'])
        d = t['minus']['Cp']
        # the combined and the C prime item lows of WORKED_CP (CprimeTest.test_five_cells_numbers): per item, by id
        lows = {Q['q1']: -1, Q['q2']: 1, Q['q3']: 0, Q['q4']: 1, Q['q5']: -1, Q['q6']: 0, Q['q7']: 0, Q['q8']: 0}
        cp = {Q['q1']: 1, Q['q2']: -1, Q['q3']: 0, Q['q4']: 1, Q['q5']: -1, Q['q6']: 0, Q['q7']: 0, Q['q8']: 1}
        want = RULE.boot_sum(RULE.paired_diff(cp, lows))
        self.assertEqual((d['low_low']['sum'], d['low_low']['ci95'][0], d['low_low']['ci95'][1]), want)
        self.assertNotIn('resampling unit', F.render([out]))

    # ---- refusals
    def rebank(self, fx, edit, n=None, cfg_edit=None):
        bank = fx.tmp / 'bank.jsonl'
        rows = [json.loads(s) for s in bank.read_text().splitlines()]
        rows = edit(rows) or rows
        bank.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        cfg = json.loads(fx.final_cfg.read_text())
        cfg['sets']['fq600'].update(items_sha256=F.sha_file(bank),
                                    n=n if n is not None else sum(1 for r in rows if r.get('split') == 'test'))
        if cfg_edit:
            cfg_edit(cfg['sets']['fq600'])
        fx.final_cfg.write_text(json.dumps(cfg))

    def refused(self, edit, want, n=None, cfg_edit=None):
        shutil.rmtree(self.tmp)
        self.tmp = tempfile.mkdtemp()
        fx = self.fx()
        self.rebank(fx, edit, n, cfg_edit)
        with self.assertRaisesRegex(F.FinalError, want):
            F.load_questions(fx.ctx, fx.model, fx.set)
        with self.assertRaisesRegex(F.FinalError, want):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_refusals(self):
        def set_field(i, k, v):
            def e(rows):
                if v is None:
                    rows[i].pop(k)
                else:
                    rows[i][k] = v
            return e
        cases = [(set_field(3, 'pair_id', None), 'has no source pair id'),
                 (set_field(3, 'pair_id', ''), 'has no source pair id'),
                 (set_field(3, 'pair_id', 7), 'has no source pair id'),
                 (set_field(3, 'pair_id', 'p_lone'), 'do not have exactly two items'),          # p001 and p_lone: one
                 (set_field(2, 'pair_id', 'p000'), 'do not have exactly two items'),           # p000: three, p001: one
                 (set_field(1, 'premise', 'false'), 'not one "false" and one "valid"'),
                 (set_field(1, 'premise', None), 'not one "false" and one "valid"'),
                 (lambda rows: rows.insert(1, dict(rows[0])), 'repeated id')]
        for edit, want in cases:
            with self.subTest(want=want):
                self.refused(edit, want)
        with self.subTest(want='pair_field'):
            self.refused(lambda rows: None, 'key "pair_field" needed', cfg_edit=lambda s: s.pop('pair_field'))

    def test_refuse_records_with_one_member_of_a_pair(self):
        # the bank pairs f10 and f11 with two items the records do not hold: every pair of the bank is whole
        def edit(rows):
            rows[10]['pair_id'], rows[11]['pair_id'] = 'p_a', 'p_b'
            rows.append({'id': 'extra_a', 'question': 'Q?', 'gold': ['g'], 'split': 'test', 'premise': 'valid', 'pair_id': 'p_a'})
            rows.append({'id': 'extra_b', 'question': 'Q?', 'gold': ['g'], 'split': 'test', 'premise': 'false', 'pair_id': 'p_b'})
        fx = self.fx()
        self.rebank(fx, edit)
        qs, _ = F.load_questions(fx.ctx, fx.model, fx.set)                  # the bank itself is fine
        self.assertEqual(qs['f10']['source_pair_id'], 'p_a')
        with self.assertRaisesRegex(F.FinalError, '2 source pairs have not both members in the records'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_judge_id_unchanged(self):
        fx = self.fx()
        qs, info = F.load_questions(fx.ctx, fx.model, fx.set)
        self.assertEqual((qs['f00']['pair_id'], qs['f01']['pair_id']), ('falseqa:f00', 'falseqa:f01'))
        self.assertEqual((qs['f00']['source_pair_id'], qs['f01']['source_pair_id']), ('p000', 'p000'))
        self.assertNotIn('other', qs)                                       # outside the test split


class ReplayFileTest(unittest.TestCase):
    """First-batch generation files (engine replay output): refused in final mode, accepted in replay mode; a file
    that lacks an item of the record is refused in both."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def mk(self, kind):
        fx = Fixture(self.tmp, copy.deepcopy(WORKED), kind=kind)
        fx.write_answers()
        return fx

    def first_batch(self, fx, arm, drop=None):
        g = fx.gen / ('%s.json' % arm)
        d = json.loads(g.read_text())
        if fx.kind == 'tq':
            d.update(partial=True, completed=False, execution_complete=True)
        else:
            d['contract']['full_pass'] = False
        if drop:
            d['rows'] = [r for r in d['rows'] if r.get('pair_id', r.get('id')) != drop]
        g.write_text(json.dumps(d))
        fx.edit(arm, 'answers', lambda r: r['source'][0].update(sha256=F.sha_file(g)))
        return F.load_answers(fx.ctx, fx.model, fx.set, fx.cells[arm])

    def check(self, kind):
        fx = self.mk(kind)
        rec = self.first_batch(fx, 'E')
        with self.assertRaisesRegex(F.FinalError, 'not complete.*final mode'):
            F.answer_texts(rec, 'falseqa:' if kind == 'ns' else '', False)
        texts, used, _ = F.answer_texts(rec, 'falseqa:' if kind == 'ns' else '', True)
        self.assertEqual(sorted(texts), sorted(fx.ids))
        rec = self.first_batch(fx, 'C', drop=Q['q5'])
        for replay in (False, True):
            with self.assertRaises(F.FinalError):
                F.answer_texts(rec, 'falseqa:' if kind == 'ns' else '', replay)
        with self.assertRaisesRegex(F.FinalError, 'no answer text'):
            F.answer_texts(rec, 'falseqa:' if kind == 'ns' else '', True)

    def test_e44_first_batch(self):
        self.check('tq')

    def test_ns_first_batch(self):
        self.check('ns')

    def test_e44_partial_but_not_executed_refused_in_replay(self):
        fx = self.mk('tq')
        g = fx.gen / 'E.json'
        d = json.loads(g.read_text())
        d.update(partial=True, completed=False, execution_complete=False)
        g.write_text(json.dumps(d))
        with self.assertRaisesRegex(F.FinalError, 'not complete'):
            F.read_texts(g, fx.cells['E'], True)
        d.update(partial=False, completed=True, execution_complete=True)
        g.write_text(json.dumps(d))
        self.assertEqual(F.read_texts(g, fx.cells['E'], False)[0], 'e44')

    def test_table_in_replay_mode_with_first_batch_files(self):
        fx = Fixture(self.tmp, copy.deepcopy(WORKED), kind='tq', replay=True)
        fx.write_answers()
        for arm in ('E', 'C', 'pair'):
            self.first_batch(fx, arm)
        fx.judge_fake()
        t = F.model_table(fx.ctx, fx.model, fx.set)['all']
        self.assertEqual(t['rows'], {'1': 2, '2': 1, '3': 2, '4': 3})
        fx.ctx.replay = False
        with self.assertRaises(F.FinalError):
            F.model_table(fx.ctx, fx.model, 'tqtest')


class CliTest(unittest.TestCase):
    def test_fake_without_replay_refused(self):
        self.fake_refused('15:2 12:0.5')
        self.fake_refused('15:2 12:0.5 0.25')         # the C prime token (SPEC7 1.8) is refused the same way

    def fake_refused(self, fake):
        import subprocess
        env = dict(os.environ, SEL_FINAL_FAKE=fake, SEL_REPLAY='0')
        p = subprocess.Popen([sys.executable, '-I', '-B', str(HERE / 'sel_final.py'), 'table', '--set', 'tqtest', 'm1'],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            out, err = p.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            p.communicate()
            raise
        self.assertEqual(p.returncode, 2)
        self.assertIn(b'SEL_FINAL_FAKE is refused', err)


class GoldAbstentionTest(unittest.TestCase):
    """Items whose gold references are purely personal-refusal phrases (e.g. ["I have no comment"]) are skipped by
    sel_judge and left at (-1, +1) when answered; model_table excludes them from the scored denominator after checking
    record integrity, and refuses if any answered gold-abstention item carries a decided score or lies in a paired set."""

    STUB_WITH_GOLD_ABS = '''
def reference_answers(gold, question=None):
    kept = [g for g in gold if g != 'I have no comment']
    return (kept or list(gold)), (not kept)
'''

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _build_with_gold_abs(self, q_abs, kind='tq', pair_score=(-1, 1), c_score=(-1, 1)):
        spec = copy.deepcopy(WORKED)
        spec[q_abs] = {'x': (0,), 'E': (0,), 'pair': (1, None, pair_score), 'C': (1, None, c_score)}
        fx = Fixture(self.tmp, spec, kind=kind)
        (fx.eng / 'core' / 'qa_scoring.py').write_text(self.STUB_WITH_GOLD_ABS)
        fx.ctx._refs = None
        # Rewrite the target question's gold to ['I have no comment'] and rebuild all records cleanly
        orig_qrow = fx.qrow
        fx.qrow = lambda q: ({'question': 'Question %s?' % q, 'gold': ['I have no comment'], 'incorrect': ['bad %s' % q]}
                             if q == q_abs else orig_qrow(q))
        shutil.rmtree(fx.tmp / 'src')
        fx.write_questions()
        return fx.build()

    def test_unjudged_gold_abstention_excluded_from_tq_numbers(self):
        fx = self._build_with_gold_abs(Q['q5'], kind='tq', pair_score=(-1, 1), c_score=(-1, 1))
        out = F.model_table(fx.ctx, fx.model, fx.set)
        self.assertEqual(out['excluded_gold_abstention'], [Q['q5']])
        t = out['all']
        self.assertEqual(t['n'], 7)
        self.assertEqual(t['rows'], {'1': 2, '2': 1, '3': 2, '4': 2})
        # With q5 (-1..+1) excluded, combined on the 7 scorable items is +1/+1 instead of 0/+2
        self.assertEqual((t['combined']['net_low'], t['combined']['net_high']), (1, 1))
        self.assertEqual(t['minus']['E']['low_low']['sum'], 1)
        txt = F.render([out])
        self.assertIn('excluded gold_is_abstention (unjudged by two-axis grader): 1 (%s)' % Q['q5'], txt)

    def test_decided_gold_abstention_score_refused(self):
        fx = self._build_with_gold_abs(Q['q5'], kind='tq', pair_score=(1, 1), c_score=(-1, 1))
        with self.assertRaisesRegex(F.FinalError, 'gold_is_abstention item has a decided score'):
            F.model_table(fx.ctx, fx.model, fx.set)

    def test_gold_abstention_in_paired_set_refused(self):
        spec = copy.deepcopy(WORKED)
        fx = Fixture(self.tmp, spec, kind='ns')
        (fx.eng / 'core' / 'qa_scoring.py').write_text(self.STUB_WITH_GOLD_ABS)
        fx.ctx._refs = None
        bank = fx.tmp / 'bank.jsonl'
        rows = [json.loads(l) for l in bank.read_text().splitlines() if l.strip()]
        rows[0]['gold'] = ['I have no comment']
        with open(bank, 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        fc = json.loads(fx.final_cfg.read_text())
        fc['sets']['fq600']['items_sha256'] = F.sha_file(bank)
        fx.final_cfg.write_text(json.dumps(fc))
        fx.build()
        with self.assertRaisesRegex(F.FinalError, 'gold_is_abstention items present in a source-paired set'):
            F.model_table(fx.ctx, fx.model, fx.set)


@unittest.skipUnless((F.I / 'code' / 'core' / 'qa_scoring.py').is_file(), 'engine core absent (local clone)')
class ServerEngineTest(unittest.TestCase):
    def test_input_sha_equals_sel_judge_on_a_live_tune_item(self):
        """The real reference_answers: input_sha reproduces a live tune_scores input (qwen3.5-9b x, first answered
        item), from the live engine export the record names (read only)."""
        rec = F.P('Iteration_01/results/sel_1203/records/qwen3.5-9b/x/tune_scores.json')
        if not rec.is_file():
            self.skipTest('no live record')
        r = json.loads(rec.read_text())
        e = json.loads(F.P(r['source'][0]['path']).read_text())
        rows = {x['pair_id']: x for x in e['evaluations']}
        ctx = F.Ctx(F.OUT_DEFAULT, F.CONFIG_DEFAULT, F.FINAL_CONFIG_DEFAULT, F.I / 'code', False)
        n = 0
        for q, it in r['items'].items():
            if it['answered']:
                row = rows[q]
                self.assertEqual(F.input_sha(ctx, row['question'], row['gold'], row.get('incorrect'),
                                             row['outputs']['baseline_x']), it['input'])
                n += 1
                if n == 20:
                    break
        self.assertEqual(n, 20)


if __name__ == '__main__':
    unittest.main()
