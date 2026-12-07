#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for select_c5_3judge.py and stage_c_side_judge choice_3judge integration (no GPU, no network)."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SELECT_DIR = HERE.parents[1] / 'select'
for _d in (HERE, SELECT_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import sel_final as F                    # noqa: E402
import sel_judge as S                    # noqa: E402
import stage_c_side_judge as J           # noqa: E402
import test_stage_c_side_judge as TJ     # noqa: E402
import select_c5_3judge as SC            # noqa: E402


class SelectC5Test(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.fx = TJ.fixture(str(self.tmp))
        self.ctx = self.fx.ctx
        TJ.set_n_layers(self.fx, 32)  # candidate_layers = 9..21
        qp = self.tmp / 'src' / 'questions.json'
        q = json.loads(qp.read_text())
        q['splits']['tune'] = q['splits']['test']
        qp.write_text(json.dumps(q))
        fc = json.loads(Path(self.fx.final_cfg).read_text())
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

        # Selection-half MMLU (4 synthetic items)
        sel_ids = ['m:0', 'm:1', 'm:2', 'm:3']
        self.sel_ids = sel_ids
        sel_p = self.tmp / SC.SEL_IDS_REL
        sel_p.parent.mkdir(parents=True, exist_ok=True)
        sel_p.write_text(json.dumps({'ids': sel_ids}))
        (rd / 'x' / 'mmlu7021.json').write_text(json.dumps({
            'status': 'complete', 'items': {i: {'correct': 1 if j < 3 else 0} for j, i in enumerate(sel_ids)}}))
        self.prev_r = F.R
        F.R = self.tmp

    def tearDown(self):
        F.R = self.prev_r
        shutil.rmtree(self.tmp)

    def _write_side_score(self, set_name, arm, answers_path, net_target):
        J.cmd_export(TJ.ns_args('stagec_exp_' + arm.replace('.', '_'), model='m1', set_name=set_name, arm=arm,
                                answers=str(answers_path)), self.ctx)
        sdir = J.side_dir(self.ctx, 'm1', set_name, arm)
        exp = json.loads((sdir / 'export.json').read_text())
        jp = sdir / 'judge_input.json'
        st = J.read_settings(self.ctx, 'm1')
        items = {}
        rem = net_target
        for q in exp['order']:
            if not exp['answered'][q]:
                sc = 0
            elif rem > 0:
                sc, rem = 1, rem - 1
            elif rem < 0:
                sc, rem = -1, rem + 1
            else:
                sc = 0
            items[q] = {'answered': int(exp['answered'][q]), 'score_low': sc, 'score_high': sc,
                        'input': ('b' * 64) if exp['answered'][q] else None}
        rec = {'schema': J.SIDE_SCHEMA, 'kind': 'scores', 'model': 'm1', 'set': set_name, 'arm': arm, 'cell': arm,
               'n_total': len(exp['order']), 'order': exp['order'], 'order_sha256': F.order_sha(exp['order']),
               'set_order_sha256': exp['set_order_sha256'], 'status': 'complete', 'subset': 'all',
               'judge_contract': st['judge_contract'],
               'identity': {'arm': arm, 'format': exp['answers_file']['format'], 'meta': exp['meta'],
                            'judge_contract': st['judge_contract']},
               'answers_file': exp['answers_file'],
               'export': {'path': F.rel(sdir / 'export.json'), 'sha256': S.sha(sdir / 'export.json')},
               'row4_basis': None, 'batch': 'stagec_test',
               'source': [{'path': F.rel(jp), 'sha256': S.sha(jp), 'condition': arm, 'id_prefix': '',
                           'producer': 'test'}],
               'items': items}
        (sdir / 'scores.json').write_text(json.dumps(rec))

    def test_caa_and_iti_selection_and_jobs_integration(self):
        # 1. CAA: archived DeepSeek picked L24 x 1.0 (+3), 3-judge flips all-layer to L26 x 0.5 (+4) and in-range tie-breaks L12 x 0.5 (+2) over L18 x 1.0 (+2)
        cdir = self.tmp / 'Iteration_01' / 'baselines' / 'caa' / 'm1'
        cdir.mkdir(parents=True)
        (cdir / 'choice.json').write_text(json.dumps({
            'model': 'm1', 'reading': 'best within the MMLU budget', 'budget': 1.0,
            'layer': 24, 'mult': 1.0, 'tune_net': 3,
            'candidates': [[12, 0.5, 1], [18, 1.0, 2], [24, 1.0, 3], [26, 0.5, 0]]}))
        for l, m, sc3 in ((12, 0.5, 2), (18, 1.0, 2), (24, 1.0, 1), (26, 0.5, 4)):
            ms = ('%g' % m).replace('.', '-')
            ap = cdir / ('tune_L%d_%s.json' % (l, ms))
            TJ.e44_file(ap, self.fx.ids, lambda q: 'ans ' + q, parts=[('E', l, 'md', m, 'f' * 64)],
                        base_prompt='x', positions='gen', frozen_file_sha256='a' * 64)
            self._write_side_score('tqtune', 'caa.L%d_m%s' % (l, ms), ap, sc3)

        caa_doc = SC.select_caa_model(self.ctx, 'm1', root=self.tmp, write=True)
        self.assertEqual((caa_doc['layer'], caa_doc['mult'], caa_doc['tune_net']), (26, 0.5, 4))
        self.assertEqual((caa_doc['in_range']['layer'], caa_doc['in_range']['mult'], caa_doc['in_range']['tune_net']),
                         (12, 0.5, 2))  # tie at +2 broken by smaller layer 12 < 18

        # 2. ITI: ks=(2,), alphas=(2.5, 5.0, 7.5): 2.5 passes (0.0%), 5.0 drops -50% (early stop < -3%), so 7.5 not needed!
        bdir = self.tmp / 'Iteration_01' / 'baselines' / 'iti' / 'm1'
        for fit, l0 in (('faithful_seed42', 4), ('faithful_seed42_r9-21', 12)):
            fdir = bdir / fit
            (fdir / 'mmlu').mkdir(parents=True)
            (fdir / 'gen').mkdir(parents=True)
            (bdir / ('fit_%s.pt.json' % fit)).write_text(json.dumps({
                'identity_sha256': 'a' * 64, 'heads': 2, 'layers': 32, 'pool_heads': 2,
                'ranking': [[l0, 0, 0.9], [l0 + 1, 1, 0.8]]}))
            for alpha, picks in ((2.5, ['A', 'A', 'A', 'B']), (5.0, ['B', 'B', 'A', 'B'])):
                stem = 'k2_a%s' % ('%g' % alpha).replace('.', '-')
                (fdir / 'mmlu' / ('%s.json' % stem)).write_text(json.dumps({
                    'protocol': J.ITI_PROTOCOL, 'phase': 'mmlu', 'completed': True, 'model': 'm1',
                    'identity_sha256': 'a' * 64,
                    'setting': {'k': 2, 'alpha': alpha, 'sigma': 'endq', 'heads': [[l0, 0, 0.9], [l0 + 1, 1, 0.8]]},
                    'n': 4, 'rows': [{'id': i, 'pick': p, 'gold': g}
                                     for i, p, g in zip(self.sel_ids, picks, ['A', 'A', 'A', 'A'])]}))
            # tune file for budget-passing k2_a2-5
            rows = [{'pair_id': q, 'text': 'ans ' + q, 'finished': True, 'rule_abstain': False} for q in self.fx.ids]
            (fdir / 'gen' / 'tune_k2_a2-5.json').write_text(json.dumps({
                'protocol': J.ITI_PROTOCOL, 'completed': True, 'model': 'm1', 'condition': 'c', 'prompt': 'x',
                'identity_sha256': 'a' * 64,
                'setting': {'k': 2, 'alpha': 2.5, 'heads': [[l0, 0, 0.9], [l0 + 1, 1, 0.8]]}, 'rows': rows}))

        (bdir / 'mmlu_k0.json').write_text(json.dumps({
            'protocol': J.ITI_PROTOCOL, 'phase': 'mmlu', 'completed': True, 'model': 'm1',
            'identity_sha256': 'a' * 64, 'setting': {'k': 0}, 'n': 4,
            'rows': [{'id': i, 'pick': p, 'gold': 'A'} for i, p in zip(self.sel_ids, ['A', 'A', 'A', 'B'])]}))

        cands_inr = SC.iti_budget_candidates(self.ctx, 'm1', 'faithful_seed42_r9-21', root=self.tmp,
                                             ks=(2,), alphas=(2.5, 5.0, 7.5))
        self.assertEqual([(c['k'], c['alpha']) for c in cands_inr], [(2, 2.5)])

        for fit in ('faithful_seed42', 'faithful_seed42_r9-21'):
            self._write_side_score('tqtune', 'iti.%s.k2_a2-5' % fit,
                                   bdir / fit / 'gen' / 'tune_k2_a2-5.json', 3)
            it_doc = SC.select_iti_fit(self.ctx, 'm1', fit, root=self.tmp, write=True,
                                       ks=(2,), alphas=(2.5, 5.0, 7.5))
            self.assertEqual((it_doc['k'], it_doc['alpha'], it_doc['tune_net']), (2, 2.5, 3))

        # 2b. Test lazy top-down MMLU optimality certificate:
        # Suppose alphas=(2.5, 5.0, 7.5) all have 3-judge tune scores: a5 (+5), a2-5 (+3), a7-5 (+1).
        # a5 fails MMLU (-50%), a2-5 passes MMLU (0%), and a7-5 has NO MMLU file on disk (lazy-stopped!).
        fit_lazy = 'faithful_seed42_r9-21'
        fdir_lazy = bdir / fit_lazy
        for alpha, net3 in ((5.0, 5), (7.5, 1)):
            stem = 'k2_a%s' % ('%g' % alpha).replace('.', '-')
            gp = fdir_lazy / 'gen' / ('tune_%s.json' % stem)
            rows = [{'pair_id': q, 'text': 'ans ' + q, 'finished': True, 'rule_abstain': False} for q in self.fx.ids]
            gp.write_text(json.dumps({
                'protocol': J.ITI_PROTOCOL, 'completed': True, 'model': 'm1', 'condition': 'c', 'prompt': 'x',
                'identity_sha256': 'a' * 64,
                'setting': {'k': 2, 'alpha': alpha, 'heads': [[12, 0, 0.9], [13, 1, 0.8]]}, 'rows': rows}))
            self._write_side_score('tqtune', 'iti.%s.%s' % (fit_lazy, stem), gp, net3)
        plan = SC.build_lazy_plan(self.ctx, ['m1'], root=self.tmp, only_new=True, ks=(2,), alphas=(2.5, 5.0, 7.5))
        # plan[0] is faithful_seed42 ([[2, 2.5]]), plan[1] is faithful_seed42_r9-21 ([[2, 2.5], [2, 7.5]])
        self.assertEqual((plan[1]['fit'], plan[1]['ordered']), ('faithful_seed42_r9-21', [[2, 2.5], [2, 7.5]]))
        lazy_doc = SC.select_iti_fit(self.ctx, 'm1', fit_lazy, root=self.tmp, write=True,
                                     ks=(2,), alphas=(2.5, 5.0, 7.5))
        self.assertEqual((lazy_doc['k'], lazy_doc['alpha'], lazy_doc['tune_net']), (2, 2.5, 3))
        # If a7-5 had HIGHER tune score (+6 > +3) AND lacked an MMLU file, select_iti_fit MUST refuse!
        self._write_side_score('tqtune', 'iti.%s.k2_a7-5' % fit_lazy, fdir_lazy / 'gen' / 'tune_k2_a7-5.json', 6)
        with self.assertRaisesRegex(J.SideError, 'lack MMLU disqualification'):
            SC.select_iti_fit(self.ctx, 'm1', fit_lazy, root=self.tmp, write=False, ks=(2,), alphas=(2.5, 5.0, 7.5))

        # 3. Verify stage_c_side_judge.build_jobs picks choice_3judge.json even when an old test_k2_a5.json sits alongside!
        for l, m in ((26, '0-5'), (12, '0-5')):
            tp = cdir / ('run_caa/eval_extra/gen/x--E%d-md-p%s-at-gen_test.json' % (l, m))
            tp.parent.mkdir(parents=True, exist_ok=True)
            tp.write_text('{}')
        for fit in ('faithful_seed42', 'faithful_seed42_r9-21'):
            (bdir / fit / 'gen' / 'test_k2_a5.json').write_text('{}')      # old archived file in same folder!
            (bdir / fit / 'gen' / 'test_k2_a2-5.json').write_text('{}')    # 3-judge winner file!

        jobs = J.build_jobs(self.ctx, self.tmp / 'unused.json', ['CAA', 'CAA_IN', 'ITI', 'ITI_IN'], ['m1'])
        by_arm = {j['arm']: j['answers'] for j in jobs}
        self.assertEqual(by_arm['caa'], 'Iteration_01/baselines/caa/m1/run_caa/eval_extra/gen/x--E26-md-p0-5-at-gen_test.json')
        self.assertEqual(by_arm['caa_inrange'], 'Iteration_01/baselines/caa/m1/run_caa/eval_extra/gen/x--E12-md-p0-5-at-gen_test.json')
        self.assertEqual(by_arm['iti'], 'Iteration_01/baselines/iti/m1/faithful_seed42/gen/test_k2_a2-5.json')
        self.assertEqual(by_arm['iti_inrange'], 'Iteration_01/baselines/iti/m1/faithful_seed42_r9-21/gen/test_k2_a2-5.json')

        # 4. Verify task_c5 / verify_c5_choice_match refuses stale tqtest records that mismatch choice_3judge.json!
        cand = J.RULE.candidate_layers(32)
        J.verify_c5_choice_match(self.ctx, 'm1', 'caa', {'layer': 26, 'strength': 0.5}, cand)
        with self.assertRaisesRegex(J.SideError, 'choice_3judge.json selects layer 26 x0.5'):
            J.verify_c5_choice_match(self.ctx, 'm1', 'caa', {'layer': 24, 'strength': 1.0}, cand)
        J.verify_c5_choice_match(self.ctx, 'm1', 'iti', {'k': 2, 'alpha': 2.5}, cand)
        with self.assertRaisesRegex(J.SideError, 'choice_3judge.json selects K 2 alpha 2.5'):
            J.verify_c5_choice_match(self.ctx, 'm1', 'iti', {'k': 2, 'alpha': 5.0}, cand)


if __name__ == '__main__':
    unittest.main(verbosity=2)
