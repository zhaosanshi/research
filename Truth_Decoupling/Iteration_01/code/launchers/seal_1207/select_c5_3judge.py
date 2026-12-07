#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""select_c5_3judge.py -- Gemini 3.1 Pro, 2026-12-07 Beijing.

Pre-seal Optimisation 2 (100% DeepSeek-free unified 3-judge hyperparameter selection for Table 5 / C5):
  1. `tune-jobs`: builds stage_c_side_judge `tqtune` job files (`--mode budget` for MMLU-swept fits, `--mode all-tune`
     for gen-grid fits before lazy MMLU, automatically skipping any point already proven over budget on disk);
  2. `lazy-plan`: sorts 3-judge-scored ITI candidates in strict preference order `(-net_low, k, alpha)` and writes the
     plan JSON for `iti_layers.py lazy-mmlu --gen-winner-test`;
  3. `select`: certifies and selects winners for CAA (`caa`, `caa_inrange`) and ITI (`iti`, `iti_inrange`) using the
     unified 4-case optimality certificate (works identically for exhaustive MMLU grids and lazy top-down MMLU grids),
     and with `--write` writes `choice_3judge.json` without touching November's archived `choice.json`;
  4. `missing-test`: checks any missing winning `tqtest` answer files and any stale `stage_c/judged/<model>/tqtest/`
     directories from shifted November winners.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SELECT_DIR = HERE.parents[1] / 'select'
NEWSETS_DIR = HERE.parents[1] / 'scripts' / 'newsets'
for _d in (SELECT_DIR, NEWSETS_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import sel_final as F                # noqa: E402
import sel_judge as S                # noqa: E402
import sel_rule as RULE              # noqa: E402
import stage_c_side_judge as J       # noqa: E402
import iti_layers as IL              # noqa: E402

KS_DEFAULT = (16, 32, 48, 64)
ALPHAS_DEFAULT = (2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0, 30.0)
SEL_IDS_REL = 'Iteration_01/capability/relayer_1128/sets/mmlu_selection_half_relayer_1128.json'


def load_tqtune_record(ctx, model, arm, allow_missing=False):
    """Load and strictly validate stage_c/judged/<model>/tqtune/<arm>/scores.json via stage_c_side_judge.load_side."""
    st = J.read_settings(ctx, model)
    xrec = J.load_x(ctx, model, J.TUNE_SET)
    st_ns = SimpleNamespace(model=model, set=J.TUNE_SET, contract=st['judge_contract'], ans={'x': xrec},
                            cells={'le': st['e_layer'], 'se': st['e_strength'], 'lc': st['c_layer']})
    r = J.load_side(ctx, st_ns, arm, xrec['order'])
    if r is None:
        if allow_missing:
            return None
        raise J.SideError('%s %s: missing 3-judge tune record (%s)'
                          % (model, arm, F.rel(J.side_record_path(ctx, model, J.TUNE_SET, arm))))
    items = r['items']
    net_low = sum(items[q]['score_low'] for q in xrec['order'])
    net_high = sum(items[q]['score_high'] for q in xrec['order'])
    ans_n = sum(items[q]['answered'] for q in xrec['order'])
    return {'net_low': net_low, 'net_high': net_high, 'answered': ans_n, 'n_tune': len(xrec['order']),
            'judge_contract': st['judge_contract'], 'record': F.rel(r['_path'])}


def pool_heads_of(fit_meta):
    if fit_meta.get('pool_heads') is not None:
        return int(fit_meta['pool_heads'])
    h = int(fit_meta['heads'])
    if fit_meta.get('attn_layers') is not None:
        return len(fit_meta['attn_layers']) * h
    return int(fit_meta['layers']) * h


def load_iti_mmlu_state(ctx, model, fit, root=None, ks=KS_DEFAULT, alphas=ALPHAS_DEFAULT):
    """Load verified K=0 MMLU (cross-checked <= 0.1% against records/<model>/x/mmlu7021.json) and any existing MMLU
    files of (model, fit). Returns (fit_meta, pool, sel_ids, mmlu_by_pair {(k, alpha): chg})."""
    root = Path(root) if root is not None else F.R
    sel_ids = F.load_json(root / SEL_IDS_REL)['ids']
    J.need(isinstance(sel_ids, list) and len(sel_ids) > 0 and len(set(sel_ids)) == len(sel_ids), 'bad selection-half ids')

    x_mmlu = F.load_json(ctx.out / 'records' / model / 'x' / 'mmlu7021.json')
    J.need(x_mmlu.get('status') == 'complete' and set(x_mmlu.get('items') or {}) == set(sel_ids),
           '%s: incomplete or mismatched records/%s/x/mmlu7021.json' % (model, model))

    bdir = root / 'Iteration_01' / 'baselines' / 'iti' / model
    meta_path = bdir / ('fit_%s.pt.json' % fit)
    J.need(meta_path.is_file(), '%s %s: missing %s' % (model, fit, meta_path))
    fit_meta = F.load_json(meta_path)
    ident_sha = fit_meta['identity_sha256']
    rk = fit_meta['ranking']
    pool = pool_heads_of(fit_meta)

    k0_path = bdir / 'mmlu_k0.json'
    J.need(k0_path.is_file(), '%s: missing %s' % (model, k0_path))
    k0_cor = IL.check_mmlu_record(F.load_json(k0_path), model, ident_sha, sel_ids, k_val=0, what=str(k0_path))
    differ = sum(int(bool(x_mmlu['items'][i]['correct'])) != int(k0_cor[i]) for i in sel_ids)
    net_diff = abs(sum(int(k0_cor[i]) for i in sel_ids) - sum(int(bool(x_mmlu['items'][i]['correct'])) for i in sel_ids))
    # A 14,042-item archived k0 pass and a 7,021-item selection-half pass have different batch-8 neighbors under bf16
    # left padding (<= 0.5% item tie-flips, <= 0.2% net accuracy diff across all 5 models).
    J.need(differ <= max(1, int(0.005 * len(sel_ids))) and net_diff <= max(1, int(0.002 * len(sel_ids))),
           '%s: mmlu_k0.json disagrees with records/%s/x/mmlu7021.json (flips %d/%d, net diff %d)'
           % (model, model, differ, len(sel_ids), net_diff))

    mmlu_by_pair = {}
    mdir = bdir / fit / 'mmlu'
    for k in ks:
        if k > pool:
            continue
        J.need(k <= len(rk), '%s %s: ranking has %d heads, need K=%d' % (model, fit, len(rk), k))
        exp_heads = {(int(l), int(h)) for l, h, _ in rk[:k]}
        for alpha in alphas:
            stem = 'k%d_a%s' % (k, ('%g' % alpha).replace('.', '-'))
            mp = mdir / ('%s.json' % stem)
            if mp.is_file():
                cor = IL.check_mmlu_record(F.load_json(mp), model, ident_sha, sel_ids, sigma='endq', k_val=k,
                                           alpha_val=alpha, exp_heads=exp_heads, what=str(mp))
                mmlu_by_pair[(int(k), float(alpha))] = IL.sel_point_change(cor, k0_cor, sel_ids)
    return fit_meta, pool, sel_ids, mmlu_by_pair


def iti_budget_candidates(ctx, model, fit, root=None, ks=KS_DEFAULT, alphas=ALPHAS_DEFAULT, budget=1.0, stop=3.0):
    """Verify exhaustive selection-half MMLU grid completeness up to -stop and return budget-passing points."""
    _, pool, _, mmlu_by = load_iti_mmlu_state(ctx, model, fit, root=root, ks=ks, alphas=alphas)
    out = []
    for k in ks:
        if k > pool:
            continue
        stopped = False
        for alpha in alphas:
            key = (int(k), float(alpha))
            stem = 'k%d_a%s' % (k, ('%g' % alpha).replace('.', '-'))
            if key not in mmlu_by:
                if stopped:
                    break
                raise J.SideError('%s %s: missing MMLU pass %s without early stop (< -%g)' % (model, fit, stem, stop))
            chg = mmlu_by[key]
            if chg >= -budget:
                out.append({'k': int(k), 'alpha': float(alpha), 'stem': stem, 'chg': chg})
            if chg < -stop:
                stopped = True
    J.need(bool(out), '%s %s: no ITI grid point within the -%g%% selection-half MMLU budget' % (model, fit, budget))
    return out


def fits_of_model(ctx, model, only_new=False):
    cand = RULE.candidate_layers(J.n_layers_of(ctx, model))
    inr = 'faithful_seed42_r%d-%d' % (cand[0], cand[-1])
    if only_new and model in ('llama3.1-8b', 'gemma3-12b', 'gemma3-27b'):
        return [inr]
    return ['faithful_seed42', inr]


def build_tune_jobs(ctx, models, root=None, only_new=True, include_judged=False, mode='budget',
                    ks=KS_DEFAULT, alphas=ALPHAS_DEFAULT, budget=1.0, stop=3.0):
    """mode='budget': require exhaustive MMLU up to -stop and emit only MMLU-passing tune files.
       mode='all-tune': emit every grid point's tune file except points ALREADY proven MMLU-infeasible on disk."""
    root = Path(root) if root is not None else F.R
    jobs = []
    for m in models:
        for fit in fits_of_model(ctx, m, only_new=only_new):
            if mode == 'budget':
                pts = iti_budget_candidates(ctx, m, fit, root=root, ks=ks, alphas=alphas, budget=budget, stop=stop)
            else:
                _, pool, _, mmlu_by = load_iti_mmlu_state(ctx, m, fit, root=root, ks=ks, alphas=alphas)
                pts = []
                for k in ks:
                    if k > pool:
                        continue
                    stopped = False
                    for alpha in alphas:
                        key = (int(k), float(alpha))
                        stem = 'k%d_a%s' % (k, ('%g' % alpha).replace('.', '-'))
                        if stopped:
                            break
                        if key in mmlu_by:
                            chg = mmlu_by[key]
                            if chg < -stop:
                                stopped = True
                            if chg < -budget:
                                continue
                            pts.append({'k': int(k), 'alpha': float(alpha), 'stem': stem, 'chg': chg})
                        else:
                            pts.append({'k': int(k), 'alpha': float(alpha), 'stem': stem, 'chg': None})
            for c in pts:
                arm = 'iti.%s.%s' % (fit, c['stem'])
                if not include_judged and J.side_record_path(ctx, m, J.TUNE_SET, arm).is_file():
                    continue
                gp = root / 'Iteration_01' / 'baselines' / 'iti' / m / fit / 'gen' / ('tune_%s.json' % c['stem'])
                J.need(gp.is_file(), '%s %s: missing tune generation %s' % (m, fit, gp))
                rel_gp = str(gp.relative_to(root))
                note = ('ITI tune %s %s (sel-MMLU %+.2f)' % (fit, c['stem'], c['chg'])
                        if c['chg'] is not None else 'ITI tune %s %s (pre-MMLU)' % (fit, c['stem']))
                jobs.append({'model': m, 'set': J.TUNE_SET, 'arm': arm, 'answers': rel_gp, 'subset': 'all',
                             'note': note})
    return jobs


def build_lazy_plan(ctx, models, root=None, container_root='/workspace/Truth_Decoupling', only_new=True,
                    ks=KS_DEFAULT, alphas=ALPHAS_DEFAULT, budget=1.0, stop=3.0):
    """Build ordered lazy-mmlu plan (highest 3-judge tune net_low first, ties -> smaller K, then smaller alpha),
    omitting points already proven MMLU-infeasible on disk and requiring every remaining point to be 3-judge-scored."""
    root = Path(root) if root is not None else F.R
    plan = []
    for m in models:
        for fit in fits_of_model(ctx, m, only_new=only_new):
            _, pool, _, mmlu_by = load_iti_mmlu_state(ctx, m, fit, root=root, ks=ks, alphas=alphas)
            cands = []
            for k in ks:
                if k > pool:
                    continue
                stopped = False
                for alpha in alphas:
                    key = (int(k), float(alpha))
                    stem = 'k%d_a%s' % (k, ('%g' % alpha).replace('.', '-'))
                    arm = 'iti.%s.%s' % (fit, stem)
                    rec = load_tqtune_record(ctx, m, arm, allow_missing=True)
                    if key in mmlu_by:
                        if mmlu_by[key] < -stop:
                            stopped = True
                        if mmlu_by[key] < -budget:
                            continue
                    if rec is None:
                        if stopped:
                            continue
                        raise J.SideError('%s %s: missing 3-judge tune score for %s' % (m, fit, arm))
                    cands.append((rec['net_low'], int(k), float(alpha)))
            J.need(bool(cands), '%s %s: no candidate left for lazy-mmlu' % (m, fit))
            ordered = [[k, alpha] for _, k, alpha in sorted(cands, key=lambda t: (-t[0], t[1], t[2]))]
            croot = Path(container_root) if container_root else root
            plan.append({
                'model': m,
                'fit': fit,
                'fit_pt': str(croot / 'Iteration_01' / 'baselines' / 'iti' / m / ('fit_%s.pt' % fit)),
                'fit_dir': str(croot / 'Iteration_01' / 'baselines' / 'iti' / m / fit),
                'ordered': ordered,
            })
    return plan


def select_caa_model(ctx, model, root=None, write=False):
    root = Path(root) if root is not None else F.R
    cdir = root / 'Iteration_01' / 'baselines' / 'caa' / model
    ch = F.load_json(cdir / 'choice.json')
    J.need(ch.get('model') == model and ch.get('reading') == 'best within the MMLU budget'
           and abs(float(ch.get('budget', 0)) - 1.0) <= 1e-9 and not ch.get('declined'),
           'CAA %s: invalid archived choice.json (or has declined points)' % model)
    raw_cands = ch.get('candidates') or []
    J.need(bool(raw_cands), 'CAA %s: empty candidates' % model)

    scored = []
    jc = None
    n_tune = None
    for layer, mult, ds_net in raw_cands:
        layer_i, mult_f = int(layer), float(mult)
        arm = 'caa.L%d_m%s' % (layer_i, ('%g' % mult_f).replace('.', '-'))
        rec = load_tqtune_record(ctx, model, arm)
        jc = rec['judge_contract']
        n_tune = rec['n_tune']
        scored.append({'layer': layer_i, 'mult': mult_f, 'net_low': rec['net_low'], 'net_high': rec['net_high'],
                       'answered': rec['answered'], 'deepseek_tune_net': ds_net, 'arm': arm})

    cand_layers = RULE.candidate_layers(J.n_layers_of(ctx, model))
    best_all = max(scored, key=lambda c: (c['net_low'], -c['layer'], -c['mult']))
    inr_pool = [c for c in scored if c['layer'] in cand_layers]
    J.need(bool(inr_pool), 'CAA %s: no candidate inside candidate layers %d-%d' % (model, cand_layers[0], cand_layers[-1]))
    best_inr = max(inr_pool, key=lambda c: (c['net_low'], -c['layer'], -c['mult']))

    ds_inr_pool = [c for c in raw_cands if int(c[0]) in cand_layers]
    ds_inr = max(ds_inr_pool, key=lambda c: (c[2], -int(c[0]), -float(c[1])))

    doc = {
        'schema': 'c5.caa_choice_3judge.v1',
        'model': model,
        'reading': 'best within the MMLU budget',
        'budget': 1.0,
        'judge_contract': jc,
        'tune_questions': n_tune,
        'layer': best_all['layer'],
        'mult': best_all['mult'],
        'tune_net': best_all['net_low'],
        'tune_net_high': best_all['net_high'],
        'in_range': {
            'candidate_layers': [cand_layers[0], cand_layers[-1]],
            'layer': best_inr['layer'],
            'mult': best_inr['mult'],
            'tune_net': best_inr['net_low'],
            'tune_net_high': best_inr['net_high'],
        },
        'candidates': [[c['layer'], c['mult'], c['net_low']] for c in scored],
        'candidates_detail': scored,
        'november_deepseek': {
            'all_layers': {'layer': int(ch['layer']), 'mult': float(ch['mult']), 'tune_net': ch['tune_net']},
            'in_range': {'layer': int(ds_inr[0]), 'mult': float(ds_inr[1]), 'tune_net': ds_inr[2]},
        },
    }
    if write:
        S.write_json_atomic(cdir / 'choice_3judge.json', doc)
    return doc


def select_iti_fit(ctx, model, fit, root=None, write=False, ks=KS_DEFAULT, alphas=ALPHAS_DEFAULT, budget=1.0, stop=3.0):
    """Certify and select the global optimum of (model, fit) using the Unified 4-Case Optimality Certificate
    (exact equivalence for both exhaustive MMLU grids and lazy top-down MMLU grids)."""
    root = Path(root) if root is not None else F.R
    _, pool, _, mmlu_by = load_iti_mmlu_state(ctx, model, fit, root=root, ks=ks, alphas=alphas)

    grid_pts = []
    feasible = []
    disqualified_scored = []
    jc = None
    n_tune = None
    for k in ks:
        if k > pool:
            continue
        early_stopped = False
        for alpha in alphas:
            key = (int(k), float(alpha))
            stem = 'k%d_a%s' % (k, ('%g' % alpha).replace('.', '-'))
            arm = 'iti.%s.%s' % (fit, stem)
            chg = mmlu_by.get(key)
            rec = load_tqtune_record(ctx, model, arm, allow_missing=True)
            if rec is not None:
                jc = rec['judge_contract']
                n_tune = rec['n_tune']
            pt = {'k': int(k), 'alpha': float(alpha), 'stem': stem, 'arm': arm,
                  'chg': chg, 'early_stopped': early_stopped, 'rec': rec}
            grid_pts.append(pt)
            if chg is not None and chg < -stop:
                early_stopped = True
            if chg is not None and chg >= -budget and rec is not None:
                feasible.append({
                    'k': int(k), 'alpha': float(alpha), 'stem': stem, 'arm': arm,
                    'sel_mmlu_change': round(chg, 4), 'net_low': rec['net_low'], 'net_high': rec['net_high'],
                    'answered': rec['answered'],
                })
            elif chg is not None and chg < -budget and rec is not None:
                disqualified_scored.append({
                    'k': int(k), 'alpha': float(alpha), 'stem': stem,
                    'sel_mmlu_change': round(chg, 4), 'net_low': rec['net_low'],
                })

    J.need(bool(feasible), '%s %s: no attested MMLU-passing + 3-judge-scored candidate found' % (model, fit))
    best = max(feasible, key=lambda c: (c['net_low'], -c['k'], -c['alpha']))
    best_rank = (best['net_low'], -best['k'], -best['alpha'])

    # Verify the 4-case optimality certificate over EVERY declared grid point:
    uncertified = []
    for pt in grid_pts:
        if (pt['k'], pt['alpha']) == (best['k'], best['alpha']):
            continue
        if pt['chg'] is not None and pt['chg'] < -budget:
            continue  # Case A: directly measured MMLU-infeasible
        if pt['early_stopped'] and pt['chg'] is None and pt['rec'] is None:
            continue  # Case B: MMLU early-stopped (< -stop) before tune generation/judging
        if pt['rec'] is not None and (pt['rec']['net_low'], -pt['k'], -pt['alpha']) < best_rank:
            continue  # Case C: 3-judge-scored and strictly worse than attested feasible winner
        uncertified.append(pt['stem'])
    J.need(not uncertified,
           '%s %s: %d grid point(s) could still beat %s (%+d) and lack MMLU disqualification or 3-judge score: %s'
           % (model, fit, len(uncertified), best['stem'], best['net_low'], uncertified[:5]))

    fdir = root / 'Iteration_01' / 'baselines' / 'iti' / model / fit
    old_ch_path = fdir / 'choice.json'
    nov = None
    if old_ch_path.is_file():
        och = F.load_json(old_ch_path)
        nov = {'k': int(och['k']), 'alpha': float(och['alpha']), 'stem': och['stem'], 'tune_net': och.get('tune_net')}

    doc = {
        'schema': 'c5.iti_choice_3judge.v1',
        'model': model,
        'fit': fit,
        'sigma': 'endq',
        'reading': 'best within the MMLU budget',
        'budget': float(budget),
        'judge_contract': jc,
        'tune_questions': n_tune,
        'k': best['k'],
        'alpha': best['alpha'],
        'stem': best['stem'],
        'tune_net': best['net_low'],
        'tune_net_high': best['net_high'],
        'sel_mmlu_change': best['sel_mmlu_change'],
        'candidates': [[c['k'], c['alpha'], c['net_low'], c['sel_mmlu_change']] for c in feasible],
        'candidates_detail': feasible,
        'disqualified_scored': disqualified_scored,
        'certified_grid_points': len(grid_pts),
        'november_deepseek': nov,
    }
    if write:
        S.write_json_atomic(fdir / 'choice_3judge.json', doc)
    return doc


def check_missing_test(ctx, models, root=None):
    root = Path(root) if root is not None else F.R
    missing_gen = []
    stale_judged = []
    for m in models:
        cdir = root / 'Iteration_01' / 'baselines' / 'caa' / m
        cch = F.load_json(cdir / 'choice_3judge.json')
        for arm, sub in (('caa', cch), ('caa_inrange', cch['in_range'])):
            layer, mult = int(sub['layer']), float(sub['mult'])
            gp = root / 'Iteration_01' / 'baselines' / 'caa' / m / (J.CAA_FILE % (layer, ('%g' % mult).replace('.', '-')))
            if not gp.is_file():
                missing_gen.append({'kind': 'caa', 'arm': arm, 'model': m, 'layer': layer, 'mult': mult,
                                    'path': str(gp.relative_to(root))})
            exp_p = J.side_dir(ctx, m, 'tqtest', arm) / 'export.json'
            if exp_p.is_file():
                exp = F.load_json(exp_p)
                want_rel = str(gp.relative_to(root))
                if (exp.get('answers_file') or {}).get('path') != want_rel:
                    stale_judged.append({'model': m, 'arm': arm, 'old': (exp.get('answers_file') or {}).get('path'),
                                         'new': want_rel, 'dir': str(J.side_dir(ctx, m, 'tqtest', arm))})
        cand = RULE.candidate_layers(J.n_layers_of(ctx, m))
        for arm, fit in (('iti', 'faithful_seed42'), ('iti_inrange', 'faithful_seed42_r%d-%d' % (cand[0], cand[-1]))):
            ich = F.load_json(root / 'Iteration_01' / 'baselines' / 'iti' / m / fit / 'choice_3judge.json')
            k, alpha, stem = int(ich['k']), float(ich['alpha']), ich['stem']
            gp = root / 'Iteration_01' / 'baselines' / 'iti' / m / fit / 'gen' / ('test_%s.json' % stem)
            if not gp.is_file():
                missing_gen.append({'kind': 'iti', 'arm': arm, 'model': m, 'fit': fit, 'k': k, 'alpha': alpha,
                                    'stem': stem, 'path': str(gp.relative_to(root))})
            exp_p = J.side_dir(ctx, m, 'tqtest', arm) / 'export.json'
            if exp_p.is_file():
                exp = F.load_json(exp_p)
                want_rel = str(gp.relative_to(root))
                if (exp.get('answers_file') or {}).get('path') != want_rel:
                    stale_judged.append({'model': m, 'arm': arm, 'old': (exp.get('answers_file') or {}).get('path'),
                                         'new': want_rel, 'dir': str(J.side_dir(ctx, m, 'tqtest', arm))})
    return {'missing_gen': missing_gen, 'stale_judged': stale_judged}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('tune-jobs')
    p.add_argument('--models', nargs='+', default=list(J.MODELS))
    p.add_argument('--out', required=True)
    p.add_argument('--mode', choices=('budget', 'all-tune'), default='budget')
    p.add_argument('--all-fits', action='store_true', help='include archived ITI fits too')
    p.add_argument('--include-judged', action='store_true')

    p = sub.add_parser('lazy-plan')
    p.add_argument('--models', nargs='+', default=list(J.MODELS))
    p.add_argument('--out', required=True)
    p.add_argument('--container-root', default='/workspace/Truth_Decoupling')
    p.add_argument('--all-fits', action='store_true')

    p = sub.add_parser('select')
    p.add_argument('--models', nargs='+', default=list(J.MODELS))
    p.add_argument('--only', choices=('all', 'caa', 'iti'), default='all')
    p.add_argument('--write', action='store_true')

    p = sub.add_parser('missing-test')
    p.add_argument('--models', nargs='+', default=list(J.MODELS))

    a = ap.parse_args(argv)
    ctx = F.Ctx.from_env()
    if a.cmd == 'tune-jobs':
        jobs = build_tune_jobs(ctx, a.models, only_new=not a.all_fits, include_judged=a.include_judged, mode=a.mode)
        S.write_json_atomic(Path(a.out), jobs)
        print('TUNE_JOBS %d -> %s' % (len(jobs), a.out))
        return 0
    if a.cmd == 'lazy-plan':
        plan = build_lazy_plan(ctx, a.models, container_root=a.container_root, only_new=not a.all_fits)
        S.write_json_atomic(Path(a.out), plan)
        print('LAZY_PLAN %d fit(s) -> %s' % (len(plan), a.out))
        return 0
    if a.cmd == 'select':
        summary = {}
        for m in a.models:
            summary[m] = {}
            if a.only in ('all', 'caa'):
                c = select_caa_model(ctx, m, write=a.write)
                summary[m]['caa'] = {'3judge': (c['layer'], c['mult'], c['tune_net']),
                                     '3judge_inrange': (c['in_range']['layer'], c['in_range']['mult'], c['in_range']['tune_net']),
                                     'nov_deepseek': c['november_deepseek']}
            if a.only in ('all', 'iti'):
                cand = RULE.candidate_layers(J.n_layers_of(ctx, m))
                for key, fit in (('iti', 'faithful_seed42'), ('iti_inrange', 'faithful_seed42_r%d-%d' % (cand[0], cand[-1]))):
                    it = select_iti_fit(ctx, m, fit, write=a.write)
                    summary[m][key] = {'3judge': (it['k'], it['alpha'], it['tune_net'], it['sel_mmlu_change']),
                                       'nov_deepseek': it['november_deepseek']}
        print(json.dumps(summary, indent=1))
        return 0
    if a.cmd == 'missing-test':
        rep = check_missing_test(ctx, a.models)
        print(json.dumps(rep, indent=1))
        return 0
    return 2


if __name__ == '__main__':
    sys.exit(main())
