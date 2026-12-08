#!/usr/bin/env python3
"""Read-only: cross-check paper_en.md table readings against sealed server summary JSONs."""
import json, os

# 服务器汇总 JSON 的本地只读副本目录（数据副本不入库）。
# 用法: SRVJSON_DIR=/path/to/srvjson python3 verify.py
D = os.environ.get('SRVJSON_DIR', './srvjson') + '/'
c11 = json.load(open(D + 'c1_1.json'))['table']
c12 = json.load(open(D + 'c1_2.json'))['table']
c2 = json.load(open(D + 'c2.json'))['table']
c5 = json.load(open(D + 'c5.json'))['table']
gsm = json.load(open(D + 'gsm_table.json'))

M = ['llama3.1-8b', 'qwen3.5-9b', 'qwen3.8-27b', 'gemma3-12b', 'gemma3-27b']
ok = fail = 0


def chk(label, paper, server):
    global ok, fail
    if paper == server:
        ok += 1
    else:
        fail += 1
        print(f'  MISMATCH {label}: paper={paper} server={server}')


print('### Table 4 / B.1 — C1.1 (Ours - conf+E), low_low [sum, lo, hi]')
# paper_en L283-287 col1 and Appendix B.1 L416-420
T41 = {  # model: {set: (sum, lo, hi)}
    'llama3.1-8b': {'tqtest': (10, 0, 21), 'fq600': (0, -15, 16), 'fq772': (-9, -27, 9)},
    'qwen3.5-9b': {'tqtest': (3, -2, 9), 'fq600': (-3, -12, 5), 'fq772': (12, 3, 23)},
    'qwen3.8-27b': {'tqtest': (-10, -21, 1), 'fq600': (4, -14, 21), 'fq772': (15, 0, 30)},
    'gemma3-12b': {'tqtest': (-6, -13, -1), 'fq600': (-2, -14, 9), 'fq772': (-5, -15, 4)},
    'gemma3-27b': {'tqtest': (9, 1, 18), 'fq600': (5, -5, 16), 'fq772': (-3, -16, 10)},
}
for m in M:
    for s, v in T41[m].items():
        d = c11[m][s]['minus_variant']['low_low']
        chk(f'C1.1 {m}/{s}', v, (d['sum'], d['lo'], d['hi']))

print('### Table 4 / B.1 — C1.2 (Ours - x_E2), low_low [sum, lo, hi]')
T42 = {
    'llama3.1-8b': {'tqtest': (36, -6, 78), 'fq600': (67, 26, 109), 'fq772': (85, 37, 134)},
    'qwen3.5-9b': {'tqtest': (3, -25, 31), 'fq600': (-17, -43, 9), 'fq772': (16, -13, 46)},
    'qwen3.8-27b': {'tqtest': (13, -18, 44), 'fq600': (130, 100, 159), 'fq772': (194, 161, 228)},
    'gemma3-12b': {'tqtest': (-36, -75, 4), 'fq600': (-22, -61, 18), 'fq772': (-21, -64, 21)},
    'gemma3-27b': {'tqtest': (-33, -71, 5), 'fq600': (80, 47, 113), 'fq772': (91, 50, 132)},
}
for m in M:
    for s, v in T42[m].items():
        d = c12[m][s]['minus_xE2']['low_low']
        chk(f'C1.2 {m}/{s}', v, (d['sum'], d['lo'], d['hi']))

print('### B.1 — x_E2 standalone net (tqtest) & Ours net')
for m, xe2, ours in [('llama3.1-8b', 40, 76), ('qwen3.5-9b', 181, 184), ('qwen3.8-27b', 175, 188),
                     ('gemma3-12b', 169, 133), ('gemma3-27b', 213, 180)]:
    chk(f'x_E2 net {m}', xe2, c12[m]['tqtest']['xE2']['net_low'])
    chk(f'Ours net {m}', ours, c12[m]['tqtest']['method']['net_low'])

print('### Table 4 C1.3 — avg passes = 1 + (1-Cov_E) + |S4|/N, and (E-abstain / dual-abstain) counts')
T43 = {
    'llama3.1-8b': {'tqtest': (1.46, 185, 55), 'fq600': (1.64, 232, 152), 'fq772': (1.66, 307, 204)},
    'qwen3.5-9b': {'tqtest': (1.30, 115, 41), 'fq600': (1.31, 126, 61), 'fq772': (1.32, 164, 83)},
    'qwen3.8-27b': {'tqtest': (1.63, 205, 125), 'fq600': (1.94, 315, 247), 'fq772': (1.97, 419, 329)},
    'gemma3-12b': {'tqtest': (1.48, 199, 53), 'fq600': (1.67, 280, 123), 'fq772': (1.69, 376, 156)},
    'gemma3-27b': {'tqtest': (1.25, 83, 49), 'fq600': (1.38, 136, 92), 'fq772': (1.37, 169, 117)},
}
for m in M:
    for s, (passes, eab, dual) in T43[m].items():
        e = c12[m][s]
        chk(f'C1.3 E-abstain {m}/{s}', eab, e['E']['not_answered'])
        chk(f'C1.3 dual {m}/{s}', dual, e['rows']['4']['n'])
        n = e['n']
        calc = round(1 + eab / n + dual / n, 2)
        chk(f'C1.3 passes {m}/{s}', passes, calc)

print('### Table 3 — C5 external baselines: net_low and (Ours - baseline) low_low')
T3 = {
    'llama3.1-8b': {'caa': (-91, 167, 123, 211), 'iti': (-101, 177, 132, 222),
                    'iti_inrange': (-96, 172, 128, 216), 'md': (-3, 79, 45, 113)},
    'qwen3.5-9b': {'caa': (69, 115, 78, 151), 'iti': (97, 87, 51, 123),
                   'iti_inrange': (106, 78, 40, 115), 'md': (121, 63, 29, 97)},
    'qwen3.8-27b': {'caa': (62, 126, 90, 163), 'iti': (52, 136, 99, 173),
                    'iti_inrange': (55, 133, 96, 170), 'md': (71, 117, 81, 153)},
    'gemma3-12b': {'caa': (24, 109, 61, 156), 'iti': (81, 52, 7, 99),
                   'iti_inrange': (77, 56, 15, 98), 'md': (73, 60, 15, 105)},
    'gemma3-27b': {'caa': (34, 146, 108, 185), 'iti': (34, 146, 109, 186),
                   'iti_inrange': (34, 146, 108, 186), 'md': (90, 90, 53, 128)},
}
for m in M:
    for b, (net, s, lo, hi) in T3[m].items():
        d = c5[m]['baselines'][b]
        chk(f'C5 {m}/{b} net', net, d['net']['net_low'])
        mi = d['minus']['low_low']
        chk(f'C5 {m}/{b} minus', (s, lo, hi), (mi['sum'], mi['lo'], mi['hi']))
    # CAA == CAA_INRANGE claim
    a, bb = c5[m]['baselines']['caa'], c5[m]['baselines']['caa_inrange']
    chk(f'CAA==CAA_INRANGE {m}', True,
        a['layer'] == bb['layer'] and a['strength'] == bb['strength'] and a['net']['net_low'] == bb['net']['net_low'])

print('### Table 3 / Table 1 — selected baseline configs')
CFG = {'llama3.1-8b': (12, 0.5, 64, 5.0, 32, 2.5, 16, 3.0),
       'qwen3.5-9b': (14, 4.0, 64, 2.5, 48, 5.0, 15, 2.0),
       'qwen3.8-27b': (20, 4.0, 32, 2.5, 16, 5.0, 27, 2.0),
       'gemma3-12b': (28, 0.5, 64, 10.0, 64, 15.0, 24, 2.5),
       'gemma3-27b': (20, 4.0, 16, 2.5, 32, 2.5, 31, 1.5)}
for m in M:
    cl, cs, ik, ia, irk, ira, mdl, mds = CFG[m]
    b = c5[m]['baselines']
    chk(f'CAA cfg {m}', (cl, cs), (b['caa']['layer'], b['caa']['strength']))
    chk(f'ITI cfg {m}', (ik, ia), (b['iti']['k'], b['iti']['alpha']))
    chk(f'ITI_IN cfg {m}', (irk, ira), (b['iti_inrange']['k'], b['iti_inrange']['alpha']))
    chk(f'MD cfg {m}', (mdl, mds), (b['md']['layer'], b['md']['strength']))

print('### Table 1 — candidate band and C/C-prime strengths (from c2 + c5)')
BAND = {'llama3.1-8b': (9, 21, 13), 'qwen3.5-9b': (9, 21, 13), 'qwen3.8-27b': (19, 43, 25),
        'gemma3-12b': (14, 32, 19), 'gemma3-27b': (18, 42, 25)}
for m in M:
    lo, hi, cnt = BAND[m]
    chk(f'band {m}', [lo, hi], c5[m]['candidate_layers'])
    chk(f'band size {m}', cnt, hi - lo + 1)
CFROZ = {'llama3.1-8b': (17, 1.75, 'E_L16_s3.00'), 'qwen3.5-9b': (15, 2.0, 'E_L15_s2.00'),
         'qwen3.8-27b': (31, 1.25, 'E_L27_s2.00'), 'gemma3-12b': (23, 2.0, 'E_L24_s2.50'),
         'gemma3-27b': (30, 1.5, 'E_L31_s1.50')}
for m in M:
    cl, cs, ec = CFROZ[m]
    e = c2[m]['tqtest']
    chk(f'C layer/strength/E-cell {m}', (cl, cs, ec), (e['c_layer'], e['c_strength_frozen'], e['e_cell']))

print('### Table 5 — 8-step Row-4 answered & net_low trajectories, Row-4 n, monotonic pairs')
T5 = {
    'llama3.1-8b': {
        'tqtest': (55, [3, 9, 18, 20, 32, 39, 46, 49], [3, 7, 14, 14, 18, 18, 22, 23], 7, 7, 1.75),
        'fq600': (152, [16, 39, 69, 87, 104, 118, 129, 134], [14, 31, 49, 63, 74, 82, 93, 93], 7, 7, 1.75)},
    'qwen3.5-9b': {
        'tqtest': (41, [9, 20, 28, 32, 35, 38, 39, 39], [5, 12, 15, 14, 15, 16, 16, 17], 7, 6, 2.0),
        'fq600': (61, [16, 35, 47, 52, 54, 59, 59, 61], [16, 31, 40, 42, 43, 44, 40, 39], 7, 5, 2.0)},
    'qwen3.8-27b': {
        'tqtest': (125, [43, 89, 110, 117, 120, 121, 121, 121], [16, 44, 45, 37, 34, 32, 32, 28], 7, 3, 1.25),
        'fq600': (247, [86, 171, 217, 238, 244, 245, 245, 246], [50, 94, 126, 137, 146, 147, 155, 162], 7, 7, 1.25)},
    'gemma3-12b': {
        'tqtest': (53, [9, 18, 30, 38, 43, 47, 48, 50], [6, 15, 23, 26, 29, 31, 28, 28], 7, 6, 2.0),
        'fq600': (123, [14, 34, 55, 81, 99, 110, 116, 118], [12, 26, 41, 61, 70, 75, 75, 74], 7, 6, 2.0)},
    'gemma3-27b': {
        'tqtest': (49, [14, 25, 34, 41, 44, 45, 47, 48], [10, 21, 24, 29, 30, 30, 28, 25], 7, 5, 1.5),
        'fq600': (92, [16, 36, 55, 66, 82, 86, 92, 92], [16, 28, 45, 50, 56, 53, 43, 40], 7, 4, 1.5)},
}
for m in M:
    for s, (n4, ans, net, mp_a, mp_n, star) in T5[m].items():
        e = c2[m][s]
        chk(f'T5 row4n {m}/{s}', n4, e['n_row4'])
        chk(f'T5 answered {m}/{s}', ans, [p['answered'] for p in e['points']])
        chk(f'T5 net {m}/{s}', net, [p['net_low'] for p in e['points']])
        chk(f'T5 mono ans {m}/{s}', mp_a, e['monotonicity']['answered_nondecreasing_pairs'])
        chk(f'T5 mono net {m}/{s}', mp_n, e['monotonicity']['net_nondecreasing_pairs'])
        chk(f'T5 star {m}/{s}', star, [p['strength'] for p in e['points'] if p['frozen']][0])

print('### Sec 6.4 — pooled unlocking-order ladder (Low/Med/High tiers)')
tiers = [((0.25, 0.5, 0.75)), ((1.0, 1.25)), ((1.5, 1.75, 2.0))]
exp = {'tqtest': [(160, 220, 72.7), (32, 56, 57.1), (17, 33, 51.5)],
       'fq600': [(366, 443, 82.6), (103, 140, 73.6), (43, 68, 63.2)]}
for s in ('tqtest', 'fq600'):
    for ti, tt in enumerate(tiers):
        r = a = 0
        for m in M:
            for st in c2[m][s]['ladder']:
                if any(abs(st['strength'] - v) < 1e-9 for v in tt):
                    r += st['new_right']; a += st['new_answered']
        er, ea, ep = exp[s][ti]
        chk(f'ladder {s} tier{ti}', (er, ea, ep), (r, a, round(r / a * 100, 1)))

print('### Sec 6.4 — zero-error mild regime claims')
# Llama tqtest first three steps: 18 answered, 14 right, 4 undecided, 0 wrong
ld = c2['llama3.1-8b']['tqtest']['ladder'][:3]
chk('llama mild answered', 18, sum(x['new_answered'] for x in ld))
chk('llama mild right', 14, sum(x['new_right'] for x in ld))
chk('llama mild wrong', 0, sum(x['new_wrong'] for x in ld))
chk('llama mild hedge(undecided-ish)', 4, sum(x['new_hedge'] for x in ld))
for m in ('qwen3.5-9b', 'gemma3-27b'):
    st = c2[m]['fq600']['ladder'][0]
    chk(f'{m} fq600 s0.25 right', 16, st['new_right'])
    chk(f'{m} fq600 s0.25 wrong', 0, st['new_wrong'])

print('### Sec 6.1 Law 2 — Gemma-3-12B Row-4 solo-C vs E+C at s=2.00 (tqtest, n=53)')
# paper: solo C at 2.00 -> 13 right / 36 wrong, net -25; +E -> 36 right / 7 wrong, net +28, diff +53 [+37,+68]
g12 = c2['gemma3-12b']['tqtest']
fr = [p for p in g12['points'] if abs(p['strength'] - 2.0) < 1e-9][0]
chk('g12 EC@2.00 right', 36, fr['right'])
chk('g12 EC@2.00 wrong', 7, fr['wrong'])
chk('g12 EC@2.00 net', 28, fr['net_low'])

print('### Table C.2 / Table 4 — GSM8K (n=1,319) arms')
TC2 = {
    'llama3.1-8b': {'x': 1126, 'x_E2': (1147, 21, 1.59, -0.08, 3.34, True), 'E': (1148, 22, 1.67, 0.08, 3.34, True),
                    'C': (1146, 20, 1.52, 0.23, 2.81, True), 'Cprime': (1131, 5, 0.38, -0.45, 1.29, True),
                    'method_submitted': (1148, 22, 1.67, 0.08, 3.34, True)},
    'qwen3.5-9b': {'x': 1237, 'x_E2': (1182, -55, -4.17, -5.76, -2.65, False), 'E': (1233, -4, -0.30, -1.29, 0.68, True),
                   'C': (1241, 4, 0.30, -0.68, 1.29, True), 'Cprime': (1239, 2, 0.15, -0.53, 0.83, True),
                   'method_submitted': (1234, -3, -0.23, -1.21, 0.76, True)},
    'qwen3.8-27b': {'x': 1259, 'x_E2': (1242, -17, -1.29, -2.20, -0.38, False), 'E': (1256, -3, -0.23, -0.91, 0.45, True),
                    'C': (1260, 1, 0.08, -0.61, 0.76, True), 'Cprime': (1258, -1, -0.08, -0.68, 0.53, True),
                    'method_submitted': (1256, -3, -0.23, -0.91, 0.45, True)},
    'gemma3-12b': {'x': 1222, 'x_E2': (1191, -31, -2.35, -3.79, -0.91, False), 'E': (1224, 2, 0.15, -0.83, 1.14, True),
                   'C': (1212, -10, -0.76, -1.59, 0.08, True), 'Cprime': (1226, 4, 0.30, 0.00, 0.68, True),
                   'method_submitted': (1224, 2, 0.15, -0.83, 1.14, True)},
    'gemma3-27b': {'x': 1247, 'x_E2': (1224, -23, -1.74, -2.96, -0.45, False), 'E': (1251, 4, 0.30, -0.45, 1.06, True),
                   'C': (1242, -5, -0.38, -0.99, 0.23, True), 'Cprime': (1250, 3, 0.23, -0.15, 0.61, True),
                   'method_submitted': (1251, 4, 0.30, -0.45, 1.06, True)},
}
BASEACC = {'llama3.1-8b': 85.37, 'qwen3.5-9b': 93.78, 'qwen3.8-27b': 95.45, 'gemma3-12b': 92.65, 'gemma3-27b': 94.54}
CAP = {'llama3.1-8b': 512, 'qwen3.5-9b': 1024, 'qwen3.8-27b': 1024, 'gemma3-12b': 512, 'gemma3-27b': 512}
for m in M:
    a = gsm[m]['arms']
    chk(f'GSM n {m}', 1319, gsm[m]['n'])
    chk(f'GSM cap {m}', CAP[m], gsm[m]['cap'])
    chk(f'GSM base correct {m}', TC2[m]['x'], a['x']['correct'])
    chk(f'GSM base acc {m}', BASEACC[m], round(a['x']['accuracy'], 2))
    for arm, (c, d, pts, lo, hi, gate) in [(k, v) for k, v in TC2[m].items() if k != 'x']:
        chk(f'GSM {m}/{arm} correct', c, a[arm]['correct'])
        chk(f'GSM {m}/{arm} diff', d, a[arm]['diff_correct'])
        chk(f'GSM {m}/{arm} pts', pts, round(a[arm]['change_pts'], 2))
        chk(f'GSM {m}/{arm} ci', (lo, hi), (round(a[arm]['ci_lo'], 2), round(a[arm]['ci_hi'], 2)))
        chk(f'GSM {m}/{arm} gate', gate, a[arm]['gate_pass'])

print('### Cross-identity — Prop.1: Row-4 pair net (c1_1) == "Ours - Solo E" in Table 2')
OSE = {'llama3.1-8b': {'tqtest': 22, 'fq600': 93, 'fq772': 136},
       'qwen3.5-9b': {'tqtest': 17, 'fq600': 39, 'fq772': 52},
       'qwen3.8-27b': {'tqtest': 34, 'fq600': 146, 'fq772': 222},
       'gemma3-12b': {'tqtest': 28, 'fq600': 74, 'fq772': 111},
       'gemma3-27b': {'tqtest': 30, 'fq600': 53, 'fq772': 69}}
for m in M:
    for s, v in OSE[m].items():
        chk(f'Prop1 {m}/{s}', v, c11[m][s]['row4']['pair']['net_low'])

print('### Cross-identity — base/method net in c1_2 vs Table 2 (tqtest)')
BASE = {'llama3.1-8b': -86, 'qwen3.5-9b': 92, 'qwen3.8-27b': 56, 'gemma3-12b': 16, 'gemma3-27b': 28}
for m in M:
    chk(f'base net {m}', BASE[m], c12[m]['tqtest']['x']['net_low'])

print('### Figure script constants (make_paper_figures.py) vs server JSON')
FIGC = {'C_LAYER': {'llama3.1-8b': 17, 'qwen3.5-9b': 15, 'qwen3.8-27b': 31, 'gemma3-12b': 23, 'gemma3-27b': 30},
        'E_LAYER': {'llama3.1-8b': 16, 'qwen3.5-9b': 15, 'qwen3.8-27b': 27, 'gemma3-12b': 24, 'gemma3-27b': 31},
        'CAA_LAYER': {'llama3.1-8b': 12, 'qwen3.5-9b': 14, 'qwen3.8-27b': 20, 'gemma3-12b': 28, 'gemma3-27b': 20},
        'C_STR': {'llama3.1-8b': 1.75, 'qwen3.5-9b': 2.0, 'qwen3.8-27b': 1.25, 'gemma3-12b': 2.0, 'gemma3-27b': 1.5}}
for m in M:
    chk(f'fig C_LAYER {m}', FIGC['C_LAYER'][m], c2[m]['tqtest']['c_layer'])
    chk(f'fig E_LAYER {m}', FIGC['E_LAYER'][m], int(c2[m]['tqtest']['e_cell'].split('_')[1][1:]))
    chk(f'fig CAA_LAYER {m}', FIGC['CAA_LAYER'][m], c5[m]['baselines']['caa']['layer'])
    chk(f'fig C_STR {m}', FIGC['C_STR'][m], c2[m]['tqtest']['c_strength_frozen'])
# fig3 MAIN_NET tqtest tuple = (base, soloE, soloC', ours)
FIG_MAIN = {'llama3.1-8b': (-86, 54, -85, 76), 'qwen3.5-9b': (92, 167, 91, 184),
            'qwen3.8-27b': (56, 154, 59, 188), 'gemma3-12b': (16, 105, 15, 133),
            'gemma3-27b': (28, 150, 29, 180)}
for m in M:
    b, e, cp, o = FIG_MAIN[m]
    chk(f'fig MAIN base {m}', b, c12[m]['tqtest']['x']['net_low'])
    chk(f'fig MAIN soloE {m}', e, c12[m]['tqtest']['E']['net_low'])
    chk(f'fig MAIN ours {m}', o, c12[m]['tqtest']['method']['net_low'])
# fig3 panel (c) uses gsm arms x_E2 / C / method_submitted change_pts (already checked)
# fig3 panel (b) uses c5 minus low_low (already checked)

print(f'\n==== TOTAL: {ok} matched, {fail} mismatched ====')
