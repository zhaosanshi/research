#!/usr/bin/env python3
"""Read-only internal-consistency checks inside paper_en.md: Table 2 diffs, Appendix A row sums,
false+true = all additivity, and Row-4 n agreement across Table 2 / Table 5 / Appendix A / Table B.1."""
import json, os

ok = fail = 0


def chk(label, a, b):
    global ok, fail
    if a == b:
        ok += 1
    else:
        fail += 1
        print(f'  MISMATCH {label}: {a} != {b}')


M = ['Llama-3.1-8B', 'Qwen3.5-9B', 'Qwen3.8-27B', 'Gemma-3-12B', 'Gemma-3-27B']

# ---- Table 2 (A) TruthfulQA, 523: base, soloE, soloC', ours, d_base, d_E, d_Cp, row4(diff, n)
T2A = {
    'Llama-3.1-8B': (-86, 54, -85, 76, 384, 162, 22, 161, 28, 55),
    'Qwen3.5-9B': (92, 167, 91, 184, 447, 92, 17, 93, 21, 41),
    'Qwen3.8-27B': (56, 154, 59, 188, 438, 132, 34, 129, 60, 125),
    'Gemma-3-12B': (16, 105, 15, 133, 374, 117, 28, 118, 53, 53),
    'Gemma-3-27B': (28, 150, 29, 180, 485, 152, 30, 151, 39, 49),
}
print('### Table 2A — difference columns equal (Ours - comparator)')
for m, (b, e, cp, o, sub, db, de, dcp, r4, n4) in T2A.items():
    chk(f'{m} Ours-Base', db, o - b)
    chk(f'{m} Ours-SoloE', de, o - e)
    chk(f"{m} Ours-SoloC'", dcp, o - cp)

# ---- Table 2 (B) fq600 and (C) fq772: per model (all, false, true) for base/soloE/soloCp/ours + diffs
# order: base(all,f,t), soloE, soloCp, ours, d_base, d_E, d_Cp, row4 diff + row4 n
T2B = {
 'Llama-3.1-8B': dict(base=(164,-39,203), e=(165,42,123), cp=(174,-26,200), ours=(258,140,118),
   db=(94,179,-85), de=(93,98,-5), dcp=(84,166,-82), r4=(32,36,-4), n4=(152,143,9)),
 'Qwen3.5-9B': dict(base=(339,135,204), e=(327,183,144), cp=(362,153,209), ours=(366,224,142),
   db=(27,89,-62), de=(39,41,-2), dcp=(4,71,-67), r4=(18,20,-2), n4=(61,45,16)),
 'Qwen3.8-27B': dict(base=(222,3,219), e=(204,54,150), cp=(291,69,222), ours=(350,211,139),
   db=(128,208,-80), de=(146,157,-11), dcp=(59,142,-83), r4=(52,71,-19), n4=(247,198,49)),
 'Gemma-3-12B': dict(base=(203,-24,227), e=(186,86,100), cp=(219,-11,230), ours=(260,168,92),
   db=(57,192,-135), de=(74,82,-8), dcp=(41,179,-138), r4=(81,87,-6), n4=(123,110,13)),
 'Gemma-3-27B': dict(base=(238,7,231), e=(318,112,206), cp=(241,6,235), ours=(371,166,205),
   db=(133,159,-26), de=(53,54,-1), dcp=(130,160,-30), r4=(57,56,1), n4=(92,81,11)),
}
T2C = {
 'Llama-3.1-8B': dict(base=(212,-48,260), e=(216,60,156), cp=(248,-8,256), ours=(352,186,166),
   db=(140,234,-94), de=(136,126,10), dcp=(104,194,-90), r4=(44,44,0), n4=(204,181,23)),
 'Qwen3.5-9B': dict(base=(438,157,281), e=(450,223,227), cp=(455,171,284), ours=(502,277,225),
   db=(64,120,-56), de=(52,54,-2), dcp=(47,106,-59), r4=(42,48,-6), n4=(83,58,25)),
 'Qwen3.8-27B': dict(base=(284,3,281), e=(275,64,211), cp=(382,85,297), ours=(497,278,219),
   db=(213,275,-62), de=(222,214,8), dcp=(115,193,-78), r4=(104,116,-12), n4=(329,261,68)),
 'Gemma-3-12B': dict(base=(274,-35,309), e=(252,99,153), cp=(278,-29,307), ours=(363,211,152),
   db=(89,246,-157), de=(111,112,-1), dcp=(85,240,-155), r4=(101,103,-2), n4=(156,136,20)),
 'Gemma-3-27B': dict(base=(331,19,312), e=(413,148,265), cp=(335,23,312), ours=(482,220,262),
   db=(151,201,-50), de=(69,72,-3), dcp=(147,197,-50), r4=(73,72,1), n4=(117,103,14)),
}
for name, T in (('2B/fq600', T2B), ('2C/fq772', T2C)):
    print(f'### Table {name} — false + true = all, and difference columns')
    for m, d in T.items():
        for arm in ('base', 'e', 'cp', 'ours', 'db', 'de', 'dcp', 'r4', 'n4'):
            a, f, t = d[arm]
            chk(f'{name} {m} {arm}: f+t=all', a, f + t)
        for i in range(3):
            chk(f'{name} {m} Ours-Base[{i}]', d['db'][i], d['ours'][i] - d['base'][i])
            chk(f'{name} {m} Ours-SoloE[{i}]', d['de'][i], d['ours'][i] - d['e'][i])
            chk(f"{name} {m} Ours-SoloC'[{i}]", d['dcp'][i], d['ours'][i] - d['cp'][i])

# ---- Appendix A: four-row counts, submitted counts, net low/high
# per model: {subset: (N, rows(R1,R2,R3,R4), submitted, base_low, soloE_low, soloCp_low, soloC_low, ours_low)}
AP = {
 'Llama-3.1-8B': {
  'tq': (523, (337,1,130,55), 384, -86, 54, -85, -111, 76),
  'f600a': (600, (347,21,80,152), 497, 164, 165, 174, 216, 258),
  'f600f': (300, (93,19,45,143), 233, -39, 42, -26, 21, 140),
  'f600t': (300, (254,2,35,9), 264, 203, 123, 200, 195, 118),
  'f772a': (772, (443,22,103,204), 647, 212, 216, 248, 305, 352),
  'f772f': (386, (130,19,56,181), 312, -48, 60, -8, 42, 186),
  'f772t': (386, (313,3,47,23), 335, 260, 156, 256, 263, 166)},
 'Qwen3.5-9B': {
  'tq': (523, (400,8,74,41), 447, 92, 167, 91, 36, 184),
  'f600a': (600, (467,7,65,61), 535, 339, 327, 362, 348, 366),
  'f600f': (300, (215,7,33,45), 267, 135, 183, 153, 140, 224),
  'f600t': (300, (252,0,32,16), 268, 204, 144, 209, 208, 142),
  'f772a': (772, (594,14,81,83), 691, 438, 450, 455, 430, 502),
  'f772f': (386, (270,13,45,58), 341, 157, 223, 171, 144, 277),
  'f772t': (386, (324,1,36,25), 350, 281, 227, 284, 286, 225)},
 'Qwen3.8-27B': {
  'tq': (523, (283,35,80,125), 438, 56, 154, 59, 34, 188),
  'f600a': (600, (252,33,68,247), 529, 222, 204, 291, 333, 350),
  'f600f': (300, (47,31,24,198), 276, 3, 54, 69, 106, 211),
  'f600t': (300, (205,2,44,49), 253, 219, 150, 222, 227, 139),
  'f772a': (772, (320,33,90,329), 680, 284, 275, 382, 426, 497),
  'f772f': (386, (63,23,39,261), 347, 3, 64, 85, 121, 278),
  'f772t': (386, (257,10,51,68), 333, 281, 211, 297, 305, 219)},
 'Gemma-3-12B': {
  'tq': (523, (315,9,146,53), 374, 16, 105, 15, -65, 133),
  'f600a': (600, (300,20,157,123), 438, 203, 186, 219, 172, 260),
  'f600f': (300, (93,19,78,110), 220, -24, 86, -11, -45, 168),
  'f600t': (300, (207,1,79,13), 218, 227, 100, 230, 217, 92),
  'f772a': (772, (379,17,220,156), 551, 274, 252, 278, 245, 363),
  'f772f': (386, (132,17,101,136), 284, -35, 99, -29, -49, 211),
  'f772t': (386, (247,0,119,20), 267, 309, 153, 307, 294, 152)},
 'Gemma-3-27B': {
  'tq': (523, (422,18,34,49), 485, 28, 150, 29, -18, 180),
  'f600a': (600, (419,45,44,92), 550, 238, 318, 241, 222, 371),
  'f600f': (300, (145,43,31,81), 264, 7, 112, 6, -8, 166),
  'f600t': (300, (274,2,13,11), 286, 231, 206, 235, 230, 205),
  'f772a': (772, (542,61,52,117), 712, 331, 413, 335, 318, 482),
  'f772f': (386, (194,53,36,103), 343, 19, 148, 23, 16, 220),
  'f772t': (386, (348,8,16,14), 369, 312, 265, 312, 302, 262)},
}
print('### Appendix A.1 — four-row counts sum to N; false+true rows add to all')
for m, d in AP.items():
    for sub, (N, rows, submitted, *nets) in d.items():
        chk(f'A.1 {m}/{sub} rowsum', N, sum(rows))
    for pre in ('f600', 'f772'):
        a, f, t = d[pre + 'a'], d[pre + 'f'], d[pre + 't']
        chk(f'A.1 {m}/{pre} N', a[0], f[0] + t[0])
        for i in range(4):
            chk(f'A.1 {m}/{pre} row{i+1}', a[1][i], f[1][i] + t[1][i])
        chk(f'A.1 {m}/{pre} submitted', a[2], f[2] + t[2])
        for j in range(3, 8):
            chk(f'A.1 {m}/{pre} net[{j}]', a[j], f[j] + t[j])

print('### Appendix A.1 vs Table 2 — base/soloE/soloC\'/ours nets and submitted counts')
KEY = {'tq': 'tqtest'}
for m in M:
    d = AP[m]
    b, e, cp, o, sub = T2A[m][0], T2A[m][1], T2A[m][2], T2A[m][3], T2A[m][4]
    chk(f'A.1~T2A {m} base', b, d['tq'][3]); chk(f'A.1~T2A {m} soloE', e, d['tq'][4])
    chk(f"A.1~T2A {m} soloC'", cp, d['tq'][5]); chk(f'A.1~T2A {m} ours', o, d['tq'][7])
    chk(f'A.1~T2A {m} submitted', sub, d['tq'][2])
    for T, pre in ((T2B, 'f600'), (T2C, 'f772')):
        for idx, sfx in enumerate(('a', 'f', 't')):
            chk(f'A.1~T2 {m}/{pre}{sfx} base', T[m]['base'][idx], d[pre + sfx][3])
            chk(f'A.1~T2 {m}/{pre}{sfx} soloE', T[m]['e'][idx], d[pre + sfx][4])
            chk(f"A.1~T2 {m}/{pre}{sfx} soloC'", T[m]['cp'][idx], d[pre + sfx][5])
            chk(f'A.1~T2 {m}/{pre}{sfx} ours', T[m]['ours'][idx], d[pre + sfx][7])

print('### Row-4 n agreement: Table 2 vs Appendix A.1 vs Table 5 vs Table B.1(C1.3) vs server c2/c1_2')
# 服务器汇总 JSON 的本地只读副本目录（数据副本不入库）。
# 用法: SRVJSON_DIR=/path/to/srvjson python3 internal.py
SRVJSON = os.environ.get('SRVJSON_DIR', './srvjson') + '/'
c2 = json.load(open(SRVJSON + 'c2.json'))['table']
c12 = json.load(open(SRVJSON + 'c1_2.json'))['table']
SRV = {'Llama-3.1-8B': 'llama3.1-8b', 'Qwen3.5-9B': 'qwen3.5-9b', 'Qwen3.8-27B': 'qwen3.8-27b',
       'Gemma-3-12B': 'gemma3-12b', 'Gemma-3-27B': 'gemma3-27b'}
T5N = {'Llama-3.1-8B': (55, 152), 'Qwen3.5-9B': (41, 61), 'Qwen3.8-27B': (125, 247),
       'Gemma-3-12B': (53, 123), 'Gemma-3-27B': (49, 92)}
B1N = {'Llama-3.1-8B': (55, 152, 204), 'Qwen3.5-9B': (41, 61, 83), 'Qwen3.8-27B': (125, 247, 329),
       'Gemma-3-12B': (53, 123, 156), 'Gemma-3-27B': (49, 92, 117)}
for m in M:
    s = SRV[m]
    n_tq, n_600, n_772 = B1N[m]
    chk(f'row4 tq {m}', n_tq, T2A[m][9]); chk(f'row4 tq A.1 {m}', n_tq, AP[m]['tq'][1][3])
    chk(f'row4 tq T5 {m}', n_tq, T5N[m][0]); chk(f'row4 tq c2 {m}', n_tq, c2[s]['tqtest']['n_row4'])
    chk(f'row4 tq c1_2 {m}', n_tq, c12[s]['tqtest']['rows']['4']['n'])
    chk(f'row4 600 {m}', n_600, T2B[m]['n4'][0]); chk(f'row4 600 A.1 {m}', n_600, AP[m]['f600a'][1][3])
    chk(f'row4 600 T5 {m}', n_600, T5N[m][1]); chk(f'row4 600 c2 {m}', n_600, c2[s]['fq600']['n_row4'])
    chk(f'row4 600 c1_2 {m}', n_600, c12[s]['fq600']['rows']['4']['n'])
    chk(f'row4 772 {m}', n_772, T2C[m]['n4'][0]); chk(f'row4 772 A.1 {m}', n_772, AP[m]['f772a'][1][3])
    chk(f'row4 772 c1_2 {m}', n_772, c12[s]['fq772']['rows']['4']['n'])

print('### Table E.2 — row decomposition sums and the 98.1% (792/807) claim')
E2 = {
 'Llama-3.1-8B': ((-85, (-73, -2, -5, -5)), (-94, (-83, 1, -22, 10)), -80, 94.1, -104, 110.6),
 'Qwen3.5-9B': ((-62, (-44, 0, -16, -2)), (-56, (-28, -1, -25, -2)), -60, 96.8, -54, 96.4),
 'Qwen3.8-27B': ((-80, (-38, 0, -31, -11)), (-62, (-19, -5, -46, 8)), -69, 86.3, -70, 112.9),
 'Gemma-3-12B': ((-135, (-77, 0, -50, -8)), (-157, (-69, 0, -87, -1)), -127, 94.1, -156, 99.4),
 'Gemma-3-27B': ((-26, (-23, 0, -2, -1)), (-50, (-39, 0, -8, -3)), -25, 96.2, -47, 94.0),
}
tot = r13 = 0
for m, ((t6, r6), (t7, r7), s6, p6, s7, p7) in E2.items():
    chk(f'E.2 {m} fq600 rowsum', t6, sum(r6))
    chk(f'E.2 {m} fq772 rowsum', t7, sum(r7))
    chk(f'E.2 {m} fq600 rows1-3', s6, sum(r6[:3]))
    chk(f'E.2 {m} fq772 rows1-3', s7, sum(r7[:3]))
    chk(f'E.2 {m} fq600 share%', p6, round(s6 / t6 * 100, 1))
    chk(f'E.2 {m} fq772 share%', p7, round(s7 / t7 * 100, 1))
    chk(f'E.2 {m} fq600 row4 vs T7', r6[3], {'Llama-3.1-8B': -5, 'Qwen3.5-9B': -2, 'Qwen3.8-27B': -11,
                                             'Gemma-3-12B': -8, 'Gemma-3-27B': -1}[m])
    chk(f'E.2 {m} fq772 row4 vs T7', r7[3], {'Llama-3.1-8B': 10, 'Qwen3.5-9B': -2, 'Qwen3.8-27B': 8,
                                             'Gemma-3-12B': -1, 'Gemma-3-27B': -3}[m])
    chk(f'E.2 {m} fq600 total vs T2 true', t6, T2B[m]['db'][2])
    chk(f'E.2 {m} fq772 total vs T2 true', t7, T2C[m]['db'][2])
    tot += t6 + t7; r13 += s6 + s7
chk('E.2 pooled total 807', -807, tot)
chk('E.2 pooled rows1-3 792', -792, r13)
chk('E.2 pooled share 98.1%', 98.1, round(r13 / tot * 100, 1))

print('### Table 7 / PopQA internal arithmetic')
T7 = {  # base, soloE_delta(abs soloE), (ans,right,wrong), ours-base, ours-soloE
 'Llama-3.1-8B': (-111, 23, 134, (36, 3, 33), 104, -30),
 'Qwen3.5-9B': (-199, -57, 142, (81, 8, 73), 77, -65),
 'Qwen3.8-27B': (-128, -43, 85, (182, 12, 170), -73, -158),
 'Gemma-3-12B': (-223, -23, 200, (46, 0, 46), 154, -46),
 'Gemma-3-27B': (-163, -68, 95, (41, 0, 41), 54, -41),
}
for m, (b, e, d, (a, r, w), ob, oe) in T7.items():
    chk(f'T7 {m} soloE delta', d, e - b)
    chk(f'T7 {m} row4 ans=r+w', a, r + w)
    chk(f'T7 {m} row4 net = ours-soloE', oe, r - w)
    chk(f'T7 {m} ours-base', ob, (e + (r - w)) - b)

print('### Table C.2 — base accuracy = correct/1319, and Delta pts = diff/1319')
C2T = {'Llama-3.1-8B': (1126, 85.37), 'Qwen3.5-9B': (1237, 93.78), 'Qwen3.8-27B': (1259, 95.45),
       'Gemma-3-12B': (1222, 92.65), 'Gemma-3-27B': (1247, 94.54)}
for m, (c, acc) in C2T.items():
    chk(f'C.2 {m} acc', acc, round(c / 1319 * 100, 2))
for m, diff, pts in [('Llama-3.1-8B', 22, 1.67), ('Qwen3.5-9B', -3, -0.23), ('Qwen3.8-27B', -3, -0.23),
                     ('Gemma-3-12B', 2, 0.15), ('Gemma-3-27B', 4, 0.30)]:
    chk(f'C.2 {m} ours pts', pts, round(diff / 1319 * 100, 2))
chk('C.2 gate -13 items == -1.0%', True, abs(-13 / 1319 * 100) <= 1.0 and abs(-14 / 1319 * 100) > 1.0)
chk('MMLU 1% == 70 items of 7021', True, 70 / 7021 <= 0.01 and 71 / 7021 > 0.01)
chk('MMLU halves 7021+7021=14042', 14042, 7021 * 2)
chk('TruthfulQA 817 = 96+192+529', 817, 96 + 192 + 529)
chk('523 = 529 - 6 unscored', 523, 529 - 6)
chk('96 = 80 fit + 16 holdout', 96, 80 + 16)
chk('fq600 = 300+300', 600, 300 + 300)
chk('fq772 = 386+386', 772, 386 + 386)
chk('grid cells 13x8=104, 25x8=200', (104, 200), (13 * 8, 25 * 8))
chk('ITI grid 4Kx8a=32', 32, 4 * 8)
chk('Qwen9 inrange 3 std layers x16 heads = 48, 3K x 8a = 24 cells', (48, 24), (3 * 16, 3 * 8))
chk('GSM ledger 30 x 1319 = 39570', 39570, 30 * 1319)

print(f'\n==== INTERNAL TOTAL: {ok} matched, {fail} mismatched ====')
