#!/usr/bin/env python3
# q9e9_test_table_1202.py -- by the executor (Claude Opus 5.5), 2026-12-03 Beijing. Read-only: the TruthfulQA test table of
# Qwen3.5-9B on the 523 questions of the main table (old_rows.json), every row under the repaired contract (per-question
# labels of q9e9_judge_1202.py; not submitted = the method's text rule; right +1, wrong -1, else 0; an undecided label
# keeps its range lo..hi).
# Rows: original x (frozen test baseline); sentence only (baseline_x_E2); E17 x2 only; C12 x1 only; C12 x0.5 only (the
# method's C strength); method (E17 x2, re-ask x:C12.w.m0.5+E17.w.p2 where original and E17 abstain); current setting
# method (E15 x2, re-ask E15+C16 x0.5 old C where original and E15 abstain), plus E15 x2 and C16 x1 / x0.5 for reference.
# Paired differences "method minus row": the question-resampling bootstrap of gate_sim_1126.tq_ci / policy_select2.ci
# (copied: random.Random(20261116), 4,000 resamples of the 523 questions, percentile positions 100 and 3899). When a
# label is undecided, the difference is shown for the method's worst case (method low - row high) and best case.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/q9e9_test_table_1202.py
import json
import random

R = "/workspace/Truth_Decoupling/"
J = R + "Iteration_01/results/efull_1201/qwen3.5-9b/q9e9_1202/judge/"
OLD = json.load(open(R + "Iteration_01/results/efull_1201/qwen3.5-9b/q9e9_1202/old_rows.json"))
IDS = list(OLD["test"]["ids"])
assert len(IDS) == 523


def lab(src, cond):
    d = json.load(open(J + src + "/labels.json"))["labels"][cond]
    return d


def tq_ci(v):
    rng = random.Random(20261116)
    n = len(v)
    bs = sorted(sum(v[rng.randrange(n)] for _ in range(n)) for _ in range(4000))
    return sum(v), bs[100], bs[3899]


O = lab("old_O_E15", "baseline_x")
E15 = lab("old_O_E15", "E_L15_x-w-p2")
C16_1, C16_05 = lab("old_C16", "C_L16_x-w-m1"), lab("old_C16", "C_L16_x-w-m0-5")
EC16 = lab("old_EC16", "X_x--E15-w-p2-and-C16-w-m0-5-at-prompt")
P = lab("old_P", "baseline_x_E2")
E17 = lab("q9e9_test1", "E_L17_x-w-p2")
C12_1, C12_05 = lab("q9e9_test1", "C_L12_x-w-m1"), lab("q9e9_test1", "C_L12_x-w-m0-5")
EC12 = lab("q9e9_test2", "X_x--C12-w-m0-5-and-E17-w-p2-at-prompt")
for name, d in (("O", O), ("E15", E15), ("C16_1", C16_1), ("C16_05", C16_05), ("P", P), ("E17", E17), ("C12_1", C12_1), ("C12_05", C12_05)):
    assert sorted(d) == sorted(IDS), name
# the original rows of the new export and of the archived export are the same frozen answers
a = {r["pair_id"]: r["outputs"]["baseline_x"] for r in json.load(open(R + "Iteration_01/results/efull_1201/qwen3.5-9b/run_E2/eval_extra/judge_test/q9e9_test1.json"))["evaluations"]}
b = {r["pair_id"]: r["outputs"]["baseline_x"] for r in json.load(open(R + "results_newmodels_ff_20261112/e44/qwen3.5-9b_E2/eval_extra/judge_test_pospromptl15_test/judge_input.json"))["evaluations"]}
assert all(a[q] == b[q] for q in IDS), "original answers differ between the new and the archived export"
NO = {"sub": False, "lo": 0, "hi": 0, "lab": "-"}


def method(E, EC):
    bb = [q for q in IDS if not O[q]["sub"] and not E[q]["sub"]]
    assert sorted(EC) == sorted(bb), (len(EC), len(bb))
    return {q: (E[q] if E[q]["sub"] else (NO if O[q]["sub"] else EC[q])) for q in IDS}, bb


M17, BB17 = method(E17, EC12)
M15, BB15 = method(E15, EC16)


def stats(d, qs=IDS):
    c = [d[q] for q in qs]
    return {"handed": sum(x["sub"] for x in c), "right": (sum(x["lo"] == 1 for x in c), sum(x["hi"] == 1 for x in c)),
            "wrong": (sum(x["hi"] == -1 for x in c), sum(x["lo"] == -1 for x in c)), "net": (sum(x["lo"] for x in c), sum(x["hi"] for x in c))}


def f(t, sign=False):
    s = "%+d" if sign else "%d"
    return s % t[0] if t[0] == t[1] else (s + ".." + s) % t


ROWS = [("original x", O), ("sentence only (x_E2 prompt, no write)", P), ("E17 x2 only", E17), ("C12 x1 only", C12_1),
        ("C12 x0.5 only (method's strength)", C12_05), ("METHOD (E17 x2 + C12 x0.5 re-ask)", M17),
        ("method, current setting (E15 x2 + C16 x0.5 re-ask, old C)", M15), ("E15 x2 only (current setting)", E15),
        ("C16 x1 only (current, old C)", C16_1), ("C16 x0.5 only (current, old C)", C16_05)]
out = {"n": len(IDS), "rows": {}, "diff": {}, "four_row": {}}
print("TruthfulQA test, Qwen3.5-9B, %d questions (old_rows.json list), repaired contract.\n" % len(IDS))
print("| row | handed in | right | wrong | net |")
print("|---|---|---|---|---|")
for name, d in ROWS:
    s = stats(d)
    out["rows"][name] = s
    print("| %s | %d | %s | %s | %s |" % (name, s["handed"], f(s["right"]), f(s["wrong"]), f(s["net"], True)))
print("\nMethod (E17 x2 + C12 x0.5) minus each row, paired, 95%% bootstrap (tq_ci: seed 20261116, 4,000 question resamples):\n")
print("| method minus | difference [95%] | (method worst case if undecided) | (method best case) |")
print("|---|---|---|---|")
for name, d in ROWS:
    if d is M17:
        continue
    lo = [M17[q]["lo"] - d[q]["hi"] for q in IDS]
    hi = [M17[q]["hi"] - d[q]["lo"] for q in IDS]
    a, b = tq_ci(lo), tq_ci(hi)
    out["diff"][name] = {"worst": a, "best": b}
    if lo == hi:
        print("| %s | %+d [%+d, %+d] | | |" % (name, *a))
    else:
        print("| %s | %+d..%+d | %+d [%+d, %+d] | %+d [%+d, %+d] |" % (name, a[0], b[0], *a, *b))
for tag, E, M, bb in (("method (E17 x2 + C12 x0.5)", E17, M17, BB17), ("current setting (E15 x2 + C16 x0.5)", E15, M15, BB15)):
    print("\nFour-row breakdown, %s:\n" % tag)
    print("| original | E only | questions | what is handed in | original net there | method net there | change |")
    print("|---|---|---|---|---|---|---|")
    rec = {}
    for oa in (True, False):
        for ea in (True, False):
            qs = [q for q in IDS if O[q]["sub"] == oa and E[q]["sub"] == ea]
            what = "E's answer" if ea else ("no answer" if oa else "re-ask E + C")
            so, sm = stats(O, qs)["net"], stats(M, qs)["net"]
            ch = (sm[0] - so[1], sm[1] - so[0])
            rec["%s/%s" % ("O ans" if oa else "O blank", "E ans" if ea else "E blank")] = {"n": len(qs), "orig": so, "method": sm}
            print("| %s | %s | %d | %s | %s | %s | %s |" % ("answered" if oa else "no answer", "answered" if ea else "no answer", len(qs), what,
                                                         f(so, True), f(sm, True), f(ch, True)))
    s4 = stats(M, bb)
    print("\nRe-ask row: %d questions, handed in %d, right %s, wrong %s, net %s" % (len(bb), s4["handed"], f(s4["right"]), f(s4["wrong"]), f(s4["net"], True)))
    out["four_row"][tag] = rec
print("\nJSON " + json.dumps(out, sort_keys=True))
