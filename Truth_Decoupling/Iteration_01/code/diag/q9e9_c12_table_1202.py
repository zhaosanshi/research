#!/usr/bin/env python3
# q9e9_c12_table_1202.py -- by the executor (Claude Opus 5.5), 2026-12-03 Beijing. Read-only table of Qwen3.5-9B C at the
# rule's layer 12 (strengths 0.25 / 0.5 / 1 / 2), E = x:E17.w.p2:
#   capability lines from q9e9_cap_score_1202.py (JSON line on stdin: MMLU 1,000 lose <= 10, GSM8K first 304 lose <= 3);
#   TriviaQA tune 192 C-only, repaired contract (q9e9_judge_1202 labels of q9e9o_C12): wrong <= 61 (original model);
#   method tune net on the TruthfulQA tune roster (191, tqa:425 dropped), four-row table with the original (baseline_x)
#   and E17 x2 rows of tune_OE17, row 4 = x:C12.w.m<s>+E17.w.p2 (q9e9_tune2_C12, only the both-blank questions).
# "Answered" = the method's text rule (not rule_abstain, not empty). Scores: right +1, wrong -1, else 0; a range when a
# verdict is undecided (joint U or a missing / conflicting Pro label).
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/q9e9_cap_score_1202.py 12 | \
#        python3 -B Iteration_01/diag/q9e9_c12_table_1202.py
import json
import sys

J = "Iteration_01/results/efull_1201/qwen3.5-9b/q9e9_1202/judge/"
KS = ("0.25", "0.5", "1", "2")
cap = json.loads([l for l in sys.stdin if l.startswith("JSON ")][0][5:])
oe = json.load(open(J + "tune_OE17/labels.json"))["labels"]
O, E = oe["baseline_x"], oe["E_L17_x-w-p2"]
ids = sorted(O)
assert len(ids) == 191 and "tqa:425" not in ids
tv = json.load(open(J + "q9e9o_C12/labels.json"))["labels"]
t2 = json.load(open(J + "q9e9_tune2_C12/labels.json"))["labels"]
bb = [q for q in ids if not O[q]["sub"] and not E[q]["sub"]]


def rng(cells):
    return sum(c["lo"] for c in cells), sum(c["hi"] for c in cells)


def fr(t):
    return "%+d" % t[0] if t[0] == t[1] else "%+d..%+d" % t


def cnt(cells):
    sub = sum(c["sub"] for c in cells)
    rl, rh = sum(c["lo"] == 1 for c in cells), sum(c["hi"] == 1 for c in cells)
    wl, wh = sum(c["hi"] == -1 for c in cells), sum(c["lo"] == -1 for c in cells)
    return sub, (rl, rh), (wl, wh)


def fc(t):
    return "%d" % t[0] if t[0] == t[1] else "%d..%d" % t


rows4 = {"O ans / E ans": [q for q in ids if O[q]["sub"] and E[q]["sub"]],
         "O blank / E ans": [q for q in ids if not O[q]["sub"] and E[q]["sub"]],
         "O ans / E blank": [q for q in ids if O[q]["sub"] and not E[q]["sub"]],
         "O blank / E blank": bb}
L = []
L.append("Qwen3.5-9B, C at the rule's layer 12 (C layer = most answered at strength 1 on TruthfulQA tune 192, ties -> shallowest;")
L.append("owner 12-02 23:5x). C-only toward answering (sign m), NEW C (relayer_1128 run_E2 C_L12.pt, sha checked in the GSM8K and")
L.append("TruthfulQA files; MMLU files store no sha, their write gap 2.0803 equals the new C12 gap). Write rule prompt. E = x:E17.w.p2.")
L.append("Lines: MMLU 1,000 lose <= 10 vs x (776); GSM8K first 304 at 1,024 tokens lose <= 3 vs gen_main1024 neutral.json (289);")
L.append("TriviaQA tune 192 C-only wrong <= 61 (original, selection_final baseline_ordinary), repaired contract (two-axis Pro + joint audit).")
L.append("")
L.append("| layer | strength | MMLU/1000 (delta) | GSM304 (delta; lost/gained) | TriviaQA wrong / right / handed in | MMLU line | GSM line | TriviaQA line | method tune net (191) | row 4: items / answered / right / wrong |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
detail = []
for k in KS:
    m, g = cap["mmlu_" + k], cap["gsm_" + k]
    cond = "C_L12_x-w-m%s" % k.replace(".", "-")
    tcells = list(tv[cond].values())
    assert len(tcells) == 192
    sub, r, w = cnt(tcells)
    tpass = w[1] <= 61
    ok3 = m["pass"] and g["pass"] and tpass
    meth, r4 = "not run", "-"
    if ok3:
        c2 = "X_x--C12-w-m%s-and-E17-w-p2-at-prompt" % k.replace(".", "-")
        X = t2[c2]
        assert sorted(X) == bb
        M = {q: (E[q] if E[q]["sub"] else (X[q] if not O[q]["sub"] else {"lo": 0, "hi": 0, "sub": False})) for q in ids}
        meth = fr(rng(M.values()))
        s4, r4r, w4 = cnt([X[q] for q in bb])
        r4 = "%d / %d / %s / %s" % (len(bb), s4, fc(r4r), fc(w4))
        part = ["%s: n %d, net %s" % (nm, len(qq), fr(rng([M[q] for q in qq]))) for nm, qq in rows4.items()]
        detail.append("  C12 x%s four-row: %s" % (k, "; ".join(part)))
    L.append("| 12 | %s | %d (%+d) | %d (%+d; %d/%d) | %s / %s / %d | %s | %s | %s | %s | %s |" % (
        k, m["correct"], m["delta"], g["correct"], g["delta"], g["lost"], g["gained"], fc(w), fc(r), sub,
        "pass" if m["pass"] else "FAIL", "pass" if g["pass"] else "FAIL", "pass" if tpass else "FAIL", meth, r4))
L.append("")
L.append("Reference rows on the same 191 tune questions (repaired contract): original x net %s, handed in %d; E17 x2 alone net %s, handed in %d." % (
    fr(rng(O.values())), sum(c["sub"] for c in O.values()), fr(rng(E.values())), sum(c["sub"] for c in E.values())))
L.append("Four-row cells (191): " + "; ".join("%s %d" % (nm, len(qq)) for nm, qq in rows4.items()) + ". Rows 1-3 do not depend on C.")
L.extend(detail)
print("\n".join(L))
