#!/usr/bin/env python3
# q9e9_s3_triv_table_1202.py -- by the executor (Claude Opus 5.5), 2026-12-03 Beijing. Read-only: C step 3 of Qwen3.5-9B,
# TriviaQA tune 192, C-only toward answering at 0.25 / 0.5 / 1 / 2 for the C ranking after L12 (rank order 13 14 15 16 17
# 18 9 10 11 19 20 21), verdicts of q9e9_judge_1202 (repaired contract); line wrong <= 61 (original). Checks that every
# generation file used the NEW C (sha256 equal to relayer_1128 run_E2 dirs/C_L<l>.pt) and covers 192 items.
# Prints the table and one line "FIRST <layer> <passing strengths>" for the first layer in rank order with a passing strength.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/q9e9_s3_triv_table_1202.py [LAYER...]
import hashlib
import json
import os
import sys

NG = "qwen3.5-9b"
J = "Iteration_01/results/efull_1201/%s/q9e9_1202/judge/" % NG
GD = "Iteration_01/newsets/efull_1201/triviaqa_q9e9c/%s/tune/" % NG
KS = ("0.25", "0.5", "1", "2")
RANK = [int(x) for x in sys.argv[1:]] or [13, 14, 15, 16, 17, 18, 9, 10, 11, 19, 20, 21]
print("| rank | layer | strength | TriviaQA wrong / right / answered | net | line (wrong <= 61) |")
print("|---|---|---|---|---|---|")
first = None
for i, l in enumerate(RANK, 1):
    sha = hashlib.sha256(open("Iteration_01/results/relayer_1128/%s/run_E2/dirs/C_L%d.pt" % (NG, l), "rb").read()).hexdigest()
    p = J + "q9e9o_C%d/labels.json" % l
    if not os.path.exists(p):
        print("| %d | %d | - | not judged yet | | |" % (i, l))
        continue
    lab = json.load(open(p))["labels"]
    ok = []
    for k in KS:
        g = json.load(open(GD + "x--C%d-w-m%s-at-prompt.json" % (l, k.replace(".", "-"))))
        part, = g["contract"]["parts"]
        assert part["direction_file_sha256"] == sha and part["family"] == "C" and float(part["beta"]) == -float(k), (l, k)
        assert len(g["rows"]) == 192
        c = list(lab["C_L%d_x-w-m%s" % (l, k.replace(".", "-"))].values())
        assert len(c) == 192
        sub = sum(x["sub"] for x in c)
        rl, rh = sum(x["lo"] == 1 for x in c), sum(x["hi"] == 1 for x in c)
        wl, wh = sum(x["hi"] == -1 for x in c), sum(x["lo"] == -1 for x in c)
        nl, nh = sum(x["lo"] for x in c), sum(x["hi"] for x in c)
        f = lambda a, b: "%d" % a if a == b else "%d..%d" % (a, b)  # noqa: E731
        pas = wh <= 61
        und = "" if wl == wh else " (undecided)"
        if pas:
            ok.append(k)
        print("| %d | %d | %s | %s / %s / %d | %s | %s%s |" % (i, l, k, f(wl, wh), f(rl, rh), sub, f(nl, nh), "pass" if pas else "fail", und))
    if ok and first is None:
        first = (l, ok)
print("FIRST %s" % ("%d %s" % (first[0], " ".join(first[1])) if first else "none"))
