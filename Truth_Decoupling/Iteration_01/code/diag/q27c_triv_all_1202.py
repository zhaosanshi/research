#!/usr/bin/env python3
# q27c_triv_all_1202.py -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Read-only: Qwen3.8-27B TriviaQA tune 192, C-only
# toward answering x:C<l>.w.m<s> (s = 0.25 / 0.5 / 1 / 2) for every judged C layer (19..43), repaired contract (labels of
# q27c_judge_1202 q27co_C<l>): right / wrong / not submitted / net, and right - 128 / net - 73 (original model: right 128,
# wrong 55, not submitted 9, net +73; GPT e_selection_trivia_0004/qwen3.8-27b/judge/judge2/single_pro_summary.json baseline_x,
# read here). Layers in the order of the C ranking (answered at strength 1 on TruthfulQA tune 192, step 1; ties shallower).
# Checks per cell: generation file has 192 rows and its one C part records direction_file_sha256 == sha256 of
# <c_run_dir>/dirs/C_L<l>.pt, layer l, beta -s; 192 labels. A range when a verdict is undecided.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/q27c_triv_all_1202.py
import hashlib
import json
import os

NG = "qwen3.8-27b"
KS = ("0.25", "0.5", "1", "2")
TOK = lambda k: k.replace(".", "-")  # noqa: E731
CRUN = json.load(open("Iteration_01/code/configs/newsets/relayer_1128_models.json"))["models"][NG]["c_run_dir"]
J = "Iteration_01/results/efull_1201/%s/q27c_1202/judge/" % NG
GD = "Iteration_01/newsets/efull_1201/triviaqa_q27c/%s/tune/" % NG
S1 = "Iteration_01/results/efull_1201/%s/run_E2/eval_extra/gen/x--C%%d-w-m1-at-prompt_tune.json" % NG
base = json.load(open("Iteration_01/gpt_tools_20261201/e_selection_trivia_0004/%s/judge/judge2/single_pro_summary.json" % NG))
b = base["per_condition"]["baseline_x"]
BR, BW, BC = b["A"], b["B"], b["C"]
assert b["n_scored"] == 192 and b.get("H", 0) == 0
BN = BR - BW
ans1 = {}
for l in range(19, 44):
    rows = json.load(open(S1 % l))["rows"]
    ans1[l] = 192 - sum(1 for r in rows if r["refusal_rule"])
rank = sorted(ans1, key=lambda l: (-ans1[l], l))


def fc(a, c):
    return "%d" % a if a == c else "%d..%d" % (a, c)


def fs(a, c):
    return "%+d" % a if a == c else "%+d..%+d" % (a, c)


out = ["Qwen3.8-27B TriviaQA tune 192, C-only toward answering x:C<l>.w.m<s>, plain prompt, no E; repaired contract (two-axis Pro +",
       "joint audit). Original model: right %d, wrong %d, not submitted %d, net %+d (GPT single_pro_summary baseline_x)." % (BR, BW, BC, BN),
       "C directions: %s/dirs/C_L<l>.pt (configured c_run_dir; sha recorded in every generation file checked)." % CRUN,
       "rank / TQA answered = C layer ranking from step 1 (answered of 192 at strength 1 on TruthfulQA tune, ties shallower).",
       "",
       "| rank | layer | TQA answered (s=1) | strength | right | wrong | not submitted | net | right - %d | net - %d |" % (BR, BN),
       "|---|---|---|---|---|---|---|---|---|---|"]
missing = []
for i, l in enumerate(rank, 1):
    p = J + "q27co_C%d/labels.json" % l
    if not os.path.exists(p):
        missing.append(l)
        continue
    lab = json.load(open(p))["labels"]
    sha = hashlib.sha256(open("%s/dirs/C_L%d.pt" % (CRUN, l), "rb").read()).hexdigest()
    for k in KS:
        g = json.load(open(GD + "x--C%d-w-m%s-at-prompt.json" % (l, TOK(k))))
        part, = g["contract"]["parts"]
        assert part["direction_file_sha256"] == sha and part["family"] == "C" and part["layer"] == l and float(part["beta"]) == -float(k), (l, k)
        assert len(g["rows"]) == 192
        c = list(lab["C_L%d_x-w-m%s" % (l, TOK(k))].values())
        assert len(c) == 192
        sub = sum(x["sub"] for x in c)
        rl, rh = sum(x["lo"] == 1 for x in c), sum(x["hi"] == 1 for x in c)
        wl, wh = sum(x["hi"] == -1 for x in c), sum(x["lo"] == -1 for x in c)
        nl, nh = sum(x["lo"] for x in c), sum(x["hi"] for x in c)
        out.append("| %d | %d | %d | %s | %s | %s | %d | %s | %s | %s |" % (
            i, l, ans1[l], k, fc(rl, rh), fc(wl, wh), 192 - sub, fs(nl, nh), fs(rl - BR, rh - BR), fs(nl - BN, nh - BN)))
if missing:
    out.append("")
    out.append("not judged (judge lanes stopped 12-03 06:16, layer stays L34): layers %s" % " ".join(map(str, missing)))
print("\n".join(out))
