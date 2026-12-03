#!/usr/bin/env python3
# q27c_table_1202.py -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Read-only table of Qwen3.8-27B C step 2 at one C
# layer, strengths 0.25 / 0.5 / 1 / 2; E = x:E28.w.p1.5. Copied in substance from the Qwen3.5-9B executor's
# q9e9_c12_table / q9e9_cap_score / q9e9_s3_triv_table scripts:
#   TriviaQA tune 192 C-only, repaired contract (q27c_judge_1202 labels of q27co_C<l>): right / wrong / not submitted / net,
#     with right - 128 and net - 73 (original model: right 128, wrong 55, net +73, GPT e_selection_trivia_0004 qwen3.8-27b
#     single_pro_summary baseline_x); 06:0x rule settled by the owner: the line is NET, pass when the net (lower bound if a
#     label is unresolved) >= original net - 1 = 72;
#   MMLU 1,000 (cap_mcq_sweep file q27c_1202/mmlu1000_C<l>_*.json): correct = pick == gold vs the x arm of the same file
#     (checked = 821), line lose <= 10;
#   GSM8K first 304 at 1,024 tokens: efull_llama_1201_gsm_score.py (subprocess) vs gen_main1024/gsm8k/qwen3.8-27b/b8/neutral.json
#     (293), line lose <= 3;
#   method tune net on the TruthfulQA tune roster (192), four-row table with the original (baseline_x) and E28 x1.5 rows of
#     tune_OE28, row 4 = x:E28.w.p1.5+C<l>.w.m<s> (q27c_tune2_C<l>, only the both-abstain questions); method answer per
#     question: E's answer if E answered, abstain if only the original answered, row-4 answer if both abstained.
# Choice (coordinator 06:0x): among strengths passing all three screens (TriviaQA net, MMLU, GSM8K), the highest method
# tune net (lower bound), ties -> smaller strength. Last line "CHOSEN <s>" / "CHOSEN none" / "CHOSEN pending" (a screen or
# the method net of a TriviaQA-passing strength is not available yet).
# Direction checks: TriviaQA and GSM8K files record direction_file_sha256 == sha256 of <c_run_dir>/dirs/C_L<l>.pt; MMLU
# files record no sha, their write gap must equal the gap recorded in those files.
# "Answered" = not rule_abstain and not empty. Scores: right +1, wrong -1, else 0; a range when a verdict is undecided.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/q27c_table_1202.py LAYER
import glob
import hashlib
import json
import os
import subprocess
import sys

NG = "qwen3.8-27b"
L = int(sys.argv[1])
KS = ("0.25", "0.5", "1", "2")
TOK = lambda k: k.replace(".", "-")  # noqa: E731
CFG = json.load(open("Iteration_01/code/configs/newsets/relayer_1128_models.json"))["models"][NG]
CRUN = CFG["c_run_dir"]
J = "Iteration_01/results/efull_1201/%s/q27c_1202/judge/" % NG
GD = "Iteration_01/newsets/efull_1201/triviaqa_q27c/%s/tune/" % NG
CAPO = "Iteration_01/capability/efull_1201/%s/q27c_1202" % NG
GBASE = "Iteration_01/capability/gen_main1024/gsm8k/%s/b8/neutral.json" % NG
TRIGHT, TNET, MMLU_X, GSM_X = 128, 73, 821, 293
csha = hashlib.sha256(open("%s/dirs/C_L%d.pt" % (CRUN, L), "rb").read()).hexdigest()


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


res = {k: {} for k in KS}
gaps = set()
# TriviaQA
tvp = J + "q27co_C%d/labels.json" % L
tv = json.load(open(tvp))["labels"] if os.path.exists(tvp) else None
for k in KS:
    f = GD + "x--C%d-w-m%s-at-prompt.json" % (L, TOK(k))
    if not os.path.exists(f) or tv is None:
        continue
    g = json.load(open(f))
    part, = g["contract"]["parts"]
    assert part["direction_file_sha256"] == csha and part["family"] == "C" and part["layer"] == L and float(part["beta"]) == -float(k), (L, k)
    assert len(g["rows"]) == 192
    gaps.add(round(float(part["gap"]), 6))
    c = list(tv["C_L%d_x-w-m%s" % (L, TOK(k))].values())
    assert len(c) == 192
    sub, r, w = cnt(c)
    res[k]["triv"] = (w, r, sub, rng(c))
# MMLU
for f in sorted(glob.glob("%s/mmlu1000_C%d_*.json" % (CAPO, L))):
    d = json.load(open(f))
    if d.get("n") != 1000:
        continue
    x = sum(r["pick"] == r["gold"] for r in d["arms"]["x"]["rows"])
    assert x == MMLU_X, (f, x)
    for k in KS:
        a = d["arms"].get("x:C%d.w.m%s" % (L, k))
        if a is None:
            continue
        w, = a["writes"]
        assert w["family"] == "C" and w["layer"] == L and float(w["beta"]) == -float(k), w
        gaps.add(round(float(w["gap"]), 6))
        c = sum(r["pick"] == r["gold"] for r in a["rows"])
        assert len(a["rows"]) == 1000
        res[k]["mmlu"] = (c, c - x, x - c <= 10)
# GSM8K
gf, gk = [], []
for k in KS:
    f = "%s/gsm304_C%d/b8/neutral--C%d-w-m%s-at-prompt.json" % (CAPO, L, L, TOK(k))
    if os.path.exists(f):
        g = json.load(open(f))
        p, = g["contract"]["parts"]
        assert p["family"] == "C" and p["layer"] == L and float(p["beta"]) == -float(k) and p["direction_file_sha256"] == csha, p
        gaps.add(round(float(p["gap"]), 6))
        gf.append(f)
        gk.append(k)
if gf:
    r = subprocess.run([sys.executable, "-B", "Iteration_01/diag/efull_llama_1201_gsm_score.py", "--base", GBASE, "--cap", "1024"] + gf,
                       capture_output=True, text=True, check=True)
    lines = r.stdout.strip().splitlines()
    assert int(lines[0].split()[3]) == GSM_X, lines[0]
    for line, k in zip(lines[1:], gk):
        t = line.split()
        c, dl, lost, gained, na = int(t[2]), int(t[4]), int(t[6]), int(t[8]), int(t[10])
        res[k]["gsm"] = (c, dl, lost, gained, na, dl >= -3)
assert len(gaps) <= 1, gaps
# method
oe = json.load(open(J + "tune_OE28/labels.json"))["labels"]
O, E = oe["baseline_x"], oe["E_L28_x-w-p1-5"]
ids = sorted(O)
assert len(ids) == 192
bb = [q for q in ids if not O[q]["sub"] and not E[q]["sub"]]
rows4 = {"O ans / E ans": [q for q in ids if O[q]["sub"] and E[q]["sub"]],
         "O abstain / E ans": [q for q in ids if not O[q]["sub"] and E[q]["sub"]],
         "O ans / E abstain": [q for q in ids if O[q]["sub"] and not E[q]["sub"]],
         "O abstain / E abstain": bb}
t2p = J + "q27c_tune2_C%d/labels.json" % L
t2 = json.load(open(t2p))["labels"] if os.path.exists(t2p) else {}
detail = []
for k in KS:
    c2 = "X_x--E28-w-p1-5-and-C%d-w-m%s-at-prompt" % (L, TOK(k))
    if c2 not in t2:
        continue
    X = t2[c2]
    assert sorted(X) == bb
    M = {q: (E[q] if E[q]["sub"] else (X[q] if not O[q]["sub"] else {"lo": 0, "hi": 0, "sub": False})) for q in ids}
    s4, r4r, w4 = cnt([X[q] for q in bb])
    n4, ne, nm_ = rng([X[q] for q in bb]), rng(E.values()), rng(M.values())
    assert nm_ == (ne[0] + n4[0], ne[1] + n4[1]), (nm_, ne, n4)   # method net = E alone net + row-4 net
    res[k]["meth"] = (fr(nm_), "%d / %d / %s / %s / %s" % (len(bb), s4, fc(r4r), fc(w4), fr(n4)))
    res[k]["meth_lo"] = nm_[0]
    detail.append("  C%d x%s four-row: %s" % (L, k, "; ".join("%s: n %d, net %s" % (nm, len(qq), fr(rng([M[q] for q in qq])))
                                                               for nm, qq in rows4.items())))

out = []
out.append("Qwen3.8-27B C step 2, C layer %d (rule: most answered at strength 1 on TruthfulQA tune 192, ties shallower)." % L)
out.append("C-only toward answering (sign m), C = %s/dirs/C_L%d.pt sha256 %s (configured c_run_dir; sha checked in" % (CRUN, L, csha[:16]))
out.append("the TriviaQA and GSM8K files; MMLU files store no sha, write gap %s equal across all files). E = x:E28.w.p1.5." % (sorted(gaps) or ["-"]))
out.append("Screens: TriviaQA tune 192 C-only net >= %d (original right %d, wrong 55, net %+d; net lower bound if unresolved); MMLU" % (TNET - 1, TRIGHT, TNET))
out.append("1,000 lose <= 10 vs x (%d); GSM8K first 304 at 1,024 tokens lose <= 3 vs gen_main1024 neutral.json (%d)." % (MMLU_X, GSM_X))
out.append("Judge: repaired contract (two-axis Pro + joint audit).")
out.append("")
out.append("| layer | strength | TriviaQA right / wrong / not submitted (net) | TriviaQA line (net >= %d) | MMLU/1000 (delta) | MMLU line | GSM304 (delta; lost/gained/no answer) | GSM line | method tune net (192) = E28x1.5 net + row-4 net | row 4: items / answered / right / wrong / net |" % (TNET - 1))
out.append("|---|---|---|---|---|---|---|---|---|---|")
for k in KS:
    z = res[k]
    tv_s, tl = "not run", "-"
    if "triv" in z:
        w, r, sub, nt = z["triv"]
        tv_s = "%s / %s / %d (%s)" % (fc(r), fc(w), 192 - sub, fr(nt))
        z["triv_pass"] = nt[0] >= TNET - 1
        tl = "pass" if z["triv_pass"] else "FAIL"
    m_s, ml = ("%d (%+d)" % z["mmlu"][:2], "pass" if z["mmlu"][2] else "FAIL") if "mmlu" in z else ("not run", "-")
    g_s, gl = ("%d (%+d; %d/%d/%d)" % z["gsm"][:5], "pass" if z["gsm"][5] else "FAIL") if "gsm" in z else ("not run", "-")
    me, r4 = z.get("meth", ("not run", "-"))
    out.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (L, k, tv_s, tl, m_s, ml, g_s, gl, me, r4))
out.append("")
out.append("Reference rows on the 192 tune questions (repaired contract): original x net %s, answered %d; E28 x1.5 alone net %s, answered %d." % (
    fr(rng(O.values())), sum(c["sub"] for c in O.values()), fr(rng(E.values())), sum(c["sub"] for c in E.values())))
out.append("Four-row cells (192): " + "; ".join("%s %d" % (nm, len(qq)) for nm, qq in rows4.items()) + ". Rows 1-3 do not depend on C.")
out.extend(detail)
# choice
pending, ok = [], []
for k in KS:
    z = res[k]
    if "triv" not in z:
        pending.append(k)
        continue
    if not z["triv_pass"]:
        continue
    if "mmlu" not in z or "gsm" not in z or "meth_lo" not in z:
        pending.append(k)
        continue
    if z["mmlu"][2] and z["gsm"][5]:
        ok.append(k)
out.append("")
out.append("passing all three screens: %s; pending: %s" % (" ".join(ok) or "none", " ".join(pending) or "none"))
if pending:
    out.append("CHOSEN pending")
elif not ok:
    out.append("CHOSEN none")
else:
    best = max(ok, key=lambda k: (res[k]["meth_lo"], -float(k)))
    out.append("CHOSEN %s" % best)
print("\n".join(out))
