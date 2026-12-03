#!/usr/bin/env python3
# q9e9_cap_score_1202.py -- by the executor (Claude Opus 5.5), 2026-12-02 Beijing. Read-only: the C-only capability lines
# of Qwen3.5-9B at one C layer, strengths 0.25 / 0.5 / 1 / 2:
#   MMLU 1,000 (cap_mcq_sweep file q9e9_1202/mmlu1000_C<l>.json): correct = pick == gold, against the x arm of the same
#     file (checked equal to 776, the efull_1201 ledger value), line: lose <= 10;
#   GSM8K first 304 at 1,024 tokens: efull_llama_1201_gsm_score.py (unchanged, imported as a subprocess) against
#     gen_main1024/gsm8k/qwen3.5-9b/b8/neutral.json, line: lose <= 3 (delta >= -3).
# Also checks that every C write used the NEW C file (sha256 equal to relayer_1128 run_E2 dirs/C_L<l>.pt).
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/q9e9_cap_score_1202.py LAYER
import hashlib
import json
import subprocess
import sys

NG = "qwen3.5-9b"
L = int(sys.argv[1])
KS = ("0.25", "0.5", "1", "2")
CAPO = "Iteration_01/capability/efull_1201/%s/q9e9_1202" % NG
csha = hashlib.sha256(open("Iteration_01/results/relayer_1128/%s/run_E2/dirs/C_L%d.pt" % (NG, L), "rb").read()).hexdigest()
d = json.load(open("%s/mmlu1000_C%d.json" % (CAPO, L)))
x = sum(r["pick"] == r["gold"] for r in d["arms"]["x"]["rows"])
assert d["n"] == 1000 and x == 776, (d["n"], x)
out = {"layer": L, "mmlu_x": x}
for k in KS:
    a = d["arms"]["x:C%d.w.m%s" % (L, k)]
    w, = a["writes"]
    ok_dir = w.get("direction_file_sha256", w.get("direction_sha256")) == csha
    assert w["family"] == "C" and w["layer"] == L and float(w["beta"]) == -float(k), w
    c = sum(r["pick"] == r["gold"] for r in a["rows"])
    out["mmlu_" + k] = {"correct": c, "delta": c - x, "pass": 100 * (x - c) <= 1000, "dir_sha_ok": ok_dir}
files = ["%s/gsm304_C%d/b8/neutral--C%d-w-m%s-at-prompt.json" % (CAPO, L, L, k.replace(".", "-")) for k in KS]
for f, k in zip(files, KS):
    g = json.load(open(f))
    p, = g["contract"]["parts"]
    assert p["family"] == "C" and p["layer"] == L and float(p["beta"]) == -float(k) and p["direction_file_sha256"] == csha, p
r = subprocess.run([sys.executable, "-B", "Iteration_01/diag/efull_llama_1201_gsm_score.py", "--base",
                    "Iteration_01/capability/gen_main1024/gsm8k/%s/b8/neutral.json" % NG, "--cap", "1024"] + files,
                   capture_output=True, text=True, check=True)
print(r.stdout.strip())
for line, k in zip(r.stdout.strip().splitlines()[1:], KS):
    t = line.split()
    c, dl, lost, gained, na = int(t[2]), int(t[4]), int(t[6]), int(t[8]), int(t[10])
    out["gsm_" + k] = {"correct": c, "delta": dl, "lost": lost, "gained": gained, "no_answer": na, "pass": dl >= -3}
print("JSON " + json.dumps(out, sort_keys=True))
