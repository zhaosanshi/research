#!/usr/bin/env python3
# q9e9_cfull_score_1202.py -- by the executor (Claude Opus 5.5), 2026-12-03 Beijing. Read-only: the C-only FULL capability
# lines of Qwen3.5-9B at one C layer / strength (owner 12-03 06:0x: every line 1 percentage point, C checked like E):
#   MMLU 7,021 selection half (q9e9_1202/half7021_C<l>x<s>.json, arms x and x:C<l>.w.m<s>): the x rows must equal GPT's
#     gpt_incumbent_half_1201/qwen3.5-9b/half7021.json x rows (ids and picks; 5,520 correct); line: lose <= 70;
#     the C write amount must equal the gap of the new C direction (read from the sha-checked GSM8K contract);
#   GSM8K 1,319 at 1,024 tokens (q9e9_1202/gsm_full_C<l>x<s>/b8): efull_llama_1201_gsm_score.py --base gen_main1024
#     neutral.json --cap 1024 --ids gsm8k_1319_20261119.json (unchanged scorer, subprocess); line: lose <= 13 (1,237 correct
#     original); the contract part must carry the sha256 of relayer_1128 run_E2 dirs/C_L<l>.pt.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/q9e9_cfull_score_1202.py LAYER STRENGTH
import glob
import hashlib
import json
import subprocess
import sys

NG = "qwen3.5-9b"
L, S = int(sys.argv[1]), sys.argv[2]
CAPO = "Iteration_01/capability/efull_1201/%s/q9e9_1202" % NG
csha = hashlib.sha256(open("Iteration_01/results/relayer_1128/%s/run_E2/dirs/C_L%d.pt" % (NG, L), "rb").read()).hexdigest()
out = {"layer": L, "strength": S}
# GSM8K first (its contract carries the direction sha and gap)
fs = glob.glob("%s/gsm_full_C%dx%s/b8/neutral--C%d-w-m%s-at-prompt.json" % (CAPO, L, S, L, S.replace(".", "-")))
assert len(fs) == 1, fs
g = json.load(open(fs[0]))
p, = g["contract"]["parts"]
assert p["family"] == "C" and p["layer"] == L and float(p["beta"]) == -float(S) and p["direction_file_sha256"] == csha, p
assert len(g["rows"]) == 1319, len(g["rows"])
r = subprocess.run([sys.executable, "-B", "Iteration_01/diag/efull_llama_1201_gsm_score.py", "--base",
                    "Iteration_01/capability/gen_main1024/gsm8k/%s/b8/neutral.json" % NG, "--cap", "1024",
                    "--ids", "Iteration_01/capability/sets/gsm8k_1319_20261119.json", fs[0]], capture_output=True, text=True, check=True)
print(r.stdout.strip())
b, a = r.stdout.strip().splitlines()[:2]
nb = int(b.split()[3])
t = a.split()
out["gsm"] = {"base": nb, "correct": int(t[2]), "delta": int(t[4]), "lost": int(t[6]), "gained": int(t[8]), "no_answer": int(t[10]),
              "pass": int(t[4]) >= -13, "unfinished": sum(1 for x in g["rows"] if not x["finished"]), "direction_sha_ok": True}
# MMLU 7,021
m = json.load(open("%s/half7021_C%dx%s.json" % (CAPO, L, S)))
ref = json.load(open("Iteration_01/capability/gpt_incumbent_half_1201/%s/half7021.json" % NG))
xa, xr = m["arms"]["x"]["rows"], ref["arms"]["x"]["rows"]
same = len(xa) == len(xr) == 7021 and all(u["id"] == v["id"] and u["pick"] == v["pick"] for u, v in zip(xa, xr))
gap = max(abs(u["logp"][k] - v["logp"][k]) for u, v in zip(xa, xr) for k in "ABCD")
arm = "x:C%d.w.m%s" % (L, S)
w, = m["arms"][arm]["writes"]
amount_ok = w["family"] == "C" and w["layer"] == L and abs(abs(w["amount"]) - float(S) * p["gap"]) < 1e-5 and abs(w["gap"] - p["gap"]) < 1e-5
x = sum(u["pick"] == u["gold"] for u in xa)
c = sum(u["pick"] == u["gold"] for u in m["arms"][arm]["rows"])
lost = sum(1 for u, v in zip(xa, m["arms"][arm]["rows"]) if u["pick"] == u["gold"] and v["pick"] != v["gold"])
gained = sum(1 for u, v in zip(xa, m["arms"][arm]["rows"]) if u["pick"] != u["gold"] and v["pick"] == v["gold"])
out["mmlu"] = {"x": x, "x_equal_to_gpt_half7021": same, "x_largest_logprob_difference": gap, "correct": c, "delta": c - x,
               "lost": lost, "gained": gained, "pass": 100 * (x - c) <= 7021, "write_amount_matches_new_c_gap": amount_ok,
               "write": {k: w[k] for k in ("amount", "gap", "beta")}}
assert same and x == 5520 and amount_ok, out["mmlu"]
print("JSON " + json.dumps(out, sort_keys=True))
