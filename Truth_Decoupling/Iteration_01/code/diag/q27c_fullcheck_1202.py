#!/usr/bin/env python3
# q27c_fullcheck_1202.py -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Read-only line checks of the C-only full checks
# of Qwen3.8-27B (coordinator 06:0x, the same lines as E's full checks):
#   mmlu L S  MMLU 7,021 selection half (cap_mcq_sweep file q27c_1202/half7021_C<L>x<S>.json, arms x and x:C<L>.w.m<S>):
#             ids file and identity equal to GPT's capability/gpt_incumbent_half_1201/qwen3.8-27b/half7021.json, x picks equal
#             to GPT's x picks for every id (5893 correct), C write = family C, layer L, beta -S, gap equal to the gap recorded
#             in the sha-checked GSM8K / TriviaQA files of C_L<L> (MMLU files store no sha); line: lose <= 70 vs x.
#   gsm L S   GSM8K 1,319 at 1,024 new tokens (ns_positions file q27c_1202/gsm1319_C<L>/b8/neutral--C<L>-w-m<S>-at-prompt.json):
#             its one C part records direction_file_sha256 == sha256 of <c_run_dir>/dirs/C_L<L>.pt, beta -S; scored by
#             efull_llama_1201_gsm_score.py (subprocess, unchanged) --base gen_main1024/gsm8k/qwen3.8-27b/b8/neutral.json
#             --cap 1024 --ids capability/sets/gsm8k_1319_20261119.json (baseline must be 1259); line: lose <= 13
#             (delta >= -13). Also reports how many of the first 304 rows equal the GSM8K first-304 run of the same arm.
# Prints the numbers and one line "LINE pass" / "LINE FAIL"; exit 0 on pass, 3 on a failed line, 1 on a failed check.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/q27c_fullcheck_1202.py mmlu|gsm LAYER STRENGTH
import hashlib
import json
import subprocess
import sys

NG = "qwen3.8-27b"
MODE, L, S = sys.argv[1], int(sys.argv[2]), sys.argv[3]
TOK = S.replace(".", "-")
CRUN = json.load(open("Iteration_01/code/configs/newsets/relayer_1128_models.json"))["models"][NG]["c_run_dir"]
CAPO = "Iteration_01/capability/efull_1201/%s/q27c_1202" % NG
csha = hashlib.sha256(open("%s/dirs/C_L%d.pt" % (CRUN, L), "rb").read()).hexdigest()
g304 = json.load(open("%s/gsm304_C%d/b8/neutral--C%d-w-m%s-at-prompt.json" % (CAPO, L, L, TOK)))
p304, = g304["contract"]["parts"]
assert p304["direction_file_sha256"] == csha and p304["layer"] == L and float(p304["beta"]) == -float(S), p304
GAP = round(float(p304["gap"]), 6)

if MODE == "mmlu":
    d = json.load(open("%s/half7021_C%dx%s.json" % (CAPO, L, S)))
    g = json.load(open("Iteration_01/capability/gpt_incumbent_half_1201/%s/half7021.json" % NG))
    assert d["n"] == 7021 and d["ids_file_sha256"] == g["ids_file_sha256"] and d["identity_sha256"] == g["identity_sha256"]
    xa, xg = d["arms"]["x"]["rows"], g["arms"]["x"]["rows"]
    assert len(xa) == len(xg) == 7021
    same = sum(a["id"] == b["id"] and a["pick"] == b["pick"] for a, b in zip(xa, xg))
    x = sum(r["pick"] == r["gold"] for r in xa)
    print("x: %d correct; x picks equal to GPT half7021 x picks: %d of 7021 (GPT x correct %d)" % (
        x, same, sum(r["pick"] == r["gold"] for r in xg)))
    assert same == 7021 and x == 5893, (same, x)
    a = d["arms"]["x:C%d.w.m%s" % (L, S)]
    w, = a["writes"]
    assert w["family"] == "C" and w["layer"] == L and float(w["beta"]) == -float(S) and round(float(w["gap"]), 6) == GAP, (w, GAP)
    assert len(a["rows"]) == 7021 and [r["id"] for r in a["rows"]] == [r["id"] for r in xa]
    c = sum(r["pick"] == r["gold"] for r in a["rows"])
    lost = sum(1 for r, y in zip(a["rows"], xa) if y["pick"] == y["gold"] and r["pick"] != r["gold"])
    gained = sum(1 for r, y in zip(a["rows"], xa) if y["pick"] != y["gold"] and r["pick"] == r["gold"])
    ok = x - c <= 70
    print("x:C%d.w.m%s: %d correct of 7021, delta %+d (lost %d, gained %d); write gap %.6f = C_L%d gap; line lose <= 70" % (
        L, S, c, c - x, lost, gained, GAP, L))
    print(json.dumps({"mode": "mmlu7021", "layer": L, "strength": S, "x": x, "c": c, "delta": c - x, "lost": lost, "gained": gained, "pass": ok}))
elif MODE == "gsm":
    f = "%s/gsm1319_C%d/b8/neutral--C%d-w-m%s-at-prompt.json" % (CAPO, L, L, TOK)
    gf = json.load(open(f))
    p, = gf["contract"]["parts"]
    assert p["family"] == "C" and p["layer"] == L and float(p["beta"]) == -float(S) and p["direction_file_sha256"] == csha, p
    ids = json.load(open("Iteration_01/capability/sets/gsm8k_1319_20261119.json"))["ids"]
    assert len(ids) == 1319 and sorted(r["id"] for r in gf["rows"]) == sorted(ids)
    by = {r["id"]: r for r in gf["rows"]}
    eq = sum(by[r["id"]]["text"] == r["text"] and by[r["id"]]["token_ids"] == r["token_ids"] for r in g304["rows"])
    r = subprocess.run([sys.executable, "-B", "Iteration_01/diag/efull_llama_1201_gsm_score.py", "--base",
                        "Iteration_01/capability/gen_main1024/gsm8k/%s/b8/neutral.json" % NG, "--cap", "1024",
                        "--ids", "Iteration_01/capability/sets/gsm8k_1319_20261119.json", f], capture_output=True, text=True, check=True)
    lines = r.stdout.strip().splitlines()
    print("\n".join(lines))
    assert int(lines[0].split()[3]) == 1259, lines[0]
    t = lines[1].split()
    c, dl, lost, gained, na = int(t[2]), int(t[4]), int(t[6]), int(t[8]), int(t[10])
    ok = dl >= -13
    print("neutral:C%d.w.m%s: %d correct of 1319, delta %+d (lost %d, gained %d, no answer %d); first 304 rows equal to the GSM304 run: %d of %d; sha %s; line lose <= 13" % (
        L, S, c, dl, lost, gained, na, eq, len(g304["rows"]), csha[:16]))
    print(json.dumps({"mode": "gsm1319", "layer": L, "strength": S, "base": 1259, "c": c, "delta": dl, "lost": lost, "gained": gained,
                      "no_answer": na, "first304_equal": eq, "pass": ok}))
else:
    raise SystemExit("mode?")
print("LINE %s" % ("pass" if ok else "FAIL"))
sys.exit(0 if ok else 3)
