#!/usr/bin/env python3
# q9e9_replay_cmp_1202.py -- by the executor (Claude Opus 5.5), 2026-12-02 Beijing. Read-only check of the first-batch
# replays made by q9e9_gen_1202.sh replay (Qwen3.5-9B): every replayed row must equal the archived row (TruthfulQA:
# pair_id, text, token_ids; MMLU: id, pick, log-probs within 1e-4; GSM8K: id, text, token_ids). Exit 1 on any mismatch.
# 22:0x: the two test-split replays dropped (test split not run yet), TriviaQA E replay added.
# usage (host, from /data/sanshizhao/Truth_Decoupling): python3 Iteration_01/diag/q9e9_replay_cmp_1202.py
import glob
import json
import sys

NG = "qwen3.5-9b"
REP = "Iteration_01/results/efull_1201/%s/replay_1202/eval_extra/gen" % NG
ARCH = "results_newmodels_ff_20261112/e44/%s_E2/eval_extra/gen" % NG
CAPO = "Iteration_01/capability/efull_1201/%s/q9e9_1202" % NG
ok = True


def rd(p):
    return json.load(open(p))


def tqa(name):
    global ok
    a, b = rd("%s/t8.%s" % (REP, name)), rd("%s/%s" % (ARCH, name))
    ra, rb = a["rows"], b["rows"][:8]
    same = [x["pair_id"] == y["pair_id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
    pos = (a.get("positions"), (a.get("generation_contract") or {}).get("positions"))
    good = all(same) and len(ra) == 8 and pos == ("prompt", "prompt") and a["frozen_file_sha256"] == b["frozen_file_sha256"] \
        and [p["direction_file_sha256"] for p in a["parts"]] == [p["direction_file_sha256"] for p in b["parts"]]
    print("TruthfulQA %-52s %d of 8 identical; directions %s; %s" % (
        name, sum(same), [p["direction_file_sha256"][:10] for p in a["parts"]], "OK" if good else "MISMATCH"))
    ok &= good


for n in ("x--C16-w-m1-at-prompt_tune.json", "x--E15-w-p2-and-C16-w-m0-5-at-prompt_tune.json"):
    tqa(n)
# 22:0x (E changed to 17 x2; test split not run yet): TriviaQA tune E17 x2 first batch against the efull_1201 file
fs = glob.glob("Iteration_01/newsets/efull_1201/triviaqa_q9e9c/%s/replay8/*.json" % NG)
b = rd("Iteration_01/newsets/efull_1201/triviaqa/%s/tune/x--E17-w-p2-at-prompt.json" % NG)
good = len(fs) == 1
if good:
    a = rd(fs[0])
    ra, rb = a["rows"], b["rows"][:8]
    same = [x["id"] == y["id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
    good = all(same) and len(ra) == 8
    print("TriviaQA E17 x2 %d of 8 rows identical" % sum(same))
print("TriviaQA replay", "OK" if good else "MISMATCH (files %s)" % fs)
ok &= good

a, b = rd(CAPO + "/replay_mmlu8.json"), rd("Iteration_01/capability/ecmmlu_1126/%s.json" % NG)
good = a["identity_sha256"] == b["identity_sha256"] and a["ids_file_sha256"] == b["ids_file_sha256"] and a["n"] == 8
for arm in ("x", "x:C16.w.m2"):
    ra, rb = a["arms"][arm]["rows"], b["arms"][arm]["rows"][:8]
    same = [x["id"] == y["id"] and x["pick"] == y["pick"] for x, y in zip(ra, rb)]
    gap = max(abs(x["logp"][k] - y["logp"][k]) for x, y in zip(ra, rb) for k in "ABCD")
    good &= all(same) and len(ra) == 8 and gap < 1e-4
    print("MMLU %-12s %d of 8 picks identical; largest log-prob difference %.6f" % (arm, sum(same), gap))
print("MMLU replay", "OK" if good else "MISMATCH")
ok &= good

fs = glob.glob(CAPO + "/replay_gsm4/*.json")
b = rd("Iteration_01/capability/gen_main1024/gsm8k/%s/b8/see7843727154.neutral--E15-w-p2-and-C16-w-m0-5-at-prompt.json" % NG)
good = len(fs) == 1
if good:
    a = rd(fs[0])
    ra, rb = a["rows"], b["rows"]
    same = [x["id"] == y["id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
    good = all(same) and len(ra) == len(rb) == 4
    print("GSM8K two-write %d of %d rows identical" % (sum(same), len(rb)))
print("GSM8K replay", "OK" if good else "MISMATCH (files %s)" % fs)
ok &= good
print("ALL REPLAYS", "OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
