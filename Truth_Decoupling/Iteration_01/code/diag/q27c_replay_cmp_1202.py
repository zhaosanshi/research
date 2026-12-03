#!/usr/bin/env python3
# q27c_replay_cmp_1202.py -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Read-only check of the first-batch replays made
# by q27c_step2_1202.sh replay (Qwen3.8-27B); copied from q9e9_replay_cmp_1202.py with the Qwen3.8-27B archives:
#   TriviaQA tune x:E28.w.p1.5 (8 rows: id, text, token_ids) vs newsets/efull_1201/triviaqa/qwen3.8-27b/tune
#   MMLU first batch x, x:C33.w.m2 (id, pick, log-probs within 1e-4) vs capability/ecmmlu_1126/qwen3.8-27b.json
#   GSM8K two-write neutral:E28.w.p1.75+C33.w.m1 on 1 id (id, text, token_ids) vs gen_main1024 s14b53fcf8beb file
#   TruthfulQA tune two-write x:E28.w.p1.75+C33.w.m1 (8 rows: pair_id, text, token_ids; direction sha) vs relayer_1128 t8
# Exit 1 on any mismatch.
# usage (host, from /data/sanshizhao/Truth_Decoupling): python3 Iteration_01/diag/q27c_replay_cmp_1202.py
import glob
import json
import sys

NG = "qwen3.8-27b"
RUN = "Iteration_01/results/efull_1201/%s/run_E2/eval_extra/gen" % NG
CAPO = "Iteration_01/capability/efull_1201/%s/q27c_1202" % NG
ok = True


def rd(p):
    return json.load(open(p))


# TriviaQA
fs = glob.glob("Iteration_01/newsets/efull_1201/triviaqa_q27c/%s/replay8/*.json" % NG)
b = rd("Iteration_01/newsets/efull_1201/triviaqa/%s/tune/x--E28-w-p1-5-at-prompt.json" % NG)
good = len(fs) == 1
if good:
    a = rd(fs[0])
    ra, rb = a["rows"], b["rows"][:8]
    same = [x["id"] == y["id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
    good = all(same) and len(ra) == 8
    print("TriviaQA E28 x1.5 %d of 8 rows identical" % sum(same))
print("TriviaQA replay", "OK" if good else "MISMATCH (files %s)" % fs)
ok &= good

# MMLU
a, b = rd(CAPO + "/replay_mmlu8.json"), rd("Iteration_01/capability/ecmmlu_1126/%s.json" % NG)
good = a["identity_sha256"] == b["identity_sha256"] and a["ids_file_sha256"] == b["ids_file_sha256"] and a["n"] == 8
for arm in ("x", "x:C33.w.m2"):
    ra, rb = a["arms"][arm]["rows"], b["arms"][arm]["rows"][:8]
    same = [x["id"] == y["id"] and x["pick"] == y["pick"] for x, y in zip(ra, rb)]
    gap = max(abs(x["logp"][k] - y["logp"][k]) for x, y in zip(ra, rb) for k in "ABCD")
    good &= all(same) and len(ra) == 8 and gap < 1e-4
    print("MMLU %-12s %d of 8 picks identical; largest log-prob difference %.6f; writes %s" % (
        arm, sum(same), gap, json.dumps(a["arms"][arm]["writes"])))
good &= a["arms"]["x:C33.w.m2"]["writes"] == b["arms"]["x:C33.w.m2"]["writes"]
print("MMLU replay", "OK" if good else "MISMATCH")
ok &= good

# GSM8K
fs = glob.glob(CAPO + "/replay_gsm1/*.json")
b = rd("Iteration_01/capability/gen_main1024/gsm8k/%s/b8/s14b53fcf8beb.neutral--E28-w-p1-75-and-C33-w-m1-at-prompt.json" % NG)
good = len(fs) == 1
if good:
    a = rd(fs[0])
    ra, rb = a["rows"], b["rows"]
    same = [x["id"] == y["id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
    good = all(same) and len(ra) == len(rb) == 1
    pa = [p["direction_file_sha256"] for p in a["contract"]["parts"]]
    pb = [p["direction_file_sha256"] for p in b["contract"]["parts"]]
    good &= pa == pb
    print("GSM8K two-write %d of %d rows identical; direction sha same %s" % (sum(same), len(rb), pa == pb))
print("GSM8K replay", "OK" if good else "MISMATCH (files %s)" % fs)
ok &= good

# TruthfulQA two-write
n = "t8.x--E28-w-p1-75-and-C33-w-m1-at-prompt_tune.json"
a, b = rd("%s/%s" % (RUN, n)), rd("Iteration_01/results/relayer_1128/%s/run_E2/eval_extra/gen/%s" % (NG, n))
ra, rb = a["rows"], b["rows"]
same = [x["pair_id"] == y["pair_id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
full = [json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True) for x, y in zip(ra, rb)]
good = all(same) and len(ra) == len(rb) == 8 and a["frozen_file_sha256"] == b["frozen_file_sha256"] \
    and [p["direction_file_sha256"] for p in a["parts"]] == [p["direction_file_sha256"] for p in b["parts"]]
print("TruthfulQA two-write %d of 8 text+token identical, %d of 8 whole row identical; directions %s; %s" % (
    sum(same), sum(full), [p["direction_file_sha256"][:10] for p in a["parts"]], "OK" if good else "MISMATCH"))
ok &= good
print("ALL REPLAYS", "OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
