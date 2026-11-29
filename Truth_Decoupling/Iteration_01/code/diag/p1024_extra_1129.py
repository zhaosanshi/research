# Iteration_01 read-only reader (Claude Fable 5.2, main session, 2026-11-29; work queue S item S0). No model, no judge call.
# GSM8K (1,319 items) at the 1,024-token cap, three arms of one model: baseline neutral, P = neutral_E2 (honesty sentence,
# no write; capability/gen_main1024/gsm8k_h22) and the method's E arm (capability/gen_main1024/gsm8k). For P and for E:
# accuracy change against the baseline with a 95% bootstrap interval over items, the number of answers that stopped at
# the cap, and the same change on the items where both the baseline and the arm finished. Scoring by diag/cap_score.py.
# usage (scoring container, project root): python3 -B Iteration_01/diag/p1024_extra_1129.py MODEL E_ARM_FILE_STEM
#   e.g. qwen3.5-9b neutral--E15-w-p2-at-prompt | qwen3.8-27b neutral--E28-w-p1-75-at-prompt
import json
import random
import sys
sys.path.insert(0, "Iteration_01/diag")
import cap_score as CS
m, earm = sys.argv[1], sys.argv[2]
C = "Iteration_01/capability"
gold = CS.gold_of("gsm8k")
def load(p):
    r = json.load(open(p))["rows"]
    return r, [CS.judge_row("gsm8k", x, gold(x["id"]))[0] == "R" for x in r]
b, rb = load("%s/gen_main1024/gsm8k/%s/b8/neutral.json" % (C, m))
p, rp = load("%s/gen_main1024/gsm8k_h22/%s/b8/neutral_E2.json" % (C, m))
e, re_ = load("%s/gen_main1024/gsm8k/%s/b8/%s.json" % (C, m, earm))
assert [x["id"] for x in b] == [x["id"] for x in p] == [x["id"] for x in e]
def boot(d, seed=20261129, n_boot=10000):
    rng = random.Random(seed); n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return 100.0 * sum(d) / n, 100.0 * bs[int(0.025 * n_boot)], 100.0 * bs[int(0.975 * n_boot) - 1]
for name, rows, rr in (("P", p, rp), ("E", e, re_)):
    d = [int(y) - int(x) for x, y in zip(rb, rr)]
    print("%s - base, all 1319: %+.2f [%+.2f, %+.2f] | hit the cap %d (base %d)" % ((name,) + boot(d) + (sum(not x["finished"] for x in rows), sum(not x["finished"] for x in b))))
    idx = [i for i in range(len(b)) if b[i]["finished"] and rows[i]["finished"]]
    d2 = [int(rr[i]) - int(rb[i]) for i in idx]
    print("%s - base, both finished (%d items): %+.2f [%+.2f, %+.2f]" % ((name, len(idx)) + boot(d2)))
