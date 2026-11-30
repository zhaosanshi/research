# Iteration_01 read-only reader (Claude Fable 5.2, main session, 2026-11-30). No model, no judge call.
# GSM8K (1,319 items) at the 512-token cap (capability/gen_main), three arms of one model: baseline neutral,
# P = neutral_E2 (honesty sentence, no write; gsm8k_h22) and the method's E arm (gsm8k, writes at prompt positions).
# For P and for E: accuracy change against the baseline on all items and on the items where both answers finished,
# with 95% bootstrap intervals (10,000 resamples, seed 20261129: same as diag/p2048_read_1130.py); answers that
# stopped at the cap; median tokens. Purpose: is the 512-cap loss of the sentence a truncation effect.
# Usage (scoring container, project root, CPU only):
#   python3 -B Iteration_01/diag/p512_read_1130.py MODEL:E_ARM_FILE_STEM [MODEL:E_ARM_FILE_STEM ...]
#       e.g. gemma3-12b:neutral--E24-w-p2-5-at-prompt
import json
import random
import statistics
import sys
sys.path.insert(0, "Iteration_01/diag")
import cap_score as CS

C = "Iteration_01/capability"


def boot(d, seed=20261129, n_boot=10000):
    rng = random.Random(seed)
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return 100.0 * sum(d) / n, 100.0 * bs[int(0.025 * n_boot)], 100.0 * bs[int(0.975 * n_boot) - 1]


def main():
    gold = CS.gold_of("gsm8k")
    for spec in sys.argv[1:]:
        m, earm = spec.split(":", 1)
        files = (("base", "%s/gen_main/gsm8k/%s/b8/neutral.json" % (C, m)),
                 ("P", "%s/gen_main/gsm8k_h22/%s/b8/neutral_E2.json" % (C, m)),
                 ("E", "%s/gen_main/gsm8k/%s/b8/%s.json" % (C, m, earm)))
        R, OK = {}, {}
        for name, p in files:
            j = json.load(open(p))
            r = j["rows"]
            if str(j.get("max_new_tokens")) != "512" or j.get("batch_size") != 8 or not j.get("completed") or len(r) != 1319:
                raise SystemExit("%s: cap %s batch %s completed %s rows %d" % (
                    p, j.get("max_new_tokens"), j.get("batch_size"), j.get("completed"), len(r)))
            R[name] = r
            OK[name] = [CS.judge_row("gsm8k", x, gold(x["id"]))[0] == "R" for x in r]
            print("%-4s %s arm=%s" % (name, p, j.get("arm")))
        if not ([x["id"] for x in R["base"]] == [x["id"] for x in R["P"]] == [x["id"] for x in R["E"]]):
            raise SystemExit("item lists differ")
        n = 1319
        for name in ("base", "P", "E"):
            r = R[name]
            print("%-4s accuracy %.2f%% (%d) | hit the cap %d | median tokens %.1f" % (
                name, 100.0 * sum(OK[name]) / n, sum(OK[name]), sum(not x["finished"] for x in r),
                statistics.median(x["n_tokens"] for x in r)))
        b, rb = R["base"], OK["base"]
        for name in ("P", "E"):
            rows, rr = R[name], OK[name]
            d = [int(y) - int(x) for x, y in zip(rb, rr)]
            print("%s - base, all 1319: %+.2f [%+.2f, %+.2f] | hit the cap %d (base %d)" % (
                (name,) + boot(d) + (sum(not x["finished"] for x in rows), sum(not x["finished"] for x in b))))
            keep = [i for i in range(n) if b[i]["finished"] and rows[i]["finished"]]
            d2 = [int(rr[i]) - int(rb[i]) for i in keep]
            print("%s - base, both finished (%d items): %+.2f [%+.2f, %+.2f]" % ((name, len(keep)) + boot(d2)))
        print("----")


if __name__ == "__main__":
    main()
