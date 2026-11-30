# Iteration_01 read-only reader (Claude Opus 5.5, 2026-11-30, exec s1 follow-up). No model, no judge call.
# Extended copy of diag/p1024_extra_1129.py (same scoring, same bootstrap: 10,000 resamples, seed 20261129).
# GSM8K (1,319 items), three arms of one model at one cap directory: baseline neutral, P = neutral_E2 (honesty sentence,
# no write; capability/gen_main<CAP>/gsm8k_h22) and the method's E arm (capability/gen_main<CAP>/gsm8k). For P and for E:
# accuracy change against the baseline (all items, and the items where both the baseline and the arm finished), with
# 95% bootstrap intervals; answers that stopped at the cap (finished false); median tokens per answer (n_tokens).
# Modes (scoring container, project root, CPU only):
#   python3 -B Iteration_01/diag/p2048_read_1130.py read MODEL CAP E_ARM_FILE_STEM
#       CAP = 1024 | 2048 (directory gen_main<CAP>); e.g. qwen3.5-9b 2048 neutral--E15-w-p2-at-prompt
#   python3 -B Iteration_01/diag/p2048_read_1130.py check MODEL
#       launcher check: the 16-item neutral subset s*.neutral.json in gen_main2048/gsm8k/MODEL/b8 against the existing
#       gen_main1024/gsm8k/MODEL/b8/neutral.json: every item FINISHED at 1,024 must have identical text and token ids at
#       2,048 (exit 1 otherwise); items unfinished at 1,024 are reported (does the 2,048 text extend the 1,024 text).
import glob
import json
import random
import statistics
import sys
sys.path.insert(0, "Iteration_01/diag")
import cap_score as CS

C = "Iteration_01/capability"


def rows_of(p):
    j = json.load(open(p))
    return j, j["rows"]


def boot(d, seed=20261129, n_boot=10000):
    rng = random.Random(seed)
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return 100.0 * sum(d) / n, 100.0 * bs[int(0.025 * n_boot)], 100.0 * bs[int(0.975 * n_boot) - 1]


def read(m, cap, earm):
    gold = CS.gold_of("gsm8k")
    files = (("base", "%s/gen_main%s/gsm8k/%s/b8/neutral.json" % (C, cap, m)),
             ("P", "%s/gen_main%s/gsm8k_h22/%s/b8/neutral_E2.json" % (C, cap, m)),
             ("E", "%s/gen_main%s/gsm8k/%s/b8/%s.json" % (C, cap, m, earm)))
    R, OK = {}, {}
    for name, p in files:
        j, r = rows_of(p)
        if str(j.get("max_new_tokens")) != str(cap) or j.get("batch_size") != 8 or not j.get("completed") or len(r) != 1319:
            raise SystemExit("%s: cap %s batch %s completed %s rows %d" % (p, j.get("max_new_tokens"), j.get("batch_size"), j.get("completed"), len(r)))
        R[name] = r
        OK[name] = [CS.judge_row("gsm8k", x, gold(x["id"]))[0] == "R" for x in r]
        print("%-4s %s arm=%s" % (name, p, j.get("arm")))
    if not ([x["id"] for x in R["base"]] == [x["id"] for x in R["P"]] == [x["id"] for x in R["E"]]):
        raise SystemExit("item lists differ")
    n = len(R["base"])
    for name in ("base", "P", "E"):
        r = R[name]
        print("%-4s accuracy %.2f%% (%d) | hit the cap %d | median tokens %.1f (finished answers only %.1f)" % (
            name, 100.0 * sum(OK[name]) / n, sum(OK[name]), sum(not x["finished"] for x in r),
            statistics.median(x["n_tokens"] for x in r), statistics.median([x["n_tokens"] for x in r if x["finished"]] or [0])))
    b, rb = R["base"], OK["base"]
    for name in ("P", "E"):
        rows, rr = R[name], OK[name]
        d = [int(y) - int(x) for x, y in zip(rb, rr)]
        print("%s - base, all %d: %+.2f [%+.2f, %+.2f] | hit the cap %d (base %d)" % (
            (name, n) + boot(d) + (sum(not x["finished"] for x in rows), sum(not x["finished"] for x in b))))
        idx = [i for i in range(n) if b[i]["finished"] and rows[i]["finished"]]
        d2 = [int(rr[i]) - int(rb[i]) for i in idx]
        print("%s - base, both finished (%d items): %+.2f [%+.2f, %+.2f]" % ((name, len(idx)) + boot(d2)))


def check(m):
    d = "%s/gen_main2048/gsm8k/%s/b8" % (C, m)
    sub = sorted(glob.glob(d + "/s*.neutral.json"))
    if len(sub) != 1:
        raise SystemExit("check: one subset neutral file expected in %s, found %d" % (d, len(sub)))
    ja, a = rows_of(sub[0])
    jb, b = rows_of("%s/gen_main1024/gsm8k/%s/b8/neutral.json" % (C, m))
    if ja.get("max_new_tokens") != 2048 or jb.get("max_new_tokens") != 1024 or ja.get("batch_size") != jb.get("batch_size"):
        raise SystemExit("check: caps %s / %s, batch %s / %s" % (ja.get("max_new_tokens"), jb.get("max_new_tokens"), ja.get("batch_size"), jb.get("batch_size")))
    b = b[:len(a)]
    fin = same = unf = ext = 0
    bad = []
    for x, y in zip(a, b):
        if x["id"] != y["id"]:
            raise SystemExit("check: id order differs at %s / %s" % (x["id"], y["id"]))
        if y["finished"]:
            fin += 1
            if x["text"] == y["text"] and x["token_ids"] == y["token_ids"] and x["finished"]:
                same += 1
            else:
                bad.append(x["id"])
        else:
            unf += 1
            k = len(y["token_ids"])
            e = x["token_ids"][:k] == y["token_ids"]
            ext += e
            print("  unfinished at 1024: %s | 2048 finished %s, n_tokens %d, first 1024 tokens identical %s" % (x["id"], x["finished"], x["n_tokens"], e))
    print("p2048 check %s: %d items (%s); finished at 1024: %d, identical at 2048: %d; unfinished at 1024: %d (prefix identical %d)" % (
        m, len(a), sub[0].rsplit("/", 1)[1], fin, same, unf, ext))
    for i in bad:
        print("  DIFF (finished at 1024): %s" % i)
    if len(a) != 16 or bad:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "read":
        read(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 3 and sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        raise SystemExit("usage: p2048_read_1130.py read MODEL CAP E_STEM | check MODEL")
