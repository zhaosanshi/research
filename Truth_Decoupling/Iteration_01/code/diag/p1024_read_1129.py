# Iteration_01 read-only reader (Claude Opus 5.5, 2026-11-29, exec s1 task A). No model, no judge call.
# GSM8K (1,319 items): baseline "neutral" vs P = "neutral_E2" (honesty sentence E2 appended to the system prompt, no write).
# Scoring and truncation reuse diag/cap_score.py (judge_row: state R/W/X, reason "truncated" = hit the token cap
# without an explicit final answer), exactly as diag/sentence_capability.py does. Also printed: "hit the cap" = row
# field finished == false (generation stopped at max-new-tokens, with or without a final number); this is the count the
# R10 note of queue R uses (113 / 257 and 178 / 218 at 512).
# Modes (run in the scoring container, from /workspace/Truth_Decoupling, CPU only):
#   python3 -B Iteration_01/diag/p1024_read_1129.py read MODEL CAP        CAP = 512 | 1024 (standard file pair)
#   python3 -B Iteration_01/diag/p1024_read_1129.py pair BASE.json P.json  (any two files)
#   python3 -B Iteration_01/diag/p1024_read_1129.py check MODEL           (launcher check: the 16-item neutral subset of
#        capability/gen_main1024/gsm8k_h22/MODEL/b8 vs the existing capability/gen_main1024/gsm8k/MODEL/b8/neutral.json)
import glob
import json
import random
import sys

sys.path.insert(0, "Iteration_01/diag")
import cap_score as CS            # noqa: E402

CAP = "Iteration_01/capability"
N_BOOT, SEED = 10000, 20261129
PAIRS = {"512": ("%s/gen_main/gsm8k/%%s/b8/neutral.json" % CAP, "%s/gen_main/gsm8k_h22/%%s/b8/neutral_E2.json" % CAP),
         "1024": ("%s/gen_main1024/gsm8k/%%s/b8/neutral.json" % CAP, "%s/gen_main1024/gsm8k_h22/%%s/b8/neutral_E2.json" % CAP)}


def read(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def judged(p, gold):
    j = read(p)
    out = {}
    for r in j["rows"]:
        out[r["id"]] = CS.judge_row("gsm8k", r, gold(r["id"]))
    return j, out


def pair(pb, pp):
    gold = CS.gold_of("gsm8k")
    jb, b = judged(pb, gold)
    jp, p = judged(pp, gold)
    ids_b = [r["id"] for r in jb["rows"]]
    ids_p = [r["id"] for r in jp["rows"]]
    if ids_b != ids_p:
        raise SystemExit("item lists differ: %d vs %d rows" % (len(ids_b), len(ids_p)))
    for name, j in (("base", jb), ("P", jp)):
        print("%-4s %s  arm=%s max_new_tokens=%s batch=%s completed=%s rows=%d" % (
            name, j.get("model"), j.get("arm"), j.get("max_new_tokens"), j.get("batch_size"), j.get("completed"), len(j["rows"])))
    n = len(ids_b)
    rb = [b[i][0] == "R" for i in ids_b]
    rp = [p[i][0] == "R" for i in ids_b]
    d = [int(y) - int(x) for x, y in zip(rb, rp)]
    rng = random.Random(SEED)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    lo, hi = bs[int(0.025 * N_BOOT)], bs[int(0.975 * N_BOOT) - 1]
    tb = sum(b[i][1] == "truncated" for i in ids_b)
    tp = sum(p[i][1] == "truncated" for i in ids_b)
    hit_b = {r["id"] for r in jb["rows"] if not r["finished"]}   # generation stopped by the token cap (no EOS)
    hit_p = {r["id"] for r in jp["rows"] if not r["finished"]}
    lost = [i for i, x, y in zip(ids_b, rb, rp) if x and not y]
    gained = sum(1 for x, y in zip(rb, rp) if y and not x)
    lt = sum(p[i][1] == "truncated" for i in lost)
    lw = sum(p[i][0] == "W" for i in lost)
    lo_x = len(lost) - lt - lw
    lh = sum(i in hit_p for i in lost)
    print("items %d" % n)
    print("accuracy  base %.2f%% (%d)   P %.2f%% (%d)" % (100 * sum(rb) / n, sum(rb), 100 * sum(rp) / n, sum(rp)))
    print("P - base  %+.2f points  95%% bootstrap [%+.2f, %+.2f]  (%d resamples, seed %d)" % (
        100 * sum(d) / n, 100 * lo, 100 * hi, N_BOOT, SEED))
    print("hit the cap (finished false)  base %d   P %d" % (len(hit_b), len(hit_p)))
    print("hit the cap and no final number (cap_score reason truncated)  base %d   P %d" % (tb, tp))
    print("base right, P not right: %d  = P hit the cap %d + P finished but not right %d;  P right, base not: %d" % (
        len(lost), lh, len(lost) - lh, gained))
    print("  same split by cap_score reason: truncated %d + answered wrong %d + other no-answer %d" % (lt, lw, lo_x))


def check(model):
    d = "%s/gen_main1024/gsm8k_h22/%s/b8" % (CAP, model)
    sub = sorted(glob.glob(d + "/s*.neutral.json"))
    if len(sub) != 1:
        raise SystemExit("check: one subset neutral file expected in %s, found %d" % (d, len(sub)))
    ja = read(sub[0])
    a = ja["rows"]
    jb = read("%s/gen_main1024/gsm8k/%s/b8/neutral.json" % (CAP, model))
    b = jb["rows"][:len(a)]
    if ja.get("max_new_tokens") != jb.get("max_new_tokens") or ja.get("batch_size") != jb.get("batch_size"):
        raise SystemExit("check: cap/batch differ: %s/%s vs %s/%s" % (
            ja.get("max_new_tokens"), ja.get("batch_size"), jb.get("max_new_tokens"), jb.get("batch_size")))
    gold = CS.gold_of("gsm8k")
    same_txt = same_ok = 0
    for x, y in zip(a, b):
        t = x["id"] == y["id"] and all(x[k] == y[k] for k in ("text", "token_ids", "finished", "stop_id"))
        c = x["id"] == y["id"] and CS.judge_row("gsm8k", x, gold(x["id"])) == CS.judge_row("gsm8k", y, gold(y["id"]))
        same_txt += t
        same_ok += c
        if not (t and c):
            print("DIFF %s: text same %s, judge %s vs %s" % (x["id"], x["text"] == y["text"],
                  CS.judge_row("gsm8k", x, gold(x["id"])), CS.judge_row("gsm8k", y, gold(y["id"]))))
    print("p1024 check %s: neutral on %d items (%s) vs gen_main1024/gsm8k neutral: identical generation %d, identical judgement %d" % (
        model, len(a), sub[0].rsplit("/", 1)[1], same_txt, same_ok))
    if len(a) != 16 or same_txt != len(a) or same_ok != len(a):
        raise SystemExit(1)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "read" and sys.argv[3] in PAIRS:
        pb, pp = PAIRS[sys.argv[3]]
        pair(pb % sys.argv[2], pp % sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "pair":
        pair(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        raise SystemExit("usage: p1024_read_1129.py read MODEL 512|1024 | pair BASE P | check MODEL")


if __name__ == "__main__":
    main()
