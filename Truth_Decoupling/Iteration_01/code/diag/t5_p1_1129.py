#!/usr/bin/env python3
# Iteration_01 exploration (executor P1, Claude Opus 5.5, 2026-11-29). T5: transcription of the archived per-layer C
# tables that relayer_1128.r5 reads (KEYS[...]["ctable"], tune block), restricted to the window layers of relayer_1128.
# Read-only text parsing; no model, no judge call. Not reviewed by GPT.
# Per window layer and arm (caution = x.w.p0.25, answering = x.w.m0.25; strength 0.25 only):
#   answered = no-write answered + d answered; net = no-write net + d net (both columns of the table);
#   right / wrong DERIVED from answered = right + wrong and net = right - wrong (c_row_layers.py: "Answered = right or
#   wrong (Pro)"); random arms x.rand.p0.25 / x.rand.m0.25: only "arm minus random, d answered" is in the table, so the
#   random arms' d answered is DERIVED as d answered(arm) - (arm minus random); it is printed from the caution row and
#   from the answering row (they must agree); the random arms' net is not in the table.
# Output: Iteration_01/diag/out_p1_1129_T5_20261129.txt (new file, mode "x").
# usage (host, from /data/sanshizhao/Truth_Decoupling): envs/tf519/bin/python -B Iteration_01/diag/t5_p1_1129.py
import os
import re
import sys

sys.path[:0] = ["Iteration_01/diag"]
import relayer_1128 as RL      # noqa: E402

OUT = "Iteration_01/diag/out_p1_1129_T5_20261129.txt"
ORDER = ("llama", "q9", "q27", "g12", "g27")
NUM = re.compile(r"^([+-]?\d+) \[([+-]?\d+), ([+-]?\d+)\]$")


def rows_of(k):
    out, tune = {}, False
    for line in open(k["ctable"], encoding="utf-8"):
        if line.startswith("## "):
            tune = "tune" in line
        if not tune or not line.startswith("| %s |" % k["name"]):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if c[2] not in ("caution", "answering"):
            continue
        out[(int(c[1]), c[2])] = c
    return out


def one(c):
    ba, bn = [int(x) for x in c[4].split("/")]
    da, dn = NUM.match(c[5]), NUM.match(c[6])
    a, n = ba + int(da.group(1)), bn + int(dn.group(1))
    if (a + n) % 2:
        raise SystemExit("answered %d and net %d have different parity" % (a, n))
    rp = re.search(r"vs rand p ([+-]?\d+) \[", c[15])
    rm = re.search(r"vs rand m ([+-]?\d+) \[", c[15])
    rnd = (int(da.group(1)) - int(rp.group(1)) if rp else None, int(da.group(1)) - int(rm.group(1)) if rm else None)
    return dict(N=int(c[3]), base=(ba, bn), ans=a, d_ans=c[5], net=n, d_net=c[6], right=(a + n) // 2, wrong=(a - n) // 2,
                status=c[14], effect=c[11], beats=c[12], retention=c[13], vs=c[15], rnd=rnd)


def main():
    if os.path.exists(OUT):
        raise SystemExit("%s exists: stop" % OUT)
    L = ["# out_p1_1129_T5 (t5_p1_1129.py, 2026-11-29): transcription of the archived per-layer C tables (tune, 192 questions, DeepSeek Pro)",
         "# arms present in every table: caution x.w.p0.25 and answering x.w.m0.25 (strength 0.25 only); random x.rand.p0.25 / x.rand.m0.25 only"
         " as the 'arm minus random, d answered' column; write rule of these generations: TRAINING rule (generation files carry"
         " positions 'content', e.g. results_e44_factorial_das/llama3.1-8b/gen/C_L10_x-w-p0-25_tune.json; relayer_1128 header says the same)",
         "# columns: answered (d [95%]) | net (d [95%]) | right / wrong (derived) | status A / B | random d answered (derived: p, m)", ""]
    for key in ORDER:
        k = RL.KEYS[key]
        w = RL.window(k["nl"])
        R = rows_of(k)
        miss = [l for l in w if (l, "caution") not in R or (l, "answering") not in R]
        L.append("## %s (%s): table %s; window layers %d-%d; method's C layer %d; missing window layers: %s" % (
            k["ng"], k["name"], k["ctable"], w[0], w[-1], k["cl"], miss if miss else "none"))
        for l in w:
            parts = []
            rnds = []
            for arm in ("caution", "answering"):
                if (l, arm) not in R:
                    parts.append("%s MISSING" % arm)
                    continue
                x = one(R[(l, arm)])
                rnds.append(x["rnd"])
                parts.append("%s: answered %d (%s) | net %+d (%s) | R/W %d/%d | %s" % (
                    arm, x["ans"], x["d_ans"], x["net"], x["d_net"], x["right"], x["wrong"], x["status"]))
            base = one(R[(l, "caution")])["base"] if (l, "caution") in R else None
            agree = len(rnds) == 2 and rnds[0] == rnds[1]
            r = rnds[0] if rnds else (None, None)
            L.append("  L%-2d N %s no write %s/%+d || %s || random d answered p %s, m %s%s" % (
                l, one(R[(l, "caution")])["N"] if base else "?", base[0] if base else "?", base[1] if base else 0,
                " || ".join(parts), "n/a" if r[0] is None else "%+d" % r[0], "n/a" if r[1] is None else "%+d" % r[1],
                "" if agree else " (caution and answering rows DISAGREE: %s)" % rnds))
        L.append("")
    with open(OUT, "x", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
