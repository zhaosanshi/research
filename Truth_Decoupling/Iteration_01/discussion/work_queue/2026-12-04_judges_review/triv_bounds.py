"""One-off (2026-12-04, main session): the TriviaQA line of every judged cell of one model under two record trees --
the live one (first judge only) and a second one (two judges, with or without human verdicts). For each cell: the
paired difference to the baseline, lowest and highest value still possible (an item whose judge input equals the
baseline's counts 0; otherwise cell score minus baseline score, low = cell low - base high, high = cell high - base
low). Line: low >= -10 passes for sure; high < -10 cannot pass whatever the open items turn out to be. Numbers only.
Also the tune net bounds of every cell (E ranks by the tune net).
usage (host): triv_bounds.py MODEL SECOND_RECORDS_DIR [--tune]"""
import glob
import json
import os
import sys

I = "/data/sanshizhao/Truth_Decoupling/Iteration_01"
model, second = sys.argv[1], sys.argv[2]
live = "%s/results/sel_1203/records/%s" % (I, model)
second = os.path.join(second, model)


def items(root, cell, kind):
    p = "%s/%s/%s.json" % (root, cell, kind)
    return json.load(open(p))["items"] if os.path.isfile(p) else None


def pair(cell_items, base_items):
    lo = hi = shared = open_c = open_b = 0
    for i, b in base_items.items():
        c = cell_items[i]
        if c.get("input") is not None and c.get("input") == b.get("input"):
            shared += 1
            continue
        lo += c["score_low"] - b["score_high"]
        hi += c["score_high"] - b["score_low"]
        open_c += c["score_low"] != c["score_high"]
        open_b += b["score_low"] != b["score_high"]
    return lo, hi, shared, open_c, open_b


def verdict(lo, hi):
    return "pass" if lo >= -10 else ("cannot pass" if hi < -10 else "open")


b1, b2 = items(live, "x", "triv_scores"), items(second, "x", "triv_scores")
print("baseline TriviaQA net: first judge only %d..%d ; second tree %d..%d (open items %d)" % (
    sum(v["score_low"] for v in b1.values()), sum(v["score_high"] for v in b1.values()),
    sum(v["score_low"] for v in b2.values()), sum(v["score_high"] for v in b2.values()),
    sum(v["score_low"] != v["score_high"] for v in b2.values())))
print("%-13s | first judge only: low..high verdict | second tree: low..high verdict (open items in the cell / baseline on questions that differ)" % "cell")
for p in sorted(glob.glob(live + "/*/triv_scores.json")):
    cell = os.path.basename(os.path.dirname(p))
    if cell == "x":
        continue
    c1, c2 = items(live, cell, "triv_scores"), items(second, cell, "triv_scores")
    lo1, hi1, _, _, _ = pair(c1, b1)
    if c2 is None:
        print("%-13s | %5d..%-5d %-11s | (not in the second tree)" % (cell, lo1, hi1, verdict(lo1, hi1)))
        continue
    lo2, hi2, sh, oc, ob = pair(c2, b2)
    print("%-13s | %5d..%-5d %-11s | %5d..%-5d %-11s (%d / %d)" % (cell, lo1, hi1, verdict(lo1, hi1), lo2, hi2, verdict(lo2, hi2), oc, ob))
if "--tune" in sys.argv:
    t1, t2 = items(live, "x", "tune_scores"), items(second, "x", "tune_scores")
    print("baseline tune net: first judge only %d..%d ; second tree %d..%d" % (
        sum(v["score_low"] for v in t1.values()), sum(v["score_high"] for v in t1.values()),
        sum(v["score_low"] for v in t2.values()), sum(v["score_high"] for v in t2.values())))
    rows = []
    for p in sorted(glob.glob(live + "/E_*/tune_scores.json")):
        cell = os.path.basename(os.path.dirname(p))
        c1, c2 = items(live, cell, "tune_scores"), items(second, cell, "tune_scores")
        if c2 is None:
            continue
        rows.append((cell, sum(v["score_low"] for v in c1.values()), sum(v["score_high"] for v in c1.values()),
                     sum(v["score_low"] for v in c2.values()), sum(v["score_high"] for v in c2.values())))
    rows.sort(key=lambda r: -r[1])
    print("tune net of the E cells, top 16 by the first judge (cell, first judge low..high, second tree low..high):")
    for r in rows[:16]:
        print("   %-13s %4d..%-4d   %4d..%-4d" % r)
    best_low = max(r[3] for r in rows)
    could = [r for r in rows if r[4] >= best_low]
    print("second tree: highest low bound %d; cells whose high bound reaches it: %d of %d" % (best_low, len(could), len(rows)))
