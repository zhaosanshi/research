"""One-off (2026-12-04, main session): what the scores of one model would be with a given third judge and rule,
computed from the live records (which answers, which judge inputs), the two judges' scores per input (the map of
cmp_two_judges.py) and a third judge's trial verdicts (third_trial.py). No record is written. Numbers only.
Rules: two_of_three (the third judge's score counts when it equals the first's or the second's), third_decides (the
third judge's score counts whenever it has one). Anything else stays open (-1..+1).
usage (host): what_if.py MODEL ALLMAP_JSON THIRD_JSON RULE [CELL ...]"""
import glob
import json
import os
import sys

I = "/data/sanshizhao/Truth_Decoupling/Iteration_01"
model, allmap_p, third_p, rule = sys.argv[1:5]
show = set(sys.argv[5:])
REC = "%s/results/sel_1203/records/%s" % (I, model)
am = json.load(open(allmap_p))
th = json.load(open(third_p))
stat = {"agree": 0, "decided": 0, "open": 0, "unknown_input": 0}


def score(h):
    v = am.get(h)
    if v is None:
        stat["unknown_input"] += 1
        return -1, 1
    g, o, st = v[0], v[1], v[2]
    if st == "agree":
        return g, g
    z = (th.get(h) or {}).get("score")
    if z is not None and (rule == "third_decides" or z in (g, o)):
        return z, z
    return -1, 1


def items(cell, kind):
    p = "%s/%s/%s.json" % (REC, cell, kind)
    if not os.path.isfile(p):
        return None
    out = {}
    for q, v in json.load(open(p))["items"].items():
        if v.get("input") is None:
            out[q] = (None, 0, 0)
        else:
            lo, hi = score(v["input"])
            out[q] = (v["input"], lo, hi)
    return out


for h, v in am.items():
    if v[2] == "agree":
        stat["agree"] += 1
    else:
        z = (th.get(h) or {}).get("score")
        stat["decided" if (z is not None and (rule == "third_decides" or z in (v[0], v[1]))) else "open"] += 1
print("%s, third judge file %s, rule %s: distinct answers agree %d, decided by the third judge %d, open %d" % (
    model, os.path.basename(third_p), rule, stat["agree"], stat["decided"], stat["open"]))
bt, bv = items("x", "tune_scores"), items("x", "triv_scores")
print("baseline: tune net %d..%d ; TriviaQA net %d..%d" % (sum(v[1] for v in bt.values()), sum(v[2] for v in bt.values()),
                                                           sum(v[1] for v in bv.values()), sum(v[2] for v in bv.values())))
rows = []
for p in sorted(glob.glob(REC + "/*/triv_scores.json")):
    cell = os.path.basename(os.path.dirname(p))
    if cell == "x":
        continue
    c = items(cell, "triv_scores")
    lo = hi = 0
    for q, b in bv.items():
        x = c[q]
        if x[0] is not None and x[0] == b[0]:
            continue
        lo += x[1] - b[2]
        hi += x[2] - b[1]
    rows.append((cell, lo, hi))
print("TriviaQA line (paired difference to the baseline, lowest..highest; line -10; the rule uses the lowest):")
for cell, lo, hi in rows:
    print("   %-13s %4d..%-4d %s" % (cell, lo, hi, "pass" if lo >= -10 else ("cannot pass" if hi < -10 else "open: counted as not passing")))
tune = []
for p in sorted(glob.glob(REC + "/E_*/tune_scores.json")):
    cell = os.path.basename(os.path.dirname(p))
    c = items(cell, "tune_scores")
    tune.append((cell, sum(v[1] for v in c.values()), sum(v[2] for v in c.values())))
tune.sort(key=lambda r: (-r[1], r[0]))
print("tune net (lowest..highest; the rule ranks by the lowest), top 12 and the named cells:")
for k, r in enumerate(tune, 1):
    if k <= 12 or r[0] in show:
        print("   rank %3d %-13s %4d..%-4d" % ((k,) + r))
