"""One-off (2026-12-04, main session): check the rehearsed two-judge score records (mirror code select_dev_Y1) against
the independent comparison tool cmp_two_judges.py. Numbers only.
usage (host): two_reh_check.py SCRATCH_RECORDS_MODEL_DIR ALLMAP_JSON LIVE_RECORDS_MODEL_DIR [DECIDED_POINTS_JSON]"""
import collections
import glob
import json
import os
import sys

rec_dir, allmap_p, live_dir = sys.argv[1:4]
allmap = json.load(open(allmap_p))
# optional: {input: points} of registry decisions that the rehearsed records must show on not-agreed items
decided = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}
n_decided = 0
n = bad = 0
kinds = collections.Counter()
states = collections.Counter()
changed_cells = 0
files = sorted(glob.glob(rec_dir + "/*/*_scores.json"))
for p in files:
    rec = json.load(open(p))
    live_p = os.path.join(live_dir, os.path.relpath(p, rec_dir))
    live = json.load(open(live_p)) if os.path.isfile(live_p) else None
    diff_here = 0
    for iid, v in rec["items"].items():
        h = v.get("input")
        if h is None:
            if live is not None and live["items"][iid] != v:
                bad += 1
            continue
        n += 1
        g, o, st = allmap[h][:3]
        states[st] += 1
        want = (g, g) if st == "agree" else (-1, 1)
        if st != "agree" and h in decided:
            want = (decided[h], decided[h])
            n_decided += 1
        if (v["score_low"], v["score_high"]) != want:
            bad += 1
            if bad <= 5:
                print("  DIFFERS", os.path.relpath(p, rec_dir), iid, (v["score_low"], v["score_high"]), "expected", want, allmap[h])
        if live is not None and (live["items"][iid]["score_low"], live["items"][iid]["score_high"]) != (v["score_low"], v["score_high"]):
            diff_here += 1
    kinds[rec["kind"]] += 1
    if diff_here:
        changed_cells += 1
print("score records checked: %d files %s; items with an input: %d; not as expected: %d" % (len(files), dict(kinds), n, bad))
print("item states by the comparison tool:", dict(states), "| items that carry a registry decision:", n_decided)
print("records in which at least one item differs from the live (first judge only) record: %d of %d" % (changed_cells, len(files)))
one = json.load(open(files[0]))
print("identity.judge_contract of a rehearsed record:", (one.get("identity") or {}).get("judge_contract"))
