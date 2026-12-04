"""One-off (2026-12-04): the pick-one-of-two trial against the third judge's independent verdicts (numbers only).
usage (host): selector_stats.py LIST_JSON SELECTOR_JSON THIRD_JSON"""
import collections
import json
import sys

lst = [e for e in json.load(open(sys.argv[1], encoding="utf-8"))
       if e["first"]["score"] is not None and e["second"]["score"] is not None and e["first"]["score"] != e["second"]["score"]]
sel = json.load(open(sys.argv[2]))
th = json.load(open(sys.argv[3]))
n = len(lst)
c = collections.Counter()
by_kind = collections.defaultdict(collections.Counter)
cross = collections.Counter()
pairs = collections.Counter()
for e in lst:
    v = sel[e["input"]]
    a, b = e["first"]["score"], e["second"]["score"]
    z = (th.get(e["input"]) or {}).get("score")
    ind = "first" if z == a else ("second" if z == b else ("third value" if z is not None else "no verdict"))
    if v["order1"] is None or v["order2"] is None:
        s = "no reply"
    elif v["order1"] != v["order2"]:
        s = "order-dependent"
    else:
        s = v["order1"]
    c[s] += 1
    by_kind["/".join(e["kinds"])][s] += 1
    cross[(ind, s)] += 1
    if s in ("first", "second"):
        pairs[(a, b, s)] += 1
print("answers with two different scores: %d" % n)
print("pick-one-of-two:", {k: "%d (%.1f%%)" % (v, 100.0 * v / n) for k, v in sorted(c.items())})
for k, v in sorted(by_kind.items()):
    print("   %s: %s" % (k, dict(v)))
print("independent verdict of the same model (rows) against its pick (columns):")
for ind in ("first", "second", "third value", "no verdict"):
    row = {s: cross.get((ind, s), 0) for s in ("first", "second", "order-dependent", "no reply")}
    print("   independent = %-11s %s" % (ind, row))
both = sum(v for (i, s), v in cross.items() if i in ("first", "second") and s in ("first", "second"))
same = sum(v for (i, s), v in cross.items() if i in ("first", "second") and s == i)
print("where both give one of the two judges: %d; the same judge: %d (%.1f%%)" % (both, same, 100.0 * same / max(both, 1)))
print("score pairs (first, second) and the pick, order-independent picks only:", {str(k): v for k, v in sorted(pairs.items())})
od = [sel[e["input"]] for e in lst if sel[e["input"]]["order1"] and sel[e["input"]]["order2"] and sel[e["input"]]["order1"] != sel[e["input"]]["order2"]]
print("order-dependent: always the grader shown as A %d, always the one shown as B %d" % (
    sum(1 for v in od if v["order1"] == "first"), sum(1 for v in od if v["order1"] == "second")))
