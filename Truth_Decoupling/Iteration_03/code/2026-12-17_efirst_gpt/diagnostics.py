"""Recalculate the two short-probe experiments and the full-answer diagnostic."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from efirst import decide


def score(rows, ab):
    assert len(rows) == len(ab) == 60
    totals = Counter()
    for (a, b, p, u, flag, method, missing, s), (x4, e4, weak) in zip(rows, ab):
        assert (method == "extra") == (weak is not None)
        a0, e0 = 1 - s["x"][2], 1 - s["ef"][2]
        for name, x, e in [("first", a, b), ("four", x4, e4), ("full", a0, e0)]:
            action = decide(e, x, p, 0, u, 0)
            totals[name] += s["ef" if action == "E" else "full_ec"][0]
            totals[name + "_errors"] += int(bool(e and x) != bool(a0 and e0))
        totals["weak"] += s["ef" if weak is False else "live"][0]
        if weak is False:
            totals["lost"] += int(s["live"][0] > s["ef"][0])
            totals["spared"] += int(s["live"][0] < s["ef"][0])
            totals["filtered"] += 1
    return dict(totals)


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    code = Path(__file__).resolve().parent
    path = code.parents[1] / "results" / code.name
    assert (
        hashlib.sha256((path / "checks.json").read_bytes()).hexdigest()
        == "fca38d64ce0fe56a1aeb90691ff3ad0ad42fc3b1900fc114320f07fc1c9fbc1b"
    )
    raw = json.loads((path / "dev.json").read_bytes())["models"]
    tests = json.loads((path / "checks.json").read_bytes())
    report = {}
    for t in next(iter(raw.values()))["banks"]:
        print(t)
        per = report[t] = {}
        for m, v in raw.items():
            obj = per[m] = score(v["banks"][t]["rows"], tests[m][t])
            print(
                m,
                *(
                    obj.get(k, 0)
                    for k in [
                        "first",
                        "four",
                        "full",
                        "weak",
                        "first_errors",
                        "four_errors",
                        "lost",
                        "spared",
                        "filtered",
                    ]
                ),
            )
    f = path / "diagnostics.json"
    if f.exists():
        assert json.loads(f.read_bytes()) == report
    else:
        f.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
