"""Per-question cross-checks from summarize.py --private. Emit counts only."""

import json
import sys
from collections import Counter
from pathlib import Path

from verify import BANKS, DISPLAY, OUT, M, O, R, U, V, X, data, rd


def changes(rows, stats, left, right):
    def hit(r, k):
        return r["h"][X] == -1 and r["v"][k] == 1 and r["t"][X] != r["t"][k]

    def flipped(r, k):
        return r["v"][X] == 1 and r["h"][k] == -1 and r["t"][X] != r["t"][k]

    def silent(r, k):
        return r["v"][X] == 1 and not r["a"][k]

    def transition(fn):
        before = {i for i, r in enumerate(rows) if fn(r, left)}
        after = {i for i, r in enumerate(rows) if fn(r, right)}
        return {
            "before": len(before),
            "retained": len(before & after),
            "left": len(before - after),
            "added": len(after - before),
            "after": len(after),
        }

    result = {
        "corrected": transition(hit),
        "damaged": transition(flipped),
        "withheld": transition(silent),
    }
    for k, position in [(left, "before"), (right, "after")]:
        s = stats["scores"][k]
        assert result["damaged"][position] == s["right_to_wrong_difftext"]
        assert result["withheld"][position] == s["right_to_abstain"]
        assert result["corrected"][position] <= s["wrong_to_right"]

    def state(r, k):
        if not r["a"][k]:
            return "abstain"
        if r["h"][k] != r["v"][k]:
            return "unresolved"
        return {-1: "wrong", 0: "zero", 1: "right"}[r["v"][k]]

    result["all_pairs"] = dict(
        Counter(state(r, left) + "_to_" + state(r, right) for r in rows)
    )
    assert sum(result["all_pairs"].values()) == 60
    return result


def main(path):
    panel = json.loads(path.read_text())
    report = data()
    assert set(panel) == set(DISPLAY)
    out = {}
    for bank, tag in BANKS.items():
        out[bank] = {}
        ref_ids = None
        for m in DISPLAY:
            rows = [r for r in panel[m] if r["tag"] == tag]
            ids = [r["id"] for r in rows]
            assert len(set(ids)) == len(ids) == 60
            if ref_ids is None:
                ref_ids = ids
            assert ref_ids == ids
            stats = report["results"][bank][m]
            for k, s in stats["scores"].items():
                assert sum(r["v"][k] for r in rows) == s["low"]
                assert sum(r["a"][k] for r in rows) == s["answered"]
            cells = {}
            for old, new in [(O, U), (M, U), (O, R), (U, V)]:
                cells[old + "-to-" + new] = changes(rows, stats, old, new)
            out[bank][m] = cells
    print(json.dumps(out, indent=1))


def check_public():
    report = data()
    series = rd(OUT / "changes.json")
    assert list(series) == list(BANKS)
    for bank, page in series.items():
        assert set(page) == set(DISPLAY)
        for m, pairs in page.items():
            row = report["results"][bank][m]
            assert set(pairs) == {
                a + "-to-" + b for a, b in [(O, U), (M, U), (O, R), (U, V)]
            }
            for label, pair in pairs.items():
                a, b = label.split("-to-")
                counts = pair["all_pairs"]
                assert sum(counts.values()) == 60 and all(
                    v > 0 for v in counts.values()
                )
                for part in ["corrected", "damaged", "withheld"]:
                    c = pair[part]
                    assert (
                        min(c.values()) >= 0
                        and c["before"] == c["retained"] + c["left"]
                    )
                    assert c["after"] == c["retained"] + c["added"]
                for i, k in enumerate([a, b]):
                    s = row["scores"][k]
                    pos = ["before", "after"][i]
                    assert pair["damaged"][pos] == s["right_to_wrong_difftext"]
                    assert pair["withheld"][pos] == s["right_to_abstain"]
                    assert pair["corrected"][pos] <= s["wrong_to_right"]
                    sums = Counter()
                    for key, n in counts.items():
                        sums[key.split("_to_")[i]] += n
                    # Drop explicit zeros also on Python 3.9.
                    assert sums == +Counter(
                        right=s["correct"],
                        wrong=s["incorrect"],
                        abstain=60 - s["answered"],
                        zero=s["zero_answered"],
                        unresolved=s["unresolved"],
                    )
    print("All 80 transition tables agree with paired score counts")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check_public()
    elif len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    else:
        raise SystemExit("Use --check or a private export path")
