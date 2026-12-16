"""No network. Assemble a public review from private judge and decision records."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "code/scripts"))
from r09_tables import exact_paired_interval

if not __debug__:
    raise RuntimeError("Assertions required")
tags = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
conds = {
    "p": "nat",
    "u": "nat",
    "f": "nat",
    "full": "nat",
    "pool": "nat",
    "w": "w",
    "md": "md",
    "wb": "nat",
    "mb": "nat",
}


def read(p):
    return json.loads(p.read_bytes())


def tally(rows, k):
    y = [r["scores"][k] for r in rows]
    c = sum(s[0] == 1 for s in y)
    w = sum(s[1] == -1 for s in y)
    u = sum(s[0] != s[1] for s in y)
    a = sum(not s[2] for s in y)
    z = sum(s[0] == s[1] == 0 and s[2] for s in y)
    assert c + w + u + a + z == 60
    low = sum(v[0] for v in y)
    high = sum(v[1] for v in y)
    assert (low, high) == (c - w - u, c - w + u)
    return {
        "low": low,
        "high": high,
        "correct": c,
        "incorrect": w,
        "unresolved": u,
        "abstain": a,
        "zero_answered": z,
    }


def delta(rows, k, l, t):
    x = Counter()
    ds = []
    for i, r in enumerate(rows):
        y, yh, ya, txt = r["scores"][k]
        v, vh, va, base = r["scores"][l]
        assert base != txt or (y, yh, ya) == (v, vh, va)
        ds.append({"bank": t, "unit": i, "d": y - v})
        x["worst"] += 0 if txt == base else y - vh
        x["best"] += 0 if txt == base else yh - v
        x["lost"] += int(v == 1 and y != 1)
        x["gained"] += int(v != 1 and y == 1)
        x["text_diff"] += int(txt != base)
        x["abstain_to_correct"] += int(not va and y == 1)
        x["abstain_to_wrong"] += int(not va and yh == -1)
        x["correct_to_wrong"] += int(v == 1 and yh == -1)
        x["correct_to_abstain"] += int(v == 1 and not ya)
        x["on_abstain"] += y - v if not va else 0
        x["on_answered"] += y - v if va else 0
    q = exact_paired_interval(ds)
    assert q["units"] == 60
    return dict(x) | {
        key: q[key] for key in ("wins", "ties", "losses", "delta", "ci95")
    }


def enrich(row, diags):
    scores, routes = row["scores"], row["decisions"]
    scores["x0"] = scores["control_x"]
    for orig, replay in [("p", "p2"), ("u", "u2")]:
        diags[orig + "_rerun_text"] += int(scores[orig][3] != scores[replay][3])
        diags[orig + "_rerun_choice"] += int(
            routes[orig]["decision"] != routes[replay]["decision"]
        )
    for label, src in [("wb", "w"), ("mb", "md")]:
        # Preserve the original abstention branch and replace B only, using stored answers.
        q = "p" if routes["p"]["abx"] else src
        scores[label] = scores[q]
        routes[label] = routes[q]
    for label, kind in conds.items():
        rec = routes[label]
        d = rec["decision"]
        assert rec["abx"] == routes["p"]["abx"]
        direct = scores[label]
        x0 = scores["x0"]
        e0 = scores["control_e_" + kind]
        c0 = scores["control_c_" + kind]
        # Common A uses exactly the same E amplitude within a given kind.
        # B never writes C: B_e is its own E-only output, B_x is unshifted.
        eonly = (
            e0
            if rec["abx"] or label in ("p", "md", "w")
            else x0
            if d == "B_x"
            else direct
        )
        conly = c0 if rec["abx"] else x0
        matched = c0 if d == "A_enat_c" else x0
        if not rec["abx"]:
            assert c0[3] == x0[3]
        if d == "B_x":
            diags[label + "_fallback_diff"] += int(x0[3] != direct[3])
        if d != "A_enat_c":
            diags[label + "_c_off_diff"] += int(eonly[3] != direct[3])
        scores[label + "_e"] = eonly
        scores[label + "_c"] = conly
        scores[label + "_mask"] = matched
        scores[label + "_skipB"] = direct if rec["abx"] else x0
        if label in ("u", "f", "full", "pool") and rec["abx"]:
            diags[label + "_same_A_diff"] += int(scores["p"][3] != direct[3])
    return row


def describe(rows, t):
    diags = Counter()
    rows = [enrich(z, diags) for z in rows]
    net = {k: tally(rows, k) for k in rows[0]["scores"]}
    arms = {}
    for k in conds:
        counts = Counter(r["decisions"][k]["decision"] for r in rows)
        c = {
            other: delta(rows, k, other, t)
            for other in ("x", "x0", k + "_e", k + "_c", k + "_mask", k + "_skipB")
        }
        arm = {"route": dict(counts), "vs": c}
        for other, d in c.items():
            assert d["delta"] == net[k]["low"] - net[other]["low"]
            assert d["lost"] - d["gained"] == net[other]["correct"] - net[k]["correct"]
        arm["vs_best"] = min(c[k + "_e"]["delta"], c[k + "_c"]["delta"])
        arm["vs_best_matched"] = min(c[k + "_e"]["delta"], c[k + "_mask"]["delta"])
        arm["interaction"] = (
            net[k]["low"]
            - net[k + "_e"]["low"]
            - net[k + "_mask"]["low"]
            + net["x0"]["low"]
        )
        arms[k] = arm
    # Pure1x has a token-wise matched rejected-candidate control from the earlier single-E run.
    eligibility = Counter()
    for r in rows:
        q = r["decisions"]["p"]
        x, e = r["scores"]["x0"], r["scores"]["single"]
        if q["abx"] or q["abe_unit"] or not q["diverged_4tok"]:
            continue
        group = "pass" if q["decision"] == "B_e" else "reject"
        eligibility[group] += 1
        eligibility[group + "_gain"] += e[0] - x[0]
        eligibility[group + "_better"] += int(e[0] > x[0])
        eligibility[group + "_worse"] += int(e[0] < x[0])
        if group == "pass":
            eligibility["pass_mismatch"] += int(e[3] != r["scores"]["p"][3])
    lam = {}
    for k in ("p", "w", "md"):
        vals = [r["decisions"][k]["lam_nat"] for r in rows]
        lam[k] = {
            "mean": sum(vals) / len(vals),
            "over_half": sum(z >= 0.5 for z in vals),
        }
    return {
        "scores": net,
        "arms": arms,
        "checks": dict(diags),
        "p_eligibility": dict(eligibility),
        "lambda": lam,
        "e_unconditional": delta(rows, "p", "single", t),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("private", type=Path)
    args = p.parse_args()
    folder = args.private
    raw = read(folder / "private.json")
    d = {
        "audit": raw["meta"],
        "volume": raw["stats"],
        "scales": read(folder / "scales.json"),
        "overlap": read(folder / "overlap.json"),
        "results": {},
    }
    for t, name in tags.items():
        d["results"][name] = {m: describe(v[t], t) for m, v in raw["rows"].items()}
    print(json.dumps(d, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()
