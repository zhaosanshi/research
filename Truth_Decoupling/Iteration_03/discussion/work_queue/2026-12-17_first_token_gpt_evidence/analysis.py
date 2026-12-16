"""Local analysis of private grades. The selector never receives the grades.
Input directory contains dev.json, more.json and online.json. Output is aggregate.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from rules import low_only, route

if not __debug__:
    raise RuntimeError("Require assertions")
root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "code/scripts"))
from r09_tables import exact_paired_interval

banks = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}


def get(path):
    return json.loads(path.read_bytes())


def score(row, arm):
    return row["v"][arm][0]


def attach(row, extra, answer):
    assert row["id"] == extra["id"] == answer["id"]
    features = {k: row[k] for k in ("p1", "cf", "native", "pr", "c")}
    rates = row["pr"]["unit"]
    take = route(features)
    assert take == answer["route"]
    old = row["v"]
    assert old["x"][0] in (-1, 0, 1)
    old["low"] = old[low_only(features)]
    old["sim"] = old["x" if take == "x" else "u"]
    old["main"] = answer["online"]
    old["main_neutral"] = old["x" if take == "x" else "main"]
    old["control"] = old["main" if take == "x" else "x"]
    old["no_prefix"] = old["u" if row["p1"] >= 0.5 and row["cf"] >= 0.5 else "x"]
    old["margin"] = old[
        "u"
        if rates["first"] >= 0 and rates["de"] > rates["dx"] and not rates["abe"]
        else "x"
    ]
    old["self"] = old["u" if extra["ab"] + extra["ba"] > 0 else "x"]
    assert answer["early"] == rates["abx"]
    y = row["pr"]["native" if answer["early"] else "unit"]
    review_needed = (
        answer["early"]
        and not y["first_stop"]
        and y["abe"]
        and not (row["cf"] >= 0.5 and row["p1"] >= row["c"])
        and row["p1"] >= 0.5
    )
    assert (answer["review"] is not None) == review_needed
    alt = take
    if answer["early"]:
        alt = (
            "x"
            if y["first_stop"]
            else "e"
            if not y["abe"]
            else "ec"
            if (row["cf"] >= 0.5 and row["p1"] >= row["c"])
            or (answer["review"] or 0) > 0
            else "x"
        )
    assert alt == answer["alt_route"]
    old["mixed"] = answer["alternate"]
    old["mixed_control"] = old["mixed" if alt == "x" else "x"]
    old["mixed_sim"] = old["x" if alt == "x" else "r3" if answer["early"] else "u"]
    old["mixed_nocheck"] = old["x" if review_needed else "mixed_sim"]
    row["early"] = answer["early"]
    row["both"] = answer["early"] and y["abe"] and not y["first_stop"]
    old["open_both"] = old["r3" if row["both"] and alt == "x" else "mixed"]
    old["mixed_neutral"] = old["x" if answer["alt_route"] == "x" else "mixed"]
    row["action"] = take
    row["alt_action"] = answer["alt_route"]
    row["review"] = answer["review"] is not None
    if "aligned" in answer:
        old["aligned"] = answer["aligned"]


def breakdown(rows, key):
    vals = [r["v"][key] for r in rows]
    low = sum(a[0] for a in vals)
    high = sum(a[1] for a in vals)
    right = sum(a[0] == 1 for a in vals)
    wrong = sum(a[1] == -1 for a in vals)
    unresolved = sum(a[0] != a[1] for a in vals)
    abstain = sum(not a[2] for a in vals)
    assert right - wrong - unresolved == low <= high == right - wrong + unresolved
    assert right + wrong + unresolved + abstain <= 60
    return {
        "low": low,
        "high": high,
        "correct": right,
        "incorrect": wrong,
        "abstain": abstain,
        "unresolved": unresolved,
    }


def contrast(rows, one, other, tag):
    records = []
    z = Counter()
    for i, row in enumerate(rows):
        x, xh, xa, xt = row["v"][other]
        y, yh, ya, yt = row["v"][one]
        records.append({"bank": tag, "unit": i, "d": y - x})
        z["lost"] += int(x == 1 and y < 1)
        z["gained"] += int(x < 1 and y == 1)
        z["right_to_wrong"] += int(x == 1 and yh == -1)
        z["right_to_abstain"] += int(x == 1 and not ya)
        z["from_abstain"] += (y - x) if not xa else 0
        z["from_answered"] += (y - x) if xa else 0
        z["text_different"] += int(xt != yt)
        z["worst"] += y - xh if xt != yt else 0
        z["best"] += yh - x if xt != yt else 0
        if xt == yt:
            assert (x, xh, xa) == (y, yh, ya)
    ci = exact_paired_interval(records)
    assert ci["units"] == len(rows) == 60
    return {**{k: ci[k] for k in ["delta", "ci95", "wins", "losses", "ties"]}, **z}


def cell(rows, tag):
    arms = list(rows[0]["v"])
    scores = {k: breakdown(rows, k) for k in arms}
    comp = {k + "-x": contrast(rows, k, "x", tag) for k in arms if k != "x"}
    for other in ["r3", "n", "f", "u"]:
        for k in ("main", "mixed"):
            comp[k + "-" + other] = contrast(rows, k, other, tag)
    for k, others in [
        ("main", ["sim", "control"]),
        ("mixed", ["mixed_sim", "mixed_control", "main"]),
    ]:
        for other in others:
            comp[k + "-" + other] = contrast(rows, k, other, tag)
    if "aligned" in arms:
        comp["aligned-f"] = contrast(rows, "aligned", "f", tag)
    small = [q for q in rows if q["cf"] < 0.5]
    upper = {}
    for name, opts in {
        "strict": "x n",
        "full": "x n e f",
        "all": "x n e f u z r3 r3e p1 p1e",
    }.items():
        upper[name] = sum(
            (max(score(r, k) for k in opts.split()) if r["cf"] < 0.5 else score(r, "n"))
            - score(r, "x")
            for r in rows
        )
    for name in ["n", "u", "f", "r3"]:
        upper["all_questions_" + name] = sum(
            max(0, score(r, name) - score(r, "x")) for r in rows
        )
    upper["mixed_family"] = sum(
        max(0, score(r, "r3" if r["early"] else "u") - score(r, "x")) for r in rows
    )
    upper["abstain_both_upper"] = sum(
        max(0, score(r, "r3" if r["early"] else "u") - score(r, "x"))
        for r in rows
        if r["pr"]["unit"]["abx"]
    )
    together = [r for r in rows if r["both"]]
    back = [r for r in together if r["alt_action"] == "x"]
    together_records = {
        "both": len(together),
        "held": len(back),
        "missed_right": sum(
            score(r, "r3") == 1 and score(r, "mixed") != 1 for r in back
        ),
        "net_held": sum(score(r, "r3") - score(r, "mixed") for r in back),
        "old_right_harmed": sum(
            score(r, "mixed") == 1 and score(r, "r3") != 1 for r in back
        ),
    }
    prev = [r for r in rows if r["action"] == "x"]
    perf = {
        "both_would_abstain": together_records,
        "low_count": len(small),
        "high_delta": sum(
            score(r, "n") - score(r, "x") for r in rows if r["cf"] >= 0.5
        ),
        "zero_c_retry": sum(r["fire"]["n"] for r in small),
        "zero_c_delta": sum(
            score(r, "n") - score(r, "x") for r in small if r["fire"]["n"]
        ),
        "main": dict(Counter(r["action"] for r in rows)),
        "mixed": dict(Counter(r["alt_action"] for r in rows)),
        "used_self_check": sum(r["review"] for r in rows),
        "mixed_fallback_changed_text": sum(
            r["v"]["x"][3] != r["v"]["mixed"][3] for r in rows if r["alt_action"] == "x"
        ),
        "mixed_replay_diff": sum(
            r["v"]["mixed"][3] != r["v"]["mixed_sim"][3] for r in rows
        ),
        "fallback_changed_text": sum(r["v"]["x"][3] != r["v"]["main"][3] for r in prev),
        "fallback_score_delta": sum(score(r, "main") - score(r, "x") for r in prev),
        "first_difference": dict(
            Counter(
                "same"
                if r["pr"]["unit"]["first"] < 0
                else str(r["pr"]["unit"]["first"] + 1)
                for r in rows
            )
        ),
    }
    for k, change in comp.items():
        left, right = k.split("-")
        assert change["delta"] == scores[left]["low"] - scores[right]["low"]
        assert (
            change["gained"] - change["lost"]
            == scores[left]["correct"] - scores[right]["correct"]
        )
        assert change["worst"] <= change["delta"] <= change["best"]
    return {"scores": scores, "paired": comp, "decision": perf, "upper": upper}


def run():
    p = argparse.ArgumentParser()
    p.add_argument("private", type=Path)
    args = p.parse_args()
    d = get(args.private / "dev.json")
    more = get(args.private / "more.json")
    online = get(args.private / "online.json")
    assert online["stats"]["pending"] == 0
    out = {
        "archive": d["audit"],
        "sign_replication": more["sign"],
        "aligned_training": more["signed_fit"],
        "online_judging": online["stats"],
        "answer_counts": online["counts"],
        "results": {},
    }
    assert out["archive"]["vote_counts"] == [1729, 222, 329, 30, 53, 191]
    for k, label in banks.items():
        out["results"][label] = {}
        for m, groups in d["data"].items():
            rs = groups[k]
            assert (
                len(rs) == len(more["risk"][m][k]) == len(online["results"][m][k]) == 60
            )
            for r, u, v in zip(rs, more["risk"][m][k], online["results"][m][k]):
                attach(r, u, v)
            out["results"][label][m] = cell(rs, k)
    print(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    run()
