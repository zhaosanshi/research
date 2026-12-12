"""Reduce the aggregate archive result to the public numeric tables. No raw data."""

import json
import csv
import sys
from pathlib import Path

import analysis as a


def public(total):
    # Retain all detailed comparisons by task and a common subset for compact breakdowns.
    fields = (
        "joint_e-old",
        "joint-old",
        "select-old",
        "joint_e-x",
        "joint_e-E",
        "joint_e-B",
        "joint_e-H",
        "joint_e-joint_question",
        "joint_e-e_matched",
        "joint_e-joint_x",
        "joint-joint_e",
        "joint-B",
        "joint-joint_question",
        "select-question",
        "select-matched",
    )

    def small(v):
        return dict(
            n=v["n"],
            counts=v["counts"],
            methods=v["methods"],
            deltas={k: v["deltas"][k] for k in fields},
        )

    return dict(
        train=total["train"],
        mixture=total["mixture"],
        totals=total["totals"],
        pairs=total["pairs"],
        pairs_by_model=total["pairs_by_model"],
        without_q27={k: small(v) for k, v in total["without_q27"].items()},
        models={
            m: {s: small(g) for s, g in v.items()} for m, v in total["models"].items()
        },
        per_bank={k: small(v) for k, v in total["per_bank"].items()},
    )


def cells(total):
    for m in a.MODELS:
        for s in a.BANKS:
            g = total["cells"][m][s]
            out = dict(model=m, bank=s, n=g["n"])
            for key in (
                "x",
                "E",
                "old",
                "B",
                "H",
                "joint_question",
                "joint_e",
                "joint",
                "select",
            ):
                for name in (
                    "net",
                    "answered",
                    "correct",
                    "wrong",
                    "answered_zero",
                    "unresolved",
                ):
                    out[key + "_" + name] = g["methods"][key][name]
            for key in (
                "joint_e-old",
                "joint_e-x",
                "joint_e-joint_question",
                "joint_e-e_matched",
                "joint_e-B",
                "joint_e-H",
                "joint-old",
                "joint-joint_e",
                "select-old",
            ):
                c = g["deltas"][key]
                out[key] = c["delta"]
                out[key + "_l"], out[key + "_u"] = c["ci95"]
            yield out


def main():
    aggregate = json.load(sys.stdin)
    rows = list(cells(aggregate))
    if len(rows) != 35 or sum(r["n"] for r in rows) != 12990:
        raise ValueError("incomplete")
    with Path("cells.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with Path("totals.json").open("w") as f:
        # One row per aggregate. No answer, question ID or hidden feature is published.
        data = public(aggregate)
        blocks = []
        for k, t in data.items():
            lines = [
                json.dumps(q)
                + ": "
                + json.dumps(v, allow_nan=False, separators=(",", ":"))
                for q, v in t.items()
            ]
            blocks.append(json.dumps(k) + ": {\n" + ",\n".join(lines) + "\n}")
        f.write("{\n" + ",\n".join(blocks) + "\n}\n")


if __name__ == "__main__":
    main()
