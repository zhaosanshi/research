"""Read-only R09 attribution from verified frozen choices and scores.

Run with the matching R09 code checkout. No generation, judging, or cache writes.
All numeric comparisons use the same rows and paired parent units.
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

os.environ["SEL_NO_PAY"] = "1"
sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "Iteration_03/code/scripts"))
import r09_tables as tables

A5, A3 = "arm5_cl_das", "arm3_x8"
FIVE_OFF, THREE_MATCHED = "five_no_extra", "three_same_k_no_extra"


def decompose(rows, expected_units, draws=10000):
    if not rows or draws <= 0:
        raise ValueError("need nonempty rows and positive draws")
    cells = collections.defaultdict(list)
    audited = []
    applied = collections.Counter()
    for raw in rows:
        # Own the dictionaries that get extended. Reuse immutable score objects.
        r = dict(raw)
        for field in ("arm_choice", "mid_score", "suspect", "margins"):
            r[field] = dict(raw[field])
        r["sym_epistemic_abstain"] = {}
        r["suspect"][FIVE_OFF] = r["suspect"][A5]
        r["margins"][FIVE_OFF] = r["margins"][A5]
        plain = r["arm_choice"]["old"] if r["suspect"][A5] else "x"
        r["arm_choice"][FIVE_OFF] = plain
        r["mid_score"][FIVE_OFF] = r["mid_score"]["old" if r["suspect"][A5] else "x"]
        for arm in (A3, A5, FIVE_OFF, "sym_epist_arm3_x8"):
            obj = r["scores"][r["arm_choice"][arm]]
            if not obj["answered"] and (obj["score_low"], obj["score_high"]) != (0, 0):
                raise ValueError("nonzero score on abstention")
        if r["arm_choice"][A5] != plain:
            if not (r["x_answered"] and not r["e_answered"] and plain == "x"
                    and r["arm_choice"][A5] == "E"):
                raise ValueError("extra abstention is not a pure x to E abstention")
            x = r["scores"]["x"]
            key = {(-1, -1): "wrong", (1, 1): "right", (0, 0): "neutral",
                   (-1, 1): "unresolved"}[(x["score_low"], x["score_high"])]
            applied[key] += 1
        cells[r["model"], r["bank"]].append(r)
        audited.append(r)
    for group in cells.values():
        tables.assign_matched_k_for_cell(group, FIVE_OFF, A3, THREE_MATCHED)
    def comp(a, b):
        return tables.compare_two_arms(audited, a, b, expected_units=expected_units)
    out = {
        "full_5_minus_3": comp(A5, A3),
        "window_both_off": comp(FIVE_OFF, A3),
        "extra_on_5": comp(A5, FIVE_OFF),
        "extra_on_3": comp("sym_epist_arm3_x8", A3),
        "window_both_on": comp(A5, "sym_epist_arm3_x8"),
        "extra_on_5_original_answer": dict(applied),
        "ranking_both_off_conditional": comp(FIVE_OFF, THREE_MATCHED),
        "ranking_both_off_redraw_k": tables.unconditional_resampled_matched_k(
            audited, FIVE_OFF, A3, B=draws
        ),
    }
    total = out["full_5_minus_3"]["delta"]
    if not (total == out["window_both_off"]["delta"] + out["extra_on_5"]["delta"]
            == out["window_both_on"]["delta"] + out["extra_on_3"]["delta"]):
        raise ArithmeticError("paired decomposition does not close")
    if out["extra_on_5"]["delta"] != applied["wrong"] - applied["right"]:
        raise ArithmeticError("abstention accounting does not close")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", type=Path, required=True, help="existing model suite root")
    p.add_argument("--models", nargs="+", choices=tables.Runtime.MODELS, required=True)
    p.add_argument("--draws", type=int, default=10000)
    args = p.parse_args()
    lock = tables.Runtime.verify_code_lock(PROJECT, require_lock=True, require_server_files=True)
    root = args.output_root.resolve()
    for model in args.models:
        tables.Runtime.validate_r09_output_root(PROJECT, root, model=model)
    rows, full_tq, *_ = tables.load_r09_suite_rows(
        PROJECT, root, args.models, expected_bundle_sha=lock["bundle_sha256"]
    )
    groups = {
        "english": ([r for r in rows if r["bank"] in tables.PRIMARY_EN_BANKS], 1500),
        "english_with_523": ([r for r in rows if r["bank"] in ("triv500", "fq1000")] + full_tq, 1523),
        "falseqa": ([r for r in rows if r["bank"] == "fq1000"], 500),
        "fr_de": ([r for r in rows if r["bank"] in tables.XLING_BANKS], 150),
    }
    out = {"models": args.models, "bundle_sha256": lock["bundle_sha256"]}
    for key, (group, n) in groups.items():
        out[key] = decompose(group, n, args.draws)
    print(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
