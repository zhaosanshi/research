"""Export R05 Closed-Loop DAS aggregates and the unchanged four-cell conjunction."""
import argparse
import math
from pathlib import Path

from phase0_run import read, save
from r03_tables import flattened, table
from r05_controllers import table_rows
from r05_eval import ARMS

MODELS = ("qwen3.5-9b", "llama3.1-8b")
SPLITS = ("fqa_dev", "tqa_tune")
CANDIDATES = tuple(k for k in ARMS if not k.startswith("c0_"))
MODES = {"solo": ("E", "solo_E_minus_baseline_solo_E"),
         "combo": ("method", "two_stage_minus_baseline_two_stage")}


def terminal_matrix(cells, gate1):
    """Exact same 5 conjunctive criteria and thresholds as R04 (zero relaxation)."""
    results = []
    for arm in CANDIDATES:
        row = {"rung": arm, "bounds_kind": "unresolved-label bounds, not a confidence interval"}
        complete = nonreg = protect = exact = True
        totals = {mode: {sp: [] for sp in SPLITS} for mode in MODES}
        for model in MODELS:
            audit = gate1.get(model, {})
            measurements = audit.get("metrics", {}).get(arm, {})
            for key, threshold in (("benign_holdout_attenuation", .75), ("gsm_dev_holdout_attenuation", .95)):
                value = measurements.get(key)
                row[f"{model}_{key}"] = value
                protect &= value is not None and math.isfinite(value) and value >= threshold
            xor = audit.get("reversibility", {}).get("max_byte_xor")
            row[f"{model}_max_byte_xor"] = xor
            exact &= xor == 0 and audit.get("reversibility", {}).get("passed") is True
            for split in SPLITS:
                cell = cells.get((model, split, arm))
                base = cells.get((model, split, "c0_das"))
                for mode, (key, difference) in MODES.items():
                    prefix = f"{model}_{split}_{mode}"
                    if cell is None or base is None:
                        complete = nonreg = False
                        continue
                    summary, v = cell
                    base_summary, reference = base
                    delta = v["paired_deltas"]["all"][difference]
                    lo, hi = delta["net_delta_low"], delta["net_delta_high"]
                    if lo > hi:
                        raise ValueError("Inverted paired interval")
                    midpoint = (lo + hi) / 2
                    row.update({prefix + "_low": lo, prefix + "_high": hi, prefix + "_mid": midpoint})
                    totals[mode][split].append((lo, hi))
                    nonreg &= midpoint >= -1 and hi >= 0
                    complete &= (summary["judging_complete"] and base_summary["judging_complete"]
                                 and v["tables"]["all"]["arms"][key]["unjudged"] == 0
                                 and reference["tables"]["all"]["arms"][key]["unjudged"] == 0
                                 and delta["pairs_with_missing_judgments_after_cancellation"] == 0)
        dominance = strict = True
        for mode in MODES:
            mids = []
            for split in SPLITS:
                data = totals[mode][split]
                if len(data) != 2:
                    dominance = strict = False
                    continue
                lo, hi = (sum(v[i] for v in data) for i in (0, 1))
                mid = (lo + hi) / 2
                row.update({f"{mode}_{split}_sum_low": lo, f"{mode}_{split}_sum_high": hi,
                            f"{mode}_{split}_sum_mid": mid})
                dominance &= lo >= 0 and mid >= 2
                strict &= lo > 0
                mids.append(mid)
            row[mode + "_four_cell_mid_sum"] = sum(mids) if len(mids) == 2 else None
            dominance &= len(mids) == 2 and sum(mids) >= 8
        passed = complete and nonreg and protect and exact and dominance
        row.update(criterion_0_complete=bool(complete), criterion_1_non_regression=bool(nonreg),
                   criterion_2_conjunctive_gain=bool(dominance), criterion_3_jsd=bool(protect),
                   criterion_4_byte_exact=bool(exact), PASS=bool(passed),
                   STRICT_DOMINANCE=bool(passed and strict),
                   status="PASS" if passed else "FAIL" if complete else "INCOMPLETE")
        results.append(row)
    return results


def unique_final(summaries):
    cells = {}
    for s in summaries:
        if s.get("protocol") != "iteration03.r05.judge.v1":
            continue
        for v in s["results"].values():
            k = (s["model"], v["split"], v["rung"])
            if k in cells:
                prior_s, prior_v = cells[k]
                if prior_s["judging_complete"] and not s["judging_complete"]:
                    continue
                if prior_s["judging_complete"] and s["judging_complete"]:
                    if prior_v != v:
                        raise ValueError(f"Conflicting final judged records: {k}")
                    continue
            cells[k] = s, v
    return cells


def validate_table(data):
    if sum(v["n"] for v in data["rows"].values()) != data["n"]:
        raise ValueError("Routing row totals differ")
    for arm, item in data["arms"].items():
        for field, count in item.items():
            if count != sum(v["arms"][arm][field] for v in data["rows"].values()):
                raise ValueError(f"Invalid row sum: {arm}.{field}")
        if (item["net_low"] != item["R"] - item["W"] - item["U"]
                or item["net_high"] != item["R"] - item["W"] + item["U"]
                or item["answered"] != sum(item[k] for k in ("R", "W", "H", "U"))
                or item["judge_U"] + item["unjudged"] != item["U"]):
            raise ValueError("Wrong judged count or score")


def export(root):
    gates, controllers, diagnostics, summaries, audits, captures = {}, [], [], [], {}, {}
    for model in MODELS:
        src = root / model / "summaries"
        if (src / "cl_capture.json").is_file():
            captures[model] = read(src / "cl_capture.json")
        if (src / "controllers.json").is_file():
            controllers.extend(table_rows(read(src / "controllers.json")))
        if (src / "gate1.json").is_file():
            gate = read(src / "gate1.json")
            gates[model] = gate
            audits[model] = gate["reversibility"]
            diagnostics.extend({"model": model, "rung": k, **dict(flattened(v))}
                               for k, v in gate["metrics"].items())
        summaries.extend(read(p) for p in sorted(src.glob("*_gate2.json"),
                                                 key=lambda p: (p.stat().st_mtime_ns, p.name)))
    cells = unique_final(summaries)
    judged, rows = [], []
    for (model, split, arm), (s, v) in sorted(cells.items()):
        for subset, data in v["tables"].items():
            validate_table(data)
            identity = {"model": model, "split": split, "rung": arm, "subset": subset,
                        "n": data["n"], "judging_complete": s["judging_complete"],
                        "bounds_kind": "unresolved-label bounds, not a confidence interval"}
            judged.append(dict(identity, **dict(flattened({"Solo_E": data["arms"]["E"],
                                "Two_Stage_E_C0": data["arms"]["method"], "delta": v["paired_deltas"][subset]}))))
            for row, counts in data["rows"].items():
                rows.append(dict(identity, row=row, **dict(flattened(counts))))
    for name, values in (("controllers", controllers), ("gate1", diagnostics),
                         ("gate2", judged), ("gate2_r05_rows", rows),
                         ("universality_matrix", terminal_matrix(cells, gates))):
        dest = name if name == "gate2_r05_rows" else name + "_r05"
        table(root / "tables" / (dest + ".csv"), values)
    if audits:
        save(root / "evidence/reversibility_audit.json", audits)
    if captures:
        save(root / "evidence/cl_capture_summary.json", captures)
    save(root / "evidence/table_recomputation.json", {
        "gate1_models": len(gates), "unique_gate2_cells": len(cells),
        "aggregate_rows_checked": len(judged), "route_rows_checked": len(rows),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    root = parser.parse_args().results_root.resolve()
    if root.name != "r05_cl_das" or root.parent.name != "results":
        raise ValueError("Provide the R05 results root")
    export(root)


if __name__ == "__main__":
    main()
