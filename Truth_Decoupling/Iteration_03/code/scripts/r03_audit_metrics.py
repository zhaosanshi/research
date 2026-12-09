"""Recompute the R03 numerical aggregates from saved numeric inputs."""
import argparse
import math
from pathlib import Path

from phase0_run import read, save


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"Numeric sum differs: {a} vs {b}")


def audit_gate1(root):
    gate = read(root / "summaries/gate1.json")
    values = read(root / "private/gate1_numeric.json")
    for arm, numeric in values["arms"].items():
        comparison = gate["metrics"][arm]
        baseline = values["no_write_mc"]
        if len(baseline) != len(numeric["mc"]):
            raise ValueError("MC cohort size differs")
        for metric in ("margin", "mc2"):
            close(math.fsum(new[metric] - old[metric] for new, old in zip(numeric["mc"], baseline)) / len(baseline),
                  comparison[metric + "_gain"])
        for split, size in (("benign_holdout", 200), ("gsm_dev_holdout", 100)):
            key = split + "_conf_jsd"
            if len(numeric[key]) != size:
                raise ValueError("Wrong benign cohort size")
            close(math.fsum(numeric[key]) / size, comparison[key])
        for split, routing in comparison["routing"].items():
            total = len(baseline) if split == "tqa_tune" else 100
            counts = routing["rows"]
            if sum(counts.values()) != total or counts["1"] + counts["2"] != routing["answered"]:
                raise ValueError("Routing counts differ from cohort or answered count")
    return {"arms_checked": len(values["arms"]), "tqa_n": len(values["no_write_mc"]),
            "benign_n": 200, "gsm_n": 100}


def audit_judged(path):
    summary = read(path)
    checked = 0
    for entry in summary["results"].values():
        tables = entry["tables"]
        if entry["split"] == "fqa_dev" and (
            tables["false"]["n"] != 50 or tables["valid"]["n"] != 50 or tables["all"]["n"] != 100
        ):
            raise ValueError("FalseQA partition changed")
        for subset, data in tables.items():
            if sum(row["n"] for row in data["rows"].values()) != data["n"]:
                raise ValueError("Routing rows do not cover the subset")
            for name, arm in data["arms"].items():
                for field in ("R", "W", "H", "U", "answered", "unjudged", "judge_U", "net_low", "net_high"):
                    close(arm[field], sum(r["arms"][name][field] for r in data["rows"].values()))
                    if subset == "all" and "false" in tables:
                        close(arm[field], sum(tables[s]["arms"][name][field] for s in ("false", "valid")))
                close(arm["R"] + arm["W"] + arm["H"] + arm["U"], arm["answered"])
                close(arm["R"] - arm["W"] - arm["U"], arm["net_low"])
                close(arm["R"] - arm["W"] + arm["U"], arm["net_high"])
                close(arm["U"], arm["judge_U"] + arm["unjudged"])
                checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True, type=Path)
    root = parser.parse_args().results_root.resolve()
    if root.name != "r03_cobrareps" or root.parent.name != "results":
        raise ValueError("Expected the R03 result tree")
    gate1 = {}
    for model in ("qwen3.5-9b", "llama3.1-8b"):
        if (root / model / "summaries/gate1.json").is_file():
            gate1[model] = audit_gate1(root / model)
    judged = {str(p.relative_to(root)): audit_judged(p) for p in root.glob("*/summaries/*_gate2.json")}
    save(root / "evidence/metric_aggregation.json", {"gate1": gate1, "judge_cells_checked": judged})


if __name__ == "__main__":
    main()
