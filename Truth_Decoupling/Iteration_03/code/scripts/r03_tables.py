"""Export numerical R03 stage summaries as CSV."""
import argparse
import csv
from pathlib import Path

from phase0_run import read


def table(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def flattened(data, prefix=""):
    for key, value in data.items():
        label = prefix + key
        if isinstance(value, dict):
            yield from flattened(value, label + ".")
        elif value is None or isinstance(value, (str, int, float, bool)):
            yield label, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    root = parser.parse_args().results_root.resolve()
    if root.name != "r03_cobrareps" or root.parent.name != "results":
        raise ValueError("Provide the R03 result tree")
    gates = []
    readers = []
    writers = []
    judging = []
    routes = []
    for model in ("qwen3.5-9b", "llama3.1-8b"):
        src = root / model / "summaries"
        if (src / "gate0.json").is_file():
            summary = read(src / "gate0.json")
            for arm, metrics in summary["barriers"].items():
                readers.append({"model": model, "barrier": arm,
                                **dict(flattened(metrics)),
                                **dict(flattened({"honest_oof": summary["honest_oof"][arm]})),
                                "selected_sub": summary["selected_sub"] == arm})
        if (src / "gate1.json").is_file():
            summary = read(src / "gate1.json")
            for arm, metrics in summary["metrics"].items():
                gates.append({"model": model, "arm": arm,
                              "gate2_selected": arm in summary["selection"]["gate2"],
                              **dict(flattened(metrics))})
        for path in sorted(src.glob("W*.json")):
            writer = read(path)
            writers.append({"model": model, "arm": path.stem, **dict(flattened(writer))})
    for model in ("qwen3.5-9b", "llama3.1-8b", "track0_qwen_r02_fqa"):
        for path in sorted((root / model / "summaries").glob("*_gate2.json")):
            d = read(path)
            if d.get("protocol") != "iteration03.r03.judge.v1":
                continue
            for result in d["results"].values():
                for subset, grouped in result["tables"].items():
                    context = {"track": d["track"], "model": d["model"], "batch": path.stem,
                               "split": result["split"], "rung": result["rung"], "subset": subset,
                               "n": grouped["n"], "judging_complete": d["judging_complete"]}
                    for arm, v in grouped["arms"].items():
                        if v["net_low"] != v["R"] - v["W"] - v["U"] or v["net_high"] != v["R"] - v["W"] + v["U"]:
                            raise ValueError("Net score and accounting disagree")
                    delta = result.get("paired_deltas", {}).get(subset, {})
                    for row, values in grouped["rows"].items():
                        routes.append(dict(context, row=row, **dict(flattened(values))))
                    judging.append(dict(context, **dict(flattened({"solo_E": grouped["arms"]["E"],
                                                                 "two_stage": grouped["arms"]["method"], "paired": delta}))))
    table(root / "tables/gate0_r03.csv", readers)
    table(root / "tables/gate1_r03.csv", gates)
    table(root / "tables/gate2_r03.csv", judging)
    table(root / "tables/gate2_r03_rows.csv", routes)
    table(root / "tables/write_r03.csv", writers)


if __name__ == "__main__":
    main()
