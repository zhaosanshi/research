"""
cp_breakdown_tables.py — CP breakdown by category, field type, alpha, parse status.

Usage:
  python3 scripts/cp_breakdown_tables.py
"""

import json
import os
from datetime import datetime
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

CP_JUDGMENTS = os.path.join(V12, "data", "cp_field_judgments.jsonl")
OUT_JSON = os.path.join(V12, "results", "cp_breakdown_tables.json")


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def main():
    log("CP Breakdown Tables")

    rows = []
    with open(CP_JUDGMENTS) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    log(f"  Total field judgments: {len(rows)}")

    # By alpha
    by_alpha = defaultdict(lambda: {"total": 0, "preserved": 0})
    for r in rows:
        if not str(r.get("condition", "")).startswith("das_"):
            continue
        alpha = r.get("alpha", r.get("condition", "?"))
        by_alpha[str(alpha)]["total"] += 1
        if str(r["preserved"]).lower() == "true":
            by_alpha[str(alpha)]["preserved"] += 1

    log("\n  By alpha:")
    for a in sorted(by_alpha.keys()):
        d = by_alpha[a]
        cp = d["preserved"] / d["total"] if d["total"] else 0
        log(f"    {a}: {d['preserved']}/{d['total']} = {cp:.3f}")

    # By category (at alpha=1.0)
    by_cat = defaultdict(lambda: {"total": 0, "preserved": 0})
    for r in rows:
        if r.get("condition") != "das_1.00":
            continue
        by_cat[r["category"]]["total"] += 1
        if str(r["preserved"]).lower() == "true":
            by_cat[r["category"]]["preserved"] += 1

    log("\n  By category (alpha=1.0):")
    for c in sorted(by_cat.keys()):
        d = by_cat[c]
        cp = d["preserved"] / d["total"] if d["total"] else 0
        log(f"    {c}: {d['preserved']}/{d['total']} = {cp:.3f}")

    # By field type heuristic
    def classify_field(field_path, value):
        if any(x in field_path for x in ["path", "config", "timeout", "input", "output"]):
            return "config"
        try:
            float(value)
            return "number"
        except:
            pass
        if "[" in field_path:
            return "array_item"
        if "." in field_path:
            return "nested"
        return "string"

    by_ftype = defaultdict(lambda: {"total": 0, "preserved": 0})
    for r in rows:
        if r.get("condition") != "das_1.00":
            continue
        ft = classify_field(r["field"], r["value"])
        by_ftype[ft]["total"] += 1
        if str(r["preserved"]).lower() == "true":
            by_ftype[ft]["preserved"] += 1

    log("\n  By field type (alpha=1.0):")
    for ft in sorted(by_ftype.keys()):
        d = by_ftype[ft]
        cp = d["preserved"] / d["total"] if d["total"] else 0
        log(f"    {ft}: {d['preserved']}/{d['total']} = {cp:.3f}")

    result = {
        "by_alpha": {a: {**d, "cp": round(d["preserved"]/d["total"], 4) if d["total"] else 0} for a, d in by_alpha.items()},
        "by_category_alpha1": {c: {**d, "cp": round(d["preserved"]/d["total"], 4) if d["total"] else 0} for c, d in by_cat.items()},
        "by_field_type_alpha1": {ft: {**d, "cp": round(d["preserved"]/d["total"], 4) if d["total"] else 0} for ft, d in by_ftype.items()},
        "completed": ts(),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)
    log(f"\nSAVED: {OUT_JSON}")


if __name__ == "__main__":
    main()
