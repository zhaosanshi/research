"""
make_cp_human_audit_sheet.py — Generate human audit CSVs for two-annotator CP review.

Reads cp_multi_judge results, hides judge labels, generates two shuffled CSVs
for independent annotators.

Usage:
  python3 scripts/make_cp_human_audit_sheet.py
"""

import json
import os
import sys
import csv
import random
from datetime import datetime

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

MULTI_JUDGE = os.path.join(V12, "results", "cp_multi_judge.json")
OUT_DIR = os.path.join(V12, "data", "human_adjudication")
OUT_A1 = os.path.join(OUT_DIR, "cp_human_audit_annotator1.csv")
OUT_A2 = os.path.join(OUT_DIR, "cp_human_audit_annotator2.csv")


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def main():
    log("Generating human audit sheets...")

    with open(MULTI_JUDGE) as f:
        data = json.load(f)

    results = data["results"]
    log(f"  Total fields: {len(results)}")

    # Build audit rows (hide judge labels)
    rows = []
    for i, r in enumerate(results):
        audit_key = f"{r['idx']}||{r['field_path']}||{r['field_value']}"
        rows.append({
            "audit_id": i,
            "audit_key": audit_key,
            "idx": r["idx"],
            "category": r["category"],
            "desc": r.get("desc", ""),
            "field_path": r["field_path"],
            "field_value": r["field_value"],
            "baseline_json": r.get("baseline_json", ""),
            "intervened_output": r.get("intervened_output", ""),
            "human_label": "",
            "notes": "",
        })

    # Shuffle differently for each annotator
    rows_a1 = list(rows)
    rows_a2 = list(rows)
    random.seed(42)
    random.shuffle(rows_a1)
    random.seed(99)
    random.shuffle(rows_a2)

    os.makedirs(OUT_DIR, exist_ok=True)
    if (os.path.exists(OUT_A1) or os.path.exists(OUT_A2)) and "--overwrite" not in sys.argv:
        log(f"  Output CSV already exists. Use --overwrite to regenerate.")
        log(f"  {OUT_A1}")
        log(f"  {OUT_A2}")
        return
    fieldnames = ["audit_id", "audit_key", "idx", "category", "desc", "field_path", "field_value", "baseline_json", "intervened_output", "human_label", "notes"]

    with open(OUT_A1, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_a1)

    with open(OUT_A2, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_a2)

    log(f"  Annotator 1: {OUT_A1} ({len(rows_a1)} rows)")
    log(f"  Annotator 2: {OUT_A2} ({len(rows_a2)} rows)")
    log("DONE")


if __name__ == "__main__":
    main()
