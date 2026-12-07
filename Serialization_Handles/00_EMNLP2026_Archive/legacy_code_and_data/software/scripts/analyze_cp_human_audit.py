"""
analyze_cp_human_audit.py — Analyze double-annotator CP audit results.

Reads two annotator CSVs, computes agreement, kappa, and corrected CP.

Usage:
  python3 scripts/analyze_cp_human_audit.py
"""

import json
import os
import csv
from datetime import datetime

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

A1_PATH = os.path.join(V12, "data", "human_adjudication", "targeted_audit_annotator1.csv")
A2_PATH = os.path.join(V12, "data", "human_adjudication", "targeted_audit_annotator2.csv")
MULTI_JUDGE = os.path.join(V12, "results", "cp_multi_judge.json")
OUT_PATH = os.path.join(V12, "results", "cp_human_audit_summary.json")


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def cohens_kappa(labels1, labels2):
    n = len(labels1)
    if n == 0:
        return None
    agree = sum(1 for a, b in zip(labels1, labels2) if a == b)
    p_o = agree / n
    cats = set(labels1) | set(labels2)
    p_e = sum((labels1.count(c) / n) * (labels2.count(c) / n) for c in cats)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def main():
    log("Analyzing CP human audit...")

    # Read annotator CSVs
    def normalize_label(raw):
        raw = (raw or "").strip().lower()
        if raw == "":
            return ""
        if raw in ("true", "preserved", "yes", "1"):
            return "preserved"
        if raw in ("false", "lost", "no", "0"):
            return "lost"
        if raw in ("ambiguous", "unclear", "maybe"):
            return "ambiguous"
        raise SystemExit(f"Invalid human_label value: {raw!r}")

    def read_csv(path):
        by_id = {}
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                aid = int(row["audit_id"])
                label = normalize_label(row.get("human_label", ""))
                by_id[aid] = {
                    "label": label,
                    "audit_key": row.get("audit_key", ""),
                    "idx": row.get("idx", ""),
                    "field_path": row.get("field_path", ""),
                    "field_value": row.get("field_value", ""),
                }
        return by_id

    a1 = read_csv(A1_PATH)
    a2 = read_csv(A2_PATH)
    log(f"  Annotator 1: {len(a1)} rows")
    log(f"  Annotator 2: {len(a2)} rows")

    common = set(a1.keys()) & set(a2.keys())
    labeled = []
    for aid in common:
        r1, r2 = a1[aid], a2[aid]
        if r1["audit_key"] != r2["audit_key"]:
            raise SystemExit(f"Audit key mismatch for audit_id={aid}: {r1['audit_key']} vs {r2['audit_key']}")
        if r1["label"] and r2["label"]:
            labeled.append((aid, r1["audit_key"], r1["label"], r2["label"]))
    log(f"  Both labeled: {len(labeled)}")

    if not labeled:
        log("  No overlapping labels found. Annotators may not have filled in the CSVs yet.")
        return

    # Human-human agreement
    h1 = [l[2] for l in labeled]
    h2 = [l[3] for l in labeled]
    agree = sum(1 for a, b in zip(h1, h2) if a == b)
    hh_agreement = agree / len(labeled)
    hh_kappa = cohens_kappa(h1, h2)

    log(f"  Human-human agreement: {agree}/{len(labeled)} ({hh_agreement:.1%})")
    log(f"  Human-human kappa: {hh_kappa:.3f}" if hh_kappa is not None else "  Kappa: N/A")

    # Load multi-judge results for comparison
    mj_by_id = {}
    if os.path.exists(MULTI_JUDGE):
        with open(MULTI_JUDGE) as f:
            mj = json.load(f)
        for r in mj["results"]:
            key = f"{r['idx']}||{r['field_path']}||{r['field_value']}"
            mj_by_id[key] = {"ds": r.get("deepseek_label"), "sj": r.get("second_judge_label")}

    # Majority vote
    majority = []
    for aid, audit_key, l1, l2 in labeled:
        if l1 == l2:
            majority.append((aid, audit_key, l1))
        else:
            majority.append((aid, audit_key, "disagree"))

    n_preserved = sum(1 for _, _, v in majority if v == "preserved")
    n_lost = sum(1 for _, _, v in majority if v == "lost")
    n_ambiguous = sum(1 for _, _, v in majority if v == "ambiguous")
    n_disagree = sum(1 for _, _, v in majority if v == "disagree")

    log(f"  Majority preserved: {n_preserved}")
    log(f"  Majority lost: {n_lost}")
    log(f"  Majority ambiguous: {n_ambiguous}")
    log(f"  Disagreements: {n_disagree}")

    # Compare with DeepSeek and second judge
    ds_vs_human = {"agree": 0, "total": 0}
    sj_vs_human = {"agree": 0, "total": 0}
    for aid, audit_key, l1, l2 in labeled:
        human_maj = l1 if l1 == l2 else None
        if human_maj is None or human_maj == "ambiguous":
            continue
        human_bool = human_maj == "preserved"
        if audit_key in mj_by_id:
            mj_r = mj_by_id[audit_key]
            if mj_r["ds"] is not None:
                ds_vs_human["total"] += 1
                if mj_r["ds"] == human_bool:
                    ds_vs_human["agree"] += 1
            if mj_r["sj"] is not None:
                sj_vs_human["total"] += 1
                if mj_r["sj"] == human_bool:
                    sj_vs_human["agree"] += 1

    ds_agree_rate = ds_vs_human["agree"] / ds_vs_human["total"] if ds_vs_human["total"] else None
    sj_agree_rate = sj_vs_human["agree"] / sj_vs_human["total"] if sj_vs_human["total"] else None

    log(f"  DeepSeek vs human majority: {ds_vs_human['agree']}/{ds_vs_human['total']} ({ds_agree_rate:.1%})" if ds_agree_rate is not None else "  DeepSeek vs human: N/A")
    log(f"  Second judge vs human majority: {sj_vs_human['agree']}/{sj_vs_human['total']} ({sj_agree_rate:.1%})" if sj_agree_rate is not None else "  Second judge vs human: N/A")

    # Corrected CP estimate (using human majority on labeled subset)
    corrected_preserved = n_preserved
    corrected_total = n_preserved + n_lost + n_ambiguous
    corrected_cp = corrected_preserved / corrected_total if corrected_total else None
    log(f"  Corrected CP (human majority, ambiguous=lost): {corrected_preserved}/{corrected_total} = {corrected_cp:.3f}" if corrected_cp is not None else "  Corrected CP: N/A")

    summary = {
        "n_labeled": len(labeled),
        "human_human_agreement": round(hh_agreement, 4),
        "human_human_kappa": round(hh_kappa, 4) if hh_kappa is not None else None,
        "n_majority_preserved": n_preserved,
        "n_majority_lost": n_lost,
        "n_majority_ambiguous": n_ambiguous,
        "n_disagree": n_disagree,
        "deepseek_vs_human_agreement": round(ds_agree_rate, 4) if ds_agree_rate is not None else None,
        "second_judge_vs_human_agreement": round(sj_agree_rate, 4) if sj_agree_rate is not None else None,
        "corrected_cp": round(corrected_cp, 4) if corrected_cp is not None else None,
        "completed": ts(),
    }

    with open(OUT_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    log(f"SAVED: {OUT_PATH}")

    # Disagreement CSV
    disagree_rows = [(aid, audit_key, l1, l2) for aid, audit_key, l1, l2 in labeled if l1 != l2]
    if disagree_rows:
        disagree_path = os.path.join(os.path.dirname(A1_PATH), "cp_human_audit_disagreements.csv")
        with open(disagree_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["audit_id", "audit_key", "annotator1", "annotator2"])
            for aid, audit_key, l1, l2 in disagree_rows:
                writer.writerow([aid, audit_key, l1, l2])
        log(f"SAVED disagreements: {disagree_path}")


if __name__ == "__main__":
    main()
