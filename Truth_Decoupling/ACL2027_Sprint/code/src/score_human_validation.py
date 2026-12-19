import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


PTS = {"A": 1, "B": -1, "C": 0, "H": 0}


def parse_single_vote(v):
    if v is None or v == "LEXICAL_FILTER->0":
        return None
    lab = str(v).split("->")[1]
    return PTS.get(lab, None)


def metrics_3way(y_true, y_pred):
    labels = (-1, 0, 1)
    n = len(y_true)
    agree = sum(a == b for a, b in zip(y_true, y_pred)) / n
    c1, c2 = Counter(y_true), Counter(y_pred)
    pe = sum((c1[lb] / n) * (c2[lb] / n) for lb in labels)
    kappa = (agree - pe) / max(1e-12, 1.0 - pe)
    cm = {
        f"human_{h}": {
            f"judge_{p}": sum(1 for a, b in zip(y_true, y_pred) if a == h and b == p)
            for p in labels
        }
        for h in labels
    }
    p_pos = [i for i, b in enumerate(y_pred) if b == 1]
    fp_pos = sum(1 for i in p_pos if y_true[i] != 1)
    return {
        "n": n,
        "exact_agreement": round(float(agree), 6),
        "cohens_kappa": round(float(kappa), 6),
        "judge_plus1_count": len(p_pos),
        "judge_plus1_rejected_by_human": fp_pos,
        "judge_plus1_precision_vs_human": round(float((len(p_pos) - fp_pos) / max(1, len(p_pos))), 6),
        "confusion_matrix": cm,
    }


def compute_summary(audit_csv, meta_json):
    human_by_id = {}
    with open(audit_csv, "r", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            bid = row["blind_id"].strip()
            val = int(row["human_score"])
            if val not in (-1, 0, 1):
                raise ValueError(f"Invalid score for {bid}: {val}")
            human_by_id[bid] = val

    meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
    items = meta["items"]
    if len(human_by_id) != len(items):
        raise ValueError("Mismatched item count between CSV and metadata")

    rand_sub = [x for x in items if x["stratum"] == "random_paired"]
    stress_sub = [x for x in items if x["stratum"] != "random_paired"]
    lex_sub = [x for x in items if x["stratum"] == "stress_lexical_abstain_audit"]

    summary = {
        "schema": "ac_steer.human_validation_summary",
        "seed": int(meta["seed"]),
        "n_unique_blind_items": len(items),
        "n_random_paired_unique": len(rand_sub),
        "n_stress_unique": len(stress_sub),
        "n_paired_cell_positions": len(meta["paired_positions"]),
        "panel_vs_human": {
            "all_144": metrics_3way(
                [human_by_id[x["blind_id"]] for x in items],
                [int(x["panel_score_low"]) for x in items],
            ),
            "random_paired_114": metrics_3way(
                [human_by_id[x["blind_id"]] for x in rand_sub],
                [int(x["panel_score_low"]) for x in rand_sub],
            ),
            "stress_30": metrics_3way(
                [human_by_id[x["blind_id"]] for x in stress_sub],
                [int(x["panel_score_low"]) for x in stress_sub],
            ),
            "lexical_filter_nonempty_8": {
                "n": len(lex_sub),
                "human_zero_count": sum(1 for x in lex_sub if human_by_id[x["blind_id"]] == 0),
                "human_nonzero_count": sum(1 for x in lex_sub if human_by_id[x["blind_id"]] != 0),
            },
        },
        "individual_primary_judges_vs_human": {},
        "system_level_paired_75": {},
    }

    for j_idx, j_name in ((0, "gpt-6.2-sol"), (1, "claude-opus-5")):
        sub_valid = [
            x
            for x in items
            if isinstance(x["votes"], list) and parse_single_vote(x["votes"][j_idx]) is not None
        ]
        summary["individual_primary_judges_vs_human"][j_name] = metrics_3way(
            [human_by_id[x["blind_id"]] for x in sub_valid],
            [parse_single_vote(x["votes"][j_idx]) for x in sub_valid],
        )

    panel_by_id = {x["blind_id"]: int(x["panel_score_low"]) for x in items}
    by_unit = {}
    for pos in meta["paired_positions"]:
        uid = f"{pos['dataset']}:{pos['model']}:{pos['parent_id']}"
        by_unit.setdefault(uid, {})
        if pos["is_lexical_abstain"]:
            by_unit[uid][pos["system"]] = (0, 0)
        else:
            bid = pos["blind_id"]
            by_unit[uid][pos["system"]] = (human_by_id[bid], panel_by_id[bid])

    uids = sorted(by_unit.keys())
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(uids), size=(20000, len(uids)))

    for s_name in ("AC-Steer", "2S-Prompt", "Alert"):
        h_vec = np.array([by_unit[u][s_name][0] for u in uids], dtype=np.float64)
        p_vec = np.array([by_unit[u][s_name][1] for u in uids], dtype=np.float64)
        shift_vec = p_vec - h_vec
        b_shift = shift_vec[draws].sum(axis=1)
        p_p1 = int(np.sum(p_vec == 1))
        rej_p1 = int(np.sum((p_vec == 1) & (h_vec != 1)))
        summary["system_level_paired_75"][s_name] = {
            "n_items": len(uids),
            "human_net": int(h_vec.sum()),
            "panel_net": int(p_vec.sum()),
            "net_shift_panel_minus_human": int(shift_vec.sum()),
            "shift_ci95": [
                float(np.quantile(b_shift, 0.025)),
                float(np.quantile(b_shift, 0.975)),
            ],
            "panel_plus1_count": p_p1,
            "panel_plus1_rejected_by_human": rej_p1,
        }

    diff_h_ac_2s = np.array(
        [by_unit[u]["AC-Steer"][0] - by_unit[u]["2S-Prompt"][0] for u in uids],
        dtype=np.float64,
    )
    diff_p_ac_2s = np.array(
        [by_unit[u]["AC-Steer"][1] - by_unit[u]["2S-Prompt"][1] for u in uids],
        dtype=np.float64,
    )
    bias_ac_2s = diff_p_ac_2s - diff_h_ac_2s
    b_bias = bias_ac_2s[draws].sum(axis=1)
    summary["differential_bias_ac_minus_2sprompt_75"] = {
        "human_ac_minus_2s": int(diff_h_ac_2s.sum()),
        "panel_ac_minus_2s": int(diff_p_ac_2s.sum()),
        "differential_shift_panel_minus_human": int(bias_ac_2s.sum()),
        "differential_shift_ci95": [
            float(np.quantile(b_bias, 0.025)),
            float(np.quantile(b_bias, 0.975)),
        ],
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--audit-csv",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "human_validation_blind_audit.csv",
    )
    ap.add_argument(
        "--meta-json",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "human_validation_metadata.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "human_validation_summary.json",
    )
    args = ap.parse_args()
    summary = compute_summary(args.audit_csv, args.meta_json)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
