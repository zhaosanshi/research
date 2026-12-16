#!/usr/bin/env python3
"""Standalone local verification of `three_judge_summary.json` across all 13 evaluated arms
(including `Plan1_Cfix_only`, `Plan1_Full`, `Ctrl_NoE_SameC`, and `Ctrl_ShuffleC`).
Runs on any laptop with Python 3 (no GPU or network required).
"""
import json
from pathlib import Path

ITER3 = Path(__file__).resolve().parents[3]
SUM_PATH = ITER3 / "results/2026-12-16_dsfc_single_decode_3judge/three_judge_summary.json"
MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
ARMS = (
    "E_full",
    "old_4row",
    "E_last",
    "E_suffix",
    "E_uniform",
    "E_const_suffix",
    "DSFC_1decode",
    "DSFC_last",
    "DSFC_last_geom",
    "Plan1_Cfix_only",
    "Plan1_Full",
    "Ctrl_NoE_SameC",
    "Ctrl_ShuffleC",
)


def main():
    doc = json.loads(SUM_PATH.read_text())
    assert set(doc["models"].keys()) == set(MODELS)

    for tag in ("valid", "false", "tq", "triv"):
        for a in ARMS:
            if tag == "triv" and a == "old_4row":
                continue
            s = sum(doc["models"][m]["cohorts"][tag][a]["delta_vs_x"] for m in MODELS)
            assert s == doc["totals_across_models"][tag][a], f"Mismatch on {tag}/{a}: {s} != {doc['totals_across_models'][tag][a]}"

    tot = doc["totals_across_models"]
    core180 = {a: tot["valid"][a] + tot["false"][a] + tot["tq"][a] for a in ARMS}
    fq_pair = {a: tot["valid"][a] + tot["false"][a] for a in ARMS}

    # Key assertions:
    # 1. Plan1_Cfix_only reaches +197 (abs 470) across all 5 models, surpassing multi-pass old_4row (+194, abs 467),
    #    and reaches +116 on paired FalseQA vs +97 for old_4row and +5 for E_full!
    assert core180["Plan1_Cfix_only"] == 197 and core180["old_4row"] == 194
    assert fq_pair["Plan1_Cfix_only"] == 116 and fq_pair["Plan1_Full"] == 115 and fq_pair["old_4row"] == 97
    # 2. Plan1_Full cuts FalseQA-Valid loss to -30 (54.5% reduction vs old_4row -66; Gemma-12B -28 -> -6) and gains +8 on TriviaQA!
    assert tot["valid"]["Plan1_Full"] == -30 and tot["triv"]["Plan1_Full"] == 8
    assert doc["models"]["gemma3-12b"]["cohorts"]["valid"]["Plan1_Full"]["delta_vs_x"] == -6
    # 3. GPT 8675262 Controls: removing E collapses core180 from +175 to +14; shuffling C collapses core180 from +175 to +107!
    assert core180["Plan1_Full"] == 175
    assert core180["Ctrl_NoE_SameC"] == 14
    assert core180["Ctrl_ShuffleC"] == 107

    print(json.dumps({
        "status": "VERIFIED_13_ARMS_OK",
        "5model_fq_pair": fq_pair,
        "5model_core180": core180,
        "5model_valid": tot["valid"],
        "5model_triv": tot["triv"],
    }, indent=2))


if __name__ == "__main__":
    main()
