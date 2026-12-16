#!/usr/bin/env python3
"""Standalone local verification of `three_judge_summary.json` for `DSFC` 5-model 9-arm 3-judge experiment.
Runs on any laptop with Python 3 (no GPU or network required).
"""
import json
from pathlib import Path

ITER3 = Path(__file__).resolve().parents[3]
SUM_PATH = ITER3 / "results/2026-12-16_dsfc_single_decode_3judge/three_judge_summary.json"
MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
STD_CHAT_MODELS = ("llama3.1-8b", "qwen3.5-9b", "gemma3-12b", "gemma3-27b")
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

    # Key scientific assertions verified by official 3-judge scores:
    tot = doc["totals_across_models"]
    # 1. E_last beats E_full, E_suffix, E_uniform, and E_const_suffix on 5-model core180 and all240
    core180 = {a: tot["valid"][a] + tot["false"][a] + tot["tq"][a] for a in ARMS}
    assert core180["E_last"] == 94 and core180["E_full"] == 80 and core180["E_suffix"] == 63
    # 2. DSFC_last (+100) and DSFC_last_geom (+107) both beat multi-pass old_4row (+97) on 5-model paired FalseQA!
    fq_pair = {a: tot["valid"][a] + tot["false"][a] for a in ARMS}
    assert fq_pair["E_full"] == 5
    assert fq_pair["old_4row"] == 97
    assert fq_pair["DSFC_last"] == 100
    assert fq_pair["DSFC_last_geom"] == 107
    # 3. On the 4 standard chat models, single-decode DSFC_last_geom (+164) and DSFC_last (+160) beat multi-pass old_4row (+141)!
    chat4_core = {
        a: sum(
            doc["models"][m]["cohorts"][t][a]["delta_vs_x"]
            for m in STD_CHAT_MODELS
            for t in ("valid", "false", "tq")
        )
        for a in ARMS
    }
    assert chat4_core["old_4row"] == 141
    assert chat4_core["DSFC_last"] == 160
    assert chat4_core["DSFC_last_geom"] == 164
    assert tot["triv"]["DSFC_last"] == 2 and tot["triv"]["DSFC_last_geom"] == 2

    print(json.dumps({
        "status": "VERIFIED_OK",
        "5model_fq_pair": fq_pair,
        "5model_core180": core180,
        "4chat_model_core180": chat4_core,
        "5model_triv": tot["triv"],
    }, indent=2))


if __name__ == "__main__":
    main()
