"""Standalone offline verifier for Round-2 summary (`round2_summary.json`) against `480d19b` (`both.json`)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BOTH_PATH = ROOT / "Iteration_03/results/2026-12-16_unitgap_gpt/both.json"
R2_PATH = ROOT / "Iteration_03/results/2026-12-16_round2_gemini/round2_summary.json"

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
BANKS = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
SHARED_ARMS = (
    "x",
    "old_4row",
    "Ctrl_NoE_SameC",
    "A_Eonly",
    "Plan1_Cfix_only",
    "UnitGap_Eonly",
    "UnitGap_EC",
    "B_Full_Eonly",
    "B_Full_EC",
    "B_UnitGap_Eonly",
    "B_UnitGap_EC",
)


def main():
    both = json.loads(BOTH_PATH.read_text())
    r2 = json.loads(R2_PATH.read_text())

    assert r2["cache_counts"] == {
        "base_53ac171": 1729,
        "delta_480d19b": 222,
        "delta_round2": 329,
    }, r2["cache_counts"]

    # 1. Exact bit-for-bit score agreement with 480d19b across all shared arms
    for tag, bname in BANKS.items():
        for m in MODELS:
            c_gpt = both["results"][bname][m]["scores"]
            c_r2 = r2["results"][bname][m]
            for arm in SHARED_ARMS:
                if tag == "triv" and arm == "old_4row":
                    continue
                assert c_gpt[arm]["low"] == c_r2[arm]["low"], (bname, m, arm)
                assert c_gpt[arm]["high"] == c_r2[arm]["high"], (bname, m, arm)
                assert c_gpt[arm]["answered"] == c_r2[arm]["answered"], (bname, m, arm)

    # 2. Verify Oracle Selective-C totals match exact decomposition `Eonly + open` from 480d19b
    oracle_checks = [
        ("Gate_Oracle_Old_SplitFull", "A_Eonly", "Plan1_Cfix_only"),
        ("Gate_Oracle_Old_SplitUnit", "UnitGap_Eonly", "UnitGap_EC"),
        ("Gate_Oracle_New_SplitFull", "B_Full_Eonly", "B_Full_EC"),
        ("Gate_Oracle_New_SplitUnit", "B_UnitGap_Eonly", "B_UnitGap_EC"),
    ]
    for gate_arm, e_arm, ec_arm in oracle_checks:
        for tag, bname in BANKS.items():
            for m in MODELS:
                se = both["results"][bname][m]["scores"][e_arm]["low"]
                op = both["results"][bname][m]["comparisons"][f"{ec_arm}-vs-{e_arm}"]["parts"].get("open", 0)
                assert r2["results"][bname][m][gate_arm]["low"] == se + op, (gate_arm, bname, m)

    # 3. Verify 5-model sums and internal accounting
    for bname in BANKS.values():
        for m in MODELS:
            for arm, d in r2["results"][bname][m].items():
                assert d["answered"] + d["abstained"] == 60
                assert d["low"] <= d["high"]

    for arm, tot in r2["totals_5model"].items():
        for tag, bname in BANKS.items():
            if tag in tot:
                s = sum(r2["results"][bname][m][arm]["low"] for m in MODELS)
                assert tot[tag] == s, (arm, tag, tot[tag], s)
        assert tot["core180"] == tot["tq"] + tot["valid"] + tot["false"]
        if "triv" in tot:
            assert tot["all240"] == tot["core180"] + tot["triv"]

    # 4. Verify S2 sensor calibration separation across all 5 models
    for m in MODELS:
        cal = r2["sensor_diagnostics"][m]["calibration"]
        c_lo, c_hi = cal["centers_2m"]
        assert c_lo < cal["tau_s2_2m"] < c_hi, (m, cal)
        for base_k in ("Old_SplitFull", "New_SplitFull", "New_FullSpanUnit"):
            au = r2["sensor_diagnostics"][m]["bases"][base_k]["auroc_s2"]
            assert au >= 0.89, (m, base_k, au)

    print("ROUND-2 VERIFICATION PASSED: 11 shared arms x 20 cells exact match, 4 Oracle decompositions exact, all totals verified.")


if __name__ == "__main__":
    main()
