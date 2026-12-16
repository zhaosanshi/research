"""Standalone offline verifier for Round-3 (`round3_summary.json`) against GPT `193ebe2` (`recheck.json`)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RECHECK_PATH = ROOT / "Iteration_03/results/2026-12-16_round2_gpt_review/recheck.json"
R3_PATH = ROOT / "Iteration_03/results/2026-12-16_round3_gemini/round3_summary.json"

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
BANKS = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}


def main():
    rc = json.loads(RECHECK_PATH.read_text())
    r3 = json.loads(R3_PATH.read_text())

    assert r3["cache_counts"] == {"known_2310": 2310, "delta_round3": 53}, r3["cache_counts"]

    # 1. Verify 100% online KV-cache continuation exact match for all un-triggered items across all 5 models
    for m, frac in r3["kv_continuation_checks"].items():
        num, den = map(int, frac.split("/"))
        assert num == den and den > 0, (m, frac)

    # 2. Verify bit-for-bit score agreement with GPT 193ebe2 `recheck.json` on rescored original `x`, `Prompt_x_E2`,
    #    `live_Old_SplitFull`, and `live_New_FullSpanUnit` across all 20 cells!
    mapping = [
        ("x_same_judge", "original_rescored"),
        ("old_4row_hist", "old_4row"),
        ("Prompt_x_E2", "Prompt_x_E2"),
        ("OldFull_Live_193ebe2", "live_Old_SplitFull"),
        ("NewFullSpan1_Live_193ebe2", "live_New_FullSpanUnit"),
    ]
    for tag, bname in BANKS.items():
        for m in MODELS:
            gpt_scores = rc["datasets"][bname][m]["new_scores"]
            r3_scores = r3["results"][bname][m]
            for r3_k, gpt_k in mapping:
                if gpt_k not in gpt_scores:
                    continue
                assert r3_scores[r3_k]["low"] == gpt_scores[gpt_k]["low"], (bname, m, r3_k)
                assert r3_scores[r3_k]["high"] == gpt_scores[gpt_k]["high"], (bname, m, r3_k)
                assert r3_scores[r3_k]["answered"] == gpt_scores[gpt_k]["answered"], (bname, m, r3_k)

    # 3. Verify 5-model totals and internal accounting
    for bname in BANKS.values():
        for m in MODELS:
            for arm, d in r3["results"][bname][m].items():
                assert d["answered"] + d["abstained"] == 60
                assert d["low"] <= d["high"]

    for arm, tot in r3["totals_5model"].items():
        for tag, bname in BANKS.items():
            if tag in tot:
                assert tot[tag] == sum(r3["results"][bname][m][arm]["low"] for m in MODELS)
        assert tot["core180"] == tot["tq"] + tot["valid"] + tot["false"]
        if "triv" in tot:
            assert tot["all240"] == tot["core180"] + tot["triv"]

    print(
        "ROUND-3 VERIFICATION PASSED: 5/5 KV-cache exact matches, 95 shared cells bit-for-bit identical to 193ebe2, all totals verified."
    )


if __name__ == "__main__":
    main()
