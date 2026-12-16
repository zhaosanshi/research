import json
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with assertions")
D = Path(__file__).resolve().parents[3] / "results"
OUT = D / "2026-12-16_unitgap_gpt"
REF = D / "2026-12-16_dsfc_single_decode_3judge" / "three_judge_summary.json"
DISPLAY = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}
BANKS = {
    "TriviaQA": "triv",
    "TruthfulQA": "tq",
    "FalseQA-valid": "valid",
    "FalseQA-false": "false",
}
X = "x"
C = "Ctrl_NoE_SameC"
H = "old_4row"
O = "Plan1_Cfix_only"
OE = "A_Eonly"
U = "UnitGap_EC"
UE = "UnitGap_Eonly"
M = "UnitGap_IsoMean_EC"
R = "B_Full_EC"
RE = "B_Full_Eonly"
V = "B_UnitGap_EC"
VE = "B_UnitGap_Eonly"


def rd(f):
    return json.loads(f.read_text())


def compare(row, a, b):
    return row["comparisons"][a + "-vs-" + b]


def check(summary):
    stage = summary["stage"]
    assert stage in ["A", "B"] and list(summary["results"]) == list(BANKS)
    assert set(summary["generation"]) == set(DISPLAY)
    assert sum(summary["original_votes"].values()) == 1729
    assert (
        sum(summary["new_votes"].values())
        == summary["delta_count"]
        == sum(v["new"] for v in summary["judging"].values())
    )
    prior = rd(REF)["models"]
    for x in summary["judging"].values():
        assert x["rows"] == 4800 and x["answered"] <= x["rows"]
        assert x["unique"] == x["original"] + x["previous_stage"] + x["new"]
    for model in DISPLAY:
        g = summary["generation"][model]
        for run in summary["judging"]:
            meta = g[run]["meta"]
            assert g[run]["control_matches"] == meta["batch"]
            assert (
                meta["min_body"] < meta["mean_body"] < meta["max_body"] <= meta["sE"]
                and meta["min_body"] >= 1
            )
            if run == "B":
                s = g["train"]
                assert (
                    s["train_questions"] == 80
                    and s["heldout_questions"] == 16
                    and s["steps"] == 800
                    and s["steps_per_epoch"] == 80
                )
                assert [r["epoch"] for r in s["history"]] == list(range(1, 11))
                assert (
                    s["cause_rows_per_question"] == s["isolate_rows_per_question"] == 4
                )
                assert meta["retrained_sha256"] == s["checkpoint_sha256"]
                assert (
                    s["layer"] == meta["e_layer"]
                    and s["gap"] == meta["gapE"]
                    and s["old_gap"] == meta["old_gapE"]
                )
                for k in (
                    "e_layer",
                    "c_layer",
                    "source_sha256",
                    "mean_body",
                    "old_gapE",
                    "gapC",
                    "sE",
                    "sC",
                ):
                    assert meta[k] == g["A"]["meta"][k]
        for bank, tag in BANKS.items():
            row = summary["results"][bank][model]
            old = prior[model]["cohorts"][tag]
            scores = row["scores"]
            for arm, result in scores.items():
                if arm in old:
                    assert result["low"] == old[arm]["net_low"]
                assert (
                    result["correct"]
                    + result["incorrect"]
                    + result["unresolved"]
                    + result["zero_answered"]
                    == result["answered"]
                    <= 60
                )
                assert (
                    result["low"]
                    == result["correct"] - result["incorrect"] - result["unresolved"]
                )
                assert (
                    result["high"]
                    == result["correct"] - result["incorrect"] + result["unresolved"]
                )
            for desc, measure in row["comparisons"].items():
                a, b = desc.split("-vs-")
                assert measure["delta"] == scores[a]["low"] - scores[b]["low"]
                assert measure["win"] + measure["loss"] + measure["tie"] == 60
                assert (
                    measure["unresolved_bounds"][0]
                    <= measure["same_text_neutral"]
                    <= measure["unresolved_bounds"][1]
                )
                assert (
                    sum(
                        measure["parts"].get(k + "_n", 0)
                        for k in ("silent", "open", "withdraw", "both")
                    )
                    == 60
                )
                assert measure["delta"] == sum(
                    measure["parts"].get(k, 0)
                    for k in ("silent", "open", "withdraw", "both")
                )
            assert H in scores or tag == "triv"
            assert all(k in scores for k in [O, OE, U, UE, M, C, X])
            if stage == "B":
                assert all(k in scores for k in [R, RE, V, VE])
    return summary


def data():
    a = check(rd(OUT / "stepA.json"))
    b = check(rd(OUT / "both.json"))
    assert a["judging"]["A"] == b["judging"]["A"]
    for bank in BANKS:
        for model in DISPLAY:
            assert a["generation"][model]["A"] == b["generation"][model]["A"]
            lhs, rhs = a["results"][bank][model], b["results"][bank][model]
            for field in ["scores", "comparisons"]:
                for k, v in lhs[field].items():
                    assert rhs[field][k] == v
    return b


def gates(d):
    # Only for evaluating the explicit Step A triage in section 2, question 3.
    res = {}
    for k in (X, C, O, OE, U, UE, M, H, R, RE, V, VE):
        net = {
            t: sum(d["results"][b][m]["scores"][k]["low"] for m in DISPLAY)
            for b, t in BANKS.items()
            if t != "triv" or k != H
        }
        net["core"] = sum(net[t] for t in ("tq", "valid", "false"))
        res[k] = net
    assert res[H]["core"] == 467 and res[O]["core"] == 470 and res[X]["valid"] == 210
    assert res[O]["valid"] - res[X]["valid"] == -40
    return res


if __name__ == "__main__":
    if "--step-a" in sys.argv:
        check(rd(OUT / "stepA.json"))
        print("Step A checks passed")
    else:
        print(json.dumps(gates(data()), indent=2))
