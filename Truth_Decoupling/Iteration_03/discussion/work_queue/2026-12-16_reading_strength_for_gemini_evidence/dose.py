"""Offline evidence for the strength versus direction question. No model or external service."""

import json
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with assertions")
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "2026-12-16_plan1_gpt_review_evidence")
)
import audit as history

models = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}
tags = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
E = "E_last"
U = "E_uniform"
A = "Plan1_Cfix_only"
B = "Plan1_Full"
C = "Ctrl_NoE_SameC"
H = "old_4row"


def trial(rows, m, tag):
    lo, hi = limits[m]
    assert len(rows) == len({r["id"] for r in rows}) == 60
    arms = ["x", "E_full", E, U, A, B, C, "DSFC_last_geom", H]
    nets = {k: sum(r["v"][k] for r in rows) for k in arms if k in rows[0]["v"]}
    pub = summary[m]["cohorts"][tag]
    for k, v in nets.items():
        assert v == pub[k]["net_low"]
    if hi == lo:
        assert all(r["t"][A] == r["t"][B] for r in rows)

    def split(before, after):
        diffs = [r["v"][after] - r["v"][before] for r in rows]
        assert sum(diffs) == nets[after] - nets[before]
        return {
            "net": sum(diffs),
            "win": sum(d > 0 for d in diffs),
            "loss": sum(d < 0 for d in diffs),
            "tie": diffs.count(0),
            "text_same": sum(r["t"][before] == r["t"][after] for r in rows),
            "same_text_delta": sum(
                d for r, d in zip(rows, diffs) if r["t"][before] == r["t"][after]
            ),
        }

    def bound(k):
        return sum(max(r["v"][a] for a in k) for r in rows)

    def tie_corrected(k):
        return sum(
            max(r["v"]["x"] if r["t"][a] == r["t"]["x"] else r["v"][a] for a in k)
            for r in rows
        )

    same_gate = lambda r: (r["v"][U] - r["v"][E]) * (r["v"][B] - r["v"][A])
    highbound = bound((A, B))
    assert highbound >= max(nets[A], nets[B])
    if tag == "valid":
        assert highbound < nets["x"] and tie_corrected((A, B)) < nets["x"]
    lost = [
        r["id"] for r in rows if r["v"][A] == 1 and r["v"][B] == -1 and r["h"][B] == -1
    ]
    restored = [r["id"] for r in rows if r["v"][B] == 1 and r["h"][A] <= 0]
    return {
        "scores": nets,
        "lower_reading_E_alone": split(E, U),
        "B_minus_A": split(A, B),
        "A_minus_no_E": split(C, A),
        "A_minus_original": split("x", A),
        "B_minus_original": split("x", B),
        "best_per_item_AB": highbound,
        "best_AB_adjust_same": tie_corrected((A, B)),
        "best_AB_noE": bound((A, B, C)),
        "both_contrasts_move_same_way": sum(same_gate(r) > 0 for r in rows),
        "both_move_opposite_way": sum(same_gate(r) < 0 for r in rows),
        "loss_cases": lost,
        "restored_cases": restored,
    }


from range_check import explore

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Must run with assertions")
    history.audit_ballots()
    d, limits, seen = {}, {}, set()
    for m in models:
        d[m], used = history.sample(m)
        seen.update(used)
        doc = history.read(history.p / (m + "_gen.json"))
        limits[m] = (doc["sE_safe"], doc["sE_star"])
    assert seen == history.cache.keys()
    summary = history.summary["models"]
    results = {
        bank: {
            name: trial([r for r in d[m] if r["tag"] == tag], m, tag)
            for m, name in models.items()
        }
        for tag, bank in tags.items()
    }
    for m, t, which, n in [
        ("gemma3-12b", "valid", "restored_cases", 7),
        ("gemma3-27b", "tq", "loss_cases", 6),
    ]:
        group = results[tags[t]][models[m]]
        ids = group[which]
        assert len(ids) == n
        for r in d[m]:
            if r["id"] in ids:
                assert r["v"][A] == r["v"][E] and r["v"][B] == r["v"][U]
                assert r["h"][A] == r["h"][E] and r["h"][B] == r["h"][U]
    for tag in tags:
        assert (
            len({tuple(r["id"] for r in d[m] if r["tag"] == tag) for m in models}) == 1
        )
    for group in results.values():
        for cell in group.values():
            for k in ("loss_cases", "restored_cases"):
                cell[k] = len(cell[k])
    bounds = {
        label: {"original_scores": explore(d[m]), "equal_text": explore(d[m], True)}
        for m, label in models.items()
    }
    print(
        json.dumps({"by_dataset": results, "bounds": bounds}, indent=1, allow_nan=False)
    )
