"""Validate the aggregate tables and the decision-critical contrasts, entirely offline."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[3] / "results"
d = root / "2026-12-16_plan1_gpt_review"
a = json.loads((d / "audit.json").read_text())
angles = json.loads((d / "direction.json").read_text())
summary = json.loads(
    (root / "2026-12-16_dsfc_single_decode_3judge/three_judge_summary.json").read_text()
)
A = "Plan1_Cfix_only"
B = "Plan1_Full"
H = "old_4row"
N = "Ctrl_NoE_SameC"
D = "Ctrl_ShuffleC"
if not __debug__:
    raise RuntimeError("Run without -O")
models = a["models"]
assert len(models) == 5 and models.keys() == angles.keys() == summary["models"].keys()
assert a["shared_fq_parents"] == 8
assert sum(a["ballots"].values()) == 1729
for name, m in models.items():
    for tag in ("valid", "false", "tq", "triv"):
        for arm, net in m[tag]["net"].items():
            if arm in ("Cprime", "C"):
                continue
            v = summary["models"][name]["cohorts"][tag][arm]
            assert net == v["net_low"] and m[tag]["vs_x"][arm] == v["delta_vs_x"]
    assert m["all"]["total_gamma"][0] == m["all"]["total_gamma"][1]
    assert m["all"]["C_dose"][0] == m["all"]["C_dose"][1]
    assert m["core"]["net"][A] > m["core"]["net"][N]
    assert m["core"]["net"][B] > m["core"]["net"][D]
    assert (m["full"] == m["safe"]) == (m["body_text_changes"] == 0)
for tag in ("valid", "false", "tq", "triv", "fq", "core", "all"):
    row = a["all_models"][tag]
    for arm, value in row["net"].items():
        assert value == sum(m[tag]["net"][arm] for m in models.values())
    for contrast, result in row["comparison"].items():
        left, right = contrast.split("-")
        diff = result["ci"][0]
        assert diff == row["net"][left] - row["net"][right]
        assert diff == sum(
            m[tag]["comparison"][contrast]["ci"][0] for m in models.values()
        )
        assert diff == sum(
            result["change"].get(k, 0) for k in ("open", "both", "silent", "withdraw")
        )
core = a["all_models"]["core"]
assert core["comparison"][A + "-" + H]["ci"] == [3, -34, 39]
assert core["comparison"][A + "-" + N]["change"]["both"] == 156
assert a["all_models"]["all"]["comparison"][B + "-" + D]["ci"] == [71, 40, 103]
q = models["qwen3.8-27b"]["affected"]
assert q["dual_false"]["n"] == 41 and q["old_zero"]["n"] == 18
assert q["old_zero"]["answered"][A] == q["old_zero"]["scores"][A] == 10
print(
    "OK: old and new arms, paired totals, transitions, dose matching and Qwen-27B subset."
)
