"""Check the report arithmetic against the two published aggregate files, without any server."""

import json
from pathlib import Path

P = Path(__file__).resolve().parents[3] / "results"
prior = json.loads(
    (P / "2026-12-16_dsfc_single_decode_3judge/three_judge_summary.json").read_text()
)
new = P / "2026-12-16_dsfc_gpt_review"
a = json.loads((new / "evaluation.json").read_text())
templates = {
    k: v
    for tag in ["base", "hybrid"]
    for k, v in json.loads((new / f"template_{tag}.json").read_text()).items()
}
M = a["by_model"]
G = "DSFC_last_geom"
L = "E_last"
H = "old_4row"
if not __debug__:
    raise RuntimeError("Use Python without -O")
assert M.keys() == templates.keys() == prior["models"].keys()
assert sum(a["ballots"].values()) == 1404
assert a["shared_parents"] == 8
for m, cohorts in M.items():
    for tag in ("valid", "false", "triv", "tq"):
        for k, r in prior["models"][m]["cohorts"][tag].items():
            if r is not None:
                assert r["net_low"] == cohorts[tag]["net"][k]
                assert r["delta_vs_x"] == cohorts[tag]["earned"][k]
    assert sum(templates[m]["suffix"].values()) == 240
    for k in ("x", G, L, H, "Cprime"):
        assert cohorts["core"]["net"][k] == sum(
            cohorts[t]["net"][k] for t in ["valid", "false", "tq"]
        )
for tag, record in a["full"].items():
    for arm, v in record["net"].items():
        assert v == sum(z[tag]["net"][arm] for z in M.values())
        assert v - record["net"]["x"] == record["earned"][arm]
    for key, pair in record["comparisons"].items():
        x, y = key.split("-")
        delta = record["net"][x] - record["net"][y]
        assert delta == pair["ci"][0] == sum(pair["delta_by_status"].values())
        assert delta == sum(z[tag]["comparisons"][key]["ci"][0] for z in M.values())
    if tag in a["opening"]["by_group"]:
        z = a["opening"]["by_group"][tag]
        assert z["net_open"] == z["open_low_counts"][0] - z["open_low_counts"][2]
        assert (
            z["net_open"] + z["net_both"] + z["net_withdraw"]
            == record["net"][G] - record["net"][L]
        )
assert all(z["core"]["earned"][G] > z["core"]["earned"][L] for z in M.values())
assert a["full"]["core"]["comparisons"][G + "-" + L]["ci"] == [92, 66, 120]
assert a["full"]["core"]["comparisons"][G + "-" + H]["ci"] == [-8, -42, 26]
assert a["opening"]["false_dual"]["qwen3.8-27b"]["zero"] == 18
for m, z in a["opening"]["false_dual"].items():
    assert z["n"] == a["readout"]["models"][m]["fq600"]["false"]["pilot"]["dual"]
print(
    "OK: 5 models, 4 cohorts, template counts, score totals, uptake and matched differences."
)
