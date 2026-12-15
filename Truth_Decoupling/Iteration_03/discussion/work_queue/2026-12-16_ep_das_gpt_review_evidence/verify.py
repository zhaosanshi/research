"""Validate the submitted five-model measurements and our cross-checks. Offline."""

import json
from pathlib import Path

P = Path(__file__).resolve().parents[3] / "results/2026-12-16_ep_das_gpt_review"


def rd(name):
    return json.loads((P / (name + ".json")).read_text())


if not __debug__:
    raise RuntimeError("Run with assertions")
a, b, c = rd("gemini"), rd("replay"), rd("check")
assert len(a) == len(b) == 5 and set(a) == set(b)
for m, doc in b.items():
    z = rd(m)
    assert z["name"] == m
    assert round(doc["gap"], 3) == a[m]["prop_gap"]
    assert abs(z["deep_measured"] / doc["gap"] - 1) < 0.01
    assert abs(doc["auc_fq"][0] - z["deep_stats"]["auc"]) < 1e-9
    assert abs(doc["auc_fq"][1] - z["mid_stats"]["auc"]) < 1e-9
    assert round(doc["auc_fq"][0], 3) == a[m]["fqa_auroc_at_l70"]
    for tag in ("valid", "false"):
        v = doc[tag]
        r = a[m]["row34_impact"]["fq_" + tag]
        for n in (3, 4):
            t = r[f"Row{n}_old_vs_exp_vs_MAP"]
            assert [t[0], t[2]] == [v[f"r{n}_old"], v[f"r{n}_gate"]]
        assert z["deep_stats"][tag]["dual_earned"] == v["r4_gate"]
        assert z["deep_stats"][tag]["dual_hits"] == v["r4_kept"]
    if "position" in z:
        for row in z["position"].values():
            assert row["n"] == 60
            for key in ("all", "old_hurt", "old_fix"):
                assert all(
                    sum(v) <= row[key]["x_e_first_disagree"]
                    for v in row[key]["counts"].values()
                )
for tag in ("valid", "false", "tq"):
    vals = [v[tag] for v in b.values()]
    totals = {k: sum(t[k] for t in vals) for k in vals[0]}
    assert totals["only_r3_delta"] + totals["only_r4_delta"] == totals["both_delta"]
    assert totals["n"] == (2615 if tag == "tq" else 1500)
    print(tag, totals)
assert c["abstention_counted_as_fix"]["xW_Efix"].startswith("1/1")
assert c["negation_counted_as_recovery"]["xR_Ehurt"].startswith("1/1")
for tag, totals in c["symmetric_first_row"]["totals"].items():
    assert totals == [
        sum(rows[tag][i] for rows in c["symmetric_first_row"]["models"].values())
        for i in range(3)
    ]
print("OK")
