"""Cross-check the released summaries and recover first-stage and retry gains."""

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
original = (
    ROOT.parent / "2026-12-15_r09_ec_mechanism_and_classifier_evidence" / "numbers.txt"
)
data = json.loads((ROOT / "readout.json").read_text())
policies = json.loads((ROOT / "policy.json").read_text())
assert set(data) == set(policies) and len(data) == 5
rows = {}
gains = {}
for line in original.read_text().splitlines():
    if not line.startswith("scores "):
        continue
    _, name, bank = line.split()[:3]
    all_row, mis, valid = map(json.loads, re.findall(r"\[.*?\]", line))
    assert (name, bank) not in rows and all(
        a + b == c for a, b, c in zip(mis, valid, all_row)
    )
    rows[name, bank] = all_row
    for label, v in [("misleading", mis), ("valid", valid)]:
        t = gains.setdefault(name, {}).setdefault(
            label, {"E-x": 0, "four-E": 0, "four-x": 0}
        )
        t["E-x"] += v[2] - v[1]
        t["four-E"] += v[5] - v[2]
        t["four-x"] += v[5] - v[1]
assert len(rows) == 15
for name, m in data.items():
    assert len(gains[name]) == 2
    for label in ("valid", "misleading"):
        t = gains[name][label]
        assert t["four-x"] == t["E-x"] + t["four-E"]
    for branch in ["C_caut", "E_plus_caut", "late", "avg"]:
        both_wrong, rescue, damage, both_right = m["overlap_E_" + branch]
        assert sum((both_wrong, rescue, damage, both_right)) == 300
        assert m["fqa_held"]["E"]["pair"] == damage + both_right
        assert m["fqa_held"][branch]["pair"] == rescue + both_right
    for b, src in [("fq600", "replay_fqa_held"), ("tqtest", "replay_tq_test")]:
        p = policies[name][b]
        z = p["totals"]
        assert [z[i] for i in ["x", "E", "C", "Cp", "old"]] == rows[name, b][1:6]
        assert z["old"] == m[src]["old"] and z["x"] == m[src]["x"]
        for k, v in p["ci95"].items():
            assert v[0] == z["policy"] - z[k]
        for k in z:
            assert z[k] == sum(j[k] for tag in ("valid", "misleading") for j in p[tag])
        for tag in ("valid", "misleading"):
            assert all(
                j["policy"] == j["same_E"] == j["same_row4_C"] for j in p[tag][:3]
            )
print(json.dumps(gains, indent=2, sort_keys=True))
