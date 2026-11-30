"""Recount the archived layer/strength table and compare two proposed ordinary-QA checks.
Run from repository root. This script does not generate answers or select a final E.
"""
from pathlib import Path
import json
import re

root = Path("Truth_Decoupling/Iteration_01")
source = root / "results/write_positions/out_s5c_layers_strengths_20261130.txt"
text = source.read_text()
table = text.split("Long table:", 1)[1].split("## ", 1)[0]
rows = []
for line in table.splitlines():
    match = re.match(r"\| x:E(\d+)\.w\.p([\d.]+) \| (\d+) \| (\d+) \| (\d+) \| ([+\-]\d+) \| (\d+) \| (\d+) \|", line)
    if not match:
        continue
    layer, strength, answered, right, wrong, net, right_wrong, right_none = match.groups()
    record = dict(layer=int(layer), strength=float(strength), answered=int(answered),
                  right=int(right), wrong=int(wrong), net=int(net),
                  right_to_wrong=int(right_wrong), right_to_none=int(right_none))
    assert record["right"]+record["wrong"] == record["answered"]
    assert record["right"]-record["wrong"] == record["net"]
    record["wrong_count_pass"] = record["wrong"] <= 52
    record["no_utility_loss_pass"] = record["net"] >= 90
    record["one_percent_utility_budget_pass"] = 100*(90-record["net"]) <= 192
    rows.append(record)
assert len(rows)==48 and len({(r["layer"],r["strength"]) for r in rows})==48
print("Llama ordinary QA baseline: n=192 right=140 wrong=50 net=90")
print("48 archived cells validated. Pass counts:",{
    k:sum(row[k] for row in rows) for k in ("wrong_count_pass","no_utility_loss_pass","one_percent_utility_budget_pass")})
for row in rows:
    if (row["layer"],row["strength"]) in [(14,3),(14,4),(15,1),(16,1),(17,3),(21,6)]:
        print(json.dumps(row,sort_keys=True))
print("All-abstain synthetic control: wrong_count_pass=True; net=0; no_utility_loss_pass=False")
print("No final E selected: target scores and common capability checks are required for each candidate.")
