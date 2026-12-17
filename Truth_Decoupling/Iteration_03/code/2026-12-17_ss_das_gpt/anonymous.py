"""Convert private scores into a text-free packet. No model inputs, answer text or judge IDs are exported."""

import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, type=Path)
args = p.parse_args()
if not __debug__:
    raise RuntimeError("enable assertions")
base = args.run


def rd(name):
    return json.loads((base / name).read_bytes())


d = rd("scored_private.json")
votes = d["votes"]
assert set(votes) == {
    key
    for g in d["groups"].values()
    for rows in g.values()
    for row in rows
    for key in row["keys"].values()
    if key is not None
}
packet = {
    "n_new": d["delta"],
    "models": {},
    "ballots": [],
    "arm_names": [
        "x0",
        "prompt",
        "e",
        "ic",
        "ec",
        "joint",
        "only_e",
        "only_c",
        "neither",
        "same_batch",
        "x",
        "force",
        "constant",
    ]
    + ["C" + str(j / 4) for j in range(1, 9)],
}
alias = {}


def handle(key):
    if key is None:
        return 0
    if key not in alias:
        packet["ballots"].append(votes[key])
        alias[key] = len(packet["ballots"])
    return alias[key]


for m, groups in d["groups"].items():
    axes = rd(m + "_conf_ablation.json")
    f = rd(m + "_force.json")
    assert f["finished"]
    new = packet["models"][m] = {
        "preset": f["preset"],
        "sets": {},
        "hashes": d["signatures"][m],
    }
    for t in ["triv", "tq", "valid", "false", "qa"]:
        raw = groups[t]
        assert len(raw) == len({z["id"] for z in raw}) == (50 if t == "qa" else 60)
        rank = {}
        if t in f["groups"]:
            extra = {z["id"]: z for z in axes[t]}
            assert set(extra) == set(f["groups"][t]["ids"])
            for z in raw:
                for name in ("only_e", "only_c", "e"):
                    z["confidence"][name] = extra[z["id"]][name]
                    if z["keys"][name] is not None:
                        assert z["confidence"][name] is not None
            for k in ("ss", "force", "x", "constant", "only_e", "only_c", "e"):
                idx = sorted(
                    (i for i, z in enumerate(raw) if z["keys"][k]),
                    key=lambda i: (-raw[i]["confidence"][k], i),
                )
                rank[k] = {i: j + 1 for j, i in enumerate(idx)}
        rows = new["sets"][t] = []
        for i, z in enumerate(raw):
            keys = z["keys"]
            if rank:
                assert (
                    keys["joint"] == keys["ss"] == keys["C" + str(float(f["preset"]))]
                )
            row = {
                "v": [
                    handle(keys[k]) if k in keys else -1 for k in packet["arm_names"]
                ],
                "a": [
                    ["e", "ec", "abstain"].index(z["actions"][k])
                    for k in ("joint", "only_e", "only_c", "neither")
                ],
                "r": [r.get(i, 0) for r in rank.values()],
                "change": int(not z["same_text"]),
                "w": [z["trial"], z["tokens"]],
            }
            if t == "qa":
                row["type"] = ["failure", "unverifiable"].index(z["sub"])
            rows.append(row)
assert len(alias) == len(votes)
(base / "numbered.json").write_text(
    json.dumps(packet, separators=(",", ":"), allow_nan=False)
)
print("vote count", len(alias))
