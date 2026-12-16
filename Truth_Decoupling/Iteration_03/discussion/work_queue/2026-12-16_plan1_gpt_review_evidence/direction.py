"""Read sealed direction checkpoints; no model generation, no judge."""

import hashlib
import json
from pathlib import Path

import torch

S = Path("Iteration_01/results/sel_1203")
meta = json.loads((S / "directions.json").read_text())["models"]


def fetch(model, fam, l):
    v = meta[model][fam][str(l)]
    p = Path(v["path"])
    assert hashlib.sha256(p.read_bytes()).hexdigest() == v["sha256"]
    a = torch.load(p, map_location="cpu", weights_only=False)
    assert a["family"] == fam and a["layer"] == l
    return a


def similarities(a, b):
    return {
        w: round(
            float(
                torch.nn.functional.cosine_similarity(
                    a[w].double(), b[w].double(), dim=0
                )
            ),
            6,
        )
        for w in ("w_md", "w")
    }


if not __debug__:
    raise RuntimeError("Run with assertions")
out = {}
for m in ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]:
    cfg = json.loads((S / "final" / m / "settings.json").read_text())
    le, lc = cfg["e_layer"], cfg["c_layer"]
    e, c = fetch(m, "E", le), fetch(m, "C", lc)
    assert e["training_contract"]["rows"]["plus_minus"] == [["conf_E2", "conf"]]
    assert len(e["training_contract"]["train_ids"]) == 80
    out[m] = {
        "e_layer": le,
        "c_layer": lc,
        "selected": similarities(e, c),
        "at_e": similarities(e, fetch(m, "C", le)),
        "at_c": similarities(fetch(m, "E", lc), c),
    }
print(json.dumps(out, indent=1))
