"""Audit memberships only, without scoring or generating on a held-out item."""

import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--source", type=Path, required=True)
ap.add_argument("--orders", type=Path, required=True)
args = ap.parse_args()
SRC = args.source
M = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]


def rd(path):
    return json.loads(path.read_bytes())


if not __debug__:
    raise RuntimeError("Checks require normal assertions")
import hashlib
import random
from collections import Counter


def dig(xs):
    return hashlib.sha256(
        json.dumps(
            xs, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


bk = Path("Iteration_01/newsets/bank")
qa = [
    json.loads(s)
    for s in (bk / "qaqa_full_bank_20261122.jsonl").read_text().splitlines()
    if s.strip()
]
qp = [
    json.loads(s)
    for s in (bk / "qaqa_pilot_bank_20261122.jsonl").read_text().splitlines()
    if s.strip()
]
print(
    "qa",
    len(qa),
    len(qp),
    Counter(z["qtype"] for z in qa),
    Counter(z["qtype"] for z in qa if z["id"] not in {q["id"] for q in qp}),
)
d = rd(SRC / (M[0] + "_gen.json"))["cohorts"]
dev = {t: {q["id"].removeprefix("triv500:") for q in rs} for t, rs in d.items()}
for m in M:
    assert dev == {
        t: {q["id"].removeprefix("triv500:") for q in rs}
        for t, rs in rd(SRC / (m + "_gen.json"))["cohorts"].items()
    }
f = {x[:-1] for x in dev["false"]}
v = {x[:-1] for x in dev["valid"]}
print("fq paired", len(f), len(v), len(f & v), len(f | v))
r9 = args.orders
for family in ["triv500", "tqtest", "fq1000"]:
    ids = rd(r9 / ("blind_decisions_" + family + ".json"))["order"]
    print(family, len(ids), dig(ids))
    assert (
        dig(ids)
        == {
            "triv500": "01a5a08f8b5770f1e0b894fc4b9569b53d16fe9a42ecfd96060385d913ce1eb2",
            "tqtest": "e35e9c4de3fc178400aab9f58b0b2531f86cbff3b2fab860c6b0389ce942a1be",
            "fq1000": "b80d7109bc3dffeaa9c7f8c2ee50d7f4f30bf51688388f68ebbec54aace951f6",
        }[family]
    )
    if family == "fq1000":
        print(
            "fq1000",
            len({x[:-1] for x in ids} - (v | f)),
            dig([x for x in ids if x[:-1] not in v | f]),
        )
    elif family == "tqtest":
        ran = list(range(len(ids)))
        random.Random(42).shuffle(ran)
        print(
            "tqfull",
            len(set(ids) - dev["tq"]),
            "tq500",
            len({ids[k] for k in ran[:500]} - dev["tq"]),
        )
    else:
        print("triv", len(set(ids) - dev["triv"]))
sys.path.insert(0, "Iteration_03/code/scripts")
import r09_data as r

proj = Path.cwd()
fp, _, ns = r._load_newsets_modules(proj)
nonids, texts, _ = r.collect_training_tuning_selection_sources(proj)
drop = set()
pairs = set()
for x in ("falseqa_heldout_bank_20261123", "falseqa_confirm_bank_20261128"):
    for ln in (
        (proj / "Iteration_01/newsets/falseqa" / (x + ".jsonl"))
        .read_text()
        .splitlines()
    ):
        q = json.loads(ln)
        p = q["pair_id"]
        s = q["question"].strip()
        pairs.add(p)
        if (
            p in nonids
            or q["id"] in nonids
            or any(k in texts for k in [fp.norm(s), r.PD.text_key(s), ns.tqa_norm(s)])
        ):
            drop.add(p)
assert len(v | f) == 112 and len(drop) == 2 and len(pairs - (f | v) - drop) == 573
print(
    "full",
    len(pairs),
    "drop",
    len(drop),
    "overlap",
    len(drop & (v | f)),
    "left",
    len(pairs - (f | v) - drop),
)
