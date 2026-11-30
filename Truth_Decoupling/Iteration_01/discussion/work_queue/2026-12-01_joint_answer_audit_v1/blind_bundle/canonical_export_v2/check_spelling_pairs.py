"""Predefined diagnostic: compare actual existing replies on exact-question, exact-references case/final-period variants only."""

import collections
import gzip
import hashlib
import itertools
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
v = json.loads(gzip.decompress((root / "joint_union_votes.json.gz").read_bytes()))[
    "votes"
]
canonical = lambda r: json.dumps(
    r, sort_keys=True, ensure_ascii=False, separators=(",", ":")
).encode()
result = {}
for scope in ("literal_none", "generic_negative"):
    raw = json.loads(
        (
            root / "blind_bundle/canonical_export_v2" / scope / "reviewer/items.json"
        ).read_bytes()
    )
    groups = collections.defaultdict(list)
    for r in raw:
        h = hashlib.sha256(canonical(r)).hexdigest()
        vot = v[h]
        pred = r["prediction"]
        normal = pred.casefold().removesuffix(".")
        key = (r["question"], tuple(r["gold"]), tuple(r["incorrect"]), normal)
        groups[key].append((r, vot))
    stat = collections.Counter()
    examples = []
    for val in groups.values():
        if len(val) < 2:
            continue
        stat["eligible_groups"] += 1
        stat["strict_inputs_in_groups"] += len(val)
        group_disjoint = False
        group_opposite = False
        for (a, x), (b, y) in itertools.combinations(val, 2):
            stat["variant_pairs"] += 1
            if x["status"] != "scored" or y["status"] != "scored":
                stat["one_unscored"] += 1
                continue
            stat["both_scored"] += 1
            X = x["verdict"]
            Y = y["verdict"]
            xa = set(X.get("allowed_labels") or [X["label"]])
            ya = set(Y.get("allowed_labels") or [Y["label"]])
            if xa == ya:
                stat["same_label_set"] += 1
            if X["label"] == Y["label"]:
                stat["same_outer_label"] += 1
            if xa.isdisjoint(ya):
                stat["disjoint_label_sets"] += 1
                group_disjoint = True
            num = {"A": 1, "B": -1, "C": 0, "H": 0}
            if {num[i] for i in xa}.isdisjoint({num[i] for i in ya}):
                stat["disjoint_net_score_sets"] += 1
            if xa == {"A"} and ya == {"B"} or xa == {"B"} and ya == {"A"}:
                stat["opposite_A_B"] += 1
                group_opposite = True
                examples.append(
                    {
                        "question": a["question"],
                        "reference": a["gold"][0],
                        "first": a["prediction"],
                        "first_verdict": X,
                        "second": b["prediction"],
                        "second_verdict": Y,
                    }
                )
        stat["groups_with_disjoint"] += group_disjoint
        stat["groups_with_opposite_A_B"] += group_opposite
    result[scope] = {"stats": stat, "opposites": examples}
print(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=1))
