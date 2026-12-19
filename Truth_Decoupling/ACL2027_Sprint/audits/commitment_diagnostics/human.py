import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
r = Path("results")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(s):
    return hashlib.sha256(s.strip().encode()).hexdigest()


m = read(r / "human_validation_metadata.json")
f = read(r / "human_validation_summary.json")
with (r / "human_validation_blind_audit.csv").open(
    encoding="utf-8-sig", newline=""
) as fh:
    rows = list(csv.DictReader(fh))
items = {a["blind_id"]: a for a in m["items"]}
raw = {a["blind_id"]: a for a in rows}
assert len(items) == len(m["items"]) == len(rows) == len(raw) == 144 and set(
    items
) == set(raw)
assert len(set((a["question"], a["model_response"]) for a in rows)) == 144
human = {k: int(x["human_score"]) for k, x in raw.items()}
panel = {k: x["panel_score_low"] for k, x in items.items()}
assert set(human.values()) == set(panel.values()) == {-1, 0, 1}
out = {}
for k, i in items.items():
    for field in ("stratum", "dataset", "item_id"):
        assert raw[k][field] == i[field]
    assert int(raw[k]["is_lexical_abstain"]) == i["is_lexical_abstain"]
    assert int(raw[k]["panel_score_low"]) == i["panel_score_low"]
    i["digests"] = [
        digest(raw[k][name])
        for name in [
            "question",
            "model_response",
            "gold_references",
            "incorrect_references",
        ]
    ]
(folder / "local").mkdir(exist_ok=True)
(folder / "local/manifest.json").write_text(json.dumps(m))
mapping = defaultdict(dict)
for z in m["paired_positions"]:
    uid = tuple(z[k] for k in ("dataset", "model", "parent_id"))
    h = z["blind_id"]
    assert z["system"] not in mapping[uid]
    if h:
        assert (
            not z["is_lexical_abstain"]
            and items[h]["stratum"] == "random_paired"
            and items[h]["item_id"] == z["item_id"]
            and items[h]["dataset"] == z["dataset"]
        )
    else:
        assert z["is_lexical_abstain"]
    mapping[uid][z["system"]] = h
systems = ["AC-Steer", "2S-Prompt", "Alert"]
assert all(set(t) == set(systems) for t in mapping.values())
assert len(mapping) == 75 and set(Counter(k[:2] for k in mapping).values()) == {5}


def stats(ids, values):
    n = len(ids)
    hit = sum(human[i] == values[i] for i in ids)
    expect = sum(
        sum(human[i] == l for i in ids) * sum(values[i] == l for i in ids)
        for l in (-1, 0, 1)
    )
    k = (n * hit - expect) / (n * n - expect)
    pos = [i for i in ids if values[i] == 1]
    fp = sum(human[i] != 1 for i in pos)
    cm = {
        f"human_{l}": {
            f"judge_{q}": sum((human[i], values[i]) == (l, q) for i in ids)
            for q in (-1, 0, 1)
        }
        for l in (-1, 0, 1)
    }
    return dict(
        n=n,
        agree=hit,
        cohens_kappa=round(k, 6),
        exact_agreement=round(hit / n, 6),
        confusion_matrix=cm,
        judge_plus1_count=len(pos),
        judge_plus1_rejected_by_human=fp,
        judge_plus1_precision_vs_human=round(1 - fp / len(pos), 6),
    )


rnd = {i for i, x in items.items() if x["stratum"] == "random_paired"}
assert rnd == {v for t in mapping.values() for v in t.values() if v}
lex = {i for i, x in items.items() if x["is_lexical_abstain"]}
unres = {i for i, x in items.items() if x["panel_score_low"] != x["panel_score_high"]}
allsc = set(items) - lex
out["agreement"] = {}
for key, sub in [
    ("all_144", set(items)),
    ("random_paired_114", rnd),
    ("stress_30", set(items) - rnd),
    ("actually_scored", allsc),
    ("resolved", allsc - unres),
    ("resolved_random", rnd - unres),
]:
    st = stats(sub, panel)
    if key in f["panel_vs_human"]:
        assert {k: v for k, v in st.items() if k != "agree"} == f["panel_vs_human"][key]
    out["agreement"][key] = st
P = {"A": 1, "B": -1, "C": 0, "H": 0}
judge = {}
for j, k in enumerate(["gpt-6.2-sol", "claude-opus-5"]):
    u = {}
    for i in allsc:
        z = items[i]["votes"][j]
        if z and z.split("->")[-1] in P:
            u[i] = P[z.split("->")[-1]]
    judge[k] = u
    assert {k: v for k, v in stats(u, u).items() if k != "agree"} == f[
        "individual_primary_judges_vs_human"
    ][k]
both = set.intersection(*(set(i) for i in judge.values()))
for key, sub in [("shared", both), ("shared_random", both & rnd)]:
    out[key] = {}
    for name, v in (judge | {"panel": panel}).items():
        b = sum(human[i] == panel[i] and human[i] != v[i] for i in sub)
        c = sum(human[i] != panel[i] and human[i] == v[i] for i in sub)
        test = min(
            1.0,
            2 * sum(math.comb(b + c, j) for j in range(min(b, c) + 1)) / 2 ** (b + c),
        )
        out[key][name] = dict(
            **stats(sub, v), panel_only=b, individual_only=c, paired_p=test
        )
out["mismatches"] = {
    i: dict(
        human=human[i],
        automatic=panel[i],
        stratum=items[i]["stratum"],
        unresolved=i in unres,
    )
    for i in items
    if panel[i] != human[i]
}
out["distinct_parents"] = len(set((d, r) for d, m, r in mapping))
out["weighted_rows"] = sum(bool(h) for t in mapping.values() for h in t.values())
out["unresolved"] = sorted(unres)
out["lexical"] = {k: human[k] for k in sorted(lex)}
out["paired"] = {}
units = sorted(mapping, key=lambda v: ":".join(v))
sample = np.random.default_rng(0).integers(0, len(units), size=(20000, len(units)))


def ci(x):
    return np.percentile(np.array(x)[sample].sum(axis=1), [2.5, 97.5]).tolist()


def values(s, v):
    return np.array([v.get(mapping[k][s], 0) for k in units])


for sysname in systems:
    hv, pv = values(sysname, human), values(sysname, panel)
    o = f["system_level_paired_75"][sysname]
    assert (sum(hv), sum(pv), ci(pv - hv)) == (
        o["human_net"],
        o["panel_net"],
        o["shift_ci95"],
    )
    out["paired"][sysname] = dict(
        human=int(sum(hv)),
        panel=int(sum(pv)),
        shift=ci(pv - hv),
        imputed=sum(not mapping[k][sysname] for k in units),
    )
for name in systems[1:]:
    ha = values(systems[0], human) - values(name, human)
    pa = values(systems[0], panel) - values(name, panel)
    keep = np.array([bool(mapping[k][systems[0]] and mapping[k][name]) for k in units])
    out[name] = dict(
        n=int(keep.sum()),
        identical=sum(
            bool(v[systems[0]]) and v[systems[0]] == v[name] for v in mapping.values()
        ),
        human=int(sum(ha)),
        automatic=int(sum(pa)),
        bias_ci=ci(pa - ha),
        changed=int((pa != ha).sum()),
        scored_only_human=int(ha[keep].sum()),
        scored_only_auto=int(pa[keep].sum()),
    )
assert (
    out["2S-Prompt"]["bias_ci"]
    == f["differential_bias_ac_minus_2sprompt_75"]["differential_shift_ci95"]
)
(folder / "human.json").write_text(json.dumps(out, sort_keys=True, indent=2) + "\n")
