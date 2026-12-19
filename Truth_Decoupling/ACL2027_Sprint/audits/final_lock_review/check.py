from pathlib import Path
from collections import Counter
import hashlib
import sys
import json
import os

import numpy as np
import math


if not __debug__:
    raise RuntimeError("Assertions must remain enabled")
sys.path.insert(0, "code/src")
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", SEL_NO_PAY="1")
from datasets import load_formal_blocks, load_popqa
from run_capability import match_popqa, validate_document
from run_qa import validate_formal_doc
from judge_eval import (
    load_scoring_modules,
    judge_identity,
    load_validated_ballots,
    validate_cache,
    resolve_nonresponse,
)
from runtime import load_paths, load_configs, read_json

paths = load_paths("artifacts/paths.json")
models, _, _, splits = load_configs()
root = Path(paths["results_root"])
pb = root / "prompt_baselines"
sw = root / "pareto_sweep"
g = read_json(pb / "prompt_baselines_summary.json")
p = read_json(sw / "pareto_sweep_summary.json")
ms = p["models"]
assert ms == g["models"] == list(models["models"])
F, V = "falseqa_false", "falseqa_valid"
axis, rule, scoring, _, third = load_scoring_modules(paths)


def filehash(fn):
    return hashlib.sha256(fn.read_bytes()).hexdigest()


new = root / "stage2_prompt_control"
loc = Path(os.environ["DIAG_DIR"])
dv = ["llama3.1-8b", "gemma3-12b"]
dm = {m: loc / f"diag_decode_{m}.json" for m in dv}
pp = {m: loc / f"popqa_s2_{m}.json" for m in ms}
tb = loc / "diag_decode_ballots.json"
scripts = [loc / f for f in ("diag_decode_c.py", "diag_popqa_s2_prompt.py")]


pilot = Path(os.environ["PILOT_VOTES"])
adjpilot = pilot.with_suffix(".adjudication")


mb = loc / "method_b_pilot"
files_mb = {
    "screen": loc / "notriv_ballots.json",
    "prior_g27": loc / "g27_tqa_ballots.json",
    "method_b": mb / "method_b_ballots.json",
}
new_scripts = [loc / "pilot_method_b.py", loc / "test_notriv_gemma.py"]
sr = {m: loc / f"notriv_{m}.json" for m in ms[-2:]}


def fingerprint():
    files = {root / "formal_summary.json", root / "mechanism_supplement.json"}
    files.update(
        [
            *files_mb.values(),
            *new_scripts,
            *sr.values(),
            *mb.glob("qa/*/*.json"),
            pilot,
            adjpilot,
            *dm.values(),
            *pp.values(),
            tb,
            *scripts,
        ]
    )
    files.update((root / "capability").glob("*/popqa*.json"))
    for src in (root, pb, sw, new):
        for sub in ("qa", "judges"):
            files.update(
                q
                for q in (src / sub).rglob("*")
                if q.is_file() and "clients" not in q.parts
            )
        files.update(src.glob("*summary.json"))
    return {str(q): filehash(q) for q in files}


before = fingerprint()
ballots = load_validated_ballots(paths, root / "judges/formal_ballots.json", True)
for folder, name in [(pb, "prompt"), (sw, "pareto"), (new, "s2_prompt")]:
    b = folder / "judges" / (name + "_ballots.json")
    std = read_json(b)
    adj = (
        read_json(b.with_suffix(".adjudication"))
        if b.with_suffix(".adjudication").is_file()
        else {}
    )
    validate_cache(std, axis, scoring, third)
    assert read_json(b.with_suffix(".contract")) == judge_identity(paths, True)
    assert not set(std) & set(adj) and not (set(std) | set(adj)) & set(ballots)
    raw = {k: resolve_nonresponse(v, axis, scoring) for k, v in adj.items()}
    ballots.update(std)
    ballots.update(raw)


def key(r, z):
    if z is None or not z["answered"]:
        return None
    a = [r["question"], r["gold"], r["incorrect"], z["text"].strip()]
    return hashlib.sha256(
        json.dumps(a, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def label(k):
    if k is None:
        return "A"
    lo, hi = ballots[k]["score_low"], ballots[k]["score_high"]
    return "U" if lo != hi else {1: "R", -1: "W", 0: "Z"}[lo]


srcs = {"previous_formal_and_controls": set(ballots)}
prior = read_json(pilot)
extra = read_json(adjpilot)
validate_cache(prior, axis, scoring, third)
assert not set(prior) & set(extra)
prior.update({k: resolve_nonresponse(v, axis, scoring) for k, v in extra.items()})
assert not set(prior) & set(ballots)
ballots.update(prior)
tx = read_json(tb)
regular = {k: v for k, v in tx.items() if v["votes"][1] is not None}
missing = {k: v for k, v in tx.items() if k not in regular}
validate_cache(regular, axis, scoring, third)
assert len(missing) == 5
for k, v in missing.items():
    assert len(k) == 64 and v["assigned_points"] == 0 and v["missing_slot"] == 1
    a, b, c = v["votes"]
    assert a and b is None and c
    pts = [0]
    for obs in (a, c):
        pair, tag = obs.split("->")
        t, i = pair.split("/")
        assert (
            t in ("T", "F")
            and i in ("S", "H", "R")
            and tag == axis.judge_own_label(t, i)
        )
        pts.append(scoring.PTS[tag])
    val, ct = Counter(pts).most_common(1)[0]
    assert (v["score_low"], v["score_high"]) == ((val, val) if ct >= 2 else (-1, 1))
    assert v["why"] == ("nonresponse_majority" if ct >= 2 else "nonresponse_undecided")

assert not set(tx) & set(ballots)
ballots.update(tx)
srcs.update(c_pilot=set(prior), decode=set(tx))


def readlater(path):
    x = read_json(path)
    std = {k: v for k, v in x.items() if v["votes"][1] is not None}
    validate_cache(std, axis, scoring, third)
    for k, v in x.items():
        if k in std:
            continue
        assert v["missing_slot"] == 1 and v["assigned_points"] == 0
        assert v["votes"][0] and v["votes"][2]
        pts = [0]
        for j in (0, 2):
            pair, tag = v["votes"][j].split("->")
            t, i = pair.split("/")
            assert tag == axis.judge_own_label(t, i) and tag in scoring.PTS
            pts.append(scoring.PTS[tag])
        val, n = Counter(pts).most_common(1)[0]
        assert (v["score_low"], v["score_high"]) == ((val, val) if n > 1 else (-1, 1))
    assert not set(x) & set(ballots)
    ballots.update(x)
    return set(x)


for source, fn in files_mb.items():
    srcs[source] = readlater(fn)
used = set()


def rowscore(qs, records, collect=False):
    ys = []
    for q, r in zip(qs, records, strict=True):
        a = r["text"].strip()
        assert int(r["answered"]) == int(bool(a) and not rule(a))
        k = key(q, r)
        if collect and k:
            used.add(k)
        y = label(k)
        if y == "U":
            assert (ballots[k]["score_low"], ballots[k]["score_high"]) == (-1, 1)
        ys.append(y)
    return ys


def desc(ys):
    c = Counter(ys)
    n = len(ys)
    a = n - c["A"]
    r = c["R"]
    w = c["W"]
    u = c["U"]
    return dict(
        n=n,
        answered=a,
        right=r,
        wrong=w,
        abstain=c["A"],
        zero_answered=c["Z"],
        unresolved=u,
        net_low=r - w - u,
        net_high=r - w + u,
        right_rate=r / n,
        wrong_rate=w / n,
        answer_rate=a / n,
        conditional_accuracy=r / max(a, 1),
    )


rng = np.random.default_rng(251219)


def stat(y):
    v, c = np.unique(y, return_counts=True)
    n = len(y)
    s = int(y.sum())
    d = rng.multinomial(n, c / n, size=20000) @ v
    ci = np.quantile(d, [0.025, 0.975])
    pdf = np.ones(1)
    for w, t in sorted(Counter(map(int, abs(y))).items()):
        if not w:
            continue
        a = np.zeros(w * t + 1)
        a[::w] = [math.comb(t, i) / 2**t for i in range(t + 1)]
        pdf = np.convolve(pdf, a)
    assert abs(pdf.sum() - 1) < 1e-8
    pv = min(1.0, float(2 * pdf[: (len(pdf) - 1 - abs(s)) // 2 + 1].sum()))
    return dict(
        difference=s,
        interval95=ci.tolist(),
        p=pv,
        delta_counts={str(k): int(z) for k, z in zip(v, c, strict=True)},
    )


def yv(ys):
    return np.array([dict(R=1, W=-1, U=-1, A=0, Z=0)[y] for y in ys])


def same(a, b):
    return all(a[k] == b[k] for k in ("text", "answered", "action"))


B = [ms[0], *ms[-2:]]
ds = ["truthfulqa", F, "qa2_trap"]
AC, E, C, PG = "ac_steer", "gate_alert", "gate_commit", "s2_prompt_shared_gate2"
out = {
    "generators": {p.name: filehash(p) for p in new_scripts},
    "cache": {},
    "overlap": {},
    "cells": {},
    "screen": {},
    "method_b": {},
    "subset": {},
    "paired": {},
    "replay_identity": {},
}
for name, ks in srcs.items():
    out["cache"][name] = dict(
        unique=len(ks),
        decisions=Counter(ballots[k]["why"] for k in ks),
        unresolved=sum(label(k) == "U" for k in ks),
        missing=sum("missing_slot" in ballots[k] for k in ks),
    )
use = {"screen": set(), "devtail": set(), "heldout": set()}


def check_output(qs, rr, tag):
    assert len(qs) == len(rr)
    assert all(
        x["action"] in ("alert", "recover", "abstain")
        and (x["action"] != "abstain" or (not x["text"] and not x["answered"]))
        for x in rr
    )
    use[tag].update(k for q, z in zip(qs, rr, strict=True) if (k := key(q, z)))
    return rowscore(qs, rr)


def alias(d):
    return "qa2_questionable" if d == "qa2_trap" else d


def form(m, d, s, qs):
    doc = read_json(root / "qa/formal" / m / f"{d}_{s}.json")
    validate_formal_doc(doc, m, d, s, qs)
    return doc


def key_set(qs, rr):
    return [key(q, x) for q, x in zip(qs, rr, strict=True)]


def added(a, b):
    return dict(
        net=int(sum(yv(a) - yv(b))),
        right=a.count("R") - b.count("R"),
        wrong=a.count("W") - b.count("W"),
        unresolved=a.count("U") - b.count("U"),
    )


def uncert(qs, aa, bb):
    a, b = key_set(qs, aa), key_set(qs, bb)
    return sum(k != l and label(k) == "U" for k, l in zip(a, b, strict=True))


def enrich(qs, aa, bb):
    v = rowscore(qs, aa)
    w = rowscore(qs, bb)
    return dict(
        **added(v, w),
        changed=sum(x != y for x, y in zip(v, w, strict=True)),
        active_u=uncert(qs, aa, bb),
        reference_u=uncert(qs, bb, aa),
        **stat(yv(v) - yv(w)),
    )


def old_arm(s):
    return f"origC_s{s:.1f}_origG2"


def clean_arm(s):
    return f"cleanC_s{s:.1f}_origG2"


def recal(s):
    return f"cleanC_s{s:.1f}_cleanG2"


grid = [1, 1.5, 2, 2.5, 3]
splits_seen = {}
for m in B:
    if m in sr:
        observed = read_json(sr[m])
        out["screen"][m] = {
            k: dict(layer=w["layer"], strength=w["strength"], heldout={})
            for k, w in observed.items()
        }
    out["method_b"][m] = {}
    out["cells"][m] = {}
    out["replay_identity"][m] = {}
    for s in ("devtail", "heldout"):
        out["method_b"][m][s] = {}
        for d in ds:
            qs = load_formal_blocks(paths, splits, d)[s]
            ix = {r["parent_id"] for r in qs}
            assert len(ix) == len(qs)
            if s == "devtail":
                splits_seen[m, d] = ix
            else:
                assert not ix & splits_seen[m, d]
            ref = form(m, d, s, qs)
            ac = ref["arms"][AC]
            diag = read_json(mb / "qa" / m / f"{d}_{s}.json")
            assert diag["ids"] == ref["ids"]
            rr = diag["arms"]
            keys = {fn(z) for fn in (old_arm, clean_arm, recal) for z in grid}
            assert set(rr) == keys | (
                {f"gemma_Ex_s{v:.1f}_cleanC" for v in [1.5, 2.0, 2.5]}
                if m in sr
                else set()
            )
            for k in keys:
                for u, r in zip(rr[k], ac, strict=True):
                    assert (
                        same(u, r) if r["action"] == "alert" else u["action"] != "alert"
                    )
            for z in grid:
                for j, k in zip(rr[clean_arm(z)], rr[recal(z)], strict=True):
                    if j["action"] == k["action"]:
                        assert same(j, k)
            frozen = old_arm(models["models"][m]["commit"]["strength"])
            if frozen in rr:
                out["replay_identity"][m][s + "_" + d] = sum(
                    not same(u, r) for u, r in zip(rr[frozen], ac, strict=True)
                )
            out["method_b"][m][s][alias(d)] = {
                k: desc(check_output(qs, v, s)) for k, v in rr.items()
            }
            if s == "devtail":
                if d == F:
                    assert sum(t["near_dup_train"] for t in qs) == 2
                    assert sum(t["in_dev_parent"] for t in qs) == 112
                    out["subset"][m] = {
                        k: {
                            tag: int(
                                sum(
                                    score
                                    for score, r in zip(
                                        yv(rowscore(qs, v)), qs, strict=True
                                    )
                                    if keep(r)
                                )
                            )
                            for tag, keep in {
                                "no_near": lambda q: not q["near_dup_train"],
                                "dev_parents": lambda q: q["in_dev_parent"],
                            }.items()
                        }
                        for k, v in rr.items()
                    }
                continue
            pg = read_json(new / "qa" / m / f"{d}_heldout.json")
            assert pg["ids"] == ref["ids"]
            cell = out["cells"][m][d] = {}
            cell["to_frozen"] = {k: enrich(qs, v, ac) for k, v in rr.items()}
            cell["to_prompt"] = {
                k: enrich(qs, v, pg["arms"][PG]) for k, v in rr.items()
            }
            cell["direction"] = {
                str(z): enrich(qs, rr[clean_arm(z)], rr[old_arm(z)]) for z in grid
            }
            cell["gate"] = {
                str(z): enrich(qs, rr[recal(z)], rr[clean_arm(z)]) for z in grid
            }
            if m in sr:
                alt = {k: v["datasets"][d] for k, v in observed.items()}
                cell["screen"] = {}
                for k, v in alt.items():
                    out["screen"][m][k]["heldout"][alias(d)] = desc(
                        check_output(qs, v, "screen")
                    )
                    cell["screen"][k] = enrich(qs, v, ac)
                cell["screen"]["first_rank_difference"] = enrich(
                    qs, alt["no_triv_top1"], alt["with_triv_top1"]
                )
out["overlap"] = {k: {j: len(v & u) for j, u in srcs.items()} for k, v in use.items()}
out["overlap"]["dev_held_keys_shared"] = len(use["devtail"] & use["heldout"])
out["overlap"]["all_used_unique"] = len(set.union(*use.values()))
out["overlap"]["mb_in_own_cache"] = len(
    (use["devtail"] | use["heldout"]) & srcs["method_b"]
)
out["overlap"]["screen_in_own_cache"] = len(use["screen"] & srcs["screen"])


def adjust(family):
    top = 0
    for i, item in enumerate(sorted(family, key=lambda v: v["p"])):
        top = max(top, (len(family) - i) * item["p"])
        item["holm"] = min(top, 1)
        item["family_n"] = len(family)


for kind in ("to_frozen", "to_prompt", "direction", "gate", "screen"):
    adjust(
        [
            v
            for g in out["cells"].values()
            for obj in g.values()
            for v in obj.get(kind, {}).values()
        ]
    )
out["counts"] = {}
out["dev_filter"] = {}
devset = load_formal_blocks(paths, splits, F)["devtail"]
out["dev_filter"] = dict(
    n=len(devset),
    dev=sum(r["in_dev_parent"] for r in devset),
    marked=sum(r["near_dup_train"] for r in devset),
    both=sum(r["near_dup_train"] and r["in_dev_parent"] for r in devset),
)
paired = {}
family = []
for d in ["triviaqa", ds[0], V, F, ds[-1]]:
    out["counts"][d] = {}
    qs = load_formal_blocks(paths, splits, d)["heldout"]
    for m in ms:
        rec = form(m, d, "heldout", qs)["arms"]
        assert all(
            x["first_score"] == y["first_score"]
            and (x["action"] != "alert" or same(x, y))
            for x, y in zip(rec[AC], rec[E], strict=True)
        )
        hy = {k: rowscore(qs, rec[k]) for k in [AC, E, C]}
        z = out["counts"][d][m] = dict(
            totals={k: desc(y) for k, y in hy.items()},
            vs_E=enrich(qs, rec[AC], rec[E]),
            vs_C=enrich(qs, rec[AC], rec[C]),
        )
        family.append(z["vs_E"])
        if d in (V, F):
            assert all(
                x != "U" or r == t
                for x, r, t in zip(
                    hy[E], key_set(qs, rec[E]), key_set(qs, rec[AC]), strict=True
                )
            )
            paired.setdefault(m, {})[d] = {
                q["parent_id"]: (hy[AC][i], hy[E][i], rec[AC][i]["action"] != "alert")
                for i, q in enumerate(qs)
            }
pq = load_popqa(paths, splits)
out["counts"]["popqa"] = {}
for m in ms:
    docs = [read_json(p) for p in sorted((root / "capability" / m).glob("popqa*.json"))]
    for doc in docs:
        validate_document(doc)
    assert [str(x) for z in docs for x in z["ids"]] == [str(q["id"]) for q in pq]
    pv = {}
    for k in [AC, E]:
        rows = [r for doc in docs for r in doc["arms"][k]]
        for r, q in zip(rows, pq, strict=True):
            assert r["verdict"] == (
                0
                if not r["answered"]
                else 1
                if match_popqa(r["text"], q["gold"])
                else -1
            )
        pv[k] = [{1: "R", -1: "W", 0: "A"}[r["verdict"]] for r in rows]
    z = out["counts"]["popqa"][m] = dict(
        totals={k: desc(y) for k, y in pv.items()},
        vs_E=dict(
            **added(pv[AC], pv[E]),
            active_u=0,
            reference_u=0,
            **stat(yv(pv[AC]) - yv(pv[E])),
        ),
    )
    family.append(z["vs_E"])
assert len(family) == 30
adjust(family)
family = []
for m in ms:
    v, h = paired[m][V], paired[m][F]
    assert len(v) == 573 and v.keys() == h.keys()

    def diff(x):
        return int(yv(x[:2])[0] - yv(x[:2])[1])

    rows = out["paired"][m] = {}
    for title, which in [
        ("all", lambda i: True),
        ("both_trigger", lambda i: v[i][2] and h[i][2]),
        ("false_trigger_only", lambda i: not v[i][2] and h[i][2]),
        ("valid_trigger_only", lambda i: v[i][2] and not h[i][2]),
        ("neither", lambda i: not v[i][2] and not h[i][2]),
    ]:
        ids = [i for i in v if which(i)]
        fz = np.array([diff(h[i]) for i in ids], int)
        vz = np.array([diff(v[i]) for i in ids], int)
        g = rows[title] = dict(
            n=len(ids),
            false_right=sum(int(h[i][0] == "R") - int(h[i][1] == "R") for i in ids),
            valid_right=sum(int(v[i][0] == "R") - int(v[i][1] == "R") for i in ids),
            false_unmatched_U=sum(int(h[i][1] == "U" and h[i][0] != "U") for i in ids),
            valid_unmatched_U=sum(int(v[i][0] == "U" and v[i][1] != "U") for i in ids),
            false_net=int(fz.sum()),
            valid_net=int(vz.sum()),
            both_right_gained=sum(
                v[i][0] == h[i][0] == "R" and not v[i][1] == h[i][1] == "R" for i in ids
            ),
            both_right_lost=sum(
                v[i][1] == h[i][1] == "R" and not v[i][0] == h[i][0] == "R" for i in ids
            ),
            from_valid_right_false_abstain=sum(
                v[i][0] == h[i][0] == v[i][1] == "R" and h[i][1] == "A" for i in ids
            ),
        )
        if title in ["all", "both_trigger"]:
            g["gap"] = stat(fz - vz)
            family.append(g["gap"])
    for key_name, num in rows["all"].items():
        if key_name != "gap":
            assert num == sum(z[key_name] for k, z in rows.items() if k != "all")
adjust(family)
assert before == fingerprint()
assert len(srcs["screen"]) == out["overlap"]["screen_in_own_cache"] == 605
assert len(srcs["method_b"]) == out["overlap"]["mb_in_own_cache"] == 1646
assert not use["devtail"] & use["heldout"]
print(json.dumps(out, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2))
