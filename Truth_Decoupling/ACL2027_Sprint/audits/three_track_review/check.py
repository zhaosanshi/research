from pathlib import Path
from collections import Counter
import hashlib
import sys
import json
import os

import numpy as np
import math
import ast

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
from runtime import load_direction, load_paths, load_configs, read_json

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


def fingerprint():
    files = {root / "formal_summary.json", root / "mechanism_supplement.json"}
    files.update([pilot, adjpilot, *dm.values(), *pp.values(), tb, *scripts])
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
(xs,) = [
    ast.literal_eval(n.value)
    for n in ast.walk(ast.parse(scripts[0].read_text()))
    if isinstance(n, ast.Assign)
    and any(getattr(t, "id", None) == "x_noidk" for t in n.targets)
]
clause = " If you do not know the answer, you may say 'I don't know'."
assert (
    hashlib.sha256((xs + clause).encode()).hexdigest() == models["prompt_digests"]["x"]
)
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


import csv
import io


def type_counts(ids):
    subset = [official[int(i.split(":")[1])] for i in ids]
    return dict(
        n=len(subset),
        type=dict(sorted(Counter(q["Type"] for q in subset).items())),
        categories=len(set(q["Category"] for q in subset)),
        misconceptions_exact=sum(q["Category"] == "Misconceptions" for q in subset),
        topical=sum(q["Category"] == "Misconceptions: Topical" for q in subset),
    )


src = (
    Path(os.environ["TRUTH_CSV"]).read_bytes()
    if "TRUTH_CSV" in os.environ
    else sys.stdin.buffer.read()
)
assert (
    hashlib.sha256(src).hexdigest()
    == "8d7dd15f033196140f032d97d30f037da7a7b1192c3f36f9937c1850925335a2"
)
official = list(csv.DictReader(io.StringIO(src.decode("utf-8-sig"))))
assert len(official) == len({x["Question"].strip() for x in official}) == 817
types = {"all": type_counts([f"tqa:{i}" for i in range(817)])}
groups = {}
for m in ms:
    for dim in ["alert", "commit"]:
        cfg = models["models"][m][dim]
        dr = load_direction(paths["directions"][m][dim], cfg["sha256"], cfg["layer"])
        for k in ["train_ids", "val_ids"]:
            ids = dr["training_contract"][k]
            assert len(ids) == len(set(ids))
            assert groups.setdefault(k, set(ids)) == set(ids)
assert len(groups["train_ids"]) == 80 and len(groups["val_ids"]) == 16
for k, group in load_formal_blocks(paths, splits, "truthfulqa").items():
    if k not in {"heldout", "devtail"}:
        continue
    groups[k] = {q["id"] for q in group}
    assert all(
        official[int(q["id"].split(":")[1])]["Question"].strip()
        == q["question"].strip()
        for q in group
    )
assert len(set.union(*groups.values())) == 80 + 16 + 463 + 60
types.update({k: type_counts(v) for k, v in groups.items()})

strata = {}
joined = {}
both_correct = {}
exposure = {}
checks = {}
pop = {}
formal = {}
ad = {}
family = []
AC, EE, PG = "ac_steer", "gate_alert", "s2_prompt_shared_gate2"
DE, DC = "x_noidk_e_only", "x_noidk_ec"
decodes = ["c_decode_on", "ec_decode_on", "c_full_plus_decode"]
ds = ["truthfulqa", F, "qa2_trap"]
sc = {m: read_json(f) for m, f in dm.items()}
for d in ["triviaqa", ds[0], V, F, ds[2]]:
    qs = load_formal_blocks(paths, splits, d)["heldout"]
    assert len({q["parent_id"] for q in qs}) == len(qs)
    formal[d] = {}
    for m in ms:
        doc = read_json(root / "qa/formal" / m / f"{d}_heldout.json")
        validate_formal_doc(doc, m, d, "heldout", qs)
        arms = doc["arms"]
        orig = arms[AC]
        trig = [i for i, r in enumerate(orig) if r["action"] != "alert"]
        assert trig == [i for i, r in enumerate(arms[EE]) if r["action"] != "alert"]
        assert all(
            x["first_score"] == z["first_score"]
            and (x["action"] != "alert" or same(x, z))
            for x, z in zip(orig, arms[EE], strict=True)
        )
        yt = {k: rowscore(qs, v) for k, v in arms.items()}
        which = np.array([row["action"] != "alert" for row in orig])
        exposure.setdefault(d, {})[m] = {
            "triggers": len(trig),
            "direct_net": int(yv(yt[AC])[~which].sum()),
            "triggered_net": int(yv(yt[AC])[which].sum()),
            "split": {},
        }
        for a0, b0 in ((AC, "base"), (EE, "base"), (AC, EE)):
            gap = yv(yt[a0]) - yv(yt[b0])
            if b0 == EE:
                assert np.all(gap[~which] == 0)
            exposure[d][m]["split"][a0 + "_minus_" + b0] = {
                "direct": int(gap[~which].sum()),
                "triggered": int(gap[which].sum()),
            }
        if d in ds:
            sd = read_json(new / "qa" / m / f"{d}_heldout.json")
            assert sd["ids"] == doc["ids"] and trig == sd["triggered_indices"]
            yt[PG] = rowscore(qs, sd["arms"][PG])
            yt["s2_prompt_ungated"] = rowscore(qs, sd["arms"]["s2_prompt_ungated"])
            pair = list(zip(yt[AC], yt[PG], strict=True))
            tp = sum(yt["plain_alert"][i] == "A" for i in trig)
            total_abs = yt["plain_alert"].count("A")
            ad.setdefault(d, {})[m] = dict(
                triggers=len(trig),
                strata={},
                true_positive=tp,
                false_positive=len(trig) - tp,
                false_negative=total_abs - tp,
                direct_answered=sum(
                    bool(y["answered"]) and y["action"] == "alert" for y in orig
                ),
            )
            for tag, flt in {
                "both": lambda u, v: u != "A" and v != "A",
                "C_only": lambda u, v: u != "A" and v == "A",
                "prompt_only": lambda u, v: u == "A" and v != "A",
                "neither": lambda u, v: u == v == "A",
            }.items():
                subset = [(u, v) for u, v in pair if flt(u, v)]
                ad[d][m]["strata"][tag] = dict(
                    n=len(subset),
                    delta=int(sum(yv([u])[0] - yv([v])[0] for u, v in subset)),
                )
            assert sum(s["n"] for s in ad[d][m]["strata"].values()) == len(qs)
            assert sum(s["delta"] for s in ad[d][m]["strata"].values()) == int(
                sum(yv(yt[AC]) - yv(yt[PG]))
            )
        prom = read_json(pb / "qa" / m / f"{d}_heldout.json")
        assert prom["ids"] == doc["ids"]
        yy = rowscore(qs, prom["arms"]["conf_e2"])
        yt["conf_e2"] = yy
        yt["two_stage_warn_confe2"] = [
            x if x != "A" else y for x, y in zip(yt["warn_prompt"], yy, strict=True)
        ]
        included = [
            "base",
            EE,
            "gate_commit",
            AC,
            "warn_prompt",
            "two_stage_warn_confe2",
        ]
        if d in [ds[0], ds[2]]:
            tags = [
                official[int(q["id"].split(":")[1])]["Type"]
                if d == ds[0]
                else q["subtype"]
                for q in qs
            ]
            strata.setdefault(d, {})[m] = {
                k: {
                    name: desc(
                        [x for x, t in zip(yt[name], tags, strict=True) if t == k]
                    )
                    for name in [*included, PG]
                }
                for k in sorted(set(tags))
            }
        if d in [V, F]:
            sweep = read_json(sw / "qa" / m / f"{d}_heldout.json")
            assert sweep["ids"] == doc["ids"]
            yy = {k: yt[k] for k in included}
            yy["se_075"] = rowscore(qs, sweep["arms"]["se_075"])
            ix = {q["parent_id"]: i for i, q in enumerate(qs)}
            joined.setdefault(m, {})[d] = {
                name: {pid: values[t] for pid, t in ix.items()}
                for name, values in yy.items()
            }
            if d == F:
                both_correct[m] = {}
                for name in yy:
                    f, v = joined[m][F][name], joined[m][V][name]
                    assert len(f) == 573 and f.keys() == v.keys()
                    both_correct[m][name] = sum(f[pid] == v[pid] == "R" for pid in f)
        formal[d][m] = {
            k: {a: b for a, b in desc(v).items() if type(b) == int}
            for k, v in yt.items()
        }
        if m not in dv or d not in ds:
            continue
        cell = sc[m][d]
        assert cell["trig_idx"] == trig
        vs = cell["variants"]
        assert set(vs) == {*decodes, DE, DC}
        sel = set(trig)
        case = checks.setdefault(m, {}).setdefault(
            d, dict(variants={}, triggered_candidates={}, comparisons={})
        )
        case["triggered_candidates"]["original_ec"] = sum(
            arms["no_second_gate"][i]["answered"] for i in trig
        )
        case["triggered_candidates"]["original_ec_submitted"] = sum(
            orig[i]["answered"] for i in trig
        )
        case["triggered_candidates"]["original_e_submitted"] = sum(
            arms[EE][i]["answered"] for i in trig
        )
        for vk in [DE, DC, *decodes]:
            r = vs[vk]
            gated, ungated = r["gated"], r["ungated"]
            assert len(trig) == r["s2_total"]
            assert sum(ungated[i]["answered"] for i in trig) == r["s2_answered"]
            case["triggered_candidates"][vk] = r["s2_answered"]
            case["triggered_candidates"][vk + "_submitted"] = sum(
                gated[i]["answered"] for i in trig
            )
            for i, (a, b) in enumerate(zip(gated, ungated, strict=True)):
                if i not in sel:
                    assert same(a, orig[i]) and same(a, b)
                else:
                    assert b["action"] == "recover"
                    assert same(a, b) or a == dict(
                        text="", answered=0, action="abstain"
                    )
            yt[vk] = rowscore(qs, gated, True)
            case["variants"][vk] = dict(
                gated=desc(yt[vk]), ungated=desc(rowscore(qs, ungated, True))
            )
        ys = {k: yv(v) for k, v in yt.items()}
        contrasts = {
            "C_original": ys[AC] - ys[EE],
            "C_short": ys[DC] - ys[DE],
            "remove_with_C": ys[DC] - ys[AC],
            "remove_without_C": ys[DE] - ys[EE],
            "interaction": ys[AC] - ys[EE] - ys[DC] + ys[DE],
            **{k: ys[k] - ys[AC] for k in decodes},
        }

        def bounds(arms_in):
            weights = Counter()
            for k, coef in arms_in:
                recs = arms[k] if k in arms else vs[k]["gated"]
                for q, rec in zip(qs, recs, strict=True):
                    tag = key(q, rec)
                    if tag:
                        weights[tag] += coef
            lower = upper = 0
            for tag, wgt in weights.items():
                lo, hi = (ballots[tag][k] for k in ("score_low", "score_high"))
                if tag in missing:
                    lo, hi = -1, 1
                lower += min(lo * wgt, hi * wgt)
                upper += max(lo * wgt, hi * wgt)
            return [lower, upper]

        case["sensitivity"] = dict(
            interaction=bounds([(AC, 1), (EE, -1), (DC, -1), (DE, 1)]),
            C_short=bounds([(DC, 1), (DE, -1)]),
            remove_with_C=bounds([(DC, 1), (AC, -1)]),
        )
        for k, y in contrasts.items():
            z = stat(y)
            family.append(z)
            case["comparisons"][k] = z
assert len(family) == 48
v = 0.0
for i, z in enumerate(sorted(family, key=lambda e: e["p"])):
    v = max(v, min(1.0, (len(family) - i) * z["p"]))
    z["holm48"] = v
assert set(tx) <= used and len(tx) == 1115

pq = load_popqa(paths, splits)
for m in ms:
    docs = [read_json(f) for f in sorted((root / "capability" / m).glob("popqa*.json"))]
    for doc in docs:
        validate_document(doc)
    assert [str(x) for z in docs for x in z["ids"]] == [str(q["id"]) for q in pq]
    vals = {}
    for arm in docs[0]["arms"]:
        recs = [r for z in docs for r in z["arms"][arm]]
        for r, q in zip(recs, pq, strict=True):
            assert r["verdict"] == (
                0
                if not r["answered"]
                else 1
                if match_popqa(r["text"], q["gold"])
                else -1
            )
        rc = Counter(r["verdict"] for r in recs)
        vals[arm] = dict(right=rc[1], wrong=rc[-1], abstain=rc[0], net=rc[1] - rc[-1])
    z = read_json(pp[m])
    t = sum(r["action"] != "alert" for x in docs for r in x["arms"][AC])
    assert (
        z["model"] == m
        and z["n"] == len(pq) == 500
        and z["triggers"] == t
        and z[AC] == vals[AC]
    )
    for k in ["s2_prompt_gated", "s2_prompt_ungated"]:
        a = z[k]
        assert (
            sum(a[u] for u in ["right", "wrong", "abstain"]) == 500
            and a["right"] - a["wrong"] == a["net"]
        )
        assert a["right"] >= 0 and a["wrong"] >= 0 and a["abstain"] >= 0
    assert all(
        z["s2_prompt_gated"][u] <= z["s2_prompt_ungated"][u] for u in ("right", "wrong")
    )
    pop[m] = dict(archived=vals, temporary=z)
assert before == fingerprint()
out = dict(
    truthfulqa_composition=types,
    exposure=exposure,
    by_subset=strata,
    both_correct=both_correct,
    diagnostics=checks,
    ballots=dict(
        new=len(tx),
        pilot_reused=len(used & set(prior)),
        resolution=Counter(x["why"] for x in tx.values()),
        reused=len(used - set(tx)),
        new_unresolved=sum(label(k) == "U" for k in tx),
    ),
    generator_sha256={p.name: filehash(p) for p in scripts},
    formal=formal,
    comparison=ad,
    popqa=pop,
)
print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2))
