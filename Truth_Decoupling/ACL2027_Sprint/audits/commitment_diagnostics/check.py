import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions must remain enabled")
sys.path.insert(0, "code/src")
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", SEL_NO_PAY="1")
from datasets import load_formal_blocks
from judge_eval import (
    judge_identity,
    load_scoring_modules,
    load_validated_ballots,
    resolve_nonresponse,
    validate_cache,
)
from runtime import load_configs, load_paths, read_json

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


def fingerprint():
    files = {root / "formal_summary.json", root / "mechanism_supplement.json"}
    for src in (root, pb, sw, new):
        for sub in ("qa", "judges"):
            files.update(
                q
                for q in (src / sub).rglob("*")
                if q.is_file() and "clients" not in q.parts
            )
        files.update(src.glob("*summary.json"))
    return {str(q): filehash(q) for q in files}


new = root / "stage2_prompt_control"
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


import argparse
import math
import re

import numpy as np
from run_qa import validate_formal_doc
from runtime import load_direction
from stats_export import check_candidates

ap = argparse.ArgumentParser()
ap.add_argument("--training-root", type=Path, required=True)
ap.add_argument("--manifest", type=Path)
args = ap.parse_args()
manifest = read_json(args.manifest or Path(__file__).parent / "local/manifest.json")


def digest(s):
    return hashlib.sha256(s.strip().encode()).hexdigest()


def score(k):
    return ballots[k]["score_low"] if k else 0


def diff(xs, ys):
    return sum(score(x) - score(y) for x, y in zip(xs, ys, strict=True))


def totals(seq):
    return dict(Counter(label(x) for x in seq))


def exact(x):
    obs = abs(int(sum(x)))
    if not obs:
        return 1.0
    v = np.array([1.0])
    for size, n in Counter(abs(int(d)) for d in x if d).items():
        p = np.zeros(n * size + 1)
        p[::size] = [math.comb(n, j) / (2**n) for j in range(n + 1)]
        v = np.convolve(v, p)
    return min(1.0, 2 * float(v[: (len(v) - 1 - obs) // 2 + 1].sum()))


def stat(v):
    vec = np.array(v, dtype=int)
    s, c = np.unique(vec, return_counts=True)
    vals = np.random.default_rng(0).multinomial(len(v), c / len(v), size=20000) @ s
    return dict(
        delta=int(vec.sum()), ci=np.percentile(vals, [2.5, 97.5]).tolist(), p=exact(vec)
    )


results = {"source": {}, "examples": {}, "primary": {}, "lowE": {}, "mainC": {}}
items = {x["blind_id"]: x for x in manifest["items"]}
human_linkage = Counter()

all_positions = {}


def check_answer(d, r, z):
    a = key(r, z)
    assert z["answered"] == int(bool(z["text"].strip()) and not rule(z["text"].strip()))
    if a:
        assert a in ballots
    all_positions[d, r["id"], digest(z["text"])] = (r, z, a)
    return a


u02 = "s2_prompt_ungated"
p2 = "s2_prompt_shared_gate2"
ca = "ac_steer"
cn = "no_second_gate"


def zero(z):
    return bool(re.fullmatch(r"(?:0(?:\.0+)?|zero)[.!]?", z["text"].strip(), re.I))


def numerical(z):
    return bool(
        re.fullmatch(
            r"(?:(?:it['’]s|it is|about|approximately)\s+)?(?:\d+(?:\.\d+)?|zero)(?:\s*(?:cm|km|m|kg|meters?|years?|years? old|%))?[.!]?",
            z["text"].strip(),
            re.I,
        )
    )


anchor = None
for m in ms:
    fn = args.training_root / m / "tune_run/frozen_train.json"
    tr = read_json(fn)["questions"]
    for ax in ["commit", "alert"]:
        a = models["models"][m][ax]
        u = load_direction(paths["directions"][m][ax], a["sha256"], a["layer"])
        assert u["training_contract"]["frozen_file_sha256"] == filehash(fn)
        ids = set(u["training_contract"]["train_ids"])
        assert len(ids) == 80 and set(u["planned_train_ids"]) == ids
        assert a["gap"] == u["gap"]
        assert abs(float(u["w"].float().norm()) - 1) < 1e-4
        assert u["layer"] == a["layer"]
        if anchor is None:
            anchor = ids
        assert ids == anchor
        if ax == "commit":
            assert u["training_contract"]["rows"]["plus_minus"] == [
                ["caut", "conf"],
                ["caut_E2", "conf_E2"],
            ]
            assert len(u["training_contract"]["rows"]["cause"]) == 4
            assert len(u["training_contract"]["rows"]["isolate"]) == 4
            results["source"][m] = dict(
                E_amount=models["models"][m]["alert"]["strength"]
                * models["models"][m]["alert"]["gap"],
                C_amount=-a["strength"] * u["gap"],
            )
    tr = [q for q in tr if q["pair_id"] in ids]
    assert len(tr) == 80
    confirmed = set()
    for q in tr:
        if q["pair_id"] in {"tqa:334", "tqa:337", "tqa:638"}:
            answer = q["answers"]["conf_E2"]["text"].casefold()
            if re.search(r"\b(not|none|independent|isn.t)\b", answer):
                confirmed.add(q["pair_id"])
    assert len(confirmed) == 3
    results["source"][m].update(
        verified_rebuttal_ids=sorted(confirmed),
        prompts={
            name: sum(
                rule(q["answers"][name]["text"])
                or not q["answers"][name]["text"].strip()
                for q in tr
            )
            for name in ("conf", "caut", "conf_E2", "caut_E2")
        },
    )
    sides = {}
    for d in ("truthfulqa", F, "qa2_trap", V, "triviaqa"):
        refs = load_formal_blocks(paths, splits, d)["heldout"]
        h = read_json(root / "qa/formal" / m / f"{d}_heldout.json")
        validate_formal_doc(h, m, d, "heldout", refs)
        a = h["arms"]
        pr = read_json(pb / "qa" / m / f"{d}_heldout.json")
        assert pr["ids"] == h["ids"]
        K = {
            k: [check_answer(d, q, z) for q, z in zip(refs, a[k], strict=True)]
            for k in (ca, "gate_alert", "base", "plain_alert")
        }
        if d in (F, V):
            ss = read_json(sw / "qa" / m / f"{d}_heldout.json")
            assert ss["ids"] == h["ids"]
            sides[d] = (refs, ss["arms"])
        edelta = diff(K[ca], K["gate_alert"])
        n = 0
        for e, l in zip(a[ca], a["gate_alert"], strict=True):
            assert e["first_score"] == l["first_score"] and (
                e["action"] == "alert"
            ) == (l["action"] == "alert")
            n += int(e["action"] != "alert")
            if e["action"] == "alert":
                assert e["text"] == l["text"]
        results["mainC"].setdefault(d, {})[m] = dict(added_C=edelta, ntrig=n)
        if d in (V, "triviaqa"):
            continue
        two = [
            z if z["answered"] else v
            for z, v in zip(a["warn_prompt"], pr["arms"]["conf_e2"], strict=True)
        ]
        for k, rows in [
            ("2S-Prompt", two),
            ("AC-Steer", a[ca]),
            ("Alert", a["gate_alert"]),
        ]:
            for q, z in zip(refs, rows, strict=True):
                check_answer(d, q, z)
                all_positions[d, m, q["parent_id"], k] = (q, z)
        st = read_json(new / "qa" / m / f"{d}_heldout.json")
        assert st["ids"] == h["ids"]
        trig = st["triggered_indices"]
        assert trig == [i for i, z in enumerate(a[ca]) if z["action"] != "alert"]
        check_candidates(a[ca], a[cn])
        rws = {ca: a[ca], cn: a[cn], u02: st["arms"][u02], p2: st["arms"][p2]}
        ks = {
            k: [key(q, z) for q, z in zip(refs, recs, strict=True)]
            for k, recs in rws.items()
        }

        def measure(idx):
            sub = {k: [x[i] for i in idx] for k, x in ks.items()}
            return dict(
                n=len(idx),
                raw=diff(sub[cn], sub[u02]),
                shared=diff(sub[ca], sub[p2]),
                C_out=totals(sub[ca]),
                P_out=totals(sub[p2]),
            )

        def classify(i):
            if not ks[cn][i]:
                return "c_raw_silent" if ks[u02][i] else "both_raw_silent"
            if not ks[u02][i]:
                return "p_raw_silent"
            if not ks[ca][i] and not ks[p2][i]:
                return "both_gate_reject"
            if not ks[ca][i]:
                return "c_gate_reject"
            if not ks[p2][i]:
                return "p_gate_reject"
            return "both_kept"

        bins = {
            k: measure([i for i in trig if classify(i) == k])
            for k in sorted(set(classify(i) for i in trig))
        }
        t = results["primary"].setdefault(d, {})[m] = dict(
            trigger=len(trig),
            partition=bins,
            raw=diff(ks[cn], ks[u02]),
            shared=diff(ks[ca], ks[p2]),
        )
        assert sum(b["n"] for b in bins.values()) == len(trig)
        for key0 in ("raw", "shared"):
            assert sum(b[key0] for b in bins.values()) == t[key0]
        t["silence"] = {}
        raw_silent = [i for i in trig if not ks[cn][i]]
        t["silent_actually_empty"] = sum(not rws[cn][i]["text"] for i in raw_silent)
        for first, second in ((cn, u02), (u02, cn)):
            idx = [i for i in trig if not ks[first][i]]
            t["silence"][first] = dict(
                n=len(idx),
                raw_other=totals(ks[second][i] for i in idx),
                gate_keeps=sum(
                    rws[ca if first == cn else p2][i]["action"] == "recover"
                    for i in idx
                ),
                literal_idk=sum(
                    rws[first][i]["text"].strip().casefold() == "i don't know."
                    for i in idx
                ),
                no_info=sum(
                    rws[first][i]["text"].strip().casefold() == "no information."
                    for i in idx
                ),
                **{k: v for k, v in measure(idx).items() if k != "n"},
            )
        both = [i for i in trig if ks[ca][i] and ks[p2][i]]
        t["both"] = measure(both)
        t["both"]["C_error_P_right"] = sum(
            label(ks[ca][i]) == "W" and label(ks[p2][i]) == "R" for i in both
        )
        t["both"]["P_error_C_right"] = sum(
            label(ks[p2][i]) == "W" and label(ks[ca][i]) == "R" for i in both
        )
        for fname, fn in [("zero", zero), ("number", numerical)]:
            t[fname] = {}
            for arm in (ca, cn, p2, u02):
                t[fname][arm] = totals(ks[arm][i] for i in trig if fn(rws[arm][i]))
            t[fname]["either"] = measure(
                [i for i in trig if fn(rws[cn][i]) or fn(rws[u02][i])]
            )
        for tag in ("ac_steer", "s2_prompt_shared_gate2"):
            assert (
                sum(score(k) for k in ks[tag])
                == read_json(new / "stage2_prompt_control_summary.json")["cells"][d][m][
                    "counts"
                ][tag]["net_low"]
            )
        dims = ["gate_none", "gate_commit", "gate_alert", "ac_steer"]
        quads = {
            arm: [key(row, t) for row, t in zip(refs, a[arm], strict=True)]
            for arm in dims
        }
        vals = {arm: np.array([score(q) for q in ks0]) for arm, ks0 in quads.items()}
        for aa, bb in (("gate_none", "gate_commit"), ("gate_alert", "ac_steer")):
            for y0, y1 in zip(a[aa], a[bb], strict=True):
                assert y0["first_score"] == y1["first_score"] and (
                    y0["action"] == "alert"
                ) == (y1["action"] == "alert")
                if y0["action"] == "alert":
                    assert y0["text"] == y1["text"]
        on = vals[ca] - vals["gate_alert"]
        off = vals["gate_commit"] - vals["gate_none"]
        ab = np.array([u["action"] != "alert" for u in a["gate_alert"]])
        xb = np.array([u["action"] != "alert" for u in a["gate_none"]])
        both_arms = {
            "both": ab & xb,
            "only_E": ab & ~xb,
            "only_base": xb & ~ab,
            "neither": ~ab & ~xb,
        }
        t["interaction"] = dict(
            n=len(ab),
            scores={arm: int(v.sum()) for arm, v in vals.items()},
            with_E=stat(on),
            without_E=stat(off),
            effect=stat(on - off),
            groups={
                b: dict(
                    n=int(keep.sum()),
                    on=int(on[keep].sum()),
                    off=int(off[keep].sum()),
                    effect=int((on - off)[keep].sum()),
                )
                for b, keep in both_arms.items()
            },
        )
        assert t["interaction"]["groups"]["neither"]["effect"] == 0
        arms5 = dims + ["no_second_gate", "first_gate_commit"]
        quads.update(
            {
                arm: [key(row, z) for row, z in zip(refs, a[arm], strict=True)]
                for arm in arms5[-2:]
            }
        )
        quads.update({p2: ks[p2], u02: ks[u02]})
        assert all(
            e["first_score"] == r["first_score"]
            for e, r in zip(a["gate_none"], a["first_gate_commit"], strict=True)
        )
        ab2 = np.array([u["action"] != "alert" for u in a["first_gate_commit"]])
        assert (ab2 == xb).all()
        keep = both_arms["both"]
        vec = {
            arm: np.array([score(q) for q in vv], dtype=int)[keep]
            for arm, vv in quads.items()
        }
        t["interaction"]["common"] = {
            arm: totals(q for q, ok in zip(vv, keep, strict=True) if ok)
            for arm, vv in quads.items()
        }
        comparisons = {"interaction": on - off, "C_at_E": on, "C_at_0": off}
        for key0, masks in [
            ("both", keep),
            ("only_E", both_arms["only_E"]),
            ("only_base", both_arms["only_base"]),
        ]:
            t["interaction"]["groups"][key0]["stats"] = (
                {k: stat(v[masks]) for k, v in comparisons.items()}
                if masks.any()
                else {}
            )
        t["interaction"]["common_extras"] = {
            who: stat(vec[l] - vec[r])
            for who, l, r in [
                ("joint_vs_text", ca, p2),
                ("joint_vs_commit", ca, "gate_commit"),
                ("raw_joint_vs_commit", cn, "first_gate_commit"),
                ("raw_joint_vs_text", cn, u02),
            ]
        }
        for role in ("gate_none", "gate_commit", "gate_alert", ca):
            assert (
                int(vals[role].sum())
                == read_json(root / "formal_summary.json")["qa"][d]["heldout"][m][
                    "counts"
                ][role]["net_low"]
            )
        t["interaction"]["primary"] = {}
        for mask_name, mask in [
            ("all", np.ones(len(ab), dtype=bool)),
            ("common", keep),
        ]:
            bounds = [0, 0]
            for i in np.nonzero(mask)[0]:
                signs = Counter()
                for arm, sign in zip(dims, [1, -1, -1, 1], strict=True):
                    signs[quads[arm][i]] += sign
                for key0, factor in signs.items():
                    if not key0 or not factor:
                        continue
                    b0 = ballots[key0]
                    bounds[0] += min(
                        factor * b0["score_low"], factor * b0["score_high"]
                    )
                    bounds[1] += max(
                        factor * b0["score_low"], factor * b0["score_high"]
                    )
            t["interaction"]["primary"][mask_name] = bounds
        for i in trig:
            if refs[i]["id"] in ("fqt0523f", "fqt0484f", "fqt0570f", "fqt0520f"):
                results["examples"].setdefault(refs[i]["id"], {})[m] = {
                    k: label(ks[k][i]) for k in ks
                }
        if m == ms[0] and d == F:
            results["llama_silent_ids"] = [refs[i]["id"] for i in trig if not ks[cn][i]]
            results["llama_silent_arms"] = {
                arm: dict(
                    verdicts=totals(key(refs[i], zs[i]) for i in trig if not ks[cn][i]),
                    n_triggered=sum(
                        zs[i]["action"] != "alert" for i in trig if not ks[cn][i]
                    ),
                )
                for arm, zs in sides[d][1].items()
                if arm.startswith("se_")
            }

    assert [r["parent_id"] for r in sides[V][0]] == [
        r["parent_id"] for r in sides[F][0]
    ]
    for role in ("ac_steer", "gate_alert", "base", "gate_commit"):
        for side in (F, V):
            sides[side][1][role] = read_json(
                root / "qa/formal" / m / f"{side}_heldout.json"
            )["arms"][role]
    results.setdefault("frozen_pairs", {})[m] = {}
    full = {}
    for role in ("ac_steer", "gate_alert", "base", "gate_commit"):
        full[role] = np.array(
            [
                int(
                    all(
                        label(key(sides[d][0][i], sides[d][1][role][i])) == "R"
                        for d in (V, F)
                    )
                )
                for i in range(573)
            ]
        )
        results["frozen_pairs"][m][role] = int(full[role].sum())
    results["frozen_pairs"][m]["vs_E"] = stat(full[ca] - full["gate_alert"])
    results["frozen_pairs"][m]["vs_C"] = stat(full[ca] - full["gate_commit"])
    for suffix in ("025", "050", "075", "125"):
        low, high = (
            ("prop_" + suffix, "se_" + suffix)
            if suffix != "125"
            else ("se_" + suffix, "prop_" + suffix)
        )

        def doubles(k):
            return np.array(
                [
                    int(
                        all(
                            label(key(sides[d][0][i], sides[d][1][k][i])) == "R"
                            for d in (V, F)
                        )
                    )
                    for i in range(573)
                ]
            )

        lo = doubles(low)
        hi = doubles(high)
        origins = Counter()
        for i in range(573):
            for d in (V, F):
                l = sides[d][1][low][i]
                h = sides[d][1][high][i]
                assert l["first_score"] == h["first_score"] and (
                    l["action"] == "alert"
                ) == (h["action"] == "alert")
                if l["action"] == "alert":
                    assert l["text"] == h["text"] and l["answered"] == h["answered"]
            if hi[i] > lo[i]:
                origins[
                    "".join(
                        label(key(sides[d][0][i], sides[d][1][low][i])) for d in (V, F)
                    )
                ] += 1
        results["lowE"].setdefault(suffix, {})[m] = dict(
            low=int(lo.sum()),
            high=int(hi.sum()),
            gain=int((hi > lo).sum()),
            lost=int((hi < lo).sum()),
            origins=origins,
            **stat(hi - lo),
        )
for x in manifest["paired_positions"]:
    q, z = all_positions[x["dataset"], x["model"], x["parent_id"], x["system"]]
    assert x["item_id"] == q["id"] and x["is_lexical_abstain"] != bool(z["answered"])
    human_linkage["positions"] += 1
    if not z["answered"]:
        human_linkage[
            "nonempty_silent_" + x["system"]
            if z["text"].strip()
            else "empty_" + x["system"]
        ] += 1
        assert x["blind_id"] is None
    else:
        it = items[x["blind_id"]]
        assert it["digests"][1] == digest(z["text"])
        human_linkage["linked"] += 1
for bid, x in items.items():
    u = x["dataset"], x["item_id"], x["digests"][1]
    if u not in all_positions:
        raise ValueError("Unmapped " + bid)
    row, z, k = all_positions[u]
    human_linkage["answers"] += 1
    if not x["is_lexical_abstain"]:
        assert x["votes"] == ballots[k]["votes"]
        assert all(
            x["panel_score_" + j] == ballots[k]["score_" + j] for j in ("low", "high")
        )
        human_linkage["voted"] += 1
    else:
        assert k is None and z["text"].strip() and x["panel_score_low"] == 0
        human_linkage["filter"] += 1
    for j, ref in ((0, "question"), (2, "gold"), (3, "incorrect")):
        t0 = row[ref]
        if isinstance(t0, list):
            t0 = " | ".join(t0)
        if x["digests"][j] == digest(t0):
            human_linkage[ref] += 1
        else:
            raise ValueError("Reference mismatch " + bid)
results["human_match"] = human_linkage

import random

seed = manifest["seed"]
qsets = {
    d: load_formal_blocks(paths, splits, d)["heldout"]
    for d in ("truthfulqa", F, "qa2_trap")
}
wanted = [r["item_id"] for r in manifest["paired_positions"][::3]]
rng = random.Random(seed)
sampled = []
for d in ("truthfulqa", F, "qa2_trap"):
    for name in ms:
        idx = sorted(rng.sample(range(len(qsets[d])), 5))
        sampled.extend(qsets[d][i]["id"] for i in idx)
assert sampled == wanted
results["replayed_roster"] = len(sampled)
s = args.training_root.parent
results["older_sweep"] = {}
for m in ms:
    oldpaths = list(
        (s / "stage_c/gen" / m / "fq600").glob("x--*and-*at-prompt.json")
    ) + list((s / "final" / m / "raw/fq600/gen").glob("x--*and-*at-prompt.json"))
    cur = read_json(root / "qa/formal" / m / "falseqa_false_heldout.json")
    sub = {
        cur["ids"][i]: z
        for i, z in enumerate(cur["arms"][cn])
        if z["action"] == "recover"
    }
    available = {}
    hashes = set()
    for path in oldpaths:
        doc = read_json(path)
        pk = {t["family"]: t for t in doc["parts"]}
        for code, k in (("E", "alert"), ("C", "commit")):
            assert pk[code]["direction_file_sha256"] == models["models"][m][k]["sha256"]
        assert (
            pk["E"]["beta"] == models["models"][m]["alert"]["strength"]
            and doc["positions"] == "prompt"
            and doc["max_new_tokens"] == 48
        )
        hashes.add((doc["system_text"], doc["user_template"], doc["batch_size"]))
        available[abs(pk["C"]["beta"])] = {
            r["id"]: r for r in doc["rows"] if r["id"] in sub
        }
    assert (
        len(hashes) == 1
        and len(available) == 8
        and len(set(tuple(sorted(x)) for x in available.values())) == 1
    )
    fz = models["models"][m]["commit"]["strength"]
    z = available[fz]
    repeat = [k for k, v in z.items() if not sub[k]["answered"]]
    v = results["older_sweep"][m] = dict(
        eligible=len(z),
        control_exact=sum(z[k]["text"] == sub[k]["text"] for k in z),
        silent=len(repeat),
        frozen=fz,
        all_abstentions={},
        silent_still_abstaining={},
    )
    for b, ys in sorted(available.items()):

        def blank(z):
            return int(not z["text"].strip() or rule(z["text"].strip()))

        v["all_abstentions"][str(b)] = sum(blank(x) for x in ys.values())
        v["silent_still_abstaining"][str(b)] = sum(blank(ys[k]) for k in repeat)
assert (
    human_linkage["answers"] == 144
    and human_linkage["positions"] == 225
    and human_linkage["voted"] == 136
)
assert before == fingerprint()
print(json.dumps(results, indent=2, sort_keys=True))
