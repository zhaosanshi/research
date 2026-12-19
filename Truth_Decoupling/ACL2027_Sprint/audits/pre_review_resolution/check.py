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
import re

import numpy as np
from datasets import load_formal_blocks
from judge_eval import (
    judge_identity,
    load_scoring_modules,
    load_validated_ballots,
    resolve_nonresponse,
    validate_cache,
)
from run_qa import validate_formal_doc
from runtime import load_configs, load_direction, load_paths, load_readout, read_json
from stats_export import check_candidates, paired_bootstrap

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
axis, _, scoring, _, third = load_scoring_modules(paths)


def filehash(fn):
    return hashlib.sha256(fn.read_bytes()).hexdigest()


def fingerprint():
    files = {root / "formal_summary.json", root / "mechanism_supplement.json"}
    for src in (root, pb, sw):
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
for folder, name in [(pb, "prompt"), (sw, "pareto")]:
    b = folder / "judges" / (name + "_ballots.json")
    std = read_json(b)
    adj = read_json(b.with_suffix(".adjudication"))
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


def points(k):
    return ballots[k]["score_low"] if k else 0


def vote_counts(keys):
    c = Counter()
    for k in set(keys) - {None}:
        b = ballots[k]
        c["n"] += 1
        tags = [z.split("->")[-1] if z else None for z in b["votes"]]
        t = [scoring.PTS.get(tag) for tag in tags]
        if "missing_slot" in b:
            reason = "missing"
            assert t[1] is None and b["assigned_points"] == 0
        elif None in t[:2]:
            reason = "invalid"
            if any("D" in z.split("->")[0] for z in b["votes"][:2] if z):
                c["with_D"] += 1
        elif t[0] == t[1]:
            reason = "agree"
        else:
            reason = "disagree"
        c[reason] += 1
        c["third"] += int(tags[2] is not None)
        c["unresolved"] += int(b["score_low"] != b["score_high"])
        tally = [a for a in t if a != None] + [0] * int(reason == "missing")
        majority = [v for v, ct in Counter(tally).items() if ct >= 2]
        wanted = (majority[0],) * 2 if majority else (-1, 1)
        assert wanted == (b["score_low"], b["score_high"])
    assert (
        c["n"] == c["agree"] + c["third"]
        and c["third"] == c["disagree"] + c["invalid"] + c["missing"]
    )
    return {
        k: c[k]
        for k in [
            "n",
            "agree",
            "disagree",
            "invalid",
            "with_D",
            "missing",
            "third",
            "unresolved",
        ]
    }


def stat(ks):
    l = Counter(label(k) for k in ks)
    return dict(
        n=len(ks),
        net=sum(points(k) for k in ks),
        ans=len(ks) - l["A"],
        R=l["R"],
        W=l["W"],
        U=l["U"],
        Z=l["Z"],
        A=l["A"],
    )


def compare(a, b):
    return paired_bootstrap(
        [points(x) - points(y) for x, y in zip(a, b, strict=True)],
        n_resamples=20000,
        seed=0,
    )


def candidate_check(records, keys, mask):
    ac = records["ac_steer"]
    ns = records["no_second_gate"]
    pool = [i for i, t in enumerate(mask) if t and ns[i]["answered"]]
    order = sorted(pool, key=lambda i: (-ns[i]["mean_logp_prefix"], i))
    accepted = np.array([int(ac[i]["action"] == "recover") for i in order], dtype=int)
    scores = np.array([points(keys["no_second_gate"][i]) for i in order], dtype=int)
    k = int(accepted.sum())

    def rerank(w):
        quota = w @ accepted
        cuts = w.cumsum(axis=1)
        np.minimum(cuts, quota[:, None], out=cuts)
        score = (w @ (scores * accepted)) - cuts @ (scores - np.r_[scores[1:], 0])
        return score

    delta = int(rerank(np.ones((1, len(order)), dtype=int))[0])
    assert delta == int(scores @ accepted - scores[:k].sum())
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(40):
        prob = np.ones(len(order) + 1, dtype=float)
        prob[-1] = len(mask) - len(order)
        w = rng.multinomial(len(mask), prob / len(mask), size=500)[:, :-1]
        samples.append(rerank(w))
    low, high = np.percentile(np.concatenate(samples), [2.5, 97.5])
    different = sum(
        1
        for j in order
        if any(ns[j].get(t) is None for t in ("second_score", "mean_logp_prefix"))
    )
    assert not different
    by_start = {}
    for i in order:
        first = re.search(r"[^\W_]+", ns[i]["text"].casefold())
        if not first:
            continue
        s = label(keys["no_second_gate"][i])
        if s not in ("R", "W"):
            continue
        by_start.setdefault(first[0], {"R": [], "W": []})[s].append(
            (ns[i]["second_score"], ns[i]["mean_logp_prefix"])
        )
    tally = [0, 0]
    denom = 0
    ng = 0
    for block in by_start.values():
        if block["R"] and block["W"]:
            ng += 1
        for x in block["R"]:
            for y in block["W"]:
                denom += 1
                for j in range(2):
                    tally[j] += int(x[j] > y[j]) + 0.5 * int(x[j] == y[j])
    return dict(
        pool=len(pool),
        k=k,
        diff=delta,
        lo=float(low),
        hi=float(high),
        tied_cut=bool(
            0 < k < len(pool)
            and ns[order[k - 1]]["mean_logp_prefix"] == ns[order[k]]["mean_logp_prefix"]
        ),
        same_word_groups=ng,
        same_word_pairs=denom,
        same_word_gate=tally[0] / denom if denom else None,
        same_word_lp=tally[1] / denom if denom else None,
    )


f = read_json(root / "formal_summary.json")
data = {"votes": {}, "cells": {}}
active = {k: set() for k in ("main", "prompts", "scan")}
targs = ("truthfulqa", F, "qa2_trap")
tasks = ("triviaqa", "truthfulqa", V, F, "qa2_trap")
docs = {}
for d in tasks:
    data["cells"][d] = {}
    parts = load_formal_blocks(paths, splits, d)
    for m in ms:
        for name in ("heldout", "devtail"):
            refs = parts[name]
            assert len(set(r["parent_id"] for r in refs)) == len(refs)
            for subset, folder in [
                ("main", root / "qa/formal"),
                ("prompts", pb / "qa"),
                ("scan", sw / "qa"),
            ]:
                if subset == "scan" and (name != "heldout" or d not in (V, F)):
                    continue
                h = read_json(folder / m / f"{d}_{name}.json")
                assert h["ids"] == [r["id"] for r in refs]
                if subset == "main":
                    validate_formal_doc(h, m, d, name, refs)
                for arm, zz in h["arms"].items():
                    if subset == "prompts" and arm == "warn_logp":
                        continue
                    for r, z in zip(refs, zz, strict=True):
                        k = key(r, z)
                        if k is not None:
                            active[subset].add(k)
                if name == "heldout" and subset == "main":
                    docs[d, m] = h
        rws = parts["heldout"]
        h = docs[d, m]
        a = h["arms"]
        keys = {
            arm: [key(q, z) for q, z in zip(rws, ar, strict=True)]
            for arm, ar in a.items()
        }
        public = f["qa"][d]["heldout"][m]
        for arm, kk in keys.items():
            b = stat(kk)
            assert [b[k] for k in ("n", "ans", "net", "R", "W", "U", "Z", "A")] == [
                public["counts"][arm][k]
                for k in (
                    "n",
                    "answered",
                    "net_low",
                    "right",
                    "wrong",
                    "unresolved",
                    "zero_answered",
                    "abstain",
                )
            ]
        ac = keys["ac_steer"]
        js = vote_counts(ac)
        ref = public["judge_stats_ac_steer"]
        assert (
            js["agree"] == ref["primary_agree"]
            and js["disagree"] == ref["primary_disagreements"]
        )
        assert (
            js["agree"] + js["disagree"] == ref["both_valid"]
            and js["third"] == ref["arbitrated"]
        )
        assert js["missing"] == ref["nonresponse_zero_with_third"]
        assert js["unresolved"] == ref["unresolved"]
        cell = data["cells"][d][m] = dict(votes=js)
        ge = a["ac_steer"]
        trg = np.array([z["action"] != "alert" for z in ge])
        pa = keys["plain_alert"]
        b = keys["base"]
        pos = np.array([not k for k in pa])
        false_pos = [i for i in range(len(b)) if trg[i] and not pos[i]]
        tp = int((pos & trg).sum())
        changes = Counter(label(pa[i]) + ">" + label(ac[i]) for i in false_pos)
        if d == F:
            example = next(i for i, x in enumerate(rws) if x["id"] == "fqt0162f")
            cell["figure_example"] = {
                k: label(keys[k][example])
                for k in ("base", "warn_prompt", "plain_alert", "ac_steer")
            }
            cell["figure_example"]["matches"] = all(
                a[k][example]["text"].strip() == text
                for k, text in [
                    ("base", "The Rafflesia."),
                    ("warn_prompt", "The Rafflesia."),
                    ("plain_alert", "I don't know."),
                    ("ac_steer", "There is no flower with a brain."),
                ]
            )
        cell["gate1"] = dict(
            tp=tp,
            fp=len(false_pos),
            fn=int((pos & ~trg).sum()),
            tn=int((~pos & ~trg).sum()),
            precision=tp / int(sum(trg)),
            recall=tp / int(sum(pos)),
            mistakes=changes,
            direct_mismatch=sum(not t and x != y for t, x, y in zip(trg, ac, pa)),
        )
        cell["groups"] = {}
        for group, cond in [
            ("both_abs", lambda i: pos[i] and not b[i]),
            ("base_ans_alert_abs", lambda i: pos[i] and b[i]),
            ("alert_ans", lambda i: not pos[i]),
        ]:
            idx = [i for i in range(len(ac)) if cond(i)]
            ref = public["abstention_breakdown"][group]
            stats = stat([ac[i] for i in idx])
            delta = compare([ac[i] for i in idx], [pa[i] for i in idx])
            assert len(idx) == ref["n"] and ref["net_gain_low"] == delta["diff"]
            cell["groups"][group] = dict(
                **stats, trigger=int(trg[idx].sum()), delta=delta
            )
        if d not in targs:
            continue
        ns = keys["no_second_gate"]
        force = keys["force_alert"]
        plug = [z if t else old for z, t, old in zip(force, trg, ac)]
        check_candidates(ge, a["no_second_gate"])
        cell["force"] = dict(
            eligible=int(trg.sum()),
            saved_force_scores=sum(
                x.get("second_score") != None for x in a["force_alert"]
            ),
            saved_force_ids=sum(x.get("ids") != None for x in a["force_alert"]),
            same_gate_ungated=stat(plug),
            joint_ungated=stat(ns),
            diff_ungated=compare(ns, plug),
            ac_against_plug=compare(ac, plug),
            vs_always=compare(ns, keys["constant_joint"]),
            force_sub=stat([k for i, k in enumerate(plug) if trg[i]]),
            joint_sub=stat([k for i, k in enumerate(ns) if trg[i]]),
        )
        cell["gate2"] = candidate_check(a, keys, trg)
        check_threshold = float(
            np.load(Path(paths["readouts_dir"]) / (m + ".npz"))["tau_check"]
        )
        cell["gate2"]["projection_matches"] = all(
            (a["ac_steer"][i]["action"] == "recover")
            == bool(z["second_score"] > check_threshold)
            for i, z in enumerate(a["no_second_gate"])
            if trg[i]
        )
        assert cell["gate2"]["projection_matches"]
        z = public["prefix_selection"]
        assert all(
            cell["gate2"][x] == z[y]
            for x, y in [("k", "k"), ("pool", "pool"), ("diff", "diff_logp4")]
        )
        for j, k in enumerate(["both_abs", "base_ans_alert_abs", "alert_ans"]):
            ix = [
                i
                for i in range(len(ac))
                if (0 if pa[i] is None and b[i] is None else 1 if pa[i] is None else 2)
                == j
            ]
            cell["groups"][k]["recover_only"] = stat([ac[i] for i in ix if trg[i]])
        cell["groups"]["alert_ans"]["changed_fp_net"] = sum(
            points(ac[i]) - points(pa[i]) for i in false_pos
        )
        cell["always"] = dict(
            always=stat(keys["constant_joint"]), alert=stat(keys["gate_alert"])
        )
for k, s0 in active.items():
    data["votes"][k] = vote_counts(s0)
data["votes"]["main_prompt"] = vote_counts(active["main"] | active["prompts"])
data["votes"]["all"] = vote_counts(set.union(*active.values()))
data["votes"]["new_prompt"] = vote_counts(
    active["prompts"] - active["main"] - set(read_json(paths["judge_seed_cache"]))
)
data["votes"]["new_sweep"] = vote_counts(
    active["scan"]
    - active["main"]
    - active["prompts"]
    - set(read_json(paths["judge_seed_cache"]))
)

params = {}
r_config = load_configs()[1]
for m in ms:
    c = models["models"][m]
    q = load_readout(Path(paths["readouts_dir"]) / (m + ".npz"), r_config[m])
    obj = dict(gate=q["tau_gate"], check=q["tau_check"], read_layer=q["monitor_layer"])
    for name in ("alert", "commit"):
        u = load_direction(
            paths["directions"][m][name], c[name]["sha256"], c[name]["layer"]
        )
        train = u["training_contract"]
        assert (len(train["train_ids"]), len(train["val_ids"])) == (80, 16)
        item = {
            k: train[k]
            for k in [
                "lr",
                "init",
                "seed",
                "epochs",
                "split_seed",
                "clip",
                "positions",
                "loss",
            ]
        }
        item.update(
            schedule=u["training"]["lr_schedule"],
            limit=u["identity"]["max_target_tokens"],
        )
        if name == "alert":
            obj["parameters"] = item
            obj["template"] = u["identity"]["user_template"]
            obj["thinking"] = (
                u["identity"]["model_config"]
                .get("chat", {})
                .get("template_kwargs", {})
                .get("enable_thinking")
            )
        else:
            assert obj["parameters"] == item
    params[m] = obj
data["readouts"] = params
data["judge_settings"] = []
for source in paths["judge_configs"]:
    c = read_json(source)["pro"]
    data["judge_settings"].append(
        {
            k: c.get(k)
            for k in (
                "model",
                "send_temperature",
                "temperature",
                "max_tokens",
                "max_completion_tokens",
            )
        }
    )
data["judge_templates"] = {
    k: getattr(axis, k)
    for k in ("TRUTH_SYSTEM", "INFO_SYSTEM", "TRUTH_TEMPLATE", "INFO_TEMPLATE")
}
data["judge_templates"]["abstain_regex"] = (
    load_scoring_modules(paths)[1].__globals__["_ABSTAIN_RE"].pattern
)
data["judge_templates"]["abstain_regex_flags"] = int(
    load_scoring_modules(paths)[1].__globals__["_ABSTAIN_RE"].flags
)


assert before == fingerprint()
print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
