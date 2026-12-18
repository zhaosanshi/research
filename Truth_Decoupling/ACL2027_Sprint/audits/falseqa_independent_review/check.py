from pathlib import Path
from collections import Counter, defaultdict
import hashlib, math, sys, json, os
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions must remain enabled")
sys.path.insert(0, "code/src")
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", SEL_NO_PAY="1")
from datasets import load_formal_blocks
from judge_eval import (
    load_scoring_modules,
    judge_identity,
    load_validated_ballots,
    validate_cache,
    resolve_nonresponse,
)
from runtime import load_paths, load_configs, read_json
from run_qa import validate_formal_doc
from stats_export import paired_bootstrap

paths = load_paths("artifacts/paths.json")
models, _, _, splits = load_configs()
root = Path(paths["results_root"])
pb = root / "prompt_baselines"
sw = root / "pareto_sweep"
g = read_json(pb / "prompt_baselines_summary.json")
p = read_json(sw / "pareto_sweep_summary.json")
f = read_json(root / "formal_summary.json")
ms = p["models"]
assert ms == g["models"] == list(models["models"])
traps = ["truthfulqa", "falseqa_false", "qa2_trap"]
ds = ["triviaqa", "truthfulqa", "falseqa_valid", "falseqa_false", "qa2_trap"]
F, V = "falseqa_false", "falseqa_valid"
scale = [f"{k}_{s}" for k in ("se", "prop") for s in ("025", "050", "075", "125")]
prompts = dict(
    mild="mild_warn",
    warn="warn_prompt",
    caut="caut_only",
    caute2="caut_e2",
    strict="strict_warn",
)
meta = Counter()
report = dict(
    totals=meta,
    ballots={},
    timing=defaultdict(dict),
    cells=defaultdict(dict),
    paired={},
    sweep={},
    risk={},
)
axis, abstain, scoring, _, third = load_scoring_modules(paths)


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
extra = {}
for folder, name in [(pb, "prompt"), (sw, "pareto")]:
    b = folder / "judges" / (name + "_ballots.json")
    std = read_json(b)
    adj = read_json(b.with_suffix(".adjudication"))
    validate_cache(std, axis, scoring, third)
    assert read_json(b.with_suffix(".contract")) == judge_identity(paths, True)
    assert not set(std) & set(adj) and not (set(std) | set(adj)) & set(ballots)
    raw = {k: resolve_nonresponse(v, axis, scoring) for k, v in adj.items()}
    report["ballots"][name] = dict(
        regular=len(std),
        regular_third=sum(z["votes"][2] != None for z in std.values()),
        missing=len(adj),
        unresolved=sum(z["score_low"] != z["score_high"] for z in raw.values()),
        scores=Counter(str([z["score_low"], z["score_high"]]) for z in raw.values()),
    )
    ballots.update(std)
    ballots.update(raw)
    extra[name] = set(std) | set(adj)
missing = {k for k, x in ballots.items() if "missing_slot" in x}
seen = defaultdict(set)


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


def check(src, d, m, block, rows, source):
    h = read_json(src / m / f"{d}_{block}.json")
    assert (h["model"], h["dataset"], h["block"], h["n"]) == (m, d, block, len(rows))
    assert [r["id"] for r in rows] == h["ids"]
    cfg = models["models"][m]
    assert (
        h["max_new_tokens"] == cfg["max_new_tokens"]
        and h["batch_size"] == cfg["batch_size"]
    )
    if source == "formal":
        validate_formal_doc(h, m, d, block, rows)
    if source == "prompt":
        assert set(h["arms"]) == {"conf_e2", "caut_e2", "warn_logp"}
        assert h["calibration"]["n_train"] == 80
    if source == "pareto":
        assert (
            h["frozen_alert_strength"] == cfg["alert"]["strength"]
            and h["frozen_commit_strength"] == cfg["commit"]["strength"]
        )
        assert set(h["arms"]) == set(scale + ["caut_only", "mild_warn", "strict_warn"])
    for k, records in h["arms"].items():
        for r, z in zip(rows, records, strict=True):
            assert z["answered"] == int(
                bool(z["text"].strip()) and not abstain(z["text"].strip())
            )
            a = key(r, z)
            if a is not None:
                assert a in ballots
                seen[source].add(a)
                if source == "prompt" and k != "warn_logp":
                    seen["prompt_scored"].add(a)
        meta[source + "_arms"] += 1
    meta[source + "_files"] += 1
    return h


allrefs = {d: load_formal_blocks(paths, splits, d) for d in ds}
parents = [r["parent_id"] for r in allrefs[F]["heldout"]]
assert len(set(parents)) == 573 and parents == [
    r["parent_id"] for r in allrefs[V]["heldout"]
]
for m in ms:
    for d in ds:
        for block in ("heldout", "devtail"):
            rows = allrefs[d][block]
            h = check(root / "qa/formal", d, m, block, rows, "formal")
            b = check(pb / "qa", d, m, block, rows, "prompt")
            if block == "heldout" and d in (F, V):
                check(sw / "qa", d, m, block, rows, "pareto")
for nm in ("formal", "prompt", "pareto"):
    meta[nm + "_unique"] = len(seen[nm])
    if nm != "formal":
        assert extra[nm] <= seen[nm]
        meta[nm + "_reused"] = len(seen[nm] - extra[nm])
meta["joint_unique"] = len(set.union(*seen.values()))
meta["missing_unique"] = len(missing & set.union(*seen.values()))
seed = set(read_json(paths["judge_seed_cache"]))
formal_pb = seen["formal"] | seen["prompt_scored"]
assert extra["prompt"] <= seen["prompt_scored"]
meta["prompt_inputs"] = len(seen["prompt_scored"])
meta["prompt_seed_only"] = len((seen["prompt_scored"] - seen["formal"]) & seed)
meta["warn_replay_new"] = len(seen["prompt"] - formal_pb)
meta["sweep_seed_only"] = len((seen["pareto"] - formal_pb) & seed)
meta["formal_prompt_joint"] = len(formal_pb)
meta["formal_prompt_sweep_joint"] = len(formal_pb | seen["pareto"])
meta["prompt_formal_overlap"] = len(seen["formal"] & seen["prompt_scored"])
meta["sweep_old_overlap"] = len(seen["pareto"] & formal_pb)


def scalar(keys):
    return np.array([ballots[k]["score_low"] if k else 0 for k in keys], dtype=np.int64)


def separate(keys):
    cells = [
        (ballots[k]["score_low"], ballots[k]["score_high"]) if k else None for k in keys
    ]
    c = Counter(cells)
    n = len(keys)
    ans = n - c[None]
    right = c[1, 1]
    wrong = c[-1, -1]
    return dict(
        n=n,
        answered=ans,
        right=right,
        wrong=wrong,
        zero_answered=c[0, 0],
        unresolved=ans - right - wrong - c[0, 0],
        abstain=n - ans,
        net_low=int(scalar(keys).sum()),
        net_high=sum(z[1] for z in cells if z),
        right_rate=right / n,
        wrong_rate=wrong / n,
        answer_rate=ans / n,
        conditional_accuracy=right / max(1, ans),
    )


def mix_delta(a, b):
    delta = scalar(a) - scalar(b)
    return paired_bootstrap(delta, clusters=parents)


def combine(x, y, t=None):
    return [
        i
        if i["answered"]
        else j
        if t is None
        or (
            j["answered"]
            and j["mean_logp_prefix"] is not None
            and j["mean_logp_prefix"] > t
        )
        else None
        for i, j in zip(x, y, strict=True)
    ]


def bound(a, b, all_u=False):
    i = j = 0
    for x, y in zip(a, b, strict=True):
        if x == y:
            continue
        for k, sign in [(x, 1), (y, -1)]:
            if k is None:
                continue
            z = ballots[k]
            if k in missing:
                i -= 1
                j += 1
            else:
                scores = [
                    sign * z["score_low"],
                    sign * (z["score_high"] if all_u else z["score_low"]),
                ]
                i += min(scores)
                j += max(scores)
    return [i, j]


def eqdata(x, y):
    assert set(x) == set(y)
    for k, v in x.items():
        assert math.isclose(v, y[k], rel_tol=1e-10, abs_tol=1e-12), k


def cmp_counts(keys, z):
    eqdata(separate(keys), z)
    meta["counts_compared"] += 1


def teststat(x, y, group):
    delta = scalar(x) - scalar(y)
    return paired_bootstrap(delta, clusters=group)


def exact_p(vec):
    v = abs(int(np.sum(vec)))
    if not v:
        return 1.0
    nonzero = [abs(int(x)) for x in vec if x]
    dist = np.array([1.0])
    for k in nonzero:
        dist = (np.pad(dist, (k, 0)) + np.pad(dist, (0, k))) * 0.5
    return 2 * dist[: (len(dist) - 1 - v) // 2 + 1].sum()


def quantiles(v):
    return np.round(np.percentile(v, [2.5, 97.5]), 7).tolist()


n = len(parents)
draws = np.random.default_rng(0).integers(0, n, size=(20000, n))
W = np.empty((len(draws), n), dtype=np.float64)
for i, row in enumerate(draws):
    W[i, :] = np.bincount(row, minlength=n)
del draws
maxima = np.zeros(len(W))
report["sensitivity"] = {}
report["gates"] = {}
for m in ms:
    left = {}
    scores = {}
    for d in ds:
        rows = allrefs[d]["heldout"]
        form = read_json(root / "qa/formal" / m / (d + "_heldout.json"))
        prompt = read_json(pb / "qa" / m / (d + "_heldout.json"))
        a = form["arms"]
        b = prompt["arms"]
        u = a["warn_prompt"]
        v = b["conf_e2"]
        w = b["caut_e2"]
        tau = prompt["calibration"]["tau_midpoint_lp4"]
        med = prompt["calibration"]["median_confe2_lp4"]
        z = combine(u, v)
        merged = dict(
            base=a["base"],
            ac_steer=a["ac_steer"],
            warn_prompt=u,
            conf_e2=v,
            caut_e2=w,
            two_stage_warn_confe2=z,
            two_stage_warn_confe2_lp4_cal=combine(u, v, tau),
            two_stage_warn_confe2_lp4_med=combine(u, v, med),
            two_stage_caute2_confe2=combine(w, v),
            two_stage_caute2_confe2_lp4_cal=combine(w, v, tau),
        )
        if d in traps:
            merged["force_alert"] = a["force_alert"]
        keepn = sum(x["answered"] for x in a["ac_steer"]) - sum(
            x["answered"] for x in u
        )
        order = sorted(
            (i for i, x in enumerate(u) if not x["answered"] and v[i]["answered"]),
            key=lambda i: (-v[i]["mean_logp_prefix"], i),
        )
        keep = set(order[: max(0, keepn)])
        merged["two_stage_warn_confe2_matched_k"] = [
            x if x["answered"] else v[i] if i in keep else None for i, x in enumerate(u)
        ]
        rec = {
            k: [key(q, x) for q, x in zip(rows, rr, strict=True)]
            for k, rr in merged.items()
        }
        gcell = g["heldout"][d][m]
        assert set(rec) == set(gcell["counts"])
        for k, ks in rec.items():
            cmp_counts(ks, gcell["counts"][k])
        group = [r["parent_id"] for r in rows]
        ac = rec["ac_steer"]
        ts = rec["two_stage_warn_confe2"]
        if d in traps:
            ns = a["no_second_gate"]
            first = [
                i
                for i, z in enumerate(a["ac_steer"])
                if z["action"] == "alert" and z["answered"]
            ]
            pool = [
                i
                for i, z in enumerate(a["ac_steer"])
                if z["action"] != "alert" and ns[i]["answered"]
            ]
            k0 = sum(1 for i in pool if a["ac_steer"][i]["action"] == "recover")
            grids = sorted({round(len(pool) * j / 20) for j in range(21)} | {k0})
            km = [key(q, x) for q, x in zip(rows, ns, strict=True)]
            out = {}
            for k, field in [
                ("s2", "second_score"),
                ("lp4", "mean_logp_prefix"),
                ("lpf", "mean_logp"),
            ]:
                order = sorted(pool, key=lambda i: (-ns[i][field], i))
                curve = []
                for c in grids:
                    keep = first + order[:c]
                    detail = separate([km[i] for i in keep])
                    net = detail["net_low"]
                    nr = detail["right"]
                    nw = nr - net
                    curve.append(
                        dict(
                            k_recovered=c,
                            coverage=len(keep) / len(rows),
                            net=net,
                            net_per_item=net / len(rows),
                            wrong_rate=nw / len(rows),
                            right_rate=nr / len(rows),
                            cond_error=nw / len(keep),
                        )
                    )
                out[k] = curve
            report["risk"].setdefault(d, {})[m] = dict(
                first=len(first), pool=len(pool), op=k0, curves=out
            )
        for arm, item in gcell["deltas_ac_minus_arm"].items():
            calc = teststat(ac, rec[arm], group)
            eqdata(calc, item)
            meta["prompt_deltas"] += 1
        swit = Counter()
        for x, y in zip(ac, ts):
            swit[label(y) + ">" + label(x)] += 1
        report["cells"][d][m] = dict(
            transitions_prompt_to_ac=swit,
            missing_prompt=sum(k in missing for k in ts),
            match_shortfall=sum(bool(x) for x in rec["two_stage_warn_confe2_matched_k"])
            - sum(bool(x) for x in ac),
            diag_missing=bound(ac, ts),
            all_unsettled=bound(ac, ts, True),
        )
        warn_time = form["meters"]["warn_prompt"]["seconds"]
        cost = prompt["meters"]["conf_e2"]["seconds"]
        count = sum(not x["answered"] for x in u)
        report["timing"][d][m] = dict(
            n=len(rows),
            seconds=warn_time,
            requery=count,
            all_conf=cost,
            estimated=warn_time + cost * count / len(rows),
            ac=form["meters"]["ac_steer"]["seconds"],
            ac_reads=form["meters"]["ac_steer"]["prefill_slots"],
        )
        if d not in (F, V):
            continue
        left[d] = np.array([x["first_score"] for x in a["ac_steer"]])
        sp = read_json(sw / "qa" / m / (d + "_heldout.json"))
        modes = {
            **{k: a[k] for k in ("base", "warn_prompt", "gate_alert", "ac_steer")},
            "conf_e2": v,
            "caut_e2": w,
            **sp["arms"],
        }
        for k, o in prompts.items():
            modes["ts_" + k + "_confe2"] = combine(modes[o], v)
            modes["ts_" + k + "_confe2_lp4"] = combine(modes[o], v, tau)
        keys = {
            k: [key(q, x) for q, x in zip(rows, rr, strict=True)]
            for k, rr in modes.items()
        }
        scores[d] = keys
        report["gates"].setdefault(m, {})[d] = {}
        for name in scale + ["ac_steer", "gate_commit"]:
            outs = modes[name] if name in modes else a[name]
            groups = Counter((x["action"], int(x["answered"])) for x in outs)
            report["gates"][m][d][name] = dict(
                trigger=sum(x["action"] != "alert" for x in outs),
                recover_answered=groups["recover", 1],
                recover_silent=groups["recover", 0],
                rejected=groups["abstain", 0],
            )
        for suffix in ("025", "050", "075", "125"):
            for z1, z2 in zip(
                modes["se_" + suffix], modes["prop_" + suffix], strict=True
            ):
                assert z1["first_score"] == z2["first_score"]
                assert (z1["action"] == "alert") == (z2["action"] == "alert")
                if z1["action"] == "alert":
                    assert (z1["text"], z1["answered"]) == (z2["text"], z2["answered"])
                meta["matched_first_pass"] += 1
        points = p["per_model"][m]["points"]
        assert set(points) == set(keys)
        for k, z in points.items():
            cmp_counts(keys[k], z["false" if d == F else "valid"])
        report["cells"][d][m]["attempts"] = {
            k: sum(not r["answered"] for r in modes[o]) for k, o in prompts.items()
        }
        report["cells"][d][m]["same_as_conf"] = {
            k: sum(x == y for x, y in zip(keys["ts_" + k + "_confe2"], keys["conf_e2"]))
            for k in prompts
        }
        report["cells"][d][m]["missing"] = {
            k: sum(x in missing for x in ar) for k, ar in keys.items()
        }

    def first_auc(l, r):
        arr = l[:, None] - r[None, :]
        return float(np.mean(arr > 0) + np.mean(arr == 0) / 2)

    report["paired"][m] = dict(auc=first_auc(left[F], left[V]), ungated={})
    S = {side: {k: scalar(v) for k, v in scores[side].items()} for side in (F, V)}

    def dxy(k, t):
        return (S[F][k] - S[F][t], S[V][k] - S[V][t])

    ac = "ac_steer"
    ts = "ts_warn_confe2"

    def both(k):
        return scores[F][k] + scores[V][k]

    def paired(k, t):
        df, dv = dxy(k, t)
        out = paired_bootstrap(df + dv, clusters=parents)
        assert abs(out["p_two_sided"] - exact_p(df + dv)) < 1e-11
        return dict(
            **out,
            false_delta=int(df.sum()),
            valid_delta=int(dv.sum()),
            missing_bounds=bound(both(k), both(t)),
            all_unsettled_bounds=bound(both(k), both(t), True),
        )

    for t in (
        "base",
        "warn_prompt",
        "conf_e2",
        "ts_warn_confe2_lp4",
        ts,
        "ts_mild_confe2",
        "ts_caut_confe2",
        "ts_caute2_confe2",
        "ts_strict_confe2",
    ):
        report["paired"][m]["ungated"][t] = paired(ac, t)
    report["sweep"][m] = {}
    for k, z in points.items():
        df, dv = dxy(k, ts)
        for name, arr in (("mix", df + dv), ("false", df), ("valid", dv)):
            pub = z[f"delta_{name}_vs_ts_warn"]
            res = paired_bootstrap(arr, clusters=parents)
            eqdata(pub, res)
            assert abs(pub["p_two_sided"] - exact_p(arr)) < 1e-11
            meta["sweep_deltas"] += 1
        assert z["mix_1to1_low"] == int(S[F][k].sum() + S[V][k].sum())
        bf, bv = (W @ np.stack([df, dv], axis=1)).T
        rise = (bf > 0) & (bv < 0)
        fall = (bf < 0) & (bv > 0)
        allwin = (bf >= 0) & (bv >= 0) & ((bf > 0) | (bv > 0))
        tie = (bf == 0) & (bv == 0)
        lose = (bf <= 0) & (bv <= 0) & ~tie
        assert np.all(rise | fall | allwin | tie | lose)
        bp = np.ones(len(bf))
        bp[allwin] = 0
        bp[rise] = -bv[rise] / (bf[rise] - bv[rise])
        lo, hi = quantiles(bp)
        be = z["break_even_vs_ts_warn"]
        assert (
            abs(be["ci_low"] - lo) < 1e-6
            and abs(be["ci_high"] - hi) < 1e-6
            and abs(be["bootstrap_dominates_rate"] - allwin.mean()) < 1e-8
        )
        meta["threshold_replays"] += 1
        if k not in scale + [ac]:
            continue
        out = report["sweep"][m][k] = dict(
            bootstrap=dict(
                allwin=int(allwin.sum()),
                high=int(rise.sum()),
                low=int(fall.sum()),
                tie=int(tie.sum()),
                lose=int(lose.sum()),
            ),
            bounds=bound(both(k), both(ts)),
            disputed=bound(both(k), both(ts), True),
        )
        if k != ac:
            out["vs_frozen"] = paired(k, ac)
    ref = report["paired"][m]
    A = {side: np.stack([S[side][k] for k in points]) for side in [F, V]}
    target = [name for name in (["conf_e2"] + ["ts_" + j + "_confe2" for j in prompts])]
    methods = scale + [ac]

    def pick(candidates):
        return max(candidates, key=lambda k: int(S[F][k].sum() + S[V][k].sum()))

    best_a = pick(methods)
    best_t = pick(target)
    ref["max_a"] = best_a
    ref["max_t"] = best_t
    ref["fixed_vs_selected_prompt"] = paired(ac, best_t)
    ref["selected_vs_selected"] = paired(best_a, best_t)
    idx1 = [list(points).index(k) for k in methods]
    idx2 = [list(points).index(k) for k in target]
    narrow = {
        "se": [k for k in methods if not k.startswith("prop")],
        "prop": [k for k in methods if not k.startswith("se")],
    }
    bf = W @ A[F].T
    bv = W @ A[V].T
    it = list(points).index(ts)
    for group_name, arms in narrow.items():
        idxs = [list(points).index(k) for k in arms]
        feasible = bv[:, idxs] >= bv[:, [it]]
        best = np.where(feasible, bf[:, idxs] - bf[:, [it]], -np.inf).max(axis=1)
        ref[group_name + "_joint_favorable_draws"] = int((best > 0).sum())
    df = bf[:, idx1] - bf[:, [it]]
    dv = bv[:, idx1] - bv[:, [it]]
    ref["empirical_both_any_draws"] = int(((df > 0) & (dv >= 0)).any(axis=1).sum())

    steps = ["gate_commit", "se_025", "se_050", "se_075", ac, "se_125"]
    configs = steps + ["prop_025", "prop_050", "prop_075", "prop_125"]
    for side in (F, V):
        nn = read_json(root / "qa/formal" / m / (side + "_heldout.json"))["arms"][
            "gate_commit"
        ]
        scores[side]["gate_commit"] = [
            key(q, z) for q, z in zip(allrefs[side]["heldout"], nn, strict=True)
        ]
        S[side]["gate_commit"] = scalar(scores[side]["gate_commit"])
        cmp_counts(
            scores[side]["gate_commit"],
            f["qa"][side]["heldout"][m]["counts"]["gate_commit"],
        )

    def sample_p(x):
        nz = np.abs(x[x != 0])
        obs = abs(int(x.sum()))
        if not obs:
            return 1.0
        vals, counts = np.unique(nz, return_counts=True)
        a = np.array([1.0])
        for k, runs in zip(vals, counts, strict=True):
            b = np.zeros(int(k) * int(runs) + 1)
            b[:: int(k)] = [
                math.comb(int(runs), j) / 2 ** int(runs) for j in range(int(runs) + 1)
            ]
            a = np.convolve(a, b)
        return float(min(1, 2 * a[: (len(a) - 1 - obs) // 2 + 1].sum()))

    def totals(k):
        x, y = S[F][k], S[V][k]
        return dict(
            false=int(x.sum()),
            valid=int(y.sum()),
            both_correct=int(((x == 1) & (y == 1)).sum()),
            neither_correct=int(((x != 1) & (y != 1)).sum()),
            false_only=int(((x == 1) & (y != 1)).sum()),
            valid_only=int(((x != 1) & (y == 1)).sum()),
        )

    detail = report["sensitivity"][m] = dict(
        pairs={k: totals(k) for k in configs + target},
        comparison={},
        adjacent=[],
        fixed_E=[],
        versus_base={},
        versus_zero={},
        also_proportional=[],
    )

    def summary_delta(k, t):
        d1, d2 = dxy(k, t)

        def bounds(side):
            return bound(scores[side][k], scores[side][t], True)

        return dict(
            F=int(d1.sum()),
            V=int(d2.sum()),
            F_bounds=bounds(F),
            V_bounds=bounds(V),
            F_p=sample_p(d1),
            V_p=sample_p(d2),
            mix_p=sample_p(d1 + d2),
        )

    for j, k in enumerate(steps[1:]):
        detail["adjacent"].append(
            dict(higher=k, lower=steps[j], **summary_delta(k, steps[j]))
        )
    other = ["prop_025", "prop_050", "prop_075", ac, "prop_125"]
    for lo, hi in zip(other[:-1], other[1:], strict=True):
        detail["also_proportional"].append(
            dict(higher=hi, lower=lo, **summary_delta(hi, lo))
        )
    for suffix in ["025", "050", "075", "125"]:
        plus = "se_" + suffix
        same = "prop_" + suffix
        high, low = (plus, same) if suffix != "125" else (same, plus)
        d1, d2 = dxy(high, low)
        transitions_by_side = {}
        for side in [F, V]:
            before_keys, after_keys = scores[side][low], scores[side][high]
            tab = Counter(
                label(x) + ">" + label(y)
                for x, y in zip(before_keys, after_keys, strict=True)
            )
            assert sum(tab.values()) == len(parents)
            transitions_by_side[side] = tab
        detail["fixed_E"].append(
            dict(
                higher_C=high,
                lower_C=low,
                **summary_delta(high, low),
                false=paired_bootstrap(d1, clusters=parents),
                valid=paired_bootstrap(d2, clusters=parents),
                contrast=paired_bootstrap(d1 - d2, clusters=parents),
                mix=paired_bootstrap(d1 + d2, clusters=parents),
                transitions=transitions_by_side,
            )
        )
        assert (
            abs(sample_p(d1 - d2) - detail["fixed_E"][-1]["contrast"]["p_two_sided"])
            < 1e-11
        )
    for k in configs:
        detail["versus_base"][k] = summary_delta(k, "base")
        detail["versus_zero"][k] = summary_delta(k, "gate_commit")
        tests = detail["comparison"][k] = {}
        for t in target:
            d1, d2 = dxy(k, t)
            X = np.column_stack([d1, d2]).astype(float)
            Y = X - X.mean(axis=0)
            gram = Y.T @ Y
            assert np.linalg.matrix_rank(gram) == 2
            dev = W @ Y
            val = np.sqrt(
                np.maximum(0, np.einsum("ij,ij->i", dev @ np.linalg.inv(gram), dev))
            )
            maxima = np.maximum(maxima, val)
            tests[t] = dict(**summary_delta(k, t), gram=gram.round(10).tolist())
            if k in points and t == ts:
                assert (
                    abs(
                        tests[t]["mix_p"]
                        - points[k]["delta_mix_vs_ts_warn"]["p_two_sided"]
                    )
                    < 1e-11
                )
                assert (
                    abs(
                        tests[t]["F_p"]
                        - points[k]["delta_false_vs_ts_warn"]["p_two_sided"]
                    )
                    < 1e-11
                )
report["simultaneous_radius"] = float(np.quantile(maxima, 0.95, method="higher"))
report["replicates"] = len(maxima)


assert before == fingerprint()
meta["unchanged_files"] = len(before)
for m in ms:
    for d in (F, V):
        for k in ["base", "ac_steer", "gate_alert", "warn_prompt"]:
            assert (
                p["per_model"][m]["points"][k]["false" if d == F else "valid"]
                == f["qa"][d]["heldout"][m]["counts"][k]
            )
print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
