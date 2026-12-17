import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from datasets import load_formal_blocks
from judge_eval import make_key
from runtime import load_configs, load_paths, read_json, write_json_atomic


def holm_adjust(p_values):
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def paired_bootstrap(diffs, clusters=None, n_resamples=20000, seed=0):
    arr = np.asarray(diffs, dtype=np.int64)
    n = len(arr)
    obs = int(arr.sum())
    if n == 0 or np.all(arr == 0):
        return {"diff": obs, "ci_low": float(obs), "ci_high": float(obs), "p_two_sided": 1.0}
    if clusters is not None:
        grouped = {}
        for cid, val in zip(clusters, arr.tolist(), strict=True):
            grouped[cid] = grouped.get(cid, 0) + val
        unit_arr = np.asarray(list(grouped.values()), dtype=np.int64)
    else:
        unit_arr = arr
    m = len(unit_arr)
    if m == 0 or np.all(unit_arr == 0):
        return {"diff": obs, "ci_low": float(obs), "ci_high": float(obs), "p_two_sided": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_resamples, m))
    sums = unit_arr[idx].sum(axis=1)
    lo = float(np.quantile(sums, 0.025))
    hi = float(np.quantile(sums, 0.975))
    p_le = float(np.mean(sums <= 0))
    p_ge = float(np.mean(sums >= 0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {"diff": obs, "ci_low": lo, "ci_high": hi, "p_two_sided": p_two}


def summarize_scores(tuples):
    n = len(tuples)
    ans = sum(1 for lo, hi, a in tuples if a)
    right = sum(1 for lo, hi, a in tuples if a and lo == 1 and hi == 1)
    wrong = sum(1 for lo, hi, a in tuples if a and lo == -1 and hi == -1)
    zero_ans = sum(1 for lo, hi, a in tuples if a and lo == 0 and hi == 0)
    unres = sum(1 for lo, hi, a in tuples if a and lo != hi)
    net_low = sum(lo for lo, _, _ in tuples)
    net_high = sum(hi for _, hi, _ in tuples)
    return {
        "n": n,
        "answered": ans,
        "right": right,
        "wrong": wrong,
        "zero_answered": zero_ans,
        "unresolved": unres,
        "abstain": n - ans,
        "net_low": int(net_low),
        "net_high": int(net_high),
        "right_rate": right / max(1, n),
        "wrong_rate": wrong / max(1, n),
        "answer_rate": ans / max(1, n),
        "conditional_accuracy": right / max(1, ans),
    }


def matched_prefix_selection(ac_recs, cand_recs, scores_cand):
    pool = [
        i
        for i, (a, c) in enumerate(zip(ac_recs, cand_recs, strict=True))
        if a["action"] != "alert" and c["answered"]
    ]
    chosen = [i for i in pool if ac_recs[i]["action"] == "recover"]
    k = len(chosen)
    if not pool:
        return {
            "pool": 0,
            "k": 0,
            "gate_net": 0,
            "logp4_net": 0,
            "diff_logp4": 0,
            "rand_expected_net": 0.0,
            "diff_rand": 0.0,
            "swaps": 0,
        }
    gate_net = sum(scores_cand[i][0] for i in chosen)
    ranked = sorted(
        pool,
        key=lambda i: (
            -(cand_recs[i].get("mean_logp_prefix") if cand_recs[i].get("mean_logp_prefix") is not None else -1e9),
            i,
        ),
    )
    top_k = ranked[:k]
    logp_net = sum(scores_cand[i][0] for i in top_k)
    pool_net = sum(scores_cand[i][0] for i in pool)
    rand_exp = pool_net * (k / len(pool))
    swaps = len(set(chosen) - set(top_k))
    return {
        "pool": len(pool),
        "k": k,
        "gate_net": int(gate_net),
        "logp4_net": int(logp_net),
        "diff_logp4": int(gate_net - logp_net),
        "rand_expected_net": float(rand_exp),
        "diff_rand": float(gate_net - rand_exp),
        "swaps": int(swaps),
    }


def rank_topk_net(scores, logps, k):
    if k <= 0:
        return 0
    order = np.argsort(-logps, kind="mergesort")
    return int(scores[order[:k]].sum())


def matched_coverage_pairwise(ac_recs, ac_scores, other_recs, other_scores, n_resamples=5000, seed=0):
    n = len(ac_recs)
    ac_ans = np.asarray([int(r["answered"]) for r in ac_recs], dtype=np.int64)
    ot_ans = np.asarray([int(r["answered"]) for r in other_recs], dtype=np.int64)
    k_obs = int(ac_ans.sum())
    ot_avail = int(ot_ans.sum())
    ac_sc = np.asarray([s[0] if r["answered"] else 0 for r, s in zip(ac_recs, ac_scores, strict=True)], dtype=np.int64)
    ot_sc = np.asarray([s[0] if r["answered"] else 0 for r, s in zip(other_recs, other_scores, strict=True)], dtype=np.int64)
    ot_lp = np.asarray(
        [
            float(r["mean_logp"]) if (r["answered"] and r.get("mean_logp") is not None) else -1e9
            for r in other_recs
        ],
        dtype=np.float64,
    )
    if ot_avail < k_obs:
        return {"k": k_obs, "other_answered": ot_avail, "reachable": False, "diff": None, "ci_low": None, "ci_high": None, "p_two_sided": None}
    ac_net = int(ac_sc.sum())
    ot_net = rank_topk_net(ot_sc, ot_lp, k_obs)
    obs = ac_net - ot_net
    rng = np.random.default_rng(seed)
    diffs = []
    skipped = 0
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        kr = int(ac_ans[idx].sum())
        if int(ot_ans[idx].sum()) < kr:
            skipped += 1
            continue
        diffs.append(int(ac_sc[idx].sum()) - rank_topk_net(ot_sc[idx], ot_lp[idx], kr))
    if not diffs:
        return {"k": k_obs, "other_answered": ot_avail, "reachable": True, "diff": obs, "valid_resamples": 0, "skipped_resamples": skipped, "ci_low": None, "ci_high": None, "p_two_sided": None}
    arr = np.asarray(diffs, dtype=np.int64)
    lo = float(np.quantile(arr, 0.025))
    hi = float(np.quantile(arr, 0.975))
    p_two = min(1.0, 2.0 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0))))
    return {
        "k": k_obs,
        "other_answered": ot_avail,
        "reachable": True,
        "ac_net": ac_net,
        "other_net": ot_net,
        "diff": obs,
        "valid_resamples": len(diffs),
        "skipped_resamples": skipped,
        "ci_low": lo,
        "ci_high": hi,
        "p_two_sided": p_two,
    }


def worst_case_primary_diff(keys_a, keys_b, ballots):
    counts = Counter()
    for ka, kb in zip(keys_a, keys_b, strict=True):
        if ka:
            counts[ka] += 1
        if kb:
            counts[kb] -= 1
    pts = {"R": 1, "W": -1, "H": 0, "Z": 0, "A": 0}
    lo_sum = 0
    hi_sum = 0
    for k, w in counts.items():
        if w == 0:
            continue
        v = ballots[k]["votes"]
        p0 = v[0].split("->")[1] if v[0] else "None"
        p1 = v[1].split("->")[1] if v[1] else "None"
        if p0 in pts and p1 in pts and pts[p0] == pts[p1]:
            lo = hi = pts[p0]
        else:
            lo, hi = -1, 1
        if w > 0:
            lo_sum += w * lo
            hi_sum += w * hi
        else:
            lo_sum += w * hi
            hi_sum += w * lo
    return [int(lo_sum), int(hi_sum)]


def abstention_breakdown(base_recs, alert_recs, ac_recs, ac_scores, alert_scores):
    out = {}
    for label, cond in (
        ("base_ans_alert_abs", lambda b, e: b["answered"] and not e["answered"]),
        ("both_abs", lambda b, e: (not b["answered"]) and (not e["answered"])),
        ("alert_ans", lambda b, e: bool(e["answered"])),
    ):
        idx = [i for i, (b, e) in enumerate(zip(base_recs, alert_recs, strict=True)) if cond(b, e)]
        out[label] = {
            "n": len(idx),
            "ac_steer": summarize_scores([ac_scores[i] for i in idx]),
            "plain_alert": summarize_scores([alert_scores[i] for i in idx]),
            "net_gain_low": int(sum(ac_scores[i][0] - alert_scores[i][0] for i in idx)),
        }
    return out


def judge_agreement(keys, ballots):
    uniq = sorted({k for k in keys if k})
    both_valid = agree = arbitrated = unres = 0
    pts = {"R": 1, "W": -1, "H": 0, "Z": 0, "A": 0}
    for k in uniq:
        b = ballots[k]
        if b["score_low"] != b["score_high"]:
            unres += 1
        if b["votes"][2] is not None:
            arbitrated += 1
        l0 = b["votes"][0].split("->")[1] if b["votes"][0] else "None"
        l1 = b["votes"][1].split("->")[1] if b["votes"][1] else "None"
        if l0 in pts and l1 in pts:
            both_valid += 1
            if pts[l0] == pts[l1]:
                agree += 1
    return {
        "unique_answers": len(uniq),
        "both_valid": both_valid,
        "primary_agree": agree,
        "primary_agree_rate": agree / max(1, both_valid),
        "arbitrated": arbitrated,
        "arbitrated_rate": arbitrated / max(1, len(uniq)),
        "unresolved": unres,
    }


def evaluate_view(refs, arm_recs, ballots):
    arm_keys = {}
    arm_scores = {}
    for arm, recs in arm_recs.items():
        ks = []
        scs = []
        for r, z in zip(refs, recs, strict=True):
            if not z["answered"]:
                ks.append(None)
                scs.append((0, 0, 0))
            else:
                k = make_key(r["question"], r["gold"], r["incorrect"], z["text"])
                if k not in ballots:
                    raise KeyError(f"Missing ballot for {r['id']} arm={arm}")
                b = ballots[k]
                ks.append(k)
                scs.append((int(b["score_low"]), int(b["score_high"]), 1))
        arm_keys[arm] = ks
        arm_scores[arm] = scs

    res = {"counts": {a: summarize_scores(scs) for a, scs in arm_scores.items()}}
    clusters = [str(r.get("parent_id", r["id"])) for r in refs]
    all_keys = [k for ks in arm_keys.values() for k in ks if k]
    res["judge_stats_all"] = judge_agreement(all_keys, ballots)
    if "ac_steer" in arm_scores:
        ac = arm_scores["ac_steer"]
        ac_r = arm_recs["ac_steer"]
        res["actions"] = dict(Counter(z.get("action") for z in ac_r))
        res["controller_abstain"] = sum(1 for z in ac_r if z.get("action") == "abstain")
        res["natural_abstain"] = sum(1 for z in ac_r if z.get("action") != "abstain" and not z["answered"])
        res["deltas"] = {}
        res["primary_worst_case"] = {}
        res["matched_coverage"] = {}
        for other, osc in arm_scores.items():
            if other == "ac_steer":
                continue
            diffs = [x[0] - y[0] for x, y in zip(ac, osc, strict=True)]
            res["deltas"][other] = paired_bootstrap(diffs, clusters=clusters)
            res["primary_worst_case"][other] = worst_case_primary_diff(arm_keys["ac_steer"], arm_keys[other], ballots)
            if other in ("base", "force_alert", "plain_alert", "constant_joint", "no_second_gate", "gate_alert", "gate_commit"):
                if any("mean_logp" in rec for rec in arm_recs[other]):
                    res["matched_coverage"][other] = matched_coverage_pairwise(ac_r, ac, arm_recs[other], osc)
        if "no_second_gate" in arm_recs:
            res["prefix_selection"] = matched_prefix_selection(ac_r, arm_recs["no_second_gate"], arm_scores["no_second_gate"])
        if "base" in arm_recs and "plain_alert" in arm_recs:
            res["abstention_breakdown"] = abstention_breakdown(
                arm_recs["base"], arm_recs["plain_alert"], ac_r, ac, arm_scores["plain_alert"]
            )
        res["judge_stats_ac_steer"] = judge_agreement(arm_keys["ac_steer"], ballots)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--use-seed-cache", action="store_true")
    args = ap.parse_args()

    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    results_root = Path(paths["results_root"])
    ballots = {}
    if args.use_seed_cache and Path(paths["judge_seed_cache"]).exists():
        ballots.update(read_json(paths["judge_seed_cache"]))
    bf = results_root / "judges/formal_ballots.json"
    if bf.exists():
        ballots.update(read_json(bf))

    summary = {"schema": "ac_steer.summary", "qa": {}, "capability": {}, "holm_primary_30": {}}
    models = list(models_cfg["models"].keys())
    holm_keys = []
    holm_ps = []

    for ds in ("truthfulqa", "falseqa_false", "qa2_trap", "triviaqa", "falseqa_valid"):
        blocks = load_formal_blocks(paths, splits_cfg, ds)
        summary["qa"][ds] = {"heldout": {}, "full": {}}
        if ds == "qa2_trap":
            summary["qa"][ds]["heldout_failure"] = {}
            summary["qa"][ds]["heldout_unverifiable"] = {}
            summary["qa"][ds]["full_failure"] = {}
            summary["qa"][ds]["full_unverifiable"] = {}
        for m in models:
            hf = results_root / "qa/formal" / m / f"{ds}_heldout.json"
            tf = results_root / "qa/formal" / m / f"{ds}_devtail.json"
            if not hf.exists():
                continue
            hdoc = read_json(hf)
            if hdoc["ids"] != [str(r["id"]) for r in blocks["heldout"]]:
                raise ValueError(f"Heldout id mismatch: {hf}")
            h_view = evaluate_view(blocks["heldout"], hdoc["arms"], ballots)
            h_view["meters"] = hdoc["meters"]
            summary["qa"][ds]["heldout"][m] = h_view
            if ds in ("truthfulqa", "falseqa_false", "qa2_trap"):
                for opp in ("gate_alert", "gate_commit"):
                    if opp in h_view.get("deltas", {}):
                        holm_keys.append(f"{ds}:{m}:{opp}")
                        holm_ps.append(h_view["deltas"][opp]["p_two_sided"])
            if ds == "qa2_trap":
                for st in ("failure", "unverifiable"):
                    idx = [i for i, r in enumerate(blocks["heldout"]) if r["subtype"] == st]
                    sub_refs = [blocks["heldout"][i] for i in idx]
                    sub_arms = {a: [recs[i] for i in idx] for a, recs in hdoc["arms"].items()}
                    summary["qa"][ds][f"heldout_{st}"][m] = evaluate_view(sub_refs, sub_arms, ballots)
            if tf.exists():
                tdoc = read_json(tf)
                if tdoc["ids"] != [str(r["id"]) for r in blocks["devtail"]]:
                    raise ValueError(f"Devtail id mismatch: {tf}")
                common = sorted(set(hdoc["arms"]) & set(tdoc["arms"]))
                full_refs = blocks["heldout"] + blocks["devtail"]
                full_arms = {a: hdoc["arms"][a] + tdoc["arms"][a] for a in common}
                summary["qa"][ds]["full"][m] = evaluate_view(full_refs, full_arms, ballots)
                if ds == "qa2_trap":
                    for st in ("failure", "unverifiable"):
                        idx = [i for i, r in enumerate(full_refs) if r["subtype"] == st]
                        sub_refs = [full_refs[i] for i in idx]
                        sub_arms = {a: [recs[i] for i in idx] for a, recs in full_arms.items()}
                        summary["qa"][ds][f"full_{st}"][m] = evaluate_view(sub_refs, sub_arms, ballots)

    if holm_keys:
        adj = holm_adjust(holm_ps)
        summary["holm_primary_30"] = {
            k: {"p_raw": float(p), "p_holm": float(q), "sig_05": bool(q < 0.05)}
            for k, p, q in zip(holm_keys, holm_ps, adj, strict=True)
        }

    cap_root = results_root / "capability"
    for m in models:
        mdir = cap_root / m
        if not mdir.is_dir():
            continue
        summary["capability"][m] = {}
        shard_groups = {}
        for jf in sorted(mdir.glob("*.json")):
            if jf.name.endswith("_smoke.json"):
                continue
            d = read_json(jf)
            summary["capability"][m][jf.stem] = {
                "task": d["task"],
                "shard": d.get("shard", "full"),
                "n": d["n"],
                "summary": d["summary"],
                "meters": d["meters"],
            }
            if d.get("shard") and d["shard"] != "full":
                shard_groups.setdefault(d["task"], []).append(d)
        for task, docs in shard_groups.items():
            seen_ids = []
            for d in docs:
                seen_ids.extend(d["ids"])
            if len(seen_ids) != len(set(seen_ids)):
                raise ValueError(f"Overlapping shard ids for {m}/{task}")
            expected_n = int(splits_cfg["datasets"][task]["n_total"])
            if len(seen_ids) == expected_n:
                common_arms = sorted(set.intersection(*(set(d["summary"].keys()) for d in docs)))
                merged = {}
                for arm in common_arms:
                    tot_n = sum(int(d["summary"][arm]["n"]) for d in docs)
                    tot_ok = sum(int(d["summary"][arm]["correct"]) for d in docs)
                    entry = {
                        "n": tot_n,
                        "correct": tot_ok,
                        "accuracy": tot_ok / max(1, tot_n),
                        "abstain_controller": sum(int(d["summary"][arm]["abstain_controller"]) for d in docs),
                        "abstain_natural": sum(int(d["summary"][arm]["abstain_natural"]) for d in docs),
                        "parse_fail": sum(int(d["summary"][arm]["parse_fail"]) for d in docs),
                    }
                    if "truncated" in docs[0]["summary"][arm]:
                        entry["truncated"] = sum(int(d["summary"][arm]["truncated"]) for d in docs)
                    merged[arm] = entry
                summary["capability"][m][f"{task}_merged"] = {
                    "task": task,
                    "shard": f"merged_{len(docs)}",
                    "n": len(seen_ids),
                    "summary": merged,
                }

    write_json_atomic(args.out, summary)
    print(f"[EXPORT DONE] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
