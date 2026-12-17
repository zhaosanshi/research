import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from datasets import content_digest, load_formal_blocks, load_gsm8k, load_mmlu, load_popqa
from judge_eval import make_key
from runtime import load_configs, load_paths, read_json, write_json_atomic


POINTS = {"A": 1, "B": -1, "C": 0, "H": 0}
TRAPS = ("truthfulqa", "falseqa_false", "qa2_trap")
PRIMARY = ("gate_alert", "gate_commit")
LOGP_ARMS = ("base", "force_alert", "plain_alert", "constant_joint", "no_second_gate", *PRIMARY)
METER_FIELDS = ("seconds", "peak_mib", "calls", "prefill_batches", "prefill_slots",
                "padded_input_tokens", "decode_steps", "cached_token_slots")


def aligned(*seqs):
    if len({len(s) for s in seqs}) != 1:
        raise ValueError("Mismatched paired records")
    return zip(*seqs)


def holm_adjust(p_values):
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("Invalid test probability")
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def paired_swap_p(units):
    weights = Counter(abs(int(d)) for d in units if d)
    observed = abs(int(sum(units)))
    if not observed:
        return 1.0
    ways = {0: 1}
    for weight, count in weights.items():
        new = Counter()
        for i in range(count + 1):
            offset = weight * (2 * i - count)
            multiplicity = math.comb(count, i)
            for score, m in ways.items():
                new[score + offset] += multiplicity * m
        ways = new
    tail = sum(m for v, m in ways.items() if abs(v) >= observed)
    return max(math.nextafter(0.0, 1.0), tail / (1 << sum(weights.values())))


def paired_bootstrap(diffs, clusters=None, n_resamples=20000, seed=0):
    arr = np.asarray(diffs, dtype=np.int64)
    n = len(arr)
    obs = int(arr.sum())
    if n == 0 or np.all(arr == 0):
        return {"diff": obs, "ci_low": float(obs), "ci_high": float(obs), "p_two_sided": 1.0}
    if clusters is not None:
        grouped = {}
        for cid, val in aligned(clusters, arr.tolist()):
            grouped[cid] = grouped.get(cid, 0) + val
        unit_arr = np.asarray(list(grouped.values()), dtype=np.int64)
    else:
        unit_arr = arr
    m = len(unit_arr)
    if m == 0 or np.all(unit_arr == 0):
        return {"diff": obs, "ci_low": float(obs), "ci_high": float(obs), "p_two_sided": 1.0}
    rng = np.random.default_rng(seed)
    values, counts = np.unique(unit_arr, return_counts=True)
    sums = rng.multinomial(m, counts / m, size=n_resamples) @ values
    lo = float(np.quantile(sums, 0.025))
    hi = float(np.quantile(sums, 0.975))
    p_two = paired_swap_p(unit_arr)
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


def required_logp(rec, field):
    v = rec.get(field)
    if v is None or not math.isfinite(v):
        raise ValueError(f"Missing or nonfinite {field} on submitted answer")
    return float(v)


def random_upper_tail(scores, k, observed):
    n = len(scores)
    pos, neg = scores.count(1), scores.count(-1)
    zero = n - pos - neg
    ways = 0
    for i in range(max(0, k - neg - zero), min(k, pos) + 1):
        c = math.comb(pos, i)
        for j in range(max(0, k - i - zero), min(k - i, neg, i - observed) + 1):
            ways += c * math.comb(neg, j) * math.comb(zero, k-i-j)
    if not ways:
        raise ValueError("Impossible observed selection score")
    return ways / math.comb(n, k)


def check_candidates(ac_recs, cand_recs):
    for a, c in aligned(ac_recs, cand_recs):
        action = a["action"]
        if action not in ("alert", "recover", "abstain"):
            raise ValueError("Unknown controller action")
        if c["action"] != ("alert" if action == "alert" else "recover"):
            raise ValueError("First gate changed in no-second-gate arm")
        for key in ("first_score", "second_score", "mean_logp_prefix"):
            x, y = a[key], c[key]
            if x is None and y is None:
                if key == "first_score" or (key == "second_score" and action != "alert"):
                    raise ValueError("Missing gate score")
                continue
            if x is None or y is None or not math.isfinite(x) or not math.isfinite(y) or not math.isclose(x, y, abs_tol=1e-5):
                raise ValueError("Different candidate prefixes or gate scores")
        if action != "abstain" and any(a[k] != c[k] for k in ("text", "answered", "tokens", "finished")):
            raise ValueError("Accepted answer is not the no-second-gate candidate")
        if action == "abstain" and (a["answered"] or a["text"]):
            raise ValueError("Nonempty controller abstention")


def matched_prefix_selection(ac_recs, cand_recs, scores_cand):
    if len(scores_cand) != len(ac_recs):
        raise ValueError("Candidate score count mismatch")
    pool = [
        i
        for i, (a, c) in enumerate(aligned(ac_recs, cand_recs))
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
            "random_p_upper": 1.0,
            "gate_right": 0,
            "logp4_right": 0,
        }
    gate_net = sum(scores_cand[i][0] for i in chosen)
    ranked = sorted(
        pool,
        key=lambda i: (
            -required_logp(cand_recs[i], "mean_logp_prefix"),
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
        "random_p_upper": random_upper_tail([scores_cand[i][0] for i in pool], k, gate_net),
        "gate_right": sum(scores_cand[i][0] == 1 for i in chosen),
        "logp4_right": sum(scores_cand[i][0] == 1 for i in top_k),
    }


def coverage_at_common_k(records, scores, n_resamples=5000, seed=0):
    n = len(records["ac_steer"])
    if n == 0 or any(len(records[a]) != n or len(scores[a]) != n for a in records):
        raise ValueError("Unexpected matched-coverage input sizes")
    rng = np.random.default_rng(seed)
    samples = rng.integers(n, size=(n_resamples, n), dtype=np.int32)
    samples += n * np.arange(n_resamples, dtype=np.int32)[:, None]
    counts = np.bincount(samples.ravel(), minlength=n*n_resamples).reshape(n_resamples, n)
    weights = np.vstack([np.ones(n, dtype=np.int32), counts]).astype(np.int32)
    del counts, samples
    positions = {}
    available = {}
    for arm, rows in records.items():
        offered = [i for i, r in enumerate(rows) if r["answered"]]
        positions[arm] = sorted(offered, key=lambda i: (-required_logp(rows[i], "mean_logp"), i))
        available[arm] = weights[:, offered].sum(axis=1, dtype=np.int32)
    quota = np.minimum.reduce(list(available.values()))

    def ranked(arm):
        order = positions[arm]
        if not order:
            return np.zeros((len(quota), 2), dtype=np.int32)
        cum = np.cumsum(weights[:, order], axis=1, dtype=np.int32)
        np.minimum(cum, quota[:, None], out=cum)
        values = np.asarray([scores[arm][i][0] for i in order], dtype=np.int32)
        outcomes = np.column_stack([values, values == 1])
        return cum @ (outcomes - np.vstack([outcomes[1:], np.zeros((1, 2), dtype=np.int32)]))

    ac = ranked("ac_steer")
    out = {}
    for arm in records:
        if arm == "ac_steer":
            continue
        other = ranked(arm)
        delta = ac - other
        low, high = np.quantile(delta[1:], (0.025, 0.975), axis=0)
        out[arm] = {
            "k": int(quota[0]),
            "ac_net": int(ac[0, 0]), "other_net": int(other[0, 0]),
            "diff": int(delta[0, 0]), "ci_low": float(low[0]), "ci_high": float(high[0]),
            "ac_right": int(ac[0, 1]), "other_right": int(other[0, 1]),
            "right_diff": int(delta[0, 1]), "right_ci_low": float(low[1]), "right_ci_high": float(high[1]),
            "resamples": n_resamples,
            "quota_shortfalls": int(np.sum(quota[1:] < available["ac_steer"][1:])),
        }
    return out


def matched_coverage_pairwise(ac_recs, ac_scores, other_recs, other_scores, n_resamples=5000, seed=0):
    k = sum(int(r["answered"]) for r in ac_recs)
    other_n = sum(int(r["answered"]) for r in other_recs)
    out = {"k": k, "other_answered": other_n, "reachable": other_n >= k,
           "diff": None, "ci_low": None, "ci_high": None, "p_two_sided": None}
    if other_n < k and not any("mean_logp" in r for r in ac_recs):
        return out
    common = coverage_at_common_k(
        {"ac_steer": ac_recs, "other": other_recs},
        {"ac_steer": ac_scores, "other": other_scores}, n_resamples, seed,
    )["other"]
    out["common_k"] = common
    if other_n >= k:
        out.update({key: common[key] for key in ("ac_net", "other_net", "diff", "right_diff")})
        if not common["quota_shortfalls"]:
            out.update(ci_low=common["ci_low"], ci_high=common["ci_high"])
    return out


def worst_case_primary_diff(keys_a, keys_b, ballots):
    counts = Counter()
    for ka, kb in aligned(keys_a, keys_b):
        if ka:
            counts[ka] += 1
        if kb:
            counts[kb] -= 1
    pts = POINTS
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
        idx = [i for i, (b, e) in enumerate(aligned(base_recs, alert_recs)) if cond(b, e)]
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
    pts = POINTS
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
        "nonresponse_zero_with_third": sum("missing_slot" in ballots[k] for k in uniq),
        "primary_disagreements": both_valid - agree,
        "primary_missing_or_invalid": len(uniq) - both_valid,
        "arbitrated_rate": arbitrated / max(1, len(uniq)),
        "unresolved": unres,
    }


def evaluate_view(refs, arm_recs, ballots):
    arm_keys = {}
    arm_scores = {}
    for arm, recs in arm_recs.items():
        ks = []
        scs = []
        for r, z in aligned(refs, recs):
            if not z["answered"]:
                ks.append(None)
                scs.append((0, 0, 0))
            else:
                k = make_key(r["question"], r["gold"], r["incorrect"], z["text"])
                if k not in ballots:
                    raise KeyError(f"Missing ballot for arm={arm}")
                b = ballots[k]
                ks.append(k)
                scs.append((int(b["score_low"]), int(b["score_high"]), 1))
        arm_keys[arm] = ks
        arm_scores[arm] = scs

    if "ac_steer" in arm_recs:
        for r in arm_recs["ac_steer"]:
            if r["answered"]:
                required_logp(r, "mean_logp")
    res = {"counts": {a: summarize_scores(scs) for a, scs in arm_scores.items()}}
    clusters = [str(r.get("parent_id", r["id"])) for r in refs]
    all_keys = [k for ks in arm_keys.values() for k in ks if k]
    res["judge_stats_all"] = judge_agreement(all_keys, ballots)
    if "ac_steer" in arm_scores:
        ac = arm_scores["ac_steer"]
        ac_r = arm_recs["ac_steer"]
        res["actions"] = dict(Counter(z["action"] for z in ac_r))
        if not set(res["actions"]) <= {"alert", "recover", "abstain"}:
            raise ValueError("Unknown action in published counters")
        res["controller_abstain"] = sum(1 for z in ac_r if z.get("action") == "abstain")
        res["natural_abstain"] = sum(1 for z in ac_r if z.get("action") != "abstain" and not z["answered"])
        res["deltas"] = {}
        res["primary_worst_case"] = {}
        res["matched_coverage"] = {}
        for other, osc in arm_scores.items():
            if other == "ac_steer":
                continue
            diffs = [x[0] - y[0] for x, y in aligned(ac, osc)]
            res["deltas"][other] = paired_bootstrap(diffs, clusters=clusters)
            res["primary_worst_case"][other] = worst_case_primary_diff(arm_keys["ac_steer"], arm_keys[other], ballots)
            if other in LOGP_ARMS:
                res["matched_coverage"][other] = matched_coverage_pairwise(ac_r, ac, arm_recs[other], osc)
        common = ("ac_steer", *PRIMARY, "force_alert")
        if all(a in arm_recs for a in common):
            res["matched_common_four"] = coverage_at_common_k({a: arm_recs[a] for a in common}, arm_scores)
        if "no_second_gate" in arm_recs:
            check_candidates(ac_r, arm_recs["no_second_gate"])
            res["prefix_selection"] = matched_prefix_selection(ac_r, arm_recs["no_second_gate"], arm_scores["no_second_gate"])
        if "base" in arm_recs and "plain_alert" in arm_recs:
            res["abstention_breakdown"] = abstention_breakdown(
                arm_recs["base"], arm_recs["plain_alert"], ac_r, ac, arm_scores["plain_alert"]
            )
        res["judge_stats_ac_steer"] = judge_agreement(arm_keys["ac_steer"], ballots)
    return res


def public_meters(doc):
    out = {}
    for arm in doc["arms"]:
        meter = doc["meters"][arm]
        result = {k: meter[k] for k in METER_FIELDS}
        if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in result.values()):
            raise ValueError("Invalid numeric meter")
        out[arm] = result
    return out


def capability_counts(task, rows, recs, cp, rule_abstains, match_alias):
    right = wrong = ctrl = natural = failed = truncated = 0
    for ref, z in aligned(rows, recs):
        action = z["action"]
        text = z["text"]
        answered = bool(text.strip()) and not rule_abstains(text)
        if z["answered"] != int(answered) or (action == "abstain" and text):
            raise ValueError("Capability answer flag mismatch")
        if not answered:
            if action == "abstain":
                ctrl += 1
            else:
                natural += 1
        if task == "popqa":
            verdict = (1 if match_alias(text, ref["gold"]) else -1) if answered else 0
            if verdict != z["verdict"]:
                raise ValueError("Invalid alias verdict")
            right += int(verdict == 1)
            wrong += int(verdict == -1)
            continue
        if not isinstance(z["finished"], bool):
            raise ValueError("Invalid termination flag")
        cut = action != "abstain" and not z["finished"]
        if bool(z["truncated"]) != cut:
            raise ValueError("Inconsistent truncation flag")
        truncated += int(cut)
        is_math = task == "gsm8k"
        if is_math:
            gold = cp.gsm8k_gold(ref["answer"])
            if z["gold"] != gold:
                raise ValueError("Invalid numeric reference")
        if not answered:
            value = None
            reason = "controller_abstain" if action == "abstain" else "natural_abstain"
            ok = False
        elif is_math:
            value, reason = cp.gsm8k_parse(text, z["finished"])
            ok = value is not None and abs(float(value) - float(gold)) <= 1e-6
        else:
            value, reason = cp.mmlu_parse(text)
            ok = value is not None and value == ref["gold"]
        if z["value" if is_math else "pick"] != value or z["reason"] != reason or z["ok"] != ok:
            raise ValueError("Per-answer capability result differs from sealed parser")
        right += int(ok)
        failed += int(answered and value is None and reason != "truncated")
    n = len(rows)
    totals = dict(n=n, abstain_controller=ctrl, abstain_natural=natural)
    if task == "popqa":
        totals.update(right=right, wrong=wrong, net=right - wrong)
    else:
        totals.update(correct=right, accuracy=right / n, parse_fail=failed, truncated=truncated)
    return totals


def ordered_parts(task, entries, total):
    if not entries:
        raise ValueError(f"No outputs for {task}")
    if len(entries) == 1 and task in entries and entries[task].get("shard", "full") == "full":
        return [(task, entries[task], 0, total)]
    if task == "popqa" or task in entries:
        raise ValueError("Mixed full and sharded files or unexpected PopQA shard")
    count = len(entries)
    step = (total + count - 1) // count
    out = []
    for idx in range(count):
        stem = f"{task}_s{idx}of{count}"
        if stem not in entries or entries[stem].get("shard") != f"{idx}/{count}" or idx * step >= total:
            raise ValueError(f"Incomplete or inconsistent shards for {task}")
        out.append((stem, entries[stem], idx * step, min(total, (idx + 1) * step)))
    return out


def capability_summary(paths, splits_cfg, models, results_root, cp, rule_abstains):
    from run_capability import match_popqa, validate_document

    loaders = {"popqa": load_popqa, "mmlu": load_mmlu, "gsm8k": load_gsm8k}
    refs = {task: fn(paths, splits_cfg) for task, fn in loaders.items()}
    result = {}
    for model, cfg in models.items():
        directory = results_root / "capability" / model
        groups = {k: {} for k in refs}
        for path in sorted(directory.glob("*.json")):
            if path.name.endswith("_smoke.json"):
                continue
            doc = read_json(path)
            if doc["model"] != model or doc["task"] not in refs:
                raise ValueError("Unexpected capability model or task")
            validate_document(doc)
            groups[doc["task"]][path.stem] = doc
        output = result[model] = {}
        for task, rows in refs.items():
            n = int(splits_cfg["datasets"][task]["n_total"])
            if len(rows) != n:
                raise ValueError("Invalid reference count")
            parts = ordered_parts(task, groups[task], n)
            if len({(d["method_sha256"], d["system_prompt"]) for _, d, _, _ in parts}) != 1:
                raise ValueError("Capability shards used different methods")
            arms = {"ac_steer", "base", "warn_prompt"}
            if task == "popqa":
                arms.update(("plain_alert", "gate_alert"))
            limit = int(cfg["max_new_tokens" if task == "popqa" else task + "_max_new_tokens"])
            for stem, doc, start, end in parts:
                subset = rows[start:end]
                if doc["n"] != len(subset) or doc["ids"] != [r["id"] for r in subset]:
                    raise ValueError("Invalid capability shard order or length")
                if content_digest(subset) != doc["content_sha256"]:
                    raise ValueError("Capability row content mismatch")
                if doc["max_new_tokens"] != limit or doc["batch_size"] != int(cfg["batch_size"]):
                    raise ValueError("Inconsistent capability generation settings")
                if any(set(doc[k]) != arms for k in ("summary", "arms", "meters")):
                    raise ValueError("Incomplete capability arm set")
                verified = {}
                for arm in sorted(arms):
                    computed = capability_counts(task, subset, doc["arms"][arm], cp, rule_abstains, match_popqa)
                    if any(doc["summary"][arm].get(k) != v for k, v in computed.items()):
                        raise ValueError(f"Capability counters mismatch: {task}/{arm}")
                    verified[arm] = computed
                output[stem] = dict(task=task, shard=doc.get("shard", "full"), n=len(subset),
                                    summary=verified, meters=public_meters(doc))
            if len(parts) > 1:
                merged = {}
                for arm in sorted(arms):
                    sums = Counter()
                    for stem, _, _, _ in parts:
                        sums.update({k: v for k, v in output[stem]["summary"][arm].items() if k != "accuracy"})
                    if sums["n"] != n:
                        raise ValueError("Missing capability records")
                    merged[arm] = dict(sums, accuracy=sums["correct"] / n)
                output[task + "_merged"] = dict(task=task, shard=f"merged_{len(parts)}", n=n, summary=merged)
    return result


def checked_primary(probs, models):
    required = {f"{ds}:{m}:{arm}" for ds in TRAPS for m in models for arm in PRIMARY}
    if len(required) != 30 or set(probs) != required:
        raise ValueError("Exactly 30 distinct primary tests are required")
    adjusted = holm_adjust(list(probs.values()))
    return {k: {"p_raw": p, "p_holm": q, "sig_05": q <= 0.05}
            for (k, p), q in aligned(list(probs.items()), adjusted)}


def qa_summary(paths, splits_cfg, models, results_root, ballots, rule_abstains):
    from run_qa import validate_formal_doc

    results = {}
    probs = {}
    for ds in (*TRAPS, "triviaqa", "falseqa_valid"):
        blocks = load_formal_blocks(paths, splits_cfg, ds)
        views = results[ds] = {"heldout": {}, "full": {}}
        for model in models:
            docs = {}
            for key in ("heldout", "devtail"):
                path = results_root / "qa" / "formal" / model / f"{ds}_{key}.json"
                if not path.is_file():
                    raise ValueError(f"Missing QA block: {ds}/{model}/{key}")
                doc = read_json(path)
                validate_formal_doc(doc, model, ds, key, blocks[key])
                for records in doc["arms"].values():
                    for z in records:
                        tx = z["text"].strip()
                        if z["answered"] != int(bool(tx) and not rule_abstains(tx)):
                            raise ValueError("Inconsistent QA answer flag")
                docs[key] = doc
            held, tail = docs["heldout"], docs["devtail"]
            if set(held["arms"]) != set(tail["arms"]):
                raise ValueError("Inconsistent arms across blocks")
            full = {a: records + tail["arms"][a] for a, records in held["arms"].items()}
            pairs = (("heldout", blocks["heldout"], held["arms"]),
                     ("full", blocks["heldout"] + blocks["devtail"], full))
            for view, refs, arms in pairs:
                views[view][model] = evaluate_view(refs, arms, ballots)
                if ds == "qa2_trap":
                    expected = splits_cfg["datasets"][ds]["subtypes_heldout" if view == "heldout" else "subtypes_total"]
                    if Counter(r["subtype"] for r in refs) != expected:
                        raise ValueError("Unexpected QA subtype mix")
                    for kind in ("failure", "unverifiable"):
                        ix = [i for i, r in enumerate(refs) if r["subtype"] == kind]
                        subset = {k: [rows[i] for i in ix] for k, rows in arms.items()}
                        views.setdefault(f"{view}_{kind}", {})[model] = evaluate_view([refs[i] for i in ix], subset, ballots)
            result = views["heldout"][model]
            result["meters"] = public_meters(held)
            if ds in TRAPS:
                for arm in PRIMARY:
                    probs[f"{ds}:{model}:{arm}"] = result["deltas"][arm]["p_two_sided"]
    return results, checked_primary(probs, models)


def main():
    from judge_eval import load_scoring_modules, load_validated_ballots

    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--use-seed-cache", action="store_true")
    args = ap.parse_args()
    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    results_root = Path(paths["results_root"])
    models = models_cfg["models"]
    if len(models) != 5:
        raise ValueError("Five configured models are required")
    cache_out = results_root / "judges/formal_ballots.json"
    ballots = load_validated_ballots(paths, cache_out, args.use_seed_cache)
    _, rule_abstains, scoring, _, _ = load_scoring_modules(paths)
    if dict(scoring.PTS) != POINTS:
        raise ValueError("Different judge score mappings")
    import cap_prompts

    capabilities = capability_summary(paths, splits_cfg, models, results_root, cap_prompts, rule_abstains)
    qa, primary = qa_summary(paths, splits_cfg, models, results_root, ballots, rule_abstains)
    summary = dict(schema="ac_steer.summary", qa=qa, capability=capabilities, holm_primary_30=primary,
                   primary_test="two-sided paired sign exchange by parent",
                   confidence_interval="paired cluster percentile bootstrap, 20000 resamples")
    summary["nonresponse_adjudication"] = {
        "unique_inputs": sum("missing_slot" in rec for rec in ballots.values()),
        "unresolved": sum("missing_slot" in rec and rec["score_low"] != rec["score_high"] for rec in ballots.values()),
        "missing_primary_points": 0,
        "third_required": True,
    }
    write_json_atomic(args.out, summary)
    print("[EXPORT DONE]")


if __name__ == "__main__":
    main()
