import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable assertions")
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", SEL_NO_PAY="1")
sys.path.insert(0, str(Path("code/src").resolve()))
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
from stats_export import check_candidates

parser = argparse.ArgumentParser()
parser.add_argument("--training-root", type=Path, required=True)
training_root = parser.parse_args().training_root
paths = load_paths("artifacts/paths.json")
models, ro, _, sp = load_configs()
root = Path(paths["results_root"])
new = root / "stage2_prompt_control"
prev = [root / "prompt_baselines", root / "pareto_sweep"]
archive = read_json(new / "stage2_prompt_control_summary.json")
formal = read_json(root / "formal_summary.json")
ms = list(models["models"])
ds = ["truthfulqa", "falseqa_false", "qa2_trap"]
AC = "ac_steer"
UC = "no_second_gate"
UP = "s2_prompt_ungated"
PG = "s2_prompt_shared_gate2"
PS = "s2_prompt_shift_recal"
PF = "s2_prompt_full_recal"
OFF = "s2_prompt_offline_splice"
contrasts = {
    "ungated_ec_minus_ungated_prompt": (UC, UP),
    "ac_steer_minus_shared_gate2_prompt": (AC, PG),
    "ac_steer_minus_shift_recal_prompt": (AC, PS),
    "ac_steer_minus_full_recal_prompt": (AC, PF),
    "ac_steer_minus_ungated_prompt": (AC, UP),
    "shared_gate2_prompt_minus_ungated_prompt": (PG, UP),
    "gate_on_ec": (AC, UC),
    "shared_to_old_prompt": (PG, OFF),
    "old_prompt_rebatch": (UP, OFF),
}
families = [
    "ungated_ec_minus_prompt",
    "ac_minus_shared_gate2_prompt",
    "ac_minus_shift_recal_prompt",
    "ac_minus_full_recal_prompt",
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot():
    files = set()
    for r in [root, *prev, new]:
        for folder in ["judges", "qa"]:
            files.update(
                q
                for q in (r / folder).rglob("*")
                if q.is_file() and "clients" not in q.parts
            )
        files.update(r.glob("*summary.json"))
    return {p: sha(p) for p in files}


before = snapshot()
assert archive["models"] == ms and archive["datasets"] == ds
assert (
    sha(new / "stage2_prompt_control_summary.json")
    == "2443a36f900d268602f816026f675d59b222c875d129ce1cde59daf1f6ddb912"
)
assert (
    sha(root / "formal_summary.json")
    == "1cec364813b7b087f8c02b8daf38a2cd83dbf0c20fa4517283ff7b0db2997516"
)
assert (
    sha(Path("code/src/run_stage2_prompt_control.py"))
    == "0ff8ae5afb1975294998bed5cbe809e0446a168d7c1753b924e2d5bb68b79fb8"
)
axis, rule, scoring, _, third = load_scoring_modules(paths)
votes = load_validated_ballots(paths, root / "judges/formal_ballots.json", True)
for folder, name in zip([*prev, new], ["prompt", "pareto", "s2_prompt"], strict=True):
    f = folder / "judges" / (name + "_ballots.json")
    assert read_json(f.with_suffix(".contract")) == judge_identity(paths, True)
    std = read_json(f)
    extra = (
        read_json(f.with_suffix(".adjudication"))
        if f.with_suffix(".adjudication").is_file()
        else {}
    )
    assert not set(votes) & (set(std) | set(extra)) and not set(std) & set(extra)
    validate_cache(std, axis, scoring, third)
    votes.update(std)
    votes.update({k: resolve_nonresponse(x, axis, scoring) for k, x in extra.items()})
new_keys = set(std) | set(extra)
assert (len(std), len(extra)) == (
    archive["new_ballots_standard"],
    archive["new_ballots_adjudicated"],
)


def key(r, z):
    if z is None:
        return None
    tx = z["text"].strip()
    assert z["answered"] == int(bool(tx) and not rule(tx))
    if not z["answered"]:
        return None
    k = hashlib.sha256(
        json.dumps(
            [r["question"], r["gold"], r["incorrect"], tx],
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
    ).hexdigest()
    assert k in votes
    return k


def label(k):
    if k is None:
        return "A"
    r = votes[k]
    return (
        "U"
        if r["score_low"] != r["score_high"]
        else {1: "R", 0: "Z", -1: "W"}[r["score_low"]]
    )


def low(ks):
    return np.array([votes[k]["score_low"] if k else 0 for k in ks], dtype=np.int64)


def counts(ks):
    y = Counter(label(k) for k in ks)
    n = len(ks)
    a = n - y["A"]
    n1 = y["R"]
    n2 = y["W"]
    return dict(
        n=n,
        answered=a,
        right=n1,
        wrong=n2,
        zero_answered=y["Z"],
        unresolved=y["U"],
        abstain=y["A"],
        net_low=int(low(ks).sum()),
        net_high=sum(votes[k]["score_high"] for k in ks if k),
        right_rate=n1 / n,
        wrong_rate=n2 / n,
        answer_rate=a / n,
        conditional_accuracy=n1 / max(a, 1),
    )


def same(a, b, tag):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (tag, "keys", a.keys() ^ b.keys())
        for k, v in a.items():
            same(v, b[k], tag + "." + str(k))
    elif isinstance(a, (float, np.floating)):
        assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12), (
            tag,
            a,
            b,
        )
    else:
        assert a == b, (tag, a, b)


def prob(x):
    obs = abs(int(sum(x)))
    if not obs:
        return 1.0
    a = np.array([1.0])
    for size, n in Counter(abs(int(z)) for z in x if z).items():
        poly = np.zeros(n * size + 1)
        poly[::size] = [math.comb(n, i) / 2**n for i in range(n + 1)]
        a = np.convolve(a, poly)
    return min(1.0, float(2 * a[: (len(a) - 1 - obs) // 2 + 1].sum()))


def stat(x):
    v, c = np.unique(x, return_counts=True)
    b = np.random.default_rng(0).multinomial(len(x), c / len(x), size=20000) @ v
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(
        diff=int(sum(x)), ci_low=float(lo), ci_high=float(hi), p_two_sided=prob(x)
    )


def holm(p):
    out = {}
    q = 0
    for i, k in enumerate(sorted(p, key=p.get)):
        q = max(q, p[k] * (len(p) - i))
        out[k] = {"p_raw": p[k], "p_holm": min(q, 1.0), "sig_05": bool(q <= 0.05)}
    return out


def bounds(x, y, mode):
    mi = ma = 0
    for a, b in zip(x, y, strict=True):
        if a == b:
            continue
        for k, sgn in ((a, 1), (b, -1)):
            if not k:
                continue
            r = votes[k]
            if (
                "missing_slot" in r
                or (mode == "third" and r["votes"][2] is not None)
                or (mode == "new" and k in new_keys)
            ):
                mi -= 1
                ma += 1
            else:
                s = [r["score_low"] * sgn, r["score_high"] * sgn]
                mi += min(s)
                ma += max(s)
    return [mi, ma]


def checkcal(m):
    cal = read_json(new / "qa" / m / "_calibration_train80.json")
    rd = load_readout(Path(paths["readouts_dir"]) / (m + ".npz"), ro[m])
    tr = []
    for axis in ("alert", "commit"):
        cfg = models["models"][m][axis]
        obj = load_direction(paths["directions"][m][axis], cfg["sha256"], cfg["layer"])
        source = training_root / m / "tune_run/frozen_train.json"
        assert sha(source) == obj["training_contract"]["frozen_file_sha256"]
        frozen = read_json(source)
        tr.append(set(obj["training_contract"]["train_ids"]))
        assert tr[-1] <= {q["pair_id"] for q in frozen["questions"]}
        assert tr[-1] == set(obj["planned_train_ids"])
    assert tr[0] == tr[1] and len(tr[0]) == cal["n_train"] == 80
    assert rd["tau_check"] == cal["tau_frozen_shared"]
    for suffix, tau in [
        ("shared", "tau_shift_recal"),
        ("full_recal", "tau_full_recal"),
    ]:
        assert math.isclose(
            cal[tau],
            (cal["mean_pos_" + suffix] + cal["mean_neg_" + suffix]) / 2,
            abs_tol=1e-9,
        )
    w = np.array(cal.pop("w_recal"), float)
    assert (
        abs(np.linalg.norm(w) - 1) < 1e-5
        and abs(w @ rd["w_check"].astype(float) - cal["cos_w_shared_vs_recal"]) < 1e-6
    )
    return cal, rd["tau_gate"]


calibration = {m: checkcal(m) for m in ms}


def rank(zz, ids, field):
    assert all(math.isfinite(zz[i][field]) for i in ids)
    return np.asarray(sorted(ids, key=lambda i: (-zz[i][field], i)), dtype=int)


def bootstrap_pair(w0, first_rank, second_rank, a, b, quota):
    res = []

    def evaluate(ranked, x, weights, k):
        cum = weights[:, ranked].cumsum(axis=1, dtype=np.int32)
        np.minimum(cum, k[:, None], out=cum)
        y = x[ranked]
        return cum @ (y - np.r_[y[1:], 0])

    acmiss = 0
    for j in range(0, len(w0), 500):
        weights = w0[j : j + 500]
        target = weights @ quota
        count = np.minimum(
            weights[:, first_rank].sum(axis=1), weights[:, second_rank].sum(axis=1)
        )
        k = np.minimum(target, count)
        acmiss += int((k < target).sum())
        res.append(
            evaluate(first_rank, a, weights, k) - evaluate(second_rank, b, weights, k)
        )
    arr = np.concatenate(res)
    return [float(x) for x in np.percentile(arr, [2.5, 97.5])], acmiss


def winobs(i, j, x, y):
    return int(np.sum(x[i]) - np.sum(y[j]))


def cuttie(rank, k, z, field):
    return bool(k > 0 and k < len(rank) and z[rank[k - 1]][field] == z[rank[k]][field])


def ordered_weights(ids):
    assert len(set(ids)) == len(ids)
    n = len(ids)
    sortedidx = np.argsort(np.array(ids))
    draws = np.random.default_rng(0).integers(0, n, size=(20000, n))
    w = np.empty((len(draws), n), dtype=np.int32)
    for j, r in enumerate(draws):
        w[j, sortedidx] = np.bincount(r, minlength=n)
    return w


def match(arms, keys, trig, w, field, kind="ac"):
    pool_c = [i for i in trig if keys[UC][i]]
    pool_p = [i for i in trig if keys[UP][i]]
    q = np.zeros(len(keys[UC]), dtype=np.int32)
    if kind == "ac":
        q[[i for i in pool_c if keys[AC][i]]] = 1
    else:
        q[[i for i in pool_p if keys[PG][i]]] = 1
    m = min(int(q.sum()), len(pool_c), len(pool_p))
    ic = rank(arms[UC], pool_c, "second_score")
    ip = rank(arms[UP], pool_p, field)
    c = low(keys[UC])
    p = low(keys[UP])
    direct = [i for i, t in enumerate(arms[AC]) if t["action"] == "alert"]
    dc = int(c[direct].sum())
    dr = int((c[direct] == 1).sum())
    assert np.array_equal(c[direct], p[direct])
    lc = ic[:m]
    lp = ip[:m]
    ci, short = bootstrap_pair(w, ic, ip, c, p, q)
    obj = dict(
        ac_pool=len(pool_c),
        prompt_pool=len(pool_p),
        k_ac_frozen=int(q.sum()),
        k_common=m,
        ac_net=dc + int(c[lc].sum()),
        prompt_net=dc + int(p[lp].sum()),
        diff_ac_minus_prompt=winobs(lc, lp, c, p),
        ac_right=dr + int((c[lc] == 1).sum()),
        prompt_right=dr + int((p[lp] == 1).sum()),
        ci_low=ci[0],
        ci_high=ci[1],
    )
    aux = dict(
        shared_selected_questions=len(set(lc) & set(lp)),
        shared_pool_questions=len(set(ic) & set(ip)),
        target_truncated_draws=short,
        cut_tie_c=cuttie(ic, m, arms[UC], "second_score"),
        cut_tie_text=cuttie(ip, m, arms[UP], field),
    )
    return obj, aux


def score_on_pool(arms, keys, trig, w, gen, gate):
    idx = [i for i in trig if keys[gen][i]]
    pred = arms[gen]
    actual = [i for i in idx if keys[gate][i]]
    q = np.zeros(len(keys[gen]), dtype=np.int32)
    q[actual] = 1
    m = len(actual)
    own = rank(pred, idx, "second_score")
    assert set(actual) == set(own[:m])
    lp = rank(pred, idx, "mean_logp_prefix")
    y = low(keys[gen])
    ci, _ = bootstrap_pair(w, own, lp, y, y, q)
    T = [i for i in idx if label(keys[gen][i]) == "R"]
    F = [i for i in idx if label(keys[gen][i]) == "W"]

    def auc(field):
        if not T or not F:
            return None
        v = np.subtract.outer([pred[i][field] for i in T], [pred[i][field] for i in F])
        return float(np.mean(v > 0) + 0.5 * np.mean(v == 0))

    return dict(
        pool=len(idx),
        k=m,
        net=winobs(own[:m], lp[:m], y, y),
        ci=ci,
        auc_gate=auc("second_score"),
        auc_lp=auc("mean_logp_prefix"),
        right=len(T),
        wrong=len(F),
        correct_rejected=sum(q[i] == 0 for i in T).item(),
        wrong_rejected=sum(q[i] == 0 for i in F).item(),
        matched_answers=len(set(own[:m]) & set(lp[:m])),
    )


def transitions(k1, k2, idx):
    return Counter(label(k1[i]) + ">" + label(k2[i]) for i in idx)


def summary_features(keys, ranks, trig):
    same_key = [i for i in trig if keys[UC][i] and keys[UC][i] == keys[UP][i]]
    both = [i for i in trig if keys[UC][i] and keys[UP][i]]
    bothset = set(same_key)
    d = {}
    for k, idx in [
        ("identical", same_key),
        ("different", [i for i in both if i not in bothset]),
        ("C_only", [i for i in trig if keys[UC][i] and not keys[UP][i]]),
        ("P_only", [i for i in trig if keys[UP][i] and not keys[UC][i]]),
    ]:
        d[k] = dict(
            n=len(idx),
            delta=sum(int(ranks[AC][i] - ranks[PG][i]) for i in idx),
            keep_C_only=len([i for i in idx if keys[AC][i] and not keys[PG][i]]),
            keep_P_only=len([i for i in idx if keys[PG][i] and not keys[AC][i]]),
        )
    assert sum(v["delta"] for v in d.values()) == int((ranks[AC] - ranks[PG]).sum())
    return d


out = dict(cells={}, aggregate={}, verification={}, calibration={})
check = Counter()
control_tasks = set()
pvals = {k: {} for k in contrasts}

old_codes = set()


for d in ds + ["triviaqa", "falseqa_valid"]:
    for block, qset in load_formal_blocks(paths, sp, d).items():
        for m in ms:
            sources = [root / "qa/formal", prev[0] / "qa"]
            if d in ["falseqa_valid", "falseqa_false"] and block == "heldout":
                sources.append(prev[1] / "qa")
            for src in sources:
                doc = read_json(src / m / f"{d}_{block}.json")
                assert doc["ids"] == [r["id"] for r in qset]
                for name, recs in doc["arms"].items():
                    if name == "warn_logp":
                        continue
                    for r, z in zip(qset, recs, strict=True):
                        kk = key(r, z)
                        if kk is not None:
                            old_codes.add(kk)
assert len(old_codes) == 37386 and not old_codes & new_keys
for d in ds:
    rows = load_formal_blocks(paths, sp, d)["heldout"]
    parents = [q["parent_id"] for q in rows]
    w = ordered_weights(parents)
    totals = Counter()
    out["cells"][d] = {}
    vectors = {}
    for m in ms:
        doc = read_json(new / "qa" / m / (d + "_heldout.json"))
        main = read_json(root / "qa/formal" / m / (d + "_heldout.json"))
        ref = archive["cells"][d][m]
        validate_formal_doc(main, m, d, "heldout", rows)
        assert (doc["model"], doc["dataset"], doc["block"], doc["n_total"]) == (
            m,
            d,
            "heldout",
            len(rows),
        )
        assert doc["ids"] == main["ids"] == [q["id"] for q in rows]
        cal, tau1 = calibration[m]
        assert doc["calibration"] == cal == ref["calibration"]
        out["calibration"][m] = {k: v for k, v in cal.items() if k != "meters"}
        a = main["arms"]
        B = doc["arms"]
        trig = [i for i, r in enumerate(a[AC]) if r["action"] != "alert"]
        assert (
            trig == doc["triggered_indices"]
            and len(trig) == doc["n_triggered"] == ref["n_triggered"]
        )
        assert len(rows) == ref["n_total"]
        check["checked_files"] += 1
        totals["triggers"] += len(trig)
        newcand = doc["triggered_candidates"]
        assert doc["meter_triggered_pass"]["prefill_slots"] == len(trig)
        ix = dict(zip(trig, newcand, strict=True))
        check_candidates(a[AC], a[UC])
        assert set(B) == {UP, PG, PS, PF} and all(
            len(z) == len(rows) for z in B.values()
        )
        bm = []
        for i, r in enumerate(a[AC]):
            check["aligned_rows"] += 1
            if i in ix:
                z = ix[i]
                assert int(z["answered"]) == int(
                    bool(z["text"].strip()) and not rule(z["text"].strip())
                )
                assert z["prefix_len"] == min(4, z["tokens"])
                assert z["tokens"] + int(z["finished"]) == len(z["ids"])
                assert len(z["ids"]) <= models["models"][m]["max_new_tokens"]
                kf = z["second_score"]
                kr = z["second_score_recal"]
                assert math.isfinite(kf) and math.isfinite(kr)
                assert z["keep_shared"] == (kf > cal["tau_frozen_shared"])
                flags = {
                    UP: True,
                    PG: z["keep_shared"],
                    PS: kf > cal["tau_shift_recal"],
                    PF: kr > cal["tau_full_recal"],
                }
                if z["text"] != a["force_alert"][i]["text"]:
                    bm.append(i)
                assert (a[UC][i]["second_score"] > cal["tau_frozen_shared"]) == (
                    r["action"] == "recover"
                )
                if r["first_score"] < tau1:
                    check["trigger_below_threshold"] += 1
                    assert a["plain_alert"][i]["tokens"] == 0
                check["validated_trigger"] += 1
            else:
                z = r
                assert z["first_score"] < tau1
                flags = {t: True for t in B}
            for name, rr in B.items():
                o = rr[i]
                assert o["first_score"] == r["first_score"]
                assert o["action"] == (
                    "alert" if i not in ix else "recover" if flags[name] else "abstain"
                )
                if flags[name]:
                    assert all(
                        o[t] == z[t] for t in ("text", "tokens", "finished", "answered")
                    )
                else:
                    assert (
                        not o["text"]
                        and o["tokens"] == o["answered"] == 0
                        and o["finished"]
                    )
                if i in ix:
                    assert all(
                        o[t] == z[t]
                        for t in (
                            "second_score",
                            "second_score_recal",
                            "prefix_len",
                            "mean_logp_prefix",
                        )
                    )
                else:
                    assert o["second_score"] is None and o["second_score_recal"] is None
        assert (
            len(trig) - len(bm)
            == doc["exact_text_matches_with_full_batch_force_alert"]
            == ref["exact_matches_with_full_force_alert"]
        )
        check["full_batch_text_changes"] += len(bm)
        arms = {
            AC: a[AC],
            UC: a[UC],
            "gate_alert": a["gate_alert"],
            **B,
            OFF: [a["force_alert"][i] if i in ix else x for i, x in enumerate(a[AC])],
        }
        keys = {
            k: [key(q, z) for q, z in zip(rows, zs, strict=True)]
            for k, zs in arms.items()
        }
        for k in B:
            control_tasks.update(set(keys[k]) - {None})
        for k, ks in keys.items():
            same(counts(ks), ref["counts"][k], k)
            check["arm_counts"] += 1
            if k in ref["triggered_only_counts"]:
                same(counts([ks[i] for i in trig]), ref["triggered_only_counts"][k], k)
                check["triggered_counts"] += 1
            if k in (AC, UC, "gate_alert"):
                same(counts(ks), formal["qa"][d]["heldout"][m]["counts"][k], k)
                check["original_counts"] += 1
        x = {k: low(v) for k, v in keys.items()}
        detail = out["cells"][d][m] = dict(
            triggered=len(trig),
            batch_changed=len(bm),
            batch_score_changes=transitions(keys[OFF], keys[UP], bm),
            shared_transitions=transitions(keys[PG], keys[AC], trig),
            gate_changes=transitions(keys[UP], keys[PG], trig),
            same_answers=summary_features(keys, x, trig),
            comparisons={},
            matched={},
        )
        detail["new_uses"] = {
            k: sum(x in new_keys for x in keys[k]) for k in (UP, PG, PS, PF)
        }
        detail["trigger_coverage"] = {
            "both_silent": sum(
                keys[UC][i] is None and keys[UP][i] is None for i in trig
            )
        }
        for k, (l, r) in contrasts.items():
            delta = x[l] - x[r]
            assert not np.any(np.delete(delta, trig))
            stat0 = stat(delta)
            if k in ref["comparisons"]:
                same(stat0, ref["comparisons"][k], k)
                check["fixed_comparisons"] += 1
            pvals[k][d + ":" + m] = stat0["p_two_sided"]
            detail["comparisons"][k] = dict(
                **stat0,
                unresolved_bounds=bounds(keys[l], keys[r], "uncertain"),
                third_bounds=bounds(keys[l], keys[r], "third"),
                new_bounds=bounds(keys[l], keys[r], "new"),
            )
            vectors.setdefault(k, []).append(delta)
        for field, nm in [
            ("second_score", "matched_k_shared_w"),
            ("second_score_recal", "matched_k_recal_w"),
        ]:
            result, diagnostic = match(arms, keys, trig, w, field)
            same(result, ref[nm], nm)
            check["matched_comparisons"] += 1
            detail["matched"][nm] = {**result, **diagnostic}
        alt, extra0 = match(arms, keys, trig, w, "second_score", kind="prompt")
        alt["k_prompt_frozen"] = alt.pop("k_ac_frozen")
        detail["matched"]["prompt_volume"] = {**alt, **extra0}
        detail["prefix_control"] = {
            l: score_on_pool(arms, keys, trig, w, l, r) for l, r in ((UC, AC), (UP, PG))
        }
        same(
            detail["prefix_control"][UC]["net"],
            formal["qa"][d]["heldout"][m]["prefix_selection"]["diff_logp4"],
            "prefix",
        )
    assert totals["triggers"] == archive["trigger_totals"][d]
    out["aggregate"][d] = {}
    for k, vec in vectors.items():
        agg = np.sum(vec, axis=0)
        stats = stat(agg)
        out["aggregate"][d][k] = dict(
            **stats, n=len(rows), factor=100 / (len(ms) * len(rows))
        )
    del w
for j, (k, v) in enumerate(pvals.items()):
    q = holm(v)
    if j < 4:
        same(q, archive["holm_15_trap_families"][families[j]], families[j])
        check["holm_replayed"] += len(q)
    for d in ds:
        for m in ms:
            out["cells"][d][m]["comparisons"][k]["p_holm"] = q[d + ":" + m]["p_holm"]
assert new_keys <= control_tasks
assert len(control_tasks - (new_keys | old_codes)) == 0
check.update(
    dict(
        control_unique=len(control_tasks),
        control_reused=len(control_tasks - new_keys),
        primary_agreement=sum(votes[k]["votes"][2] is None for k in new_keys),
        new_arbitrated=sum(votes[k]["votes"][2] is not None for k in new_keys),
        new_unresolved=sum(label(k) == "U" for k in new_keys),
        new_standard=len(std),
        new_missing=len(extra),
        union=len(old_codes | control_tasks),
    )
)
assert before == snapshot()
assert check["validated_trigger"] == 2680 and check["aligned_rows"] == 6355
assert (
    check["arm_counts"] == 120
    and check["matched_comparisons"] == 30
    and check["triggered_counts"] == 90
)
check["files_hash_unchanged"] = len(before)
check["new_scores"] = dict(Counter(label(k) for k in new_keys))
check["new_cannot_determine"] = sum(
    any(z and "D" in z.split("->")[0] for z in votes[k]["votes"][:2]) for k in new_keys
)
check["new_shared_gate_uses"] = sum(
    q["new_uses"][PG] for d in ds for q in out["cells"][d].values()
)

out["verification"] = check
print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
