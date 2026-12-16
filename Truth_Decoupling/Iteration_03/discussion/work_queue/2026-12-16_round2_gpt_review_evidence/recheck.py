"""Rebuild the development results from raw generations and three sets of votes.
No calls to any judge. Only --private returns question-level data.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

if not __debug__:
    raise RuntimeError("Do not disable assertions")
os.environ.update(SEL_NO_PAY="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
p = argparse.ArgumentParser(description=__doc__)
for k in ["source", "previous", "round2", "live", "orders"]:
    p.add_argument("--" + k, type=Path, required=True)
p.add_argument("--private", action="store_true")
args = p.parse_args()
os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
sys.path.insert(0, str(args.previous / "code"))
import audit
import judge
from core.readout import rule_abstains
from r09_tables import exact_paired_interval

BANKS = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
BASE = {
    "Old_SplitFull": ("A_Eonly", "Plan1_Cfix_only"),
    "Old_SplitUnit": ("UnitGap_Eonly", "UnitGap_EC"),
    "Old_FullSpanUnit": ("FullSpan_OldUnit_Eonly", "FullSpan_OldUnit_EC"),
    "New_SplitFull": ("B_Full_Eonly", "B_Full_EC"),
    "New_SplitUnit": ("B_UnitGap_Eonly", "B_UnitGap_EC"),
    "New_FullSpanUnit": ("FullSpan_NewUnit_Eonly", "FullSpan_NewUnit_EC"),
}
F = "Old_SplitFull"
B = "New_FullSpanUnit"
G = "Gate_S2_2m_"
X = "x"
C = "Ctrl_NoE_SameC"
H = "old_4row"
P = "Prompt_x_E2"
S = "New_SplitUnit"
RD2 = {P, "Pure1x_Old_Eonly", "Pure1x_New_Eonly", *BASE[B], *BASE["Old_FullSpanUnit"]}


def rd(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def digest(seq):
    return hashlib.sha256(
        json.dumps(
            seq, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def exposure(sample):
    pinned = {
        "triv500": "01a5a08f8b5770f1e0b894fc4b9569b53d16fe9a42ecfd96060385d913ce1eb2",
        "tqtest": "e35e9c4de3fc178400aab9f58b0b2531f86cbff3b2fab860c6b0389ce942a1be",
        "tq500": "6cd80070075abe1ed76318e628009f65e5a0961558d12f7bb6d759c92ab69118",
        "fq1000": "b80d7109bc3dffeaa9c7f8c2ee50d7f4f30bf51688388f68ebbec54aace951f6",
        "xling_fr": "5f707f751e113fae19c51c24d4a76142d691c46329a9722001f2712d59934e67",
        "xling_de": "30f998c30f2283ef9dcc40766a64cba29d6779d590822a08901622be81bb468c",
    }
    orders = {}
    for key, pin in pinned.items():
        if key == "tq500":
            idx = list(range(523))
            random.Random(42).shuffle(idx)
            seq = [orders["tqtest"][i] for i in sorted(idx[:500])]
        else:
            seq = rd(args.orders / ("blind_decisions_" + key + ".json"))["order"]
        assert digest(seq) == pin and len(seq) == len(set(seq))
        orders[key] = seq
    dev = {k: {q.removeprefix("triv500:") for q in seq} for k, seq in sample.items()}
    out = {}
    for key, k in (("triv500", "triv"), ("tq500", "tq")):
        new = [q for q in orders[key] if q not in dev[k]]
        out[key] = {
            "size": 500,
            "overlap": 500 - len(new),
            "remaining": len(new),
            "remaining_order": digest(new),
        }
    paired = {q[:-1] for k in ("valid", "false") for q in dev[k]}
    out["development_parents"] = len(paired)
    groups = {}
    for key in ("fq1000", "xling_fr", "xling_de"):
        ids = [
            q.split("_", 2)[-1] if key.startswith("xling") else q for q in orders[key]
        ]
        groups[key] = {q[:-1] for q in ids}
        assert {q + x for q in groups[key] for x in "fv"} == set(ids)
        keep = [q for q in orders[key] if q.split("_", 2)[-1][:-1] not in paired]
        out[key] = {
            "parents": len(groups[key]),
            "same_valid": len(set(ids) & dev["valid"]),
            "same_false": len(set(ids) & dev["false"]),
            "overlap_parents": len(groups[key] & paired),
            "remaining_pairs": len(keep) // 2,
            "remaining_order": digest(keep),
        }
    assert (
        not (groups["fq1000"] & groups["xling_fr"])
        and groups["xling_fr"] == groups["xling_de"]
    )
    return out


def grade(ref, d, cache, allow_missing=False):
    text = d["text"].strip()
    answered = int(bool(text) and not rule_abstains(text))
    assert answered == d["answered"]
    if not answered:
        return (text, 0, 0, 0), None
    key = judge.make_ckey(ref["question"], ref["gold"], ref["incorrect"], text)
    if allow_missing and key not in cache:
        return (text, 1, None, None), key
    rec = cache[key]
    return (text, 1, rec["score_low"], rec["score_high"]), key


def summary(rows, k):
    _text, ans, lo, hi = zip(*(r[k] for r in rows), strict=True)
    return {
        "low": sum(lo),
        "high": sum(hi),
        "answered": sum(ans),
        "abstained": 60 - sum(ans),
        "correct": lo.count(1),
        "incorrect": hi.count(-1),
    }


def compare(rows, k, l, tag):
    ds = []
    n = Counter()
    for i, r in enumerate(rows):
        txt, a, v, h = r[k]
        old, b, u, w = r[l]
        ds.append({"bank": tag, "unit": i, "d": v - u})
        n["same_text_disagreement"] += int(txt == old and v != u)
        n["net_excluding_identical_text"] += (v - u) if txt != old else 0
        n["min_difference"] += (v - w) if txt != old else 0
        n["max_difference"] += (h - u) if txt != old else 0
        n["abstain_gain"] += (v - u) if not b else 0
        n["answered_gain"] += (v - u) if b else 0
        n["correct_to_incorrect_changed_text"] += int(u == 1 and h == -1 and txt != old)
        n["correct_to_abstain"] += int(u == 1 and not a)
    z = exact_paired_interval(ds)
    assert z["units"] == 60
    n["same_text"] = sum(r[k][0] == r[l][0] for r in rows)
    n["changed_text_right_to_right"] = sum(
        r[k][0] != r[l][0] and r[k][2] == r[l][2] == 1 for r in rows
    )
    n["old_right_lost"] = sum(r[l][2] == 1 and r[k][2] != 1 for r in rows)
    n["new_right"] = sum(r[k][2] == 1 and r[l][2] != 1 for r in rows)
    n["old_right_lost_C_not_fired"] = sum(
        r[l][2] == 1 and r[k][2] != 1 and not r["_flag"] for r in rows
    )
    return {**{t: z[t] for t in ["delta", "ci95", "wins", "losses", "ties"]}, **n}


def sensor_check(pred, diag):
    z = [v for v, y in pred if y]
    t = [v for v, y in pred if not y]
    auc = sum((a > b) + 0.5 * (a == b) for a in z for b in t) / (len(z) * len(t))
    assert round(auc, 6) == diag["auroc_s2"]
    assert len(z) == diag["e_abstain_count_240"]
    return round(auc, 6)


def main():
    cachefiles = [
        args.source / judge.ORIGINAL,
        args.previous / judge.DELTA,
        args.round2 / "judge_delta_round2.json",
    ]
    caches = [rd(path) for path in cachefiles]
    assert sha(cachefiles[0]) == judge.ORIGINAL_SHA
    assert list(map(len, caches)) == [1729, 222, 329]
    for cache in caches:
        judge.validate(cache)
    base, delta, delta2 = caches
    cache = base | delta | delta2
    assert len(cache) == 2280
    extra_path = args.live / "review_votes.json"
    extra = rd(extra_path)
    judge.validate(extra)
    assert len(extra) == 30 and not extra.keys() & cache.keys()
    rescore = cache | extra
    extra_used = set()
    r_path = args.round2 / "round2_summary.json"
    assert (
        sha(r_path)
        == "42e75a2c9cc8aec8f0965bae0302c20df7bd0c89058c7c6894cd2196bb436b29"
    )
    report = rd(r_path)
    assert set(report["results"]) == set(BANKS.values())
    out = {
        "round2_sha256": sha(r_path),
        "cache_sha256": list(map(sha, cachefiles)),
        "new_votes": dict(Counter(r["why"] for r in delta2.values())),
        "models": {},
        "datasets": {v: {} for v in BANKS.values()},
    }
    out["review_votes"] = {
        "sha256": sha(extra_path),
        "reasons": dict(Counter(v["why"] for v in extra.values())),
    }
    seen = set()
    answers = Counter()
    private = {}
    cells = 0
    all_ids = None
    for m in judge.MODELS:
        private[m] = []
        orig = rd(args.source / (m + "_gen.json"))
        old = rd(args.previous / m / "A.json")
        new = rd(args.previous / m / "B.json")
        f = args.round2 / (m + "_round2.json")
        s = args.round2 / (m + "_s2_probe.json")
        r2 = rd(f)
        s2 = rd(s)
        live = rd(args.live / (m + "_live.json"))
        assert r2["model"] == s2["model"] == live["model"] == m and r2["complete"]
        assert r2["source_sha256"] == sha(args.source / (m + "_gen.json"))
        assert (
            r2["retrained_sha256"]
            == live["new_sha"]
            == sha(args.previous / m / "E_retrained.pt")
        )
        cal = r2["calibration"] | s2["cal_s2"]
        diag = report["sensor_diagnostics"][m]
        assert cal == diag["calibration"]
        tau = cal["tau_s2_2m"]
        assert abs(tau - sum(cal["centers_2m"]) / 2) < 1e-12
        assert abs(tau - live["tau"]) < 1e-6
        assert set(live["calibration_steps"]) == {1}
        ids = {k: [r["id"] for r in v] for k, v in orig["cohorts"].items()}
        if all_ids is None:
            all_ids = ids
        assert ids == all_ids and len({q for rs in ids.values() for q in rs}) == 240
        ref = {(r["tag"], r["id"]): r for r in audit.sample(m)[0]}
        per = {k: [] for k in BASE}
        out["models"][m] = {
            k: live[k]
            for k in [
                "widths",
                "transformers",
                "torch",
                "tau",
                "tau_two",
                "read_layers",
                "clean_seconds",
                "max_clean_error",
            ]
        }
        out["models"][m].update(
            {
                "raw_sha256": sha(f),
                "s2_sha256": sha(s),
                "live_sha256": sha(args.live / (m + "_live.json")),
            }
        )
        for name in (F, B):
            out["models"][m][name] = live["results"][name]["counters"]
        for tag, bname in BANKS.items():
            rows = []
            counts = {name: Counter() for name in (F, B)}
            assert len(ids[tag]) == len(s2["s2"][tag]) == 60
            for i, q in enumerate(orig["cohorts"][tag]):
                rid = q["id"]
                record = ref[(tag, rid)]
                row = {
                    k: (record["t"][k], record["a"][k], record["v"][k], record["h"][k])
                    for k in (X, H, C, "Plan1_Cfix_only")
                    if k in record["v"]
                }
                rr = r2["cohorts"][tag][i]
                assert set(rr["arms"]) == RD2
                for doc in (old, new, r2):
                    z = doc["cohorts"][tag][i]
                    assert z["id"] == rid
                    for arm, d in z["arms"].items():
                        row[arm], key = grade(q, d, cache)
                        if doc is r2:
                            answers["rows"] += 1
                            answers["answered"] += d["answered"]
                            answers["truncated"] += int(not d["finished"])
                            if key:
                                seen.add(key)
                        elif key:
                            assert key not in delta2
                row["original_rescored"], orig_key = grade(
                    q, {"text": row[X][0], "answered": row[X][1]}, rescore
                )
                if orig_key in extra:
                    extra_used.add(orig_key)
                trace = {}
                for name, (one, both) in BASE.items():
                    pr = rr["probes"][one]
                    score = s2["s2"][tag][i][one]
                    e_abst = not row[one][1]
                    thresholds = {
                        "Oracle": e_abst,
                        "S0_mid": pr["s0"] >= cal["tau_s0_bipolar_mid"],
                        "S0_2m": pr["s0"] >= cal["tau_s0_2means"],
                        "S1_mid": pr["s1"] >= cal["tau_s1_bipolar_mid"],
                        "S1_2m": pr["s1"] >= cal["tau_s1_2means"],
                        "S2_mid": score >= cal["tau_s2_mid"],
                        "S2_2m": score >= tau,
                    }
                    for k, test in thresholds.items():
                        row["Gate_" + k + "_" + name] = row[both if test else one]
                    fire = score >= tau
                    per[name].append((score, e_abst))
                    if name in counts:
                        z = live["results"][name]["cohorts"][tag][i]
                        assert z["id"] == rid and math.isfinite(score)
                        u = counts[name]
                        u[
                            "tp"
                            if e_abst and fire
                            else "fn"
                            if e_abst
                            else "fp"
                            if fire
                            else "tn"
                        ] += 1
                        u["fire"] += int(fire)
                        u["max_read_delta"] = max(
                            u["max_read_delta"],
                            abs(score - z["z"]) if z["z"] is not None else 1,
                        )
                        u["gate_disagree"] += int(fire != z["fired"])
                        u["two_disagree"] += int(fire != z["two_fire"])
                        u["two_delta"] += (
                            row[both if z["two_fire"] else one][2] - row[G + name][2]
                        )
                        u["e_abstain"] += int(e_abst)
                        u["fp_net"] += (
                            (row[both][2] - row[one][2]) if fire and not e_abst else 0
                        )
                        u["fn_net"] += (
                            (row[one][2] - row[both][2]) if not fire and e_abst else 0
                        )
                        actual, key = grade(q, z["arm"], rescore)
                        row["live_" + name] = actual
                        if key in extra:
                            extra_used.add(key)
                        u["text_disagree"] += int(row[G + name][0] != actual[0])
                        u["continued_diff"] += int(
                            not z["fired"] and row[G + name][0] != actual[0]
                        )
                        u["score_diff"] += int(actual[2] != row[G + name][2])
                        u["fired_score_sum"] += int(z["fired"]) * (
                            actual[2] - row[G + name][2]
                        )
                        u["absent_from_round2_cache"] += int(key in extra)
                        u["live_low"] += actual[2] if actual[2] is not None else -1
                        u["live_high"] += actual[3] if actual[3] is not None else 1
                        u["token_count"] += z["arm"]["tokens"] + int(
                            z["arm"]["finished"]
                        )
                        trace[name] = [
                            fire,
                            e_abst,
                            score,
                            z["fired"],
                            z["two_fire"],
                            actual,
                        ]
                row["_flag"] = trace[B][0]
                row["_lambda"] = q["lam_E_p1"]
                # Deliberately simple development diagnostic. No fit or per-dataset threshold.
                row["skip_below_midpoint"] = (
                    row["original_rescored"] if row["_lambda"] < 0.5 else row[G + B]
                )
                rows.append(row)
                if args.private:
                    private[m].append(
                        {
                            "id": rid,
                            "tag": tag,
                            "lambda_E": row["_lambda"],
                            "gamma_C": q["gamma_C_p1"],
                            "trace": trace,
                            "arms": {
                                k: row[k]
                                for k in [
                                    X,
                                    "original_rescored",
                                    "skip_below_midpoint",
                                    "live_" + F,
                                    "live_" + B,
                                    H,
                                    P,
                                    C,
                                    *BASE[F],
                                    G + F,
                                    *BASE[S],
                                    G + S,
                                    *BASE[B],
                                    G + B,
                                    G + "New_SplitFull",
                                    "Gate_Oracle_" + B,
                                ]
                                if k in row
                            },
                        }
                    )
            expected = report["results"][bname][m]
            for k, scores in expected.items():
                assert scores == summary(rows, k), (m, tag, k)
                cells += 1
            pairs = [
                (G + B, k)
                for k in (
                    X,
                    H,
                    P,
                    C,
                    *BASE[B],
                    G + S,
                    G + F,
                    G + "New_SplitFull",
                    "Gate_Oracle_" + B,
                    G + "Old_FullSpanUnit",
                )
            ]
            pairs += [(G + F, k) for k in (X, H, P, C, *BASE[F], "Gate_Oracle_" + F)]
            pairs += [(P, X), (BASE[B][1], BASE[S][1]), (BASE[B][0], BASE[S][0])]
            renewed = [
                "original_rescored",
                "live_" + F,
                "live_" + B,
                "skip_below_midpoint",
            ]
            pairs.extend(
                (k, renewed[0]) for k in (G + B, G + F, *BASE[B], P, *renewed[1:])
            )
            pairs.extend(
                [
                    (G + B, BASE[B][0]),
                    (renewed[2], BASE[B][0]),
                    (renewed[2], G + B),
                    (renewed[3], G + B),
                ]
            )

            def preservation(k, rows=rows, renewed=renewed):
                valid = [q for q in rows if q[renewed[0]][2] == 1]
                losses = [q for q in valid if q[k][2] != 1]
                return {
                    "baseline_right": len(valid),
                    "lost_with_e": sum(q[BASE[B][0]][2] != 1 for q in valid),
                    "recovered_by_c": sum(
                        q[BASE[B][0]][2] != 1 and q[k][2] == 1 for q in valid
                    ),
                    "lost_after_adding_c": sum(q[BASE[B][0]][2] == 1 for q in losses),
                    "lost_final": len(losses),
                    "turned_wrong": sum(q[k][3] == -1 for q in losses),
                    "turned_abstain": sum(not q[k][1] for q in losses),
                    "turned_zero": sum(
                        q[k][1] and q[k][2] == q[k][3] == 0 for q in losses
                    ),
                    "unresolved": sum(q[k][2] != q[k][3] for q in losses),
                    "lost_with_low_reading": sum(q["_lambda"] < 0.5 for q in losses),
                    "new_right": sum(
                        q[renewed[0]][2] != 1 and q[k][2] == 1 for q in rows
                    ),
                    "new_from_abstain_wrong": sum(
                        not q[renewed[0]][1] and q[k][3] == -1 for q in rows
                    ),
                    "c_open_right": sum(
                        not q[BASE[B][0]][1] and q[k][2] == 1 for q in rows
                    ),
                    "c_open_wrong": sum(
                        not q[BASE[B][0]][1] and q[k][3] == -1 for q in rows
                    ),
                }

            results = {
                k + "-vs-" + l: compare(rows, k, l, tag)
                for k, l in pairs
                if l in rows[0]
            }
            out["datasets"][bname][m] = {
                "comparison": results,
                "new_scores": {key: summary(rows, key) for key in renewed},
                "preservation": {k: preservation(k) for k in [G + B, renewed[2]]},
                "n_low": sum(r["_lambda"] < 0.5 for r in rows),
                "low_loss": sum(
                    r["_lambda"] < 0.5 and r[renewed[0]][2] == 1 and r[G + B][2] != 1
                    for r in rows
                ),
                "gate": {k: dict(v) for k, v in counts.items()},
            }
        for name, pred in per.items():
            info = diag["bases"][name]
            sensor_check(pred, info)
            for key, cut in [("S2_2m", tau), ("S2_mid", cal["tau_s2_mid"])]:
                tp = sum(v >= cut and y for v, y in pred)
                tn = sum(v < cut and not y for v, y in pred)
                n = sum(y for v, y in pred)
                assert info[key] == {
                    "fire_rate": round((tp + 240 - n - tn) / 240, 4),
                    "recall_abstain": round(tp / n, 4),
                    "spec_answered": round(tn / (240 - n), 4),
                }
    assert seen - base.keys() - delta.keys() == delta2.keys()
    assert extra_used == extra.keys()
    assert cells == 1195 and answers["rows"] == 8400
    out["support"] = {
        **answers,
        "distinct": len(seen),
        "from_base": len(seen & base.keys()),
        "from_previous": len(seen & delta.keys()),
        "new": len(delta2),
        "unresolved": sum(
            cache[z]["score_low"] != cache[z]["score_high"] for z in seen
        ),
        "score_cells": cells,
    }
    out["exposure"] = exposure(all_ids)
    print(
        json.dumps(
            private if args.private else out,
            ensure_ascii=False,
            allow_nan=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
