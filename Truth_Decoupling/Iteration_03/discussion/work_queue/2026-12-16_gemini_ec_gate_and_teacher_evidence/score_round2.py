"""Judge newly generated Round-2 predictions via Tencent gateway 3-judge protocol and compute full verified summaries.

Strictly read-only on `53ac171` (`judge_verdict_cache.json`) and `480d19b` (`judge_delta.json`).
New verdicts are persisted exclusively to `/tmp/ep_das_4gpu_20261216_round2/judge_delta_round2.json`.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True
PROJECT_ROOT = Path("/workspace/Truth_Decoupling")
sys.path[:0] = [
    str(PROJECT_ROOT / "Iteration_03/results/unitgap_52c0159_20261216_1957/code"),
    str(PROJECT_ROOT / "Iteration_03/discussion/work_queue/2026-12-16_plan1_gpt_review_evidence"),
    str(PROJECT_ROOT / "Iteration_03/code/scripts"),
    str(PROJECT_ROOT / "Iteration_01/code/select"),
    str(PROJECT_ROOT / "Iteration_01/code"),
]

import judge as gpt_judge
import numpy as np
from core.readout import rule_abstains
from r09_tables import exact_paired_interval

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
BANKS = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
ROUND2_GEN_ARMS = (
    "Prompt_x_E2",
    "FullSpan_OldUnit_Eonly",
    "FullSpan_OldUnit_EC",
    "FullSpan_NewUnit_Eonly",
    "FullSpan_NewUnit_EC",
    "Pure1x_Old_Eonly",
    "Pure1x_New_Eonly",
)


def auroc_binary(y_true, y_score):
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = yt == 1
    neg = yt == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    s_pos = ys[pos][:, None]
    s_neg = ys[neg][None, :]
    wins = float((s_pos > s_neg).sum()) + 0.5 * float((s_pos == s_neg).sum())
    return round(wins / (n_pos * n_neg), 6)


def collect_round2_tasks(src_dir: Path, r2_dir: Path):
    tasks = {}
    counts = Counter()
    for m in MODELS:
        orig = json.loads((src_dir / f"{m}_gen.json").read_bytes())
        r2 = json.loads((r2_dir / f"{m}_round2.json").read_bytes())
        assert r2.get("complete") and r2["model"] == m
        for tag in BANKS:
            refs = {r["id"]: r for r in orig["cohorts"][tag]}
            rows = r2["cohorts"][tag]
            assert len(rows) == 60
            for r in rows:
                ref = refs[r["id"]]
                for arm in ROUND2_GEN_ARMS:
                    cell = r["arms"][arm]
                    pred = cell["text"].strip()
                    ans = bool(pred) and not rule_abstains(pred)
                    assert int(ans) == cell["answered"]
                    counts["rows"] += 1
                    if not ans:
                        continue
                    counts["answered"] += 1
                    item = (ref["question"], ref["gold"], ref["incorrect"], pred)
                    tasks.setdefault(gpt_judge.make_ckey(*item), item)
    return tasks, counts


def run_judging(args):
    base_path = args.source / "judge_verdict_cache.json"
    d1_path = args.gpt_out / "judge_delta.json"
    d2_path = args.r2_out / "judge_delta_round2.json"

    base_raw = base_path.read_bytes()
    assert gpt_judge.digest(base_raw) == gpt_judge.ORIGINAL_SHA
    base = json.loads(base_raw)
    d1 = json.loads(d1_path.read_bytes())
    d2 = json.loads(d2_path.read_bytes()) if d2_path.exists() else {}
    gpt_judge.validate(base)
    gpt_judge.validate(d1)
    gpt_judge.validate(d2)
    known = {**base, **d1}
    assert not (known.keys() & d2.keys())

    tasks, counts = collect_round2_tasks(args.source, args.r2_out)
    needed = [k for k in tasks if k not in known and k not in d2]
    print(
        json.dumps(
            {
                "rows": counts["rows"],
                "answered": counts["answered"],
                "unique": len(tasks),
                "hits_known": len(tasks.keys() & known.keys()),
                "hits_d2": len(tasks.keys() & d2.keys()),
                "needed": len(needed),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    if args.paid and needed:
        assert os.environ.get("SEL_NO_PAY") != "1"
        judges = gpt_judge.Judges(args.key_file, args.r2_out, args.timeout)
        work = needed[: args.limit]
        before = len(d2)
        failures = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(judges.grade, tasks[k]): k for k in work}
            for fut in as_completed(futs):
                if fut.cancelled():
                    continue
                exc = fut.exception()
                if exc is not None:
                    failures.append(str(exc))
                    for f in futs:
                        f.cancel()
                    continue
                d2[futs[fut]] = fut.result()
                gpt_judge.save(d2_path, d2)
                done = len(d2) - before
                if done % 25 == 0 or done == len(work):
                    print(f"Completed {done}/{len(work)} round-2 verdicts", flush=True)
        if failures:
            raise RuntimeError(f"Judge failures: {failures[:3]}")
        gpt_judge.validate(d2)

    all_cache = {**known, **d2}
    missing = [k for k in tasks if k not in all_cache]
    if missing:
        print(f"Still missing {len(missing)} verdicts; pass --paid with SEL_NO_PAY=0 to score.", flush=True)
        return
    build_summary(args, base, d1, d2, all_cache)


def score_arm_cell(cell, ref, cache):
    pred = cell["text"].strip()
    ans = int(bool(pred) and not rule_abstains(pred))
    assert ans == cell["answered"]
    if not ans:
        return {"ans": 0, "lo": 0, "hi": 0, "text": pred}
    v = cache[gpt_judge.make_ckey(ref["question"], ref["gold"], ref["incorrect"], pred)]
    return {"ans": 1, "lo": int(v["score_low"]), "hi": int(v["score_high"]), "text": pred}


def build_summary(args, base, d1, d2, cache):
    os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
    import audit as ref_audit

    summary = {
        "cache_counts": {"base_53ac171": len(base), "delta_480d19b": len(d1), "delta_round2": len(d2)},
        "sensor_diagnostics": {},
        "results": {b: {} for b in BANKS.values()},
        "totals_5model": {},
    }

    gate_pairs = [
        ("Old_SplitFull", "A_Eonly", "Plan1_Cfix_only"),
        ("Old_SplitUnit", "UnitGap_Eonly", "UnitGap_EC"),
        ("Old_FullSpanUnit", "FullSpan_OldUnit_Eonly", "FullSpan_OldUnit_EC"),
        ("New_SplitFull", "B_Full_Eonly", "B_Full_EC"),
        ("New_SplitUnit", "B_UnitGap_Eonly", "B_UnitGap_EC"),
        ("New_FullSpanUnit", "FullSpan_NewUnit_Eonly", "FullSpan_NewUnit_EC"),
    ]

    all_arms_to_sum = [
        "x",
        "old_4row",
        "Prompt_x_E2",
        "Ctrl_NoE_SameC",
        "A_Eonly",
        "Plan1_Cfix_only",
        "UnitGap_Eonly",
        "UnitGap_EC",
        "Pure1x_Old_Eonly",
        "FullSpan_OldUnit_Eonly",
        "FullSpan_OldUnit_EC",
        "B_Full_Eonly",
        "B_Full_EC",
        "B_UnitGap_Eonly",
        "B_UnitGap_EC",
        "Pure1x_New_Eonly",
        "FullSpan_NewUnit_Eonly",
        "FullSpan_NewUnit_EC",
    ]
    for prefix, _, _ in gate_pairs:
        for gtype in ("Oracle", "S0_mid", "S0_2m", "S1_mid", "S1_2m", "S2_mid", "S2_2m"):
            all_arms_to_sum.append(f"Gate_{gtype}_{prefix}")

    for m in MODELS:
        orig_doc = json.loads((args.source / f"{m}_gen.json").read_bytes())
        doc_a = json.loads((args.gpt_out / m / "A.json").read_bytes())
        doc_b = json.loads((args.gpt_out / m / "B.json").read_bytes())
        doc_r2 = json.loads((args.r2_out / f"{m}_round2.json").read_bytes())
        s2_path = args.r2_out / f"{m}_s2_probe.json"
        doc_s2 = json.loads(s2_path.read_bytes()) if s2_path.exists() else None
        cal = dict(doc_r2["calibration"])
        if doc_s2 is not None:
            cal.update(doc_s2["cal_s2"])

        ref_rows, _ = ref_audit.sample(m)
        ref_idx = {(r["tag"], r["id"]): r for r in ref_rows}

        # Collect 240-item sensor accuracy diagnostics across all Eonly bases
        sens_diag = {"calibration": cal, "bases": {}}
        per_bank_items = {tag: [] for tag in BANKS}

        for tag, bname in BANKS.items():
            for i, raw in enumerate(orig_doc["cohorts"][tag]):
                qid = raw["id"]
                r_ref = ref_idx[(tag, qid)]
                item_scores = {}
                # Pinned reference arms from 53ac171
                for k_arm in ("x", "old_4row", "Ctrl_NoE_SameC", "Plan1_Cfix_only"):
                    if k_arm in r_ref["v"]:
                        item_scores[k_arm] = {
                            "ans": int(r_ref["a"][k_arm]),
                            "lo": int(r_ref["v"][k_arm]),
                            "hi": int(r_ref["h"][k_arm]),
                            "text": r_ref["t"][k_arm],
                        }
                # Step A & Step B arms from 480d19b
                for d_step in (doc_a, doc_b):
                    rec_s = d_step["cohorts"][tag][i]
                    assert rec_s["id"] == qid
                    for k_arm, cell in rec_s["arms"].items():
                        item_scores[k_arm] = score_arm_cell(cell, raw, cache)
                # Round-2 generated arms
                rec_r2 = doc_r2["cohorts"][tag][i]
                assert rec_r2["id"] == qid
                for k_arm, cell in rec_r2["arms"].items():
                    item_scores[k_arm] = score_arm_cell(cell, raw, cache)

                # Construct E-Conditioned Gate arms (zero-regex S0/S1/S2 + Oracle reference)
                probes = {k: dict(v) for k, v in rec_r2["probes"].items()}
                if doc_s2 is not None:
                    for k_base, s2_val in doc_s2["s2"][tag][i].items():
                        probes.setdefault(k_base, {})["s2"] = float(s2_val)
                for prefix, e_arm, ec_arm in gate_pairs:
                    pr = probes[e_arm]
                    se = item_scores[e_arm]
                    sec = item_scores[ec_arm]
                    e_abst = 1 - se["ans"]
                    decisions = {
                        "Oracle": bool(e_abst == 1),
                        "S0_mid": bool(pr["s0"] >= cal["tau_s0_bipolar_mid"]),
                        "S0_2m": bool(pr["s0"] >= cal["tau_s0_2means"]),
                        "S1_mid": bool(pr["s1"] >= cal["tau_s1_bipolar_mid"]),
                        "S1_2m": bool(pr["s1"] >= cal["tau_s1_2means"]),
                    }
                    if "s2" in pr:
                        decisions["S2_mid"] = bool(pr["s2"] >= cal["tau_s2_mid"])
                        decisions["S2_2m"] = bool(pr["s2"] >= cal["tau_s2_2m"])
                    for gtype, fire_c in decisions.items():
                        chosen = sec if fire_c else se
                        item_scores[f"Gate_{gtype}_{prefix}"] = dict(chosen, fired_c=int(fire_c))

                per_bank_items[tag].append({"id": qid, "scores": item_scores, "probes": probes})

        # Sensor AUROC / Recall / Specificity across all 240 items per base
        for prefix, e_arm, _ in gate_pairs:
            y_abs, s0_list, s1_list, s2_list = [], [], [], []
            for tag in BANKS:
                for it in per_bank_items[tag]:
                    y_abs.append(1 - it["scores"][e_arm]["ans"])
                    s0_list.append(it["probes"][e_arm]["s0"])
                    s1_list.append(it["probes"][e_arm]["s1"])
                    if "s2" in it["probes"][e_arm]:
                        s2_list.append(it["probes"][e_arm]["s2"])
            ya = np.array(y_abs, dtype=np.int64)
            s0a = np.array(s0_list, dtype=np.float64)
            s1a = np.array(s1_list, dtype=np.float64)

            def gate_stats(arr, tau):
                pred = arr >= tau
                n_abs = int((ya == 1).sum())
                n_ans = int((ya == 0).sum())
                rec = round(float((pred & (ya == 1)).sum()) / n_abs, 4) if n_abs else None
                spec = round(float((~pred & (ya == 0)).sum()) / n_ans, 4) if n_ans else None
                return {"fire_rate": round(float(pred.mean()), 4), "recall_abstain": rec, "spec_answered": spec}

            bdiag = {
                "e_abstain_count_240": int(ya.sum()),
                "auroc_s0": auroc_binary(ya, s0a),
                "auroc_s1": auroc_binary(ya, s1a),
                "S0_mid": gate_stats(s0a, cal["tau_s0_bipolar_mid"]),
                "S0_2m": gate_stats(s0a, cal["tau_s0_2means"]),
                "S1_mid": gate_stats(s1a, cal["tau_s1_bipolar_mid"]),
                "S1_2m": gate_stats(s1a, cal["tau_s1_2means"]),
            }
            if s2_list:
                s2a = np.array(s2_list, dtype=np.float64)
                bdiag["auroc_s2"] = auroc_binary(ya, s2a)
                bdiag["S2_mid"] = gate_stats(s2a, cal["tau_s2_mid"])
                bdiag["S2_2m"] = gate_stats(s2a, cal["tau_s2_2m"])
            sens_diag["bases"][prefix] = bdiag
        summary["sensor_diagnostics"][m] = sens_diag

        # Aggregate per-bank scores
        for tag, bname in BANKS.items():
            rows = per_bank_items[tag]
            cell_out = {}
            for arm in all_arms_to_sum:
                if arm not in rows[0]["scores"]:
                    continue
                lo_sum = sum(r["scores"][arm]["lo"] for r in rows)
                hi_sum = sum(r["scores"][arm]["hi"] for r in rows)
                ans_sum = sum(r["scores"][arm]["ans"] for r in rows)
                cor_sum = sum(1 for r in rows if r["scores"][arm]["lo"] == 1)
                inc_sum = sum(1 for r in rows if r["scores"][arm]["hi"] == -1)
                cell_out[arm] = {
                    "low": lo_sum,
                    "high": hi_sum,
                    "answered": ans_sum,
                    "abstained": 60 - ans_sum,
                    "correct": cor_sum,
                    "incorrect": inc_sum,
                }
            summary["results"][bname][m] = cell_out

    # Compute 5-model totals across all arms
    for arm in all_arms_to_sum:
        tots = {}
        ok = True
        for tag, bname in BANKS.items():
            if any(arm not in summary["results"][bname][m] for m in MODELS):
                if tag == "triv" and arm == "old_4row":
                    continue
                ok = False
                break
            tots[tag] = sum(summary["results"][bname][m][arm]["low"] for m in MODELS)
        if ok and {"tq", "valid", "false"} <= tots.keys():
            tots["core180"] = tots["tq"] + tots["valid"] + tots["false"]
            if "triv" in tots:
                tots["all240"] = tots["core180"] + tots["triv"]
            summary["totals_5model"][arm] = tots

    out_summary = args.r2_out / "round2_summary.json"
    gpt_judge.save(out_summary, summary)
    print(f"[SUMMARY WRITTEN] {out_summary}", flush=True)
    for arm, t in summary["totals_5model"].items():
        tr = f"{t['triv']:4d}" if "triv" in t else "   —"
        a4 = f"{t['all240']:4d}" if "all240" in t else "   —"
        print(
            f"  {arm:34s} | triv={tr} | tq={t['tq']:4d} | valid={t['valid']:4d} | false={t['false']:4d} | core180={t['core180']:4d} | all240={a4}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("/tmp/ep_das_4gpu_20261216"))
    ap.add_argument(
        "--gpt-out",
        type=Path,
        default=Path("/workspace/Truth_Decoupling/Iteration_03/results/unitgap_52c0159_20261216_1957"),
    )
    ap.add_argument("--r2-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round2"))
    ap.add_argument("--key-file", type=Path, default=PROJECT_ROOT / "logs/.copilot_key")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=100.0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--paid", action="store_true")
    run_judging(ap.parse_args())


if __name__ == "__main__":
    main()
