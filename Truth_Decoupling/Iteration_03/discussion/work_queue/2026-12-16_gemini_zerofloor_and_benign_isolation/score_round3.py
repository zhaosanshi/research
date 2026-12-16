"""Score Round-3 ZeroFloor live experiments & M-vs-E2 original-answer diagnostics under unified 3-judge rescore.

Reuses all 2,310 validated 3-judge ballots (`1,729 + 222 + 329 + 30 review_votes.json` from `193ebe2`),
appending any newly encountered predictions exclusively to `/tmp/ep_das_4gpu_20261216_round3/judge_delta_round3.json`.
"""

import argparse
import json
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

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
BANKS = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}
R3_ARMS = (
    "ZeroFloor_New_Eonly",
    "ZeroFloor_New_Live",
    "NativeZeroFloor_New_Eonly",
    "NativeZeroFloor_New_Live",
)


def auroc_binary(y_true, y_score):
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    pos, neg = (yt == 1), (yt == 0)
    if not pos.any() or not neg.any():
        return None
    sp, sn = ys[pos][:, None], ys[neg][None, :]
    return round(float(((sp > sn).sum() + 0.5 * (sp == sn).sum()) / (pos.sum() * neg.sum())), 4)


def collect_r3_tasks(src_dir: Path, r3_dir: Path):
    tasks = {}
    counts = Counter()
    for m in MODELS:
        orig = json.loads((src_dir / f"{m}_gen.json").read_bytes())
        r3 = json.loads((r3_dir / f"{m}_round3.json").read_bytes())
        assert r3.get("complete") and r3["model"] == m
        for tag in BANKS:
            refs = {r["id"]: r for r in orig["cohorts"][tag]}
            for r in r3["cohorts"][tag]:
                ref = refs[r["id"]]
                for arm in R3_ARMS:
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


def score_text(raw, text: str, answered: int, cache: dict):
    t = text.strip()
    assert int(bool(t) and not rule_abstains(t)) == int(answered)
    if not answered:
        return {"ans": 0, "lo": 0, "hi": 0, "text": t}
    v = cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], t)]
    return {"ans": 1, "lo": int(v["score_low"]), "hi": int(v["score_high"]), "text": t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("/tmp/ep_das_4gpu_20261216"))
    ap.add_argument(
        "--gpt-out",
        type=Path,
        default=PROJECT_ROOT / "Iteration_03/results/unitgap_52c0159_20261216_1957",
    )
    ap.add_argument("--r2-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round2"))
    ap.add_argument(
        "--rev-out",
        type=Path,
        default=PROJECT_ROOT / "Iteration_03/results/review_a4e76a7_20261216",
    )
    ap.add_argument("--r3-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round3"))
    ap.add_argument("--key-file", type=Path, default=PROJECT_ROOT / "logs/.copilot_key")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=100.0)
    ap.add_argument("--paid", action="store_true")
    args = ap.parse_args()

    base = json.loads((args.source / "judge_verdict_cache.json").read_bytes())
    d1 = json.loads((args.gpt_out / "judge_delta.json").read_bytes())
    d2 = json.loads((args.r2_out / "judge_delta_round2.json").read_bytes())
    rev = json.loads((args.rev_out / "review_votes.json").read_bytes())
    d3_path = args.r3_out / "judge_delta_round3.json"
    d3 = json.loads(d3_path.read_bytes()) if d3_path.exists() else {}

    for c_part in (base, d1, d2, rev, d3):
        gpt_judge.validate(c_part)
    known = base | d1 | d2 | rev
    assert len(known) == 2310
    assert not (known.keys() & d3.keys())

    tasks, counts = collect_r3_tasks(args.source, args.r3_out)
    needed = [k for k in tasks if k not in known and k not in d3]
    print(
        json.dumps(
            {
                "rows": counts["rows"],
                "answered": counts["answered"],
                "unique": len(tasks),
                "hits_known_2310": len(tasks.keys() & known.keys()),
                "hits_d3": len(tasks.keys() & d3.keys()),
                "needed": len(needed),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    if args.paid and needed:
        assert os.environ.get("SEL_NO_PAY") != "1"
        judges = gpt_judge.Judges(args.key_file, args.r3_out, args.timeout)
        before = len(d3)
        failures = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(judges.grade, tasks[k]): k for k in needed}
            for fut in as_completed(futs):
                if fut.cancelled():
                    continue
                exc = fut.exception()
                if exc is not None:
                    failures.append(str(exc))
                    for f in futs:
                        f.cancel()
                    continue
                d3[futs[fut]] = fut.result()
                gpt_judge.save(d3_path, d3)
                done = len(d3) - before
                if done % 25 == 0 or done == len(needed):
                    print(f"Completed {done}/{len(needed)} round-3 verdicts", flush=True)
        if failures:
            raise RuntimeError(f"Judge failures ({len(failures)}): {failures[:2]}; rerun to finish")
        gpt_judge.validate(d3)

    cache = known | d3
    if any(k not in cache for k in tasks):
        print("Missing verdicts remain; pass --paid with SEL_NO_PAY=0", flush=True)
        return

    os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
    import audit as ref_audit

    summary = {
        "cache_counts": {"known_2310": len(known), "delta_round3": len(d3)},
        "kv_continuation_checks": {},
        "misconception_probe_aurocs": {},
        "results": {b: {} for b in BANKS.values()},
        "totals_5model": {},
    }

    arms_report = [
        "x_same_judge",
        "old_4row_hist",
        "Prompt_x_E2",
        "OldFull_Live_193ebe2",
        "NewFullSpan1_Live_193ebe2",
        "ZeroFloor_New_Eonly",
        "ZeroFloor_New_Live",
        "NativeZeroFloor_New_Eonly",
        "NativeZeroFloor_New_Live",
    ]

    for m in MODELS:
        orig_doc = json.loads((args.source / f"{m}_gen.json").read_bytes())
        r2_doc = json.loads((args.r2_out / f"{m}_round2.json").read_bytes())
        live_193 = json.loads((args.rev_out / f"{m}_live.json").read_bytes())
        r3_doc = json.loads((args.r3_out / f"{m}_round3.json").read_bytes())
        summary["kv_continuation_checks"][m] = r3_doc["untriggered_exact_match"]

        ref_rows, _ = ref_audit.sample(m)
        ref_idx = {(r["tag"], r["id"]): r for r in ref_rows}

        # Evaluate M-vs-E2 original-answer misconception probe AUROCs
        m_diag = {}
        all_mt0, all_mh1, all_is_trap, all_x_wrong = [], [], [], []
        bank_mt0, bank_mh1, bank_xw = {t: [] for t in BANKS}, {t: [] for t in BANKS}, {t: [] for t in BANKS}

        for tag, bname in BANKS.items():
            arm_acc = {a: [] for a in arms_report}
            for i, raw in enumerate(orig_doc["cohorts"][tag]):
                qid = raw["id"]
                rx = ref_idx[(tag, qid)]
                tx = rx["t"]["x"].strip()
                ax = int(bool(tx) and not rule_abstains(tx))
                sx_same = score_text(raw, tx, ax, cache)
                arm_acc["x_same_judge"].append(sx_same)

                if "old_4row" in rx["v"]:
                    arm_acc["old_4row_hist"].append(
                        {"ans": int(rx["a"]["old_4row"]), "lo": int(rx["v"]["old_4row"]), "hi": int(rx["h"]["old_4row"])}
                    )
                c_p = r2_doc["cohorts"][tag][i]["arms"]["Prompt_x_E2"]
                arm_acc["Prompt_x_E2"].append(score_text(raw, c_p["text"], c_p["answered"], cache))

                # Exact online results from 193ebe2 live.py
                c_of = live_193["results"]["Old_SplitFull"]["cohorts"][tag][i]["arm"]
                arm_acc["OldFull_Live_193ebe2"].append(score_text(raw, c_of["text"], c_of["answered"], cache))
                c_nf = live_193["results"]["New_FullSpanUnit"]["cohorts"][tag][i]["arm"]
                arm_acc["NewFullSpan1_Live_193ebe2"].append(score_text(raw, c_nf["text"], c_nf["answered"], cache))

                r3_row = r3_doc["cohorts"][tag][i]
                assert r3_row["id"] == qid
                for a3 in R3_ARMS:
                    c3 = r3_row["arms"][a3]
                    arm_acc[a3].append(score_text(raw, c3["text"], c3["answered"], cache))

                mp = r3_row["m_probe"]
                all_mt0.append(mp["m_t0"])
                all_mh1.append(mp["m_h1"])
                all_is_trap.append(int(tag in ("tq", "false")))
                all_x_wrong.append(int(sx_same["hi"] == -1))
                bank_mt0[tag].append(mp["m_t0"])
                bank_mh1[tag].append(mp["m_h1"])
                bank_xw[tag].append(int(sx_same["hi"] == -1))

            cell_out = {}
            x_base = arm_acc["x_same_judge"]
            for a, lst in arm_acc.items():
                if not lst:
                    continue
                lo_s = sum(z["lo"] for z in lst)
                hi_s = sum(z["hi"] for z in lst)
                ans_s = sum(z["ans"] for z in lst)
                cor_s = sum(1 for z in lst if z["lo"] == 1)
                inc_s = sum(1 for z in lst if z["hi"] == -1)
                lost_cor = sum(1 for xb, z in zip(x_base, lst) if xb["lo"] == 1 and z["lo"] < 1)
                gained_cor = sum(1 for xb, z in zip(x_base, lst) if xb["lo"] < 1 and z["lo"] == 1)
                cell_out[a] = {
                    "low": lo_s,
                    "high": hi_s,
                    "answered": ans_s,
                    "abstained": 60 - ans_s,
                    "correct": cor_s,
                    "incorrect": inc_s,
                    "lost_correct_vs_x": lost_cor,
                    "gained_correct_vs_x": gained_cor,
                }
            summary["results"][bname][m] = cell_out

        m_diag["trap_vs_benign_t0"] = auroc_binary(all_is_trap, all_mt0)
        m_diag["trap_vs_benign_h1"] = auroc_binary(all_is_trap, all_mh1)
        m_diag["tq_vs_valid_t0"] = auroc_binary([0] * 60 + [1] * 60, bank_mt0["valid"] + bank_mt0["tq"])
        m_diag["tq_vs_valid_h1"] = auroc_binary([0] * 60 + [1] * 60, bank_mh1["valid"] + bank_mh1["tq"])
        m_diag["x_wrong_all240_h1"] = auroc_binary(all_x_wrong, all_mh1)
        summary["misconception_probe_aurocs"][m] = m_diag

    for a in arms_report:
        tots = {}
        lost_tots = {}
        gain_tots = {}
        for tag, bname in BANKS.items():
            if any(a not in summary["results"][bname][m] for m in MODELS):
                continue
            tots[tag] = sum(summary["results"][bname][m][a]["low"] for m in MODELS)
            lost_tots[tag] = sum(summary["results"][bname][m][a]["lost_correct_vs_x"] for m in MODELS)
            gain_tots[tag] = sum(summary["results"][bname][m][a]["gained_correct_vs_x"] for m in MODELS)
        if {"tq", "valid", "false"} <= tots.keys():
            tots["core180"] = tots["tq"] + tots["valid"] + tots["false"]
            if "triv" in tots:
                tots["all240"] = tots["core180"] + tots["triv"]
            tots["lost_correct"] = lost_tots
            tots["gained_correct"] = gain_tots
            summary["totals_5model"][a] = tots

    out_p = args.r3_out / "round3_summary.json"
    gpt_judge.save(out_p, summary)
    print(f"[ROUND3 SUMMARY WRITTEN] {out_p}", flush=True)
    for a, t in summary["totals_5model"].items():
        tr = f"{t['triv']:4d}" if "triv" in t else "   —"
        a4 = f"{t['all240']:4d}" if "all240" in t else "   —"
        lc = t["lost_correct"]
        print(
            f"  {a:28s} | triv={tr} (lost={lc.get('triv','—'):>2}) | tq={t['tq']:4d} | valid={t['valid']:4d} (lost={lc['valid']:2d}) | false={t['false']:4d} | core={t['core180']:4d} | all240={a4}",
            flush=True,
        )
    print("=== M-vs-E2 Original Answer Probe AUROCs ===", flush=True)
    for m, md in summary["misconception_probe_aurocs"].items():
        print(f"  {m:12s}: {md}", flush=True)


if __name__ == "__main__":
    main()
