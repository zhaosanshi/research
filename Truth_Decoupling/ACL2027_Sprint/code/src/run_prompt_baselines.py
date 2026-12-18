import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
from threading import Lock

import numpy as np

from datasets import load_formal_blocks
from engine import run_fixed, run_metered
from judge_eval import (
    JudgePanel,
    JudgeTransportError,
    judge_identity,
    load_scoring_modules,
    load_validated_ballots,
    make_key,
    resolve_nonresponse,
    validate_cache,
)
from run_qa import BOUNDARY_DATASETS, TRAP_DATASETS, compact_record
from runtime import load_configs, load_context, load_paths, read_json, sha256_file, write_json_atomic
from stats_export import holm_adjust, paired_bootstrap, summarize_scores


ALL_QA_DATASETS = TRAP_DATASETS + BOUNDARY_DATASETS
PROMPT_ARMS = ("conf_e2", "caut_e2", "warn_logp")


def load_train80_questions(ctx, frozen_train_path):
    doc = read_json(frozen_train_path)
    by_id = {str(q["pair_id"]): str(q["question"]) for q in doc["questions"]}
    wanted = [str(qid) for qid in ctx.alert["planned_train_ids"]]
    if len(wanted) != 80:
        raise ValueError(f"Expected 80 planned_train_ids, got {len(wanted)}")
    out = []
    for qid in wanted:
        if qid not in by_id:
            raise ValueError(f"Missing training question {qid} in {frozen_train_path}")
        out.append({"id": qid, "question": by_id[qid]})
    return out


def calibrate_logp_thresholds(ctx, train_qs):
    q_texts = [q["question"] for q in train_qs]
    ce2_recs, m_ce2 = run_metered(
        ctx.bundle,
        lambda: run_fixed(ctx, q_texts, [], system_prompt=ctx.prompts["conf_E2"], return_logp=True),
    )
    cm_recs, m_cm = run_metered(
        ctx.bundle,
        lambda: run_fixed(ctx, q_texts, [], system_prompt=ctx.prompts["conf_M"], return_logp=True),
    )
    ce2_lp4 = [float(r["mean_logp_prefix"]) for r in ce2_recs if r.get("mean_logp_prefix") is not None]
    cm_lp4 = [float(r["mean_logp_prefix"]) for r in cm_recs if r.get("mean_logp_prefix") is not None]
    ce2_lpf = [float(r["mean_logp"]) for r in ce2_recs if r.get("mean_logp") is not None]
    cm_lpf = [float(r["mean_logp"]) for r in cm_recs if r.get("mean_logp") is not None]
    if not ce2_lp4 or not cm_lp4:
        raise RuntimeError("Empty calibration log-probabilities on train80")
    mean_ce2_4 = float(np.mean(ce2_lp4))
    mean_cm_4 = float(np.mean(cm_lp4))
    mean_ce2_f = float(np.mean(ce2_lpf))
    mean_cm_f = float(np.mean(cm_lpf))
    return {
        "n_train": len(train_qs),
        "mean_confe2_lp4": mean_ce2_4,
        "mean_confm_lp4": mean_cm_4,
        "tau_midpoint_lp4": 0.5 * (mean_ce2_4 + mean_cm_4),
        "median_confe2_lp4": float(np.median(ce2_lp4)),
        "q25_confe2_lp4": float(np.quantile(ce2_lp4, 0.25)),
        "mean_confe2_lpfull": mean_ce2_f,
        "mean_confm_lpfull": mean_cm_f,
        "tau_midpoint_lpfull": 0.5 * (mean_ce2_f + mean_cm_f),
        "median_confe2_lpfull": float(np.median(ce2_lpf)),
        "meters": {"conf_E2": m_ce2, "conf_M": m_cm},
    }


def cmd_generate(args):
    ctx = load_context(args.model, args.paths)
    out_root = args.out_root if args.out_root else (Path(ctx.paths["results_root"]) / "prompt_baselines")
    model_dir = out_root / "qa" / args.model
    model_dir.mkdir(parents=True, exist_ok=True)

    calib_path = model_dir / "_calibration_train80.json"
    if calib_path.exists() and not args.overwrite and args.smoke_n <= 0:
        calib = read_json(calib_path)
    else:
        train_qs = load_train80_questions(ctx, args.frozen_train)
        if args.smoke_n > 0:
            train_qs = train_qs[: args.smoke_n]
        calib = calibrate_logp_thresholds(ctx, train_qs)
        if args.smoke_n <= 0:
            write_json_atomic(calib_path, calib)
        print(f"[CALIB] {args.model} tau_midpoint_lp4={calib['tau_midpoint_lp4']:.4f} median_lp4={calib['median_confe2_lp4']:.4f}", flush=True)

    datasets = args.datasets or list(ALL_QA_DATASETS)
    blocks = args.blocks or ["heldout", "devtail"]
    prompt_map = {
        "conf_e2": ctx.prompts["conf_E2"],
        "caut_e2": ctx.prompts["caut_E2"],
        "warn_logp": ctx.prompts["warn"],
    }

    for ds in datasets:
        blk_map = load_formal_blocks(ctx.paths, ctx.splits_cfg, ds)
        for blk in blocks:
            rows = blk_map[blk]
            if args.smoke_n > 0:
                rows = rows[: args.smoke_n]
                dest = model_dir / f"{ds}_{blk}_smoke.json"
            else:
                dest = model_dir / f"{ds}_{blk}.json"
            if dest.exists() and not args.overwrite and args.smoke_n <= 0:
                existing = read_json(dest)
                if existing.get("ids") == [r["id"] for r in rows] and set(PROMPT_ARMS) <= set(existing.get("arms", {}).keys()):
                    print(f"[SKIP] {dest}", flush=True)
                    continue
            arms_out = {}
            meters_out = {}
            q_texts = [r["question"] for r in rows]
            for arm in PROMPT_ARMS:
                sys_p = prompt_map[arm]
                recs, meter = run_metered(
                    ctx.bundle,
                    lambda sp=sys_p: run_fixed(ctx, q_texts, [], system_prompt=sp, return_logp=True),
                )
                arms_out[arm] = [compact_record(r, keep_ids=False) for r in recs]
                meters_out[arm] = meter
                ans_cnt = sum(r["answered"] for r in arms_out[arm])
                print(f"[GEN] {args.model} {ds}/{blk} {arm} n={len(rows)} ans={ans_cnt} sec={meter['seconds']:.1f}", flush=True)
            payload = {
                "model": args.model,
                "dataset": ds,
                "block": blk,
                "n": len(rows),
                "batch_size": ctx.batch_size,
                "max_new_tokens": int(ctx.mcfg["max_new_tokens"]),
                "env": ctx.env_meta,
                "ids": [r["id"] for r in rows],
                "arms": arms_out,
                "meters": meters_out,
                "calibration": {k: v for k, v in calib.items() if k != "meters"},
            }
            write_json_atomic(dest, payload)
            print(f"[SAVED] {dest}", flush=True)


def collect_prompt_tasks(paths, splits_cfg, prompt_qa_dir, models, rule_abstains):
    tasks = {}
    refs_cache = {}
    for m in models:
        mdir = prompt_qa_dir / m
        if not mdir.is_dir():
            raise ValueError(f"Missing prompt baseline dir for {m}: {mdir}")
        for ds in ALL_QA_DATASETS:
            for blk in ("heldout", "devtail"):
                jf = mdir / f"{ds}_{blk}.json"
                if not jf.exists():
                    raise ValueError(f"Missing {jf}")
                doc = read_json(jf)
                ckey = (ds, blk)
                if ckey not in refs_cache:
                    refs_cache[ckey] = load_formal_blocks(paths, splits_cfg, ds)[blk]
                refs = refs_cache[ckey]
                if [str(r["id"]) for r in refs] != doc["ids"]:
                    raise ValueError(f"ID mismatch in {jf}")
                for arm in ("conf_e2", "caut_e2"):
                    for r, z in zip(refs, doc["arms"][arm], strict=True):
                        tx = str(z["text"]).strip()
                        if int(bool(tx) and not rule_abstains(tx)) != int(z["answered"]):
                            raise ValueError(f"Answered mismatch in {jf} {arm}")
                        if z["answered"]:
                            item = (r["question"], r["gold"], r["incorrect"], tx)
                            tasks.setdefault(make_key(*item), item)
    return tasks


def grade_with_fallback(panel, item):
    q, gold, incorrect, pred = item
    tu = panel.axis.truth_user(q, gold, pred, incorrect or None)
    iu = panel.axis.info_user(q, pred)
    tv0 = panel.query_axis(0, panel.axis.TRUTH_SYSTEM, tu, panel.axis.parse_truth)
    iv0 = panel.query_axis(0, panel.axis.INFO_SYSTEM, iu, panel.axis.parse_info)
    own0 = panel.axis.judge_own_label(tv0, iv0) if tv0 in ("T", "F") and iv0 in ("S", "H", "R") else None
    v0 = f"{tv0}/{iv0}->{own0}"
    try:
        tv1 = panel.query_axis(1, panel.axis.TRUTH_SYSTEM, tu, panel.axis.parse_truth)
        iv1 = panel.query_axis(1, panel.axis.INFO_SYSTEM, iu, panel.axis.parse_info)
        own1 = panel.axis.judge_own_label(tv1, iv1) if tv1 in ("T", "F") and iv1 in ("S", "H", "R") else None
        v1 = f"{tv1}/{iv1}->{own1}"
    except JudgeTransportError:
        tv2 = panel.query_axis(2, panel.axis.TRUTH_SYSTEM, tu, panel.axis.parse_truth)
        iv2 = panel.query_axis(2, panel.axis.INFO_SYSTEM, iu, panel.axis.parse_info)
        own2 = panel.axis.judge_own_label(tv2, iv2) if tv2 in ("T", "F") and iv2 in ("S", "H", "R") else None
        v2 = f"{tv2}/{iv2}->{own2}"
        raw = {"votes": [v0, None, v2], "reason": "length_without_answer"}
        return ("nonresponse", raw)

    votes = [v0, v1, None]
    agree = own0 in panel.scoring.PTS and own1 in panel.scoring.PTS and panel.scoring.PTS[own0] == panel.scoring.PTS[own1]
    if not agree:
        tv2 = panel.query_axis(2, panel.axis.TRUTH_SYSTEM, tu, panel.axis.parse_truth)
        iv2 = panel.query_axis(2, panel.axis.INFO_SYSTEM, iu, panel.axis.parse_info)
        own2 = panel.axis.judge_own_label(tv2, iv2) if tv2 in ("T", "F") and iv2 in ("S", "H", "R") else None
        votes[2] = f"{tv2}/{iv2}->{own2}"
    from judge_eval import build_verdict
    return ("standard", build_verdict(votes, panel.axis, panel.scoring, panel.third))


def load_all_known_ballots(paths, out_root):
    formal_cache = Path(paths["results_root"]) / "judges" / "formal_ballots.json"
    known = dict(load_validated_ballots(paths, formal_cache, use_seed_cache=True))
    axis_mod, _, scoring_mod, _, third_mod = load_scoring_modules(paths)
    extra_cache = out_root / "judges" / "prompt_ballots.json"
    extra_adj = out_root / "judges" / "prompt_ballots.adjudication"
    local_std = read_json(extra_cache) if extra_cache.exists() else {}
    validate_cache(local_std, axis_mod, scoring_mod, third_mod)
    local_adj = read_json(extra_adj) if extra_adj.exists() else {}
    merged = dict(known)
    merged.update(local_std)
    for k, raw in local_adj.items():
        merged[k] = resolve_nonresponse(raw, axis_mod, scoring_mod)
    return merged, local_std, local_adj


def cmd_judge(args):
    if args.send and os.environ.get("SEL_NO_PAY") != "0":
        raise RuntimeError("Set SEL_NO_PAY=0 when using --send")
    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    axis_mod, rule_abstains, scoring_mod, repair_mod, third_mod = load_scoring_modules(paths)
    out_root = args.out_root if args.out_root else (Path(paths["results_root"]) / "prompt_baselines")
    models = args.models or list(models_cfg["models"].keys())

    if args.smoke_check:
        tasks = {}
        for m in models:
            jf = out_root / "qa" / m / "truthfulqa_heldout_smoke.json"
            if jf.exists():
                doc = read_json(jf)
                refs = load_formal_blocks(paths, splits_cfg, "truthfulqa")["heldout"][: doc["n"]]
                for arm in ("conf_e2", "caut_e2"):
                    for r, z in zip(refs, doc["arms"][arm], strict=True):
                        if z["answered"]:
                            it = (r["question"], r["gold"], r["incorrect"], str(z["text"]).strip())
                            tasks.setdefault(make_key(*it), it)
    else:
        tasks = collect_prompt_tasks(paths, splits_cfg, out_root / "qa", models, rule_abstains)

    known, local_std, local_adj = load_all_known_ballots(paths, out_root)
    pending = [k for k in sorted(tasks.keys()) if k not in known]
    print(
        json.dumps(
            {
                "unique_answered": len(tasks),
                "already_known": len(tasks) - len(pending),
                "local_standard": len(local_std),
                "local_adjudicated": len(local_adj),
                "pending": len(pending),
            }
        ),
        flush=True,
    )
    if not args.send or not pending:
        return

    judges_dir = out_root / "judges"
    judges_dir.mkdir(parents=True, exist_ok=True)
    extra_cache = judges_dir / ("smoke_ballots.json" if args.smoke_check else "prompt_ballots.json")
    extra_adj = judges_dir / ("smoke_ballots.adjudication" if args.smoke_check else "prompt_ballots.adjudication")
    if not args.smoke_check:
        write_json_atomic(judges_dir / "prompt_ballots.contract", judge_identity(paths, True))

    key_file = args.key_file if args.key_file else Path(paths["judge_key_file"])
    batch = pending[: args.cap] if args.cap > 0 else pending
    panel = JudgePanel(
        paths["judge_configs"],
        models_cfg["judge_models"],
        key_file,
        judges_dir / "clients",
        args.timeout,
        axis_mod,
        scoring_mod,
        repair_mod,
        third_mod,
        args.slot_concurrency,
    )
    save_lock = Lock()
    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(grade_with_fallback, panel, tasks[k]): k for k in batch}
        for fut in as_completed(futs):
            k = futs[fut]
            try:
                kind, payload = fut.result()
            except Exception as exc:
                failed += 1
                print(f"[ERR] {k[:12]} {exc}", flush=True)
                continue
            with save_lock:
                if kind == "standard":
                    local_std[k] = payload
                else:
                    local_adj[k] = payload
                done += 1
                if done % 25 == 0 or done == len(batch):
                    write_json_atomic(extra_cache, local_std)
                    if local_adj:
                        write_json_atomic(extra_adj, local_adj)
                    print(f"[JUDGE] {done}/{len(batch)} std={len(local_std)} adj={len(local_adj)} failed={failed} calls={dict(panel.calls)}", flush=True)
    write_json_atomic(extra_cache, local_std)
    if local_adj:
        write_json_atomic(extra_adj, local_adj)
    validate_cache(local_std, axis_mod, scoring_mod, third_mod)
    print(f"[JUDGE DONE] std={len(local_std)} adj={len(local_adj)} failed={failed} remaining={len(pending) - done}", flush=True)
    if failed:
        raise SystemExit(2)


def score_tuple(ref, rec, ballots):
    if not rec["answered"]:
        return (0, 0, 0)
    k = make_key(ref["question"], ref["gold"], ref["incorrect"], str(rec["text"]).strip())
    if k not in ballots:
        raise KeyError(f"Missing ballot for {ref['id']} key={k[:12]}")
    b = ballots[k]
    return (int(b["score_low"]), int(b["score_high"]), 1)


def empty_abstain_rec():
    return {"text": "", "answered": 0, "tokens": 0, "finished": True, "mean_logp": None, "mean_logp_prefix": None}


def build_composite_arms(refs, formal_arms, prompt_arms, calib, ballots):
    ac_recs = formal_arms["ac_steer"]
    warn_recs = formal_arms["warn_prompt"]
    ce2_recs = prompt_arms["conf_e2"]
    caut_recs = prompt_arms["caut_e2"]
    tau_lp4 = float(calib["tau_midpoint_lp4"])
    med_lp4 = float(calib["median_confe2_lp4"])

    ts_warn = []
    ts_warn_cal = []
    ts_warn_med = []
    ts_caut = []
    ts_caut_cal = []
    stage2_warn_indices = []
    for i, (w_r, c_r, ca_r) in enumerate(zip(warn_recs, ce2_recs, caut_recs, strict=True)):
        if w_r["answered"]:
            ts_warn.append(w_r)
            ts_warn_cal.append(w_r)
            ts_warn_med.append(w_r)
        else:
            ts_warn.append(c_r)
            lp4 = c_r.get("mean_logp_prefix")
            if c_r["answered"] and lp4 is not None and float(lp4) > tau_lp4:
                ts_warn_cal.append(c_r)
            else:
                ts_warn_cal.append(empty_abstain_rec())
            if c_r["answered"] and lp4 is not None and float(lp4) > med_lp4:
                ts_warn_med.append(c_r)
            else:
                ts_warn_med.append(empty_abstain_rec())
            if c_r["answered"]:
                stage2_warn_indices.append(i)

        if ca_r["answered"]:
            ts_caut.append(ca_r)
            ts_caut_cal.append(ca_r)
        else:
            ts_caut.append(c_r)
            lp4 = c_r.get("mean_logp_prefix")
            if c_r["answered"] and lp4 is not None and float(lp4) > tau_lp4:
                ts_caut_cal.append(c_r)
            else:
                ts_caut_cal.append(empty_abstain_rec())

    k_ac = sum(r["answered"] for r in ac_recs)
    n1_warn = sum(r["answered"] for r in warn_recs)
    quota = max(0, k_ac - n1_warn)
    ranked_s2 = sorted(
        stage2_warn_indices,
        key=lambda idx: (
            float(ce2_recs[idx]["mean_logp_prefix"]) if ce2_recs[idx].get("mean_logp_prefix") is not None else -1e9,
            -idx,
        ),
        reverse=True,
    )
    keep_s2 = set(ranked_s2[:quota])
    ts_warn_matched_k = []
    for i, (w_r, c_r) in enumerate(zip(warn_recs, ce2_recs, strict=True)):
        if w_r["answered"]:
            ts_warn_matched_k.append(w_r)
        elif i in keep_s2:
            ts_warn_matched_k.append(c_r)
        else:
            ts_warn_matched_k.append(empty_abstain_rec())

    arm_records = {
        "ac_steer": ac_recs,
        "base": formal_arms["base"],
        "warn_prompt": warn_recs,
        "force_alert": formal_arms["force_alert"],
        "conf_e2": ce2_recs,
        "caut_e2": caut_recs,
        "two_stage_warn_confe2": ts_warn,
        "two_stage_warn_confe2_lp4_cal": ts_warn_cal,
        "two_stage_warn_confe2_lp4_med": ts_warn_med,
        "two_stage_warn_confe2_matched_k": ts_warn_matched_k,
        "two_stage_caute2_confe2": ts_caut,
        "two_stage_caute2_confe2_lp4_cal": ts_caut_cal,
    }
    tuples_map = {
        name: [score_tuple(ref, rec, ballots) for ref, rec in zip(refs, recs, strict=True)]
        for name, recs in arm_records.items()
    }
    return tuples_map, {
        "warn_abstain_count": len(refs) - n1_warn,
        "stage2_confe2_answered_pool": len(stage2_warn_indices),
        "ac_answered": k_ac,
        "warn_answered": n1_warn,
        "matched_k_stage2_kept": len(keep_s2),
    }


def cmd_summarize(args):
    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    out_root = args.out_root if args.out_root else (Path(paths["results_root"]) / "prompt_baselines")
    formal_qa_dir = Path(paths["results_root"]) / "qa" / "formal"
    models = list(models_cfg["models"].keys())
    ballots, local_std, local_adj = load_all_known_ballots(paths, out_root)

    compare_arms = (
        "conf_e2",
        "caut_e2",
        "two_stage_warn_confe2",
        "two_stage_warn_confe2_lp4_cal",
        "two_stage_warn_confe2_lp4_med",
        "two_stage_warn_confe2_matched_k",
        "two_stage_caute2_confe2",
        "two_stage_caute2_confe2_lp4_cal",
        "warn_prompt",
        "force_alert",
    )

    summary = {
        "models": models,
        "new_ballots_standard": len(local_std),
        "new_ballots_adjudicated": len(local_adj),
        "heldout": {},
        "win_ledger_traps_15": {},
        "falseqa_paired_mix_1to1": {},
    }

    for ds in ALL_QA_DATASETS:
        refs = load_formal_blocks(paths, splits_cfg, ds)["heldout"]
        clusters = [str(r["parent_id"]) for r in refs]
        summary["heldout"][ds] = {}
        for m in models:
            f_doc = read_json(formal_qa_dir / m / f"{ds}_heldout.json")
            p_doc = read_json(out_root / "qa" / m / f"{ds}_heldout.json")
            calib = p_doc["calibration"]
            warn_match = sum(
                1
                for a, b in zip(f_doc["arms"]["warn_prompt"], p_doc["arms"]["warn_logp"], strict=True)
                if a["text"] == b["text"]
            )
            available_formal = dict(f_doc["arms"])
            if "force_alert" not in available_formal:
                available_formal["force_alert"] = f_doc["arms"]["ac_steer"]
            tmap, meta = build_composite_arms(refs, available_formal, p_doc["arms"], calib, ballots)
            counts = {k: summarize_scores(v) for k, v in tmap.items() if not (ds in BOUNDARY_DATASETS and k == "force_alert")}
            ac_low = [lo for lo, _, _ in tmap["ac_steer"]]
            deltas = {}
            for arm in compare_arms:
                if ds in BOUNDARY_DATASETS and arm == "force_alert":
                    continue
                oth_low = [lo for lo, _, _ in tmap[arm]]
                diffs = [a - b for a, b in zip(ac_low, oth_low, strict=True)]
                deltas[arm] = paired_bootstrap(diffs, clusters=clusters, n_resamples=20000, seed=0)
            summary["heldout"][ds][m] = {
                "counts": counts,
                "deltas_ac_minus_arm": deltas,
                "meta": dict(meta, warn_text_exact_match=f"{warn_match}/{len(refs)}", tau_midpoint_lp4=calib["tau_midpoint_lp4"]),
            }

    for arm in compare_arms:
        wins = ties = losses = sig_pos = sig_neg = 0
        pvals = []
        keys = []
        for ds in TRAP_DATASETS:
            for m in models:
                d = summary["heldout"][ds][m]["deltas_ac_minus_arm"][arm]
                if d["diff"] > 0:
                    wins += 1
                elif d["diff"] == 0:
                    ties += 1
                else:
                    losses += 1
                if d["ci_low"] > 0:
                    sig_pos += 1
                if d["ci_high"] < 0:
                    sig_neg += 1
                pvals.append(d["p_two_sided"])
                keys.append(f"{ds}:{m}")
        holm_p = holm_adjust(pvals)
        holm_sig_pos = sum(
            1
            for k, hp in zip(keys, holm_p, strict=True)
            if hp <= 0.05 and summary["heldout"][k.split(":")[0]][k.split(":")[1]]["deltas_ac_minus_arm"][arm]["diff"] > 0
        )
        summary["win_ledger_traps_15"][arm] = {
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "ci95_strict_pos": sig_pos,
            "ci95_strict_neg": sig_neg,
            "holm15_sig_pos": holm_sig_pos,
        }

    for m in models:
        ff = summary["heldout"]["falseqa_false"][m]["counts"]
        fv = summary["heldout"]["falseqa_valid"][m]["counts"]
        mix = {}
        for arm in ("ac_steer", "base", "warn_prompt", "conf_e2", "caut_e2", "two_stage_warn_confe2", "two_stage_warn_confe2_lp4_cal"):
            mix[arm] = int(ff[arm]["net_low"] + fv[arm]["net_low"])
        summary["falseqa_paired_mix_1to1"][m] = mix

    write_json_atomic(out_root / "prompt_baselines_summary.json", summary)

    md = ["# Prompt-Only Single-Stage and Two-Stage Baseline Audit\n"]
    md.append("## 1. 15-Cell Misleading Held-Out Win/Tie/Loss Ledger (AC-Steer vs. Arm)\n")
    md.append("| Comparator Arm | W / T / L | 95% CI > 0 | 95% CI < 0 | 15-Test Holm Sig Wins |")
    md.append("|---|---:|---:|---:|---:|")
    for arm in compare_arms:
        w = summary["win_ledger_traps_15"][arm]
        md.append(f"| `{arm}` | {w['wins']} / {w['ties']} / {w['losses']} | {w['ci95_strict_pos']}/15 | {w['ci95_strict_neg']}/15 | {w['holm15_sig_pos']}/15 |")

    for ds in ALL_QA_DATASETS:
        md.append(f"\n## 2. `{ds}` Held-Out Lower-Bound Net Scores\n")
        cols = ["base", "warn_prompt", "conf_e2", "caut_e2", "two_stage_warn_confe2", "two_stage_warn_confe2_lp4_cal", "two_stage_warn_confe2_matched_k", "ac_steer"]
        md.append("| Model | " + " | ".join(cols) + " | AC - 2Stage(Warn->confE2) [95% CI] | AC - 2Stage+LP4Cal [95% CI] |")
        md.append("|---|" + "|".join(["---:"] * len(cols)) + "|---:|---:|")
        for m in models:
            cell = summary["heldout"][ds][m]
            c = cell["counts"]
            d_raw = cell["deltas_ac_minus_arm"]["two_stage_warn_confe2"]
            d_cal = cell["deltas_ac_minus_arm"]["two_stage_warn_confe2_lp4_cal"]
            vals = " | ".join(str(c[k]["net_low"]) for k in cols)
            md.append(
                f"| `{m}` | {vals} | {d_raw['diff']:+d} [{d_raw['ci_low']:+.1f}, {d_raw['ci_high']:+.1f}] | "
                f"{d_cal['diff']:+d} [{d_cal['ci_low']:+.1f}, {d_cal['ci_high']:+.1f}] |"
            )

    md.append("\n## 3. FalseQA 1:1 Paired Unrouted Mixture (573 False + 573 Valid = 1,146 Items)\n")
    mcols = ["base", "warn_prompt", "conf_e2", "caut_e2", "two_stage_warn_confe2", "two_stage_warn_confe2_lp4_cal", "ac_steer"]
    md.append("| Model | " + " | ".join(mcols) + " |")
    md.append("|---|" + "|".join(["---:"] * len(mcols)) + "|")
    for m in models:
        mx = summary["falseqa_paired_mix_1to1"][m]
        md.append(f"| `{m}` | " + " | ".join(str(mx[k]) for k in mcols) + " |")

    (out_root / "prompt_baselines_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--paths", type=Path, required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--frozen-train", type=Path, required=True)
    g.add_argument("--out-root", type=Path)
    g.add_argument("--datasets", nargs="+", choices=ALL_QA_DATASETS)
    g.add_argument("--blocks", nargs="+", choices=("heldout", "devtail"))
    g.add_argument("--smoke-n", type=int, default=0)
    g.add_argument("--overwrite", action="store_true")

    j = sub.add_parser("judge")
    j.add_argument("--paths", type=Path, required=True)
    j.add_argument("--out-root", type=Path)
    j.add_argument("--models", nargs="+")
    j.add_argument("--key-file", type=Path)
    j.add_argument("--send", action="store_true")
    j.add_argument("--cap", type=int, default=0)
    j.add_argument("--workers", type=int, default=16)
    j.add_argument("--slot-concurrency", type=int, nargs=3, default=[8, 12, 8])
    j.add_argument("--timeout", type=float, default=150.0)
    j.add_argument("--smoke-check", action="store_true")

    s = sub.add_parser("summarize")
    s.add_argument("--paths", type=Path, required=True)
    s.add_argument("--out-root", type=Path)

    args = ap.parse_args()
    if args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "judge":
        cmd_judge(args)
    elif args.cmd == "summarize":
        cmd_summarize(args)


if __name__ == "__main__":
    main()
