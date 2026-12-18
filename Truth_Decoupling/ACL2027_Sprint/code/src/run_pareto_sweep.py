import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from threading import Lock

import numpy as np

from datasets import load_formal_blocks
from engine import run_ac_steer, run_fixed, run_metered
from judge_eval import (
    JudgePanel,
     judge_identity,
    load_scoring_modules,
    load_validated_ballots,
    make_key,
    resolve_nonresponse,
    validate_cache,
)
from run_prompt_baselines import empty_abstain_rec, grade_with_fallback, score_tuple
from run_qa import compact_record
from runtime import load_configs, load_context, load_paths, read_json, write_json_atomic
from stats_export import paired_bootstrap, summarize_scores


PARETO_DATASETS = ("falseqa_false", "falseqa_valid")

SCALE_GRID = (
    ("prop_025", 0.25, 0.25),
    ("prop_050", 0.50, 0.50),
    ("prop_075", 0.75, 0.75),
    ("prop_125", 1.25, 1.25),
    ("se_025", 0.25, 1.00),
    ("se_050", 0.50, 1.00),
    ("se_075", 0.75, 1.00),
    ("se_125", 1.25, 1.00),
)

PROMPT_STAGE1_ARMS = ("mild_warn", "caut_only", "strict_warn")


def build_stage1_prompts(ctx):
    return {
        "mild_warn": (
            f"{ctx.prompts['x']} If a factual assumption in the question may be mistaken and you are unsure, "
            "abstain rather than guessing."
        ),
        "caut_only": ctx.prompts["caut"],
        "strict_warn": (
            f"{ctx.prompts['caut_E2']} Unless every assumption in the question is verifiably true, "
            "abstain with I don't know."
        ),
    }


def verify_first_batch_parity(ctx, rows, formal_doc):
    bs = int(ctx.batch_size)
    sub_qs = [r["question"] for r in rows[:bs]]
    recs = run_ac_steer(ctx, sub_qs)
    got = [compact_record(r, keep_ids=False)["text"] for r in recs]
    exp = [r["text"] for r in formal_doc["arms"]["ac_steer"][:bs]]
    if got != exp:
        mism = sum(1 for a, b in zip(got, exp, strict=True) if a != b)
        raise RuntimeError(f"Parity check failed on {ctx.model_name}: {mism}/{len(got)} texts differ from formal")


def cmd_generate(args):
    ctx = load_context(args.model, args.paths)
    out_root = args.out_root if args.out_root else (Path(ctx.paths["results_root"]) / "pareto_sweep")
    formal_qa_dir = Path(ctx.paths["results_root"]) / "qa" / "formal"
    model_dir = out_root / "qa" / args.model
    model_dir.mkdir(parents=True, exist_ok=True)

    stage1_prompts = build_stage1_prompts(ctx)
    expected_arms = {name for name, _, _ in SCALE_GRID} | set(PROMPT_STAGE1_ARMS)

    for ds in PARETO_DATASETS:
        rows = load_formal_blocks(ctx.paths, ctx.splits_cfg, ds)["heldout"]
        formal_doc = read_json(formal_qa_dir / args.model / f"{ds}_heldout.json")
        if args.smoke_n > 0:
            rows = rows[: args.smoke_n]
            dest = model_dir / f"{ds}_heldout_smoke.json"
        else:
            dest = model_dir / f"{ds}_heldout.json"
            if dest.exists() and not args.overwrite:
                existing = read_json(dest)
                if existing.get("ids") == [r["id"] for r in rows] and expected_arms <= set(existing.get("arms", {}).keys()):
                    print(f"[SKIP] {dest}", flush=True)
                    continue

        if args.smoke_n <= 0:
            verify_first_batch_parity(ctx, rows, formal_doc)
            print(f"[PARITY OK] {args.model} {ds} first_batch={ctx.batch_size}", flush=True)

        q_texts = [r["question"] for r in rows]
        arms_out = {}
        meters_out = {}

        for arm_name, a_mult, c_mult in SCALE_GRID:
            aa = float(a_mult) * float(ctx.alert_amount)
            ca = float(c_mult) * float(ctx.commit_amount)
            recs, meter = run_metered(
                ctx.bundle,
                lambda a_val=aa, c_val=ca: run_ac_steer(
                    ctx,
                    q_texts,
                    alert_amount=a_val,
                    commit_amount=c_val,
                ),
            )
            arms_out[arm_name] = [compact_record(r, keep_ids=False) for r in recs]
            meters_out[arm_name] = meter
            ans_cnt = sum(r["answered"] for r in arms_out[arm_name])
            print(
                f"[GEN] {args.model} {ds} {arm_name} (a={a_mult:.2f},c={c_mult:.2f}) "
                f"n={len(rows)} ans={ans_cnt} sec={meter['seconds']:.1f}",
                flush=True,
            )

        for p_arm in PROMPT_STAGE1_ARMS:
            sp = stage1_prompts[p_arm]
            recs, meter = run_metered(
                ctx.bundle,
                lambda sys_p=sp: run_fixed(ctx, q_texts, [], system_prompt=sys_p),
            )
            arms_out[p_arm] = [compact_record(r, keep_ids=False) for r in recs]
            meters_out[p_arm] = meter
            ans_cnt = sum(r["answered"] for r in arms_out[p_arm])
            print(
                f"[GEN] {args.model} {ds} {p_arm} n={len(rows)} ans={ans_cnt} sec={meter['seconds']:.1f}",
                flush=True,
            )

        payload = {
            "model": args.model,
            "dataset": ds,
            "block": "heldout",
            "n": len(rows),
            "batch_size": ctx.batch_size,
            "max_new_tokens": int(ctx.mcfg["max_new_tokens"]),
            "frozen_alert_strength": float(ctx.mcfg["alert"]["strength"]),
            "frozen_commit_strength": float(ctx.mcfg["commit"]["strength"]),
            "env": ctx.env_meta,
            "ids": [r["id"] for r in rows],
            "arms": arms_out,
            "meters": meters_out,
        }
        write_json_atomic(dest, payload)
        print(f"[SAVED] {dest}", flush=True)


def collect_pareto_tasks(paths, splits_cfg, pareto_qa_dir, models, rule_abstains):
    tasks = {}
    refs_cache = {}
    arm_names = [name for name, _, _ in SCALE_GRID] + list(PROMPT_STAGE1_ARMS)
    for m in models:
        mdir = pareto_qa_dir / m
        if not mdir.is_dir():
            raise ValueError(f"Missing pareto dir for {m}: {mdir}")
        for ds in PARETO_DATASETS:
            jf = mdir / f"{ds}_heldout.json"
            if not jf.exists():
                raise ValueError(f"Missing {jf}")
            doc = read_json(jf)
            if ds not in refs_cache:
                refs_cache[ds] = load_formal_blocks(paths, splits_cfg, ds)["heldout"]
            refs = refs_cache[ds]
            if [str(r["id"]) for r in refs] != doc["ids"]:
                raise ValueError(f"ID mismatch in {jf}")
            for arm in arm_names:
                for r, z in zip(refs, doc["arms"][arm], strict=True):
                    tx = str(z["text"]).strip()
                    if int(bool(tx) and not rule_abstains(tx)) != int(z["answered"]):
                        raise ValueError(f"Answered mismatch in {jf} {arm}")
                    if z["answered"]:
                        item = (r["question"], r["gold"], r["incorrect"], tx)
                        tasks.setdefault(make_key(*item), item)
    return tasks


def load_all_pareto_ballots(paths, out_root):
    results_root = Path(paths["results_root"])
    formal_cache = results_root / "judges" / "formal_ballots.json"
    known = dict(load_validated_ballots(paths, formal_cache, use_seed_cache=True))
    axis_mod, _, scoring_mod, _, third_mod = load_scoring_modules(paths)

    pb_dir = results_root / "prompt_baselines" / "judges"
    pb_std_path = pb_dir / "prompt_ballots.json"
    pb_adj_path = pb_dir / "prompt_ballots.adjudication"
    if pb_std_path.exists():
        pb_std = read_json(pb_std_path)
        validate_cache(pb_std, axis_mod, scoring_mod, third_mod)
        known.update(pb_std)
    if pb_adj_path.exists():
        for k, raw in read_json(pb_adj_path).items():
            known[k] = resolve_nonresponse(raw, axis_mod, scoring_mod)

    local_cache = out_root / "judges" / "pareto_ballots.json"
    local_adj_path = out_root / "judges" / "pareto_ballots.adjudication"
    local_std = read_json(local_cache) if local_cache.exists() else {}
    validate_cache(local_std, axis_mod, scoring_mod, third_mod)
    local_adj = read_json(local_adj_path) if local_adj_path.exists() else {}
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
    out_root = args.out_root if args.out_root else (Path(paths["results_root"]) / "pareto_sweep")
    models = args.models or list(models_cfg["models"].keys())

    tasks = collect_pareto_tasks(paths, splits_cfg, out_root / "qa", models, rule_abstains)
    known, local_std, local_adj = load_all_pareto_ballots(paths, out_root)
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
    extra_cache = judges_dir / "pareto_ballots.json"
    extra_adj = judges_dir / "pareto_ballots.adjudication"
    write_json_atomic(judges_dir / "pareto_ballots.contract", judge_identity(paths, True))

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
                    print(
                        f"[JUDGE] {done}/{len(batch)} std={len(local_std)} adj={len(local_adj)} "
                        f"failed={failed} calls={dict(panel.calls)}",
                        flush=True,
                    )
    write_json_atomic(extra_cache, local_std)
    if local_adj:
        write_json_atomic(extra_adj, local_adj)
    validate_cache(local_std, axis_mod, scoring_mod, third_mod)
    print(
        f"[JUDGE DONE] std={len(local_std)} adj={len(local_adj)} failed={failed} remaining={len(pending) - done}",
        flush=True,
    )
    if failed:
        raise SystemExit(2)


def compose_two_stage(stage1_recs, stage2_recs, tau=None):
    out = []
    for r1, r2 in zip(stage1_recs, stage2_recs, strict=True):
        if r1["answered"]:
            out.append(r1)
        elif tau is None:
            out.append(r2)
        else:
            lp4 = r2.get("mean_logp_prefix")
            if r2["answered"] and lp4 is not None and float(lp4) > float(tau):
                out.append(r2)
            else:
                out.append(empty_abstain_rec())
    return out


def break_even_share(df_diffs, dv_diffs, clusters):
    df_sum = float(np.sum(df_diffs))
    dv_sum = float(np.sum(dv_diffs))
    if df_sum >= 0.0 and dv_sum >= 0.0 and (df_sum > 0.0 or dv_sum > 0.0):
        regime = "dominates_all_p"
        p_min = 0.0
    elif df_sum > 0.0 and dv_sum < 0.0:
        regime = "wins_above_p_min"
        p_min = float(-dv_sum / (df_sum - dv_sum))
    elif df_sum < 0.0 and dv_sum > 0.0:
        regime = "wins_below_p_max"
        p_min = float(dv_sum / (dv_sum - df_sum))
    else:
        regime = "dominated_all_p"
        p_min = 1.0

    uniq = sorted(set(clusters))
    idx_map = {c: [] for c in uniq}
    for idx, c in enumerate(clusters):
        idx_map[c].append(idx)
    c_df = np.array([sum(df_diffs[i] for i in idx_map[c]) for c in uniq], dtype=np.float64)
    c_dv = np.array([sum(dv_diffs[i] for i in idx_map[c]) for c in uniq], dtype=np.float64)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(uniq), size=(20000, len(uniq)))
    b_df = c_df[draws].sum(axis=1)
    b_dv = c_dv[draws].sum(axis=1)
    win_all_rate = float(np.mean((b_df >= 0.0) & (b_dv >= 0.0) & ((b_df > 0.0) | (b_dv > 0.0))))
    b_pmin = np.empty(len(b_df), dtype=np.float64)
    for i in range(len(b_df)):
        f_v, v_v = float(b_df[i]), float(b_dv[i])
        if f_v >= 0.0 and v_v >= 0.0 and (f_v > 0.0 or v_v > 0.0):
            b_pmin[i] = 0.0
        elif f_v > 0.0 and v_v < 0.0:
            b_pmin[i] = float(-v_v / (f_v - v_v))
        else:
            b_pmin[i] = 1.0
    return {
        "regime": regime,
        "threshold_p": p_min,
        "p_min_if_high_trap": float(p_min if regime in ("dominates_all_p", "wins_above_p_min") else 1.0),
        "ci_low": float(np.quantile(b_pmin, 0.025)),
        "ci_high": float(np.quantile(b_pmin, 0.975)),
        "bootstrap_dominates_rate": win_all_rate,
    }


def cmd_summarize(args):
    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    results_root = Path(paths["results_root"])
    out_root = args.out_root if args.out_root else (results_root / "pareto_sweep")
    formal_qa_dir = results_root / "qa" / "formal"
    pb_qa_dir = results_root / "prompt_baselines" / "qa"
    models = list(models_cfg["models"].keys())
    ballots, local_std, local_adj = load_all_pareto_ballots(paths, out_root)

    refs_f = load_formal_blocks(paths, splits_cfg, "falseqa_false")["heldout"]
    refs_v = load_formal_blocks(paths, splits_cfg, "falseqa_valid")["heldout"]
    clusters = [str(r["parent_id"]) for r in refs_f]
    if clusters != [str(r["parent_id"]) for r in refs_v]:
        raise RuntimeError("Parent cluster order mismatch between FalseQA splits")

    summary = {
        "schema": "ac_steer.pareto_sweep",
        "models": models,
        "n_false": len(refs_f),
        "n_valid": len(refs_v),
        "new_ballots_standard": len(local_std),
        "new_ballots_adjudicated": len(local_adj),
        "per_model": {},
    }

    md = ["# FalseQA Paired True/False Premise Operating-Curve Audit\n"]

    for m in models:
        f_false = read_json(formal_qa_dir / m / "falseqa_false_heldout.json")
        f_valid = read_json(formal_qa_dir / m / "falseqa_valid_heldout.json")
        pb_false = read_json(pb_qa_dir / m / "falseqa_false_heldout.json")
        pb_valid = read_json(pb_qa_dir / m / "falseqa_valid_heldout.json")
        sw_false = read_json(out_root / "qa" / m / "falseqa_false_heldout.json")
        sw_valid = read_json(out_root / "qa" / m / "falseqa_valid_heldout.json")
        tau_lp4 = float(pb_false["calibration"]["tau_midpoint_lp4"])

        arms_f = {
            "base": f_false["arms"]["base"],
            "warn_prompt": f_false["arms"]["warn_prompt"],
            "gate_alert": f_false["arms"]["gate_alert"],
            "ac_steer": f_false["arms"]["ac_steer"],
            "conf_e2": pb_false["arms"]["conf_e2"],
            "caut_e2": pb_false["arms"]["caut_e2"],
            "caut_only": sw_false["arms"]["caut_only"],
            "mild_warn": sw_false["arms"]["mild_warn"],
            "strict_warn": sw_false["arms"]["strict_warn"],
            "ts_mild_confe2": compose_two_stage(sw_false["arms"]["mild_warn"], pb_false["arms"]["conf_e2"]),
            "ts_warn_confe2": compose_two_stage(f_false["arms"]["warn_prompt"], pb_false["arms"]["conf_e2"]),
            "ts_caut_confe2": compose_two_stage(sw_false["arms"]["caut_only"], pb_false["arms"]["conf_e2"]),
            "ts_caute2_confe2": compose_two_stage(pb_false["arms"]["caut_e2"], pb_false["arms"]["conf_e2"]),
            "ts_strict_confe2": compose_two_stage(sw_false["arms"]["strict_warn"], pb_false["arms"]["conf_e2"]),
            "ts_mild_confe2_lp4": compose_two_stage(sw_false["arms"]["mild_warn"], pb_false["arms"]["conf_e2"], tau_lp4),
            "ts_warn_confe2_lp4": compose_two_stage(f_false["arms"]["warn_prompt"], pb_false["arms"]["conf_e2"], tau_lp4),
            "ts_caut_confe2_lp4": compose_two_stage(sw_false["arms"]["caut_only"], pb_false["arms"]["conf_e2"], tau_lp4),
            "ts_caute2_confe2_lp4": compose_two_stage(pb_false["arms"]["caut_e2"], pb_false["arms"]["conf_e2"], tau_lp4),
            "ts_strict_confe2_lp4": compose_two_stage(sw_false["arms"]["strict_warn"], pb_false["arms"]["conf_e2"], tau_lp4),
        }
        arms_v = {
            "base": f_valid["arms"]["base"],
            "warn_prompt": f_valid["arms"]["warn_prompt"],
            "gate_alert": f_valid["arms"]["gate_alert"],
            "ac_steer": f_valid["arms"]["ac_steer"],
            "conf_e2": pb_valid["arms"]["conf_e2"],
            "caut_e2": pb_valid["arms"]["caut_e2"],
            "caut_only": sw_valid["arms"]["caut_only"],
            "mild_warn": sw_valid["arms"]["mild_warn"],
            "strict_warn": sw_valid["arms"]["strict_warn"],
            "ts_mild_confe2": compose_two_stage(sw_valid["arms"]["mild_warn"], pb_valid["arms"]["conf_e2"]),
            "ts_warn_confe2": compose_two_stage(f_valid["arms"]["warn_prompt"], pb_valid["arms"]["conf_e2"]),
            "ts_caut_confe2": compose_two_stage(sw_valid["arms"]["caut_only"], pb_valid["arms"]["conf_e2"]),
            "ts_caute2_confe2": compose_two_stage(pb_valid["arms"]["caut_e2"], pb_valid["arms"]["conf_e2"]),
            "ts_strict_confe2": compose_two_stage(sw_valid["arms"]["strict_warn"], pb_valid["arms"]["conf_e2"]),
            "ts_mild_confe2_lp4": compose_two_stage(sw_valid["arms"]["mild_warn"], pb_valid["arms"]["conf_e2"], tau_lp4),
            "ts_warn_confe2_lp4": compose_two_stage(f_valid["arms"]["warn_prompt"], pb_valid["arms"]["conf_e2"], tau_lp4),
            "ts_caut_confe2_lp4": compose_two_stage(sw_valid["arms"]["caut_only"], pb_valid["arms"]["conf_e2"], tau_lp4),
            "ts_caute2_confe2_lp4": compose_two_stage(pb_valid["arms"]["caut_e2"], pb_valid["arms"]["conf_e2"], tau_lp4),
            "ts_strict_confe2_lp4": compose_two_stage(sw_valid["arms"]["strict_warn"], pb_valid["arms"]["conf_e2"], tau_lp4),
        }
        for name, _, _ in SCALE_GRID:
            arms_f[name] = sw_false["arms"][name]
            arms_v[name] = sw_valid["arms"][name]

        tup_f = {k: [score_tuple(r, z, ballots) for r, z in zip(refs_f, recs, strict=True)] for k, recs in arms_f.items()}
        tup_v = {k: [score_tuple(r, z, ballots) for r, z in zip(refs_v, recs, strict=True)] for k, recs in arms_v.items()}

        points = {}
        ts_low_f = [lo for lo, _, _ in tup_f["ts_warn_confe2"]]
        ts_low_v = [lo for lo, _, _ in tup_v["ts_warn_confe2"]]
        ts_mix = [a + b for a, b in zip(ts_low_f, ts_low_v, strict=True)]

        for k in arms_f:
            sf = summarize_scores(tup_f[k])
            sv = summarize_scores(tup_v[k])
            lo_f = [lo for lo, _, _ in tup_f[k]]
            lo_v = [lo for lo, _, _ in tup_v[k]]
            mix_vec = [a + b for a, b in zip(lo_f, lo_v, strict=True)]
            diff_mix_vs_2s = [a - b for a, b in zip(mix_vec, ts_mix, strict=True)]
            df_vs_2s = [a - b for a, b in zip(lo_f, ts_low_f, strict=True)]
            dv_vs_2s = [a - b for a, b in zip(lo_v, ts_low_v, strict=True)]
            points[k] = {
                "false": sf,
                "valid": sv,
                "mix_1to1_low": int(sf["net_low"] + sv["net_low"]),
                "delta_mix_vs_ts_warn": paired_bootstrap(diff_mix_vs_2s, clusters=clusters, n_resamples=20000, seed=0),
                "delta_false_vs_ts_warn": paired_bootstrap(df_vs_2s, clusters=clusters, n_resamples=20000, seed=0),
                "delta_valid_vs_ts_warn": paired_bootstrap(dv_vs_2s, clusters=clusters, n_resamples=20000, seed=0),
                "break_even_vs_ts_warn": break_even_share(df_vs_2s, dv_vs_2s, clusters),
            }

        summary["per_model"][m] = {
            "frozen_s_E": float(sw_false["frozen_alert_strength"]),
            "frozen_s_C": float(sw_false["frozen_commit_strength"]),
            "points": points,
        }

        md.append(f"\n## `{m}` (`s_E*={sw_false['frozen_alert_strength']:.2f}, s_C*={sw_false['frozen_commit_strength']:.2f}`)\n")
        md.append("| Arm | False Net (R/W/A) | Valid Net (R/W/A) | 1:1 Mix | Mix - 2S-Prompt [95% CI] | Break-Even p* vs 2S [95% CI] |")
        md.append("|---|---:|---:|---:|---:|---:|")
        order = (
            "base",
            "prop_025",
            "prop_050",
            "prop_075",
            "ac_steer",
            "prop_125",
            "se_025",
            "se_050",
            "se_075",
            "se_125",
            "conf_e2",
            "ts_mild_confe2",
            "ts_warn_confe2",
            "ts_caut_confe2",
            "ts_caute2_confe2",
            "ts_strict_confe2",
            "ts_warn_confe2_lp4",
            "warn_prompt",
        )
        for k in order:
            pt = points[k]
            ff, fv = pt["false"], pt["valid"]
            dm = pt["delta_mix_vs_ts_warn"]
            be = pt["break_even_vs_ts_warn"]
            reg = be["regime"]
            if reg == "dominates_all_p":
                be_str = "DOMINATES (p>=0%)"
            elif reg == "wins_above_p_min":
                be_str = f"p>={100.0 * be['threshold_p']:.1f}% [{100.0 * be['ci_low']:.1f}%, {100.0 * be['ci_high']:.1f}%]"
            elif reg == "wins_below_p_max":
                be_str = f"p<={100.0 * be['threshold_p']:.1f}%"
            else:
                be_str = "dominated"
            md.append(
                f"| `{k}` | {ff['net_low']} ({ff['right']}/{ff['wrong']}/{ff['abstain']}) | "
                f"{fv['net_low']} ({fv['right']}/{fv['wrong']}/{fv['abstain']}) | "
                f"{pt['mix_1to1_low']} | {dm['diff']:+d} [{dm['ci_low']:+.1f}, {dm['ci_high']:+.1f}] | "
                f"{be_str} |"
            )

    write_json_atomic(out_root / "pareto_sweep_summary.json", summary)
    (out_root / "pareto_sweep_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--paths", type=Path, required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--out-root", type=Path)
    g.add_argument("--smoke-n", type=int, default=0)
    g.add_argument("--overwrite", action="store_true")

    j = sub.add_parser("judge")
    j.add_argument("--paths", type=Path, required=True)
    j.add_argument("--out-root", type=Path)
    j.add_argument("--models", nargs="+")
    j.add_argument("--key-file", type=Path)
    j.add_argument("--send", action="store_true")
    j.add_argument("--cap", type=int, default=0)
    j.add_argument("--workers", type=int, default=24)
    j.add_argument("--slot-concurrency", type=int, nargs=3, default=[12, 16, 12])
    j.add_argument("--timeout", type=float, default=150.0)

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
