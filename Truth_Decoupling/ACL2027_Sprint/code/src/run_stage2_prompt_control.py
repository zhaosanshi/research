import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from transformers import StoppingCriteriaList

from datasets import load_formal_blocks
from engine import (
    PrefixGate,
    compute_mean_logp,
    format_prompts,
    register_prompt_writes,
    run_ac_steer,
    run_metered,
    trim_sequence,
)
from judge_eval import (
    JudgePanel,
    judge_identity,
    load_scoring_modules,
    load_validated_ballots,
    make_key,
    resolve_nonresponse,
    validate_cache,
)
from run_prompt_baselines import (
    empty_abstain_rec,
    grade_with_fallback,
    load_train80_questions,
    score_tuple,
)
from run_qa import TRAP_DATASETS, compact_record
from runtime import (
    load_configs,
    load_context,
    load_paths,
    read_json,
    unit_rows,
    write_json_atomic,
)
from stats_export import holm_adjust, paired_bootstrap, summarize_scores


CONTROL_DATASETS = ("truthfulqa", "falseqa_false", "qa2_trap")

EXPECTED_TRIGGER_COUNTS = {
    "truthfulqa": 738,
    "falseqa_false": 1527,
    "qa2_trap": 415,
}


def extract_z4_vectors(gate, new_tokens):
    rows = new_tokens[:, : gate.k].detach().cpu().tolist()
    valid = []
    for row in rows:
        cnt = 0
        for tok in row:
            if tok in gate.stops:
                break
            cnt += 1
        valid.append(cnt)
    stacked = torch.stack(gate.states, dim=1).numpy() if gate.states else None
    vecs = []
    for i, cnt in enumerate(valid):
        if cnt == 0:
            vecs.append(gate.prefill_last[i].numpy())
        else:
            vecs.append(stacked[i, :cnt, :].mean(axis=0))
    return unit_rows(np.vstack(vecs)), valid


@torch.no_grad()
def run_recover_with_z4(ctx, questions, writes, system_prompt, w_recal=None, return_vectors=False):
    if not questions:
        return [], np.zeros((0, len(ctx.readout["w_check"])), dtype=np.float32)
    tmpl = ctx.user_template
    cap_tok = int(ctx.mcfg["max_new_tokens"])
    bs = int(ctx.batch_size)
    bundle = ctx.bundle
    vendor = ctx.vendor
    stops = vendor.prompt.stop_ids(bundle)
    layer = int(ctx.readout["monitor_layer"])
    window = int(ctx.models_cfg["prefix_window"])
    w_check = ctx.readout["w_check"]

    results = []
    z_chunks = []
    for start in range(0, len(questions), bs):
        chunk = questions[start : start + bs]
        prs = format_prompts(vendor, bundle, system_prompt, tmpl, chunk)
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = vendor.factorial._prefill_mask(inp, prs, "prompt")
        width = int(mask.shape[1])
        gate = PrefixGate(ctx.readout, "recover", width, stops, early_stop=False, window=window)
        with ExitStack() as stack:
            register_prompt_writes(stack, vendor, bundle, mask, writes)
            stack.enter_context(vendor.prompt.clamp(bundle, layer, gate.capture))
            obj = bundle.model.generate(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                use_cache=True,
                max_new_tokens=cap_tok,
                do_sample=False,
                pad_token_id=bundle.tokenizer.pad_token_id,
                stopping_criteria=StoppingCriteriaList([gate]),
                output_scores=True,
                return_dict_in_generate=True,
            )
            seqs = obj.sequences
            score_list = obj.scores
        new_toks = seqs[:, width:]
        gate.decide(new_toks)
        z_mat, valid = extract_z4_vectors(gate, new_toks)
        proj_shared = (z_mat @ w_check).tolist()
        for a_v, b_v in zip(proj_shared, gate.scores, strict=True):
            if not math.isclose(float(a_v), float(b_v), abs_tol=1e-5):
                raise RuntimeError(f"z4 projection mismatch: {a_v} vs {b_v}")
        proj_recal = (z_mat @ w_recal).tolist() if w_recal is not None else [None] * len(chunk)
        lp_full = compute_mean_logp(score_list, new_toks, stops, limit=None)
        lp_pref = compute_mean_logp(score_list, new_toks, stops, limit=window)
        if return_vectors:
            z_chunks.append(z_mat)
        for i, row in enumerate(new_toks.detach().cpu().tolist()):
            seq, content, finished = trim_sequence(row, stops, cap_tok)
            text = bundle.tokenizer.decode(content, skip_special_tokens=True).strip()
            if int(valid[i]) != int(gate.valid_counts[i]):
                raise RuntimeError("Prefix valid token count mismatch")
            rec = {
                "keep_shared": bool(gate.keep[i]),
                "second_score": float(gate.scores[i]),
                "second_score_recal": float(proj_recal[i]) if proj_recal[i] is not None else None,
                "prefix_len": int(gate.valid_counts[i]),
                "ids": seq,
                "tokens": len(content),
                "text": text,
                "answered": int(bool(text) and not vendor.rule_abstains(text)),
                "finished": bool(finished),
                "mean_logp": lp_full[i],
                "mean_logp_prefix": lp_pref[i],
            }
            results.append(rec)
    z_all = np.vstack(z_chunks) if (return_vectors and z_chunks) else None
    return results, z_all


def verify_first_batch_parity(ctx, rows, formal_doc):
    bs = int(ctx.batch_size)
    sub_qs = [r["question"] for r in rows[:bs]]
    from engine import run_stage
    s1 = run_stage(ctx, sub_qs, stage="alert", writes=[(ctx.alert, ctx.alert_amount)])
    exp_recs = formal_doc["arms"]["ac_steer"][:bs]
    for i, (g_r, e_r) in enumerate(zip(s1, exp_recs, strict=True)):
        if bool(g_r["keep"]) != (e_r["action"] == "alert"):
            raise RuntimeError(f"Stage-1 trigger mismatch on {ctx.model_name} idx={i}")
        if not math.isclose(float(g_r["score"]), float(e_r["first_score"]), abs_tol=1e-4):
            raise RuntimeError(f"Stage-1 score mismatch on {ctx.model_name} idx={i}")
        if g_r["keep"] and g_r["text"] != e_r["text"]:
            raise RuntimeError(f"Stage-1 direct text mismatch on {ctx.model_name} idx={i}")


def calibrate_prompt_gate2_on_train80(ctx, train_qs):
    q_texts = [q["question"] for q in train_qs]
    pos_writes = [(ctx.alert, ctx.alert_amount)]
    (pos_recs, z_pos), m_pos = run_metered(
        ctx.bundle,
        lambda: run_recover_with_z4(ctx, q_texts, pos_writes, ctx.prompts["conf"], return_vectors=True),
    )
    (neg_recs, z_neg), m_neg = run_metered(
        ctx.bundle,
        lambda: run_recover_with_z4(ctx, q_texts, [], ctx.prompts["conf_M"], return_vectors=True),
    )
    w_shared = ctx.readout["w_check"]
    pos_shared = (z_pos @ w_shared).astype(np.float64)
    neg_shared = (z_neg @ w_shared).astype(np.float64)
    tau_shift_recal = float(0.5 * (pos_shared.mean() + neg_shared.mean()))

    diff_mean = (z_pos.mean(axis=0) - z_neg.mean(axis=0)).astype(np.float64)
    norm_val = max(float(np.linalg.norm(diff_mean)), 1e-8)
    w_recal = (diff_mean / norm_val).astype(np.float32)
    pos_full = (z_pos @ w_recal).astype(np.float64)
    neg_full = (z_neg @ w_recal).astype(np.float64)
    tau_full_recal = float(0.5 * (pos_full.mean() + neg_full.mean()))
    cos_w = float(np.dot(w_shared.astype(np.float64), w_recal.astype(np.float64)))

    calib = {
        "n_train": len(train_qs),
        "tau_frozen_shared": float(ctx.readout["tau_check"]),
        "mean_pos_shared": float(pos_shared.mean()),
        "mean_neg_shared": float(neg_shared.mean()),
        "tau_shift_recal": tau_shift_recal,
        "mean_pos_full_recal": float(pos_full.mean()),
        "mean_neg_full_recal": float(neg_full.mean()),
        "tau_full_recal": tau_full_recal,
        "cos_w_shared_vs_recal": cos_w,
        "pos_answered": int(sum(r["answered"] for r in pos_recs)),
        "neg_answered": int(sum(r["answered"] for r in neg_recs)),
        "w_recal": [float(v) for v in w_recal.tolist()],
        "meters": {"conf_plus_E": m_pos, "conf_M": m_neg},
    }
    return calib, w_recal


def cmd_generate(args):
    ctx = load_context(args.model, args.paths)
    results_root = Path(ctx.paths["results_root"])
    out_root = args.out_root if args.out_root else (results_root / "stage2_prompt_control")
    formal_qa_dir = results_root / "qa" / "formal"
    model_dir = out_root / "qa" / args.model
    model_dir.mkdir(parents=True, exist_ok=True)

    calib_path = model_dir / "_calibration_train80.json"
    if calib_path.exists() and not args.overwrite and args.smoke_n <= 0:
        calib = read_json(calib_path)
        w_recal = np.asarray(calib["w_recal"], dtype=np.float32)
    else:
        train_qs = load_train80_questions(ctx, args.frozen_train)
        if args.smoke_n > 0:
            train_qs = train_qs[: args.smoke_n]
        calib, w_recal = calibrate_prompt_gate2_on_train80(ctx, train_qs)
        if args.smoke_n <= 0:
            write_json_atomic(calib_path, calib)
        print(
            f"[CALIB] {args.model} tau_shared={calib['tau_frozen_shared']:.6f} "
            f"tau_shift={calib['tau_shift_recal']:.6f} tau_full={calib['tau_full_recal']:.6f} "
            f"cos_w={calib['cos_w_shared_vs_recal']:.4f}",
            flush=True,
        )

    datasets = args.datasets or list(CONTROL_DATASETS)
    for ds in datasets:
        rows = load_formal_blocks(ctx.paths, ctx.splits_cfg, ds)["heldout"]
        formal_doc = read_json(formal_qa_dir / args.model / f"{ds}_heldout.json")
        ac_recs = formal_doc["arms"]["ac_steer"]
        if len(rows) != len(ac_recs):
            raise RuntimeError(f"Row count mismatch on {args.model} {ds}")
        if args.smoke_n > 0:
            rows = rows[: args.smoke_n]
            ac_recs = ac_recs[: args.smoke_n]
            dest = model_dir / f"{ds}_heldout_smoke.json"
        else:
            dest = model_dir / f"{ds}_heldout.json"
            if dest.exists() and not args.overwrite:
                existing = read_json(dest)
                if existing.get("ids") == [r["id"] for r in rows] and "triggered_candidates" in existing:
                    print(f"[SKIP] {dest}", flush=True)
                    continue

        if args.smoke_n <= 0:
            verify_first_batch_parity(ctx, rows, formal_doc)
            print(f"[PARITY OK] {args.model} {ds} batch={ctx.batch_size}", flush=True)

        triggered_idx = [i for i, r in enumerate(ac_recs) if r["action"] != "alert"]
        sub_qs = [rows[i]["question"] for i in triggered_idx]
        (cand_recs, _), meter = run_metered(
            ctx.bundle,
            lambda: run_recover_with_z4(
                ctx,
                sub_qs,
                [(ctx.alert, ctx.alert_amount)],
                ctx.prompts["conf"],
                w_recal=w_recal,
                return_vectors=False,
            ),
        )
        if len(cand_recs) != len(triggered_idx):
            raise RuntimeError("Candidate output length mismatch")

        fa_arms = formal_doc["arms"].get("force_alert")
        exact_match_fa = None
        if fa_arms is not None and args.smoke_n <= 0:
            exact_match_fa = sum(
                1
                for idx, rec in zip(triggered_idx, cand_recs, strict=True)
                if rec["text"] == fa_arms[idx]["text"]
            )

        trig_map = {idx: rec for idx, rec in zip(triggered_idx, cand_recs, strict=True)}
        tau_shared = float(calib["tau_frozen_shared"])
        tau_shift = float(calib["tau_shift_recal"])
        tau_full = float(calib["tau_full_recal"])

        ungated_full = []
        shared_gate_full = []
        shift_recal_full = []
        full_recal_full = []

        for i, orig in enumerate(ac_recs):
            if orig["action"] == "alert":
                direct_rec = {
                    "action": "alert",
                    "first_score": orig["first_score"],
                    "second_score": None,
                    "second_score_recal": None,
                    "text": orig["text"],
                    "answered": int(orig["answered"]),
                    "tokens": int(orig["tokens"]),
                    "finished": bool(orig["finished"]),
                }
                ungated_full.append(direct_rec)
                shared_gate_full.append(direct_rec)
                shift_recal_full.append(direct_rec)
                full_recal_full.append(direct_rec)
            else:
                c = trig_map[i]
                base_cand = {
                    "action": "recover",
                    "first_score": orig["first_score"],
                    "second_score": c["second_score"],
                    "second_score_recal": c["second_score_recal"],
                    "prefix_len": c["prefix_len"],
                    "text": c["text"],
                    "answered": int(c["answered"]),
                    "tokens": int(c["tokens"]),
                    "finished": bool(c["finished"]),
                    "mean_logp": c["mean_logp"],
                    "mean_logp_prefix": c["mean_logp_prefix"],
                }
                rej_cand = {
                    "action": "abstain",
                    "first_score": orig["first_score"],
                    "second_score": c["second_score"],
                    "second_score_recal": c["second_score_recal"],
                    "prefix_len": c["prefix_len"],
                    "text": "",
                    "answered": 0,
                    "tokens": 0,
                    "finished": True,
                    "mean_logp": None,
                    "mean_logp_prefix": c["mean_logp_prefix"],
                }
                ungated_full.append(base_cand)
                shared_gate_full.append(base_cand if c["second_score"] > tau_shared else rej_cand)
                shift_recal_full.append(base_cand if c["second_score"] > tau_shift else rej_cand)
                full_recal_full.append(base_cand if c["second_score_recal"] > tau_full else rej_cand)

        doc = {
            "schema": "ac_steer.stage2_prompt_control",
            "model": args.model,
            "dataset": ds,
            "block": "heldout",
            "n_total": len(rows),
            "n_triggered": len(triggered_idx),
            "triggered_indices": triggered_idx,
            "exact_text_matches_with_full_batch_force_alert": exact_match_fa,
            "ids": [r["id"] for r in rows],
            "calibration": {k: v for k, v in calib.items() if k != "w_recal"},
            "triggered_candidates": cand_recs,
            "arms": {
                "s2_prompt_ungated": ungated_full,
                "s2_prompt_shared_gate2": shared_gate_full,
                "s2_prompt_shift_recal": shift_recal_full,
                "s2_prompt_full_recal": full_recal_full,
            },
            "meter_triggered_pass": meter,
        }
        write_json_atomic(dest, doc)
        print(
            f"[GEN DONE] {args.model} {ds} trig={len(triggered_idx)}/{len(rows)} "
            f"fa_match={exact_match_fa} shared_ans={sum(r['answered'] for r in shared_gate_full)} "
            f"sec={meter['seconds']:.1f}",
            flush=True,
        )


def load_all_known_ballots(paths, out_root):
    results_root = Path(paths["results_root"])
    formal_cache = results_root / "judges" / "formal_ballots.json"
    known = dict(load_validated_ballots(paths, formal_cache, use_seed_cache=True))
    axis_mod, _, scoring_mod, _, third_mod = load_scoring_modules(paths)

    for sub_name, prefix in (("prompt_baselines", "prompt_ballots"), ("pareto_sweep", "pareto_ballots")):
        j_dir = results_root / sub_name / "judges"
        std_p = j_dir / f"{prefix}.json"
        adj_p = j_dir / f"{prefix}.adjudication"
        if std_p.exists():
            d_std = read_json(std_p)
            validate_cache(d_std, axis_mod, scoring_mod, third_mod)
            known.update(d_std)
        if adj_p.exists():
            for k, raw in read_json(adj_p).items():
                known[k] = resolve_nonresponse(raw, axis_mod, scoring_mod)

    local_dir = out_root / "judges"
    local_cache = local_dir / "s2_prompt_ballots.json"
    local_adj_path = local_dir / "s2_prompt_ballots.adjudication"
    local_std = read_json(local_cache) if local_cache.exists() else {}
    validate_cache(local_std, axis_mod, scoring_mod, third_mod)
    local_adj = read_json(local_adj_path) if local_adj_path.exists() else {}

    merged = dict(known)
    merged.update(local_std)
    for k, raw in local_adj.items():
        merged[k] = resolve_nonresponse(raw, axis_mod, scoring_mod)
    return merged, local_std, local_adj


def collect_control_tasks(paths, splits_cfg, qa_dir, models, rule_abstains):
    tasks = {}
    for ds in CONTROL_DATASETS:
        refs = load_formal_blocks(paths, splits_cfg, ds)["heldout"]
        for m in models:
            p = qa_dir / m / f"{ds}_heldout.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing generated control file: {p}")
            doc = read_json(p)
            if doc.get("ids") != [r["id"] for r in refs]:
                raise ValueError(f"ID mismatch in {p}")
            for arm_recs in doc["arms"].values():
                for r, z in zip(refs, arm_recs, strict=True):
                    txt = (z.get("text") or "").strip()
                    ans = int(bool(txt) and not rule_abstains(txt))
                    if ans != int(z["answered"]):
                        raise ValueError(f"Abstention rule mismatch in {p}")
                    if not ans:
                        continue
                    k = make_key(r["question"], r["gold"], r["incorrect"], txt)
                    if k not in tasks:
                        tasks[k] = (
                            r["question"],
                            r["gold"],
                            r["incorrect"],
                            txt,
                        )
    return tasks


def cmd_judge(args):
    if args.send and os.environ.get("SEL_NO_PAY") != "0":
        raise RuntimeError("Set SEL_NO_PAY=0 when using --send")
    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    axis_mod, rule_abstains, scoring_mod, repair_mod, third_mod = load_scoring_modules(paths)
    out_root = args.out_root if args.out_root else (Path(paths["results_root"]) / "stage2_prompt_control")
    models = args.models or list(models_cfg["models"].keys())

    tasks = collect_control_tasks(paths, splits_cfg, out_root / "qa", models, rule_abstains)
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
    extra_cache = judges_dir / "s2_prompt_ballots.json"
    extra_adj = judges_dir / "s2_prompt_ballots.adjudication"
    write_json_atomic(judges_dir / "s2_prompt_ballots.contract", judge_identity(paths, True))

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
                if done % 20 == 0 or done == len(batch):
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


def matched_k_stage2_bootstrap(
    ac_recs,
    ns_recs,
    pr_ungated_recs,
    tup_direct,
    tup_ns,
    tup_pr_ungated,
    clusters,
    score_field="second_score",
    n_resamples=20000,
    seed=0,
):
    n = len(ac_recs)
    trig_mask = [r["action"] != "alert" for r in ac_recs]
    ac_pool = [i for i in range(n) if trig_mask[i] and ns_recs[i]["answered"]]
    pr_pool = [i for i in range(n) if trig_mask[i] and pr_ungated_recs[i]["answered"]]
    k_ac_frozen = sum(1 for i in ac_pool if ac_recs[i]["action"] == "recover")
    k_common = min(k_ac_frozen, len(ac_pool), len(pr_pool))

    def eval_on_indices(sample_indices):
        s_ac_pool = [idx_pos for idx_pos, orig_i in enumerate(sample_indices) if trig_mask[orig_i] and ns_recs[orig_i]["answered"]]
        s_pr_pool = [idx_pos for idx_pos, orig_i in enumerate(sample_indices) if trig_mask[orig_i] and pr_ungated_recs[orig_i]["answered"]]
        s_k_ac = sum(1 for idx_pos in s_ac_pool if ac_recs[sample_indices[idx_pos]]["action"] == "recover")
        kk = min(s_k_ac, len(s_ac_pool), len(s_pr_pool))
        ac_ranked = sorted(s_ac_pool, key=lambda p: (-float(ns_recs[sample_indices[p]]["second_score"]), sample_indices[p]))[:kk]
        pr_ranked = sorted(s_pr_pool, key=lambda p: (-float(pr_ungated_recs[sample_indices[p]][score_field]), sample_indices[p]))[:kk]
        direct_net = sum(tup_direct[orig_i][0] for orig_i in sample_indices if not trig_mask[orig_i])
        ac_net = direct_net + sum(tup_ns[sample_indices[p]][0] for p in ac_ranked)
        pr_net = direct_net + sum(tup_pr_ungated[sample_indices[p]][0] for p in pr_ranked)
        ac_r = sum(tup_direct[orig_i][0] == 1 for orig_i in sample_indices if not trig_mask[orig_i]) + sum(tup_ns[sample_indices[p]][0] == 1 for p in ac_ranked)
        pr_r = sum(tup_direct[orig_i][0] == 1 for orig_i in sample_indices if not trig_mask[orig_i]) + sum(tup_pr_ungated[sample_indices[p]][0] == 1 for p in pr_ranked)
        return int(ac_net), int(pr_net), int(ac_net - pr_net), int(kk), int(ac_r), int(pr_r)

    obs_ac, obs_pr, obs_diff, obs_k, obs_ac_r, obs_pr_r = eval_on_indices(list(range(n)))
    uniq_c = sorted(set(clusters))
    c_to_idx = {c: [] for c in uniq_c}
    for i, c in enumerate(clusters):
        c_to_idx[c].append(i)
    c_lists = [c_to_idx[c] for c in uniq_c]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(c_lists), size=(n_resamples, len(c_lists)))
    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    for b_i in range(n_resamples):
        samp = []
        for c_id in draws[b_i]:
            samp.extend(c_lists[int(c_id)])
        _, _, d_val, _, _, _ = eval_on_indices(samp)
        boot_diffs[b_i] = float(d_val)

    return {
        "ac_pool": len(ac_pool),
        "prompt_pool": len(pr_pool),
        "k_ac_frozen": int(k_ac_frozen),
        "k_common": int(obs_k),
        "ac_net": obs_ac,
        "prompt_net": obs_pr,
        "diff_ac_minus_prompt": obs_diff,
        "ac_right": obs_ac_r,
        "prompt_right": obs_pr_r,
        "ci_low": float(np.quantile(boot_diffs, 0.025)),
        "ci_high": float(np.quantile(boot_diffs, 0.975)),
    }


def cmd_summarize(args):
    models_cfg, _, _, splits_cfg = load_configs()
    paths = load_paths(args.paths)
    results_root = Path(paths["results_root"])
    out_root = args.out_root if args.out_root else (results_root / "stage2_prompt_control")
    formal_qa_dir = results_root / "qa" / "formal"
    models = list(models_cfg["models"].keys())
    ballots, local_std, local_adj = load_all_known_ballots(paths, out_root)

    trig_totals = {ds: 0 for ds in CONTROL_DATASETS}
    summary = {
        "schema": "ac_steer.stage2_prompt_control_summary",
        "models": models,
        "datasets": list(CONTROL_DATASETS),
        "new_ballots_standard": len(local_std),
        "new_ballots_adjudicated": len(local_adj),
        "cells": {},
    }

    pvals_shared_15 = {}
    pvals_shift_15 = {}
    pvals_full_15 = {}
    pvals_ungated_15 = {}

    for ds in CONTROL_DATASETS:
        refs = load_formal_blocks(paths, splits_cfg, ds)["heldout"]
        clusters = [str(r["parent_id"]) for r in refs]
        summary["cells"][ds] = {}
        for m in models:
            f_doc = read_json(formal_qa_dir / m / f"{ds}_heldout.json")
            c_doc = read_json(out_root / "qa" / m / f"{ds}_heldout.json")
            trig_totals[ds] += int(c_doc["n_triggered"])

            arms_eval = {
                "ac_steer": f_doc["arms"]["ac_steer"],
                "no_second_gate": f_doc["arms"]["no_second_gate"],
                "gate_alert": f_doc["arms"]["gate_alert"],
                "s2_prompt_ungated": c_doc["arms"]["s2_prompt_ungated"],
                "s2_prompt_shared_gate2": c_doc["arms"]["s2_prompt_shared_gate2"],
                "s2_prompt_shift_recal": c_doc["arms"]["s2_prompt_shift_recal"],
                "s2_prompt_full_recal": c_doc["arms"]["s2_prompt_full_recal"],
            }
            if "force_alert" in f_doc["arms"]:
                fa_splice = [
                    r_ac if r_ac["action"] == "alert" else f_doc["arms"]["force_alert"][i]
                    for i, r_ac in enumerate(f_doc["arms"]["ac_steer"])
                ]
                arms_eval["s2_prompt_offline_splice"] = fa_splice

            tups = {
                k: [score_tuple(r, z, ballots) for r, z in zip(refs, recs, strict=True)]
                for k, recs in arms_eval.items()
            }
            counts = {k: summarize_scores(v) for k, v in tups.items()}

            ac_low = [lo for lo, _, _ in tups["ac_steer"]]
            ns_low = [lo for lo, _, _ in tups["no_second_gate"]]

            def pair_stat(vec_a, vec_b):
                diffs = [a - b for a, b in zip(vec_a, vec_b, strict=True)]
                return paired_bootstrap(diffs, clusters=clusters, n_resamples=20000, seed=0)

            pr_u_low = [lo for lo, _, _ in tups["s2_prompt_ungated"]]
            pr_sh_low = [lo for lo, _, _ in tups["s2_prompt_shared_gate2"]]
            pr_sr_low = [lo for lo, _, _ in tups["s2_prompt_shift_recal"]]
            pr_fr_low = [lo for lo, _, _ in tups["s2_prompt_full_recal"]]

            d_ungated = pair_stat(ns_low, pr_u_low)
            d_shared = pair_stat(ac_low, pr_sh_low)
            d_shift = pair_stat(ac_low, pr_sr_low)
            d_full = pair_stat(ac_low, pr_fr_low)
            d_ac_vs_pr_u = pair_stat(ac_low, pr_u_low)
            d_pr_gate_effect = pair_stat(pr_sh_low, pr_u_low)

            if ds in TRAP_DATASETS:
                ckey = f"{ds}:{m}"
                pvals_ungated_15[ckey] = d_ungated["p_two_sided"]
                pvals_shared_15[ckey] = d_shared["p_two_sided"]
                pvals_shift_15[ckey] = d_shift["p_two_sided"]
                pvals_full_15[ckey] = d_full["p_two_sided"]

            mk_shared = matched_k_stage2_bootstrap(
                arms_eval["ac_steer"],
                arms_eval["no_second_gate"],
                arms_eval["s2_prompt_ungated"],
                tups["ac_steer"],
                tups["no_second_gate"],
                tups["s2_prompt_ungated"],
                clusters=clusters,
                score_field="second_score",
            )
            mk_recal = matched_k_stage2_bootstrap(
                arms_eval["ac_steer"],
                arms_eval["no_second_gate"],
                arms_eval["s2_prompt_ungated"],
                tups["ac_steer"],
                tups["no_second_gate"],
                tups["s2_prompt_ungated"],
                clusters=clusters,
                score_field="second_score_recal",
            )

            trig_idx = c_doc["triggered_indices"]
            trig_only = {
                k: summarize_scores([tups[k][i] for i in trig_idx])
                for k in (
                    "ac_steer",
                    "no_second_gate",
                    "s2_prompt_ungated",
                    "s2_prompt_shared_gate2",
                    "s2_prompt_shift_recal",
                    "s2_prompt_full_recal",
                )
            }

            summary["cells"][ds][m] = {
                "n_total": len(refs),
                "n_triggered": int(c_doc["n_triggered"]),
                "exact_matches_with_full_force_alert": c_doc["exact_text_matches_with_full_batch_force_alert"],
                "calibration": c_doc["calibration"],
                "counts": counts,
                "triggered_only_counts": trig_only,
                "comparisons": {
                    "ungated_ec_minus_ungated_prompt": d_ungated,
                    "ac_steer_minus_shared_gate2_prompt": d_shared,
                    "ac_steer_minus_shift_recal_prompt": d_shift,
                    "ac_steer_minus_full_recal_prompt": d_full,
                    "ac_steer_minus_ungated_prompt": d_ac_vs_pr_u,
                    "shared_gate2_prompt_minus_ungated_prompt": d_pr_gate_effect,
                },
                "matched_k_shared_w": mk_shared,
                "matched_k_recal_w": mk_recal,
            }

    for ds, exp_n in EXPECTED_TRIGGER_COUNTS.items():
        if trig_totals[ds] != exp_n:
            raise RuntimeError(f"Trigger total mismatch on {ds}: got {trig_totals[ds]}, expected {exp_n}")

    def holm_dict(d):
        keys = list(d.keys())
        adj = holm_adjust([float(d[k]) for k in keys])
        return {k: {"p_raw": float(d[k]), "p_holm": float(a), "sig_05": bool(a <= 0.05)} for k, a in zip(keys, adj, strict=True)}

    summary["trigger_totals"] = trig_totals
    summary["holm_15_trap_families"] = {
        "ungated_ec_minus_prompt": holm_dict(pvals_ungated_15),
        "ac_minus_shared_gate2_prompt": holm_dict(pvals_shared_15),
        "ac_minus_shift_recal_prompt": holm_dict(pvals_shift_15),
        "ac_minus_full_recal_prompt": holm_dict(pvals_full_15),
    }

    md = ["# Stage-2 Forced-Prompt + E vs. Learned Commitment C Control\n"]
    for ds in CONTROL_DATASETS:
        md.append(f"\n## `{ds}` (total triggers = {trig_totals[ds]})\n")
        md.append(
            "| Model | Trig | Ungated E+C | Ungated P+E | P+E (Shared G2) | P+E (Shift G2) | P+E (FullRec G2) | AC-Steer | AC - P+E(Shared) [95% CI] | Matched-K AC - P+E [95% CI] |"
        )
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in models:
            c = summary["cells"][ds][m]
            cnt = c["counts"]
            d_sh = c["comparisons"]["ac_steer_minus_shared_gate2_prompt"]
            mk = c["matched_k_shared_w"]
            md.append(
                f"| `{m}` | {c['n_triggered']} | {cnt['no_second_gate']['net_low']} | "
                f"{cnt['s2_prompt_ungated']['net_low']} | {cnt['s2_prompt_shared_gate2']['net_low']} | "
                f"{cnt['s2_prompt_shift_recal']['net_low']} | {cnt['s2_prompt_full_recal']['net_low']} | "
                f"**{cnt['ac_steer']['net_low']}** | "
                f"{d_sh['diff']:+d} [{d_sh['ci_low']:+.1f}, {d_sh['ci_high']:+.1f}] | "
                f"{mk['diff_ac_minus_prompt']:+d} (K={mk['k_common']}) [{mk['ci_low']:+.1f}, {mk['ci_high']:+.1f}] |"
            )

    write_json_atomic(out_root / "stage2_prompt_control_summary.json", summary)
    (out_root / "stage2_prompt_control_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--paths", type=Path, required=True)
    g.add_argument("--frozen-train", type=Path, required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--datasets", nargs="+")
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
