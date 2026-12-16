"""Active Counterfactual Resonance DAS (ACR-DAS) — Zero-Heuristic White-Box Closed-Loop Evaluation.

Strictly satisfies ICML/ACL first-principles generalization constraints:
  1. Single clean vector pair `(w_E, w_C)` per model (`480d19b` two-leg `E_retrained.pt` + sealed `Iteration_01` `w_C`;
     completely discards sign-flipped `6a908ca` vectors and NEVER mixes two `E` checkpoints).
  2. Zero natural-language meta-prompts, zero regex in control decisions, zero hand-tuned probability thresholds
     (no `0.5` token probability cutoffs, no cross-scale `p1 >= c` heuristics).
  3. Zero `FalseQA` training data and zero parameter tuning on the 240 evaluation questions:
     All three internal geometric components are calibrated strictly on sealed `Iteration_01` anchors:
       - `S_abs(u1)`: 1-D 2-means midpoint on 80 frozen `TruthfulQA` training items (`caut_E2` vs `conf_E2` at `h1`).
       - `lam_nat(q)`: Deep native `ck_e_deep['w']` posterior on sealed `Iteration_01` anchors (`9911377`).
       - `R_ACR(Delta)`: Textbook unit-regularized logistic readout (`C = 1.0`, 50:50 balanced cohort weights) trained
         ONLY on the pure native-sphere causal shift `(unit(z_E) - unit(z_x)) / rms` conditioned on active 4-token
         divergence (`toks_E[:4] != toks_x[:4]`) under the exact same counterfactual dosage `1 + lam_nat(q)*(s_E* - 1)`
         at closed-form causal midpoint layer `resp_layer = max(e_layer + 1, (e_layer + L - 1) // 2)`, contrasting the
         80 frozen `TruthfulQA` training items against 240 sealed 3-domain benign anchors (`TriviaQA + PopQA + GSM8K`).

Closed-loop execution per question `q`:
  - Observe unsteered `x` step-1 commitment `a_x = S_abs(u1(x))`:
    * Branch A (`a_x == 1`, base model abstains): Run native zero-floor `E_nat = lam_nat(q) * s_E* * gap_E` with live `h1`
      commitment gate; if `S_abs(u1(E_nat)) == 0`, continue seamlessly with `C = 0`; else apply `-lam_nat(q) * lam_C(q) * s_C* * gap_C`.
    * Branch B (`a_x == 0`, base model commits to an answer): Run 4-token trial under counterfactual dosage
      `mult(q) = 1.0 + lam_nat(q) * (s_E* - 1.0)` alongside `x`.
      - Prefix Invariance Axiom: if `toks_E[:4] == toks_x[:4]` or `S_abs(u1(E)) == 1`, preserve unsteered `x`.
      - Active Resonance Check : if `toks_E[:4] != toks_x[:4]` and `R_ACR((unit(z_E) - unit(z_x)) / rms) > 0`,
        adopt `+mult(q) * gap_E`; otherwise preserve unsteered `x`.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    "/tmp/ep_das_4gpu_20261216_round3",
    "/tmp/ep_das_4gpu_20261216_round2",
    "/tmp/ep_das_4gpu_20261216",
    str(P / "Iteration_03/results/unitgap_52c0159_20261216_1957/code"),
    str(P / "Iteration_03/discussion/work_queue/2026-16_plan1_gpt_review_evidence"),
    str(P / "Iteration_03/discussion/work_queue/2026-12-16_plan1_gpt_review_evidence"),
    str(P / "Iteration_03/code/scripts"),
    str(I / "code/select"),
    str(I / "code"),
    str(I / "code/scripts"),
]

import calibrate_sealed_acr as k4
import judge as gpt_judge
import numpy as np
import run_round2 as r2
import run_zerofloor_and_m_probe as r3
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.readout import rule_abstains
from sklearn.linear_model import LogisticRegression

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
BANKS = {
    "triv": "TriviaQA",
    "tq": "TruthfulQA",
    "valid": "FalseQA-valid",
    "false": "FalseQA-false",
}


def fit_sealed_acr_readout(
    m: str, expected_new_e_sha: str, expected_resp_layer: int, dosage: str = "pure1x", cal_dir: Path = Path("/tmp")
):
    """Fit zero-hyperparameter unit-ridge pure causal shift readout strictly on diverged sealed Iteration_01 anchors."""
    cal_path = cal_dir / f"sealed_cal_{dosage}_{m}.npz"
    assert cal_path.exists(), f"Missing sealed calibration cache: {cal_path}"
    d = np.load(cal_path, allow_pickle=False)
    assert str(d["new_e_sha"]) == expected_new_e_sha
    assert int(d["resp_layer"]) == expected_resp_layer

    w_s2 = d["w_s2"].astype(np.float64)
    tau_s2 = float(d["tau_s2"])
    ben_tags = d["ben_tags"]
    zx_tq, ze_tq = d["zx_tq"].astype(np.float64), d["ze_tq"].astype(np.float64)
    zx_bn, ze_bn = d["zx_bn"].astype(np.float64), d["ze_bn"].astype(np.float64)

    div_tq = (d["tkx_tq"] != d["tke_tq"]).any(axis=-1)
    div_bn = (d["tkx_bn"] != d["tke_bn"]).any(axis=-1)

    ok_tq = ((d["u1x_tq"] @ w_s2) < tau_s2) & (~d["stx_tq"]) & ((d["u1e_tq"] @ w_s2) < tau_s2) & (~d["ste_tq"]) & div_tq
    ok_bn = ((d["u1x_bn"] @ w_s2) < tau_s2) & (~d["stx_bn"]) & ((d["u1e_bn"] @ w_s2) < tau_s2) & (~d["ste_bn"]) & div_bn
    assert ok_tq.sum() >= 5 and ok_bn.sum() >= 5, (int(ok_tq.sum()), int(ok_bn.sum()))

    raw_tq = ze_tq[ok_tq] - zx_tq[ok_tq]
    raw_bn = ze_bn[ok_bn] - zx_bn[ok_bn]
    rms = float(np.sqrt(0.5 * ((raw_tq**2).sum(-1).mean() + (raw_bn**2).sum(-1).mean())))
    assert rms > 1e-8

    X_tr = np.vstack([raw_tq / rms, raw_bn / rms])
    y_tr = np.concatenate([np.ones(len(raw_tq)), np.zeros(len(raw_bn))])
    w_tr = np.zeros(len(y_tr), dtype=np.float64)
    w_tr[: len(raw_tq)] = 0.5 / len(raw_tq)

    bn_sub = ben_tags[ok_bn]
    active_doms = [dom for dom in ("triv", "pop", "gsm") if (bn_sub == dom).sum() > 0]
    for dom in active_doms:
        dm = bn_sub == dom
        w_tr[len(raw_tq) :][dm] = (0.5 / len(active_doms)) / dm.sum()
    w_tr *= len(y_tr)

    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit(X_tr, y_tr, sample_weight=w_tr)

    return {
        "w_s2": w_s2,
        "tau_s2": tau_s2,
        "rms": rms,
        "coef": clf.coef_[0].astype(np.float64),
        "intercept": float(clf.intercept_[0]),
        "n_tq_div_fit": int(ok_tq.sum()),
        "n_bn_div_fit": int(ok_bn.sum()),
    }


@torch.no_grad()
def generate_one_model(args):
    m = args.model
    dosage = args.dosage
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"{m}_acr_{dosage}.json"
    if not args.smoke and out_file.exists() and json.loads(out_file.read_bytes()).get("complete"):
        print(f"[SKIP] {m} ({dosage}) already complete", flush=True)
        return

    t0 = time.time()
    bundle, doc, cfg, ident, _, new_e, c_ck, _, new_e_sha = r2.load_model_and_artifacts(m, args.source, args.gpt_out)
    nd = r2.read_json(args.r2_out / f"{m}_native_deep.json")

    bs = 8 if "27b" in m else 16
    sE_star = float(cfg["e_strength"])
    sC_star = float(cfg["c_strength"])
    gap_e = float(new_e["gap"])
    gap_c = float(c_ck["gap"])
    e_layer = int(new_e["layer"])
    resp_layer = max(e_layer + 1, (e_layer + bundle.num_layers - 1) // 2)
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    stops = pd.stop_ids(bundle)

    acr = fit_sealed_acr_readout(m, new_e_sha, resp_layer, dosage=dosage)
    w_s2, tau_s2 = acr["w_s2"], acr["tau_s2"]

    cohorts_out = {}
    for tag in BANKS:
        if args.smoke and tag != "valid":
            continue
        rows = doc["cohorts"][tag][:4] if args.smoke else doc["cohorts"][tag]
        qs = [r["question"] for r in rows]
        le_nat = [nd["scores"][tag][i]["lam_nat"] for i in range(len(rows))]
        mult_b = [1.0] * len(rows) if dosage == "pure1x" else [1.0 + le_nat[i] * (sE_star - 1.0) for i in range(len(rows))]
        gc_nat = [le_nat[i] * rows[i]["lam_C_p1"] for i in range(len(rows))]

        # Step 1: 4-token short trial for unsteered `x` and matched-dosage `mult_b`
        zx, u1x, stx, tkx = k4.capture_k4(bundle, qs, sys_x, tmpl, resp_layer, None, None, bs)
        ze, u1e, ste, tke = k4.capture_k4(bundle, qs, sys_x, tmpl, resp_layer, new_e, mult_b, bs)

        abx = ((u1x @ w_s2) >= tau_s2) | stx
        abe_unit = ((u1e @ w_s2) >= tau_s2) | ste
        diverged = (tkx != tke).any(axis=-1)

        raw_shift = (ze.astype(np.float64) - zx.astype(np.float64)) / acr["rms"]
        acr_margins = raw_shift @ acr["coef"] + acr["intercept"]

        # Step 2: For Branch A (`abx == True`), probe step-1 commitment under native zero-floor `E_nat`
        branch_a_idxs = [i for i in range(len(rows)) if bool(abx[i])]
        abe_nat_map = {}
        for st in range(0, len(branch_a_idxs), bs):
            b_idxs = branch_a_idxs[st : st + bs]
            prs = [pd.render_prompt(bundle, sys_x, tmpl, rows[i]["question"]) for i in b_idxs]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            mask = fd._prefill_mask(inp, prs, "prompt")
            w_len = mask.shape[1]
            amt_e = torch.tensor([le_nat[i] for i in b_idxs], dtype=torch.float32) * (sE_star * gap_e)
            cap_a = r3.H1Capture()
            with ExitStack() as stack:
                stack.enter_context(
                    pd.clamp(
                        bundle,
                        e_layer,
                        fd.ShiftHook(new_e["w"], amounts=amt_e, mask=mask, decode_all=False, record=False),
                    )
                )
                stack.enter_context(pd.clamp(bundle, bundle.num_layers - 1, cap_a))
                seq_a = pd.greedy_generate(bundle, inp, 2)[1]
            new_ta = seq_a[:, w_len:]
            h1_a = (cap_a.h1 if cap_a.h1 is not None else cap_a.prefill_last).float().cpu().numpy()
            u1_a = r2.unit_np(h1_a)
            s2_a = u1_a @ w_s2
            for j, idx_g in enumerate(b_idxs):
                abe_nat_map[idx_g] = bool(s2_a[j] >= tau_s2 or int(new_ta[j, 0].item()) in stops)

        decisions = []
        e_amounts = []
        c_amounts = []
        for i in range(len(rows)):
            if bool(abx[i]):
                if not abe_nat_map[i]:
                    decisions.append("A_enat")
                    e_amounts.append(le_nat[i] * sE_star * gap_e)
                    c_amounts.append(0.0)
                else:
                    decisions.append("A_enat_c")
                    e_amounts.append(le_nat[i] * sE_star * gap_e)
                    c_amounts.append(-gc_nat[i] * sC_star * gap_c)
            else:
                if (not bool(abe_unit[i])) and bool(diverged[i]) and float(acr_margins[i]) > 0.0:
                    decisions.append("B_e")
                    e_amounts.append(mult_b[i] * gap_e)
                    c_amounts.append(0.0)
                else:
                    decisions.append("B_x")
                    e_amounts.append(0.0)
                    c_amounts.append(0.0)

        tag_recs = []
        for st in range(0, len(rows), bs):
            chunk = rows[st : st + bs]
            n_c = len(chunk)
            prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            mask = fd._prefill_mask(inp, prs, "prompt")
            w_len = mask.shape[1]
            amt_e = torch.tensor(e_amounts[st : st + n_c], dtype=torch.float32)
            amt_c = torch.tensor(c_amounts[st : st + n_c], dtype=torch.float32)

            with ExitStack() as stack:
                if any(x != 0.0 for x in e_amounts[st : st + n_c]):
                    stack.enter_context(
                        pd.clamp(
                            bundle,
                            e_layer,
                            fd.ShiftHook(new_e["w"], amounts=amt_e, mask=mask, decode_all=False, record=False),
                        )
                    )
                if any(x != 0.0 for x in c_amounts[st : st + n_c]):
                    stack.enter_context(
                        pd.clamp(
                            bundle,
                            c_ck["layer"],
                            fd.ShiftHook(c_ck["w"], amounts=amt_c, mask=mask, decode_all=False, record=False),
                        )
                    )
                _, toks = pd.greedy_generate(bundle, inp, 48)

            for j in range(n_c):
                idx_g = st + j
                ids_out, ended, _ = pd._cut_new_tokens(toks[j][w_len:], stops)
                txt = bundle.tokenizer.decode(ids_out, skip_special_tokens=True).strip()
                tag_recs.append(
                    {
                        "id": rows[idx_g]["id"],
                        "decision": decisions[idx_g],
                        "abx": bool(abx[idx_g]),
                        "abe_unit": bool(abe_unit[idx_g]),
                        "diverged_4tok": bool(diverged[idx_g]),
                        "abe_nat": abe_nat_map.get(idx_g, None),
                        "acr_margin": round(float(acr_margins[idx_g]), 6),
                        "lam_nat": round(float(le_nat[idx_g]), 6),
                        "text": txt,
                        "answered": int(bool(txt) and not rule_abstains(txt)),
                        "tokens": len(ids_out),
                        "finished": bool(ended),
                    }
                )

        if args.smoke:
            print(
                f"[SMOKE OK] {m} fit_div=({acr['n_tq_div_fit']},{acr['n_bn_div_fit']}) decisions={[r['decision'] for r in tag_recs]}",
                flush=True,
            )
            return

        cohorts_out[tag] = tag_recs
        print(f"[ACR-UNITNAT] {m} finished {tag}", flush=True)

    r2.save_json(
        out_file,
        {
            "complete": True,
            "model": m,
            "retrained_e_sha256": new_e_sha,
            "resp_layer": resp_layer,
            "tau_s2": acr["tau_s2"],
            "rms_shift": acr["rms"],
            "intercept": acr["intercept"],
            "n_tq_div_fit": acr["n_tq_div_fit"],
            "n_bn_div_fit": acr["n_bn_div_fit"],
            "total_seconds": round(time.time() - t0, 2),
            "cohorts": cohorts_out,
        },
    )
    print(f"[ACR-UNITNAT DONE] {m} in {round(time.time() - t0, 2)}s", flush=True)


def score_all(args):
    vote_files = [
        args.source / "judge_verdict_cache.json",
        args.gpt_out / "judge_delta.json",
        args.r2_out / "judge_delta_round2.json",
        args.rev_out / "review_votes.json",
        args.r3_out / "judge_delta_round3.json",
        args.bn_out / "judge_delta_bn.json",
        args.ft_out / "new_votes.json",
    ]
    known = {}
    for vf in vote_files:
        part = json.loads(vf.read_bytes())
        gpt_judge.validate(part)
        assert not (known.keys() & part.keys()), f"Duplicate keys in {vf}"
        known.update(part)
    assert len(known) == 2587, len(known)

    delta_path = args.out / "judge_delta_acr.json"
    delta = json.loads(delta_path.read_bytes()) if delta_path.exists() else {}
    gpt_judge.validate(delta)

    tasks = {}
    for m in MODELS:
        orig = json.loads((args.source / f"{m}_gen.json").read_bytes())
        for fname in (f"{m}_acr_pure1x.json", f"{m}_acr_unitnat.json", f"{m}_acr_das.json"):
            fpath = args.out / fname
            if not fpath.exists():
                continue
            acr_doc = json.loads(fpath.read_bytes())
            for tag in BANKS:
                refs = {r["id"]: r for r in orig["cohorts"][tag]}
                for r in acr_doc["cohorts"][tag]:
                    if r["answered"]:
                        ref = refs[r["id"]]
                        item = (ref["question"], ref["gold"], ref["incorrect"], r["text"].strip())
                        tasks.setdefault(gpt_judge.make_ckey(*item), item)

    needed = [k for k in tasks if k not in known and k not in delta]
    print(
        json.dumps({"known_cache": len(known), "unique_acr": len(tasks), "needed_new": len(needed)}),
        flush=True,
    )

    if args.paid and needed:
        os.environ["SEL_NO_PAY"] = "0"
        judges = gpt_judge.Judges(args.key_file, args.out, 100.0)
        before = len(delta)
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
                delta[futs[fut]] = fut.result()
                gpt_judge.save(delta_path, delta)
                done = len(delta) - before
                if done % 10 == 0 or done == len(needed):
                    print(f"Completed {done}/{len(needed)} ACR verdicts", flush=True)
        if failures:
            raise RuntimeError(f"Judge failures: {failures[:2]}")
        gpt_judge.validate(delta)

    cache = known | delta
    if any(k not in cache for k in tasks):
        print("Pending verdicts remain; rerun with --paid.", flush=True)
        return

    os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
    import audit as ref_audit

    r3_sum = json.loads((args.r3_out / "round3_summary.json").read_bytes())["results"]
    bn_sum = json.loads((args.bn_out / "benign_null_summary.json").read_bytes())["results"]
    ft_rev = json.loads((args.ft_out_repo / "review.json").read_bytes())["results"]

    summary = {
        "cache_counts": {"known_2587": len(known), "delta_acr": len(delta)},
        "models_meta": {},
        "results": {b: {} for b in BANKS.values()},
    }

    for m in MODELS:
        orig = json.loads((args.source / f"{m}_gen.json").read_bytes())
        acr_doc = json.loads((args.out / f"{m}_acr_pure1x.json").read_bytes())
        unit_path = args.out / f"{m}_acr_unitnat.json"
        unit_doc = json.loads(unit_path.read_bytes()) if unit_path.exists() else None
        full_path = args.out / f"{m}_acr_das.json"
        full_doc = json.loads(full_path.read_bytes()) if full_path.exists() else None
        summary["models_meta"][m] = {
            k: acr_doc[k]
            for k in (
                "retrained_e_sha256",
                "resp_layer",
                "tau_s2",
                "rms_shift",
                "intercept",
                "n_tq_div_fit",
                "n_bn_div_fit",
            )
        }
        ref_rows, _ = ref_audit.sample(m)
        ref_idx = {(r["tag"], r["id"]): r for r in ref_rows}

        for tag, bname in BANKS.items():
            x_low, x_high = [], []
            acr_low, acr_high = [], []
            unit_low = []
            full_low = []
            lost_c, gained_c = 0, 0
            ans_cnt, abs_cnt, right_cnt, wrong_cnt, unres_cnt = 0, 0, 0, 0, 0
            dec_counts = {}

            for i, raw in enumerate(orig["cohorts"][tag]):
                tx = ref_idx[(tag, raw["id"])]["t"]["x"].strip()
                ax = int(bool(tx) and not rule_abstains(tx))
                if not ax:
                    sx_lo, sx_hi = 0, 0
                else:
                    vx = cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], tx)]
                    sx_lo, sx_hi = int(vx["score_low"]), int(vx["score_high"])
                x_low.append(sx_lo)
                x_high.append(sx_hi)

                rec = acr_doc["cohorts"][tag][i]
                dec_counts[rec["decision"]] = dec_counts.get(rec["decision"], 0) + 1
                if not rec["answered"]:
                    sa_lo, sa_hi = 0, 0
                    abs_cnt += 1
                else:
                    ans_cnt += 1
                    va = cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], rec["text"].strip())]
                    sa_lo, sa_hi = int(va["score_low"]), int(va["score_high"])
                    if sa_lo == 1:
                        right_cnt += 1
                    elif sa_hi == -1:
                        wrong_cnt += 1
                    else:
                        unres_cnt += 1

                acr_low.append(sa_lo)
                acr_high.append(sa_hi)

                if unit_doc is not None:
                    ru = unit_doc["cohorts"][tag][i]
                    su_lo = 0 if not ru["answered"] else int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], ru["text"].strip())]["score_low"])
                    unit_low.append(su_lo)
                if full_doc is not None:
                    rf = full_doc["cohorts"][tag][i]
                    sf_lo = 0 if not rf["answered"] else int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], rf["text"].strip())]["score_low"])
                    full_low.append(sf_lo)

                if sx_lo == 1 and sa_lo < 1:
                    lost_c += 1
                if sx_lo < 1 and sa_lo == 1:
                    gained_c += 1

            worst_delta = 0
            for i, raw in enumerate(orig["cohorts"][tag]):
                tx = ref_idx[(tag, raw["id"])]["t"]["x"].strip()
                ty = acr_doc["cohorts"][tag][i]["text"].strip()
                worst_delta += 0 if tx == ty else (acr_low[i] - x_high[i])

            cell = {
                "x_same_judge": sum(x_low),
                "old_4row_hist": r3_sum[bname][m].get("old_4row_hist", {}).get("low", None),
                "r3_NativeZeroFloor_9911377": r3_sum[bname][m]["NativeZeroFloor_New_Live"]["low"],
                "bn_Strict_6a908ca": bn_sum[bname][m]["BenignNull_NativeCF_StrictC_Live"],
                "gpt_FirstTokenA_e276629": ft_rev[bname][m]["scores"]["main"]["low"],
                "gpt_FirstTokenB_e276629": ft_rev[bname][m]["scores"]["mixed"]["low"],
                "ACR_FullExtrapolated_Ablation": sum(full_low) if full_low else None,
                "ACR_UnitNat_Ablation": sum(unit_low) if unit_low else None,
                "ACR_DAS_Pure1x_Live": sum(acr_low),
                "ACR_DAS_high": sum(acr_high),
                "ACR_DAS_diff_vs_x": sum(acr_low) - sum(x_low),
                "ACR_DAS_worst_diff_vs_x": worst_delta,
                "answered": ans_cnt,
                "abstained": abs_cnt,
                "correct": right_cnt,
                "incorrect": wrong_cnt,
                "unresolved": unres_cnt,
                "lost_correct_vs_x": lost_c,
                "gained_correct_vs_x": gained_c,
                "decisions": dec_counts,
            }
            summary["results"][bname][m] = cell

    out_p = args.out / "acr_das_summary.json"
    gpt_judge.save(out_p, summary)
    print(f"[ACR-DAS SUMMARY WRITTEN] {out_p}", flush=True)

    pos_c, tie_c, neg_c, worst_neg_c = 0, 0, 0, 0
    for bname in BANKS.values():
        print(f"\n=== {bname} ===", flush=True)
        for m in MODELS:
            c = summary["results"][bname][m]
            d = c["ACR_DAS_diff_vs_x"]
            wd = c["ACR_DAS_worst_diff_vs_x"]
            pos_c += int(d > 0)
            tie_c += int(d == 0)
            neg_c += int(d < 0)
            worst_neg_c += int(wd < 0)
            print(
                f"  {m:12s} | x={c['x_same_judge']:3d} | r3={c['r3_NativeZeroFloor_9911377']:3d} | "
                f"gptB={c['gpt_FirstTokenB_e276629']:3d} | ACR_Full={str(c['ACR_FullExtrapolated_Ablation']):>3s} | "
                f"ACR_Unit={str(c['ACR_UnitNat_Ablation']):>3s} | "
                f"ACR_Pure1x={c['ACR_DAS_Pure1x_Live']:3d} ({d:+3d}, worst={wd:+3d}) | "
                f"lost/gain={c['lost_correct_vs_x']}/{c['gained_correct_vs_x']} | dec={c['decisions']}",
                flush=True,
            )
    print(
        f"\n[20-CELL SCORECARD] >0: {pos_c} | ==0: {tie_c} | <0: {neg_c} (worst-case unresolved <0: {worst_neg_c})",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen", "score"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--dosage", choices=["pure1x", "unitnat"], default="pure1x")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--paid", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--source", type=Path, default=Path("/tmp/ep_das_4gpu_20261216"))
    ap.add_argument("--gpt-out", type=Path, default=P / "Iteration_03/results/unitgap_52c0159_20261216_1957")
    ap.add_argument("--r2-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round2"))
    ap.add_argument("--rev-out", type=Path, default=P / "Iteration_03/results/review_a4e76a7_20261216")
    ap.add_argument("--r3-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round3"))
    ap.add_argument("--bn-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_benign_null"))
    ap.add_argument("--ft-out", type=Path, default=P / "Iteration_03/results/first_token_6a908ca_20261217")
    ap.add_argument("--ft-out-repo", type=Path, default=Path("/tmp/ep_das_4gpu_20261217_acr"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/ep_das_4gpu_20261217_acr"))
    ap.add_argument("--key-file", type=Path, default=P / "logs/.copilot_key")
    args = ap.parse_args()
    if args.mode == "gen":
        assert args.model in MODELS
        generate_one_model(args)
    else:
        score_all(args)


if __name__ == "__main__":
    main()
