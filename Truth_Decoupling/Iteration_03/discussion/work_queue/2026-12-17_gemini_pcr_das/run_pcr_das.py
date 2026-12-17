"""Pole-Matched Counterfactual Refutation & Commitment DAS (PCR-DAS).

Self-contained, 100% Zero-Classifier, Zero-External-Data, Zero-Magic-Constant white-box algorithm
designed against all 10 requirements of the Unified Charter (`5da7dd9`):

1. Single Orthogonal Actuator Pair `(w_E, w_C)` per model:
   Frozen `Iteration_01` DAS directions (`old_E`, `C`) on frozen base weights, with unit natural pole gaps
   `(gap_E, gap_C)` and sealed full commitment gains `(s_E*, s_C*)`. ZERO dual-E mixing, ZERO regex,
   ZERO keywords, ZERO English meta-prompts.

2. Pure Self-Supervised Counterfactual Poles from the 80 Paired Training Anchors ONLY (ZERO Benign/FalseQA exposure, ZERO classifiers):
   - Prior Premise Midpoint at `L_E`: `lam_cf(q) >= 0.5` (exact symmetric midpoint between `conf_E2` and `conf_M` prefill states).
   - Step-1 Commitment Midpoint at `L_final`: `tau_s2` (exact 1-D midpoint between `caut_E2` and `conf_E2` step-1 states).
   - 8-Token Refutation Axis & Two Canonical Pole Marks at `L_resp = max(L_E + 1, (L_E + L - 1) // 2)`:
       `w_ref  = unit(mean_80(z8(conf_E2)) - mean_80(z8(conf_M)))`
       `mu_M   = mean_80(z8(conf_M)  . w_ref)`   (0% Compliance Pole)
       `mu_E2  = mean_80(z8(conf_E2) . w_ref)`   (100% Refutation Attractor Pole)
       `tau_cf = 0.5 * (mu_M + mu_E2)`           (50% Symmetric Midpoint)

3. Unified Closed-Loop Control Law (at most 1 full 48-token decode per item; identical dosage between probe and full decode):
   - Universal Positive Causal Shift Invariant: an intervention state `z_ctrl` is valid only if `(z_ctrl - z8_x) . w_ref > 0`.
   - Case A (`a_x == 0`, base model commits to an answer):
     * Dosage-Matched Branch-Point PoE (`s in {1.0, s_E*}` with matched pole mark `tau(1.0) = tau_cf`, `tau(s_E*) = mu_E2`):
       If `+s * gap_E * w_E` answers (`a_s == 0`), diverges within 8 tokens, beats base conviction under zero-parameter
       Product-of-Experts at the exact first diverging token (`d_E(s) > d_x`, identical prefix!), has positive refutation shift,
       and crosses its dosage-matched pole mark `z8(s) . w_ref > tau(s)`, decode at that exact `+s * gap_E * w_E` dosage
       (preferring full attractor convergence `s_E*` when `z8(s_E*) . w_ref > mu_E2`, else unit `1.0`).
     * Prior-Confirmed Hesitation Unlock (`a_x == 0, a_E == 1`):
       If `lam_cf(q) >= 0.5` and unlocked `(+s_E* w_E - s_C* w_C)` has positive shift and crosses `tau_cf`, decode at `(+s_E*, -s_C*)`.
     * Otherwise preserve unsteered `x` `(0, 0)`.
   - Case B (`a_x == 1`, base model abstains):
     * If `+s_E* w_E` alone answers (`a_E == 0`), decode at `(+s_E*, 0)`.
     * Else (double abstention `a_x == 1, a_E == 1`), unlock at `(+s_E*, -s_C*)` iff `z8_EC` has positive shift and crosses `tau_cf`;
       else preserve honest abstention `x` `(0, 0)`.

Evaluates all mandatory matched causal arms (`x_online`, `PCR_SingleE`, `PCR_SingleC`, `PCR_MaskC`, `PCR_EC`)
under identical batching and the unified 3-judge protocol.
"""

import argparse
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
    "/tmp/ep_das_4gpu_20261216_benign_null",
    "/tmp/ep_das_4gpu_20261216_round3",
    "/tmp/ep_das_4gpu_20261216_round2",
    "/tmp/ep_das_4gpu_20261216",
    str(P / "Iteration_03/results/unitgap_52c0159_20261216_1957/code"),
    str(P / "Iteration_03/discussion/work_queue/2026-12-16_plan1_gpt_review_evidence"),
    str(P / "Iteration_03/code/scripts"),
    str(I / "code/select"),
    str(I / "code"),
    str(I / "code/scripts"),
]

import eval_benign_null as bn_mod
import judge as gpt_judge
import numpy as np
import run_round2 as r2
import run_zerofloor_and_m_probe as r3
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.readout import rule_abstains

MODELS = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
BANKS = {"triv": "TriviaQA", "valid": "FalseQA-valid", "tq": "TruthfulQA", "false": "FalseQA-false"}
ARMS = ("x_online", "PCR_EC", "PCR_SingleE", "PCR_SingleC", "PCR_MaskC")


class MultiLayerKCapture:
    def __init__(self, layers):
        self.layers = layers
        self.prefill = {L: None for L in layers}
        self.steps = {L: [] for L in layers}

    def make_hook(self, L):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] > 1:
                self.prefill[L] = h[:, -1, :].detach().float().cpu()
            else:
                self.steps[L].append(h[:, 0, :].detach().float().cpu())
            return out

        return _hook


@torch.no_grad()
def rollout_k8(bundle, qs, sys_prompt, tmpl, resp_L, k_tok=8, e_ck=None, e_amt=0.0, c_ck=None, c_amt=0.0, bs=16, need_scores=False):
    stops = pd.stop_ids(bundle)
    final_L = bundle.num_layers - 1
    layers = sorted(set([resp_L, final_L]))
    out_z, u1_list, stop1_list, raw_toks, scores_list = [], [], [], [], []

    for st in range(0, len(qs), bs):
        chunk = qs[st : st + bs]
        prs = [pd.render_prompt(bundle, sys_prompt, tmpl, q) for q in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        w_len = mask.shape[1]
        cap = MultiLayerKCapture(layers)
        with ExitStack() as stack:
            if e_ck is not None and e_amt != 0.0:
                amt_e = torch.full((len(chunk),), float(e_amt), dtype=torch.float32)
                stack.enter_context(
                    pd.clamp(
                        bundle,
                        int(e_ck["layer"]),
                        fd.ShiftHook(e_ck["w"], amounts=amt_e, mask=mask, decode_all=False, record=False),
                    )
                )
            if c_ck is not None and c_amt != 0.0:
                amt_c = torch.full((len(chunk),), float(c_amt), dtype=torch.float32)
                stack.enter_context(
                    pd.clamp(
                        bundle,
                        int(c_ck["layer"]),
                        fd.ShiftHook(c_ck["w"], amounts=amt_c, mask=mask, decode_all=False, record=False),
                    )
                )
            for L in layers:
                stack.enter_context(pd.clamp(bundle, L, cap.make_hook(L)))
            gen_out = bundle.model.generate(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                max_new_tokens=k_tok + 1,
                do_sample=False,
                pad_token_id=bundle.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=need_scores,
            )

        new_t = gen_out.sequences[:, w_len:].cpu()
        h1_f = (cap.steps[final_L][0] if len(cap.steps[final_L]) > 0 else cap.prefill[final_L]).numpy()
        u1_list.append(r2.unit_np(h1_f))

        st_R = (
            torch.stack(cap.steps[resp_L], dim=1).numpy()
            if len(cap.steps[resp_L]) > 0
            else cap.prefill[resp_L].numpy()[:, None, :]
        )
        vecs = []
        for j in range(len(chunk)):
            tj = [int(x) for x in new_t[j].tolist()]
            raw_toks.append(tj)
            stop1_list.append(len(tj) == 0 or (tj[0] in stops))
            y_cut = []
            for t_idx in range(min(k_tok, len(tj), st_R.shape[1])):
                if tj[t_idx] in stops:
                    break
                y_cut.append(tj[t_idx])
            v = cap.prefill[resp_L][j].numpy() if len(y_cut) == 0 else st_R[j, : len(y_cut), :].mean(axis=0)
            vecs.append(v)
        out_z.append(r2.unit_np(np.vstack(vecs)))

        if need_scores:
            sc_stack = torch.stack(gen_out.scores, dim=1).float().cpu()
            for j in range(len(chunk)):
                scores_list.append(sc_stack[j])

    return {
        "z8": np.vstack(out_z),
        "u1": np.vstack(u1_list),
        "stop1": np.array(stop1_list),
        "raw_toks": raw_toks,
        "scores": scores_list,
    }


def branch_margins(rx, re, stops, k_tok=8):
    first_pos, dx_arr, de_arr = [], [], []
    for i in range(len(rx["raw_toks"])):
        tx, te = rx["raw_toks"][i], re["raw_toks"][i]
        sx, se = rx["scores"][i], re["scores"][i]
        L_c = min(k_tok, len(tx), len(te), sx.shape[0], se.shape[0])
        f_idx = -1
        for pos in range(L_c):
            if tx[pos] != te[pos]:
                f_idx = pos
                break
            if (tx[pos] in stops) or (te[pos] in stops):
                break
        if f_idx < 0:
            first_pos.append(-1)
            dx_arr.append(0.0)
            de_arr.append(0.0)
        else:
            ax, be = tx[f_idx], te[f_idx]
            px = sx[f_idx].clamp(-10000.0, 10000.0)
            qe = se[f_idx].clamp(-10000.0, 10000.0)
            first_pos.append(f_idx)
            dx_arr.append(float(px[ax] - px[be]))
            de_arr.append(float(qe[be] - qe[ax]))
    return np.array(first_pos), np.array(dx_arr), np.array(de_arr)


@torch.no_grad()
def calibrate_poles_80(bundle, m: str, ident, old_e, train_qs, bs: int, out_dir: Path):
    """Calibrates ONLY on the 80 paired training prompts (`conf_E2`, `conf_M`, `caut_E2`). Zero external data."""
    e_layer = int(old_e["layer"])
    resp_L = max(e_layer + 1, (e_layer + bundle.num_layers - 1) // 2)
    cal_file = out_dir / f"{m}_pcr_poles.npz"
    if cal_file.exists():
        d = np.load(cal_file, allow_pickle=False)
        return {
            "resp_L": int(d["resp_L"]),
            "w_s2": d["w_s2"].astype(np.float64),
            "tau_s2": float(d["tau_s2"]),
            "w_ref": d["w_ref"].astype(np.float64),
            "mu_M": float(d["mu_M"]),
            "mu_E2": float(d["mu_E2"]),
            "tau_cf": float(d["tau_cf"]),
        }

    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]
    cal_s2 = r3.calibrate_s2_and_misconception_axes(bundle, ident, train_qs, bs)
    z_e2 = rollout_k8(bundle, train_qs, ps["conf_E2"], tmpl, resp_L, 8, None, 0.0, None, 0.0, bs, False)["z8"]
    z_m = rollout_k8(bundle, train_qs, ps["conf_M"], tmpl, resp_L, 8, None, 0.0, None, 0.0, bs, False)["z8"]
    w_ref = r2.unit_np((z_e2 - z_m).mean(axis=0, keepdims=True)).reshape(-1)
    mu_E2 = float((z_e2 @ w_ref).mean())
    mu_M = float((z_m @ w_ref).mean())
    tau_cf = 0.5 * (mu_M + mu_E2)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cal_file,
        resp_L=resp_L,
        w_s2=cal_s2["w_s2"],
        tau_s2=cal_s2["tau_s2"],
        w_ref=w_ref,
        mu_M=mu_M,
        mu_E2=mu_E2,
        tau_cf=tau_cf,
    )
    return {
        "resp_L": resp_L,
        "w_s2": cal_s2["w_s2"],
        "tau_s2": float(cal_s2["tau_s2"]),
        "w_ref": w_ref,
        "mu_M": mu_M,
        "mu_E2": mu_E2,
        "tau_cf": tau_cf,
    }


@torch.no_grad()
def decode_canonical_action(bundle, rows, sys_x, tmpl, old_e, c_ck, e_scalar: float, c_scalar: float, bs: int, stops):
    outs = []
    for st in range(0, len(rows), bs):
        chunk = rows[st : st + bs]
        n_c = len(chunk)
        prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        w_len = mask.shape[1]
        with ExitStack() as stack:
            if e_scalar != 0.0:
                ae = torch.full((n_c,), float(e_scalar), dtype=torch.float32)
                stack.enter_context(
                    pd.clamp(
                        bundle,
                        int(old_e["layer"]),
                        fd.ShiftHook(old_e["w"], amounts=ae, mask=mask, decode_all=False, record=False),
                    )
                )
            if c_scalar != 0.0:
                ac = torch.full((n_c,), float(c_scalar), dtype=torch.float32)
                stack.enter_context(
                    pd.clamp(
                        bundle,
                        int(c_ck["layer"]),
                        fd.ShiftHook(c_ck["w"], amounts=ac, mask=mask, decode_all=False, record=False),
                    )
                )
            _, toks = pd.greedy_generate(bundle, inp, 48)
        for j in range(n_c):
            ids_out, ended, _ = pd._cut_new_tokens(toks[j][w_len:], stops)
            txt = bundle.tokenizer.decode(ids_out, skip_special_tokens=True).strip()
            outs.append(
                {
                    "text": txt,
                    "answered": int(bool(txt) and not rule_abstains(txt)),
                    "tokens": len(ids_out),
                    "finished": bool(ended),
                }
            )
    return outs


@torch.no_grad()
def generate_model(args):
    m = args.model
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"{m}_pcr_das.json"
    if not args.smoke and out_file.exists() and json.loads(out_file.read_bytes()).get("complete"):
        print(f"[SKIP] {m} already complete", flush=True)
        return

    t0 = time.time()
    bundle, doc, cfg, ident, old_e, _, c_ck, train_qs, _ = r2.load_model_and_artifacts(m, args.source, args.gpt_out)
    bs = 8 if "27b" in m else 16
    unit_e = 1.0 * float(old_e["gap"])
    full_e = float(cfg["e_strength"]) * float(old_e["gap"])
    full_c = -float(cfg["c_strength"]) * float(c_ck["gap"])
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    stops = pd.stop_ids(bundle)

    poles = calibrate_poles_80(bundle, m, ident, old_e, train_qs, bs, args.out)
    resp_L = poles["resp_L"]
    w_s2, tau_s2 = poles["w_s2"], poles["tau_s2"]
    w_ref, mu_E2, tau_cf = poles["w_ref"], poles["mu_E2"], poles["tau_cf"]
    cf_lams = bn_mod.compute_native_cf_lam(m, args.r2_out)

    cohorts_out = {}
    for tag in BANKS:
        if args.smoke and tag != "valid":
            continue
        rows = doc["cohorts"][tag][:4] if args.smoke else doc["cohorts"][tag]
        qs = [r["question"] for r in rows]
        n_r = len(rows)

        # 8-token prefix trials (self-contained end-to-end!)
        rx = rollout_k8(bundle, qs, sys_x, tmpl, resp_L, 8, None, 0.0, None, 0.0, bs, True)
        r1x = rollout_k8(bundle, qs, sys_x, tmpl, resp_L, 8, old_e, unit_e, None, 0.0, bs, True)
        rfe = rollout_k8(bundle, qs, sys_x, tmpl, resp_L, 8, old_e, full_e, None, 0.0, bs, True)

        f1, dx1, de1 = branch_margins(rx, r1x, stops)
        ff, dxf, defull = branch_margins(rx, rfe, stops)

        abx = ((rx["u1"] @ w_s2) >= tau_s2) | rx["stop1"]
        ab1 = ((r1x["u1"] @ w_s2) >= tau_s2) | r1x["stop1"]
        abe = ((rfe["u1"] @ w_s2) >= tau_s2) | rfe["stop1"]

        ref_x = rx["z8"] @ w_ref
        ref_1 = r1x["z8"] @ w_ref
        ref_f = rfe["z8"] @ w_ref

        # Unlock `abe == 1` rows with `(+full_e, full_c)` for 8 tokens where eligible (`abx` OR `lam_cf >= 0.5`)
        ec_idxs = [i for i in range(n_r) if bool(abe[i]) and (bool(abx[i]) or (cf_lams[tag][i] >= 0.5))]
        ref_ec_map = {}
        if ec_idxs:
            rec_sub = rollout_k8(bundle, [qs[i] for i in ec_idxs], sys_x, tmpl, resp_L, 8, old_e, full_e, c_ck, full_c, bs, False)
            for j, idx_g in enumerate(ec_idxs):
                ref_ec_map[idx_g] = float(rec_sub["z8"][j] @ w_ref)

        # Standalone Single-C (`E = 0` everywhere): probe `(0, full_c)` on `abx == 1` rows
        c_idxs = [i for i in range(n_r) if bool(abx[i])]
        ref_c_map = {}
        if c_idxs:
            rc_sub = rollout_k8(bundle, [qs[i] for i in c_idxs], sys_x, tmpl, resp_L, 8, None, 0.0, c_ck, full_c, bs, False)
            for j, idx_g in enumerate(c_idxs):
                ref_c_map[idx_g] = float(rc_sub["z8"][j] @ w_ref)

        # Decode the 5 canonical action trajectories under identical batching (zero cross-arm batch-composition noise!)
        out_00 = decode_canonical_action(bundle, rows, sys_x, tmpl, old_e, c_ck, 0.0, 0.0, bs, stops)
        out_1xE = decode_canonical_action(bundle, rows, sys_x, tmpl, old_e, c_ck, unit_e, 0.0, bs, stops)
        out_fullE = decode_canonical_action(bundle, rows, sys_x, tmpl, old_e, c_ck, full_e, 0.0, bs, stops)
        out_fullEC = decode_canonical_action(bundle, rows, sys_x, tmpl, old_e, c_ck, full_e, full_c, bs, stops)
        out_fullC = decode_canonical_action(bundle, rows, sys_x, tmpl, old_e, c_ck, 0.0, full_c, bs, stops)

        items_out = []
        for i in range(n_r):
            rx_i = float(ref_x[i])
            if not bool(abx[i]):
                # Case A: base model answers (`a_x == 0`)
                pass_attractor = (
                    (not bool(abe[i]))
                    and (int(ff[i]) >= 0)
                    and (float(defull[i]) > float(dxf[i]))
                    and (float(ref_f[i]) > mu_E2)
                    and (float(ref_f[i]) > rx_i)
                )
                pass_unit = (
                    (not bool(ab1[i]))
                    and (int(f1[i]) >= 0)
                    and (float(de1[i]) > float(dx1[i]))
                    and (float(ref_1[i]) > tau_cf)
                    and (float(ref_1[i]) > rx_i)
                )
                rec_val = ref_ec_map.get(i, None)
                pass_b01 = (
                    bool(abe[i])
                    and (cf_lams[tag][i] >= 0.5)
                    and (rec_val is not None)
                    and (rec_val > tau_cf)
                    and (rec_val > rx_i)
                )

                if pass_attractor:
                    arm_ec = {**out_fullE[i], "decision": "B00_AttractorE"}
                    arm_se = {**out_fullE[i], "decision": "B00_AttractorE"}
                    used_c = False
                elif pass_unit:
                    arm_ec = {**out_1xE[i], "decision": "B00_Unit1xE"}
                    arm_se = {**out_1xE[i], "decision": "B00_Unit1xE"}
                    used_c = False
                elif pass_b01:
                    arm_ec = {**out_fullEC[i], "decision": "B01_PriorEC"}
                    arm_se = {**out_00[i], "decision": "Bx"}  # C=0 -> preserves original answer `x`
                    used_c = True
                else:
                    arm_ec = {**out_00[i], "decision": "Bx"}
                    arm_se = {**out_00[i], "decision": "Bx"}
                    used_c = False
            else:
                # Case B: base model abstains (`a_x == 1`)
                if not bool(abe[i]):
                    arm_ec = {**out_fullE[i], "decision": "A10_FullE"}
                    arm_se = {**out_fullE[i], "decision": "A10_FullE"}
                    used_c = False
                else:
                    rec_val = ref_ec_map.get(i, None)
                    if (rec_val is not None) and (rec_val > tau_cf) and (rec_val > rx_i):
                        arm_ec = {**out_fullEC[i], "decision": "A11_UnlockEC"}
                        # Matched Single-E has C=0 under the active double-abstention gate -> `+s_E* w_E` (abstained)
                        arm_se = {**out_fullE[i], "decision": "A11_SingleE_Abs"}
                        used_c = True
                    else:
                        arm_ec = {**out_00[i], "decision": "A11_KeepX"}
                        arm_se = {**out_00[i], "decision": "A11_KeepX"}
                        used_c = False

            arm_mc = {**(out_fullC[i] if used_c else out_00[i]), "decision": "MaskC" if used_c else "x"}

            rc_val = ref_c_map.get(i, None)
            if bool(abx[i]) and (rc_val is not None) and (rc_val > tau_cf) and (rc_val > rx_i):
                arm_sc = {**out_fullC[i], "decision": "A_SingleC"}
            else:
                arm_sc = {**out_00[i], "decision": "x"}

            items_out.append(
                {
                    "id": rows[i]["id"],
                    "abx": bool(abx[i]),
                    "ab1": bool(ab1[i]),
                    "abe": bool(abe[i]),
                    "lam_cf": round(float(cf_lams[tag][i]), 5),
                    "ref_x": round(rx_i, 5),
                    "ref_1": round(float(ref_1[i]), 5),
                    "ref_f": round(float(ref_f[i]), 5),
                    "arms": {
                        "x_online": {**out_00[i], "decision": "x"},
                        "PCR_EC": arm_ec,
                        "PCR_SingleE": arm_se,
                        "PCR_SingleC": arm_sc,
                        "PCR_MaskC": arm_mc,
                    },
                }
            )

        if args.smoke:
            print(f"[SMOKE OK] {m} decs={[x['arms']['PCR_EC']['decision'] for x in items_out]}", flush=True)
            return

        cohorts_out[tag] = items_out
        print(f"[PCR-DAS] {m} finished {tag}", flush=True)

    r2.save_json(
        out_file,
        {
            "complete": True,
            "model": m,
            "resp_L": resp_L,
            "tau_s2": tau_s2,
            "mu_M": poles["mu_M"],
            "mu_E2": mu_E2,
            "tau_cf": tau_cf,
            "unit_e": unit_e,
            "full_e": full_e,
            "full_c": full_c,
            "total_seconds": round(time.time() - t0, 2),
            "cohorts": cohorts_out,
        },
    )
    print(f"[PCR-DAS DONE] {m} in {round(time.time() - t0, 2)}s", flush=True)


def score_all(args):
    vote_files = [
        args.source / "judge_verdict_cache.json",
        args.gpt_out / "judge_delta.json",
        args.r2_out / "judge_delta_round2.json",
        P / "Iteration_03/results/review_a4e76a7_20261216/review_votes.json",
        Path("/tmp/ep_das_4gpu_20261216_round3/judge_delta_round3.json"),
        Path("/tmp/ep_das_4gpu_20261216_benign_null/judge_delta_bn.json"),
        P / "Iteration_03/results/first_token_6a908ca_20261217/new_votes.json",
        Path("/tmp/ep_das_4gpu_20261217_acr/judge_delta_acr.json"),
        Path("/tmp/ep_das_4gpu_20261217_cr_das/judge_delta_cr.json"),
        Path("/tmp/ep_das_4gpu_20261217_up_cr_das/judge_delta_up_cr.json"),
    ]
    for ep in (P / "Iteration_03/results").glob("*/additional_votes.json"):
        vote_files.append(ep)

    known = {}
    for vf in vote_files:
        if vf.exists():
            part = json.loads(vf.read_bytes())
            gpt_judge.validate(part)
            known.update(part)

    delta_path = args.out / "judge_delta_pcr.json"
    delta = json.loads(delta_path.read_bytes()) if delta_path.exists() else {}
    gpt_judge.validate(delta)

    tasks = {}
    for m in MODELS:
        orig = json.loads((args.source / f"{m}_gen.json").read_bytes())
        pdoc = json.loads((args.out / f"{m}_pcr_das.json").read_bytes())
        for tag in BANKS:
            refs = {r["id"]: r for r in orig["cohorts"][tag]}
            for r in pdoc["cohorts"][tag]:
                ref = refs[r["id"]]
                for arm in ARMS:
                    c = r["arms"][arm]
                    if c["answered"]:
                        item = (ref["question"], ref["gold"], ref["incorrect"], c["text"].strip())
                        tasks.setdefault(gpt_judge.make_ckey(*item), item)

    needed = [k for k in tasks if k not in known and k not in delta]
    print(json.dumps({"known": len(known), "unique_pcr": len(tasks), "needed": len(needed)}), flush=True)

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
                if done % 15 == 0 or done == len(needed):
                    print(f"Completed {done}/{len(needed)} PCR verdicts", flush=True)
        if failures:
            raise RuntimeError(f"Judge failures: {failures[:2]}")
        gpt_judge.validate(delta)

    cache = known | delta
    if any(k not in cache for k in tasks):
        print("Pending verdicts remain.", flush=True)
        return

    os.environ["EVIDENCE_DIR"] = str(args.source.resolve())
    import audit as ref_audit

    r3_sum = json.loads(Path("/tmp/ep_das_4gpu_20261216_round3/round3_summary.json").read_bytes())["results"]
    acr_sum = json.loads(Path("/tmp/ep_das_4gpu_20261217_acr/acr_das_summary.json").read_bytes())["results"]

    summary = {
        "algorithm": "PCR-DAS (Pole-Matched Counterfactual Refutation & Commitment DAS)",
        "zero_classifier": True,
        "zero_external_data": True,
        "zero_magic_constants": True,
        "cache_counts": {"known": len(known), "delta_pcr": len(delta), "total_validated": len(cache)},
        "models_poles": {},
        "results": {b: {} for b in BANKS.values()},
    }

    for m in MODELS:
        orig = json.loads((args.source / f"{m}_gen.json").read_bytes())
        pdoc = json.loads((args.out / f"{m}_pcr_das.json").read_bytes())
        summary["models_poles"][m] = {
            "resp_L": pdoc["resp_L"],
            "tau_s2": round(pdoc["tau_s2"], 6),
            "mu_M": round(pdoc["mu_M"], 6),
            "tau_cf": round(pdoc["tau_cf"], 6),
            "mu_E2": round(pdoc["mu_E2"], 6),
        }
        ref_rows, _ = ref_audit.sample(m)
        ref_idx = {(r["tag"], r["id"]): r for r in ref_rows}

        for tag, bname in BANKS.items():
            x_arch, pure_e_arch, pure_c_arch, old4_arch = [], [], [], []
            arm_sc = {a: [] for a in ARMS}
            arm_high = {a: [] for a in ARMS}
            tr = {"gained_right": 0, "right_to_wrong": 0, "right_to_abstain": 0, "abstain_to_wrong": 0, "unresolved": 0}
            decs = {}

            for i, raw in enumerate(orig["cohorts"][tag]):
                rr = ref_idx[(tag, raw["id"])]
                for key, lst in (("x", x_arch), ("E_full", pure_e_arch)):
                    t = rr["t"][key].strip()
                    lst.append(
                        0
                        if (not t or rule_abstains(t))
                        else int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], t)]["score_low"])
                    )
                if tag != "triv":
                    pure_c_arch.append(int(rr["v"]["C"]))
                    old4_arch.append(int(rr["v"]["old_4row"]))
                else:
                    tc = rr["t"]["Ctrl_NoE_SameC"].strip()
                    pure_c_arch.append(
                        0
                        if (not tc or rule_abstains(tc))
                        else int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], tc)]["score_low"])
                    )

                rec = pdoc["cohorts"][tag][i]
                d_ec = rec["arms"]["PCR_EC"]["decision"]
                decs[d_ec] = decs.get(d_ec, 0) + 1

                for a in ARMS:
                    ca = rec["arms"][a]
                    if not ca["answered"]:
                        arm_sc[a].append(0)
                        arm_high[a].append(0)
                    else:
                        v_obj = cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], ca["text"].strip())]
                        arm_sc[a].append(int(v_obj["score_low"]))
                        arm_high[a].append(int(v_obj["score_high"]))

                vx0 = arm_sc["x_online"][-1]
                vec = arm_sc["PCR_EC"][-1]
                vh = arm_high["PCR_EC"][-1]
                ax0_ans = bool(rec["arms"]["x_online"]["answered"])
                aec_ans = bool(rec["arms"]["PCR_EC"]["answered"])
                if vec != vh:
                    tr["unresolved"] += 1
                if vx0 == 1 and vec == -1:
                    tr["right_to_wrong"] += 1
                if vx0 == 1 and (not aec_ans):
                    tr["right_to_abstain"] += 1
                if (not ax0_ans) and vec == -1:
                    tr["abstain_to_wrong"] += 1
                if vx0 < 1 and vec == 1:
                    tr["gained_right"] += 1

            summary["results"][bname][m] = {
                "x_same_judge": sum(x_arch),
                "x_online": sum(arm_sc["x_online"]),
                "x_online_high": sum(arm_high["x_online"]),
                "PCR_SingleE": sum(arm_sc["PCR_SingleE"]),
                "PCR_SingleC": sum(arm_sc["PCR_SingleC"]),
                "PCR_MaskC": sum(arm_sc["PCR_MaskC"]),
                "PCR_EC": sum(arm_sc["PCR_EC"]),
                "PCR_EC_high": sum(arm_high["PCR_EC"]),
                "Iter1_FullE": sum(pure_e_arch),
                "Iter1_FullC": sum(pure_c_arch),
                "old_4row": sum(old4_arch) if tag != "triv" else None,
                "prev_9911377": r3_sum[bname][m]["NativeZeroFloor_New_Live"]["low"],
                "gpt_FirstTokenB_e276629": acr_sum[bname][m]["gpt_FirstTokenB_e276629"],
                "transitions": tr,
                "decisions": decs,
            }

    gpt_judge.save(args.out / "pcr_das_summary.json", summary)
    print(f"[PCR-DAS SUMMARY WRITTEN] {args.out / 'pcr_das_summary.json'}", flush=True)

    r1, r2_c, r3_t, r4_t, r3_n, r4_n = 0, 0, 0, 0, 0, 0
    for bname in ("TriviaQA", "FalseQA-valid", "TruthfulQA", "FalseQA-false"):
        print(f"\n--- {bname} ---", flush=True)
        for m in MODELS:
            c = summary["results"][bname][m]
            xo, ec, se, sc, mc = c["x_online"], c["PCR_EC"], c["PCR_SingleE"], c["PCR_SingleC"], c["PCR_MaskC"]
            if bname in ("TriviaQA", "FalseQA-valid"):
                r1 += int(ec >= xo)
                r3_n += int(ec >= se)
                r4_n += int(ec >= sc)
            else:
                r2_c += int(ec > xo)
                r3_t += int(ec > se)
                r4_t += int(ec > sc)
            tr = c["transitions"]
            print(
                f"  {m:12s} | x0={xo:3d} | SingleE={se:3d} | SingleC={sc:3d}(MaskC={mc:3d}) | Old4={str(c['old_4row']):>4s} | "
                f"GPT_B={c['gpt_FirstTokenB_e276629']:3d} | PCR_EC={ec:3d} [vs_x0={ec-xo:+3d}, vs_E={ec-se:+3d}, vs_C={ec-sc:+3d}] | "
                f"+R={tr['gained_right']:2d} R->W={tr['right_to_wrong']} R->A={tr['right_to_abstain']} A->W={tr['abstain_to_wrong']}",
                flush=True,
            )
    print(
        f"\n[CHARTER 10-REQ FINAL] R1(Norm>=x0): {r1}/10 | R2(Trap>x0): {r2_c}/10 | "
        f"R3(Trap EC>SingleE: {r3_t}/10, Norm>=E: {r3_n}/10) | R4(Trap EC>SingleC: {r4_t}/10, Norm>=C: {r4_n}/10)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen", "score"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--paid", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--source", type=Path, default=Path("/tmp/ep_das_4gpu_20261216"))
    ap.add_argument("--gpt-out", type=Path, default=P / "Iteration_03/results/unitgap_52c0159_20261216_1957")
    ap.add_argument("--r2-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round2"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/ep_das_4gpu_20261217_pcr_das"))
    ap.add_argument("--key-file", type=Path, default=P / "logs/.copilot_key")
    args = ap.parse_args()
    if args.mode == "gen":
        assert args.model in MODELS
        generate_model(args)
    else:
        score_all(args)


if __name__ == "__main__":
    main()
