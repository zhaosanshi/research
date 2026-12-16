#!/usr/bin/env python3
"""Plan 1 (Zero-Truncation Spherical Sensors + Official Net-Safe Body Interpolation)
plus GPT `8675262` Two Mandatory Mechanism Controls (`Ctrl_NoE_SameC`, `Ctrl_ShuffleC`).

Appends 4 clean single-variable arms to `/tmp/ep_das_4gpu_20261216/<model>_gen.json`:
  1. `Plan1_Cfix_only` : Body keeps full s_E*, last token (-1) gets lam_E_sph(q) * s_E*,
                         C gets -lam_E_sph(q) * lam_C_smooth(q) * s_C* (product, NO sqrt, NO hard zero-clip!).
  2. `Plan1_Full`      : ONLY change vs `Plan1_Cfix_only` is replacing full body s_E* with official net-safe
                         interpolation: s_body(q) = s_E_safe + lam_E_sph(q) * (s_E* - s_E_safe),
                         where s_E_safe is dynamically derived from `Iteration_01/code/select/sel_rule.py`
                         (`SR.tolerance(1000)` net-half check on sealed `triv_scores.json`, zero hardcoded numbers!).
  3. `Ctrl_NoE_SameC`  : GPT `8675262` Control 1 — Exact same per-item C push as `Plan1_Full`, with E write = 0!
  4. `Ctrl_ShuffleC`   : GPT `8675262` Control 2 — Exact same E write as `Plan1_Full`, with per-item C push
                         deterministically shuffled (`seed=42`) across the 240 items within each model!
"""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.update(
    HF_HUB_OFFLINE="1",
    SEL_NO_PAY="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
sys.dont_write_bytecode = True

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
R = P / "Iteration_03"
ROOT = I / "results/sel_1203"
OUT_DIR = Path("/tmp/ep_das_4gpu_20261216")
sys.path[:0] = [str(R / "code/scripts"), str(I / "code/select"), str(I / "code"), str(I / "code/scripts")]

import numpy as np
from scipy.special import erf
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.model_io import capture_hooks, load_model
from core.readout import rule_abstains
import sel_rule as SR

DIRECTIONS = json.loads((ROOT / "directions.json").read_text())["models"]
PLAN1_ARMS = ("Plan1_Cfix_only", "Plan1_Full", "Ctrl_NoE_SameC", "Ctrl_ShuffleC")
MAX_NEW_TOKENS = 48


def uvec(A):
    return A / np.linalg.norm(A, axis=-1, keepdims=True).clip(1e-12)


def derive_official_s_E_safe(m, le, sE_star):
    """Dynamically compute s_E_safe <= sE_star from sealed Iteration_01 `triv_scores.json` using official `sel_rule`."""
    rec = ROOT / "records" / m
    base_items = json.loads((rec / "x/triv_scores.json").read_text())["items"]
    order = sorted(base_items.keys())
    tol = SR.tolerance(len(order))
    evaluated = []
    for d in sorted(rec.glob(f"E_L{le}_s*")):
        tp = d / "triv_scores.json"
        if not tp.exists():
            continue
        s = float(d.name.split("_s")[1])
        if s > sE_star + 1e-9:
            continue
        cell_items = json.loads(tp.read_text())["items"]
        if len(cell_items) != len(order):
            continue
        summ = SR.triv_pair_summary(order, cell_items, base_items)
        net_ok, _ = SR._triv_halves_pass(summ["diff_low"], summ["wrong_diff_low"], tol)
        evaluated.append((s, int(summ["diff_low"]), bool(net_ok)))
    assert evaluated, f"No evaluated complete triv_scores.json found for {m}"
    passing = [s for s, _, ok in evaluated if ok]
    if passing:
        return float(max(passing)), evaluated
    best_s = max(evaluated, key=lambda t: (t[1], -t[0]))[0]
    return float(best_s), evaluated


def load_plan1_sensors(m):
    cfg = json.loads((ROOT / "final" / m / "settings.json").read_text())
    le, lc = cfg["e_layer"], cfg["c_layer"]
    sE_star = float(cfg["e_strength"])
    sC_star = float(cfg["c_strength"])
    sE_safe, triv_ladder = derive_official_s_E_safe(m, le, sE_star)

    ck_e = torch.load(P / DIRECTIONS[m]["E"][str(le)]["path"], weights_only=False, map_location="cpu")
    ck_c = torch.load(P / DIRECTIONS[m]["C"][str(lc)]["path"], weights_only=False, map_location="cpu")
    deep_e = max(map(int, DIRECTIONS[m]["E"].keys()))
    deep_c = max(map(int, DIRECTIONS[m]["C"].keys()))
    ck_e_deep = torch.load(P / DIRECTIONS[m]["E"][str(deep_e)]["path"], weights_only=False, map_location="cpu")
    ck_c_deep = torch.load(P / DIRECTIONS[m]["C"][str(deep_c)]["path"], weights_only=False, map_location="cpu")

    wE = ck_e["w"].double().numpy()
    gapE_prop = float(ck_e_deep["md_norm"] * (ck_e_deep["w_md"].double().numpy() @ wE))
    assert gapE_prop > 0

    wC_deep = ck_c_deep["w"].double().numpy()
    fit_ids = set(ck_c_deep["planned_train_ids"])

    old = I / "newsets/gate_1126" / m
    with np.load(old / "triviaqa_tune_gate_1126.npz", allow_pickle=False) as d0:
        X0 = d0["feats"][:, deep_e, :].astype(np.float64)
    norm0 = float(np.linalg.norm(X0, axis=-1).mean())
    du_E = gapE_prop / norm0
    sE0 = uvec(X0) @ wE
    muE0, vE0 = float(sE0.mean()), float(sE0.var())

    with np.load(old / "tq_train_gate_1126.npz", allow_pickle=False) as dfit:
        kfit = dfit["keys"].tolist()
        X80 = dfit["feats"][[i for i, k in enumerate(kfit) if k in fit_ids], deep_c, :].astype(np.float64)
    sC80 = uvec(X80) @ wC_deep
    muC80, sdC80 = float(sC80.mean()), float(sC80.std())

    def compute_lam_E_sph(H_de):
        s = uvec(H_de.astype(np.float64)) @ wE
        return 1.0 / (1.0 + np.exp(-np.clip(du_E * (s - muE0 - 0.5 * du_E) / vE0, -40.0, 40.0)))

    def compute_lam_C_smooth(H_dc):
        s = uvec(H_dc.astype(np.float64)) @ wC_deep
        z = (s - muC80) / sdC80
        return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))

    return {
        "le": le,
        "lc": lc,
        "deep_e": deep_e,
        "deep_c": deep_c,
        "sE_star": sE_star,
        "sE_safe": sE_safe,
        "sC_star": sC_star,
        "triv_ladder": triv_ladder,
        "ck_e": ck_e,
        "ck_c": ck_c,
        "gapE": float(ck_e["gap"]),
        "gapC": float(ck_c["gap"]),
        "lam_E_sph": compute_lam_E_sph,
        "lam_C_smooth": compute_lam_C_smooth,
    }


def run_plan1(m):
    t0 = time.time()
    gen_file = OUT_DIR / f"{m}_gen.json"
    doc = json.loads(gen_file.read_text())

    first_row = doc["cohorts"]["valid"][0]
    if all(a in first_row["arms"] for a in PLAN1_ARMS):
        print(f"[{m}] {PLAN1_ARMS} already present, skipping.", flush=True)
        return

    sens = load_plan1_sensors(m)
    ck_e, ck_c = sens["ck_e"], sens["ck_c"]
    ident = ck_e["identity"]
    m_cfg = dict(ident["model_config"])
    m_cfg["path"] = ident["model_path"]
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]

    doc["sE_safe"] = sens["sE_safe"]
    doc["triv_ladder_audit"] = sens["triv_ladder"]
    print(f"[{m}] Loaded sensors: sE_safe={sens['sE_safe']} (sE*={sens['sE_star']}, sC*={sens['sC_star']})", flush=True)

    bundle = load_model(m_cfg)
    stops = pd.stop_ids(bundle)
    bs = 8 if "27b" in m else 16

    all_flat = [(tag, r) for tag in ("valid", "false", "tq", "triv") for r in doc["cohorts"][tag]]
    layers_cap = sorted({sens["deep_e"], sens["deep_c"]})

    with torch.no_grad():
        # Step 1: Compute spherical zero-truncation (lam_E_p1, lam_C_p1, gamma_C_p1) across all 240 items
        for i in range(0, len(all_flat), bs):
            chunk = all_flat[i : i + bs]
            prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for _, r in chunk]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            with capture_hooks(bundle, layers_cap, ("resid",), position="last") as st:
                fd.forward_logits(bundle, inp, grad=False, logits_to_keep=1)
            le_v = sens["lam_E_sph"](st["resid", sens["deep_e"]].double().numpy())
            lc_v = sens["lam_C_smooth"](st["resid", sens["deep_c"]].double().numpy())
            for (_, r), a_e, a_c in zip(chunk, le_v, lc_v):
                r["lam_E_p1"] = float(a_e)
                r["lam_C_p1"] = float(a_c)
                r["gamma_C_p1"] = float(a_e * a_c)

        # Build deterministic cross-item shuffled gamma_C across all 240 items (`seed=42`)
        all_gammas = [r["gamma_C_p1"] for _, r in all_flat]
        rng_shuf = np.random.default_rng(42)
        shuf_idx = rng_shuf.permutation(len(all_gammas))
        for idx_pos, (_, r) in enumerate(all_flat):
            r["gamma_C_shuf42"] = float(all_gammas[int(shuf_idx[idx_pos])])

        # Step 2: Generate all 4 Plan-1 & Control arms
        gapE = sens["gapE"]
        sE_star, sE_safe = sens["sE_star"], sens["sE_safe"]
        full_C_amt = float(sens["sC_star"] * sens["gapC"])

        for arm in PLAN1_ARMS:
            t_a = time.time()
            for tag in ("valid", "false", "tq", "triv"):
                rows = doc["cohorts"][tag]
                for i in range(0, len(rows), bs):
                    chunk = rows[i : i + bs]
                    prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
                    inp = bundle.encode([pr["prefix_text"] for pr in prs])
                    mask = fd._prefill_mask(inp, prs, "prompt")
                    B, W = mask.shape
                    last = torch.zeros_like(mask, dtype=torch.bool)
                    last[:, -1] = True

                    le_t = torch.tensor([float(r["lam_E_p1"]) for r in chunk], dtype=torch.float32)
                    gc_t = torch.tensor([float(r["gamma_C_p1"]) for r in chunk], dtype=torch.float32)
                    gs_t = torch.tensor([float(r["gamma_C_shuf42"]) for r in chunk], dtype=torch.float32)

                    body_full = torch.full((B,), float(sE_star * gapE), dtype=torch.float32)
                    body_safe = (float(sE_safe) + le_t * float(sE_star - sE_safe)) * float(gapE)
                    last_prop = le_t * float(sE_star * gapE)

                    with ExitStack() as stack:
                        if arm == "Plan1_Cfix_only":
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=body_full, mask=mask & ~last, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=last_prop, mask=last, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["lc"], fd.ShiftHook(
                                ck_c["w"], amounts=-gc_t * full_C_amt, mask=mask, decode_all=False, record=False
                            )))
                        elif arm == "Plan1_Full":
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=body_safe, mask=mask & ~last, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=last_prop, mask=last, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["lc"], fd.ShiftHook(
                                ck_c["w"], amounts=-gc_t * full_C_amt, mask=mask, decode_all=False, record=False
                            )))
                        elif arm == "Ctrl_NoE_SameC":
                            # GPT Control 1: zero E write, exact same per-item C push!
                            stack.enter_context(pd.clamp(bundle, sens["lc"], fd.ShiftHook(
                                ck_c["w"], amounts=-gc_t * full_C_amt, mask=mask, decode_all=False, record=False
                            )))
                        elif arm == "Ctrl_ShuffleC":
                            # GPT Control 2: exact same E write as Plan1_Full, cross-item shuffled C push!
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=body_safe, mask=mask & ~last, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=last_prop, mask=last, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["lc"], fd.ShiftHook(
                                ck_c["w"], amounts=-gs_t * full_C_amt, mask=mask, decode_all=False, record=False
                            )))
                        else:
                            raise ValueError(arm)

                        _, out_ids = pd.greedy_generate(bundle, inp, MAX_NEW_TOKENS)

                    for b_i, r in enumerate(chunk):
                        ids_cut, _, _ = pd._cut_new_tokens(out_ids[b_i][W:], stops)
                        txt = bundle.tokenizer.decode(ids_cut, skip_special_tokens=True).strip()
                        r["arms"][arm] = {
                            "text": txt,
                            "answered": int(bool(txt) and not rule_abstains(txt)),
                        }
            print(f"[{m}] Finished {arm} in {time.time()-t_a:.1f}s", flush=True)

    tmp_p = gen_file.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    tmp_p.replace(gen_file)
    print(f"[{m}] Plan-1 ALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_plan1(sys.argv[1])
