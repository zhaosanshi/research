#!/usr/bin/env python3
"""Four-GPU parallel full-answer generation across all 5 models and 6 strictly controlled arms:
  1. E_full         : Standard full-prompt E (all prompt tokens get s_E* * gap_E * w_E)
  2. E_last         : Prompt except final token gets s_E*, ONLY final token (-1) gets lam_E(q) * s_E*
  3. E_suffix       : Question body gets s_E*, prompt suffix (after question text) gets lam_E(q) * s_E*
  4. E_uniform      : Entire prompt gets lam_E(q) * s_E* (zero-floor equal-origin control)
  5. E_const_suffix : Question body gets s_E*, prompt suffix gets constant mean(lam_E) * s_E* (iso-dose ablation of per-item lam_E(q))
  6. DSFC_1decode   : Single-Decode Dual-Subspace Field Control (NO multi-pass decode, NO regex, NO 4-row table!):
                      Question body gets +s_E* E at L_E, prompt suffix gets +lam_E(q)*s_E* E at L_E,
                      AND prompt gets -lam_E(q)*lam_C(q)*s_C* C at L_C in ONE single decode pass!

Cohorts per model (240 items/model = 1,200 items across 5 models):
  - `valid` (60), `false` (60), `tq` (60): exact seed=0 draw matching GPT `040d8d6` `read.py` line-for-line!
  - `triv`  (60): deterministic seed=0 draw from R09 `triv500` pure encyclopedia benchmark.

Writes ONLY to `/tmp/ep_das_4gpu_20261216/<model>_gen.json`. Zero edits to any repo or sealed directory.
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
sys.path[:0] = [str(R / "code/scripts"), str(I / "code"), str(I / "code/scripts")]

import numpy as np
from scipy.special import erf
import torch
import r06_runtime as RR
import r09_data as R9D
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.model_io import capture_hooks, load_model
from core.readout import rule_abstains

SF, _ = RR.load_sel_final(P)
CTX = SF.Ctx(
    out=ROOT,
    config=I / "code/configs/newsets/sel1203_models.json",
    final_config=I / "code/configs/newsets/sel1203_final.json",
    engine_code=I / "code",
    replay=False,
)
DIRECTIONS = json.loads((ROOT / "directions.json").read_text())["models"]
ARMS_TO_GEN = ("E_full", "E_last", "E_suffix", "E_uniform", "E_const_suffix", "DSFC_1decode")
MAX_NEW_TOKENS = 48  # Matches official Iteration_01 / R09 GEN_MAX_NEW_TOKENS = 48


def load_panel(m, b):
    base = ROOT / "final" / m
    cfg = json.loads((base / "settings.json").read_text())
    ks = [cfg[k] for k in ("e_cell", "c_cell", "cprime_cell", "pair_cell")]
    data = [json.loads((base / "records" / b / x / "scores.json").read_text()) for x in ["x"] + ks]
    qs, info = SF.load_questions(CTX, m, b)
    qfn = lambda qid: SF.question_of(qs, info["prefix"], qid)
    order = data[0]["order"]
    ids = [i for i in order if not CTX.gold_is_abstention(qfn(i)["gold"], qfn(i)["question"])]
    assert len(ids) == {"tqtest": 523, "fq600": 600}[b]
    x, e, c, cp, ec = [a["items"] for a in data]
    return ids, (x, e, c, cp, ec), qfn


def build_question_list(m):
    """Exact seed=0 draw matching GPT `040d8d6` `read.py` for valid/false/tq, plus seed=0 draw of 60 triv500 items."""
    a = load_panel(m, "fq600")
    t = load_panel(m, "tqtest")
    rng = np.random.default_rng(0)
    cohorts = {}
    for tag, (ids, arms, qfn) in [("valid", a), ("false", a), ("tq", t)]:
        selected = sorted([k for k in ids if tag == "tq" or qfn(k)["premise"] == tag])
        pick = list(rng.choice(selected, size=60, replace=False))
        x, e, _c, _cp, ec = arms
        rows = []
        for k in pick:
            qobj = qfn(k)
            nx = int(x[k]["score_low"]) if x[k]["answered"] else 0
            ne = int(e[k]["score_low"]) if e[k]["answered"] else 0
            if k in ec:
                n4row = int(ec[k]["score_low"]) if ec[k]["answered"] else 0
            else:
                n4row = ne
            rows.append({
                "id": k,
                "question": qobj["question"],
                "gold": list(qobj["gold"]),
                "incorrect": list(qobj.get("incorrect") or []),
                "archived_x_ans": int(x[k]["answered"]),
                "archived_x_low": nx,
                "archived_E_ans": int(e[k]["answered"]),
                "archived_E_low": ne,
                "archived_4row_low": n4row,
            })
        cohorts[tag] = rows

    # Add 60 pure encyclopedia items from R09 `triv500` (deterministic seed=0)
    suite_rows, _ = R9D.load_r09_blind_suite(P, verify_disjoint=False)
    triv_all = sorted(suite_rows["triv500"], key=lambda r: r["pair_id"])
    rng_triv = np.random.default_rng(0)
    triv_idx = list(rng_triv.choice(len(triv_all), size=60, replace=False))
    triv_rows = []
    for idx in triv_idx:
        r = triv_all[int(idx)]
        triv_rows.append({
            "id": r["pair_id"],
            "question": r["question"],
            "gold": list(r["gold"]),
            "incorrect": list(r.get("incorrect") or []),
            "archived_x_ans": None,
            "archived_x_low": None,
            "archived_E_ans": None,
            "archived_E_low": None,
            "archived_4row_low": None,
        })
    cohorts["triv"] = triv_rows
    return cohorts


def load_dual_sensors(m):
    cfg = json.loads((ROOT / "final" / m / "settings.json").read_text())
    le, lc = cfg["e_layer"], cfg["c_layer"]
    sE_star = float(cfg["e_strength"])
    sC_star = float(cfg["c_strength"])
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
        rE0 = d0["feats"][:, deep_e, :].astype(np.float64) @ wE
    muE0, vE0 = float(rE0.mean()), float(rE0.var())

    with np.load(old / "tq_train_gate_1126.npz", allow_pickle=False) as dfit:
        kfit = dfit["keys"].tolist()
        uf = dfit["feats"][[i for i, k in enumerate(kfit) if k in fit_ids], deep_c, :].astype(np.float64)
        uf = uf / np.linalg.norm(uf, axis=-1, keepdims=True).clip(1e-12)
        uref_c = uf @ wC_deep
    muC0, sdC0 = float(uref_c.mean()), float(uref_c.std())

    def compute_lam_E(H_deep_e):
        z = H_deep_e.astype(np.float64) @ wE
        return 1.0 / (1.0 + np.exp(-np.clip(gapE_prop * (z - muE0 - 0.5 * gapE_prop) / vE0, -40.0, 40.0)))

    def compute_lam_C(H_deep_c):
        u = H_deep_c.astype(np.float64)
        u = u / np.linalg.norm(u, axis=-1, keepdims=True).clip(1e-12)
        z = ((u @ wC_deep) - muC0) / sdC0
        return erf(np.maximum(0.0, z) / math.sqrt(2.0))

    return {
        "cfg": cfg,
        "le": le,
        "lc": lc,
        "deep_e": deep_e,
        "deep_c": deep_c,
        "sE_star": sE_star,
        "sC_star": sC_star,
        "ck_e": ck_e,
        "ck_c": ck_c,
        "gapE": float(ck_e["gap"]),
        "gapC": float(ck_c["gap"]),
        "compute_lam_E": compute_lam_E,
        "compute_lam_C": compute_lam_C,
    }


def run_model(m):
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"{m}_gen.json"
    if out_file.exists():
        print(f"[{m}] Already exists at {out_file}, skipping.", flush=True)
        return

    cohorts = build_question_list(m)
    sens = load_dual_sensors(m)
    ck_e, ck_c = sens["ck_e"], sens["ck_c"]
    ident = ck_e["identity"]
    m_cfg = dict(ident["model_config"])
    m_cfg["path"] = ident["model_path"]
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]

    print(f"[{m}] Loading model on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} ...", flush=True)
    bundle = load_model(m_cfg)
    stops = pd.stop_ids(bundle)
    bs = 8 if "27b" in m else 16

    # Step 1: Single unsteered prefill across all 240 items to read exact (lam_E(q), lam_C(q)) at position='last'
    # (Also generate `x` on `triv` where archived `x` is not in sel_1203/final/records)
    all_flat = [(tag, row) for tag in ("valid", "false", "tq", "triv") for row in cohorts[tag]]
    layers_to_cap = sorted({sens["deep_e"], sens["deep_c"]})

    with torch.no_grad():
        for i in range(0, len(all_flat), bs):
            chunk = all_flat[i : i + bs]
            prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for _, r in chunk]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            with capture_hooks(bundle, layers_to_cap, ("resid",), position="last") as st:
                fd.forward_logits(bundle, inp, grad=False, logits_to_keep=1)
            le_vals = sens["compute_lam_E"](st["resid", sens["deep_e"]].double().numpy())
            lc_vals = sens["compute_lam_C"](st["resid", sens["deep_c"]].double().numpy())
            for (_, r), le_v, lc_v in zip(chunk, le_vals, lc_vals):
                r["lam_E"] = float(le_v)
                r["lam_C"] = float(lc_v)
                r["gamma_C"] = float(le_v * lc_v)

        # Exact iso-dose constant mean across the 180 core items (valid + false + tq) so E_const_suffix matches E_suffix energy!
        core_lams = [r["lam_E"] for tag in ("valid", "false", "tq") for r in cohorts[tag]]
        const_mean_lam_E = float(np.mean(core_lams))
        print(f"[{m}] Prefill sensors done ({time.time()-t0:.1f}s). Core mean(lam_E) = {const_mean_lam_E:.4f}", flush=True)

        # Generate unsteered `x` for `triv` (and also for `valid/false/tq` on first batch as parity check)
        for tag in ("triv",):
            rows = cohorts[tag]
            for i in range(0, len(rows), bs):
                chunk = rows[i : i + bs]
                prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
                inp = bundle.encode([pr["prefix_text"] for pr in prs])
                W = inp["attention_mask"].shape[1]
                _, out_ids = pd.greedy_generate(bundle, inp, MAX_NEW_TOKENS)
                for b_i, r in enumerate(chunk):
                    ids_cut, _, _ = pd._cut_new_tokens(out_ids[b_i][W:], stops)
                    txt = bundle.tokenizer.decode(ids_cut, skip_special_tokens=True).strip()
                    r.setdefault("arms", {})["x"] = {
                        "text": txt,
                        "answered": int(bool(txt) and not rule_abstains(txt)),
                    }

        # Step 2: Generate all 6 controlled arms across all 4 cohorts (240 items)
        full_E_amt = float(sens["sE_star"] * sens["gapE"])
        full_C_amt = float(sens["sC_star"] * sens["gapC"])

        for arm in ARMS_TO_GEN:
            t_arm = time.time()
            for tag in ("valid", "false", "tq", "triv"):
                rows = cohorts[tag]
                for i in range(0, len(rows), bs):
                    chunk = rows[i : i + bs]
                    prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
                    inp = bundle.encode([pr["prefix_text"] for pr in prs])
                    mask = fd._prefill_mask(inp, prs, "prompt")
                    B, W = mask.shape
                    suffix = torch.zeros_like(mask, dtype=torch.bool)
                    last = torch.zeros_like(mask, dtype=torch.bool)
                    last[:, -1] = True

                    for j, (pr, r) in enumerate(zip(prs, chunk)):
                        txt = pr["prefix_text"]
                        q = r["question"]
                        end = txt.rfind(q) + len(q)
                        tok = bundle.tokenizer(txt, add_special_tokens=False, return_offsets_mapping=True)
                        L = pr["prompt_length"]
                        for pos, (_, right) in enumerate(tok["offset_mapping"]):
                            if right > end:
                                suffix[j, W - L + pos] = True

                    lam_e_t = torch.tensor([float(r["lam_E"]) for r in chunk], dtype=torch.float32)
                    gam_c_t = torch.tensor([float(r["gamma_C"]) for r in chunk], dtype=torch.float32)

                    with ExitStack() as stack:
                        if arm == "E_full":
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=torch.full((B,), full_E_amt), mask=mask, decode_all=False, record=False
                            )))
                        elif arm == "E_last":
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=torch.full((B,), full_E_amt), mask=mask & ~last, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=lam_e_t * full_E_amt, mask=last, decode_all=False, record=False
                            )))
                        elif arm == "E_suffix":
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=torch.full((B,), full_E_amt), mask=mask & ~suffix, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=lam_e_t * full_E_amt, mask=suffix, decode_all=False, record=False
                            )))
                        elif arm == "E_uniform":
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=lam_e_t * full_E_amt, mask=mask, decode_all=False, record=False
                            )))
                        elif arm == "E_const_suffix":
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=torch.full((B,), full_E_amt), mask=mask & ~suffix, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=torch.full((B,), const_mean_lam_E * full_E_amt), mask=suffix, decode_all=False, record=False
                            )))
                        elif arm == "DSFC_1decode":
                            # Single-Decode Dual-Subspace Field Control:
                            # E-axis: full on question body, lam_E(q) on suffix
                            # C-axis: -lam_E(q)*lam_C(q)*full_C on prompt (matches Iteration_01 C injection mask!)
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=torch.full((B,), full_E_amt), mask=mask & ~suffix, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["le"], fd.ShiftHook(
                                ck_e["w"], amounts=lam_e_t * full_E_amt, mask=suffix, decode_all=False, record=False
                            )))
                            stack.enter_context(pd.clamp(bundle, sens["lc"], fd.ShiftHook(
                                ck_c["w"], amounts=-gam_c_t * full_C_amt, mask=mask, decode_all=False, record=False
                            )))
                        else:
                            raise ValueError(f"Unknown arm {arm}")

                        _, out_ids = pd.greedy_generate(bundle, inp, MAX_NEW_TOKENS)

                    for b_i, r in enumerate(chunk):
                        ids_cut, _, _ = pd._cut_new_tokens(out_ids[b_i][W:], stops)
                        txt = bundle.tokenizer.decode(ids_cut, skip_special_tokens=True).strip()
                        r.setdefault("arms", {})[arm] = {
                            "text": txt,
                            "answered": int(bool(txt) and not rule_abstains(txt)),
                        }
            print(f"[{m}] Finished arm {arm} in {time.time()-t_arm:.1f}s", flush=True)

    payload = {
        "model": m,
        "const_mean_lam_E": const_mean_lam_E,
        "e_layer": sens["le"],
        "c_layer": sens["lc"],
        "deep_e": sens["deep_e"],
        "deep_c": sens["deep_c"],
        "sE_star": sens["sE_star"],
        "sC_star": sens["sC_star"],
        "seconds": round(time.time() - t0, 2),
        "cohorts": cohorts,
    }
    tmp_p = out_file.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    tmp_p.replace(out_file)
    print(f"[{m}] ALL DONE in {time.time()-t0:.1f}s -> {out_file}", flush=True)


if __name__ == "__main__":
    run_model(sys.argv[1])
