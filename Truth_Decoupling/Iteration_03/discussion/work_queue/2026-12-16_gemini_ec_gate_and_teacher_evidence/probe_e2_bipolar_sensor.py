"""Time-matched counterfactual commitment sensor (`caut_E2` vs `conf_E2` at t=1..2 final layer).

Uses the exact second pair `['caut_E2', 'conf_E2']` from C's sealed training contract (`plus_minus`) on the 80 frozen
training items at decode steps t=1..2 (final layer), matching both the E2 epistemic context and the t=1..2 read time.
Zero new generations, zero test-set exposure, zero regexes, and zero judge API calls.
"""

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", SEL_NO_PAY="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import run_round2 as R2
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd


@torch.no_grad()
def capture_t12_final(bundle, questions, sys_prompt, tmpl, batch_size, e_ck=None, sE_star=1.0, e_mode="none"):
    final_layer = bundle.num_layers - 1
    stops = set(pd.stop_ids(bundle))
    vecs = []
    for start in range(0, len(questions), batch_size):
        chunk = questions[start : start + batch_size]
        q_texts = [q if isinstance(q, str) else q["question"] for q in chunk]
        prs = [pd.render_prompt(bundle, sys_prompt, tmpl, qt) for qt in q_texts]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        n, w_len = mask.shape
        last = torch.zeros_like(mask, dtype=torch.bool)
        last[:, -1] = True
        body = mask & ~last
        cap = R2.ProbeCaptureHook()
        with ExitStack() as stack:
            if e_mode != "none":
                le = torch.tensor([r["lam_E_p1"] for r in chunk], dtype=torch.float32)
                gap_e = float(e_ck["gap"])
                full_e = sE_star * gap_e
                if e_mode == "split_full":
                    stack.enter_context(
                        pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=torch.full((n,), full_e), mask=body, decode_all=False, record=False))
                    )
                    stack.enter_context(
                        pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=le * full_e, mask=last, decode_all=False, record=False))
                    )
                elif e_mode == "split_unit":
                    stack.enter_context(
                        pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=(1.0 + le * (sE_star - 1.0)) * gap_e, mask=body, decode_all=False, record=False))
                    )
                    stack.enter_context(
                        pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=le * full_e, mask=last, decode_all=False, record=False))
                    )
                elif e_mode == "fullspan_unit":
                    stack.enter_context(
                        pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=(1.0 + le * (sE_star - 1.0)) * gap_e, mask=mask, decode_all=False, record=False))
                    )
            stack.enter_context(pd.clamp(bundle, final_layer, cap))
            _, tokens = pd.greedy_generate(bundle, inp, 2)
        u1 = R2.unit_np(cap.decode_steps[0])
        u2 = R2.unit_np(cap.decode_steps[1]) if len(cap.decode_steps) > 1 else u1
        for j in range(n):
            t1 = int(tokens[j, w_len].item())
            if t1 in stops or len(cap.decode_steps) == 1:
                vecs.append(u1[j])
            else:
                vecs.append(R2.unit_np(0.5 * (u1[j] + u2[j])))
    return np.vstack(vecs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", type=Path, default=Path("/tmp/ep_das_4gpu_20261216"))
    ap.add_argument(
        "--gpt-out",
        type=Path,
        default=Path("/workspace/Truth_Decoupling/Iteration_03/results/unitgap_52c0159_20261216_1957"),
    )
    ap.add_argument("--out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round2"))
    args = ap.parse_args()

    bundle, doc, cfg, ident, old_e, new_e, c_ck, train_qs, _ = R2.load_model_and_artifacts(args.model, args.source, args.gpt_out)
    bs = 8 if "27b" in args.model else 16
    sE_star = float(cfg["e_strength"])
    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]

    u_conf_e2 = capture_t12_final(bundle, train_qs, ps["conf_E2"], tmpl, bs)
    u_caut_e2 = capture_t12_final(bundle, train_qs, ps["caut_E2"], tmpl, bs)
    axis_s2 = R2.unit_np(u_caut_e2.mean(axis=0) - u_conf_e2.mean(axis=0))
    p_conf = u_conf_e2 @ axis_s2
    p_caut = u_caut_e2 @ axis_s2
    tau_mid = 0.5 * (float(p_conf.mean()) + float(p_caut.mean()))
    tau_2m, c_lo, c_hi = R2.fit_1d_2means_midpoint(np.concatenate([p_conf, p_caut]))

    bases = [
        ("A_Eonly", old_e, "split_full"),
        ("UnitGap_Eonly", old_e, "split_unit"),
        ("FullSpan_OldUnit_Eonly", old_e, "fullspan_unit"),
        ("B_Full_Eonly", new_e, "split_full"),
        ("B_UnitGap_Eonly", new_e, "split_unit"),
        ("FullSpan_NewUnit_Eonly", new_e, "fullspan_unit"),
    ]
    out_probes = {tag: [{} for _ in range(60)] for tag in R2.TAGS}
    for bname, e_use, emode in bases:
        for tag in R2.TAGS:
            vecs = capture_t12_final(bundle, doc["cohorts"][tag], ps["x"], tmpl, bs, e_use, sE_star, emode)
            scores = (vecs @ axis_s2).tolist()
            for i, sc in enumerate(scores):
                out_probes[tag][i][bname] = float(sc)

    R2.save_json(
        args.out / f"{args.model}_s2_probe.json",
        {
            "model": args.model,
            "cal_s2": {
                "conf_e2_mean": float(p_conf.mean()),
                "caut_e2_mean": float(p_caut.mean()),
                "tau_s2_mid": tau_mid,
                "tau_s2_2m": tau_2m,
                "centers_2m": [c_lo, c_hi],
            },
            "s2": out_probes,
        },
    )
    print(f"[S2 DONE] {args.model} tau_mid={tau_mid:.4f} tau_2m={tau_2m:.4f} centers={[round(c_lo,4), round(c_hi,4)]}", flush=True)


if __name__ == "__main__":
    main()
