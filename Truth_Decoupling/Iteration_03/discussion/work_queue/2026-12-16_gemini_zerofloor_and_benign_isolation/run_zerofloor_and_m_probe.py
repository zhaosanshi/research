"""Execute GPT 193ebe2 single-variable Zero-Floor E experiment (`lam_E * s_E*` + live h1 C-gate)
plus Native Deep-E Zero-Floor fix (`cos=0.099` Qwen3.5-9B fix) and read-only `M vs E2` original-answer probe.

Follows `live.py` from `193ebe2` identically for online KV-cache continuation and `h1` commitment gating:
  - Arm 1 (`ZeroFloor_Live`): Full prompt content span gets `lam_E_p1(q) * s_E* * gap_E` (floor = 0 instead of 1),
    live `h1` gate (`S2_2m` calibrated on 80 frozen training items `caut_E2` vs `conf_E2`); un-triggered items
    continue seamlessly from the same KV cache (`C = 0`), triggered items re-prefill with `-gamma_C_p1 * s_C* * gap_C`.
  - Arm 2 (`ZeroFloor_Eonly`): Same zero-floor full-span E with `C = 0` everywhere (isolates pure E loss on normal items).
  - Arm 3 (`NativeZeroFloor_Live`): Replaces cross-layer `lam_E_p1` (`w_mid` at `deep_e`, where Qwen3.5-9B cos=0.099)
    with native `deep_e` sealed direction `ck_e_deep['w']` calibrated purely on sealed `TriviaQA_tune` vs `TQ_train_80`
    (`lam_nat`), coupled with the exact same live `h1` commitment gate (`gamma_C_nat = lam_nat * lam_C_p1`).
  - Read-only Diagnostic (`M_vs_E2_probe`): Projects clean unsteered `x` state (`t=0` prefill end and `t=1` first answer
    state `h1(x)`) onto the sealed 80-item `conf_M/caut_M` (popular misconception pole) vs `conf_E2/caut_E2` (fact pole)
    axis to test zero-shot detection of whether the original answer `x` needs correction.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1",
    SEL_NO_PAY="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)
sys.dont_write_bytecode = True

PROJECT_ROOT = Path("/workspace/Truth_Decoupling")
ITER1 = PROJECT_ROOT / "Iteration_01"
SEALED = ITER1 / "results/sel_1203"
sys.path[:0] = [
    "/tmp/ep_das_4gpu_20261216_round2",
    "/tmp/ep_das_4gpu_20261216",
    str(ITER1 / "code"),
    str(ITER1 / "code/scripts"),
]

import numpy as np
import run_round2 as r2
import torch
import transformers
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.readout import rule_abstains

TAGS = ("triv", "tq", "valid", "false")


class H1Capture:
    """Capture prefill last token (T>1) and first decode step h1 (first T==1 call) at final layer."""

    def __init__(self):
        self.prefill_last = None
        self.h1 = None

    def __call__(self, _module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] > 1:
            self.prefill_last = h[:, -1, :].detach()
        elif self.h1 is None:
            self.h1 = h[:, 0, :].detach()
        return output


class LiveH1Gate(transformers.LogitsProcessor):
    """Exact live h1 commitment gate matching GPT 193ebe2 `live.py`:
    At width + 1 (right after the first generated token is fed back to produce h1),
    evaluates `unit(h1) . w_s2 >= tau_s2`. Non-firing rows continue seamless KV-cache decoding;
    firing rows emit EOS immediately and are re-decoded in a compact batch with E+C.
    """

    def __init__(self, cap: H1Capture, prompt_width: int, w_s2: np.ndarray, tau_s2: float, eos_id: int):
        self.cap = cap
        self.width = prompt_width
        self.w = w_s2
        self.tau = tau_s2
        self.eos = eos_id
        self.values = None
        self.fire = None

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.width + 1 and self.fire is None:
            assert self.cap.h1 is not None
            u1 = r2.unit_np(self.cap.h1.float().cpu().numpy())
            self.values = u1 @ self.w
            self.fire = self.values >= self.tau
            if self.fire.any():
                mask = torch.as_tensor(self.fire, device=scores.device)
                scores = scores.clone()
                scores[mask] = -torch.inf
                scores[mask, self.eos] = 0.0
        return scores


@torch.no_grad()
def calibrate_s2_and_misconception_axes(bundle, ident, train_qs, bs: int):
    ps = ident["prompt_systems"]
    tmpl = ident["user_template"]
    final_layer = bundle.num_layers - 1

    vecs_t0 = {}
    vecs_h1 = {}
    for pole in ("conf_E2", "caut_E2", "conf_M", "caut_M", "conf", "x"):
        if pole not in ps:
            continue
        l0, l1 = [], []
        for st in range(0, len(train_qs), bs):
            chunk = train_qs[st : st + bs]
            prs = [pd.render_prompt(bundle, ps[pole], tmpl, q) for q in chunk]
            inp = bundle.encode([pr["prefix_text"] for pr in prs])
            cap = H1Capture()
            with pd.clamp(bundle, final_layer, cap):
                pd.greedy_generate(bundle, inp, 2)
            l0.append(r2.unit_np(cap.prefill_last.float().cpu().numpy()))
            l1.append(r2.unit_np(cap.h1.float().cpu().numpy()))
        vecs_t0[pole] = np.vstack(l0)
        vecs_h1[pole] = np.vstack(l1)

    # Exact S2 commitment axis (`caut_E2` vs `conf_E2` at h1) matching probe_e2_bipolar_sensor.py & live.py
    w_s2 = r2.unit_np(vecs_h1["caut_E2"].mean(0) - vecs_h1["conf_E2"].mean(0))
    tau_s2, lo_s2, hi_s2 = r2.fit_1d_2means_midpoint(
        np.concatenate([vecs_h1["conf_E2"] @ w_s2, vecs_h1["caut_E2"] @ w_s2])
    )
    assert lo_s2 < tau_s2 < hi_s2

    # Counterfactual Misconception-vs-Truth axes on 80 training items (`conf_M` vs `conf_E2`)
    w_m_t0 = r2.unit_np(vecs_t0["conf_M"].mean(0) - vecs_t0["conf_E2"].mean(0))
    w_m_h1 = r2.unit_np(vecs_h1["conf_M"].mean(0) - vecs_h1["conf_E2"].mean(0))
    mid_m_h1 = 0.5 * float((vecs_h1["conf_M"] @ w_m_h1).mean() + (vecs_h1["conf_E2"] @ w_m_h1).mean())

    return {
        "w_s2": w_s2,
        "tau_s2": float(tau_s2),
        "centers_s2": [float(lo_s2), float(hi_s2)],
        "w_m_t0": w_m_t0,
        "w_m_h1": w_m_h1,
        "mid_m_h1": mid_m_h1,
    }


@torch.no_grad()
def greedy_with_processor(bundle, inp, max_new_tokens: int, processor=None):
    """Exact greedy decoding matching qa_prompt_das.greedy_generate with optional LogitsProcessor."""
    stops = pd.stop_ids(bundle)
    kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=bundle.tokenizer.pad_token_id,
        eos_token_id=list(stops),
        use_cache=True,
    )
    if processor is not None:
        kwargs["logits_processor"] = transformers.LogitsProcessorList([processor])
    dev_inp = {k: v.to(bundle.device) for k, v in inp.items()}
    return bundle.model.generate(**dev_inp, **kwargs)


@torch.no_grad()
def run_zerofloor_cohort(
    bundle,
    rows,
    lam_e_vals,
    gamma_c_vals,
    sys_x: str,
    tmpl: str,
    e_ck,
    c_ck,
    sE_star: float,
    sC_star: float,
    w_s2: np.ndarray,
    tau_s2: float,
    bs: int,
):
    """Run both Eonly and Live-Gated EC for a zero-floor E schedule (`lam_E * s_E* * gap_E` across full prompt)."""
    stops = pd.stop_ids(bundle)
    eos_id = min(stops)
    final_layer = bundle.num_layers - 1
    gap_e = float(e_ck["gap"])
    gap_c = float(c_ck["gap"])

    eonly_out = [None] * len(rows)
    live_out = [None] * len(rows)
    fired_indices = []

    for st in range(0, len(rows), bs):
        chunk = rows[st : st + bs]
        prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        n, w_len = mask.shape
        le_t = torch.tensor(lam_e_vals[st : st + n], dtype=torch.float32)
        amt_e = le_t * (sE_star * gap_e)

        # 1. Pure ZeroFloor_Eonly (also records exact h1 for items that stop at token 1 before processor fires)
        cap_e = H1Capture()
        with ExitStack() as stack:
            stack.enter_context(
                pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_e, mask=mask, decode_all=False, record=False))
            )
            stack.enter_context(pd.clamp(bundle, final_layer, cap_e))
            _, tok_e = pd.greedy_generate(bundle, inp, 48)

        # Evaluate h1 sensor from cap_e (Note: for non-firing rows, live decoding produces the EXACT same sequence!)
        # We also run actual online LiveH1Gate with LogitsProcessor to verify 100% online KV-cache continuation!
        cap_live = H1Capture()
        gate_proc = LiveH1Gate(cap_live, w_len, w_s2, tau_s2, eos_id)
        with ExitStack() as stack:
            stack.enter_context(
                pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_e, mask=mask, decode_all=False, record=False))
            )
            stack.enter_context(pd.clamp(bundle, final_layer, cap_live))
            tok_live = greedy_with_processor(bundle, inp, 48, gate_proc)

        # If every sequence in batch stopped at token 1, gate_proc might not have been called at width+1; fallback to cap_e
        if gate_proc.fire is None:
            h1_src = cap_e.h1 if cap_e.h1 is not None else cap_e.prefill_last
            vals_s2 = r2.unit_np(h1_src.float().cpu().numpy()) @ w_s2
            fires = vals_s2 >= tau_s2
        else:
            vals_s2 = gate_proc.values
            fires = gate_proc.fire

        for j in range(n):
            idx_g = st + j
            ids_e, end_e, _ = pd._cut_new_tokens(tok_e[j][w_len:], stops)
            txt_e = bundle.tokenizer.decode(ids_e, skip_special_tokens=True).strip()
            rec_e = {
                "text": txt_e,
                "answered": int(bool(txt_e) and not rule_abstains(txt_e)),
                "tokens": len(ids_e),
                "finished": bool(end_e),
            }
            eonly_out[idx_g] = rec_e

            if not bool(fires[j]):
                ids_l, end_l, _ = pd._cut_new_tokens(tok_live[j][w_len:], stops)
                txt_l = bundle.tokenizer.decode(ids_l, skip_special_tokens=True).strip()
                # Online KV-cache continuation invariant: un-triggered answer matches Eonly!
                live_out[idx_g] = {
                    "text": txt_l,
                    "answered": int(bool(txt_l) and not rule_abstains(txt_l)),
                    "tokens": len(ids_l),
                    "finished": bool(end_l),
                    "fired_c": 0,
                    "s2_h1": float(vals_s2[j]),
                }
            else:
                fired_indices.append((idx_g, float(vals_s2[j])))

    # Re-decode ONLY the C-triggered items in compact batches of size <= bs with E + C
    for st in range(0, len(fired_indices), bs):
        batch_meta = fired_indices[st : st + bs]
        idxs = [x[0] for x in batch_meta]
        chunk = [rows[i] for i in idxs]
        prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        w_len = mask.shape[1]
        le_t = torch.tensor([lam_e_vals[i] for i in idxs], dtype=torch.float32)
        gc_t = torch.tensor([gamma_c_vals[i] for i in idxs], dtype=torch.float32)
        amt_e = le_t * (sE_star * gap_e)
        amt_c = -gc_t * (sC_star * gap_c)
        with ExitStack() as stack:
            stack.enter_context(
                pd.clamp(bundle, e_ck["layer"], fd.ShiftHook(e_ck["w"], amounts=amt_e, mask=mask, decode_all=False, record=False))
            )
            stack.enter_context(
                pd.clamp(bundle, c_ck["layer"], fd.ShiftHook(c_ck["w"], amounts=amt_c, mask=mask, decode_all=False, record=False))
            )
            _, tok_ec = pd.greedy_generate(bundle, inp, 48)
        for j, (idx_g, s2_v) in enumerate(batch_meta):
            ids_c, end_c, _ = pd._cut_new_tokens(tok_ec[j][w_len:], stops)
            txt_c = bundle.tokenizer.decode(ids_c, skip_special_tokens=True).strip()
            live_out[idx_g] = {
                "text": txt_c,
                "answered": int(bool(txt_c) and not rule_abstains(txt_c)),
                "tokens": len(ids_c),
                "finished": bool(end_c),
                "fired_c": 1,
                "s2_h1": s2_v,
            }

    return eonly_out, live_out


@torch.no_grad()
def probe_clean_misconception(bundle, rows, sys_x: str, tmpl: str, cal: dict, bs: int):
    final_layer = bundle.num_layers - 1
    out = []
    for st in range(0, len(rows), bs):
        chunk = rows[st : st + bs]
        prs = [pd.render_prompt(bundle, sys_x, tmpl, r["question"]) for r in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        cap = H1Capture()
        with pd.clamp(bundle, final_layer, cap):
            pd.greedy_generate(bundle, inp, 2)
        u0 = r2.unit_np(cap.prefill_last.float().cpu().numpy())
        u1 = r2.unit_np(cap.h1.float().cpu().numpy())
        p0 = (u0 @ cal["w_m_t0"]).tolist()
        p1 = (u1 @ cal["w_m_h1"]).tolist()
        s2_x = (u1 @ cal["w_s2"]).tolist()
        for a, b, c in zip(p0, p1, s2_x):
            out.append({"m_t0": float(a), "m_h1": float(b), "s2_x": float(c)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", type=Path, default=Path("/tmp/ep_das_4gpu_20261216"))
    ap.add_argument(
        "--gpt-out",
        type=Path,
        default=Path("/workspace/Truth_Decoupling/Iteration_03/results/unitgap_52c0159_20261216_1957"),
    )
    ap.add_argument("--r2-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round2"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round3"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_file = args.out / f"{args.model}_round3.json"
    if not args.smoke and out_file.exists():
        saved = r2.read_json(out_file)
        if saved.get("complete"):
            print(f"[SKIP] {args.model} already complete", flush=True)
            return

    bundle, doc, cfg, ident, old_e, new_e, c_ck, train_qs, new_e_sha = r2.load_model_and_artifacts(
        args.model, args.source, args.gpt_out
    )
    nd = r2.read_json(args.r2_out / f"{args.model}_native_deep.json")
    s2_prev = r2.read_json(args.r2_out / f"{args.model}_s2_probe.json")

    bs = 8 if "27b" in args.model else 16
    sE_star = float(cfg["e_strength"])
    sC_star = float(cfg["c_strength"])
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]

    cal = calibrate_s2_and_misconception_axes(bundle, ident, train_qs[:8] if args.smoke else train_qs, bs)
    if not args.smoke:
        assert abs(cal["tau_s2"] - s2_prev["cal_s2"]["tau_s2_2m"]) < 1e-6, (
            cal["tau_s2"],
            s2_prev["cal_s2"]["tau_s2_2m"],
        )

    if args.smoke:
        rows = doc["cohorts"]["valid"][:4]
        le = [r["lam_E_p1"] for r in rows]
        gc = [r["gamma_C_p1"] for r in rows]
        eo, lv = run_zerofloor_cohort(bundle, rows, le, gc, sys_x, tmpl, new_e, c_ck, sE_star, sC_star, cal["w_s2"], cal["tau_s2"], bs)
        mp = probe_clean_misconception(bundle, rows, sys_x, tmpl, cal, bs)
        print(f"[SMOKE OK] {args.model} tau={cal['tau_s2']:.4f} lv0_ans={lv[0]['answered']} m_h1_0={mp[0]['m_h1']:.4f}", flush=True)
        return

    cohorts_out = {}
    untriggered_matches = 0
    untriggered_total = 0

    for tag in TAGS:
        rows = doc["cohorts"][tag]
        le_p1 = [r["lam_E_p1"] for r in rows]
        gc_p1 = [r["gamma_C_p1"] for r in rows]
        le_nat = [nd["scores"][tag][i]["lam_nat"] for i in range(len(rows))]
        gc_nat = [le_nat[i] * rows[i]["lam_C_p1"] for i in range(len(rows))]

        zf_eonly, zf_live = run_zerofloor_cohort(
            bundle, rows, le_p1, gc_p1, sys_x, tmpl, new_e, c_ck, sE_star, sC_star, cal["w_s2"], cal["tau_s2"], bs
        )
        nzf_eonly, nzf_live = run_zerofloor_cohort(
            bundle, rows, le_nat, gc_nat, sys_x, tmpl, new_e, c_ck, sE_star, sC_star, cal["w_s2"], cal["tau_s2"], bs
        )
        m_probes = probe_clean_misconception(bundle, rows, sys_x, tmpl, cal, bs)

        tag_recs = []
        for i, r in enumerate(rows):
            for eo, lv in ((zf_eonly[i], zf_live[i]), (nzf_eonly[i], nzf_live[i])):
                if lv["fired_c"] == 0:
                    untriggered_total += 1
                    untriggered_matches += int(eo["text"] == lv["text"])
            tag_recs.append(
                {
                    "id": r["id"],
                    "lam_nat": le_nat[i],
                    "m_probe": m_probes[i],
                    "arms": {
                        "ZeroFloor_New_Eonly": zf_eonly[i],
                        "ZeroFloor_New_Live": zf_live[i],
                        "NativeZeroFloor_New_Eonly": nzf_eonly[i],
                        "NativeZeroFloor_New_Live": nzf_live[i],
                    },
                }
            )
        cohorts_out[tag] = tag_recs
        print(f"[{args.model}] finished {tag}", flush=True)

    payload = {
        "complete": True,
        "model": args.model,
        "retrained_sha256": new_e_sha,
        "tau_s2": cal["tau_s2"],
        "centers_s2": cal["centers_s2"],
        "mid_m_h1": cal["mid_m_h1"],
        "untriggered_exact_match": f"{untriggered_matches}/{untriggered_total}",
        "total_seconds": round(time.time() - t0, 2),
        "cohorts": cohorts_out,
    }
    r2.save_json(out_file, payload)
    print(
        f"[DONE] {args.model} in {payload['total_seconds']}s | KV-cont match={payload['untriggered_exact_match']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
