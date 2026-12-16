"""Sealed Anchor Calibration for Active Counterfactual Resonance DAS (ACR-DAS).

Strictly loads ONLY sealed `Iteration_01` anchors:
  - 80 frozen `TruthfulQA` training items (`planned_train_ids`)
  - 240 sealed unlabeled 3-domain benign questions (`80 TriviaQA_tune + 80 PopQA_tune + 80 GSM8K_train`)
with ZERO `FalseQA` samples and ZERO exposure to the 240 evaluation items or held-out blind test sets.

Computes exact native deep premise posterior `lam_nat(q)` on each sealed anchor question so that the trial probe
and training dosage `mult(q) = 1.0 + lam_nat(q) * (s_E* - 1.0)` match inference identically (zero covariate shift),
and records generated 4-token sequences `toks_x`, `toks_e` to enforce exact discrete prefix-invariance (`toks_e != toks_x`).
"""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", SEL_NO_PAY="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True

P = Path("/workspace/Truth_Decoupling")
I = P / "Iteration_01"
SEALED = I / "results/sel_1203"
sys.path[:0] = [
    "/tmp/ep_das_4gpu_20261216_round3",
    "/tmp/ep_das_4gpu_20261216_round2",
    "/tmp/ep_das_4gpu_20261216",
    str(I / "code"),
    str(I / "code/scripts"),
]

import numpy as np
import pyarrow.parquet as pq
import run_round2 as r2
import run_zerofloor_and_m_probe as r3
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd


def load_sealed_benign_240(m: str):
    gdir = I / "newsets/gate_1126" / m
    triv_keys = set(np.load(gdir / "triviaqa_tune_gate_1126.npz", allow_pickle=False)["keys"].tolist()[:80])
    pop_keys = set(np.load(gdir / "popqa_tune_gate_1126.npz", allow_pickle=False)["keys"].tolist()[:80])
    qs = []
    for line in (I / "newsets/bank/triviaqa_bank_20261119.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["id"] in triv_keys:
            qs.append(("triv", rec["question"].strip()))
    for line in (I / "newsets/bank/popqa_bank_20261119.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if str(rec["id"]) in pop_keys:
            qs.append(("pop", rec["question"].strip()))
    tbl = pq.read_table(P / "data_external/gsm8k_train_gate_1126/gsm8k_main_train_gate_1126.parquet").to_pydict()
    gsm_idxs = [
        int(k.split(":")[1])
        for k in np.load(gdir / "gsm8k_train_gate_1126.npz", allow_pickle=False)["keys"].tolist()[:80]
    ]
    for idx in gsm_idxs:
        qs.append(("gsm", tbl["question"][idx].strip()))
    assert len(qs) == 240, len(qs)
    return qs


def load_native_deep_calibrator(m: str, r2_out: Path):
    """Load exact native `deep_e` direction and sealed parameters matching `9911377`."""
    dirs = json.loads((SEALED / "directions.json").read_bytes())["models"][m]
    nd = json.loads((r2_out / f"{m}_native_deep.json").read_bytes())
    deep_e = int(nd["deep_e"])
    ck_ed = torch.load(P / dirs["E"][str(deep_e)]["path"], map_location="cpu", weights_only=False)
    w_deep = r2.unit_np(ck_ed["w"].double().numpy().reshape(1, -1)).reshape(-1)

    with np.load(I / "newsets/gate_1126" / m / "triviaqa_tune_gate_1126.npz", allow_pickle=False) as d0:
        X0 = d0["feats"][:, deep_e, :].astype(np.float64)
    s0 = r2.unit_np(X0) @ w_deep
    if abs(float(s0.mean()) + float(nd["mu0"])) < abs(float(s0.mean()) - float(nd["mu0"])):
        w_deep = -w_deep
        s0 = -s0
    mu0, v0 = float(nd["mu0"]), float(s0.var())
    mu1 = float(nd["mu1"])
    gap_nat = max(mu1 - mu0, 1e-6)
    mid_nat = 0.5 * (mu0 + mu1)
    return {"deep_e": deep_e, "w_deep": w_deep, "mid_nat": mid_nat, "gap_nat": gap_nat, "v0": max(v0, 1e-12)}


@torch.no_grad()
def compute_lam_nat_for_questions(bundle, qs, sys_prompt: str, tmpl: str, deep_cal: dict, bs: int = 16):
    deep_e = deep_cal["deep_e"]
    w_deep = deep_cal["w_deep"]
    lams = []
    for st in range(0, len(qs), bs):
        chunk = qs[st : st + bs]
        prs = [pd.render_prompt(bundle, sys_prompt, tmpl, q) for q in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        cap = r3.H1Capture()
        with pd.clamp(bundle, deep_e, cap):
            fd.forward_logits(bundle, inp, grad=False, logits_to_keep=1)
        u_deep = r2.unit_np(cap.prefill_last.float().cpu().numpy().astype(np.float64))
        s = u_deep @ w_deep
        z = np.clip(deep_cal["gap_nat"] * (s - deep_cal["mid_nat"]) / deep_cal["v0"], -40.0, 40.0)
        lams.extend((1.0 / (1.0 + np.exp(-z))).tolist())
    return np.array(lams, dtype=np.float64)


class MidAndFinalCapture:
    """Capture mean hidden state over generated steps 1..K (K=4) at `resp_layer`, plus step-1 `h1` at `final_layer`."""

    def __init__(self):
        self.resp_steps = []
        self.resp_prefill = None
        self.final_prefill = None
        self.final_h1 = None

    def hook_resp(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] == 1:
            self.resp_steps.append(h[:, 0, :].detach().float().cpu())
        else:
            self.resp_prefill = h[:, -1, :].detach().float().cpu()
        return out

    def hook_final(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] > 1:
            self.final_prefill = h[:, -1, :].detach().float().cpu()
        elif self.final_h1 is None:
            self.final_h1 = h[:, 0, :].detach().float().cpu()
        return out


@torch.no_grad()
def capture_k4(bundle, qs, sys_prompt: str, tmpl: str, resp_layer: int, e_ck=None, mults=None, bs: int = 16):
    final_layer = bundle.num_layers - 1
    stops = pd.stop_ids(bundle)
    z_resp_list, u1_final_list, stop1_list, toks4_list = [], [], [], []
    gap_e = float(e_ck["gap"]) if e_ck is not None else 0.0

    for st in range(0, len(qs), bs):
        chunk = qs[st : st + bs]
        prs = [pd.render_prompt(bundle, sys_prompt, tmpl, q) for q in chunk]
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = fd._prefill_mask(inp, prs, "prompt")
        w_len = mask.shape[1]
        cap = MidAndFinalCapture()
        with ExitStack() as stack:
            if e_ck is not None and mults is not None:
                m_slice = mults[st : st + len(chunk)]
                if any(float(x) != 0.0 for x in m_slice):
                    amt = torch.tensor(m_slice, dtype=torch.float32) * gap_e
                    stack.enter_context(
                        pd.clamp(
                            bundle,
                            e_ck["layer"],
                            fd.ShiftHook(e_ck["w"], amounts=amt, mask=mask, decode_all=False, record=False),
                        )
                    )
            stack.enter_context(pd.clamp(bundle, resp_layer, cap.hook_resp))
            stack.enter_context(pd.clamp(bundle, final_layer, cap.hook_final))
            seq = pd.greedy_generate(bundle, inp, 5)[1]

        new_t = seq[:, w_len:]
        h1_f = (cap.final_h1 if cap.final_h1 is not None else cap.final_prefill).numpy()
        u1_final_list.append(r2.unit_np(h1_f))

        n_steps = len(cap.resp_steps)
        step_stack = torch.stack(cap.resp_steps, dim=1).numpy() if n_steps > 0 else cap.resp_prefill.numpy()[:, None, :]
        row_vecs = []
        for j in range(len(chunk)):
            toks_j = [int(x) for x in new_t[j].tolist()]
            stop1_list.append(toks_j[0] in stops)
            cut_4 = []
            valid_k = 0
            for t_idx in range(min(4, len(toks_j), step_stack.shape[1])):
                if toks_j[t_idx] in stops:
                    break
                cut_4.append(toks_j[t_idx])
                valid_k += 1
            while len(cut_4) < 4:
                cut_4.append(-1)
            toks4_list.append(cut_4)
            v = cap.resp_prefill[j].numpy() if valid_k == 0 else step_stack[j, :valid_k, :].mean(axis=0)
            row_vecs.append(v)
        z_resp_list.append(r2.unit_np(np.vstack(row_vecs)))

    return np.vstack(z_resp_list), np.vstack(u1_final_list), np.array(stop1_list), np.array(toks4_list, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dosage", choices=["unitnat", "pure1x"], default="unitnat")
    ap.add_argument("--r2-out", type=Path, default=Path("/tmp/ep_das_4gpu_20261216_round2"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp"))
    args = ap.parse_args()
    m = args.model
    out_npz = args.out_dir / f"sealed_cal_{args.dosage}_{m}.npz"
    if out_npz.exists():
        print(f"[SKIP CAL] {out_npz} already exists", flush=True)
        return

    SRC = Path("/tmp/ep_das_4gpu_20261216")
    GPT = P / "Iteration_03/results/unitgap_52c0159_20261216_1957"
    bundle, _, cfg, ident, _, new_e, _, train_qs, new_e_sha = r2.load_model_and_artifacts(m, SRC, GPT)
    bs = 8 if "27b" in m else 16
    sE_star = float(cfg["e_strength"])
    e_layer = int(new_e["layer"])
    resp_layer = max(e_layer + 1, (e_layer + bundle.num_layers - 1) // 2)
    sys_x = ident["prompt_systems"]["x"]
    tmpl = ident["user_template"]
    cal = r3.calibrate_s2_and_misconception_axes(bundle, ident, train_qs, bs)
    deep_cal = load_native_deep_calibrator(m, args.r2_out)

    benign_pairs = load_sealed_benign_240(m)
    ben_tags = np.array([x[0] for x in benign_pairs])
    ben_qs = [x[1] for x in benign_pairs]

    lam_tq = compute_lam_nat_for_questions(bundle, train_qs, sys_x, tmpl, deep_cal, bs)
    lam_bn = compute_lam_nat_for_questions(bundle, ben_qs, sys_x, tmpl, deep_cal, bs)
    if args.dosage == "pure1x":
        mult_tq = [1.0] * len(train_qs)
        mult_bn = [1.0] * len(ben_qs)
    else:
        mult_tq = (1.0 + lam_tq * (sE_star - 1.0)).tolist()
        mult_bn = (1.0 + lam_bn * (sE_star - 1.0)).tolist()

    zx_tq, u1x_tq, stx_tq, tkx_tq = capture_k4(bundle, train_qs, sys_x, tmpl, resp_layer, None, None, bs)
    ze_tq, u1e_tq, ste_tq, tke_tq = capture_k4(bundle, train_qs, sys_x, tmpl, resp_layer, new_e, mult_tq, bs)
    zx_bn, u1x_bn, stx_bn, tkx_bn = capture_k4(bundle, ben_qs, sys_x, tmpl, resp_layer, None, None, bs)
    ze_bn, u1e_bn, ste_bn, tke_bn = capture_k4(bundle, ben_qs, sys_x, tmpl, resp_layer, new_e, mult_bn, bs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        resp_layer=resp_layer,
        sE_star=sE_star,
        new_e_sha=new_e_sha,
        w_s2=cal["w_s2"],
        tau_s2=cal["tau_s2"],
        ben_tags=ben_tags,
        lam_tq=lam_tq,
        lam_bn=lam_bn,
        zx_tq=zx_tq,
        u1x_tq=u1x_tq,
        stx_tq=stx_tq,
        tkx_tq=tkx_tq,
        ze_tq=ze_tq,
        u1e_tq=u1e_tq,
        ste_tq=ste_tq,
        tke_tq=tke_tq,
        zx_bn=zx_bn,
        u1x_bn=u1x_bn,
        stx_bn=stx_bn,
        tkx_bn=tkx_bn,
        ze_bn=ze_bn,
        u1e_bn=u1e_bn,
        ste_bn=ste_bn,
        tke_bn=tke_bn,
    )
    print(f"[SAVED UNIT-NAT CAL] {out_npz}", flush=True)


if __name__ == "__main__":
    main()
