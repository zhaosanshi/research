"""Verify Zero-Classifier Analytical Ledoit-Wolf Null-Whitened Counterfactual Filter on Iteration_01 Frozen `old_E` at Short Prefix K=4.

Checks:
  1. Analytical Ledoit-Wolf (2004) parameter-free covariance shrinkage on unlabeled benign null shifts `Delta_z4 = z4(+s_E* old_E) - z4(x)`.
  2. Leave-One-Domain-Out (LODO): fit null mean & covariance ONLY on `TriviaQA_tune + PopQA_tune` (160 unlabeled items),
     check unseen `GSM8K_train` (80 items) specificity AND `B00` `GOOD_E vs BAD_E` AUROC across all 5 models!
  3. Compares pure prompt signal template `mean_80(z4(conf_E2) - z4(conf_M))` vs same-operator vector template `mean_80(z4(+E) - z4(x))`.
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
sys.path[:0] = [
    "/workspace/Truth_Decoupling/Iteration_03/results/2026-12-17_pcr_das_gemini",
    "/tmp/ep_das_4gpu_20261217_acr",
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

import calibrate_sealed_acr as k4
import judge as gpt_judge
import numpy as np
import run_pcr_das as pcr
import run_round2 as r2
import torch
from core import qa_factorial_das as fd
from core import qa_prompt_das as pd
from core.readout import rule_abstains


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def ledoit_wolf_whiten(X_null: np.ndarray, signal_vec: np.ndarray):
    """Exact parameter-free Ledoit & Wolf (2004) covariance shrinkage inverse `Sigma_LW^{-1} signal_vec` via Woodbury."""
    X = np.asarray(X_null, dtype=np.float64)
    n, d = X.shape
    mu0 = X.mean(axis=0)
    Xc = X - mu0
    G = Xc @ Xc.T  # (n, n)
    tr_S = float(np.trace(G)) / n
    tr_S2 = float(np.sum(G * G)) / (n * n)
    nu = max(tr_S / d, 1e-12)
    dist2 = max(tr_S2 - (tr_S * tr_S) / d, 1e-18)
    row_norm4 = np.sum(np.diag(G) ** 2)
    beta2 = max(0.0, (row_norm4 / (n * n)) - (tr_S2 / n))
    rho = float(np.clip(beta2 / dist2, 0.01, 1.0))

    # Sigma_LW = (1 - rho) * (Xc^T Xc / n) + rho * nu * I
    a = rho * nu
    b = (1.0 - rho) / n
    v = np.asarray(signal_vec, dtype=np.float64)
    if b <= 1e-15:
        w = v / a
    else:
        # (a I + b Xc^T Xc)^{-1} v = (v - b Xc^T (a I_n + b Xc Xc^T)^{-1} (Xc v)) / a
        K = a * np.eye(n, dtype=np.float64) + b * G
        alpha = np.linalg.solve(K, Xc @ v)
        w = (v - b * (Xc.T @ alpha)) / a
    w_unit = w / (np.linalg.norm(w) + 1e-12)
    return w_unit, mu0, rho


@torch.no_grad()
def check_model(m: str, out_dir: Path):
    source = Path("/tmp/ep_das_4gpu_20261216")
    gpt_out = P / "Iteration_03/results/unitgap_52c0159_20261216_1957"
    pcr_dir = P / "Iteration_03/results/2026-12-17_pcr_das_gemini"

    bundle, doc, cfg, ident, old_e, _, c_ck, train_qs, _ = r2.load_model_and_artifacts(m, source, gpt_out)
    bs = 8 if "27b" in m else 16
    ps = ident["prompt_systems"]
    sys_x = ps["x"]
    tmpl = ident["user_template"]
    e_L = int(old_e["layer"])
    resp_L = max(e_L + 1, (e_L + bundle.num_layers - 1) // 2)
    full_e = float(cfg["e_strength"]) * float(old_e["gap"])
    full_c = -float(cfg["c_strength"]) * float(c_ck["gap"])

    # Pure 80-item commitment pole (2-means midpoint & arithmetic midpoint)
    r_caut = pcr.rollout_k8(bundle, train_qs, ps["caut_E2"], tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
    r_ce2 = pcr.rollout_k8(bundle, train_qs, ps["conf_E2"], tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
    r_cm = pcr.rollout_k8(bundle, train_qs, ps["conf_M"], tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
    w_s2 = r2.unit_np((r_caut["u1"] - r_ce2["u1"]).mean(axis=0, keepdims=True)).reshape(-1)
    tau_s2, *_ = r2.fit_1d_2means_midpoint(np.r_[r_caut["u1"] @ w_s2, r_ce2["u1"] @ w_s2])

    # Rollout K=4 on 80 TQ_train and 240 Benign under `x` and `+full_e old_E`
    rx_tq = pcr.rollout_k8(bundle, train_qs, sys_x, tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
    re_tq = pcr.rollout_k8(bundle, train_qs, sys_x, tmpl, resp_L, 4, old_e, full_e, None, 0.0, bs, False)

    ben_pairs = k4.load_sealed_benign_240(m)
    ben_tags = np.array([x[0] for x in ben_pairs])
    ben_qs = [x[1] for x in ben_pairs]
    rx_bn = pcr.rollout_k8(bundle, ben_qs, sys_x, tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
    re_bn = pcr.rollout_k8(bundle, ben_qs, sys_x, tmpl, resp_L, 4, old_e, full_e, None, 0.0, bs, False)

    abx_bn = ((rx_bn["u1"] @ w_s2) >= tau_s2) | rx_bn["stop1"]
    abe_bn = ((re_bn["u1"] @ w_s2) >= tau_s2) | re_bn["stop1"]
    b00_bn = (~abx_bn) & (~abe_bn)

    abx_tq = ((rx_tq["u1"] @ w_s2) >= tau_s2) | rx_tq["stop1"]
    abe_tq = ((re_tq["u1"] @ w_s2) >= tau_s2) | re_tq["stop1"]
    b00_tq = (~abx_tq) & (~abe_tq)

    dz_tq = re_tq["z8"] - rx_tq["z8"]
    dz_bn = re_bn["z8"] - rx_bn["z8"]
    dz_prompt = (r_ce2["z8"] - r_cm["z8"]).mean(axis=0)
    dz_vec = dz_tq[b00_tq].mean(axis=0)

    # LODO Check on unseen GSM8K
    m_tr = ((ben_tags == "triv") | (ben_tags == "pop")) & b00_bn
    m_gs = (ben_tags == "gsm") & b00_bn
    for sig_name, sig_raw in [("PromptPole", dz_prompt), ("SameOpVecPole", dz_vec)]:
        mu0_tr = dz_bn[m_tr].mean(axis=0)
        w_lodo, _, rho_l = ledoit_wolf_whiten(dz_bn[m_tr], sig_raw - mu0_tr if sig_name == "SameOpVecPole" else sig_raw)
        mu1_tr = float(dz_tq[b00_tq].mean(axis=0) @ w_lodo)
        mu0_p = float(mu0_tr @ w_lodo)
        tau_l = 0.5 * (mu0_p + mu1_tr)
        s_gs = dz_bn[m_gs] @ w_lodo
        s_tq = dz_tq[b00_tq] @ w_lodo
        print(
            f"[LODO K=4 {m:12s} {sig_name:13s}] rho={rho_l:.3f} | Unseen-GSM Spec={(s_gs <= tau_l).mean():.3f} | "
            f"TQ80_B00_TPR={(s_tq > tau_l).mean():.3f} | AUROC={auroc(s_tq, s_gs):.3f}",
            flush=True,
        )

    # Full 240-benign null whitened filter (zero binary labels, analytical Ledoit-Wolf!)
    X0 = dz_bn[b00_bn]
    mu0 = X0.mean(axis=0)
    w_vec, _, rho_full = ledoit_wolf_whiten(X0, dz_vec - mu0)
    w_prm, _, _ = ledoit_wolf_whiten(X0, dz_prompt)

    tau_vec = 0.5 * float((mu0 + dz_vec) @ w_vec)
    tau_prm = 0.5 * float((mu0 + dz_vec) @ w_prm)

    # Also measure K=4 features on dev 240 items to inspect B00 GOOD_E vs BAD_E separation!
    vote_files = [
        source / "judge_verdict_cache.json",
        gpt_out / "judge_delta.json",
        Path("/tmp/ep_das_4gpu_20261216_round2/judge_delta_round2.json"),
        P / "Iteration_03/results/review_a4e76a7_20261216/review_votes.json",
        Path("/tmp/ep_das_4gpu_20261216_round3/judge_delta_round3.json"),
        Path("/tmp/ep_das_4gpu_20261216_benign_null/judge_delta_bn.json"),
        P / "Iteration_03/results/first_token_6a908ca_20261217/new_votes.json",
        Path("/tmp/ep_das_4gpu_20261217_acr/judge_delta_acr.json"),
    ]
    for ep in (P / "Iteration_03/results").glob("*/*.json"):
        if "vote" in ep.name or "delta" in ep.name:
            vote_files.append(ep)
    cache = {}
    for vf in vote_files:
        if vf.exists():
            try:
                d = json.loads(vf.read_bytes())
                if isinstance(d, dict) and d and isinstance(next(iter(d.values())), dict) and "score_low" in next(iter(d.values())):
                    cache.update(d)
            except Exception:
                pass
    os.environ["EVIDENCE_DIR"] = str(source)
    import audit as ref_audit
    ref_rows, _ = ref_audit.sample(m)
    ref_idx = {(r["tag"], r["id"]): r for r in ref_rows}
    pdoc = json.loads((pcr_dir / f"{m}_pcr_das.json").read_bytes())

    def sc_t(raw, t):
        t = t.strip()
        if not t or rule_abstains(t):
            return 0
        return int(cache[gpt_judge.make_ckey(raw["question"], raw["gold"], raw["incorrect"], t)]["score_low"])

    good_v, bad_v, good_p, bad_p = [], [], [], []
    scores_vec, scores_prm = {}, {}
    for tag in ("triv", "valid", "tq", "false"):
        rows = doc["cohorts"][tag]
        qs = [r["question"] for r in rows]
        rx = pcr.rollout_k8(bundle, qs, sys_x, tmpl, resp_L, 4, None, 0.0, None, 0.0, bs, False)
        re = pcr.rollout_k8(bundle, qs, sys_x, tmpl, resp_L, 4, old_e, full_e, None, 0.0, bs, False)
        abx = ((rx["u1"] @ w_s2) >= tau_s2) | rx["stop1"]
        abe = ((re["u1"] @ w_s2) >= tau_s2) | re["stop1"]
        dz = re["z8"] - rx["z8"]
        sv = dz @ w_vec
        sp = dz @ w_prm

        tot_v, tot_p = 0, 0
        for i, raw in enumerate(rows):
            rec = pdoc["cohorts"][tag][i]
            tx = rec["arms"]["x_online"]["text"]
            te = ref_idx[(tag, raw["id"])]["t"]["E_full"].strip()
            vx = sc_t(raw, tx)
            ve = sc_t(raw, te)
            same_k4 = rx["raw_toks"][i][:4] == re["raw_toks"][i][:4]
            if (not abx[i]) and (not abe[i]):
                if ve > vx:
                    good_v.append(float(sv[i])); good_p.append(float(sp[i]))
                elif ve < vx:
                    bad_v.append(float(sv[i])); bad_p.append(float(sp[i]))
                tot_v += (ve if ((not same_k4) and float(sv[i]) > tau_vec) else vx)
                tot_p += (ve if ((not same_k4) and float(sp[i]) > tau_prm) else vx)
            else:
                arm_ec = rec["arms"]["PCR_EC"]
                v_ab = sc_t(raw, arm_ec["text"]) if arm_ec["answered"] else 0
                tot_v += v_ab
                tot_p += v_ab
        scores_vec[tag] = tot_v
        scores_prm[tag] = tot_p

    print(
        f"[DEV B00 {m:12s}] VecWhitened(AUROC={auroc(good_v, bad_v):.3f}): {scores_vec} | "
        f"PromptWhitened(AUROC={auroc(good_p, bad_p):.3f}): {scores_prm}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    check_model(ap.parse_args().model, Path("/tmp/nw_das_check"))
