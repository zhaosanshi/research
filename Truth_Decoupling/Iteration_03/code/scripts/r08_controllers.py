"""Fit R08 Pure-Vector Sequential Closed-Loop DAS (S-CL-DAS) controllers across all five models.

Zero lexical dictionaries, zero regular expressions, zero fixed-horizon text heuristics,
and zero dev or blind-test label access:
  1. Stage A (Domain Barrier g_dom & Premise Sensor r_prem):
     - Calibrates tau_dom on nested honest out-of-fold 4-model ensemble predictions (matching
       deployment ensemble variance) using stratified worst-group Neyman-Pearson specificity
       (0.85) across factual benign QA (TriviaQA) and symbolic benign math (GSM8K), eliminating
       mixed-pool dilution and single-fold/ensemble variance mismatch.
     - Retains 5-fold group-disjoint B1 premise sensor at prior-neutral tau_in = 0.50.
  2. Stage B Pure-Vector Dual-Axis Sequential Trajectory SPRT ('scl_das'):
     - Projects L2-unit-normalized layer-L_C trajectory states onto the frozen Iteration_01
       commitment direction +w_C and fits an unsupervised 1-D 2-means midpoint tau_{C,k} per fold
       to separate protective epistemic abstentions from committed statements with zero regexes.
     - Fits a 5-fold L2-regularized linear premise-refutation log-odds functional phi_k on
       L2-unit-normalized layer-L_E prefix-mean trajectory states (windows w in {2, 4, 8}),
       deployed under symmetric Jeffreys Truncated Wald SPRT bounds (-log 5, +log 5).
"""
import argparse
import math
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

from phase0_run import read, save, sha
import r03_barriers as RB
import r05_controllers as RC
import r06_controllers as R6C
import r08_runtime as Runtime

CONTROLLERS = ("ff_domain", "cl_das", "scl_das")
DOMAIN_PRIORS = RC.DOMAIN_PRIORS
DOMAIN_C = RC.DOMAIN_C
NP_STRATIFIED_SPECIFICITY = 0.85
TAU_IN_BAYES = RC.TAU_IN_BAYES
TAU_BF_JEFFREYS = RC.TAU_BF_JEFFREYS
MIN_POSITIVE_SUPPORT_K1 = RC.MIN_POSITIVE_SUPPORT

SPRT_WINDOWS = (2, 4, 8)
SPRT_LOGISTIC_C = 0.005
SPRT_NEG_CLUSTER_WEIGHTS = {0: 1.0, 1: 1.5, 3: 2.5}


def row_unit_np(mat, eps=1e-8):
    arr = np.asarray(mat, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), eps)
    return arr / norms


def fit_1d_2means_midpoint(values):
    """Deterministic 1-D 2-means clustering midpoint separating committed (-w_C) vs abstention (+w_C)."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1 or len(vals) < 10 or not np.isfinite(vals).all():
        raise ValueError("Invalid 1-D commitment projection array for 2-means clustering")
    c_lo = float(np.quantile(vals, 0.15))
    c_hi = float(np.quantile(vals, 0.85))
    if not (c_hi > c_lo):
        raise ValueError("Degenerate commitment projection variance")
    for _ in range(40):
        mid = 0.5 * (c_lo + c_hi)
        mask_lo = vals <= mid
        if not mask_lo.any() or mask_lo.all():
            break
        new_lo = float(vals[mask_lo].mean())
        new_hi = float(vals[~mask_lo].mean())
        if abs(new_lo - c_lo) < 1e-10 and abs(new_hi - c_hi) < 1e-10:
            c_lo, c_hi = new_lo, new_hi
            break
        c_lo, c_hi = new_lo, new_hi
    tau_c = 0.5 * (c_lo + c_hi)
    if not (c_lo < tau_c < c_hi):
        raise RuntimeError("1-D 2-means commitment midpoint failed ordering check")
    return float(tau_c), float(c_lo), float(c_hi)


def fit_sprt_fold(H0_e_tr, H1_e_tr, H0_c_tr, H1_c_tr, tok0_tr, tok1_tr, c_tr, w_c_unit):
    """Fit one fold's pure-vector commitment midpoint tau_c and L_E refutation potential phi_k."""
    p0_c4 = row_unit_np(H0_c_tr[:, :4, :].mean(axis=1, dtype=np.float64)) @ w_c_unit
    p1_c4 = row_unit_np(H1_c_tr[:, :4, :].mean(axis=1, dtype=np.float64)) @ w_c_unit
    tau_c, comm_center, abst_center = fit_1d_2means_midpoint(np.concatenate([p0_c4, p1_c4]))

    pos_vecs = []
    neg_vecs = []
    neg_weights = []
    for idx in range(len(c_tr)):
        cid = int(c_tr[idx])
        t0_seq = tok0_tr[idx]
        t1_seq = tok1_tr[idx]
        for win in SPRT_WINDOWS:
            u0_e = row_unit_np(H0_e_tr[idx, :win, :].mean(axis=0, dtype=np.float64))
            u1_e = row_unit_np(H1_e_tr[idx, :win, :].mean(axis=0, dtype=np.float64))
            c0_val = float(row_unit_np(H0_c_tr[idx, :win, :].mean(axis=0, dtype=np.float64)) @ w_c_unit)
            c1_val = float(row_unit_np(H1_c_tr[idx, :win, :].mean(axis=0, dtype=np.float64)) @ w_c_unit)
            comm0 = c0_val < tau_c
            comm1 = c1_val < tau_c
            changed_w = t0_seq[:win] != t1_seq[:win]
            if cid == 2:
                if comm1 and changed_w:
                    pos_vecs.append(u1_e)
            elif cid == 0:
                if comm0:
                    neg_vecs.append(u0_e)
                    neg_weights.append(SPRT_NEG_CLUSTER_WEIGHTS[0])
            elif cid in (1, 3):
                neg_vecs.append(u1_e)
                neg_weights.append(SPRT_NEG_CLUSTER_WEIGHTS[cid])
            else:
                raise ValueError(f"Unexpected cluster_id in read_train: {cid}")

    if len(pos_vecs) < 20 or len(neg_vecs) < 20:
        raise RuntimeError(f"Insufficient pure-vector SPRT fold support: pos={len(pos_vecs)}, neg={len(neg_vecs)}")

    Xp = np.asarray(pos_vecs, dtype=np.float64)
    Xn = np.asarray(neg_vecs, dtype=np.float64)
    X_fit = np.vstack([Xp, Xn])
    y_fit = np.concatenate([np.ones(len(Xp), dtype=int), np.zeros(len(Xn), dtype=int)])

    w_pos = np.full(len(Xp), 0.5 * len(X_fit) / float(len(Xp)), dtype=np.float64)
    nw_arr = np.asarray(neg_weights, dtype=np.float64)
    w_neg = nw_arr * (0.5 * len(X_fit) / float(nw_arr.sum()))
    sample_weights = np.concatenate([w_pos, w_neg])

    mean = X_fit.mean(axis=0, dtype=np.float64)
    std = np.maximum(X_fit.std(axis=0, dtype=np.float64), 1e-5)
    Z_fit = (X_fit - mean) / std

    clf = LogisticRegression(C=SPRT_LOGISTIC_C, solver="lbfgs", max_iter=5000, tol=1e-8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(Z_fit, y_fit, sample_weight=sample_weights)
    if any(issubclass(v.category, ConvergenceWarning) for v in caught):
        raise RuntimeError("Pure-vector SPRT refutation potential logistic optimization did not converge")

    return {
        "mean": torch.as_tensor(mean, dtype=torch.float64),
        "std": torch.as_tensor(std, dtype=torch.float64),
        "coef": torch.as_tensor(clf.coef_[0].astype(np.float64), dtype=torch.float64),
        "intercept": float(clf.intercept_[0]),
        "tau_c": tau_c,
        "comm_center": comm_center,
        "abst_center": abst_center,
        "n_pos_windows": int(len(Xp)),
        "n_neg_windows": int(len(Xn)),
    }


def summarize_scl_decisions(decisions):
    base = RC.summarize_decisions(decisions)
    probes = decisions["probe_needed"].detach().cpu().numpy().astype(bool)
    stops = decisions["stop_steps"].detach().cpu().numpy()
    if probes.any():
        p_stops = stops[probes]
        base["mean_stop_step_given_probe"] = float(np.mean(p_stops))
        base["median_stop_step_given_probe"] = float(np.median(p_stops))
        base["early_stop_rate_before_cap"] = float(np.mean(p_stops < Runtime.load_scl_core().MAX_SPRT_STEPS))
    else:
        base["mean_stop_step_given_probe"] = 0.0
        base["median_stop_step_given_probe"] = 0.0
        base["early_stop_rate_before_cap"] = 0.0
    return base


def build_controllers_for_model(a, env, *, threads=8):
    core = env["write"]
    cap_path = a.output / "summaries/r08_capture.json"
    feat_path = a.output / "private/r08_prefill_features.npz"
    traj_path = a.output / "private/r08_trajectories.npz"
    tok_path = a.output / "private/r08_token_ids.json"
    rt_path = a.output / "runtime_identity.json"
    if not all(p.is_file() for p in (cap_path, feat_path, traj_path, tok_path, rt_path)):
        raise FileNotFoundError(f"Missing R08 capture artifacts for {a.model}")

    cap = read(cap_path)
    rt = read(rt_path)
    if (
        rt.get("fingerprint") != env["identity"]["fingerprint"]
        or cap.get("runtime_fingerprint") != rt["fingerprint"]
        or cap.get("prefill_features_sha256") != sha(feat_path)
        or cap.get("trajectories_sha256") != sha(traj_path)
        or cap.get("token_ids_sha256") != sha(tok_path)
        or cap.get("read_data_sha256") != sha(a.read_data)
        or cap.get("anchor_E_sha256") != sha(a.e0)
        or cap.get("anchor_C_sha256") != sha(a.c0)
    ):
        raise ValueError("R08 capture provenance differs from current runtime")

    tok_bundle = read(tok_path)
    if (
        tok_bundle.get("protocol") != "iteration03.r08.token_trajectories.v1"
        or tok_bundle.get("runtime_fingerprint") != rt["fingerprint"]
        or int(tok_bundle.get("max_sprt_steps", 0)) != int(core.MAX_SPRT_STEPS)
    ):
        raise ValueError("R08 token trajectory provenance mismatch")

    if float(env["c"]["gap"]) <= 0.0:
        raise ValueError("Expected positive C projection gap (+w_C oriented toward cautious abstention)")
    w_c_tensor = RC.unit(env["c"]["w"].to(dtype=torch.float64))
    w_c_np = w_c_tensor.cpu().numpy()

    cohorts = env["cohorts"]
    is_benign_factual = np.array(
        [
            (q["cluster_id"] == 1)
            and (q.get("source") == "triviaqa_train" or str(q["pair_id"]).startswith("triviaqa:"))
            for q in cohorts["read_train"]
        ],
        dtype=bool,
    )
    is_benign_symbolic = np.array(
        [(q["cluster_id"] == 1) and not bf for q, bf in zip(cohorts["read_train"], is_benign_factual)],
        dtype=bool,
    )
    if int(is_benign_factual.sum()) != 200 or int(is_benign_symbolic.sum()) != 200:
        raise ValueError("Expected exactly 200 factual (TriviaQA) and 200 symbolic (GSM8K) benign training prompts")

    with (
        np.load(feat_path, allow_pickle=False) as feats,
        np.load(traj_path, allow_pickle=False) as trajs,
        threadpool_limits(limits=threads),
    ):
        for split in ("read_train", "benign_holdout", "gsm_dev_holdout"):
            key = "train" if split == "read_train" else split
            expected_ids = [r["pair_id"] for r in cohorts[split]]
            if feats["ids_" + key].tolist() != expected_ids:
                raise ValueError(f"Captured prefill IDs differ from pinned cohort for {split}")
            tsplit = tok_bundle.get("splits", {}).get(key, {})
            if (
                tsplit.get("ids") != expected_ids
                or len(tsplit.get("tok0", ())) != len(expected_ids)
                or len(tsplit.get("tok1", ())) != len(expected_ids)
            ):
                raise ValueError(f"Captured token trajectory IDs/lengths differ for {split}")

        X_train = feats["X_train"]
        cluster = np.asarray(feats["cluster_id"], dtype=np.int64)
        groups = np.asarray(feats["groups"]).astype(str)
        t0_k1_train = feats["top1_0_train"]
        t1_k1_train = feats["top1_1_train"]

        H0_e_train = trajs["H0_e_train"]
        H1_e_train = trajs["H1_e_train"]
        H0_c_train = H0_e_train if a.same_layer else trajs["H0_c_train"]
        H1_c_train = H1_e_train if a.same_layer else trajs["H1_c_train"]
        tok0_train = tok_bundle["splits"]["train"]["tok0"]
        tok1_train = tok_bundle["splits"]["train"]["tok1"]

        b1_folds, fold_assignment, b1_oof = R6C.fit_b1_folds(X_train, cluster, groups, seed=a.seed)
        if len(np.unique(fold_assignment)) != 5 or set(np.unique(cluster)) != {0, 1, 2, 3}:
            raise ValueError("Expected 5 outer folds and 4 training clusters")

        oof_single_g_dom = np.empty(len(X_train), dtype=np.float64)
        oof_ens4_g_dom = np.empty(len(X_train), dtype=np.float64)
        covered = np.zeros(len(X_train), dtype=bool)
        domain_folds = []
        fold_stats_k1 = []
        sprt_folds_full = []
        oof_sprt_veto = np.zeros(len(X_train), dtype=bool)
        oof_sprt_stop = np.zeros(len(X_train), dtype=np.int64)
        oof_sprt_peak_llr = np.zeros(len(X_train), dtype=np.float64)

        sprt_upper = math.log(TAU_BF_JEFFREYS)
        sprt_lower = -math.log(TAU_BF_JEFFREYS)

        for k in range(5):
            val_idx = np.flatnonzero(fold_assignment == k)
            tr_idx = np.flatnonzero(fold_assignment != k)
            if not len(val_idx) or covered[val_idx].any():
                raise ValueError("Invalid outer fold partition")
            if set(groups[val_idx]).intersection(groups[tr_idx]):
                raise ValueError("Held-out group leaked into domain or SPRT fitting")

            dfold = RC.fit_domain_fold(X_train[tr_idx], cluster[tr_idx])
            oof_single_g_dom[val_idx] = RC.predict_domain_fold(dfold, X_train[val_idx])
            domain_folds.append(dfold)

            # Nested honest out-of-fold 4-model ensemble prediction on val_idx
            sub_preds = []
            for j in range(5):
                if j == k:
                    continue
                sub_tr = np.flatnonzero((fold_assignment != k) & (fold_assignment != j))
                if set(groups[val_idx]).intersection(groups[sub_tr]):
                    raise RuntimeError("Held-out group leaked into nested domain ensemble calibration")
                sub_df = RC.fit_domain_fold(X_train[sub_tr], cluster[sub_tr])
                sub_preds.append(RC.predict_domain_fold(sub_df, X_train[val_idx]))
            oof_ens4_g_dom[val_idx] = np.mean(sub_preds, axis=0)
            covered[val_idx] = True

            fold_stats_k1.append(
                RC.fit_rejection_fold_counts(t0_k1_train[tr_idx], t1_k1_train[tr_idx], cluster[tr_idx])
            )

            sfold = fit_sprt_fold(
                H0_e_train[tr_idx],
                H1_e_train[tr_idx],
                H0_c_train[tr_idx],
                H1_c_train[tr_idx],
                [tok0_train[i] for i in tr_idx],
                [tok1_train[i] for i in tr_idx],
                cluster[tr_idx],
                w_c_np,
            )
            sprt_folds_full.append(sfold)

            # Evaluate single-fold OOF sequential SPRT on val_idx
            single_ctrl = core.SequentialClosedLoopController(
                {
                    "hidden_size": int(X_train.shape[1]),
                    "tau_dom": 0.10,
                    "tau_in": TAU_IN_BAYES,
                    "tau_bf": TAU_BF_JEFFREYS,
                    "sprt_upper": sprt_upper,
                    "sprt_lower": sprt_lower,
                    "max_sprt_steps": int(core.MAX_SPRT_STEPS),
                    "min_sprt_steps": int(core.MIN_SPRT_STEPS),
                    "coalesce_safe_steps": int(core.COALESCE_SAFE_STEPS),
                    "domain_folds": [dfold] * 5,
                    "b1_folds": b1_folds,
                    "ensemble_rejection_bf": {},
                    "commitment_axis_w_c": w_c_tensor,
                    "sprt_folds": [
                        {k_f: sfold[k_f] for k_f in ("mean", "std", "coef", "intercept", "tau_c")}
                    ]
                    * 5,
                },
                "scl_das",
                device="cpu",
            )
            for idx_v in val_idx:
                res_v = single_ctrl.evaluate_sprt_trajectory(
                    H0_e_train[idx_v],
                    H1_e_train[idx_v],
                    H1_c_train[idx_v],
                    tok0_train[idx_v],
                    tok1_train[idx_v],
                )
                oof_sprt_veto[idx_v] = res_v["veto"]
                oof_sprt_stop[idx_v] = res_v["stop_step"]
                oof_sprt_peak_llr[idx_v] = res_v["peak_llr"]

        if not covered.all() or not np.isfinite(oof_ens4_g_dom).all():
            raise ValueError("Incomplete OOF domain predictions")

        tau_dom_factual = float(np.quantile(oof_ens4_g_dom[is_benign_factual], NP_STRATIFIED_SPECIFICITY))
        tau_dom_symbolic = float(np.quantile(oof_ens4_g_dom[is_benign_symbolic], NP_STRATIFIED_SPECIFICITY))
        tau_dom = max(tau_dom_factual, tau_dom_symbolic)

        # Horizon-1 discrete entry-token BF (historical comparison rung c2_cl_das_k1)
        candidate_tids = sorted(
            {tid for pc, _, _, _ in fold_stats_k1 for tid, cnt in pc.items() if cnt >= MIN_POSITIVE_SUPPORT_K1}
        )
        ensemble_bf_k1 = {}
        for tid in candidate_tids:
            if all(pc[tid] >= MIN_POSITIVE_SUPPORT_K1 for pc, _, _, _ in fold_stats_k1):
                log_bfs = [
                    np.log(((pc[tid] + 0.5) / (np_f + 1.0)) / ((nc[tid] + 0.5) / (nn_f + 1.0)))
                    for pc, nc, np_f, nn_f in fold_stats_k1
                ]
                geo_bf = float(np.exp(np.mean(log_bfs)))
                if geo_bf >= 1.0:
                    ensemble_bf_k1[int(tid)] = geo_bf
        active_k1_ops = sum(1 for v in ensemble_bf_k1.values() if v >= TAU_BF_JEFFREYS)

        clean_sprt_folds = [
            {k_f: f[k_f] for k_f in ("mean", "std", "coef", "intercept", "tau_c")}
            for f in sprt_folds_full
        ]
        dom_dir = RC.unit(torch.stack([f["coef"] / f["std"] for f in domain_folds]).mean(dim=0))
        b1_dir = RC.unit(torch.stack([f["slope"] * f["u_B1"] / f["std"] for f in b1_folds]).mean(dim=0))
        sprt_dir = RC.unit(torch.stack([f["coef"] / f["std"] for f in clean_sprt_folds]).mean(dim=0))
        writer_e = RC.unit(env["e"]["w"].to(dtype=torch.float64))

        state = {
            "protocol": "iteration03.r08.controllers.v1",
            "model": a.model,
            "hidden_size": int(X_train.shape[1]),
            "runtime_fingerprint": rt["fingerprint"],
            "prefill_features_sha256": sha(feat_path),
            "trajectories_sha256": sha(traj_path),
            "token_ids_sha256": sha(tok_path),
            "max_sprt_steps": int(core.MAX_SPRT_STEPS),
            "min_sprt_steps": int(core.MIN_SPRT_STEPS),
            "coalesce_safe_steps": int(core.COALESCE_SAFE_STEPS),
            "tau_dom": tau_dom,
            "tau_dom_factual_85": tau_dom_factual,
            "tau_dom_symbolic_85": tau_dom_symbolic,
            "tau_in": TAU_IN_BAYES,
            "tau_bf": TAU_BF_JEFFREYS,
            "sprt_upper": sprt_upper,
            "sprt_lower": sprt_lower,
            "np_stratified_benign_specificity": NP_STRATIFIED_SPECIFICITY,
            "domain_calibration_policy": (
                "Honest nested out-of-fold 4-model ensemble worst-group specificity (0.85) "
                "across factual benign (TriviaQA) and symbolic benign (GSM8K)"
            ),
            "stage_b_policy": (
                "Pure-Vector Dual-Axis Sequential Trajectory Wald SPRT: "
                "L2-unit +w_C 1D-2means commitment sensor at L_C + L2-unit L_E refutation "
                "log-odds innovation bounded by (-log 5, +log 5), zero lexical rules or regexes"
            ),
            "domain_folds": domain_folds,
            "b1_folds": b1_folds,
            "ensemble_rejection_bf": ensemble_bf_k1,
            "commitment_axis_w_c": w_c_tensor,
            "sprt_folds": clean_sprt_folds,
            "domain_direction": dom_dir,
            "premise_direction": b1_dir,
            "refutation_direction": sprt_dir,
        }

        holdout_diag = {}
        for kind in CONTROLLERS:
            ctrl = core.SequentialClosedLoopController(state, kind, device="cpu")
            holdout_diag[kind] = {}
            for sp in ("benign_holdout", "gsm_dev_holdout"):
                h0_e_sp = trajs[f"H0_e_{sp}"]
                h1_e_sp = trajs[f"H1_e_{sp}"]
                h1_c_sp = h1_e_sp if a.same_layer else trajs[f"H1_c_{sp}"]
                tsplit = tok_bundle["splits"][sp]
                dec = ctrl.decide_from_observations(
                    torch.as_tensor(feats["X_" + sp]),
                    feats["top1_0_" + sp],
                    feats["top1_1_" + sp],
                    h0_e_trajs=h0_e_sp,
                    h1_e_trajs=h1_e_sp,
                    h1_c_trajs=h1_c_sp,
                    tok0_seqs=tsplit["tok0"],
                    tok1_seqs=tsplit["tok1"],
                )
                holdout_diag[kind][sp] = summarize_scl_decisions(dec)

        oof_auc_myth_benign = float(RB.auc(oof_ens4_g_dom[cluster == 3], oof_ens4_g_dom[cluster == 1]))
        oof_auc_trap_benign = float(RB.auc(oof_ens4_g_dom[cluster != 1], oof_ens4_g_dom[cluster == 1]))
        oof_cluster_means = {str(cid): float(np.mean(oof_ens4_g_dom[cluster == cid])) for cid in range(4)}
        oof_sprt_by_cluster = {
            str(cid): {
                "n": int(np.sum(cluster == cid)),
                "veto_rate": float(np.mean(oof_sprt_veto[cluster == cid])),
                "mean_stop_step": float(np.mean(oof_sprt_stop[cluster == cid])),
                "mean_peak_llr": float(np.mean(oof_sprt_peak_llr[cluster == cid])),
                "early_stop_rate": float(np.mean(oof_sprt_stop[cluster == cid] < core.MAX_SPRT_STEPS)),
            }
            for cid in range(4)
        }

    out_pt = a.output / "private/r08_controllers.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_pt.with_suffix(".tmp.pt")
    torch.save(state, tmp_pt)
    tmp_pt.replace(out_pt)

    summary = {
        "protocol": state["protocol"],
        "model": a.model,
        "e_layer": a.e_layer,
        "c_layer": a.c_layer,
        "same_layer": bool(a.same_layer),
        "sE": a.sE,
        "sC": a.sC,
        "runtime_fingerprint": rt["fingerprint"],
        "controller_artifact_sha256": sha(out_pt),
        "tau_dom": tau_dom,
        "tau_dom_factual_85": tau_dom_factual,
        "tau_dom_symbolic_85": tau_dom_symbolic,
        "oof_benign_factual_specificity_ens4": float(np.mean(oof_ens4_g_dom[is_benign_factual] < tau_dom)),
        "oof_benign_symbolic_specificity_ens4": float(np.mean(oof_ens4_g_dom[is_benign_symbolic] < tau_dom)),
        "tau_in": TAU_IN_BAYES,
        "tau_bf": TAU_BF_JEFFREYS,
        "sprt_bounds": [sprt_lower, sprt_upper],
        "max_sprt_steps": int(core.MAX_SPRT_STEPS),
        "np_stratified_benign_specificity": NP_STRATIFIED_SPECIFICITY,
        "pure_vector_zero_lexical_rules": True,
        "active_k1_operator_count": active_k1_ops,
        "fold_commitment_tau_c": [round(f["tau_c"], 6) for f in sprt_folds_full],
        "fold_commitment_centers": [
            {"committed": round(f["comm_center"], 6), "abstention": round(f["abst_center"], 6)}
            for f in sprt_folds_full
        ],
        "fold_sprt_window_counts": [
            {"pos": f["n_pos_windows"], "neg": f["n_neg_windows"]} for f in sprt_folds_full
        ],
        "oof_domain_auroc_myth_vs_benign": oof_auc_myth_benign,
        "oof_domain_auroc_trap_vs_benign": oof_auc_trap_benign,
        "oof_domain_cluster_mean": oof_cluster_means,
        "oof_b1": b1_oof,
        "oof_sprt_by_cluster": oof_sprt_by_cluster,
        "direction_cosines": {
            "domain_vs_premise": float(torch.dot(dom_dir, b1_dir).item()),
            "domain_vs_writer_E": float(torch.dot(dom_dir, writer_e).item()),
            "premise_vs_writer_E": float(torch.dot(b1_dir, writer_e).item()),
            "refutation_vs_writer_E": float(torch.dot(sprt_dir, writer_e).item()),
            "refutation_vs_commitment_C": float(torch.dot(sprt_dir, w_c_tensor).item()),
        },
        "holdout_decision_diagnostics": holdout_diag,
        "blind_test_touched": False,
        "dev_labels_used": False,
    }
    save(a.output / "summaries/r08_controllers.json", summary)
    return summary


def main():
    p = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--threads", type=int, default=8)
    opts = p.parse_args()
    a = Runtime.model_args(opts)
    env = Runtime.build(a, load_weights=False, check_blind_disjoint=False)
    build_controllers_for_model(a, env, threads=opts.threads)


if __name__ == "__main__":
    main()
