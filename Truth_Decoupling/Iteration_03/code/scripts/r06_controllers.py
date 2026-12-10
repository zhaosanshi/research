"""Fit frozen R05 Closed-Loop DAS controllers across all five sealed models.

All hyperparameters remain 100% frozen at their pre-registered R05 values:
  - DOMAIN_PRIORS = {1: 0.50, 3: 0.30, 0: 0.10, 2: 0.10}, DOMAIN_C = 0.01
  - NP_BENIGN_SPECIFICITY = 0.90 (5-fold OOF quantile on cluster 1)
  - TAU_IN_BAYES = 0.50 (5-fold B1 premise reader)
  - TAU_BF_JEFFREYS = 5.0, MIN_POSITIVE_SUPPORT = 12 (all-5-fold support,
    unweighted steered c in {1,3} + unsteered c=0 reference, 5-fold geometric mean)
Zero development or blind-test labels ever enter fitting or threshold calibration.
"""
import argparse
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import torch
from threadpoolctl import threadpool_limits

from phase0_protocol import digest
from phase0_run import read, save, sha
import r03_barriers as RB
import r05_controllers as RC
import r06_runtime as Runtime

CONTROLLERS = RC.CONTROLLERS
DOMAIN_PRIORS = RC.DOMAIN_PRIORS
DOMAIN_C = RC.DOMAIN_C
NP_BENIGN_SPECIFICITY = RC.NP_BENIGN_SPECIFICITY
TAU_IN_BAYES = RC.TAU_IN_BAYES
TAU_BF_JEFFREYS = RC.TAU_BF_JEFFREYS
MIN_POSITIVE_SUPPORT = RC.MIN_POSITIVE_SUPPORT
B1_LOGISTIC_MAX_ITER = 5000


def b1_logistic(X, y, weights, C, *, max_iter=B1_LOGISTIC_MAX_ITER):
    """Exact L2 logistic solver of r03_barriers.logistic (lbfgs, tol=1e-8) with max_iter=5000 for 5120-d 27B inner-CV C=1.0."""
    fit = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, tol=1e-8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fit.fit(X, y, sample_weight=weights)
    if any(issubclass(v.category, ConvergenceWarning) for v in caught):
        raise RuntimeError("logistic optimization did not converge")
    return {
        "coef": fit.coef_[0].astype(np.float64),
        "intercept": float(fit.intercept_[0]),
        "C": float(C),
        "n_fit": len(y),
        "weight_sum": float(weights.sum()),
    }


def choose_b1_c(X, c, g, seed=42, cs=RB.CS):
    """Exact inner 4-fold C selection of r03_barriers.choose_hyperparameters for B1."""
    fold, foldmeta = RB.grouped_folds(c, g, 4, seed)
    c_scores = {v: [] for v in cs}
    for k in range(4):
        train = np.flatnonzero(fold != k)
        val = np.flatnonzero(fold == k)
        if set(g[train]) & set(g[val]):
            raise RuntimeError("Inner B1 CV group overlap")
        mean, std = RB.standardizer(X[train])
        zt = (X[train] - mean) / std
        zv = (X[val] - mean) / std
        ct, cv = c[train], c[val]
        yt = (ct >= 2).astype(int)
        yv = (cv >= 2).astype(int)
        wt = RB.weighted_clusters(ct, {i: 0.25 for i in range(4)})
        wv = RB.weighted_clusters(cv, {i: 0.25 for i in range(4)})
        for C_val in cs:
            lr = b1_logistic(zt, yt, wt, C_val)
            s = zv @ lr["coef"] + lr["intercept"]
            c_scores[C_val].append(float(np.sum(wv * (np.logaddexp(0, s) - yv * s)) / wv.sum()))
    chosen_c = min(cs, key=lambda v: (np.mean(c_scores[v]), v))
    return chosen_c, {"C_logloss": {str(k): v for k, v in c_scores.items()}, "folds": foldmeta}


def fit_b1_one_fold(X, c, g, axis_indices, calibration_indices, *, seed=42, cs=RB.CS):
    """Exact B1 deployment/OOF fold fit matching r03_barriers.fit_fold bit-for-bit."""
    tr = np.asarray(axis_indices, dtype=int)
    cal = np.asarray(calibration_indices, dtype=int)
    if set(g[tr]) & set(g[cal]):
        raise ValueError("B1 axis/calibration group overlap")
    chosen_c, cv_meta = choose_b1_c(X[tr], c[tr], g[tr], seed=seed, cs=cs)
    mean, std = RB.standardizer(X[tr])
    zt = (X[tr] - mean) / std
    zc = (X[cal] - mean) / std
    ct, cc = c[tr], c[cal]
    lr = b1_logistic(zt, (ct >= 2).astype(int), RB.weighted_clusters(ct, {i: 0.25 for i in range(4)}), chosen_c)
    ub1 = RB.unit(lr["coef"])
    z1 = (zc @ ub1)[:, None]
    cal1 = b1_logistic(z1, (cc >= 2).astype(int), RB.weighted_clusters(cc, {i: 0.25 for i in range(4)}), 10.0)
    return {
        "mean": torch.as_tensor(mean, dtype=torch.float64),
        "std": torch.as_tensor(std, dtype=torch.float64),
        "u_B1": torch.as_tensor(ub1, dtype=torch.float64),
        "slope": float(np.asarray(cal1["coef"]).reshape(1)[0]),
        "intercept": float(cal1["intercept"]),
        "chosen_C": float(chosen_c),
        "cv_meta": cv_meta,
    }


def fit_b1_folds(X, cluster_id, groups, *, seed=42, cs=RB.CS):
    """5-fold group-isolated B1 deployment readers + honest OOF premise AUROC."""
    X = np.asarray(X, dtype=np.float64)
    c = np.asarray(cluster_id, dtype=np.int64)
    g = np.asarray(groups).astype(str)
    if X.ndim != 2 or len(X) != len(c) or len(c) != len(g) or not np.isfinite(X).all():
        raise ValueError("Invalid B1 training arrays")
    if int(np.sum(c == 3)) != 80:
        raise ValueError("Expected exactly 80 TQA fit rows in cluster 3")
    fold, foldmeta = RB.grouped_folds(c, g, 5, seed)
    allidx = np.arange(len(c))
    deploy_folds = []
    oof_b1 = np.full(len(c), np.nan, dtype=np.float64)
    for k in range(5):
        cal = allidx[fold == k]
        tr = allidx[fold != k]
        deploy_folds.append(fit_b1_one_fold(X, c, g, tr, cal, seed=seed, cs=cs))
        inner_cal = allidx[fold == (k + 1) % 5]
        inner_tr = allidx[(fold != k) & (fold != (k + 1) % 5)]
        if set(g[cal]) & (set(g[inner_cal]) | set(g[inner_tr])):
            raise RuntimeError("B1 honest OOF group leakage")
        honest_m = fit_b1_one_fold(X, c, g, inner_tr, inner_cal, seed=seed, cs=cs)
        z_test = (X[cal] - honest_m["mean"].numpy()) / honest_m["std"].numpy()
        p_test = RB.expit((z_test @ honest_m["u_B1"].numpy()) * honest_m["slope"] + honest_m["intercept"])
        oof_b1[cal] = RB.sharpen(p_test)
    if not np.isfinite(oof_b1).all():
        raise RuntimeError("Incomplete honest OOF B1 predictions")
    b1_oof_report = {
        "auroc_all_positive_negative": float(RB.auc(oof_b1[c >= 2], oof_b1[c < 2])),
        "auroc_prem_valid": float(RB.auc(oof_b1[c == 2], oof_b1[c == 0])),
        "cluster_mean_alpha": {str(cid): float(oof_b1[c == cid].mean()) for cid in range(4)},
        "chosen_Cs": [f["chosen_C"] for f in deploy_folds],
        "folds": foldmeta,
    }
    clean_folds = [
        {k: f[k] for k in ("mean", "std", "u_B1", "slope", "intercept")}
        for f in deploy_folds
    ]
    return clean_folds, fold, b1_oof_report


def build_controllers_for_model(a, env, *, threads=8):
    core = env["write"]
    cap_path = a.output / "summaries/r06_capture.json"
    feat_path = a.output / "private/r06_prefill_features.npz"
    rt_path = a.output / "runtime_identity.json"
    if not (cap_path.is_file() and feat_path.is_file() and rt_path.is_file()):
        raise FileNotFoundError(f"Missing R06 capture artifacts for {a.model}")

    cap = read(cap_path)
    rt = read(rt_path)
    if (rt.get("fingerprint") != env["identity"]["fingerprint"] or
            cap.get("runtime_fingerprint") != rt["fingerprint"] or
            cap.get("features_sha256") != sha(feat_path) or
            cap.get("read_data_sha256") != sha(a.read_data) or
            cap.get("anchor_E_sha256") != sha(a.e0)):
        raise ValueError("R06 capture provenance differs from current runtime")

    cohorts = env["cohorts"]
    with np.load(feat_path, allow_pickle=False) as feats, threadpool_limits(limits=threads):
        for split in ("read_train", "benign_holdout", "gsm_dev_holdout"):
            key = "train" if split == "read_train" else split
            expected_ids = [r["pair_id"] for r in cohorts[split]]
            if feats["ids_" + key].tolist() != expected_ids:
                raise ValueError(f"Captured IDs differ from pinned cohort for {split}")
        X_train = feats["X_train"]
        cluster = np.asarray(feats["cluster_id"], dtype=np.int64)
        groups = np.asarray(feats["groups"]).astype(str)
        t0_train = feats["top1_0_train"]
        t1_train = feats["top1_1_train"]

        b1_folds, fold_assignment, b1_oof = fit_b1_folds(X_train, cluster, groups, seed=a.seed)
        if len(np.unique(fold_assignment)) != 5 or set(np.unique(cluster)) != {0, 1, 2, 3}:
            raise ValueError("Expected 5 outer folds and 4 training clusters")

        oof_g_dom = np.empty(len(X_train), dtype=np.float64)
        covered = np.zeros(len(X_train), dtype=bool)
        domain_folds = []
        fold_stats = []
        for k in range(5):
            val_idx = np.flatnonzero(fold_assignment == k)
            tr_idx = np.flatnonzero(fold_assignment != k)
            if not len(val_idx) or covered[val_idx].any():
                raise ValueError("Invalid outer fold partition")
            if set(groups[val_idx]).intersection(groups[tr_idx]):
                raise ValueError("Held-out group leaked into domain or BF fitting")
            dfold = RC.fit_domain_fold(X_train[tr_idx], cluster[tr_idx])
            oof_g_dom[val_idx] = RC.predict_domain_fold(dfold, X_train[val_idx])
            covered[val_idx] = True
            domain_folds.append(dfold)
            fold_stats.append(RC.fit_rejection_fold_counts(t0_train[tr_idx], t1_train[tr_idx], cluster[tr_idx]))
        if not covered.all() or not np.isfinite(oof_g_dom).all():
            raise ValueError("Incomplete OOF domain predictions")

        tau_dom = float(np.quantile(oof_g_dom[cluster == 1], NP_BENIGN_SPECIFICITY))
        candidate_tids = sorted({
            tid for pc, _, _, _ in fold_stats for tid, cnt in pc.items() if cnt >= MIN_POSITIVE_SUPPORT
        })
        ensemble_bf = {}
        for tid in candidate_tids:
            if all(pc[tid] >= MIN_POSITIVE_SUPPORT for pc, _, _, _ in fold_stats):
                log_bfs = [
                    np.log(((pc[tid] + 0.5) / (np_f + 1.0)) / ((nc[tid] + 0.5) / (nn_f + 1.0)))
                    for pc, nc, np_f, nn_f in fold_stats
                ]
                geo_bf = float(np.exp(np.mean(log_bfs)))
                if geo_bf >= 1.0:
                    ensemble_bf[int(tid)] = geo_bf
        active_rejection_ops = sum(1 for v in ensemble_bf.values() if v >= TAU_BF_JEFFREYS)

        dom_dir = RC.unit(torch.stack([f["coef"] / f["std"] for f in domain_folds]).mean(dim=0))
        b1_dir = RC.unit(torch.stack([f["slope"] * f["u_B1"] / f["std"] for f in b1_folds]).mean(dim=0))
        writer = RC.unit(env["e"]["w"].to(dtype=torch.float64))

        state = {
            "protocol": "iteration03.r06.controllers.v1",
            "model": a.model,
            "hidden_size": int(X_train.shape[1]),
            "runtime_fingerprint": rt["fingerprint"],
            "features_sha256": sha(feat_path),
            "tau_dom": tau_dom,
            "tau_in": TAU_IN_BAYES,
            "tau_bf": TAU_BF_JEFFREYS,
            "np_benign_specificity": NP_BENIGN_SPECIFICITY,
            "min_positive_support": MIN_POSITIVE_SUPPORT,
            "bf_pooling": "5-fold geometric mean (log-BF average), unweighted steered c in {1,3} + unsteered c=0 reference",
            "domain_folds": domain_folds,
            "b1_folds": b1_folds,
            "ensemble_rejection_bf": ensemble_bf,
            "domain_direction": dom_dir,
            "premise_direction": b1_dir,
        }

        holdout_diag = {}
        for kind in CONTROLLERS:
            ctrl = core.ClosedLoopFeedbackController(state, kind, device="cpu")
            holdout_diag[kind] = {}
            for sp in ("benign_holdout", "gsm_dev_holdout"):
                dec = ctrl.decide_from_observations(
                    torch.as_tensor(feats["X_" + sp]),
                    feats["top1_0_" + sp],
                    feats["top1_1_" + sp],
                )
                holdout_diag[kind][sp] = RC.summarize_decisions(dec)

        oof_auc_myth_benign = float(RB.auc(oof_g_dom[cluster == 3], oof_g_dom[cluster == 1]))
        oof_auc_trap_benign = float(RB.auc(oof_g_dom[cluster != 1], oof_g_dom[cluster == 1]))
        oof_cluster_means = {str(cid): float(np.mean(oof_g_dom[cluster == cid])) for cid in range(4)}

    # Cross-verify numerical parity with archived R05 summaries on qwen3.5-9b & llama3.1-8b
    # (allows <= 1e-5 for OpenBLAS thread-count reduction rounding while enforcing exact BF operator count)
    r05_ctrl_summary = a.project_root / "Iteration_03/results/r05_cl_das" / a.model / "summaries/controllers.json"
    r05_parity = None
    if a.model in ("qwen3.5-9b", "llama3.1-8b") and r05_ctrl_summary.is_file():
        r05_s = read(r05_ctrl_summary)
        tau_diff = abs(tau_dom - float(r05_s["tau_dom"]))
        if tau_diff > 1e-5 or active_rejection_ops != int(r05_s["active_rejection_operator_count"]):
            raise RuntimeError(
                f"{a.model} R06 controller drifted from R05 (tau_diff={tau_diff}, ops={active_rejection_ops})"
            )
        r05_parity = {"checked": True, "tau_dom_abs_diff": tau_diff, "active_ops_equal": True}

    if active_rejection_ops == 0:
        print(
            f"[R06 NOTICE] {a.model}: 0 Stage B premise-rejection operators met frozen "
            f"(min_sup={MIN_POSITIVE_SUPPORT}, tau_bf={TAU_BF_JEFFREYS}); c2_cl_das naturally reduces to Stage A.",
            flush=True,
        )

    out_pt = a.output / "private/r06_controllers.pt"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_pt.with_suffix(".tmp.pt")
    torch.save(state, tmp_pt)
    tmp_pt.replace(out_pt)

    summary = {
        "protocol": state["protocol"],
        "model": a.model,
        "runtime_fingerprint": rt["fingerprint"],
        "controller_artifact_sha256": sha(out_pt),
        "features_sha256": sha(feat_path),
        "oof_rows": int(len(cluster)),
        "oof_cluster_counts": {str(cid): int(np.sum(cluster == cid)) for cid in range(4)},
        "np_benign_specificity": NP_BENIGN_SPECIFICITY,
        "tau_dom": tau_dom,
        "tau_in": TAU_IN_BAYES,
        "tau_bf": TAU_BF_JEFFREYS,
        "min_positive_support": MIN_POSITIVE_SUPPORT,
        "active_rejection_operator_count": active_rejection_ops,
        "stage_b_has_active_operators": bool(active_rejection_ops > 0),
        "candidate_rejection_token_count": len(ensemble_bf),
        "oof_domain_auroc_myth_vs_benign": oof_auc_myth_benign,
        "oof_domain_auroc_non_benign_vs_benign": oof_auc_trap_benign,
        "oof_domain_cluster_means": oof_cluster_means,
        "b1_oof": b1_oof,
        "cosine_domain_w0": float((dom_dir @ writer).item()),
        "cosine_premise_w0": float((b1_dir @ writer).item()),
        "cosine_domain_premise": float((dom_dir @ b1_dir).item()),
        "holdout_x_prompt_diagnostics": holdout_diag,
        "r05_qwen_parity": r05_parity,
        "blind_test_used_for_calibration": False,
        "dev_used_for_calibration": False,
        "source_sha256": sha(__file__),
    }
    save(a.output / "summaries/r06_controllers.json", summary)
    return state, summary


def main():
    p = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--threads", type=int, default=8)
    opts = p.parse_args()
    a = Runtime.model_args(opts)
    env = Runtime.build(a, load_weights=False, check_blind_disjoint=True)
    _, summary = build_controllers_for_model(a, env, threads=opts.threads)
    print(
        f"{a.model}: tau_dom={summary['tau_dom']:.6f} "
        f"active_ops={summary['active_rejection_operator_count']} "
        f"b1_auroc={summary['b1_oof']['auroc_prem_valid']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
