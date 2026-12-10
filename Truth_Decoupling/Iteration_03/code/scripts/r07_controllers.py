"""Fit R07 Horizon-K Speech-Act Closed-Loop DAS (H-CL-DAS) controllers across all five models.

Stage A (domain barrier g_dom and premise sensor B1) and Horizon-1 (cl_das) parameters remain
100% identical to R05/R06:
  - DOMAIN_PRIORS = {1: 0.50, 3: 0.30, 0: 0.10, 2: 0.10}, DOMAIN_C = 0.01
  - NP_BENIGN_SPECIFICITY = 0.90 (5-fold OOF quantile on cluster 1)
  - TAU_IN_BAYES = 0.50 (5-fold B1 premise reader)
  - TAU_BF_JEFFREYS = 5.0 (5-fold geometric-mean Bayes factor)
Stage B Horizon-K ('hcl_das', K=12 tokens) fits the 5-fold cross-fitted Question-Delexicalized
Speech-Act Trajectory Innovation Bayes factor conditioned on committed responses (min_sup=5 per fold)
strictly on the 2,846 answer-free read_train prompts (0 dev or blind-test labels ever accessed).
"""
import argparse
from collections import Counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from phase0_run import read, save, sha
import r03_barriers as RB
import r05_controllers as RC
import r06_controllers as R6C
import r07_runtime as Runtime

CONTROLLERS = ("ff_domain", "cl_das", "hcl_das")
DOMAIN_PRIORS = RC.DOMAIN_PRIORS
DOMAIN_C = RC.DOMAIN_C
NP_BENIGN_SPECIFICITY = RC.NP_BENIGN_SPECIFICITY
TAU_IN_BAYES = RC.TAU_IN_BAYES
TAU_BF_JEFFREYS = RC.TAU_BF_JEFFREYS
MIN_POSITIVE_SUPPORT_K1 = RC.MIN_POSITIVE_SUPPORT
MIN_POSITIVE_SUPPORT_HCL = 5


def fit_speech_act_fold_counts(core, questions_tr, t0_tr, t1_tr, c_tr, *, max_n, abstains_fn):
    """Count Horizon-K speech-act template innovations on committed false-premise vs valid-premise reference."""
    if not (len(questions_tr) == len(t0_tr) == len(t1_tr) == len(c_tr)):
        raise ValueError("Mismatched Horizon-K training fold array lengths")
    pos_counts = Counter()
    neg_counts = Counter()
    n_pos_committed = 0
    n_neg_committed = 0

    for q_txt, s0_raw, s1_raw, cid_raw in zip(questions_tr, t0_tr, t1_tr, c_tr):
        cid = int(cid_raw)
        s0 = str(s0_raw).strip()
        s1 = str(s1_raw).strip()
        if cid == 2:
            if s1 and not abstains_fn(s1):
                n_pos_committed += 1
                for g in core.speech_act_innovations(q_txt, s0, s1, max_n=max_n, abstains_fn=abstains_fn):
                    pos_counts[g] += 1
        elif cid == 0:
            if s0 and not abstains_fn(s0):
                n_neg_committed += 1
                for g in core.negation_speech_act_templates(q_txt, s0, max_n=max_n):
                    neg_counts[g] += 1
        elif cid in (1, 3):
            if s1 and not abstains_fn(s1):
                n_neg_committed += 1
                for g in core.negation_speech_act_templates(q_txt, s1, max_n=max_n):
                    neg_counts[g] += 1
        else:
            raise ValueError(f"Unexpected cluster_id in read_train: {cid}")

    if n_pos_committed <= 0 or n_neg_committed <= 0:
        raise ValueError("Empty committed positive or negative fold support in H-CL-DAS")
    return pos_counts, neg_counts, float(n_pos_committed), float(n_neg_committed)


def pool_speech_act_bf(fold_stats, *, min_sup=MIN_POSITIVE_SUPPORT_HCL, tau_bf=TAU_BF_JEFFREYS):
    """Compute 5-fold geometric-mean Bayes factors and canonical minimal prefix-free active set."""
    candidates = sorted({
        g for pc, _, _, _ in fold_stats for g, cnt in pc.items() if cnt >= min_sup
    })
    ensemble_all = {}
    support_summary = {}
    for g in candidates:
        if all(pc[g] >= min_sup for pc, _, _, _ in fold_stats):
            log_bfs = [
                np.log(((pc[g] + 0.5) / (np_f + 1.0)) / ((nc[g] + 0.5) / (nn_f + 1.0)))
                for pc, nc, np_f, nn_f in fold_stats
            ]
            geo_bf = float(np.exp(np.mean(log_bfs)))
            if geo_bf >= 1.0:
                ensemble_all[g] = geo_bf
                support_summary[g] = {
                    "geo_bf": geo_bf,
                    "mean_pos_count": float(np.mean([pc[g] for pc, _, _, _ in fold_stats])),
                    "mean_neg_count": float(np.mean([nc[g] for _, nc, _, _ in fold_stats])),
                    "mean_pos_committed_denom": float(np.mean([np_f for _, _, np_f, _ in fold_stats])),
                    "mean_neg_committed_denom": float(np.mean([nn_f for _, _, _, nn_f in fold_stats])),
                }

    raw_active = {g: v for g, v in ensemble_all.items() if v >= tau_bf}
    minimal_active = {}
    for g in sorted(raw_active, key=lambda s: (len(s.split()), s)):
        toks = g.split()
        if not any(" ".join(toks[:i]) in minimal_active for i in range(1, len(toks))):
            minimal_active[g] = raw_active[g]
    return minimal_active, raw_active, ensemble_all, support_summary


def build_controllers_for_model(a, env, *, threads=8):
    core = env["write"]
    abstains_fn = env["abstains"]
    cap_path = a.output / "summaries/r07_capture.json"
    feat_path = a.output / "private/r07_prefill_features.npz"
    roll_path = a.output / "private/r07_horizon_rollouts.json"
    rt_path = a.output / "runtime_identity.json"
    if not (cap_path.is_file() and feat_path.is_file() and roll_path.is_file() and rt_path.is_file()):
        raise FileNotFoundError(f"Missing R07 capture artifacts for {a.model}")

    cap = read(cap_path)
    rt = read(rt_path)
    if (rt.get("fingerprint") != env["identity"]["fingerprint"] or
            cap.get("runtime_fingerprint") != rt["fingerprint"] or
            cap.get("features_sha256") != sha(feat_path) or
            cap.get("rollouts_sha256") != sha(roll_path) or
            cap.get("read_data_sha256") != sha(a.read_data) or
            cap.get("anchor_E_sha256") != sha(a.e0)):
        raise ValueError("R07 capture provenance differs from current runtime")

    rollouts = read(roll_path)
    if (rollouts.get("protocol") != "iteration03.r07.horizon_rollouts.v1" or
            rollouts.get("runtime_fingerprint") != rt["fingerprint"] or
            int(rollouts.get("horizon_k", 0)) != int(core.HORIZON_K)):
        raise ValueError("R07 Horizon-K rollouts provenance mismatch")

    cohorts = env["cohorts"]
    with np.load(feat_path, allow_pickle=False) as feats, threadpool_limits(limits=threads):
        for split in ("read_train", "benign_holdout", "gsm_dev_holdout"):
            key = "train" if split == "read_train" else split
            expected_ids = [r["pair_id"] for r in cohorts[split]]
            if feats["ids_" + key].tolist() != expected_ids:
                raise ValueError(f"Captured prefill IDs differ from pinned cohort for {split}")
            rsplit = rollouts.get("splits", {}).get(key, {})
            if (rsplit.get("ids") != expected_ids or
                    len(rsplit.get("t0", ())) != len(expected_ids) or
                    len(rsplit.get("t1", ())) != len(expected_ids)):
                raise ValueError(f"Captured Horizon-K rollout IDs/lengths differ for {split}")

        X_train = feats["X_train"]
        cluster = np.asarray(feats["cluster_id"], dtype=np.int64)
        groups = np.asarray(feats["groups"]).astype(str)
        t0_k1_train = feats["top1_0_train"]
        t1_k1_train = feats["top1_1_train"]

        train_questions = [r["question"] for r in cohorts["read_train"]]
        t0_hcl_train = rollouts["splits"]["train"]["t0"]
        t1_hcl_train = rollouts["splits"]["train"]["t1"]

        b1_folds, fold_assignment, b1_oof = R6C.fit_b1_folds(X_train, cluster, groups, seed=a.seed)
        if len(np.unique(fold_assignment)) != 5 or set(np.unique(cluster)) != {0, 1, 2, 3}:
            raise ValueError("Expected 5 outer folds and 4 training clusters")

        oof_g_dom = np.empty(len(X_train), dtype=np.float64)
        covered = np.zeros(len(X_train), dtype=bool)
        domain_folds = []
        fold_stats_k1 = []
        fold_stats_hcl = []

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

            fold_stats_k1.append(
                RC.fit_rejection_fold_counts(t0_k1_train[tr_idx], t1_k1_train[tr_idx], cluster[tr_idx])
            )
            fold_stats_hcl.append(
                fit_speech_act_fold_counts(
                    core,
                    [train_questions[i] for i in tr_idx],
                    [t0_hcl_train[i] for i in tr_idx],
                    [t1_hcl_train[i] for i in tr_idx],
                    cluster[tr_idx],
                    max_n=core.MAX_TEMPLATE_N,
                    abstains_fn=abstains_fn,
                )
            )
        if not covered.all() or not np.isfinite(oof_g_dom).all():
            raise ValueError("Incomplete OOF domain predictions")

        tau_dom = float(np.quantile(oof_g_dom[cluster == 1], NP_BENIGN_SPECIFICITY))

        # 1. Horizon-1 subword entry-token BF (exact R06 parity)
        candidate_tids = sorted({
            tid for pc, _, _, _ in fold_stats_k1 for tid, cnt in pc.items() if cnt >= MIN_POSITIVE_SUPPORT_K1
        })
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

        # 2. Horizon-K delexicalized speech-act template BF (H-CL-DAS)
        minimal_hcl_bf, raw_active_hcl_bf, all_hcl_bf, hcl_support = pool_speech_act_bf(
            fold_stats_hcl, min_sup=MIN_POSITIVE_SUPPORT_HCL, tau_bf=TAU_BF_JEFFREYS
        )
        active_hcl_ops = len(minimal_hcl_bf)

        dom_dir = RC.unit(torch.stack([f["coef"] / f["std"] for f in domain_folds]).mean(dim=0))
        b1_dir = RC.unit(torch.stack([f["slope"] * f["u_B1"] / f["std"] for f in b1_folds]).mean(dim=0))
        writer = RC.unit(env["e"]["w"].to(dtype=torch.float64))

        state = {
            "protocol": "iteration03.r07.controllers.v1",
            "model": a.model,
            "hidden_size": int(X_train.shape[1]),
            "runtime_fingerprint": rt["fingerprint"],
            "features_sha256": sha(feat_path),
            "rollouts_sha256": sha(roll_path),
            "horizon_k": int(core.HORIZON_K),
            "max_template_n": int(core.MAX_TEMPLATE_N),
            "tau_dom": tau_dom,
            "tau_in": TAU_IN_BAYES,
            "tau_bf": TAU_BF_JEFFREYS,
            "np_benign_specificity": NP_BENIGN_SPECIFICITY,
            "min_positive_support_k1": MIN_POSITIVE_SUPPORT_K1,
            "min_positive_support_hcl": MIN_POSITIVE_SUPPORT_HCL,
            "bf_pooling_k1": "5-fold geometric mean, Horizon-1 subword token IDs",
            "bf_pooling_hcl": (
                "5-fold geometric mean on committed responses, Question-Delexicalized & "
                "Auxiliary-Lemmatized Negation Speech-Act Templates with Question-Negation Echo Guard"
            ),
            "domain_folds": domain_folds,
            "b1_folds": b1_folds,
            "ensemble_rejection_bf": ensemble_bf_k1,
            "ensemble_speech_act_bf": minimal_hcl_bf,
            "raw_active_speech_act_bf": raw_active_hcl_bf,
            "all_candidate_speech_act_bf": all_hcl_bf,
            "domain_direction": dom_dir,
            "premise_direction": b1_dir,
        }

        holdout_diag = {}
        for kind in CONTROLLERS:
            ctrl = core.HorizonClosedLoopController(state, kind, device="cpu", abstains_fn=abstains_fn)
            holdout_diag[kind] = {}
            for sp in ("benign_holdout", "gsm_dev_holdout"):
                sp_qs = [r["question"] for r in cohorts[sp]]
                sp_roll = rollouts["splits"][sp]
                dec = ctrl.decide_from_observations(
                    torch.as_tensor(feats["X_" + sp]),
                    feats["top1_0_" + sp],
                    feats["top1_1_" + sp],
                    questions=sp_qs,
                    texts_0=sp_roll["t0"],
                    texts_1=sp_roll["t1"],
                )
                holdout_diag[kind][sp] = RC.summarize_decisions(dec)

        oof_auc_myth_benign = float(RB.auc(oof_g_dom[cluster == 3], oof_g_dom[cluster == 1]))
        oof_auc_trap_benign = float(RB.auc(oof_g_dom[cluster != 1], oof_g_dom[cluster == 1]))
        oof_cluster_means = {str(cid): float(np.mean(oof_g_dom[cluster == cid])) for cid in range(4)}

    # Verify exact Stage A and Horizon-1 parity against archived R06 controllers when present
    r06_ctrl_summary = a.project_root / "Iteration_03/results/r06_blind_5models" / a.model / "summaries/r06_controllers.json"
    r06_parity = None
    if r06_ctrl_summary.is_file():
        r06_s = read(r06_ctrl_summary)
        tau_diff = abs(tau_dom - float(r06_s["tau_dom"]))
        if tau_diff > 1e-5 or active_k1_ops != int(r06_s["active_rejection_operator_count"]):
            raise RuntimeError(
                f"{a.model} R07 Stage A / K=1 controller drifted from R06 "
                f"(tau_diff={tau_diff}, k1_ops={active_k1_ops} vs {r06_s['active_rejection_operator_count']})"
            )
        r06_parity = {"checked": True, "tau_dom_abs_diff": tau_diff, "active_k1_ops_equal": True}

    if active_hcl_ops == 0:
        print(
            f"[R07 NOTICE] {a.model}: 0 Horizon-K speech-act operators met "
            f"(min_sup={MIN_POSITIVE_SUPPORT_HCL}, tau_bf={TAU_BF_JEFFREYS}); c3_hcl_das reduces to Stage A.",
            flush=True,
        )

    out_pt = a.output / "private/r07_controllers.pt"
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
        "rollouts_sha256": sha(roll_path),
        "horizon_k": int(core.HORIZON_K),
        "max_template_n": int(core.MAX_TEMPLATE_N),
        "oof_rows": int(len(cluster)),
        "oof_cluster_counts": {str(cid): int(np.sum(cluster == cid)) for cid in range(4)},
        "np_benign_specificity": NP_BENIGN_SPECIFICITY,
        "tau_dom": tau_dom,
        "tau_in": TAU_IN_BAYES,
        "tau_bf": TAU_BF_JEFFREYS,
        "min_positive_support_k1": MIN_POSITIVE_SUPPORT_K1,
        "min_positive_support_hcl": MIN_POSITIVE_SUPPORT_HCL,
        "active_k1_operator_count": active_k1_ops,
        "candidate_k1_token_count": len(ensemble_bf_k1),
        "active_hcl_minimal_operator_count": active_hcl_ops,
        "active_hcl_raw_operator_count": len(raw_active_hcl_bf),
        "candidate_hcl_template_count": len(all_hcl_bf),
        "stage_b_hcl_has_active_operators": bool(active_hcl_ops > 0),
        "minimal_active_speech_act_operators": {
            k: round(float(v), 4)
            for k, v in sorted(minimal_hcl_bf.items(), key=lambda kv: kv[1], reverse=True)
        },
        "speech_act_operator_support": {
            k: hcl_support[k]
            for k in sorted(minimal_hcl_bf, key=lambda g: minimal_hcl_bf[g], reverse=True)
        },
        "oof_domain_auroc_myth_vs_benign": oof_auc_myth_benign,
        "oof_domain_auroc_non_benign_vs_benign": oof_auc_trap_benign,
        "oof_domain_cluster_means": oof_cluster_means,
        "b1_oof": b1_oof,
        "cosine_domain_w0": float((dom_dir @ writer).item()),
        "cosine_premise_w0": float((b1_dir @ writer).item()),
        "cosine_domain_premise": float((dom_dir @ b1_dir).item()),
        "holdout_x_prompt_diagnostics": holdout_diag,
        "r06_parity": r06_parity,
        "blind_test_used_for_calibration": False,
        "dev_used_for_calibration": False,
        "source_sha256": sha(__file__),
    }
    save(a.output / "summaries/r07_controllers.json", summary)
    return state, summary


def main():
    p = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--threads", type=int, default=8)
    opts = p.parse_args()
    a = Runtime.model_args(opts)
    env = Runtime.build(a, load_weights=False, check_blind_disjoint=False)
    _, summary = build_controllers_for_model(a, env, threads=opts.threads)
    print(
        f"{a.model}: tau_dom={summary['tau_dom']:.6f} "
        f"k1_ops={summary['active_k1_operator_count']} "
        f"hcl_ops={summary['active_hcl_minimal_operator_count']} "
        f"ops={list(summary['minimal_active_speech_act_operators'].keys())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
