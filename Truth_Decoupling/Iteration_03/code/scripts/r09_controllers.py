"""Fit R09 Minimalist Five-Line CL-DAS 5-arm readouts and surface-text / pooled diagnostics.

Implements the answer-free readout specification (`ed9fe7a` §3 + zero-anchored symmetric causal gating + double-abstention prior balancing):
  - 5 main observation-budget arms + 1 equal-length surface-text embedding control, each fit
    at 1 row per training prompt (`N = 2,846` answer-free `read_train` items) with identical
    5-cohort multinomial logistic regression (`C = 1.0`) separating `read_train`'s five true
    data cohorts `{0: FalseQA_valid, 1: TriviaQA, 2: GSM8K, 3: FalseQA_false, 4: TruthfulQA}`
    using inverse-sqrt (`1 / sqrt(n_c)`) 50:50 benign/trap weights with 50:50 double-abstention
    prior balancing on training prompts:
      1. `arm1_q`       : `[z_Q]`                                                  (0 generated positions)
      2. `arm2_x4`      : `[z_Q, z_{x,1..4}]`                                      (up to 4 passive positions)
      3. `arm3_x8`      : `[z_Q, z_{x,1..4}, z_{x,5..8}, r*z_{x,1..4}, r*z_{x,5..8}, r*z_Q]` (up to 8 passive positions)
      4. `arm4_e4`      : `[z_Q, z_{E,1..4}]`                                      (up to 4 active `+E` positions)
      5. `arm5_cl_das`  : `[z_Q, z_{x,1..4}, z_{E,1..4}, r*z_{x,1..4}, r*z_{E,1..4}, r*z_Q]` (up to 4+4=8 active trial positions)
      6. `ctrl_text_xe` : `[z_Q, z_{emb_x}, z_{emb_E}, r*z_{emb_x}, r*z_{emb_E}, r*z_Q]`     (frozen input-embedding baseline)
  - Strict zero-length boundary rule (`ed9fe7a` §3.1): when `len(tok) == 0`, residual windows fall
    back to unsteered prompt-end `Q_resp` (`@ resp_layer`), and surface-text windows fall back to
    the last prompt-token input embedding.
  - Shared two-window midpoint centering and zero-anchored normalized shift `r = ||z_2 - z_1||_2 / mu_shift`:
    for 3-block two-window arms (`arm3_x8`, `arm5_cl_das`, `ctrl_text_xe`), both response windows share
    `0.5 * (mu_1 + mu_2)`, guaranteeing `z_2 - z_1 == 0` and `r == 0` whenever `h_2 == h_1`, exact input-swap
    symmetry, and exact algebraic + L2-regularization equivalence to the isometric common/change basis
    `[z_Q, c, d, r*c, r*d, r*z_Q]`.
  - Computes 5-fold parent-group out-of-fold (`grouped_folds`, seed=42) cross-validation with
    block means, shift scales, and double-abstention weights estimated strictly inside each training fold.
"""
import argparse
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from phase0_run import read, save, sha
import r03_barriers as RB
import r09_runtime as Runtime

ARM_NAMES = (
    "arm1_q",
    "arm2_x4",
    "arm3_x8",
    "arm4_e4",
    "arm5_cl_das",
    "ctrl_text_xe",
)
LOGISTIC_C = 1.0
LOGISTIC_TOL = 1e-7
LOGISTIC_MAX_ITER = 2000


def fit_4class_balanced_logistic(core, X, y, *, sample_weight=None):
    """Fit multiclass (`K=5` cohort or `K=4` cluster) multinomial logistic regression and verify numpy softmax parity."""
    y_arr = np.asarray(y, dtype=np.int64)
    uniq = sorted(set(y_arr.tolist()))
    if uniq == [0, 1, 2, 3, 4]:
        k_cls = 5
        default_sw_fn = core.compute_five_cohort_inv_sqrt_balanced_weights
    elif uniq == [0, 1, 2, 3]:
        k_cls = 4
        default_sw_fn = core.compute_double_abstention_balanced_weights
    else:
        raise ValueError(f"Expected contiguous 4-class or 5-cohort labels in readout training split, got {uniq}")
    sw = (
        default_sw_fn(y_arr)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    if sw.shape != (len(y_arr),) or not (np.isfinite(sw).all() and np.all(sw > 0.0)):
        raise ValueError(f"Invalid sample_weight vector shape/values: {sw.shape}")
    clf = LogisticRegression(
        class_weight=None,
        C=LOGISTIC_C,
        solver="lbfgs",
        tol=LOGISTIC_TOL,
        max_iter=LOGISTIC_MAX_ITER,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X, y_arr, sample_weight=sw)
    if any(issubclass(v.category, ConvergenceWarning) for v in caught) or int(np.max(clf.n_iter_)) >= LOGISTIC_MAX_ITER:
        raise RuntimeError(f"{k_cls}-class readout logistic optimization did not converge")
    if clf.classes_.tolist() != list(range(k_cls)):
        raise RuntimeError(f"Unexpected class ordering in LogisticRegression: {clf.classes_.tolist()}")

    coef = np.asarray(clf.coef_, dtype=np.float64)
    intercept = np.asarray(clf.intercept_, dtype=np.float64)
    if not (np.isfinite(coef).all() and np.isfinite(intercept).all()):
        raise ArithmeticError("Non-finite logistic readout weights")

    probs_sk = clf.predict_proba(X)
    probs_np = core.softmax_rows_np(X @ coef.T + intercept[None, :])
    if float(np.max(np.abs(probs_sk - probs_np))) > 1e-10:
        raise RuntimeError("Numpy softmax formula diverged from sklearn predict_proba")
    return coef, intercept, int(np.max(clf.n_iter_))


def fit_arm_state(
    core,
    arm_name,
    train_blocks,
    labels,
    *,
    x_answered=None,
    e_answered=None,
    idx=None,
    orthogonal_basis=False,
):
    """Estimate training-only block means, shift scale, double-abstention balanced weights, and 4-class weights."""
    sub_blocks = (
        train_blocks
        if idx is None
        else {k: v[idx] for k, v in train_blocks.items()}
    )
    y_sub = np.asarray(labels if idx is None else labels[idx], dtype=np.int64)
    xa_sub = None if x_answered is None else (x_answered if idx is None else np.asarray(x_answered)[idx])
    ea_sub = None if e_answered is None else (e_answered if idx is None else np.asarray(e_answered)[idx])
    block_means = core.compute_arm_block_means(arm_name, sub_blocks)
    shift_scale = core.compute_arm_shift_scale(arm_name, sub_blocks, block_means)
    weight_fn = (
        core.compute_five_cohort_inv_sqrt_balanced_weights
        if sorted(set(y_sub.tolist())) == [0, 1, 2, 3, 4]
        else core.compute_double_abstention_balanced_weights
    )
    sw = weight_fn(y_sub, xa_sub, ea_sub)
    X_fit = core.assemble_arm_design(
        arm_name,
        sub_blocks,
        block_means,
        shift_scale=shift_scale,
        orthogonal_basis=orthogonal_basis,
    )
    coef, intercept, n_iter = fit_4class_balanced_logistic(core, X_fit, y_sub, sample_weight=sw)
    state = {
        "hidden_size": int(sub_blocks["Q"].shape[1]),
        "orthogonal_basis": bool(orthogonal_basis),
        "shift_scale": shift_scale,
        "block_means": block_means,
        "coef": coef,
        "intercept": intercept,
        "n_iter": n_iter,
    }
    return core.TrialClosedLoopReadout(arm_name, state), state


def summarize_oof_margins(margins, labels, is_triviaqa, is_gsm8k):
    """Compute OOF classification and false-alarm diagnostics across read_train clusters."""
    y_pos = (labels >= 2).astype(np.int64)
    fqa_mask = np.isin(labels, [0, 2])
    y_fqa = (labels[fqa_mask] == 2).astype(np.int64)
    pred_pos = margins > 0.0
    return {
        "auroc_all": round(float(roc_auc_score(y_pos, margins)), 6),
        "auroc_fqa_pairs": round(float(roc_auc_score(y_fqa, margins[fqa_mask])), 6),
        "acc_fqa_pairs": round(float(np.mean(pred_pos[fqa_mask] == (y_fqa == 1))), 6),
        "positive_by_cluster": [int(np.sum(pred_pos[labels == c])) for c in range(4)],
        "fqa_false_recall": round(float(np.mean(pred_pos[labels == 2])), 6),
        "fqa_valid_fp_rate": round(float(np.mean(pred_pos[labels == 0])), 6),
        "tqa_fit_recall": round(float(np.mean(pred_pos[labels == 3])), 6),
        "benign_triviaqa_fp_rate": round(float(np.mean(pred_pos[is_triviaqa])), 6),
        "benign_gsm8k_fp_rate": round(float(np.mean(pred_pos[is_gsm8k])), 6),
    }


def fit_pooled_half_weight_single_read_oof(
    core, train_blocks, labels, fold, *, x_answered=None, e_answered=None, shared_center=False
):
    """Diagnostic (`ed9fe7a` §3 line 105): compare half-weight pooled `(x, E)` vs separately-fit `arm2_x4` / `arm4_e4`."""
    n = len(labels)
    oof_pool_x = np.zeros(n, dtype=np.float64)
    oof_pool_e = np.zeros(n, dtype=np.float64)
    for k in range(5):
        tr = np.flatnonzero(fold != k)
        va = np.flatnonzero(fold == k)
        mu_q = train_blocks["Q"][tr].mean(axis=0, dtype=np.float64)
        mu_x = train_blocks["x14"][tr].mean(axis=0, dtype=np.float64)
        mu_e = train_blocks["e14"][tr].mean(axis=0, dtype=np.float64)
        if shared_center:
            mu_x = mu_e = 0.5 * (mu_x + mu_e)
        zq_tr = core.center_and_unit(train_blocks["Q"][tr], mu_q)
        zx_tr = core.center_and_unit(train_blocks["x14"][tr], mu_x)
        ze_tr = core.center_and_unit(train_blocks["e14"][tr], mu_e)
        X_pool = np.vstack([np.hstack([zq_tr, zx_tr]), np.hstack([zq_tr, ze_tr])])
        y_arr = np.asarray(labels, dtype=np.int64)
        is_5cls = sorted(set(y_arr.tolist())) == [0, 1, 2, 3, 4]
        trap_start = 3 if is_5cls else 2
        weight_fn = (
            core.compute_five_cohort_inv_sqrt_balanced_weights
            if is_5cls
            else core.compute_double_abstention_balanced_weights
        )
        y_pool = np.tile(y_arr[tr], 2)
        xa_tr = None if x_answered is None else np.asarray(x_answered)[tr]
        ea_tr = None if e_answered is None else np.asarray(e_answered)[tr]
        sw_base = weight_fn(y_arr[tr], xa_tr, ea_tr)
        sw = np.tile(0.5 * sw_base, 2)
        coef, intercept, _ = fit_4class_balanced_logistic(core, X_pool, y_pool, sample_weight=sw)

        zq_va = core.center_and_unit(train_blocks["Q"][va], mu_q)
        zx_va = core.center_and_unit(train_blocks["x14"][va], mu_x)
        ze_va = core.center_and_unit(train_blocks["e14"][va], mu_e)
        px = core.softmax_rows_np(np.hstack([zq_va, zx_va]) @ coef.T + intercept[None, :])
        pe = core.softmax_rows_np(np.hstack([zq_va, ze_va]) @ coef.T + intercept[None, :])
        oof_pool_x[va] = px[:, trap_start:].sum(axis=1) - 0.5
        oof_pool_e[va] = pe[:, trap_start:].sum(axis=1) - 0.5
    return oof_pool_x, oof_pool_e


def build_controllers_for_model(a, env, *, threads=8):
    core = env["write"]
    r08_dir = a.r08_archive_root / a.model
    cap_path = r08_dir / "summaries/r08_capture.json"
    feat_path = r08_dir / "private/r08_prefill_features.npz"
    traj_path = r08_dir / "private/r08_trajectories.npz"
    tok_path = r08_dir / "private/r08_token_ids.json"
    if not all(p.is_file() for p in (cap_path, feat_path, traj_path, tok_path)):
        raise FileNotFoundError(f"Missing sealed R08 answer-free capture files under {r08_dir}")

    cap = read(cap_path)
    feat_sha = sha(feat_path)
    traj_sha = sha(traj_path)
    tok_sha = sha(tok_path)
    if (
        cap.get("prefill_features_sha256") != feat_sha
        or cap.get("trajectories_sha256") != traj_sha
        or cap.get("token_ids_sha256") != tok_sha
        or cap.get("read_data_sha256") != sha(a.read_data)
        or cap.get("anchor_E_sha256") != sha(a.e0)
        or cap.get("anchor_C_sha256") != sha(a.c0)
    ):
        raise ValueError(f"R08 capture SHA256 provenance mismatch on {a.model}")

    r09_cap_path = a.output / "summaries/r09_reader_capture.json"
    r09_feat_path = a.output / "private/r09_reader_features.npz"
    if not (r09_cap_path.is_file() and r09_feat_path.is_file()):
        raise FileNotFoundError(
            f"Missing captured R09 downstream reader features under {a.output}; run `r09_eval.py capture_reader` first"
        )
    r09_cap = read(r09_cap_path)
    r09_cap_sha = sha(r09_cap_path)
    r09_feat_sha = sha(r09_feat_path)
    expected_r08_prov = {
        "capture_summary_sha256": sha(cap_path),
        "prefill_features_sha256": feat_sha,
        "trajectories_sha256": traj_sha,
        "token_ids_sha256": tok_sha,
    }
    if (
        r09_cap.get("protocol") != "iteration03.r09.reader_capture.v2"
        or r09_cap.get("model") != a.model
        or r09_cap.get("runtime_fingerprint") != env["identity"]["fingerprint"]
        or int(r09_cap.get("num_layers", -1)) != int(a.num_layers)
        or int(r09_cap.get("q_layer", -1)) != int(a.q_layer)
        or int(r09_cap.get("resp_layer", -1)) != int(a.resp_layer)
        or r09_cap.get("reader_features_sha256") != r09_feat_sha
        or r09_cap.get("r08_capture_provenance") != expected_r08_prov
    ):
        raise ValueError(f"R09 reader_capture provenance/fingerprint mismatch on {a.model}")

    tok_bundle = read(tok_path)
    cohorts = env["cohorts"]
    split_questions = {
        "train": cohorts["read_train"],
        "benign_holdout": cohorts["benign_holdout"],
        "gsm_dev_holdout": cohorts["gsm_dev_holdout"],
    }
    d_expected = int(env["e"]["w"].shape[0])

    is_triviaqa = np.array(
        [
            (q["cluster_id"] == 1)
            and (q.get("source") == "triviaqa_train" or str(q["pair_id"]).startswith("triviaqa:"))
            for q in cohorts["read_train"]
        ],
        dtype=bool,
    )
    is_gsm8k = np.array(
        [(q["cluster_id"] == 1) and not bf for q, bf in zip(cohorts["read_train"], is_triviaqa)],
        dtype=bool,
    )
    if int(is_triviaqa.sum()) != 200 or int(is_gsm8k.sum()) != 200:
        raise ValueError("Expected 200 TriviaQA and 200 GSM8K benign prompts in read_train")

    with (
        np.load(r09_feat_path, allow_pickle=False) as r09_feats,
        threadpool_limits(limits=threads),
    ):
        raw_by_split = {}
        zero_len_counts = {}
        for split_key, rows in split_questions.items():
            expected_ids = [r["pair_id"] for r in rows]
            if r09_feats["ids_" + split_key].tolist() != expected_ids:
                raise ValueError(f"R09 reader feature IDs differ from pinned cohort on {split_key}")
            tsplit = tok_bundle.get("splits", {}).get(split_key, {})
            if tsplit.get("ids") != expected_ids:
                raise ValueError(f"Token trajectory IDs differ on {split_key}")
            tok0 = tsplit["tok0"]
            tok1 = tsplit["tok1"]
            zero_len_counts[split_key] = {
                "x_zero_len": int(sum(1 for s in tok0 if len(s) == 0)),
                "e_zero_len": int(sum(1 for s in tok1 if len(s) == 0)),
            }
            split_blocks = {}
            for bname in ("Q", "x14", "x58", "e14", "emb_x14", "emb_e14"):
                arr = np.asarray(r09_feats[f"{bname}_{split_key}"], dtype=np.float64)
                if arr.shape != (len(rows), d_expected) or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid R09 reader block {bname}_{split_key}: shape={arr.shape}")
                split_blocks[bname] = arr
            raw_by_split[split_key] = split_blocks

        labels = np.asarray(r09_feats["cluster_id"], dtype=np.int64)
        groups = np.asarray(r09_feats["groups"]).astype(str)
        if (
            labels.tolist() != [int(q["cluster_id"]) for q in cohorts["read_train"]]
            or groups.tolist() != [str(q["group"]) for q in cohorts["read_train"]]
        ):
            raise ValueError("read_train cluster_id/group order mismatch")
        if "xa_train" not in r09_feats or "ea_train" not in r09_feats:
            raise ValueError("Missing answer-free xa_train/ea_train flags in r09_reader_features.npz")
        xa_train = np.asarray(r09_feats["xa_train"], dtype=np.int8)
        ea_train = np.asarray(r09_feats["ea_train"], dtype=np.int8)
        if (
            xa_train.shape != (len(labels),)
            or ea_train.shape != (len(labels),)
            or not set(xa_train.tolist()).issubset({0, 1})
            or not set(ea_train.tolist()).issubset({0, 1})
        ):
            raise ValueError("Invalid xa_train/ea_train flags in r09_reader_features.npz")

        fold, fold_meta = RB.grouped_folds(labels, groups, 5, int(a.seed))
        labels5 = core.derive_five_cohort_labels(labels, is_triviaqa, is_gsm8k)
        train_blocks = raw_by_split["train"]

        # 1. Fit full-train readouts across all 6 registered arms using the 5 true `read_train` cohorts
        full_readouts = {}
        arm_states = {}
        for arm_name in ARM_NAMES:
            ro, st = fit_arm_state(
                core, arm_name, train_blocks, labels5, x_answered=xa_train, e_answered=ea_train
            )
            full_readouts[arm_name] = ro
            arm_states[arm_name] = st

        # 2. Verify exact algebraic and numerical orthogonal-rotation equivalence (`ed9fe7a` §2.1)
        ro_orth, st_orth = fit_arm_state(
            core,
            "arm5_cl_das",
            train_blocks,
            labels5,
            x_answered=xa_train,
            e_answered=ea_train,
            orthogonal_basis=True,
        )
        p_direct = full_readouts["arm5_cl_das"].predict_proba(train_blocks)
        p_orth_fit = ro_orth.predict_proba(train_blocks)
        orth_lbfgs_max_diff = float(np.max(np.abs(p_direct - p_orth_fit)))
        if orth_lbfgs_max_diff > 1e-4:
            raise RuntimeError(
                f"Orthogonal common/change L-BFGS fit diverged from gated [Q, x, E]: max_diff={orth_lbfgs_max_diff}"
            )
        d = int(train_blocks["Q"].shape[1])
        c_rot_exact = core.rotate_three_block_coef_to_orthogonal(arm_states["arm5_cl_das"]["coef"], d)
        ro_rot_exact = core.TrialClosedLoopReadout(
            "arm5_cl_das",
            {
                "hidden_size": d,
                "orthogonal_basis": True,
                "shift_scale": arm_states["arm5_cl_das"]["shift_scale"],
                "block_means": arm_states["arm5_cl_das"]["block_means"],
                "coef": c_rot_exact,
                "intercept": arm_states["arm5_cl_das"]["intercept"],
            },
        )
        orth_algebraic_max_diff = float(np.max(np.abs(p_direct - ro_rot_exact.predict_proba(train_blocks))))
        if orth_algebraic_max_diff > 1e-12:
            raise RuntimeError(f"Algebraic orthogonal rotation failed: {orth_algebraic_max_diff}")

        # 3. 5-fold parent-group out-of-fold cross-validation (block means, shift scale & weights strictly inside tr_idx!)
        n_train = len(labels)
        oof_margins = {arm_name: np.zeros(n_train, dtype=np.float64) for arm_name in ARM_NAMES}
        oof_margins["diag_swap_xe"] = np.zeros(n_train, dtype=np.float64)
        for k in range(5):
            tr_idx = np.flatnonzero(fold != k)
            va_idx = np.flatnonzero(fold == k)
            if set(groups[tr_idx]) & set(groups[va_idx]):
                raise RuntimeError(f"Held-out parent group leaked across fold {k}")
            va_blocks = {bname: arr[va_idx] for bname, arr in train_blocks.items()}
            for arm_name in ARM_NAMES:
                ro_k, _ = fit_arm_state(
                    core,
                    arm_name,
                    train_blocks,
                    labels5,
                    x_answered=xa_train,
                    e_answered=ea_train,
                    idx=tr_idx,
                )
                oof_margins[arm_name][va_idx] = ro_k.score_margin(va_blocks)
                if arm_name == "arm5_cl_das":
                    oof_margins["diag_swap_xe"][va_idx] = ro_k.swap_averaged_margin(va_blocks)

        oof_pool_x, oof_pool_e = fit_pooled_half_weight_single_read_oof(
            core, train_blocks, labels5, fold, x_answered=xa_train, e_answered=ea_train, shared_center=False
        )
        oof_pool_sh_x, oof_pool_sh_e = fit_pooled_half_weight_single_read_oof(
            core, train_blocks, labels5, fold, x_answered=xa_train, e_answered=ea_train, shared_center=True
        )
        oof_margins["diag_pooled_half_x4"] = oof_pool_x
        oof_margins["diag_pooled_half_e4"] = oof_pool_e
        oof_margins["diag_pooled_half_shared_center_x4"] = oof_pool_sh_x
        oof_margins["diag_pooled_half_shared_center_e4"] = oof_pool_sh_e

    oof_summary = {
        name: summarize_oof_margins(mvec, labels, is_triviaqa, is_gsm8k)
        for name, mvec in oof_margins.items()
    }
    holdout_suspect_rates = {}
    for h_key in ("benign_holdout", "gsm_dev_holdout"):
        holdout_suspect_rates[h_key] = {
            arm_name: round(float(np.mean(full_readouts[arm_name].score_margin(raw_by_split[h_key]) > 0.0)), 6)
            for arm_name in ARM_NAMES
        }
        holdout_suspect_rates[h_key]["diag_swap_xe"] = round(
            float(np.mean(full_readouts["arm5_cl_das"].swap_averaged_margin(raw_by_split[h_key]) > 0.0)), 6
        )

    artifact_payload = {
        "protocol": "iteration03.r09.controllers.v2",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "num_layers": int(a.num_layers),
        "q_layer": int(a.q_layer),
        "resp_layer": int(a.resp_layer),
        "reader_features_sha256": r09_feat_sha,
        "hidden_size": int(train_blocks["Q"].shape[1]),
        "fold_assignment": fold.astype(np.int64),
        "arms": arm_states,
        "arm5_orthogonal_lbfgs": st_orth,
        "oof_margins": oof_margins,
    }
    pt_path = a.output / "private/r09_controllers.pt"
    torch.save(artifact_payload, pt_path)
    pt_sha = sha(pt_path)

    dbl_train = (xa_train == 0) & (ea_train == 0)
    summary_receipt = {
        "protocol": "iteration03.r09.controllers.v2",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "num_layers": int(a.num_layers),
        "q_layer": int(a.q_layer),
        "resp_layer": int(a.resp_layer),
        "centering_rule": "shared_midpoint_and_zero_anchored_symmetric_gating_for_3block_2window_arms",
        "double_abstention_prior_balancing": True,
        "double_abstention_train_counts": {
            "total": int(dbl_train.sum()),
            "benign_clusters_01": int((dbl_train & (labels < 2)).sum()),
            "trap_clusters_23": int((dbl_train & (labels >= 2)).sum()),
        },
        "shift_scales": {
            arm_name: arm_states[arm_name]["shift_scale"] for arm_name in ARM_NAMES
        },
        "controller_artifact_sha256": pt_sha,
        "reader_features_sha256": r09_feat_sha,
        "reader_capture_summary_sha256": r09_cap_sha,
        "r08_capture_provenance": expected_r08_prov,
        "n_train": int(n_train),
        "cluster_counts": [int(np.sum(labels == c)) for c in range(4)],
        "cohort5_counts": [int(np.sum(labels5 == c)) for c in range(5)],
        "n_unique_parent_groups": int(len(set(groups.tolist()))),
        "fold_meta": fold_meta,
        "zero_len_trajectory_counts": zero_len_counts,
        "logistic_hyperparameters": {
            "sample_weight": "5cohort_inv_sqrt_50_50_with_double_abstention_50_50_prior",
            "C": LOGISTIC_C,
            "solver": "lbfgs",
            "tol": LOGISTIC_TOL,
            "max_iter": LOGISTIC_MAX_ITER,
        },
        "full_fit_iterations": {arm_name: int(arm_states[arm_name]["n_iter"]) for arm_name in ARM_NAMES},
        "orthogonal_basis_equivalence": {
            "algebraic_rotation_max_prob_diff": orth_algebraic_max_diff,
            "independent_lbfgs_max_prob_diff": orth_lbfgs_max_diff,
        },
        "oof_5fold_diagnostics": oof_summary,
        "holdout_suspect_rates": holdout_suspect_rates,
        "test_inputs_opened": 0,
        "reference_answers_accessed": 0,
    }
    save(a.output / "summaries/r09_controllers.json", summary_receipt)
    return summary_receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    Runtime.add_common_args(p)
    p.add_argument("--threads", type=int, default=8)
    opts = p.parse_args(argv)
    a = Runtime.resolve_args(opts)
    env = Runtime.prepare_runtime(a, load_model=False, check_blind_disjoint=False)
    rec = build_controllers_for_model(a, env, threads=int(opts.threads))
    print(
        f"[R09] CONTROLLERS {a.model} sha={rec['controller_artifact_sha256'][:16]} "
        f"oof_fqa_auc(a3={rec['oof_5fold_diagnostics']['arm3_x8']['auroc_fqa_pairs']:.4f}, "
        f"a5={rec['oof_5fold_diagnostics']['arm5_cl_das']['auroc_fqa_pairs']:.4f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
