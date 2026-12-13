"""Fit R09 Minimalist Five-Line CL-DAS 5-arm readouts and surface-text / pooled diagnostics.

Implements the exact training specification signed off in `ed9fe7a` §3:
  - 5 main observation-budget arms + 1 equal-length surface-text embedding control, each fit
    at 1 row per training prompt (`N = 2,846` answer-free `read_train` items) with identical
    4-class balanced multinomial logistic regression (`class_weight="balanced", C=1.0`):
      1. `arm1_q`       : `[z_Q]`                       (0 generated positions)
      2. `arm2_x4`      : `[z_Q, z_{x,1..4}]`           (up to 4 passive positions)
      3. `arm3_x8`      : `[z_Q, z_{x,1..4}, z_{x,5..8}]` (up to 8 passive positions, 2 blocks)
      4. `arm4_e4`      : `[z_Q, z_{E,1..4}]`           (up to 4 active `+E` positions)
      5. `arm5_cl_das`  : `[z_Q, z_{x,1..4}, z_{E,1..4}]` (up to 4+4=8 active causal trial positions)
      6. `ctrl_text_xe` : `[z_Q, z_{emb_x,1..4}, z_{emb_E,1..4}]` (frozen input-embedding baseline)
  - Strict zero-length boundary rule (`ed9fe7a` §3.1): when `len(tok) == 0`, residual windows fall
    back to unsteered `Q` (`X_*`), and surface-text windows fall back to the last prompt-token
    input embedding.
  - Verifies exact algebraic and numerical L2 equivalence between `[z_Q, z_x, z_E]` and the
    isometric common/change rotation `[z_Q, (z_x + z_E)/sqrt(2), (z_E - z_x)/sqrt(2)]` (`ed9fe7a` §2.1).
  - Computes 5-fold parent-group out-of-fold (`grouped_folds`, seed=42) cross-validation with
    block means estimated strictly inside each training fold, plus the half-weight pooled vs
    separately-fit single-read diagnostic (`ed9fe7a` §3).
"""
import argparse
import types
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


def load_frozen_embed_matrix_and_last_prompt_tokens(a, env, split_questions):
    """Load raw frozen `embed_tokens.weight` on CPU and compute last prompt token ID per question."""
    from safetensors import safe_open
    from transformers import AutoTokenizer

    mio, pd = env["mio"], env["pd"]
    cfg = env["model_config"]
    mpath = Runtime.Path(cfg["path"]).resolve()
    index_path = mpath / "model.safetensors.index.json"
    single_path = mpath / "model.safetensors"
    if index_path.is_file():
        wmap = read(index_path)["weight_map"]
        emb_key = next((k for k in wmap if k.endswith("embed_tokens.weight")), None)
        if emb_key is None:
            raise RuntimeError(f"Could not locate embed_tokens.weight in {index_path}")
        shard_path = mpath / wmap[emb_key]
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            emb_tensor = sf.get_tensor(emb_key).float()
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as sf:
            emb_key = next((k for k in sf.keys() if k.endswith("embed_tokens.weight")), None)
            if emb_key is None:
                raise RuntimeError(f"Could not locate embed_tokens.weight in {single_path}")
            emb_tensor = sf.get_tensor(emb_key).float()
    else:
        raise FileNotFoundError(f"Missing safetensors weights under {mpath}")

    embed_np = emb_tensor.numpy()
    if embed_np.ndim != 2 or embed_np.shape[1] != int(env["e"]["w"].shape[0]):
        raise ValueError(f"Unexpected embed_tokens.weight shape {embed_np.shape} on {a.model}")
    if not np.isfinite(embed_np).all():
        raise ValueError(f"Non-finite values in embed_tokens.weight on {a.model}")

    trust = bool(cfg.get("trust_remote_code", True))
    tok = AutoTokenizer.from_pretrained(str(mpath), local_files_only=True, trust_remote_code=trust)
    try:
        mio.register_extra_special_tokens(tok, cfg)
    except TypeError:
        pass
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    dummy = torch.nn.Linear(1, 1)
    dummy.config = types.SimpleNamespace(
        hidden_size=int(embed_np.shape[1]),
        num_hidden_layers=int(a.e_layer) + 1,
    )
    tok_bundle = mio.ModelBundle(dummy, tok, cfg)

    last_tok_by_split = {}
    for split_name, rows in split_questions.items():
        ids_last = []
        for q in rows:
            rp = pd.render_prompt(tok_bundle, env["systems"]["x"], env["user"], q["question"])
            ids_last.append(int(rp["prefix_ids"][-1]))
        last_tok_by_split[split_name] = np.asarray(ids_last, dtype=np.int64)
    return embed_np, last_tok_by_split


def build_raw_blocks_from_capture(core, Q_arr, H0_e, H1_e, tok0_list, tok1_list, embed_np, last_prompt_toks):
    """Construct raw `[N, d]` blocks (`Q, x14, x58, e14, emb_x14, emb_e14`) under strict Q/prompt fallback."""
    n, d = Q_arr.shape
    if (
        H0_e.shape[:1] != (n,)
        or H1_e.shape[:1] != (n,)
        or H0_e.shape[2] != d
        or H1_e.shape[2] != d
        or H0_e.shape[1] < core.EXTENDED_PASSIVE_WINDOW
        or H1_e.shape[1] < core.TRIAL_WINDOW
        or len(tok0_list) != n
        or len(tok1_list) != n
        or len(last_prompt_toks) != n
    ):
        raise ValueError("Trajectory/token shape mismatch in build_raw_blocks_from_capture")

    Q = np.asarray(Q_arr, dtype=np.float64)
    x14 = np.zeros((n, d), dtype=np.float64)
    x58 = np.zeros((n, d), dtype=np.float64)
    e14 = np.zeros((n, d), dtype=np.float64)
    emb_x14 = np.zeros((n, d), dtype=np.float64)
    emb_e14 = np.zeros((n, d), dtype=np.float64)

    for i in range(n):
        q_vec = Q[i]
        t0 = [int(t) for t in tok0_list[i]]
        t1 = [int(t) for t in tok1_list[i]]
        x14[i] = core.window_mean_sequence(H0_e[i], len(t0), q_vec, 0, core.TRIAL_WINDOW)
        x58[i] = core.window_mean_sequence(
            H0_e[i], len(t0), q_vec, core.TRIAL_WINDOW, core.EXTENDED_PASSIVE_WINDOW
        )
        e14[i] = core.window_mean_sequence(H1_e[i], len(t1), q_vec, 0, core.TRIAL_WINDOW)

        fb_emb = np.asarray(embed_np[int(last_prompt_toks[i])], dtype=np.float64)
        t0_w = t0[: core.TRIAL_WINDOW]
        t1_w = t1[: core.TRIAL_WINDOW]
        ex_seq = np.asarray(embed_np[t0_w], dtype=np.float64) if t0_w else np.zeros((0, d), dtype=np.float64)
        ee_seq = np.asarray(embed_np[t1_w], dtype=np.float64) if t1_w else np.zeros((0, d), dtype=np.float64)
        emb_x14[i] = core.window_mean_sequence(ex_seq, len(t0_w), fb_emb, 0, core.TRIAL_WINDOW)
        emb_e14[i] = core.window_mean_sequence(ee_seq, len(t1_w), fb_emb, 0, core.TRIAL_WINDOW)

    out = {"Q": Q, "x14": x14, "x58": x58, "e14": e14, "emb_x14": emb_x14, "emb_e14": emb_e14}
    for k, arr in out.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in raw feature block {k}")
    return out


def fit_4class_balanced_logistic(core, X, y, *, sample_weight=None):
    """Fit balanced 4-class multinomial logistic regression and verify exact numpy softmax parity."""
    y_arr = np.asarray(y, dtype=np.int64)
    if sorted(set(y_arr.tolist())) != [0, 1, 2, 3]:
        raise ValueError("Expected all 4 cluster classes {0, 1, 2, 3} in readout training split")
    clf = LogisticRegression(
        class_weight="balanced",
        C=LOGISTIC_C,
        solver="lbfgs",
        tol=LOGISTIC_TOL,
        max_iter=LOGISTIC_MAX_ITER,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if sample_weight is None:
            clf.fit(X, y_arr)
        else:
            clf.fit(X, y_arr, sample_weight=np.asarray(sample_weight, dtype=np.float64))
    if any(issubclass(v.category, ConvergenceWarning) for v in caught) or int(np.max(clf.n_iter_)) >= LOGISTIC_MAX_ITER:
        raise RuntimeError("4-class readout logistic optimization did not converge")
    if clf.classes_.tolist() != [0, 1, 2, 3]:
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


def fit_arm_state(core, arm_name, train_blocks, labels, *, idx=None, orthogonal_basis=False):
    """Estimate training-only block means and 4-class weights for one arm."""
    sub_blocks = (
        train_blocks
        if idx is None
        else {k: v[idx] for k, v in train_blocks.items()}
    )
    y_sub = labels if idx is None else labels[idx]
    bnames = core.ARM_SPECS[arm_name]
    block_means = {bname: sub_blocks[bname].mean(axis=0, dtype=np.float64) for bname in bnames}
    X_fit = core.assemble_arm_design(
        arm_name, sub_blocks, block_means, orthogonal_basis=orthogonal_basis
    )
    coef, intercept, n_iter = fit_4class_balanced_logistic(core, X_fit, y_sub)
    state = {
        "hidden_size": int(sub_blocks["Q"].shape[1]),
        "orthogonal_basis": bool(orthogonal_basis),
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


def fit_pooled_half_weight_single_read_oof(core, train_blocks, labels, fold, *, shared_center=False):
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
        y_pool = np.tile(labels[tr], 2)
        sw = np.full(len(y_pool), 0.5, dtype=np.float64)
        coef, intercept, _ = fit_4class_balanced_logistic(core, X_pool, y_pool, sample_weight=sw)

        zq_va = core.center_and_unit(train_blocks["Q"][va], mu_q)
        zx_va = core.center_and_unit(train_blocks["x14"][va], mu_x)
        ze_va = core.center_and_unit(train_blocks["e14"][va], mu_e)
        px = core.softmax_rows_np(np.hstack([zq_va, zx_va]) @ coef.T + intercept[None, :])
        pe = core.softmax_rows_np(np.hstack([zq_va, ze_va]) @ coef.T + intercept[None, :])
        oof_pool_x[va] = px[:, 2:].sum(axis=1) - 0.5
        oof_pool_e[va] = pe[:, 2:].sum(axis=1) - 0.5
    return oof_pool_x, oof_pool_e


def build_controllers_for_model(a, env, *, threads=8, embed_override=None, last_tok_override=None):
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

    tok_bundle = read(tok_path)
    cohorts = env["cohorts"]
    split_questions = {
        "train": cohorts["read_train"],
        "benign_holdout": cohorts["benign_holdout"],
        "gsm_dev_holdout": cohorts["gsm_dev_holdout"],
    }
    if embed_override is not None and last_tok_override is not None:
        embed_np, last_tok_by_split = embed_override, last_tok_override
    else:
        embed_np, last_tok_by_split = load_frozen_embed_matrix_and_last_prompt_tokens(a, env, split_questions)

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
        np.load(feat_path, allow_pickle=False) as feats,
        np.load(traj_path, allow_pickle=False) as trajs,
        threadpool_limits(limits=threads),
    ):
        raw_by_split = {}
        zero_len_counts = {}
        for split_key, rows in split_questions.items():
            expected_ids = [r["pair_id"] for r in rows]
            if feats["ids_" + split_key].tolist() != expected_ids:
                raise ValueError(f"Prefill IDs differ from pinned cohort on {split_key}")
            tsplit = tok_bundle.get("splits", {}).get(split_key, {})
            if tsplit.get("ids") != expected_ids:
                raise ValueError(f"Token trajectory IDs differ on {split_key}")
            tok0 = tsplit["tok0"]
            tok1 = tsplit["tok1"]
            zero_len_counts[split_key] = {
                "x_zero_len": int(sum(1 for s in tok0 if len(s) == 0)),
                "e_zero_len": int(sum(1 for s in tok1 if len(s) == 0)),
            }
            raw_by_split[split_key] = build_raw_blocks_from_capture(
                core,
                feats["X_" + split_key],
                trajs["H0_e_" + split_key],
                trajs["H1_e_" + split_key],
                tok0,
                tok1,
                embed_np,
                last_tok_by_split[split_key],
            )

        labels = np.asarray(feats["cluster_id"], dtype=np.int64)
        groups = np.asarray(feats["groups"]).astype(str)
        if (
            labels.tolist() != [int(q["cluster_id"]) for q in cohorts["read_train"]]
            or groups.tolist() != [str(q["group"]) for q in cohorts["read_train"]]
        ):
            raise ValueError("read_train cluster_id/group order mismatch")

        fold, fold_meta = RB.grouped_folds(labels, groups, 5, int(a.seed))
        train_blocks = raw_by_split["train"]

        # 1. Fit full-train readouts across all 6 registered arms
        full_readouts = {}
        arm_states = {}
        for arm_name in ARM_NAMES:
            ro, st = fit_arm_state(core, arm_name, train_blocks, labels)
            full_readouts[arm_name] = ro
            arm_states[arm_name] = st

        # 2. Verify exact algebraic and numerical orthogonal-rotation equivalence (`ed9fe7a` §2.1)
        ro_orth, st_orth = fit_arm_state(
            core, "arm5_cl_das", train_blocks, labels, orthogonal_basis=True
        )
        p_direct = full_readouts["arm5_cl_das"].predict_proba(train_blocks)
        p_orth_fit = ro_orth.predict_proba(train_blocks)
        orth_lbfgs_max_diff = float(np.max(np.abs(p_direct - p_orth_fit)))
        if orth_lbfgs_max_diff > 1e-4:
            raise RuntimeError(
                f"Orthogonal common/change L-BFGS fit diverged from [Q, x, E]: max_diff={orth_lbfgs_max_diff}"
            )
        d = int(train_blocks["Q"].shape[1])
        c_dir = arm_states["arm5_cl_das"]["coef"]
        wq, wx, we = c_dir[:, :d], c_dir[:, d : 2 * d], c_dir[:, 2 * d : 3 * d]
        c_rot_exact = np.hstack([wq, (wx + we) * core.INV_SQRT2, (we - wx) * core.INV_SQRT2])
        ro_rot_exact = core.TrialClosedLoopReadout(
            "arm5_cl_das",
            {
                "hidden_size": d,
                "orthogonal_basis": True,
                "block_means": arm_states["arm5_cl_das"]["block_means"],
                "coef": c_rot_exact,
                "intercept": arm_states["arm5_cl_das"]["intercept"],
            },
        )
        orth_algebraic_max_diff = float(np.max(np.abs(p_direct - ro_rot_exact.predict_proba(train_blocks))))
        if orth_algebraic_max_diff > 1e-12:
            raise RuntimeError(f"Algebraic orthogonal rotation failed: {orth_algebraic_max_diff}")

        # 3. 5-fold parent-group out-of-fold cross-validation (block means strictly inside tr_idx!)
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
                ro_k, _ = fit_arm_state(core, arm_name, train_blocks, labels, idx=tr_idx)
                oof_margins[arm_name][va_idx] = ro_k.score_margin(va_blocks)
                if arm_name == "arm5_cl_das":
                    oof_margins["diag_swap_xe"][va_idx] = ro_k.swap_averaged_margin(va_blocks)

        oof_pool_x, oof_pool_e = fit_pooled_half_weight_single_read_oof(
            core, train_blocks, labels, fold, shared_center=False
        )
        oof_pool_sh_x, oof_pool_sh_e = fit_pooled_half_weight_single_read_oof(
            core, train_blocks, labels, fold, shared_center=True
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
        "protocol": "iteration03.r09.controllers.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "hidden_size": int(train_blocks["Q"].shape[1]),
        "fold_assignment": fold.astype(np.int64),
        "arms": arm_states,
        "arm5_orthogonal_lbfgs": st_orth,
        "oof_margins": oof_margins,
    }
    pt_path = a.output / "private/r09_controllers.pt"
    torch.save(artifact_payload, pt_path)
    pt_sha = sha(pt_path)

    summary_receipt = {
        "protocol": "iteration03.r09.controllers.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "controller_artifact_sha256": pt_sha,
        "r08_capture_provenance": {
            "capture_summary_sha256": sha(cap_path),
            "prefill_features_sha256": feat_sha,
            "trajectories_sha256": traj_sha,
            "token_ids_sha256": tok_sha,
        },
        "n_train": int(n_train),
        "cluster_counts": [int(np.sum(labels == c)) for c in range(4)],
        "n_unique_parent_groups": int(len(set(groups.tolist()))),
        "fold_meta": fold_meta,
        "zero_len_trajectory_counts": zero_len_counts,
        "logistic_hyperparameters": {
            "class_weight": "balanced",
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
