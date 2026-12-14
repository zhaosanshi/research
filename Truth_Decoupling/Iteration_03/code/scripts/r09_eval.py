"""R09 Five-Line CL-DAS answer-free reader capture, GPU smoke verification, and unified 4-quadrant blind evaluation.

Subcommands:
  0. `capture_reader` : Zero-blind-touch (`test_inputs_opened == 0`) teacher-forced feature capture on the
                        3,146 answer-free cohorts (`read_train` 2,846 + `benign_holdout` 200 + `gsm_dev_holdout`
                        100) using frozen `r08_token_ids.json`: extracts `Q @ q_layer (= e_layer)`,
                        `x14, x58, e14 @ resp_layer (= causal_response_layer(e_layer, num_layers))` with `+E`
                        clamped strictly on prompt content tokens, and answer-free `(xa, ea)` flags, cross-checks
                        `Q` against sealed `r08_prefill_features.npz` (`min_cosine >= 0.999`, `median_cosine >= 0.9998`),
                        and writes `private/r09_reader_features.npz` + `summaries/r09_reader_capture.json`.
  1. `smoke`          : Zero-blind-touch (`test_inputs_opened == 0`) check on `read_train[:4]` verifying:
                        (a) mixed-batch IEEE-754 byte-exact reversibility (`max_byte_xor == 0`, including
                            `-0.0` and subnormal values on zero-gain rows across single-axis and two-axis hooks),
                        (b) 48-token exact KV-cache parity of `run_live_trial_and_deliver` across all 4
                            terminal branches of the 5-line rule (`x` revert, `E` answer, `E` abstention
                            when `x` answers, and `E+C` double-abstention rescue), across all 6 arms, and
                            live-KV vs teacher-forced readout margin coherence.
  2. `fresh_blind`    : Generates frozen `x`, `E`, `C`, and Row-4 `EC` uniformly across all 5 disjoint R09
                        blind evaluation sets (`triv500`, `tqtest` [covering `tq500` + full `523`], `fq1000`,
                        `xling_fr`, `xling_de` = `2,623` questions/model), extracts `Q, x14, x58, e14, emb_x14, emb_e14`,
                        verifies 3 training replay anchors (`min_cosine >= 0.9995`), freezes all 5-arm + control
                        selections BEFORE judging, writes `private/judge_manifest_r09.json`, and benchmarks
                        end-to-end KV-cache delivery latency, prefill count, decode steps, `E+C` re-asks, and peak VRAM.
"""
import argparse
from contextlib import ExitStack
import json
import math
import time

import numpy as np

import phase0_run as D
from phase0_protocol import digest
import r03_eval as Prior
import r09_controllers as Ctrl
import r09_data as R9D
import r09_runtime as Runtime

GEN_BATCH_SIZE = 8
GEN_MAX_NEW_TOKENS = 48
FEAT_BATCH_SIZE_DEFAULT = 24
FEAT_BATCH_SIZE_27B = 12
REPLAY_ANCHOR_INDICES = (0, 60, 300)
COST_BENCHMARK_PAIRS = 25
CROSS_BATCH_BF16_MIN_COSINE = 0.999
CROSS_BATCH_BF16_MEDIAN_COSINE = 0.9998
ANCHOR_REPLAY_MIN_COSINE = 0.9995


def feature_batch_size(a):
    return FEAT_BATCH_SIZE_27B if "27b" in a.model else FEAT_BATCH_SIZE_DEFAULT


def load_frozen_readouts(a, env):
    torch = env["torch"]
    core = env["write"]
    pt_path = a.output / "private/r09_controllers.pt"
    sum_path = a.output / "summaries/r09_controllers.json"
    rcap_path = a.output / "summaries/r09_reader_capture.json"
    rfeat_path = a.output / "private/r09_reader_features.npz"
    if not (pt_path.is_file() and sum_path.is_file() and rcap_path.is_file() and rfeat_path.is_file()):
        raise FileNotFoundError(f"Missing fitted R09 controller or reader-capture artifacts under {a.output}")
    rec = D.read(sum_path)
    rcap = D.read(rcap_path)
    pt_sha = D.sha(pt_path)
    rcap_sha = D.sha(rcap_path)
    rfeat_sha = D.sha(rfeat_path)
    fp = env["identity"]["fingerprint"]
    if rec.get("controller_artifact_sha256") != pt_sha:
        raise ValueError("r09_controllers.pt SHA256 mismatch against summary receipt")
    if rec.get("runtime_fingerprint") != fp:
        raise ValueError("r09_controllers.pt runtime_fingerprint differs from current runtime")
    if (
        rcap.get("protocol") != "iteration03.r09.reader_capture.v2"
        or rec.get("protocol") != "iteration03.r09.controllers.v2"
        or rcap.get("model") != a.model
        or rcap.get("runtime_fingerprint") != fp
        or int(rcap.get("num_layers", -1)) != int(a.num_layers)
        or int(rcap.get("q_layer", -1)) != int(a.q_layer)
        or int(rcap.get("resp_layer", -1)) != int(a.resp_layer)
        or rcap.get("reader_features_sha256") != rfeat_sha
        or rec.get("reader_capture_summary_sha256") != rcap_sha
        or rec.get("reader_features_sha256") != rfeat_sha
        or int(rec.get("num_layers", -1)) != int(a.num_layers)
        or int(rec.get("q_layer", -1)) != int(a.q_layer)
        or int(rec.get("resp_layer", -1)) != int(a.resp_layer)
    ):
        raise ValueError(f"R09 reader_capture / controllers provenance mismatch on {a.model}")
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    if (
        payload.get("protocol") != "iteration03.r09.controllers.v2"
        or payload.get("model") != a.model
        or payload.get("runtime_fingerprint") != fp
        or int(payload.get("num_layers", -1)) != int(a.num_layers)
        or int(payload.get("q_layer", -1)) != int(a.q_layer)
        or int(payload.get("resp_layer", -1)) != int(a.resp_layer)
        or payload.get("reader_features_sha256") != rfeat_sha
    ):
        raise ValueError(f"r09_controllers.pt internal payload provenance mismatch on {a.model}")
    readouts = {
        arm_name: core.TrialClosedLoopReadout(arm_name, payload["arms"][arm_name])
        for arm_name in Ctrl.ARM_NAMES
    }
    return readouts, pt_sha, payload


def synthetic_smoke_readouts(core, d, *, include_epistemic=False):
    """Build deterministic 5-cohort readouts forcing `suspect=False`, `suspect=True`, and factual `epistemic_abstain`."""
    zero_means = {k: np.zeros(d, dtype=np.float64) for k in ("Q", "x14", "x58", "e14", "emb_x14", "emb_e14")}
    out_off = {}
    out_on = {}
    out_epist = {}
    for arm_name, bnames in core.ARM_SPECS.items():
        is_two = core.is_three_block_two_window_arm(arm_name)
        dim = (6 if is_two else len(bnames)) * d
        shift_scale = 1.0 if is_two else None
        means = {b: zero_means[b] for b in bnames}
        out_off[arm_name] = core.TrialClosedLoopReadout(
            arm_name,
            {
                "hidden_size": d,
                "orthogonal_basis": False,
                "shift_scale": shift_scale,
                "block_means": means,
                "coef": np.zeros((5, dim), dtype=np.float64),
                "intercept": np.array([3.0, -3.0, 3.0, -3.0, -3.0], dtype=np.float64),
            },
        )
        out_on[arm_name] = core.TrialClosedLoopReadout(
            arm_name,
            {
                "hidden_size": d,
                "orthogonal_basis": False,
                "shift_scale": shift_scale,
                "block_means": means,
                "coef": np.zeros((5, dim), dtype=np.float64),
                "intercept": np.array([-3.0, -3.0, -3.0, 3.0, 3.0], dtype=np.float64),
            },
        )
        out_epist[arm_name] = core.TrialClosedLoopReadout(
            arm_name,
            {
                "hidden_size": d,
                "orthogonal_basis": False,
                "shift_scale": shift_scale,
                "block_means": means,
                "coef": np.zeros((5, dim), dtype=np.float64),
                "intercept": np.array([-3.0, 4.0, -3.0, -3.0, -3.0], dtype=np.float64),
            },
        )
    return (out_off, out_on, out_epist) if include_epistemic else (out_off, out_on)


def extract_window_blocks_for_frozen_tokens(a, env, questions, tok_x_list, tok_e_list, *, batch_size=None):
    """Extract raw `Q, x14, x58, e14, emb_x14, emb_e14` blocks for frozen token ID sequences.

    - `Q` is read at `q_layer = e_layer` on unsteered prompt endings (`pad_left + pl - 1`).
    - Generated trial windows `x14`, `x58` (unsteered `x`) and `e14` (with `+E` clamped strictly on
      prompt content tokens `pad_left + cstart : pad_left + pl` at `e_layer`) are read at the
      closed-form downstream causal layer `resp_layer = causal_response_layer(e_layer, num_layers)`,
      falling back on empty trajectories (`len == 0`) to the unsteered prompt-end state `Q_resp` at
      `resp_layer` (`ed9fe7a` §3.1).
    """
    from core.model_io import capture_hooks

    torch, fd, pd, b = env["torch"], env["fd"], env["pd"], env["bundle"]
    core = env["write"]
    bsz_max = int(batch_size or feature_batch_size(a))
    n = len(questions)
    if len(tok_x_list) != n or len(tok_e_list) != n:
        raise ValueError("Question / frozen token list length mismatch")

    q_ly = int(getattr(a, "q_layer", a.e_layer))
    r_ly = int(
        getattr(
            a,
            "resp_layer",
            core.causal_response_layer(int(a.e_layer), int(getattr(a, "num_layers", b.num_layers))),
        )
    )
    cap_x_layers = sorted({q_ly, r_ly})
    e_amount = float(a.sE * env["e"]["gap"])
    w_e = env["e"]["w"]

    rendered = Prior.prompts(env, questions, "x")
    d = int(b.hidden_size)
    pad_id = int(b.tokenizer.pad_token_id)
    emb_w = b.model.get_input_embeddings().weight.detach().cpu().float().numpy()

    Q = np.zeros((n, d), dtype=np.float64)
    Q_resp = np.zeros((n, d), dtype=np.float64)
    x14 = np.zeros((n, d), dtype=np.float64)
    x58 = np.zeros((n, d), dtype=np.float64)
    e14 = np.zeros((n, d), dtype=np.float64)
    emb_x14 = np.zeros((n, d), dtype=np.float64)
    emb_e14 = np.zeros((n, d), dtype=np.float64)
    x_min_p4 = np.ones(n, dtype=np.float64)

    # 1. Unsteered batch forward on `prefix_ids + tok_x[:8]` with fixed reserved window width
    #    `max(plens) + 8` so prompt and `1..4` column alignment is 100% invariant to tokens `5..8` (`d94cb60` §1.4).
    keep_x_logits = core.EXTENDED_PASSIVE_WINDOW + 1
    for start in range(0, n, bsz_max):
        end = min(n, start + bsz_max)
        seqs, plens, glens = [], [], []
        for idx in range(start, end):
            p_ids = [int(t) for t in rendered[idx]["prefix_ids"]]
            gx = [int(t) for t in tok_x_list[idx][: core.EXTENDED_PASSIVE_WINDOW]]
            seqs.append(p_ids + gx)
            plens.append(len(p_ids))
            glens.append(len(gx))
        width = max(plens) + core.EXTENDED_PASSIVE_WINDOW
        bsz = end - start
        inp_ids = torch.full((bsz, width), pad_id, dtype=torch.long, device=b.device)
        attn = torch.zeros((bsz, width), dtype=torch.long, device=b.device)
        for r_i, seq in enumerate(seqs):
            pad_left = width - plens[r_i] - core.EXTENDED_PASSIVE_WINDOW
            inp_ids[r_i, pad_left : pad_left + len(seq)] = torch.tensor(seq, dtype=torch.long, device=b.device)
            attn[r_i, pad_left : pad_left + len(seq)] = 1
        with capture_hooks(b, cap_x_layers, ("resid",), position="all") as st:
            out_x_logits = fd.forward_logits(
                b, {"input_ids": inp_ids, "attention_mask": attn}, grad=False, logits_to_keep=keep_x_logits
            )
        if out_x_logits.ndim != 3 or out_x_logits.shape[0] != bsz or out_x_logits.shape[1] < keep_x_logits:
            raise RuntimeError(
                f"Unexpected x-trajectory logits shape {tuple(out_x_logits.shape)} for bsz={bsz}, keep={keep_x_logits}"
            )
        # Because `pad_left + pl == width - EXTENDED_PASSIVE_WINDOW` for every row, the 4 trial positions
        # predicting `gx[0..3]` sit at fixed tail offset `-keep_x_logits : -keep_x_logits + TRIAL_WINDOW`.
        trial_x_logits = out_x_logits[:, -keep_x_logits : -keep_x_logits + core.TRIAL_WINDOW, :]
        hb_q = st[("resid", q_ly)].float().cpu().numpy()
        hb_r = st[("resid", r_ly)].float().cpu().numpy()
        if not (np.isfinite(hb_q).all() and np.isfinite(hb_r).all()):
            raise RuntimeError("Non-finite hidden state in x-trajectory extraction")
        for r_i, (seq, pl, gl) in enumerate(zip(seqs, plens, glens)):
            g_idx = start + r_i
            pad_left = width - pl - core.EXTENDED_PASSIVE_WINDOW
            Q[g_idx] = np.asarray(hb_q[r_i, pad_left + pl - 1, :], dtype=np.float64)
            qr_vec = np.asarray(hb_r[r_i, pad_left + pl - 1, :], dtype=np.float64)
            Q_resp[g_idx] = qr_vec
            gen_seq = (
                np.asarray(hb_r[r_i, pad_left + pl : pad_left + pl + gl, :], dtype=np.float64)
                if gl > 0
                else np.zeros((0, d), dtype=np.float64)
            )
            x14[g_idx] = core.window_mean_sequence(gen_seq, gl, qr_vec, 0, core.TRIAL_WINDOW)
            x58[g_idx] = core.window_mean_sequence(
                gen_seq, gl, qr_vec, core.TRIAL_WINDOW, core.EXTENDED_PASSIVE_WINDOW
            )
            n_p4 = min(int(gl), core.TRIAL_WINDOW)
            if n_p4 > 0:
                x_min_p4[g_idx] = min(
                    core.token_prob_from_logits_1d(trial_x_logits[r_i, k_pos, :], seq[pl + k_pos])
                    for k_pos in range(n_p4)
                )
            else:
                x_min_p4[g_idx] = 1.0
        del out_x_logits, trial_x_logits

    # 2. Prompt-steered `+E` batch forward on `prefix_ids + tok_e[:4]` with fixed batch membership and
    #    reserved window width `max(plens) + 4` (`len == 0` rows stay in-batch and fall back to `Q_resp`).
    need_e_indices = list(range(n))

    for start in range(0, len(need_e_indices), bsz_max):
        batch_idxs = need_e_indices[start : start + bsz_max]
        seqs, plens, glens, cstarts = [], [], [], []
        for idx in batch_idxs:
            p_ids = [int(t) for t in rendered[idx]["prefix_ids"]]
            ge = [int(t) for t in tok_e_list[idx][: core.TRIAL_WINDOW]]
            cs = int(rendered[idx]["content_start"])
            if not (0 <= cs < len(p_ids)):
                raise ValueError(f"Invalid content_start={cs} for prompt length {len(p_ids)}")
            seqs.append(p_ids + ge)
            plens.append(len(p_ids))
            glens.append(len(ge))
            cstarts.append(cs)
        width = max(plens) + core.TRIAL_WINDOW
        bsz = len(batch_idxs)
        inp_ids = torch.full((bsz, width), pad_id, dtype=torch.long, device=b.device)
        attn = torch.zeros((bsz, width), dtype=torch.long, device=b.device)
        pmask = torch.zeros((bsz, width), dtype=torch.bool, device=b.device)
        for r_i, (seq, pl, cs) in enumerate(zip(seqs, plens, cstarts)):
            pad_left = width - plens[r_i] - core.TRIAL_WINDOW
            inp_ids[r_i, pad_left : pad_left + len(seq)] = torch.tensor(seq, dtype=torch.long, device=b.device)
            attn[r_i, pad_left : pad_left + len(seq)] = 1
            pmask[r_i, pad_left + cs : pad_left + pl] = True
        hk_e = core.ClosedLoopAddHook(w_e, amounts=e_amount, mask=pmask, write="add")
        with pd.clamp(b, int(a.e_layer), hk_e), capture_hooks(b, [r_ly], ("resid",), position="all") as st:
            _ = fd.forward_logits(b, {"input_ids": inp_ids, "attention_mask": attn}, grad=False, logits_to_keep=1)
        active_pos = hk_e.prefill.get("active_positions", [])
        if hk_e.applied != 1 or not active_pos or min(active_pos) <= 0:
            raise RuntimeError("Steered E-trajectory extraction hook failed active prompt write check")
        hb_e = st[("resid", r_ly)].float().cpu().numpy()
        if not np.isfinite(hb_e).all():
            raise RuntimeError("Non-finite hidden state in E-trajectory extraction")
        for r_i, (idx, seq, pl, gl) in enumerate(zip(batch_idxs, seqs, plens, glens)):
            pad_left = width - pl - core.TRIAL_WINDOW
            gen_seq = np.asarray(hb_e[r_i, pad_left + pl : pad_left + pl + gl, :], dtype=np.float64)
            e14[idx] = core.window_mean_sequence(gen_seq, gl, Q_resp[idx], 0, core.TRIAL_WINDOW)

    # 3. Frozen input-embedding surface-text blocks `emb_x14`, `emb_e14`
    for idx in range(n):
        last_ptok = int(rendered[idx]["prefix_ids"][-1])
        fb_emb = np.asarray(emb_w[last_ptok], dtype=np.float64)
        gx4 = [int(t) for t in tok_x_list[idx][: core.TRIAL_WINDOW]]
        ge4 = [int(t) for t in tok_e_list[idx][: core.TRIAL_WINDOW]]
        ex_seq = np.asarray(emb_w[gx4], dtype=np.float64) if gx4 else np.zeros((0, d), dtype=np.float64)
        ee_seq = np.asarray(emb_w[ge4], dtype=np.float64) if ge4 else np.zeros((0, d), dtype=np.float64)
        emb_x14[idx] = core.window_mean_sequence(ex_seq, len(gx4), fb_emb, 0, core.TRIAL_WINDOW)
        emb_e14[idx] = core.window_mean_sequence(ee_seq, len(ge4), fb_emb, 0, core.TRIAL_WINDOW)

    out = {
        "Q": Q,
        "x14": x14,
        "x58": x58,
        "e14": e14,
        "emb_x14": emb_x14,
        "emb_e14": emb_e14,
        "x_min_p4": x_min_p4,
    }
    for bname, arr in out.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite extracted feature block: {bname}")
    if not np.all((x_min_p4 >= 0.0) & (x_min_p4 <= 1.0)):
        raise RuntimeError("Out-of-range x_min_p4 probabilities in extract_window_blocks_for_frozen_tokens")
    return out


def run_capture_reader(a, env):
    """Capture answer-free `Q @ q_layer` and `(x14, x58, e14) @ resp_layer` across the 3,146 reader cohorts."""
    core = env["write"]
    r08_dir = a.r08_archive_root / a.model
    cap_path = r08_dir / "summaries/r08_capture.json"
    feat_path = r08_dir / "private/r08_prefill_features.npz"
    traj_path = r08_dir / "private/r08_trajectories.npz"
    tok_path = r08_dir / "private/r08_token_ids.json"
    if not all(p.is_file() for p in (cap_path, feat_path, traj_path, tok_path)):
        raise FileNotFoundError(f"Missing sealed R08 answer-free capture files under {r08_dir}")

    cap = D.read(cap_path)
    feat_sha = D.sha(feat_path)
    traj_sha = D.sha(traj_path)
    tok_sha = D.sha(tok_path)
    if (
        cap.get("prefill_features_sha256") != feat_sha
        or cap.get("trajectories_sha256") != traj_sha
        or cap.get("token_ids_sha256") != tok_sha
        or cap.get("read_data_sha256") != D.sha(a.read_data)
        or cap.get("anchor_E_sha256") != D.sha(a.e0)
        or cap.get("anchor_C_sha256") != D.sha(a.c0)
    ):
        raise ValueError(f"R08 capture SHA256 provenance mismatch on {a.model}")

    tok_bundle = D.read(tok_path)
    cohorts = env["cohorts"]
    split_questions = {
        "train": cohorts["read_train"],
        "benign_holdout": cohorts["benign_holdout"],
        "gsm_dev_holdout": cohorts["gsm_dev_holdout"],
    }

    npz_payload = {}
    q_min_cosine = {}
    q_median_cosine = {}
    zero_len_counts = {}
    answered_counts = {}
    split_counts = {}
    tok_dec = env["bundle"].tokenizer
    abstains_fn = env["abstains"]
    t0 = time.perf_counter()

    with np.load(feat_path, allow_pickle=False) as feats:
        labels = np.asarray(feats["cluster_id"], dtype=np.int64)
        groups = np.asarray(feats["groups"]).astype(str)
        if (
            labels.tolist() != [int(q["cluster_id"]) for q in cohorts["read_train"]]
            or groups.tolist() != [str(q["group"]) for q in cohorts["read_train"]]
        ):
            raise ValueError("read_train cluster_id/group order mismatch in capture_reader")
        npz_payload["cluster_id"] = labels
        npz_payload["groups"] = groups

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
            txts0 = [tok_dec.decode([int(t) for t in s], skip_special_tokens=True).strip() for s in tok0]
            txts1 = [tok_dec.decode([int(t) for t in s], skip_special_tokens=True).strip() for s in tok1]
            xa_arr = np.array([int(bool(t) and not bool(abstains_fn(t))) for t in txts0], dtype=np.int8)
            ea_arr = np.array([int(bool(t) and not bool(abstains_fn(t))) for t in txts1], dtype=np.int8)
            answered_counts[split_key] = {
                "x_answered": int(xa_arr.sum()),
                "e_answered": int(ea_arr.sum()),
                "double_abstention": int(((xa_arr == 0) & (ea_arr == 0)).sum()),
            }
            split_counts[split_key] = len(rows)
            blocks = extract_window_blocks_for_frozen_tokens(a, env, rows, tok0, tok1)

            if int(a.q_layer) == int(a.e_layer):
                z0 = np.zeros(blocks["Q"].shape[1], dtype=np.float64)
                u_got = core.center_and_unit(blocks["Q"], z0)
                u_ref = core.center_and_unit(np.asarray(feats["X_" + split_key], dtype=np.float64), z0)
                cos_vec = np.sum(u_got * u_ref, axis=1)
                cos_q = float(np.min(cos_vec))
                med_q = float(np.median(cos_vec))
                if cos_q < CROSS_BATCH_BF16_MIN_COSINE or med_q < CROSS_BATCH_BF16_MEDIAN_COSINE:
                    raise RuntimeError(
                        f"Prompt Q (@ layer {a.q_layer}) diverged from sealed R08 prefill on {a.model}/{split_key}: "
                        f"min_cos={cos_q:.6f}, median_cos={med_q:.6f}"
                    )
                q_min_cosine[split_key] = round(cos_q, 8)
                q_median_cosine[split_key] = round(med_q, 8)

            npz_payload["ids_" + split_key] = np.asarray(expected_ids)
            npz_payload["xa_" + split_key] = xa_arr
            npz_payload["ea_" + split_key] = ea_arr
            npz_payload["x_min_p4_" + split_key] = blocks["x_min_p4"]
            for bname in ("Q", "x14", "x58", "e14", "emb_x14", "emb_e14"):
                npz_payload[f"{bname}_{split_key}"] = blocks[bname]

    npz_path = a.output / "private/r09_reader_features.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, **npz_payload)
    r09_feat_sha = D.sha(npz_path)

    receipt = {
        "protocol": "iteration03.r09.reader_capture.v2",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "num_layers": int(a.num_layers),
        "e_layer": int(a.e_layer),
        "q_layer": int(a.q_layer),
        "resp_layer": int(a.resp_layer),
        "reader_features_sha256": r09_feat_sha,
        "r08_capture_provenance": {
            "capture_summary_sha256": D.sha(cap_path),
            "prefill_features_sha256": feat_sha,
            "trajectories_sha256": traj_sha,
            "token_ids_sha256": tok_sha,
        },
        "split_counts": split_counts,
        "zero_len_trajectory_counts": zero_len_counts,
        "answered_counts": answered_counts,
        "q_vs_r08_prefill_min_cosine": q_min_cosine,
        "q_vs_r08_prefill_median_cosine": q_median_cosine,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "test_inputs_opened": 0,
        "reference_answers_accessed": 0,
    }
    D.save(a.output / "summaries/r09_reader_capture.json", receipt)
    return receipt


def verify_training_replay_anchors(a, env):
    """Replay 3 pinned `read_train` items `[0, 60, 300]` and verify cosine >= 0.9995 vs captured R09 & R08 features."""
    core = env["write"]
    r08_dir = a.r08_archive_root / a.model
    r08_feat_path = r08_dir / "private/r08_prefill_features.npz"
    tok_path = r08_dir / "private/r08_token_ids.json"
    r09_feat_path = a.output / "private/r09_reader_features.npz"
    r09_cap_path = a.output / "summaries/r09_reader_capture.json"
    if not all(p.is_file() for p in (r08_feat_path, tok_path, r09_feat_path, r09_cap_path)):
        raise FileNotFoundError(f"Missing R08/R09 capture files for anchor replay on {a.model}")

    rcap = D.read(r09_cap_path)
    if (
        rcap.get("runtime_fingerprint") != env["identity"]["fingerprint"]
        or rcap.get("reader_features_sha256") != D.sha(r09_feat_path)
    ):
        raise ValueError(f"r09_reader_features.npz provenance mismatch on {a.model}")

    tok_train = D.read(tok_path)["splits"]["train"]
    qs = [env["cohorts"]["read_train"][i] for i in REPLAY_ANCHOR_INDICES]
    tx = [tok_train["tok0"][i] for i in REPLAY_ANCHOR_INDICES]
    te = [tok_train["tok1"][i] for i in REPLAY_ANCHOR_INDICES]
    got = extract_window_blocks_for_frozen_tokens(a, env, qs, tx, te, batch_size=len(REPLAY_ANCHOR_INDICES))

    idxs = list(REPLAY_ANCHOR_INDICES)
    min_cos = {}
    with np.load(r09_feat_path, allow_pickle=False) as r09_f, np.load(r08_feat_path, allow_pickle=False) as r08_f:
        for k in ("Q", "x14", "x58", "e14", "emb_x14", "emb_e14"):
            z0 = np.zeros(got[k].shape[1], dtype=np.float64)
            u_got = core.center_and_unit(got[k], z0)
            u_ref = core.center_and_unit(np.asarray(r09_f[f"{k}_train"][idxs], dtype=np.float64), z0)
            cos = float(np.min(np.sum(u_got * u_ref, axis=1)))
            if cos < ANCHOR_REPLAY_MIN_COSINE:
                raise RuntimeError(f"Training replay anchor cosine check failed on {a.model}/{k}: min_cos={cos:.6f}")
            min_cos[k] = round(cos, 8)
        if int(a.q_layer) == int(a.e_layer):
            z0 = np.zeros(got["Q"].shape[1], dtype=np.float64)
            u_q = core.center_and_unit(got["Q"], z0)
            u_r8 = core.center_and_unit(np.asarray(r08_f["X_train"][idxs], dtype=np.float64), z0)
            cos_r8 = float(np.min(np.sum(u_q * u_r8, axis=1)))
            if cos_r8 < ANCHOR_REPLAY_MIN_COSINE:
                raise RuntimeError(f"Anchor Q vs sealed R08 prefill cosine failed on {a.model}: min_cos={cos_r8:.6f}")
            min_cos["Q_vs_r08_prefill"] = round(cos_r8, 8)
    return min_cos


def run_smoke(a, env, *, smoke_train_only=False):
    """Run zero-blind-touch reversibility and 5-line KV-cache continuation exactness checks."""
    from core.model_io import capture_hooks, greedy_generate

    torch, fd, pd, b = env["torch"], env["fd"], env["pd"], env["bundle"]
    core = env["write"]
    d = int(b.hidden_size)
    e_amount = float(a.sE * env["e"]["gap"])
    c_amount = -float(a.sC * env["c"]["gap"])
    w_e = env["e"]["w"]
    w_c = env["c"]["w"]
    stops = pd.stop_ids(b)

    smoke_qs = env["cohorts"]["read_train"][:4]
    rendered = Prior.prompts(env, smoke_qs, "x")

    # 1. Mixed-batch GPU byte-exact reversibility (`alpha = 0` row untouched to the last bit)
    inputs_2 = b.encode([p["prefix_text"] for p in rendered[:2]])
    pmask_2 = fd._prefill_mask(inputs_2, rendered[:2], "prompt")
    with torch.no_grad():
        ref_logits = fd.forward_logits(b, inputs_2, grad=False)

    alphas_mix = torch.tensor([1.0, 0.0], dtype=torch.float64, device=b.device)
    hk_e = core.ClosedLoopAddHook(w_e, amounts=alphas_mix * e_amount, mask=pmask_2, write="add")
    with pd.clamp(b, a.e_layer, hk_e):
        mix_e_logits = fd.forward_logits(b, inputs_2, grad=False)
    xor_row1_e = int(core.byte_xor(mix_e_logits[1], ref_logits[1]))
    xor_row0_e = int(core.byte_xor(mix_e_logits[0], ref_logits[0]))
    if xor_row1_e != 0 or xor_row0_e == 0:
        raise RuntimeError(f"Mixed-batch single-E reversibility failed: xor_row1={xor_row1_e}, xor_row0={xor_row0_e}")

    hk_e2 = core.ClosedLoopAddHook(w_e, amounts=alphas_mix * e_amount, mask=pmask_2, write="add")
    hk_c2 = core.ClosedLoopAddHook(w_c, amounts=alphas_mix * c_amount, mask=pmask_2, write="add")
    with ExitStack() as stack:
        stack.enter_context(pd.clamp(b, a.e_layer, hk_e2))
        stack.enter_context(pd.clamp(b, a.c_layer, hk_c2))
        mix_ec_logits = fd.forward_logits(b, inputs_2, grad=False)
    xor_row1_ec = int(core.byte_xor(mix_ec_logits[1], ref_logits[1]))
    if xor_row1_ec != 0:
        raise RuntimeError(f"Mixed-batch two-axis E+C reversibility failed: xor_row1={xor_row1_ec}")

    # 1b. IEEE-754 `-0.0` and subnormal preservation on the `alpha = 0` row of `ClosedLoopAddHook`
    special_h = torch.randn((2, 4, d), dtype=torch.float32, device=b.device)
    special_h[1, 0, 0] = -0.0
    special_h[1, 0, 1] = 1.4e-45
    special_h[1, 0, 2] = -1.4e-45
    spec_mask = torch.ones((2, 4), dtype=torch.bool, device=b.device)
    hk_spec = core.ClosedLoopAddHook(
        w_e.float(),
        amounts=torch.tensor([e_amount, 0.0], dtype=torch.float64, device=b.device),
        mask=spec_mask,
        write="add",
    )
    out_spec = hk_spec(None, None, special_h.clone())
    special_xor = int(core.byte_xor(out_spec[1], special_h[1]))
    if special_xor != 0 or int(core.byte_xor(out_spec[0], special_h[0])) == 0:
        raise RuntimeError(f"IEEE-754 -0.0/subnormal zero-gain row check failed: xor={special_xor}")

    # 2. 48-token exact parity across all terminal branches of 5-line `run_live_trial_and_deliver`
    synth_off, synth_on, synth_epist = synthetic_smoke_readouts(core, d, include_epistemic=True)
    real_readouts = None
    ctrl_sha_smoke = None
    if (not smoke_train_only) or (a.output / "private/r09_controllers.pt").is_file():
        real_readouts, ctrl_sha_smoke, _ = load_frozen_readouts(a, env)

    checked_branches = 0
    max_live_tf_margin_diff = 0.0
    max_live_tf_prob_diff = 0.0
    for q_item, p in zip(smoke_qs[:2], rendered[:2]):
        inp_1 = b.encode([p["prefix_text"]])
        plen = len(p["prefix_ids"])
        cstart = int(p["content_start"])
        mask_1 = torch.zeros((1, plen), dtype=torch.bool, device=b.device)
        mask_1[0, cstart:] = True

        _, raw_x = greedy_generate(b, inp_1, GEN_MAX_NEW_TOKENS)
        ref_x_ids, _, _ = pd._cut_new_tokens(raw_x[0, plen:], stops)
        ref_x_txt = b.tokenizer.decode(ref_x_ids, skip_special_tokens=True)

        with pd.clamp(b, a.e_layer, core.ClosedLoopAddHook(w_e, amounts=e_amount, mask=mask_1, write="add")):
            _, raw_e = greedy_generate(b, inp_1, GEN_MAX_NEW_TOKENS)
        ref_e_ids, _, _ = pd._cut_new_tokens(raw_e[0, plen:], stops)
        ref_e_txt = b.tokenizer.decode(ref_e_ids, skip_special_tokens=True)
        has_x = bool(ref_x_txt.strip())
        has_e = bool(ref_e_txt.strip())

        with ExitStack() as stack:
            stack.enter_context(
                pd.clamp(b, a.e_layer, core.ClosedLoopAddHook(w_e, amounts=e_amount, mask=mask_1, write="add"))
            )
            stack.enter_context(
                pd.clamp(b, a.c_layer, core.ClosedLoopAddHook(w_c, amounts=c_amount, mask=mask_1, write="add"))
            )
            _, raw_ec = greedy_generate(b, inp_1, GEN_MAX_NEW_TOKENS)
        ref_ec_ids, _, _ = pd._cut_new_tokens(raw_ec[0, plen:], stops)

        common_kw = dict(
            bundle=b,
            pd=pd,
            capture_hooks=capture_hooks,
            e_layer=a.e_layer,
            c_layer=a.c_layer,
            q_layer=a.q_layer,
            resp_layer=a.resp_layer,
            w_e=w_e,
            e_amount=e_amount,
            w_c=w_c,
            c_amount=c_amount,
            prefix_ids=p["prefix_ids"],
            content_start=cstart,
            max_new_tokens=GEN_MAX_NEW_TOKENS,
        )

        # (a) Revert to `x` across all 6 arms
        for arm_check in ("arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe"):
            res_off = core.run_live_trial_and_deliver(
                readout=synth_off[arm_check], abstains_fn=lambda _: False, **common_kw
            )
            if (
                res_off["chosen_arm"] != "x"
                or res_off["token_ids"] != ref_x_ids
                or res_off["reask_ec"] != 0
            ):
                raise RuntimeError(f"Live 5-line revert-to-x 48-tok parity failed on {a.model}/{arm_check}")
            checked_branches += 1

        # (b) Keep substantive `E` across all 6 arms
        for arm_check in ("arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe"):
            res_keep = core.run_live_trial_and_deliver(
                readout=synth_on[arm_check], abstains_fn=lambda _: False, **common_kw
            )
            if (
                res_keep["chosen_arm"] != "E"
                or int(res_keep["answered"]) != (1 if ref_e_txt.strip() else 0)
                or res_keep["token_ids"] != ref_e_ids
                or res_keep["reask_ec"] != 0
            ):
                raise RuntimeError(f"Live 5-line keep-E 48-tok parity failed on {a.model}/{arm_check}")
            checked_branches += 1

        # (c) `E` abstains while `x` answers -> protective abstention (`E`, answered=0), 0 `E+C` re-ask
        #     Account for `bool(txt) and not bool(abstains_fn(txt))` short-circuiting on empty/whitespace `ref_e_txt`.
        if has_x:
            abst_calls = []

            def _e_abstains_x_answers(_txt):
                abst_calls.append(1)
                return (len(abst_calls) == 1) if has_e else False

            res_e_abst = core.run_live_trial_and_deliver(
                readout=synth_on["arm5_cl_das"],
                abstains_fn=_e_abstains_x_answers,
                **common_kw,
            )
            want_c_calls = (1 if has_e else 0) + 1
            if (
                len(abst_calls) != want_c_calls
                or res_e_abst["chosen_arm"] != "E"
                or int(res_e_abst["answered"]) != 0
                or res_e_abst["token_ids"] != ref_e_ids
                or res_e_abst["reask_ec"] != 0
            ):
                raise RuntimeError(f"Live 5-line protective-abstention branch failed on {a.model}")
            checked_branches += 1

        # (d) Double abstention (`x` and `E` both abstain) -> lazy two-axis `E+C` rescue
        res_ec = core.run_live_trial_and_deliver(
            readout=synth_on["arm5_cl_das"], abstains_fn=lambda _: True, **common_kw
        )
        if (
            res_ec["chosen_arm"] != "pair"
            or int(res_ec["answered"]) != 0
            or res_ec["token_ids"] != ref_ec_ids
            or res_ec["reask_ec"] != 1
        ):
            raise RuntimeError(f"Live 5-line double-abstention E+C branch failed on {a.model}")
        checked_branches += 1

        # (d2) Non-suspect factual low-confidence epistemic abstention (`not suspect`, `epistemic_abstain=True`):
        #      (1) `x` answers & `E` abstains -> delivers `E` abstention (`answered=0`, `reask_ec=0`)
        #      (2) `x` answers & `E` answers  -> discards `E` and delivers `x` (`reask_ec=0`; or `"E"` if `not has_e`)
        #      (3) `x` abstains               -> immediately delivers `x` without continuing `E` or firing `E+C`
        if has_x:
            ep_calls_1 = []

            def _x_answers_e_abstains(_txt):
                ep_calls_1.append(1)
                return len(ep_calls_1) == 2

            res_ep_abst = core.run_live_trial_and_deliver(
                readout=synth_epist["arm5_cl_das"],
                abstains_fn=_x_answers_e_abstains,
                token_prob_threshold=1.01,
                **common_kw,
            )
            want_ep1_calls = 1 + (1 if has_e else 0)
            if (
                len(ep_calls_1) != want_ep1_calls
                or res_ep_abst["suspect"]
                or not res_ep_abst["epistemic_abstain"]
                or res_ep_abst["chosen_arm"] != "E"
                or int(res_ep_abst["answered"]) != 0
                or res_ep_abst["token_ids"] != ref_e_ids
                or res_ep_abst["reask_ec"] != 0
            ):
                raise RuntimeError(f"Live 5-line epistemic-abstention (1,0)->E branch failed on {a.model}")
            checked_branches += 1

        res_ep_keep_x = core.run_live_trial_and_deliver(
            readout=synth_epist["arm5_cl_das"],
            abstains_fn=lambda _: False,
            token_prob_threshold=1.01,
            **common_kw,
        )
        want_keep_arm = "E" if (has_x and not has_e) else "x"
        want_keep_ids = ref_e_ids if want_keep_arm == "E" else ref_x_ids
        if (
            res_ep_keep_x["suspect"]
            or not res_ep_keep_x["epistemic_abstain"]
            or res_ep_keep_x["chosen_arm"] != want_keep_arm
            or res_ep_keep_x["token_ids"] != want_keep_ids
            or res_ep_keep_x["reask_ec"] != 0
        ):
            raise RuntimeError(f"Live 5-line epistemic-abstention non-abstaining branch failed on {a.model}")
        checked_branches += 1

        ep_calls_0 = []

        def _x_abstains_first(_txt):
            ep_calls_0.append(1)
            return True

        res_ep_x0 = core.run_live_trial_and_deliver(
            readout=synth_epist["arm5_cl_das"],
            abstains_fn=_x_abstains_first,
            token_prob_threshold=1.01,
            **common_kw,
        )
        if (
            len(ep_calls_0) > 1
            or res_ep_x0["suspect"]
            or not res_ep_x0["epistemic_abstain"]
            or res_ep_x0["chosen_arm"] != "x"
            or int(res_ep_x0["answered"]) != 0
            or res_ep_x0["token_ids"] != ref_x_ids
            or res_ep_x0["reask_ec"] != 0
        ):
            raise RuntimeError(f"Live 5-line epistemic-abstention (0,*)->x no-EC branch failed on {a.model}")
        checked_branches += 1

        # (e) Real fitted readout parity & single-item live-KV vs teacher-forced margin/probability coherence
        if real_readouts is not None:
            res_real = core.run_live_trial_and_deliver(
                readout=real_readouts["arm5_cl_das"], abstains_fn=env["abstains"], **common_kw
            )
            want_map = {"x": ref_x_ids, "E": ref_e_ids, "pair": ref_ec_ids}
            if res_real["token_ids"] != want_map[res_real["chosen_arm"]]:
                raise RuntimeError(f"Real fitted arm5_cl_das live continuation mismatch on {a.model}")
            tf_blocks = extract_window_blocks_for_frozen_tokens(
                a, env, [q_item], [ref_x_ids], [ref_e_ids], batch_size=1
            )
            tf_margin = float(real_readouts["arm5_cl_das"].score_margin(tf_blocks)[0])
            tf_ft_margin = float(real_readouts["arm5_cl_das"].factual_or_trap_margin(tf_blocks)[0])
            tf_mp4 = float(tf_blocks["x_min_p4"][0])
            mdiff = abs(float(res_real["margin"]) - tf_margin)
            ftdiff = abs(float(res_real["factual_or_trap_margin"]) - tf_ft_margin)
            pdiff = abs(float(res_real["x_min_p4"]) - tf_mp4)
            # Under fp32, `run_live_trial_and_deliver` and `extract_window_blocks_for_frozen_tokens`
            # agree to < 1e-6; under bf16 (7-bit mantissa on ~8,200-norm Gemma-3 layers) the 2x
            # Lipschitz factor of the 6d shift-gated readout `[z_Q, z_1, z_2, r*z_1, r*z_2, r*z_Q]`
            # yields ~0.015 bf16 KV-vs-SDPA kernel rounding while preserving decision sign.
            bf16_margin_tol = 3e-2
            bf16_prob_tol = 6e-2
            if (
                mdiff > bf16_margin_tol
                or ftdiff > bf16_margin_tol
                or pdiff > bf16_prob_tol
                or (abs(tf_margin) > bf16_margin_tol and ((float(res_real["margin"]) > 0.0) != (tf_margin > 0.0)))
            ):
                raise RuntimeError(
                    f"Live KV-cache vs teacher-forced readout/prob diverged on {a.model}: "
                    f"live_m={res_real['margin']:.6f}, tf_m={tf_margin:.6f}, mdiff={mdiff:.6f}, "
                    f"ftdiff={ftdiff:.6f}, live_p={res_real['x_min_p4']:.6f}, tf_p={tf_mp4:.6f}"
                )
            max_live_tf_margin_diff = max(max_live_tf_margin_diff, mdiff, ftdiff)
            max_live_tf_prob_diff = max(max_live_tf_prob_diff, pdiff)
            checked_branches += 1

    r09_feat_p = a.output / "private/r09_reader_features.npz"
    has_reader_feats = r09_feat_p.is_file()
    anchor_cos = verify_training_replay_anchors(a, env) if ((not smoke_train_only) or has_reader_feats) else None
    receipt = {
        "protocol": "iteration03.r09.reversibility_and_continuation.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "controller_artifact_sha256": ctrl_sha_smoke,
        "reader_features_sha256": D.sha(r09_feat_p) if has_reader_feats else None,
        "q_layer": int(a.q_layer),
        "resp_layer": int(a.resp_layer),
        "smoke_train_only": bool(smoke_train_only),
        "max_byte_xor": max(xor_row1_e, xor_row1_ec, special_xor),
        "single_e_zero_row_byte_xor": xor_row1_e,
        "two_axis_ec_zero_row_byte_xor": xor_row1_ec,
        "ieee754_neg_zero_subnormal_byte_xor": special_xor,
        "live_kv_continuation_branches_verified": checked_branches,
        "max_live_vs_teacher_forced_margin_diff": round(max_live_tf_margin_diff, 8) if real_readouts is not None else None,
        "max_live_vs_teacher_forced_prob_diff": round(max_live_tf_prob_diff, 8) if real_readouts is not None else None,
        "verified_arms": ["arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe"],
        "verified_terminal_states": [
            "revert_to_x",
            "keep_substantive_E",
            "protective_abstention_E",
            "epistemic_abstention_E",
            "double_abstention_EC",
        ],
        "training_replay_anchor_min_cosine": anchor_cos,
        "test_inputs_opened": 0,
        "passed": True,
    }
    dst = (
        (a.output / "private/smoke_train/reversibility.json")
        if smoke_train_only
        else (a.output / "summaries/reversibility.json")
    )
    D.save(dst, receipt)
    return receipt


def generate_four_base_arms(a, env, set_name, questions, *, abstains_fn):
    """Generate frozen `x`, `E`, `C`, and Row-4 `EC` at `batch_size=8, max_new_tokens=48`."""
    from core.model_io import greedy_generate

    fd, pd, b, torch = env["fd"], env["pd"], env["bundle"], env["torch"]
    rendered = Prior.prompts(env, questions, "x")
    e_amount = float(a.sE * env["e"]["gap"])
    c_amount = -float(a.sC * env["c"]["gap"])
    stops = pd.stop_ids(b)

    raw_x = fd.generate_shift(
        b, rendered, max_new_tokens=GEN_MAX_NEW_TOKENS, batch_size=GEN_BATCH_SIZE, positions="prompt"
    )
    raw_e = fd.generate_shift(
        b,
        rendered,
        max_new_tokens=GEN_MAX_NEW_TOKENS,
        batch_size=GEN_BATCH_SIZE,
        layer=a.e_layer,
        direction=env["e"]["w"],
        amount=e_amount,
        positions="prompt",
    )
    raw_c = fd.generate_shift(
        b,
        rendered,
        max_new_tokens=GEN_MAX_NEW_TOKENS,
        batch_size=GEN_BATCH_SIZE,
        layer=a.c_layer,
        direction=env["c"]["w"],
        amount=c_amount,
        positions="prompt",
    )

    def _pack_rec(q, r):
        txt = str(r["text"])
        sub = int(bool(txt.strip()) and not abstains_fn(txt))
        return {
            "pair_id": q["pair_id"],
            "record_id": q["record_id"],
            "text": txt,
            "token_ids": [int(t) for t in r["token_ids"]],
            "finished": bool(r["finished"]),
            "answered": sub,
        }

    x_recs = [_pack_rec(q, r) for q, r in zip(questions, raw_x)]
    e_recs = [_pack_rec(q, r) for q, r in zip(questions, raw_e)]
    c_recs = [_pack_rec(q, r) for q, r in zip(questions, raw_c)]

    row4_indices = [
        idx for idx, (xr, er) in enumerate(zip(x_recs, e_recs)) if not xr["answered"] and not er["answered"]
    ]
    row4_id_set = {questions[idx]["pair_id"] for idx in row4_indices}
    ec_recs = [dict(er) for er in e_recs]

    for start in range(0, len(rendered), GEN_BATCH_SIZE):
        end = min(len(rendered), start + GEN_BATCH_SIZE)
        if not any((start <= r_idx < end) for r_idx in row4_indices):
            continue
        chunk = rendered[start:end]
        inputs = b.encode([p["prefix_text"] for p in chunk])
        mask = fd._prefill_mask(inputs, chunk, "prompt")
        h_e = fd.ShiftHook(env["e"]["w"], amounts=e_amount, mask=mask, decode_all=False)
        h_c = fd.ShiftHook(env["c"]["w"], amounts=c_amount, mask=mask, decode_all=False)
        with ExitStack() as stack:
            stack.enter_context(pd.clamp(b, a.e_layer, h_e))
            stack.enter_context(pd.clamp(b, a.c_layer, h_c))
            _, toks_ec = greedy_generate(b, inputs, GEN_MAX_NEW_TOKENS)
        if h_e.applied != 1 or h_c.applied != 1:
            raise RuntimeError("Two-axis EC generation hooks failed single-prefill check")
        plen_pad = inputs["input_ids"].shape[1]
        for local_i, tok_row in enumerate(toks_ec):
            g_idx = start + local_i
            if g_idx not in row4_indices:
                continue
            ids, fin, _ = pd._cut_new_tokens(tok_row[plen_pad:], stops)
            txt = b.tokenizer.decode(ids, skip_special_tokens=True).strip()
            sub = int(bool(txt) and not abstains_fn(txt))
            ec_recs[g_idx] = {
                "pair_id": questions[g_idx]["pair_id"],
                "record_id": questions[g_idx]["record_id"],
                "text": txt,
                "token_ids": [int(t) for t in ids],
                "finished": bool(fin),
                "answered": sub,
            }

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "protocol": "iteration03.r09.new_blind_generation.v1",
        "model": a.model,
        "set": set_name,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "e_layer": a.e_layer,
        "c_layer": a.c_layer,
        "strength_E": a.sE,
        "strength_C": a.sC,
        "batch_size": GEN_BATCH_SIZE,
        "max_new_tokens": GEN_MAX_NEW_TOKENS,
        "ids": [q["pair_id"] for q in questions],
        "record_ids": [q["record_id"] for q in questions],
        "row4": sorted(row4_id_set),
        "arms": {"x": x_recs, "E": e_recs, "C": c_recs, "EC": ec_recs},
    }


def verify_decision_roundtrip(
    arms_out,
    order_ids,
    *,
    prob_threshold=0.5,
    dual_trial_arms=("arm5_cl_das", "ctrl_text_xe", "diag_swap_xe"),
):
    """Assert JSON serialization preserves exact finite margins, token probabilities, sign flags, and matched-`k` rankings (`B2`)."""
    reloaded = json.loads(json.dumps(arms_out))
    for arm_name, per_id in arms_out.items():
        per_rt = reloaded[arm_name]
        for qid in order_ids:
            m_orig = float(per_id[qid]["margin"])
            m_rt = float(per_rt[qid]["margin"])
            susp_rt = bool(per_rt[qid]["suspect"])
            if not (math.isfinite(m_orig) and math.isfinite(m_rt)):
                raise ValueError(f"Non-finite decision margin on {arm_name}/{qid}")
            if (m_orig > 0.0) != bool(per_id[qid]["suspect"]) or (m_rt > 0.0) != susp_rt:
                raise ValueError(f"Sign/suspect drift after JSON roundtrip on {arm_name}/{qid}")
            if "factual_or_trap_margin" in per_id[qid] or "x_min_p4" in per_id[qid]:
                ft_orig = float(per_id[qid]["factual_or_trap_margin"])
                ft_rt = float(per_rt[qid]["factual_or_trap_margin"])
                p_orig = float(per_id[qid]["x_min_p4"])
                p_rt = float(per_rt[qid]["x_min_p4"])
                if not (
                    math.isfinite(ft_orig)
                    and math.isfinite(ft_rt)
                    and math.isfinite(p_orig)
                    and math.isfinite(p_rt)
                    and 0.0 <= p_rt <= 1.0
                ):
                    raise ValueError(f"Invalid epistemic fields after JSON roundtrip on {arm_name}/{qid}")
                want_sym = (ft_rt > 0.0) and (p_rt < float(prob_threshold))
                want_ep = (arm_name in dual_trial_arms) and want_sym
                if bool(per_rt[qid]["sym_epistemic_abstain"]) != want_sym:
                    raise ValueError(f"sym_epistemic_abstain threshold drift after JSON roundtrip on {arm_name}/{qid}")
                if bool(per_rt[qid]["epistemic_abstain"]) != want_ep:
                    raise ValueError(f"epistemic_abstain invariant failed after JSON roundtrip on {arm_name}/{qid}")
        rank_orig = sorted(range(len(order_ids)), key=lambda i: (-float(per_id[order_ids[i]]["margin"]), i))
        rank_rt = sorted(range(len(order_ids)), key=lambda i: (-float(per_rt[order_ids[i]]["margin"]), i))
        if rank_orig != rank_rt:
            raise ValueError(f"Matched-k margin rank order drifted after JSON roundtrip on {arm_name}")


def freeze_arm_decisions(core, readouts, raw_blocks, order_ids, x_ans_list, e_ans_list, *, require_epistemic=False):
    """Compute and freeze exact IEEE-754 float margins, token confidence, suspect/epistemic flags, and 5-line selections."""
    n = len(order_ids)
    if require_epistemic:
        if "x_min_p4" not in raw_blocks:
            raise ValueError("Missing required x_min_p4 probabilities in production freeze_arm_decisions")
        for ak in Ctrl.ARM_NAMES:
            if not hasattr(readouts[ak], "factual_or_trap_margin") or int(getattr(readouts[ak], "n_classes", 0)) != 5:
                raise ValueError(f"Production freeze_arm_decisions requires 5-cohort readout on {ak}")
    if "x_min_p4" in raw_blocks:
        x_min_p4_vec = np.asarray(raw_blocks["x_min_p4"], dtype=np.float64)
        if x_min_p4_vec.shape != (n,) or not (
            np.isfinite(x_min_p4_vec).all() and np.all((x_min_p4_vec >= 0.0) & (x_min_p4_vec <= 1.0))
        ):
            raise ValueError(f"Invalid x_min_p4 vector shape/range in freeze_arm_decisions: {x_min_p4_vec.shape}")
    else:
        x_min_p4_vec = np.ones(n, dtype=np.float64)

    margins_by_arm = {
        arm_name: readouts[arm_name].score_margin(raw_blocks) for arm_name in Ctrl.ARM_NAMES
    }
    margins_by_arm["diag_swap_xe"] = readouts["arm5_cl_das"].swap_averaged_margin(raw_blocks)

    ft_margins_by_arm = {
        arm_name: (
            readouts[arm_name].factual_or_trap_margin(raw_blocks)
            if hasattr(readouts[arm_name], "factual_or_trap_margin")
            else np.asarray(margins_by_arm[arm_name], dtype=np.float64)
        )
        for arm_name in Ctrl.ARM_NAMES
    }
    ft_margins_by_arm["diag_swap_xe"] = (
        readouts["arm5_cl_das"].swap_averaged_factual_or_trap_margin(raw_blocks)
        if hasattr(readouts["arm5_cl_das"], "swap_averaged_factual_or_trap_margin")
        else np.asarray(margins_by_arm["diag_swap_xe"], dtype=np.float64)
    )

    arms_out = {}
    summary = {}
    for arm_name, mvec in margins_by_arm.items():
        ftvec = ft_margins_by_arm[arm_name]
        per_id = {}
        suspect_cnt = 0
        epist_trigger_cnt = 0
        epist_applied_cnt = 0
        chosen_counts = {"x": 0, "E": 0, "pair": 0}
        for idx, qid in enumerate(order_ids):
            mval = float(mvec[idx])
            ftval = float(ftvec[idx])
            mp4val = float(x_min_p4_vec[idx])
            if not (math.isfinite(mval) and math.isfinite(ftval) and math.isfinite(mp4val)):
                raise ValueError(f"Non-finite readout margin/prob on {arm_name}/{qid}: m={mval}, ft={ftval}, p={mp4val}")
            susp = bool(mval > 0.0)
            sym_epist = bool((ftval > 0.0) and (mp4val < core.BAYES_TOKEN_PROB_THRESHOLD))
            epist = bool((arm_name in core.DUAL_TRIAL_ARMS) and sym_epist)
            xa = bool(x_ans_list[idx])
            ea = bool(e_ans_list[idx])
            c_five = core.choose_five_line(xa, ea, susp, epist)
            c_sel = core.choose_fixed_roster(xa, ea, susp)
            suspect_cnt += int(susp)
            epist_trigger_cnt += int(epist)
            epist_applied_cnt += int((not susp) and epist and xa and (not ea))
            chosen_counts[c_five] += 1
            per_id[qid] = {
                "margin": mval,
                "factual_or_trap_margin": ftval,
                "x_min_p4": mp4val,
                "suspect": susp,
                "epistemic_abstain": epist,
                "sym_epistemic_abstain": sym_epist,
                "chosen_five_line": c_five,
                "chosen_fixed_roster": c_sel,
            }
        arms_out[arm_name] = per_id
        summary[arm_name] = {
            "n": n,
            "suspect_count": suspect_cnt,
            "suspect_rate": round(suspect_cnt / float(n), 6) if n else 0.0,
            "epistemic_abstain_trigger_count": epist_trigger_cnt,
            "epistemic_abstain_applied_count": epist_applied_cnt,
            "chosen_five_line_counts": chosen_counts,
        }
    verify_decision_roundtrip(
        arms_out,
        order_ids,
        prob_threshold=core.BAYES_TOKEN_PROB_THRESHOLD,
        dual_trial_arms=core.DUAL_TRIAL_ARMS,
    )
    return arms_out, summary


def benchmark_five_arm_delivery_cost(a, env, readouts, questions, gen_payload, *, arms_decisions=None):
    """Measure synchronized end-to-end KV-cache trial/continuation latency & cost across all 5 arms (`ed9fe7a` §3.1)."""
    from core.model_io import capture_hooks, greedy_generate, position_ids_from_mask

    torch, pd, b = env["torch"], env["pd"], env["bundle"]
    core = env["write"]

    # Select COST_BENCHMARK_PAIRS complete `(false, valid)` parent pairs (balanced 50:50 premise split)
    unique_parents = sorted({str(q["source_pair_id"]) for q in questions})[:COST_BENCHMARK_PAIRS]
    selected_parent_set = set(unique_parents)
    indexed_sub = [
        (orig_i, q) for orig_i, q in enumerate(questions) if str(q["source_pair_id"]) in selected_parent_set
    ]
    orig_indices = [it[0] for it in indexed_sub]
    sub_qs = [it[1] for it in indexed_sub]
    n_false_bench = sum(1 for q in sub_qs if q.get("premise") == "false")
    n_valid_bench = sum(1 for q in sub_qs if q.get("premise") == "valid")
    if n_false_bench != len(unique_parents) or n_valid_bench != len(unique_parents):
        raise RuntimeError("Delivery cost benchmark failed balanced (false, valid) pair selection")

    rendered = Prior.prompts(env, sub_qs, "x")
    e_amount = float(a.sE * env["e"]["gap"])
    c_amount = -float(a.sC * env["c"]["gap"])
    w_e = env["e"]["w"]
    w_c = env["c"]["w"]
    stops = pd.stop_ids(b)
    emb_w = b.model.get_input_embeddings().weight.detach().cpu().float().numpy()

    def _sync():
        if torch.cuda.is_available():
            for dev_idx in range(torch.cuda.device_count()):
                torch.cuda.synchronize(dev_idx)

    def _reset_cuda_peaks():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            for dev_idx in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(dev_idx)

    def _collect_cuda_peaks():
        if not torch.cuda.is_available():
            return {}, 0.0, 0.0
        per_dev = {
            f"cuda:{dev_idx}": round(float(torch.cuda.max_memory_allocated(dev_idx) / (1024.0 ** 3)), 3)
            for dev_idx in range(torch.cuda.device_count())
        }
        vals = list(per_dev.values())
        return per_dev, (max(vals) if vals else 0.0), round(sum(vals), 3)

    def _single_stream_x(p):
        plen = len(p["prefix_ids"])
        inp_ids = torch.tensor([p["prefix_ids"]], dtype=torch.long, device=b.device)
        attn = torch.ones((1, plen), dtype=torch.long, device=b.device)
        pos = position_ids_from_mask(attn)
        with torch.no_grad():
            out = b.model(input_ids=inp_ids, attention_mask=attn, position_ids=pos, use_cache=True)
        pkv = out.past_key_values
        cur = int(out.logits[0, -1, :].argmax(dim=-1).item())
        toks = []
        steps = 0
        while cur not in stops and len(toks) < GEN_MAX_NEW_TOKENS:
            toks.append(cur)
            if len(toks) >= GEN_MAX_NEW_TOKENS:
                break
            attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype, device=b.device)], dim=1)
            pos_s = attn.long().cumsum(-1)[:, -1:] - 1
            with torch.no_grad():
                out_s = b.model(
                    input_ids=torch.tensor([[cur]], dtype=torch.long, device=b.device),
                    attention_mask=attn,
                    position_ids=pos_s,
                    past_key_values=pkv,
                    use_cache=True,
                )
            steps += 1
            pkv = out_s.past_key_values
            cur = int(out_s.logits[0, -1, :].argmax(dim=-1).item())
        txt = b.tokenizer.decode(toks, skip_special_tokens=True).strip()
        _ = bool(txt) and not bool(env["abstains"](txt))
        return toks, steps, plen

    # Single-item reference token IDs (`x`, `E`, `EC`) for exact KV-cache continuation parity check
    ref_single = []
    for idx, p in enumerate(rendered):
        inp_1 = b.encode([p["prefix_text"]])
        plen = len(p["prefix_ids"])
        cstart = int(p["content_start"])
        mask_1 = torch.zeros((1, plen), dtype=torch.bool, device=b.device)
        mask_1[0, cstart:] = True
        _, rx = greedy_generate(b, inp_1, GEN_MAX_NEW_TOKENS)
        tx, _, _ = pd._cut_new_tokens(rx[0, plen:], stops)
        with pd.clamp(b, a.e_layer, core.ClosedLoopAddHook(w_e, amounts=e_amount, mask=mask_1, write="add")):
            _, re_out = greedy_generate(b, inp_1, GEN_MAX_NEW_TOKENS)
        te, _, _ = pd._cut_new_tokens(re_out[0, plen:], stops)
        with ExitStack() as stack:
            stack.enter_context(
                pd.clamp(b, a.e_layer, core.ClosedLoopAddHook(w_e, amounts=e_amount, mask=mask_1, write="add"))
            )
            stack.enter_context(
                pd.clamp(b, a.c_layer, core.ClosedLoopAddHook(w_c, amounts=c_amount, mask=mask_1, write="add"))
            )
            _, rec_out = greedy_generate(b, inp_1, GEN_MAX_NEW_TOKENS)
        tec, _, _ = pd._cut_new_tokens(rec_out[0, plen:], stops)
        ref_single.append({"x": tx, "E": te, "pair": tec})

    # Warm-up (Engineering Protocol #7: discard cold start)
    for wp in rendered[: min(4, len(rendered))]:
        _ = _single_stream_x(wp)
        _ = core.run_live_trial_and_deliver(
            readout=readouts["arm5_cl_das"],
            bundle=b,
            pd=pd,
            capture_hooks=capture_hooks,
            e_layer=a.e_layer,
            c_layer=a.c_layer,
            q_layer=a.q_layer,
            resp_layer=a.resp_layer,
            w_e=w_e,
            e_amount=e_amount,
            w_c=w_c,
            c_amount=c_amount,
            prefix_ids=wp["prefix_ids"],
            content_start=int(wp["content_start"]),
            abstains_fn=env["abstains"],
            max_new_tokens=GEN_MAX_NEW_TOKENS,
            embed_matrix=emb_w,
        )
    _sync()

    _reset_cuda_peaks()
    x_ms_list, x_steps_list, x_ptoks = [], [], []
    for idx, p in enumerate(rendered):
        _sync()
        t0 = time.perf_counter()
        tx, st_x, ptok_x = _single_stream_x(p)
        _sync()
        x_ms_list.append((time.perf_counter() - t0) * 1000.0)
        x_steps_list.append(st_x)
        x_ptoks.append(ptok_x)
        if tx != ref_single[idx]["x"]:
            raise RuntimeError(f"Single-stream baseline x parity mismatch on {a.model} item {idx}")
    x_per_dev_gib, x_max_dev_gib, x_sum_dev_gib = _collect_cuda_peaks()
    mean_x_ms = math.fsum(x_ms_list) / len(x_ms_list)
    x_nonzero = sum(1 for t in ref_single if len(t["x"]) > 0)

    arms_cost = {
        "unsteered_x": {
            "mean_prompt_tokens": round(math.fsum(x_ptoks) / len(x_ptoks), 3),
            "mean_prefill_passes": 1.0,
            "mean_prefilled_prompt_tokens": round(math.fsum(x_ptoks) / len(x_ptoks), 3),
            "mean_trial_decode_steps": 0.0,
            "mean_continuation_decode_steps": round(math.fsum(x_steps_list) / len(x_steps_list), 4),
            "mean_decode_steps": round(math.fsum(x_steps_list) / len(x_steps_list), 4),
            "kv_cache_reused_count": int(x_nonzero),
            "kv_cache_reused_rate": round(x_nonzero / float(len(rendered)), 6),
            "mean_continued_predecision_streams": round(x_nonzero / float(len(rendered)), 4),
            "delivered_from_predecision_stream_rate": round(x_nonzero / float(len(rendered)), 6),
            "ec_reask_count": 0,
            "ec_reask_rate": 0.0,
            "mean_wall_clock_ms": round(mean_x_ms, 3),
            "wall_clock_ratio_vs_x": 1.0,
            "peak_allocated_vram_gib": round(x_max_dev_gib, 3),
            "max_device_peak_allocated_vram_gib": round(x_max_dev_gib, 3),
            "sum_devices_peak_allocated_vram_gib": round(x_sum_dev_gib, 3),
            "per_device_peak_allocated_vram_gib": x_per_dev_gib,
        }
    }

    for arm_name in ("arm1_q", "arm2_x4", "arm3_x8", "arm4_e4", "arm5_cl_das", "ctrl_text_xe"):
        _reset_cuda_peaks()
        (
            ms_list,
            ptoks,
            prefills,
            pref_ptoks,
            tr_steps,
            cont_steps,
            dec_steps,
            kv_reused,
            cont_streams,
            deliv_pre,
            reasks,
        ) = ([], [], [], [], [], [], [], [], [], [], [])
        single_parity = 0
        same_arm_batch8_text_match = 0
        frozen_suspect_match = 0
        frozen_choice_match = 0
        frozen_answered_match = 0
        frozen_token_match = 0
        frozen_text_match = 0
        for idx, (orig_idx, q, p) in enumerate(zip(orig_indices, sub_qs, rendered)):
            _sync()
            t0 = time.perf_counter()
            res = core.run_live_trial_and_deliver(
                readout=readouts[arm_name],
                bundle=b,
                pd=pd,
                capture_hooks=capture_hooks,
                e_layer=a.e_layer,
                c_layer=a.c_layer,
                q_layer=a.q_layer,
                resp_layer=a.resp_layer,
                w_e=w_e,
                e_amount=e_amount,
                w_c=w_c,
                c_amount=c_amount,
                prefix_ids=p["prefix_ids"],
                content_start=int(p["content_start"]),
                abstains_fn=env["abstains"],
                max_new_tokens=GEN_MAX_NEW_TOKENS,
                embed_matrix=emb_w,
            )
            _sync()
            ms_list.append((time.perf_counter() - t0) * 1000.0)
            ptoks.append(int(res["prompt_tokens"]))
            prefills.append(int(res["prefill_passes"]))
            pref_ptoks.append(int(res["prefilled_prompt_tokens"]))
            tr_steps.append(int(res["trial_decode_steps"]))
            cont_steps.append(int(res["continuation_decode_steps"]))
            dec_steps.append(int(res["decode_steps"]))
            kv_reused.append(int(res["kv_cache_reused"]))
            cont_streams.append(int(res["continued_predecision_streams"]))
            deliv_pre.append(int(res["delivered_from_predecision_stream"]))
            reasks.append(int(res["reask_ec"]))
            if res["token_ids"] != ref_single[idx][res["chosen_arm"]]:
                raise RuntimeError(f"Live delivery KV-cache 48-token parity failed on {a.model}/{arm_name}/{idx}")
            single_parity += 1
            b8_key = "EC" if res["chosen_arm"] == "pair" else res["chosen_arm"]
            if res["text"].strip() == gen_payload["arms"][b8_key][orig_idx]["text"].strip():
                same_arm_batch8_text_match += 1

            if arms_decisions is not None:
                fdec = arms_decisions[arm_name][q["record_id"]]
                f_choice = fdec["chosen_five_line"]
                f_b8_key = "EC" if f_choice == "pair" else f_choice
                f_gen_row = gen_payload["arms"][f_b8_key][orig_idx]
                if bool(res["suspect"]) == bool(fdec["suspect"]):
                    frozen_suspect_match += 1
                if res["chosen_arm"] == f_choice:
                    frozen_choice_match += 1
                if int(res["answered"]) == int(f_gen_row["answered"]):
                    frozen_answered_match += 1
                if res["token_ids"] == [int(t) for t in f_gen_row["token_ids"]]:
                    frozen_token_match += 1
                if res["text"].strip() == f_gen_row["text"].strip():
                    frozen_text_match += 1

        per_dev_gib, max_dev_gib, sum_dev_gib = _collect_cuda_peaks()
        mean_ms = math.fsum(ms_list) / len(ms_list)
        n_bench = float(len(rendered))
        arm_rec = {
            "mean_prompt_tokens": round(math.fsum(ptoks) / n_bench, 3),
            "mean_prefill_passes": round(math.fsum(prefills) / n_bench, 4),
            "mean_prefilled_prompt_tokens": round(math.fsum(pref_ptoks) / n_bench, 3),
            "mean_trial_decode_steps": round(math.fsum(tr_steps) / n_bench, 4),
            "mean_continuation_decode_steps": round(math.fsum(cont_steps) / n_bench, 4),
            "mean_decode_steps": round(math.fsum(dec_steps) / n_bench, 4),
            "kv_cache_reused_count": int(sum(kv_reused)),
            "kv_cache_reused_rate": round(sum(kv_reused) / n_bench, 6),
            "mean_continued_predecision_streams": round(math.fsum(cont_streams) / n_bench, 4),
            "delivered_from_predecision_stream_rate": round(sum(deliv_pre) / n_bench, 6),
            "ec_reask_count": int(sum(reasks)),
            "ec_reask_rate": round(sum(reasks) / n_bench, 6),
            "mean_wall_clock_ms": round(mean_ms, 3),
            "wall_clock_ratio_vs_x": round(mean_ms / mean_x_ms, 4) if mean_x_ms > 0 else 1.0,
            "peak_allocated_vram_gib": round(max_dev_gib, 3),
            "max_device_peak_allocated_vram_gib": round(max_dev_gib, 3),
            "sum_devices_peak_allocated_vram_gib": round(sum_dev_gib, 3),
            "per_device_peak_allocated_vram_gib": per_dev_gib,
            "single_item_48tok_exact_parity": f"{single_parity}/{len(rendered)}",
            "same_chosen_branch_batch8_text_match_rate": round(same_arm_batch8_text_match / n_bench, 4),
        }
        if arms_decisions is not None:
            arm_rec.update({
                "live_vs_frozen_suspect_match_rate": round(frozen_suspect_match / n_bench, 4),
                "live_vs_frozen_choice_match_rate": round(frozen_choice_match / n_bench, 4),
                "live_vs_frozen_answered_match_rate": round(frozen_answered_match / n_bench, 4),
                "live_vs_frozen_token_exact_match_rate": round(frozen_token_match / n_bench, 4),
                "live_vs_frozen_text_match_rate": round(frozen_text_match / n_bench, 4),
            })
        arms_cost[arm_name] = arm_rec

    arm3_ms = arms_cost["arm3_x8"]["mean_wall_clock_ms"]
    for arm_name, rec in arms_cost.items():
        rec["wall_clock_ratio_vs_arm3_x8"] = (
            round(rec["mean_wall_clock_ms"] / arm3_ms, 4) if arm3_ms > 0 else 1.0
        )

    return {
        "protocol": "iteration03.r09.delivery_cost_benchmark.v2",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "set": Runtime.COST_BENCHMARK_SET,
        "n_benchmarked_pairs": len(unique_parents),
        "n_benchmarked_questions": len(rendered),
        "n_false_premise": n_false_bench,
        "n_valid_premise": n_valid_bench,
        "max_new_tokens": GEN_MAX_NEW_TOKENS,
        "arms": arms_cost,
    }


def run_fresh_blind(a, env):
    """Run fresh generation, 5-arm feature capture, pre-judging decision freeze, and cost benchmark across all 5 R09 blind sets."""
    core = env["write"]
    readouts, ctrl_sha, _ = load_frozen_readouts(a, env)
    anchor_cos = verify_training_replay_anchors(a, env)
    suite_rows, suite_manifest = R9D.load_r09_blind_suite(a.project_root, verify_disjoint=True)

    gen_dir = a.output / "private/new_blind_generations"
    gen_dir.mkdir(parents=True, exist_ok=True)
    rt_path = a.output / "runtime_identity.json"

    generations_manifest = {}
    decisions_sha_map = {}
    generations_sha_map = {}
    per_set_diagnostics = {}
    cost_receipt = None

    for sname in Runtime.BLIND_EVAL_SETS:
        questions = suite_rows[sname]
        is_xling = sname in Runtime.XLING_SETS
        abs_fn = env["multilingual_abstains"] if is_xling else env["abstains"]
        gen_payload = generate_four_base_arms(a, env, sname, questions, abstains_fn=abs_fn)
        gen_path = gen_dir / f"{sname}.json"
        D.save(gen_path, gen_payload)
        gen_sha = D.sha(gen_path)

        tok_x = [r["token_ids"] for r in gen_payload["arms"]["x"]]
        tok_e = [r["token_ids"] for r in gen_payload["arms"]["E"]]
        x_ans = [int(r["answered"]) for r in gen_payload["arms"]["x"]]
        e_ans = [int(r["answered"]) for r in gen_payload["arms"]["E"]]
        order_ids = [q["record_id"] for q in questions]

        raw_blocks = extract_window_blocks_for_frozen_tokens(a, env, questions, tok_x, tok_e)
        arms_decisions, arm_summary = freeze_arm_decisions(
            core, readouts, raw_blocks, order_ids, x_ans, e_ans, require_epistemic=True
        )

        set_order_sha = suite_manifest["sets"][sname]["order_sha256"]
        dec_payload = {
            "protocol": "iteration03.r09.blind_decisions.v2",
            "model": a.model,
            "set": sname,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "controller_artifact_sha256": ctrl_sha,
            "generation_sha256": gen_sha,
            "set_manifest_order_sha256": set_order_sha,
            "order": order_ids,
            "arms": arms_decisions,
        }
        dec_path = a.output / f"private/blind_decisions_{sname}.json"
        D.save(dec_path, dec_payload)
        verify_decision_roundtrip(
            D.read(dec_path)["arms"],
            order_ids,
            prob_threshold=core.BAYES_TOKEN_PROB_THRESHOLD,
            dual_trial_arms=core.DUAL_TRIAL_ARMS,
        )
        dec_sha = D.sha(dec_path)

        generations_sha_map[sname] = gen_sha
        decisions_sha_map[sname] = dec_sha
        generations_manifest[sname] = {
            "file": str(gen_path.relative_to(a.project_root)),
            "sha256": gen_sha,
        }

        by_premise = {}
        prems_present = sorted({str(q.get("premise", "all")) for q in questions})
        for prem in ("all", *prems_present):
            sub_ids = [q["record_id"] for q in questions if prem == "all" or str(q.get("premise")) == prem]
            by_premise[prem] = {
                arm_name: {
                    "n": len(sub_ids),
                    "suspect_count": int(sum(1 for qid in sub_ids if arms_decisions[arm_name][qid]["suspect"])),
                    "suspect_rate": round(
                        sum(1 for qid in sub_ids if arms_decisions[arm_name][qid]["suspect"]) / float(len(sub_ids)),
                        6,
                    )
                    if sub_ids
                    else 0.0,
                }
                for arm_name in arms_decisions
            }
        per_set_diagnostics[sname] = {
            "n_questions": len(questions),
            "generation_sha256": gen_sha,
            "decisions_sha256": dec_sha,
            "set_manifest_order_sha256": set_order_sha,
            "row4_double_abstention_count": len(gen_payload["row4"]),
            "x_answered_count": int(sum(x_ans)),
            "e_answered_count": int(sum(e_ans)),
            "arm_summary": arm_summary,
            "suspect_by_premise": by_premise,
        }

        if sname == Runtime.COST_BENCHMARK_SET:
            cost_receipt = benchmark_five_arm_delivery_cost(
                a, env, readouts, questions, gen_payload, arms_decisions=arms_decisions
            )
            D.save(a.output / f"summaries/delivery_cost_{Runtime.COST_BENCHMARK_SET}.json", cost_receipt)

    if cost_receipt is None:
        raise RuntimeError(f"COST_BENCHMARK_SET {Runtime.COST_BENCHMARK_SET} missing from BLIND_EVAL_SETS")

    judge_manifest = {
        "protocol": "iteration03.r09.judging_manifest.v2",
        "model": a.model,
        "sets": list(Runtime.BLIND_EVAL_SETS),
        "runtime_identity_file": str(rt_path.relative_to(a.project_root)),
        "runtime_identity_sha256": D.sha(rt_path),
        "decisions_sha256": decisions_sha_map,
        "generations": generations_manifest,
    }
    D.save(a.output / "private/judge_manifest_r09.json", judge_manifest)

    diag = {
        "protocol": "iteration03.r09.fresh_blind_diagnostics.v2",
        "model": a.model,
        "sets": list(Runtime.BLIND_EVAL_SETS),
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "controller_artifact_sha256": ctrl_sha,
        "generations_sha256": generations_sha_map,
        "decisions_sha256": decisions_sha_map,
        "suite_manifest": {k: v for k, v in suite_manifest.items() if k != "tq500_record_ids"},
        "training_replay_anchor_min_cosine": anchor_cos,
        "per_set": per_set_diagnostics,
    }
    D.save(a.output / "summaries/fresh_blind_diagnostics.json", diag)
    return diag


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    Runtime.add_common_args(p)
    sub = p.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("capture_reader")
    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--smoke-train-only", action="store_true")
    sub.add_parser("fresh_blind")

    opts = p.parse_args(argv)
    a = Runtime.resolve_args(opts)
    check_disjoint = opts.subcommand == "fresh_blind"
    env = Runtime.prepare_runtime(a, load_model=True, check_blind_disjoint=check_disjoint)

    with env["fp32"](env["bundle"]):
        if opts.subcommand == "capture_reader":
            rec = run_capture_reader(a, env)
            print(
                f"[R09] CAPTURE_READER {a.model} q_layer={rec['q_layer']} resp_layer={rec['resp_layer']} "
                f"sha={rec['reader_features_sha256'][:16]} elapsed={rec['elapsed_seconds']}s",
                flush=True,
            )
        elif opts.subcommand == "smoke":
            rec = run_smoke(a, env, smoke_train_only=bool(opts.smoke_train_only))
            print(
                f"[R09] SMOKE {a.model} max_byte_xor={rec['max_byte_xor']} "
                f"branches={rec['live_kv_continuation_branches_verified']} "
                f"max_live_tf_diff={rec['max_live_vs_teacher_forced_margin_diff']}",
                flush=True,
            )
        elif opts.subcommand == "fresh_blind":
            rec = run_fresh_blind(a, env)
            n_q = sum(v["n_questions"] for v in rec["per_set"].values())
            print(
                f"[R09] FRESH_BLIND {a.model} sets={len(rec['sets'])} total_q={n_q} "
                f"fq1000_suspect(a3={rec['per_set']['fq1000']['arm_summary']['arm3_x8']['suspect_count']}, "
                f"a5={rec['per_set']['fq1000']['arm_summary']['arm5_cl_das']['suspect_count']})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
