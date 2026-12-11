"""Capture R08 answer-free prefill states and step-by-step internal hidden-state trajectories.

Captures strictly on the 2,846 answer-free read_train prompts (plus benign_holdout
and gsm_dev_holdout for holdout diagnostics), with 0 blind-test inputs opened and
0 answer strings saved or decoded for controller fitting. Step-by-step hidden-state
trajectories at layers L_E and L_C (steps 1..MAX_SPRT_STEPS) are extracted via
position-aligned teacher-forced forwards matching live KV-cache decoding.
"""
import argparse

import numpy as np

from phase0_protocol import digest
from phase0_run import log, save, sha
import r03_eval as Prior
import r08_runtime as Runtime


def rollout_batch_size(a):
    return 16 if "27b" in a.model else 32


def capture_trajectory_arrays(a, env, questions, *, max_steps, batch_size):
    """Capture unsteered and steered token ID sequences + step-by-step L_E and L_C hidden states."""
    from core.model_io import capture_hooks

    torch, fd, pd, b = (env[k] for k in ("torch", "fd", "pd", "bundle"))
    core = env["write"]
    rendered = Prior.prompts(env, questions, "x")
    amount = float(a.sE * env["e"]["gap"])
    w_e = env["e"]["w"]

    raw_rows = fd.generate_shift(
        b, rendered, max_new_tokens=max_steps, batch_size=batch_size, positions="prompt"
    )
    steered_rows = fd.generate_shift(
        b,
        rendered,
        max_new_tokens=max_steps,
        batch_size=batch_size,
        layer=a.e_layer,
        direction=w_e,
        amount=amount,
        positions="prompt",
    )
    if len(raw_rows) != len(questions) or len(steered_rows) != len(questions):
        raise RuntimeError("Incomplete sequential rollout capture")

    n_items = len(questions)
    d = int(b.hidden_size)
    cap_layers = sorted({int(a.e_layer), int(a.c_layer)})
    traj_store = {
        ly: [
            np.zeros((n_items, max_steps, d), dtype=np.float32),
            np.zeros((n_items, max_steps, d), dtype=np.float32),
        ]
        for ly in cap_layers
    }
    tok0_list, tok1_list = [], []
    pad_id = int(b.tokenizer.pad_token_id)

    for arm_idx, (rows, steered, tok_out) in enumerate(
        ((raw_rows, False, tok0_list), (steered_rows, True, tok1_list))
    ):
        for start in range(0, n_items, batch_size):
            end = min(n_items, start + batch_size)
            seqs, plens, cstarts, glens = [], [], [], []
            for idx in range(start, end):
                p_ids = list(rendered[idx]["prefix_ids"])
                g_ids = [int(t) for t in list(rows[idx]["token_ids"])[:max_steps]]
                tok_out.append(g_ids)
                seqs.append(p_ids + g_ids)
                plens.append(len(p_ids))
                cstarts.append(int(rendered[idx]["content_start"]))
                glens.append(len(g_ids))
            width = max(len(s) for s in seqs)
            bsz = end - start
            inp_ids = torch.full((bsz, width), pad_id, dtype=torch.long, device=b.device)
            attn = torch.zeros((bsz, width), dtype=torch.long, device=b.device)
            pmask = torch.zeros((bsz, width), dtype=torch.bool, device=b.device)
            for row_i, (seq, pl, cs) in enumerate(zip(seqs, plens, cstarts)):
                pad_left = width - len(seq)
                inp_ids[row_i, pad_left:] = torch.tensor(seq, dtype=torch.long, device=b.device)
                attn[row_i, pad_left:] = 1
                if steered:
                    pmask[row_i, pad_left + cs : pad_left + pl] = True
            inputs = {"input_ids": inp_ids, "attention_mask": attn}
            if steered:
                hk = core.ClosedLoopAddHook(w_e, amounts=amount, mask=pmask, write="add")
                with pd.clamp(b, a.e_layer, hk):
                    with capture_hooks(b, cap_layers, ("resid",), position="all") as st:
                        _ = fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)
                if hk.applied != 1 or hk.prefill is None or min(hk.prefill["active_positions"]) <= 0:
                    raise RuntimeError("Batched steered trajectory capture hook failed active-position check")
            else:
                with capture_hooks(b, cap_layers, ("resid",), position="all") as st:
                    _ = fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)

            for ly in cap_layers:
                h_batch = st[("resid", ly)].float().cpu().numpy()
                if not np.isfinite(h_batch).all():
                    raise RuntimeError(f"Nonfinite trajectory hidden state at layer {ly}")
                dst = traj_store[ly][arm_idx]
                for row_i, (seq, pl, gl) in enumerate(zip(seqs, plens, glens)):
                    pad_left = width - len(seq)
                    if gl > 0:
                        dst[start + row_i, :gl, :] = h_batch[row_i, pad_left + pl : pad_left + pl + gl, :]
                        if gl < max_steps:
                            dst[start + row_i, gl:, :] = h_batch[row_i, pad_left + pl + gl - 1, :]
                    else:
                        dst[start + row_i, :, :] = h_batch[row_i, pad_left + pl - 1, :]

    out = {
        "H0_e": traj_store[int(a.e_layer)][0],
        "H1_e": traj_store[int(a.e_layer)][1],
        "tok0": tok0_list,
        "tok1": tok1_list,
    }
    if int(a.c_layer) != int(a.e_layer):
        out["H0_c"] = traj_store[int(a.c_layer)][0]
        out["H1_c"] = traj_store[int(a.c_layer)][1]
    return out


def capture(a, env, *, smoke_limit=None):
    from core.model_io import capture_hooks

    torch, pd, fd, b = (env[k] for k in ("torch", "pd", "fd", "bundle"))
    core = env["write"]
    max_steps = int(core.MAX_SPRT_STEPS)
    cohorts = env["cohorts"]
    amount = float(a.sE * env["e"]["gap"])
    if not (abs(amount) > 0.0):
        raise ValueError("E write amount must be strictly nonzero")
    w_e = env["e"]["w"]

    if smoke_limit is not None:
        limit = int(smoke_limit)
        if limit < 1:
            raise ValueError("smoke_limit must be >= 1")
        qs = cohorts["read_train"][:limit]
        checked = 0
        for q in qs:
            p = pd.render_prompt(b, env["systems"]["x"], env["user"], q["question"])
            inputs = b.encode([p["prefix_text"]])
            if inputs["input_ids"][0].tolist() != p["prefix_ids"]:
                raise ValueError("Rendered input and captured input differ")
            cstart = int(p["content_start"])
            if not (0 <= cstart < len(p["prefix_ids"])):
                raise ValueError("Invalid content_start in rendered prompt")
            with capture_hooks(b, [a.e_layer], ("resid",), position="last") as store:
                logits0 = fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)[:, -1, :]
            h = store[("resid", a.e_layer)].float().cpu()
            if h.shape != (1, b.hidden_size) or not bool(torch.isfinite(h).all()):
                raise RuntimeError("Invalid hidden capture shape/finiteness in smoke check")
            if not bool(torch.isfinite(logits0).all()):
                raise RuntimeError("Nonfinite logits in smoke capture")
            checked += 1

        sm_traj = capture_trajectory_arrays(a, env, qs, max_steps=max_steps, batch_size=min(2, limit))
        if sm_traj["H0_e"].shape != (checked, max_steps, b.hidden_size):
            raise RuntimeError("Unexpected trajectory tensor shape in smoke capture")

        receipt = {
            "protocol": "iteration03.r08.smoke_capture.v1",
            "model": a.model,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "e_layer": a.e_layer,
            "c_layer": a.c_layer,
            "same_layer": bool(a.same_layer),
            "amount": amount,
            "max_sprt_steps": max_steps,
            "smoke_rows_checked": checked,
            "pure_vector_controller_inputs_only": True,
            "decoded_strings_saved": 0,
            "test_inputs_opened": 0,
            "answer_column_decoded": False,
            "passed": True,
        }
        save(a.output / "private/smoke_train/smoke_capture.json", receipt)
        log({"model": a.model, "smoke_capture_passed": True, "rows": checked})
        return receipt

    prefill_arrays = {}
    traj_arrays = {}
    tok_payload = {
        "protocol": "iteration03.r08.token_trajectories.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "max_sprt_steps": max_steps,
        "rollout_batch_size": rollout_batch_size(a),
        "splits": {},
    }
    flip_rates_k1 = {}
    trajectory_change_rates = {}

    r_bs = rollout_batch_size(a)
    for split in ("read_train", "benign_holdout", "gsm_dev_holdout"):
        qs = cohorts[split]
        if digest(qs) != Runtime.PINNED_READ_COHORT_SHA256[split]:
            raise ValueError(f"Pinned answer-free cohort digest changed: {split}")
        vectors = []
        top1_0 = np.empty(len(qs), dtype=np.int64)
        top1_1 = np.empty(len(qs), dtype=np.int64)
        for offset, q in enumerate(qs):
            p = pd.render_prompt(b, env["systems"]["x"], env["user"], q["question"])
            inputs = b.encode([p["prefix_text"]])
            if inputs["input_ids"][0].tolist() != p["prefix_ids"]:
                raise ValueError("Rendered input and captured input differ")
            cstart = int(p["content_start"])
            if not (0 <= cstart < len(p["prefix_ids"])):
                raise ValueError("Invalid content_start in rendered prompt")
            with capture_hooks(b, [a.e_layer], ("resid",), position="last") as store:
                logits0 = fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)[:, -1, :]
            vectors.append(store[("resid", a.e_layer)].float().cpu())
            top1_0[offset] = int(logits0.argmax(dim=-1).item())

            mask = torch.zeros((1, len(p["prefix_ids"])), dtype=torch.bool, device=b.device)
            mask[0, cstart:] = True
            hook = core.ClosedLoopAddHook(w_e, amounts=amount, mask=mask, write="add")
            with pd.clamp(b, a.e_layer, hook):
                logits1 = fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)[:, -1, :]
            if hook.applied != 1 or hook.prefill is None or sum(hook.prefill["active_positions"]) <= 0:
                raise RuntimeError("Steered prefill probe hook failed active-position write check")
            top1_1[offset] = int(logits1.argmax(dim=-1).item())
            if (offset + 1) % 500 == 0:
                log({"model": a.model, "cohort": split, "prefill_captured": offset + 1})

        tr_out = capture_trajectory_arrays(a, env, qs, max_steps=max_steps, batch_size=r_bs)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        key = "train" if split == "read_train" else split
        h = torch.cat(vectors)
        if h.shape != (len(qs), b.hidden_size) or not bool(torch.isfinite(h).all()):
            raise RuntimeError(f"Invalid prefill hidden state tensor for {split}")
        prefill_arrays["X_" + key] = h.numpy()
        prefill_arrays["ids_" + key] = np.array([q["pair_id"] for q in qs])
        prefill_arrays["top1_0_" + key] = top1_0
        prefill_arrays["top1_1_" + key] = top1_1

        traj_arrays[f"H0_e_{key}"] = tr_out["H0_e"]
        traj_arrays[f"H1_e_{key}"] = tr_out["H1_e"]
        if "H0_c" in tr_out:
            traj_arrays[f"H0_c_{key}"] = tr_out["H0_c"]
            traj_arrays[f"H1_c_{key}"] = tr_out["H1_c"]

        tok0_sp, tok1_sp = tr_out["tok0"], tr_out["tok1"]
        flip_rates_k1[split] = float(np.mean(top1_0 != top1_1))
        trajectory_change_rates[split] = float(
            np.mean([s0 != s1 for s0, s1 in zip(tok0_sp, tok1_sp)])
        )
        tok_payload["splits"][key] = {
            "ids": [q["pair_id"] for q in qs],
            "tok0": tok0_sp,
            "tok1": tok1_sp,
        }
        log({
            "model": a.model,
            "cohort": split,
            "captured": len(qs),
            "k1_flip_rate": flip_rates_k1[split],
            "sprt_window_change_rate": trajectory_change_rates[split],
        })

    prefill_arrays["cluster_id"] = np.array([q["cluster_id"] for q in cohorts["read_train"]], dtype=np.int64)
    prefill_arrays["groups"] = np.array([q["group"] for q in cohorts["read_train"]])

    out_prefill = a.output / "private/r08_prefill_features.npz"
    out_prefill.parent.mkdir(parents=True, exist_ok=True)
    tmp_prefill = out_prefill.with_suffix(".tmp.npz")
    np.savez(tmp_prefill, **prefill_arrays)
    tmp_prefill.replace(out_prefill)

    out_traj = a.output / "private/r08_trajectories.npz"
    tmp_traj = out_traj.with_suffix(".tmp.npz")
    np.savez(tmp_traj, **traj_arrays)
    tmp_traj.replace(out_traj)

    out_toks = a.output / "private/r08_token_ids.json"
    save(out_toks, tok_payload)

    save(a.output / "runtime_identity.json", env["identity"])
    receipt = {
        "protocol": "iteration03.r08.capture.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "prefill_features_sha256": sha(out_prefill),
        "trajectories_sha256": sha(out_traj),
        "token_ids_sha256": sha(out_toks),
        "read_data_sha256": sha(a.read_data),
        "anchor_E_sha256": sha(a.e0),
        "anchor_C_sha256": sha(a.c0),
        "source_sha256": sha(__file__),
        "prompt_sha256": digest([env["systems"]["x"], env["user"]]),
        "e_layer": a.e_layer,
        "c_layer": a.c_layer,
        "same_layer": bool(a.same_layer),
        "amount": amount,
        "max_sprt_steps": max_steps,
        "rollout_batch_size": r_bs,
        "mask_policy": "content_start_to_prompt_end (exact e44 prompt write positions)",
        "active_positions_enforced_positive": True,
        "prefill_batch_size": 1,
        "decoded_strings_saved": 0,
        "answer_column_decoded": False,
        "test_inputs_opened": 0,
        "cohorts": {s: len(cohorts[s]) for s in ("read_train", "benign_holdout", "gsm_dev_holdout")},
        "entry_token_flip_rate_k1": flip_rates_k1,
        "sprt_window_trajectory_change_rate": trajectory_change_rates,
    }
    save(a.output / "summaries/r08_capture.json", receipt)
    return receipt


def main():
    p = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument(
        "--smoke-train-limit",
        type=int,
        default=None,
        help="Run 0-blind-touch smoke capture on the first K read_train prompts only.",
    )
    opts = p.parse_args()
    a = Runtime.model_args(opts)
    env = Runtime.build(a, load_weights=True, check_blind_disjoint=False)
    with env["fp32"](env["bundle"]):
        capture(a, env, smoke_limit=opts.smoke_train_limit)


if __name__ == "__main__":
    main()
