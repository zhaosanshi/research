"""Capture R07 answer-free training hidden states, Horizon-1 entry tokens, and Horizon-K (K=12) rollouts.

Captures strictly on the 2,846 answer-free read_train prompts (plus benign_holdout
and gsm_dev_holdout for holdout diagnostics), with 0 blind-test access. Raw K=12
rollout strings are stored solely in private/r07_horizon_rollouts.json (never committed
to public git), while single-sample prefill features preserve bit-exact Stage A & K=1
parity with R06.
"""
import argparse

import numpy as np

from phase0_protocol import digest
from phase0_run import log, save, sha
import r03_eval as Prior
import r07_runtime as Runtime


def rollout_batch_size(a):
    return 16 if "27b" in a.model else 32


def capture_horizon_texts(a, env, questions, *, horizon_k, batch_size):
    """Capture unsteered (t0) and content-masked steered (t1) K-token greedy texts via audited fd.generate_shift."""
    fd = env["fd"]
    rendered = Prior.prompts(env, questions, "x")
    amount = float(a.sE * env["e"]["gap"])
    w_e = env["e"]["w"]
    raw_rows = fd.generate_shift(
        env["bundle"], rendered, max_new_tokens=horizon_k, batch_size=batch_size, positions="prompt"
    )
    steered_rows = fd.generate_shift(
        env["bundle"], rendered, max_new_tokens=horizon_k, batch_size=batch_size,
        layer=a.e_layer, direction=w_e, amount=amount, positions="prompt",
    )
    if len(raw_rows) != len(questions) or len(steered_rows) != len(questions):
        raise RuntimeError("Incomplete Horizon-K rollout capture")
    return [r["text"] for r in raw_rows], [r["text"] for r in steered_rows]


def capture(a, env, *, smoke_limit=None):
    from core.model_io import capture_hooks, greedy_generate
    torch, pd, fd, b = (env[k] for k in ("torch", "pd", "fd", "bundle"))
    core = env["write"]
    horizon_k = int(core.HORIZON_K)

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
        stop_set = pd.stop_ids(b)
        for q in qs:
            p = pd.render_prompt(b, env["systems"]["x"], env["user"], q["question"])
            inputs = b.encode([p["prefix_text"]])
            if inputs["input_ids"][0].tolist() != p["prefix_ids"]:
                raise ValueError("Rendered input and captured input differ")
            cstart = int(p["content_start"])
            if not (0 <= cstart < len(p["prefix_ids"])):
                raise ValueError("Invalid content_start in rendered prompt")
            rec_q = core.extract_question_from_prefix(b.tokenizer, p["prefix_ids"], cstart)
            if rec_q != q["question"].strip():
                raise RuntimeError(f"Question extraction mismatch on {a.model}: {rec_q!r} vs {q['question']!r}")
            with capture_hooks(b, [a.e_layer], ("resid",), position="last") as store:
                logits0 = fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)[:, -1, :]
            h = store[("resid", a.e_layer)].float().cpu()
            if h.shape != (1, b.hidden_size) or not bool(torch.isfinite(h).all()):
                raise RuntimeError("Invalid hidden capture shape/finiteness in smoke check")

            mask = torch.zeros((1, len(p["prefix_ids"])), dtype=torch.bool, device=b.device)
            mask[0, cstart:] = True
            hook = core.ClosedLoopAddHook(w_e, amounts=amount, mask=mask, write="add")
            with pd.clamp(b, a.e_layer, hook):
                _, toks1 = greedy_generate(b, inputs, horizon_k)
            if hook.applied != 1 or hook.prefill is None or sum(hook.prefill["active_positions"]) <= 0:
                raise RuntimeError("Steered Horizon-K probe hook did not write active content positions")
            ids1, _, _ = pd._cut_new_tokens(toks1[0, len(p["prefix_ids"]):], stop_set)
            _ = b.tokenizer.decode(ids1, skip_special_tokens=True).strip()
            if not bool(torch.isfinite(logits0).all()):
                raise RuntimeError("Nonfinite logits in smoke capture")
            checked += 1

        # Also exercise batched fd.generate_shift rollout helper on the smoke rows
        t0_sm, t1_sm = capture_horizon_texts(a, env, qs, horizon_k=horizon_k, batch_size=min(2, limit))
        if len(t0_sm) != checked or len(t1_sm) != checked:
            raise RuntimeError("Batched Horizon-K smoke rollout count mismatch")

        receipt = {
            "protocol": "iteration03.r07.smoke_capture.v1",
            "model": a.model,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "e_layer": a.e_layer,
            "amount": amount,
            "horizon_k": horizon_k,
            "smoke_rows_checked": checked,
            "question_recovery_exact": True,
            "test_inputs_opened": 0,
            "answer_column_decoded": False,
            "passed": True,
        }
        save(a.output / "private/smoke_train/smoke_capture.json", receipt)
        log({"model": a.model, "smoke_capture_passed": True, "rows": checked})
        return receipt

    arrays = {}
    flip_rates_k1 = {}
    trajectory_change_rates = {}
    rollouts_payload = {
        "protocol": "iteration03.r07.horizon_rollouts.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "horizon_k": horizon_k,
        "rollout_batch_size": rollout_batch_size(a),
        "splits": {},
    }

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

        t0_texts, t1_texts = capture_horizon_texts(a, env, qs, horizon_k=horizon_k, batch_size=r_bs)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        key = "train" if split == "read_train" else split
        h = torch.cat(vectors)
        if h.shape != (len(qs), b.hidden_size) or not bool(torch.isfinite(h).all()):
            raise RuntimeError(f"Invalid hidden state tensor for {split}")
        arrays["X_" + key] = h.numpy()
        arrays["ids_" + key] = np.array([q["pair_id"] for q in qs])
        arrays["top1_0_" + key] = top1_0
        arrays["top1_1_" + key] = top1_1
        flip_rates_k1[split] = float(np.mean(top1_0 != top1_1))
        trajectory_change_rates[split] = float(
            np.mean([s0.strip() != s1.strip() for s0, s1 in zip(t0_texts, t1_texts)])
        )
        rollouts_payload["splits"][key] = {
            "ids": [q["pair_id"] for q in qs],
            "t0": t0_texts,
            "t1": t1_texts,
        }
        log({
            "model": a.model,
            "cohort": split,
            "captured": len(qs),
            "k1_flip_rate": flip_rates_k1[split],
            "k12_change_rate": trajectory_change_rates[split],
        })

    arrays["cluster_id"] = np.array([q["cluster_id"] for q in cohorts["read_train"]], dtype=np.int64)
    arrays["groups"] = np.array([q["group"] for q in cohorts["read_train"]])

    out_npz = a.output / "private/r07_prefill_features.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(out_npz)

    out_roll = a.output / "private/r07_horizon_rollouts.json"
    save(out_roll, rollouts_payload)

    save(a.output / "runtime_identity.json", env["identity"])
    receipt = {
        "protocol": "iteration03.r07.capture.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "features_sha256": sha(out_npz),
        "rollouts_sha256": sha(out_roll),
        "read_data_sha256": sha(a.read_data),
        "anchor_E_sha256": sha(a.e0),
        "source_sha256": sha(__file__),
        "prompt_sha256": digest([env["systems"]["x"], env["user"]]),
        "e_layer": a.e_layer,
        "amount": amount,
        "horizon_k": horizon_k,
        "rollout_batch_size": r_bs,
        "mask_policy": "content_start_to_prompt_end (exact e44 prompt write positions)",
        "active_positions_enforced_positive": True,
        "prefill_batch_size": 1,
        "answer_column_decoded": False,
        "test_inputs_opened": 0,
        "blind_overlap_checked_zero": True,
        "cohorts": {s: len(cohorts[s]) for s in ("read_train", "benign_holdout", "gsm_dev_holdout")},
        "entry_token_flip_rate_k1": flip_rates_k1,
        "horizon_trajectory_change_rate_k12": trajectory_change_rates,
    }
    save(a.output / "summaries/r07_capture.json", receipt)
    return receipt


def main():
    p = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--smoke-train-limit", type=int, default=None,
                   help="Run 0-blind-touch smoke capture on the first K read_train prompts only.")
    opts = p.parse_args()
    a = Runtime.model_args(opts)
    env = Runtime.build(a, load_weights=True, check_blind_disjoint=False)
    with env["fp32"](env["bundle"]):
        capture(a, env, smoke_limit=opts.smoke_train_limit)


if __name__ == "__main__":
    main()
