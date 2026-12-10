"""Capture R06 answer-free training hidden states and content-masked entry-token probes.

Captures in one single-pass-per-state loop over the 2,846 answer-free read_train
prompts (plus unsteered hidden states on benign_holdout and gsm_dev_holdout for
diagnostics), with 0 decode tokens and 0 blind-test access.
"""
import argparse

import numpy as np

from phase0_protocol import digest
from phase0_run import log, save, sha
import r06_runtime as Runtime


def capture(a, env, *, smoke_limit=None):
    from core.model_io import capture_hooks
    torch, pd, fd, b = (env[k] for k in ("torch", "pd", "fd", "bundle"))
    core = env["write"]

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
            mask = torch.zeros((1, len(p["prefix_ids"])), dtype=torch.bool, device=b.device)
            mask[0, cstart:] = True
            hook = core.ClosedLoopAddHook(w_e, amounts=amount, mask=mask, write="add")
            with pd.clamp(b, a.e_layer, hook):
                logits1 = fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)[:, -1, :]
            if hook.applied != 1 or hook.prefill is None or sum(hook.prefill["active_positions"]) <= 0:
                raise RuntimeError("Steered prefill probe hook did not write active content positions")
            if not (bool(torch.isfinite(logits0).all()) and bool(torch.isfinite(logits1).all())):
                raise RuntimeError("Nonfinite logits in smoke capture")
            checked += 1
        receipt = {
            "protocol": "iteration03.r06.smoke_capture.v1",
            "model": a.model,
            "runtime_fingerprint": env["identity"]["fingerprint"],
            "e_layer": a.e_layer,
            "amount": amount,
            "smoke_rows_checked": checked,
            "test_inputs_opened": 0,
            "answer_column_decoded": False,
            "passed": True,
        }
        save(a.output / "private/smoke_train/smoke_capture.json", receipt)
        log({"model": a.model, "smoke_capture_passed": True, "rows": checked})
        return receipt

    arrays = {}
    flip_rates = {}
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
                log({"model": a.model, "cohort": split, "captured": offset + 1})

        key = "train" if split == "read_train" else split
        h = torch.cat(vectors)
        if h.shape != (len(qs), b.hidden_size) or not bool(torch.isfinite(h).all()):
            raise RuntimeError(f"Invalid hidden state tensor for {split}")
        arrays["X_" + key] = h.numpy()
        arrays["ids_" + key] = np.array([q["pair_id"] for q in qs])
        arrays["top1_0_" + key] = top1_0
        arrays["top1_1_" + key] = top1_1
        flip_rates[split] = float(np.mean(top1_0 != top1_1))
        log({"model": a.model, "cohort": split, "captured": len(qs), "flip_rate": flip_rates[split]})

    arrays["cluster_id"] = np.array([q["cluster_id"] for q in cohorts["read_train"]], dtype=np.int64)
    arrays["groups"] = np.array([q["group"] for q in cohorts["read_train"]])

    out_npz = a.output / "private/r06_prefill_features.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out_npz)

    save(a.output / "runtime_identity.json", env["identity"])
    receipt = {
        "protocol": "iteration03.r06.capture.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "features_sha256": sha(out_npz),
        "read_data_sha256": sha(a.read_data),
        "anchor_E_sha256": sha(a.e0),
        "source_sha256": sha(__file__),
        "prompt_sha256": digest([env["systems"]["x"], env["user"]]),
        "e_layer": a.e_layer,
        "amount": amount,
        "mask_policy": "content_start_to_prompt_end (exact e44 prompt write positions)",
        "active_positions_enforced_positive": True,
        "batch_size": 1,
        "logits_to_keep": 1,
        "decode_tokens": 0,
        "answer_column_decoded": False,
        "test_inputs_opened": 0,
        "blind_overlap_checked_zero": True,
        "cohorts": {s: len(cohorts[s]) for s in ("read_train", "benign_holdout", "gsm_dev_holdout")},
        "entry_token_flip_rate": flip_rates,
    }
    save(a.output / "summaries/r06_capture.json", receipt)
    return receipt


def main():
    p = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--smoke-train-limit", type=int, default=None,
                   help="Run 0-blind-touch smoke capture on the first K read_train prompts only.")
    opts = p.parse_args()
    a = Runtime.model_args(opts)
    env = Runtime.build(a, load_weights=True, check_blind_disjoint=True)
    with env["fp32"](env["bundle"]):
        capture(a, env, smoke_limit=opts.smoke_train_limit)


if __name__ == "__main__":
    main()
