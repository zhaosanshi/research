"""Capture R05 batch-1 closed-loop prefill entry observations without decoding."""
import argparse
from pathlib import Path

import numpy as np

from phase0_protocol import digest
from phase0_run import log, read, save, sha
import r02_run as R
import r05_runtime as Runtime

SPLITS = ("read_train", "fqa_dev", "tqa_tune", "benign_holdout", "gsm_dev_holdout")


def capture(a, env):
    torch, pd, fd, b = (env[k] for k in ("torch", "pd", "fd", "bundle"))
    write_mod = R.module("r05_cl_das_core", Runtime.HERE.parent / "core/cl_das.py")
    source = a.r03 / "private/read_data.json"
    source_hash = sha(source)
    data = read(source)
    manifest = data["manifest"]
    if (manifest["schema"] != "iteration03.r03.read_data.v1" or
            manifest["model"] != a.model or
            manifest["prior_runtime_fingerprint"] != env["identity"]["r02_parent"] or
            manifest["answer_column_decoded"] is not False or
            manifest["reference_values_decoded"] != 0 or
            manifest["test_inputs_opened"] != 0):
        raise ValueError("R03 reader data provenance is not isolated and answer-free")

    amount = float(a.sE * env["e"]["gap"])
    w_e = env["e"]["w"]
    rows = {}
    for split in SPLITS:
        qs = data[split]
        if manifest["cohort_sha256"][split] != digest(qs):
            raise ValueError(f"Reader cohort changed: {split}")
        t0_all = np.empty(len(qs), dtype=np.int64)
        t1_all = np.empty(len(qs), dtype=np.int64)
        jsd_all = np.empty(len(qs), dtype=np.float32)
        for offset, q in enumerate(qs):
            p = pd.render_prompt(b, env["systems"]["x"], env["user"], q["question"])
            encoded = b.encode([p["prefix_text"]])
            if encoded["input_ids"][0].tolist() != p["prefix_ids"]:
                raise ValueError("Rendered input and encoded prefix differ")
            inputs = {
                "input_ids": torch.tensor([p["prefix_ids"]], device=b.device, dtype=torch.long),
                "attention_mask": torch.ones((1, len(p["prefix_ids"])), device=b.device, dtype=torch.long),
            }
            l0 = fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)[:, -1, :].float()
            mask = torch.zeros((1, len(p["prefix_ids"])), dtype=torch.bool, device=b.device)
            mask[0, p["content_start"]:] = True
            hook = write_mod.ClosedLoopAddHook(w_e, amounts=amount, mask=mask, write="add")
            with pd.clamp(b, a.e_layer, hook):
                l1 = fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)[:, -1, :].float()
            if hook.applied != 1:
                raise RuntimeError("Prefill probe hook did not fire exactly once")
            lp0 = torch.log_softmax(l0, dim=-1)
            lp1 = torch.log_softmax(l1, dim=-1)
            t0_all[offset] = int(l0.argmax(dim=-1).item())
            t1_all[offset] = int(l1.argmax(dim=-1).item())
            jsd_all[offset] = float(fd.jsd(lp1, lp0)[0].item())
            if (offset + 1) % 500 == 0:
                log({"cohort": split, "captured": offset + 1})
        key = "train" if split == "read_train" else split
        if not np.isfinite(jsd_all).all():
            raise RuntimeError(f"Nonfinite prefill JSD in {split}")
        rows["top1_0_" + key] = t0_all
        rows["top1_1_" + key] = t1_all
        rows["jsd_" + key] = jsd_all
        rows["ids_" + key] = np.array([q["pair_id"] for q in qs])
        log({"cohort": split, "captured": len(qs)})

    if sha(source) != source_hash:
        raise ValueError("Reader data changed during prefill capture")
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "private").mkdir(parents=True, exist_ok=True)
    output = a.output / "private/cl_prefill_features.npz"
    tmp = output.with_suffix(".tmp.npz")
    np.savez(tmp, **rows)
    tmp.replace(output)
    save(a.output / "summaries/cl_capture.json", {
        "protocol": "iteration03.r05.cl_capture.v1",
        "model": a.model,
        "runtime_fingerprint": env["identity"]["fingerprint"],
        "r03_parent": env["identity"]["r03_parent"],
        "r04_parent": env["identity"]["r04_parent"],
        "cl_features_sha256": sha(output),
        "read_data_sha256": source_hash,
        "anchor_E_sha256": sha(a.e0),
        "source_sha256": sha(__file__),
        "prompt_sha256": digest([env["systems"]["x"], env["user"]]),
        "e_layer": a.e_layer,
        "sE": a.sE,
        "amount": amount,
        "batch_size": 1,
        "logits_to_keep": 1,
        "decode_tokens": 0,
        "answer_column_decoded": False,
        "test_inputs_opened": 0,
        "cohorts": {s: len(data[s]) for s in SPLITS},
        "entry_flip_rates": {
            ("train" if s == "read_train" else s): float(np.mean(
                rows["top1_0_" + ("train" if s == "read_train" else s)] !=
                rows["top1_1_" + ("train" if s == "read_train" else s)]
            ))
            for s in SPLITS
        },
        "mean_first_token_jsd": {
            ("train" if s == "read_train" else s): float(np.mean(
                rows["jsd_" + ("train" if s == "read_train" else s)]
            ))
            for s in SPLITS
        },
    })


def main():
    parser = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    a = Runtime.model_args(parser.parse_args())
    env = Runtime.build(a, question_only=True)
    with env["fp32"](env["bundle"]):
        capture(a, env)


if __name__ == "__main__":
    main()
