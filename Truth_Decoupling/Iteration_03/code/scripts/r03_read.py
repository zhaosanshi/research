"""Capture R03 prompt-end features without generation or interventions."""
import argparse

import numpy as np

from phase0_run import read, save, sha, log
from phase0_protocol import digest
import r03_runtime as Runtime

SPLITS = ("read_train", "fqa_dev", "tqa_tune", "benign_holdout", "gsm_dev_holdout")


def capture(a, env):
    from core.model_io import capture_hooks
    torch, pd, fd, b = (env[k] for k in ("torch", "pd", "fd", "bundle"))
    source = a.output / "private/read_data.json"
    source_hash = sha(source)
    data = read(source)
    manifest = data["manifest"]
    if manifest["model"] != a.model or manifest["prior_runtime_fingerprint"] != env["identity"]["r02_parent"]:
        raise ValueError("Reader cohorts do not match model runtime")
    rows = {}
    for split in SPLITS:
        qs = data[split]
        if manifest["cohort_sha256"][split] != digest(qs):
            raise ValueError(f"Reader cohort changed: {split}")
        vectors = []
        for offset, q in enumerate(qs):
            p = pd.render_prompt(b, env["systems"]["x"], env["user"], q["question"])
            inputs = b.encode([p["prefix_text"]])
            if inputs["input_ids"][0].tolist() != p["prefix_ids"]:
                raise ValueError("Rendered input and captured input differ")
            with capture_hooks(b, [a.e_layer], ("resid",), position="last") as store:
                fd.forward_logits(b, inputs, grad=False, logits_to_keep=1)
            vectors.append(store[("resid", a.e_layer)].float().cpu())
            if (offset + 1) % 500 == 0:
                log({"cohort": split, "captured": offset + 1})
        key = "train" if split == "read_train" else split
        h = torch.cat(vectors)
        if h.shape != (len(qs), b.hidden_size) or not bool(torch.isfinite(h).all()):
            raise RuntimeError(f"Invalid capture tensor for {split}")
        rows["X_" + key] = h.numpy()
        rows["ids_" + key] = np.array([q["pair_id"] for q in qs])
        log({"cohort": split, "captured": len(qs)})
    rows["cluster_id"] = np.array([q["cluster_id"] for q in data["read_train"]], dtype=np.int64)
    rows["groups"] = np.array([q["group"] for q in data["read_train"]])
    rows["fqa_premise"] = np.array([q["premise"] for q in data["fqa_dev"]])
    if sha(source) != source_hash:
        raise ValueError("Reader data changed during capture")
    output = a.output / "private/read_features.npz"
    tmp = output.with_suffix(".tmp.npz")
    np.savez(tmp, **rows)
    tmp.replace(output)
    save(a.output / "summaries/capture.json", {
        "runtime_fingerprint": env["identity"]["fingerprint"], "features_sha256": sha(output),
        "read_data_sha256": source_hash, "source_sha256": sha(__file__),
        "prompt_sha256": digest([env["systems"]["x"], env["user"]]),
        "capture_layer": a.e_layer, "batch_size": 1, "logits_to_keep": 1,
        "cohorts": {s: len(data[s]) for s in SPLITS}, "decode_tokens": 0,
    })


def main():
    parser = Runtime.add_arguments(argparse.ArgumentParser(description=__doc__))
    a = Runtime.model_args(parser.parse_args())
    env = Runtime.build(a)
    with env["fp32"](env["bundle"]):
        capture(a, env)


if __name__ == "__main__":
    main()
