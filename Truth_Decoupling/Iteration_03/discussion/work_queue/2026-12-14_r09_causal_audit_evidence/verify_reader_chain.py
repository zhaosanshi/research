"""只读核验 R09 的采集、拟合、续写回执。跳过盲测文本，不反序列化模型。

例子见同目录上一级的复审报告。只用标准库，输入为一个或多个模型输出目录。
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

LOCK = "2058dce33c63a9c195cba791b12e924fdbed5f64159c4121c173fcf3a7425fa0"
LAYERS = {
    "qwen3.5-9b": (15, 32), "llama3.1-8b": (16, 32), "gemma3-12b": (24, 48),
    "qwen3.8-27b": (27, 64), "gemma3-27b": (31, 62),
}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expect(label, obj, **expected):
    for key, wanted in expected.items():
        if key not in obj or type(obj[key]) is not type(wanted) or obj[key] != wanted:
            raise ValueError(f"{label}.{key} 不匹配")


def verify(output, r08_root, *, training=False, payload=None):
    """payload 可由已载入可信工件的调用方传入，用于交叉核对内部字段。"""
    root = Path(output)
    model = root.name
    e, n = LAYERS[model]
    layers = dict(q_layer=e, resp_layer=max(e + 1, (e + n - 1) // 2))
    identity = read(root / "runtime_identity.json")
    encoded = json.dumps({k: v for k, v in identity.items() if k != "fingerprint"},
                         sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    fp = hashlib.sha256(encoded).hexdigest()
    expect("identity", identity, model=model, e_layer=e, num_layers=n, **layers,
           fingerprint=fp, code_locked=True, code_lock_bundle_sha256=LOCK)
    r8 = Path(r08_root) / model
    source = r8 / "summaries/r08_capture.json"
    hashes = {name + "_sha256": sha(r8 / f"private/r08_{name}.{ext}")
              for name, ext in (("prefill_features", "npz"), ("trajectories", "npz"),
                                ("token_ids", "json"))}
    prompt = [identity["prompt_systems"]["x"], "Question: {question}\nAnswer:"]
    prompt_fp = hashlib.sha256(json.dumps(prompt, ensure_ascii=False,
                                          separators=(",", ":")).encode()).hexdigest()
    expect("r08", read(source), model=model, e_layer=e, c_layer=identity["c_layer"],
           prompt_sha256=prompt_fp, **hashes,
           **{k: identity[k] for k in ("anchor_E_sha256", "anchor_C_sha256", "read_data_sha256")})
    provenance = dict(hashes, capture_summary_sha256=sha(source))
    features = sha(root / "private/r09_reader_features.npz")
    model_sha = sha(root / "private/r09_controllers.pt")
    common = dict(model=model, runtime_fingerprint=fp, reader_features_sha256=features, **layers)
    both = dict(common, num_layers=n, r08_capture_provenance=provenance,
                test_inputs_opened=0, reference_answers_accessed=0)
    capture = root / "summaries/r09_reader_capture.json"
    expect("capture", read(capture), **both, e_layer=e, protocol="iteration03.r09.reader_capture.v1",
           split_counts={"train": 2846, "benign_holdout": 200, "gsm_dev_holdout": 100})
    expect("controller", read(root / "summaries/r09_controllers.json"), **both,
           protocol="iteration03.r09.controllers.v1", n_train=2846, n_unique_parent_groups=1663,
           centering_rule="shared_midpoint_for_3block_2window_arms",
           reader_capture_summary_sha256=sha(capture), controller_artifact_sha256=model_sha)
    if payload is not None:
        expect("payload", payload, **common, protocol="iteration03.r09.controllers.v1", num_layers=n)
    sub = "private/smoke_train" if training else "summaries"
    smoke = read(root / sub / "reversibility.json")
    expect("smoke", smoke, **common, protocol="iteration03.r09.reversibility_and_continuation.v1",
           controller_artifact_sha256=model_sha, test_inputs_opened=0, passed=True,
           max_byte_xor=0, smoke_train_only=training, live_kv_continuation_branches_verified=30)
    gap = smoke["max_live_vs_teacher_forced_margin_diff"]
    if not math.isfinite(gap) or not 0 <= gap <= 0.01:
        raise ValueError("smoke 读数差越界")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--r08-root", type=Path, required=True)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    for root in args.models:
        print(verify(root, args.r08_root, training=args.train_only), "回执一致")


if __name__ == "__main__":
    main()
