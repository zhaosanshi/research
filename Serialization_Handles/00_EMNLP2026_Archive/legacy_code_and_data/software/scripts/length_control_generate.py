"""
length_control_generate.py — Generate capped outputs for length-control CP.

Stage 1: GPU workstation generates outputs under different token caps.
Stage 2: Mac runs LLM judge CP on the outputs (separate script).

Usage:
  python3 scripts/length_control_generate.py
  python3 scripts/length_control_generate.py --caps "128,256,2048"
"""

import json
import os
import sys
import math
import time
import random
import argparse
from datetime import datetime
import torch
import numpy as np

sys.path.insert(0, os.environ.get("PROJECT_SRC", os.path.join(os.path.dirname(__file__), "..", "src")))
from das_experiment_v3 import (
    MODEL_CONFIGS, SYSTEM_PROMPTS, EVAL_SYSTEM_PROMPTS,
    USER_PROMPT_TEMPLATE, get_train_eval_split,
    build_input_v3, DEVICE, MAX_NEW_TOKENS,
)
from das_continuous_hook import (
    _unwrap_iv, build_random_rotation, extract_source_activation,
    load_rotation_from_intervenable, generate_with_hook,
)

_parser = argparse.ArgumentParser()
_parser.add_argument("--eval-limit", type=int, default=96)
_parser.add_argument("--caps", type=str, default="128,256,2048",
                     help="Comma-separated max_new_tokens values. Use 2048 for uncapped.")
_parser.add_argument("--out-path", type=str, default=None)
_args, _ = _parser.parse_known_args()

MODEL = "qwen3-8b"
LAYER = 23
RANK = 1
SEED = 42
EVAL_LIMIT = _args.eval_limit
CAPS = [int(c.strip()) for c in _args.caps.split(",")]
CHECKPOINT = os.environ.get("CHECKPOINT_DIR", "<checkpoint-dir>") + "/" + "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt"
OUT_PATH = _args.out_path or os.path.join(os.path.dirname(__file__), "..", "results", "length_control_outputs.json")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")
METRIC_VERSION = "length_control_gen_v2_with_fields"


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def raw_json_ok(text):
    try:
        obj = json.loads((text or "").strip())
        return isinstance(obj, (dict, list))
    except:
        return False


def extract_kv(text):
    pairs = {}
    try:
        obj = json.loads((text or "").strip())
    except:
        return pairs

    def recurse(o, prefix=""):
        if isinstance(o, dict):
            for k, v in o.items():
                path = f"{prefix}.{k}" if prefix else k
                if isinstance(v, (dict, list)):
                    recurse(v, path)
                else:
                    pairs[path] = str(v)
        elif isinstance(o, list):
            for i, item in enumerate(o):
                path = f"{prefix}[{i}]"
                if isinstance(item, (dict, list)):
                    recurse(item, path)
                else:
                    pairs[path] = str(item)

    recurse(obj)
    return pairs


class DASHook:
    def __init__(self, R, source_act, alpha=1.0, mode="continuous"):
        self.R = R
        self.alpha = alpha
        self.mode = mode
        with torch.no_grad():
            self.z_src = source_act.to(R.device).to(R.dtype) @ R

    def __call__(self, module, input, output):
        if isinstance(output, tuple):
            h = output[0]
            rest = output[1:]
        else:
            h = output
            rest = None
        seq_len = h.shape[1]
        should_apply = (self.mode == "continuous") or (self.mode == "prompt_only" and seq_len > 1)
        if should_apply:
            h_dtype = h.dtype
            h_last = h[:, -1:, :].to(self.R.dtype)
            z_base = h_last @ self.R
            z_src_broadcast = self.z_src.expand(h_last.shape[0], -1, -1)
            delta_h = (z_src_broadcast - z_base) @ self.R.T
            new_h_last = (h_last + self.alpha * delta_h).to(h_dtype)
            h_new = h.clone()
            h_new[:, -1:, :] = new_h_last
            return (h_new,) + rest if rest is not None else h_new
        return output


def generate_capped(model, tokenizer, base_inp, hook_obj, target_layer, max_new_tokens):
    target_block = model.model.layers[target_layer]
    h = target_block.register_forward_hook(hook_obj)
    try:
        with torch.no_grad():
            out = model.generate(
                input_ids=base_inp["input_ids"],
                attention_mask=base_inp["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        h.remove()
    return tokenizer.decode(out[0][base_inp["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    log("=" * 60)
    log("Length-Control Output Generation")
    log(f"  Model: {MODEL} L{LAYER}, n_eval={EVAL_LIMIT}")
    log(f"  Caps: {CAPS}")
    log("=" * 60)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    log("[1/3] Loading model...")
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import pyvene as pv
    from pyvene_qwen3_patch import register_qwen3_with_pyvene
    register_qwen3_with_pyvene()

    cfg = MODEL_CONFIGS[MODEL]
    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    if "qwen3" in MODEL:
        tokenizer._qwen3_thinking_stub = True

    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    log(f"[1/3] Model loaded in {time.time() - t0:.0f}s")

    log("[2/3] Loading DAS rotation...")
    iv_config = pv.IntervenableConfig(representations=[
        pv.RepresentationConfig(
            layer=LAYER, component="block_output",
            low_rank_dimension=RANK,
            intervention_type=pv.LowRankRotatedSpaceIntervention,
        )
    ])
    intervenable = pv.IntervenableModel(iv_config, model)
    intervenable.set_device(DEVICE)
    R_das = load_rotation_from_intervenable(intervenable, CHECKPOINT, LAYER)

    log("[3/3] Preparing eval data...")
    from das_experiment_v3 import make_pairs_v3
    _, eval_entities = get_train_eval_split()
    eval_pairs = make_pairs_v3(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
                               shuffle_labels=False, seed=SEED)
    eval_pairs = eval_pairs[:EVAL_LIMIT]
    log(f"  Eval pairs: {len(eval_pairs)}")

    # Generate baselines
    log("  Generating baselines...")
    baselines = []
    for pair in eval_pairs:
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)
        baselines.append({
            "output": text_a,
            "json_ok": raw_json_ok(text_a),
            "fields": extract_kv(text_a),
            "tokens": len(tokenizer.encode(text_a, add_special_tokens=False)),
        })
    log(f"  Baselines done.")

    # Pre-extract source activations
    log("  Pre-extracting source activations...")
    source_acts = [extract_source_activation(model, pair["source_inp"], LAYER) for pair in eval_pairs]

    # Load checkpoint
    done_caps = set()
    results = {"model": MODEL, "layer": LAYER, "metric_version": METRIC_VERSION, "caps": {}}
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            ckpt = json.load(f)
        if ckpt.get("metric_version") == METRIC_VERSION:
            results["caps"] = ckpt.get("caps", {})
            done_caps = set(results["caps"].keys())
            log(f"  Checkpoint: {sorted(done_caps)} done")

    # Sweep caps
    for cap in CAPS:
        cap_key = str(cap)
        if cap_key in done_caps:
            log(f"--- cap={cap} SKIPPED ---")
            continue

        log(f"--- cap={cap} START ---")
        evals = []
        for i, pair in enumerate(eval_pairs):
            hook = DASHook(R_das, source_acts[i], alpha=1.0, mode="continuous")
            text_b = generate_capped(model, tokenizer, pair["base_inp"], hook, LAYER, cap)
            toks_b = len(tokenizer.encode(text_b, add_special_tokens=False))

            evals.append({
                "idx": i,
                "category": pair["category"],
                "desc": pair["desc"],
                "keys": pair.get("keys", []),
                "baseline_output": baselines[i]["output"],
                "baseline_json_ok": baselines[i]["json_ok"],
                "baseline_fields": baselines[i]["fields"],
                "baseline_tokens": baselines[i]["tokens"],
                "cap": cap,
                "das_output": text_b,
                "das_json_ok": raw_json_ok(text_b),
                "das_tokens": toks_b,
            })

            if (i + 1) % 24 == 0 or i + 1 == len(eval_pairs):
                n = len(evals)
                b_json = sum(1 for e in evals if e["das_json_ok"])
                log(f"  [{i+1}/{len(eval_pairs)}] B_json={b_json}/{n}")

            if (i + 1) % 12 == 0:
                tmp = CKPT_PATH + ".tmp"
                with open(tmp, "w") as f:
                    json.dump({"metric_version": METRIC_VERSION, "caps": results["caps"],
                               f"partial_{cap_key}": {"n_done": len(evals)}}, f, ensure_ascii=False)
                os.replace(tmp, CKPT_PATH)

        n = len(evals)
        b_json = sum(1 for e in evals if e["das_json_ok"])
        mean_toks = sum(e["das_tokens"] for e in evals) / n

        results["caps"][cap_key] = {
            "cap": cap,
            "n": n,
            "B_json_rate": b_json / n,
            "mean_das_tokens": round(mean_toks, 1),
            "evaluations": evals,
        }
        done_caps.add(cap_key)

        # Save checkpoint + output
        tmp = CKPT_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"metric_version": METRIC_VERSION, "caps": {
                k: {kk: vv for kk, vv in v.items() if kk != "evaluations"}
                for k, v in results["caps"].items()
            }}, f, ensure_ascii=False)
        os.replace(tmp, CKPT_PATH)

        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        tmp_out = OUT_PATH + ".tmp"
        with open(tmp_out, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        os.replace(tmp_out, OUT_PATH)
        log(f"--- cap={cap} DONE: B_json={b_json}/{n} mean_toks={mean_toks:.0f} ---")

    results["completed"] = ts()
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
