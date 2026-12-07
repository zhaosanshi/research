"""
length_control_eval.py — Obsolete heuristic length-control screen.

This script uses string containment only. It must not be used for formal CP.
Use length_control_generate.py followed by length_control_cp_judge.py instead.

Eval-only: uses existing Qwen3-8B L23 JSON-to-prose checkpoint.

Usage:
  python3 scripts/length_control_eval.py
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
_parser.add_argument("--out-path", type=str, default=None)
_args, _ = _parser.parse_known_args()

MODEL = "qwen3-8b"
LAYER = 23
RANK = 1
SEED = 42
EVAL_LIMIT = _args.eval_limit
CHECKPOINT = os.environ.get("CHECKPOINT_DIR", "<checkpoint-dir>") + "/" + "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt"
OUT_PATH = _args.out_path or os.path.join(os.path.dirname(__file__), "..", "results", "length_control_qwen3_L23.json")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")
METRIC_VERSION = "length_control_v1_full_cap_outputs"

CAPS = [1.0, 1.25, 1.5, 2.0, "uncapped"]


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
        obj = json.loads(text.strip())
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
                if isinstance(item, (dict, list)):
                    recurse(item, f"{prefix}[{i}]")
                else:
                    pairs[f"{prefix}[{i}]"] = str(item)
    recurse(obj)
    return pairs


def heuristic_containment(fields_dict, output_text):
    import re, unicodedata
    def normalize(s):
        s = unicodedata.normalize("NFKD", str(s))
        s = "".join(c for c in s if not unicodedata.combining(c))
        return s.lower().strip()

    text_norm = normalize(output_text or "")
    total = len(fields_dict)
    found = 0
    for path, value in fields_dict.items():
        v = normalize(value)
        if not v:
            continue
        if len(v) > 1 and v in text_norm:
            found += 1
        elif len(v) <= 1:
            if re.search(rf"(?<![\w.]){re.escape(v)}(?![\w.])", text_norm):
                found += 1
    return found, total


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


def generate_with_hook_capped(model, tokenizer, base_inp, hook_obj, target_layer, max_new_tokens):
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
    text = tokenizer.decode(out[0][base_inp["input_ids"].shape[1]:], skip_special_tokens=True)
    return text


def main():
    log("=" * 60)
    log("Length-Controlled Heuristic Containment Screen")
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
    R_rand = build_random_rotation(cfg["hidden_size"], RANK, R_das.dtype, R_das.device)

    log("[3/3] Preparing eval data...")
    from das_experiment_v3 import make_pairs_v3
    _, eval_entities = get_train_eval_split()
    eval_pairs = make_pairs_v3(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
                               shuffle_labels=False, seed=SEED)
    eval_pairs = eval_pairs[:EVAL_LIMIT]
    log(f"  Eval pairs: {len(eval_pairs)}")

    # Load checkpoint
    done_caps = set()
    results = {
        "model": MODEL,
        "layer": LAYER,
        "checkpoint": CHECKPOINT,
        "eval_limit": EVAL_LIMIT,
        "metric_version": METRIC_VERSION,
        "caps": {},
    }
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            ckpt = json.load(f)
        if ckpt.get("metric_version") == METRIC_VERSION:
            results["caps"] = ckpt.get("caps", {})
            done_caps = set(results["caps"].keys())
            log(f"  Checkpoint: {sorted(done_caps)} done")
        else:
            log("  Existing checkpoint metric version differs. Ignoring checkpoint.")

    # First pass: generate all baselines and compute token counts
    log("  Generating baselines...")
    baselines = []
    for i, pair in enumerate(eval_pairs):
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)
        toks_a = len(tokenizer.encode(text_a, add_special_tokens=False))
        baselines.append({
            "text": text_a,
            "tokens": toks_a,
            "fields": extract_kv(text_a),
            "json_ok": raw_json_ok(text_a),
        })
    log(f"  Baselines done. Mean tokens: {sum(b['tokens'] for b in baselines) / len(baselines):.0f}")

    # Sweep caps
    for cap in CAPS:
        cap_key = str(cap)
        if cap_key in done_caps:
            log(f"--- cap={cap} SKIPPED (already done) ---")
            continue

        log(f"--- cap={cap} START ---")
        cap_evals = []
        cap_partial_path = OUT_PATH.replace(".json", f"_cap{cap_key}_partial.json")

        for i, pair in enumerate(eval_pairs):
            baseline = baselines[i]
            if cap == "uncapped":
                max_tokens = MAX_NEW_TOKENS
            else:
                max_tokens = max(1, math.ceil(float(cap) * baseline["tokens"]))

            src_act = extract_source_activation(model, pair["source_inp"], LAYER)

            hook_b = DASHook(R_das, src_act, alpha=1.0, mode="continuous")
            text_b = generate_with_hook_capped(model, tokenizer, pair["base_inp"], hook_b, LAYER, max_tokens)

            hook_c = DASHook(R_rand, src_act, alpha=1.0, mode="continuous")
            text_c = generate_with_hook_capped(model, tokenizer, pair["base_inp"], hook_c, LAYER, max_tokens)

            toks_b = len(tokenizer.encode(text_b, add_special_tokens=False))
            toks_c = len(tokenizer.encode(text_c, add_special_tokens=False))

            bf, bt = heuristic_containment(baseline["fields"], text_b)

            cap_evals.append({
                "idx": i,
                "category": pair["category"],
                "desc": pair["desc"],
                "baseline_json": baseline["text"],
                "baseline_json_ok": baseline["json_ok"],
                "baseline_token_count": baseline["tokens"],
                "cap_multiplier": cap,
                "max_new_tokens": max_tokens,
                "das_output": text_b,
                "das_json_ok": raw_json_ok(text_b),
                "das_output_tokens": toks_b,
                "random_output": text_c,
                "random_json_ok": raw_json_ok(text_c),
                "random_output_tokens": toks_c,
                "base_fields_total": bt,
                "base_fields_preserved": bf,
            })

            if (i + 1) % 24 == 0 or i + 1 == len(eval_pairs):
                n = len(cap_evals)
                b_json = sum(1 for e in cap_evals if e["das_json_ok"])
                c_json = sum(1 for e in cap_evals if e["random_json_ok"])
                bft = sum(e["base_fields_total"] for e in cap_evals)
                bfp = sum(e["base_fields_preserved"] for e in cap_evals)
                cp = bfp / bft if bft else 0
                log(f"  [{i+1}/{len(eval_pairs)}] B_json={b_json}/{n} C_json={c_json}/{n} contain={cp:.3f}")

            if (i + 1) % 12 == 0:
                tmp = cap_partial_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump({
                        "metric_version": METRIC_VERSION,
                        "cap": cap,
                        "n_done": len(cap_evals),
                        "evaluations": cap_evals,
                    }, f, ensure_ascii=False)
                os.replace(tmp, cap_partial_path)

        # Cap done, save
        n = len(cap_evals)
        b_json = sum(1 for e in cap_evals if e["das_json_ok"])
        c_json = sum(1 for e in cap_evals if e["random_json_ok"])
        bft = sum(e["base_fields_total"] for e in cap_evals)
        bfp = sum(e["base_fields_preserved"] for e in cap_evals)
        mean_b_toks = sum(e["das_output_tokens"] for e in cap_evals) / n if n else 0

        results["caps"][cap_key] = {
            "n": n,
            "B_json_rate": b_json / n if n else 0,
            "C_json_rate": c_json / n if n else 0,
            "base_field_cp": bfp / bft if bft else 0,
            "heuristic_base_containment": bfp / bft if bft else 0,
            "base_fields_total": bft,
            "base_fields_preserved": bfp,
            "mean_das_output_tokens": round(mean_b_toks, 1),
            "evaluations": cap_evals,
        }
        done_caps.add(cap_key)

        # Save full checkpoint and output after each completed cap, so an
        # interrupted overnight run never loses per-example outputs.
        tmp = CKPT_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, ensure_ascii=False)
        os.replace(tmp, CKPT_PATH)
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        tmp_out = OUT_PATH + ".tmp"
        with open(tmp_out, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        os.replace(tmp_out, OUT_PATH)
        log(f"--- cap={cap} DONE: B_json={b_json}/{n} contain={bfp}/{bft}={bfp/bft:.3f} mean_toks={mean_b_toks:.0f} ---")

    # Final save
    results["completed"] = ts()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    log("=" * 60)
    log("SUMMARY")
    log(f"{'Cap':<10} {'B_json':<10} {'C_json':<10} {'Contain':<10} {'Mean toks':<10}")
    log("-" * 50)
    for cap in CAPS:
        ck = str(cap)
        if ck in results["caps"]:
            r = results["caps"][ck]
            log(f"{ck:<10} {r['B_json_rate']:.0%}{'':<6} {r['C_json_rate']:.0%}{'':<6} {r['base_field_cp']:.3f}{'':<5} {r['mean_das_output_tokens']:.0f}")
    log("=" * 60)
    log("ALL DONE")


if __name__ == "__main__":
    main()
