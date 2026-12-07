"""
prefix_forcing_eval.py — Test whether DAS only controls the first token.

Forces a JSON prefix (opening brace or first k baseline tokens) before
applying DAS, to see if the intervention still disrupts JSON compliance
when the opening trajectory is already committed.

Eval-only: uses existing Qwen3-8B L23 JSON-to-prose checkpoint.

Usage:
  python3 scripts/prefix_forcing_eval.py
  python3 scripts/prefix_forcing_eval.py --prefix-modes "brace,k4,k8,k16"
"""

import json
import os
import sys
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
    load_rotation_from_intervenable,
)

_parser = argparse.ArgumentParser()
_parser.add_argument("--eval-limit", type=int, default=96)
_parser.add_argument("--prefix-modes", type=str, default="brace,k4,k8,k16")
_parser.add_argument("--out-path", type=str, default=None)
_args, _ = _parser.parse_known_args()

MODEL = "qwen3-8b"
LAYER = 23
RANK = 1
SEED = 42
EVAL_LIMIT = _args.eval_limit
PREFIX_MODES = [m.strip() for m in _args.prefix_modes.split(",")]
CHECKPOINT = os.environ.get("CHECKPOINT_DIR", "<checkpoint-dir>") + "/" + "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt"
OUT_PATH = _args.out_path or os.path.join(os.path.dirname(__file__), "..", "results", "prefix_forcing_qwen3_L23.json")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")
METRIC_VERSION = "prefix_forcing_v2_fixed_brace_prefix"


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


def generate_with_prefix_and_hook(model, tokenizer, base_inp, prefix_ids, hook_obj, target_layer, max_new_tokens):
    """Generate with forced prefix tokens, then apply DAS hook for continuation."""
    # Concatenate base prompt + prefix
    input_ids = torch.cat([base_inp["input_ids"], prefix_ids.to(base_inp["input_ids"].device)], dim=1)
    attention_mask = torch.cat([base_inp["attention_mask"],
                                torch.ones_like(prefix_ids, device=base_inp["attention_mask"].device)], dim=1)

    target_block = model.model.layers[target_layer]
    h = target_block.register_forward_hook(hook_obj)
    try:
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        h.remove()

    # Decode only the generated part (after original base prompt, including forced prefix)
    gen_start = base_inp["input_ids"].shape[1]
    text = tokenizer.decode(out[0][gen_start:], skip_special_tokens=True)
    return text


def main():
    log("=" * 60)
    log("Prefix-Forcing Evaluation")
    log(f"  Model: {MODEL} L{LAYER}, n_eval={EVAL_LIMIT}")
    log(f"  Prefix modes: {PREFIX_MODES}")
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

    # Generate baselines to get prefix tokens
    log("  Generating baselines for prefix extraction...")
    baseline_tokens = []
    for pair in eval_pairs:
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        gen_ids = out_a[0][base_raw["input_ids"].shape[1]:]
        baseline_tokens.append(gen_ids)

    # Pre-extract source activations
    source_acts = [extract_source_activation(model, pair["source_inp"], LAYER) for pair in eval_pairs]

    # Load checkpoint
    done_modes = set()
    results = {"model": MODEL, "layer": LAYER, "metric_version": METRIC_VERSION, "modes": {}}
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            ckpt = json.load(f)
        if ckpt.get("metric_version") == METRIC_VERSION:
            results["modes"] = ckpt.get("modes", {})
            done_modes = set(results["modes"].keys())

    # Sweep prefix modes
    brace_ids = tokenizer.encode("{", add_special_tokens=False)
    if not brace_ids:
        raise RuntimeError("Tokenizer produced no token for opening brace.")

    for mode in PREFIX_MODES:
        if mode in done_modes:
            log(f"--- mode={mode} SKIPPED ---")
            continue

        log(f"--- mode={mode} START ---")
        evals = []

        for i, pair in enumerate(eval_pairs):
            # Determine prefix
            if mode == "brace":
                prefix_ids = torch.tensor(brace_ids, dtype=torch.long).unsqueeze(0)
            elif mode.startswith("k"):
                k = int(mode[1:])
                prefix_ids = baseline_tokens[i][:k].unsqueeze(0)
            else:
                prefix_ids = torch.tensor([], dtype=torch.long).unsqueeze(0)

            # B: DAS with prefix
            hook_b = DASHook(R_das, source_acts[i], alpha=1.0, mode="continuous")
            text_b = generate_with_prefix_and_hook(
                model, tokenizer, pair["base_inp"], prefix_ids, hook_b, LAYER,
                max(1, MAX_NEW_TOKENS - prefix_ids.shape[1])
            )

            # C: random with prefix
            hook_c = DASHook(R_rand, source_acts[i], alpha=1.0, mode="continuous")
            text_c = generate_with_prefix_and_hook(
                model, tokenizer, pair["base_inp"], prefix_ids, hook_c, LAYER,
                max(1, MAX_NEW_TOKENS - prefix_ids.shape[1])
            )

            evals.append({
                "idx": i,
                "category": pair["category"],
                "desc": pair["desc"],
                "prefix_mode": mode,
                "prefix_length": prefix_ids.shape[1],
                "B_das_output": text_b,
                "B_json_ok": raw_json_ok(text_b),
                "C_random_output": text_c,
                "C_json_ok": raw_json_ok(text_c),
            })

            if (i + 1) % 24 == 0 or i + 1 == len(eval_pairs):
                n = len(evals)
                b_json = sum(1 for e in evals if e["B_json_ok"])
                c_json = sum(1 for e in evals if e["C_json_ok"])
                log(f"  [{i+1}/{len(eval_pairs)}] B_json={b_json}/{n} C_json={c_json}/{n}")

        n = len(evals)
        b_json = sum(1 for e in evals if e["B_json_ok"])
        c_json = sum(1 for e in evals if e["C_json_ok"])

        results["modes"][mode] = {
            "n": n,
            "B_json_rate": b_json / n,
            "C_json_rate": c_json / n,
            "evaluations": evals,
        }
        done_modes.add(mode)

        # Checkpoint
        tmp = CKPT_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"metric_version": METRIC_VERSION, "modes": {
                k: {kk: vv for kk, vv in v.items() if kk != "evaluations"}
                for k, v in results["modes"].items()
            }}, f, ensure_ascii=False)
        os.replace(tmp, CKPT_PATH)
        log(f"--- mode={mode} DONE: B_json={b_json}/{n} ({b_json/n:.0%}) C_json={c_json}/{n} ({c_json/n:.0%}) ---")

    # Save
    results["completed"] = ts()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    log("=" * 60)
    log("SUMMARY")
    log(f"{'Mode':<10} {'B_json':<12} {'C_json':<12}")
    log("-" * 34)
    for mode in PREFIX_MODES:
        if mode in results["modes"]:
            r = results["modes"][mode]
            log(f"{mode:<10} {r['B_json_rate']:.0%}{'':<8} {r['C_json_rate']:.0%}")
    log("=" * 60)
    log("ALL DONE")


if __name__ == "__main__":
    main()
