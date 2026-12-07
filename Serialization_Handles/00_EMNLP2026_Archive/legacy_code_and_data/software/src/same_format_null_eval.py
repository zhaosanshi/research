"""
same_format_null_eval.py — Same-format null experiment

用已训好的 JSON→plaintext DAS checkpoint，在 JSON→JSON paraphrase 对上 eval。
如果 SDR ≈ 0%，证明 DAS 学到的是格式方向，不是 generic system-prompt direction。

照搬 eval_only_from_checkpoint.py，唯一改动：
  make_pairs_v3(..., same_format_null="json")

Usage:
  python3 src/same_format_null_eval.py \
    --model qwen3-8b --layer 23 \
    --checkpoint <checkpoint-dir>/v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt
"""

import argparse
import json
import os
import time
import random
import torch
import numpy as np
from datetime import datetime
from collections import Counter

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from das_experiment_v3 import (
    MODEL_CONFIGS, SYSTEM_PROMPTS, TRAIN_SYSTEM_PROMPTS, EVAL_SYSTEM_PROMPTS,
    USER_PROMPT_TEMPLATE, ENTITIES, get_train_eval_split,
    build_input_v3, check_semc_keywords,
    make_pairs_v3, DEVICE, OUTPUT_DIR, MAX_NEW_TOKENS,
)
from sc_classifier import classify_three_tier_json, classify_three_tier_xml
from das_continuous_hook import (
    _unwrap_iv, build_random_rotation, extract_source_activation,
    DASHook, generate_with_hook,
)


def check_sc_three_levels(output, fmt="json"):
    """Three-tier parser diagnostic used by same-format null evaluation."""
    if fmt == "xml":
        return classify_three_tier_xml(output)
    return classify_three_tier_json(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--T", type=int, default=8)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.model]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    exp_name = "same_format_null_{}_L{}_r{}_s{}".format(
        args.model, args.layer, args.rank, args.seed)

    print("=" * 70, flush=True)
    print("Same-Format Null Experiment: " + exp_name, flush=True)
    print("  Model: " + cfg["path"], flush=True)
    print("  Layer: L{} · Rank: {} · Seed: {}".format(
        args.layer, args.rank, args.seed), flush=True)
    print("  Checkpoint: " + args.checkpoint, flush=True)
    print("  Null type: same_format_null='json' (both sides JSON)", flush=True)
    print("  Expected SDR: ~0% (DAS should NOT disrupt JSON→JSON)", flush=True)
    print("=" * 70, flush=True)

    # ===== 1. Load model (same as eval_only) =====
    print("\n[1/4] Loading model...", flush=True)
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    if "qwen3" in args.model:
        tokenizer._qwen3_thinking_stub = True

    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print("  Loaded in {:.0f}s".format(time.time() - t0), flush=True)

    # ===== 2. Load DAS checkpoint (same as eval_only) =====
    print("\n[2/4] Setting up DAS + loading checkpoint...", flush=True)
    import pyvene as pv
    from pyvene_qwen3_patch import register_qwen3_with_pyvene
    register_qwen3_with_pyvene()
    target_layers = [args.layer]
    config = pv.IntervenableConfig(representations=[
        pv.RepresentationConfig(
            layer=li, component="block_output",
            low_rank_dimension=args.rank,
            intervention_type=pv.LowRankRotatedSpaceIntervention,
        ) for li in target_layers
    ])
    intervenable = pv.IntervenableModel(config, model)
    intervenable.set_device(DEVICE)

    ckpt = torch.load(args.checkpoint, map_location=DEVICE, weights_only=False)
    state = ckpt["intervenable_state"]
    name_to_param = {n: p for n, p in intervenable.named_parameters()}
    loaded = 0
    for n, v in state.items():
        if n in name_to_param:
            with torch.no_grad():
                name_to_param[n].data.copy_(v.to(DEVICE))
            loaded += 1
    print("  Loaded {}/{} params from checkpoint".format(loaded, len(state)), flush=True)

    R_das = None
    for mod_any in intervenable.interventions.values():
        mod = _unwrap_iv(mod_any)
        R_das = mod.rotate_layer.weight.detach().clone()
    print("  DAS W shape={}, ||W||_F={:.4f}".format(tuple(R_das.shape), R_das.norm().item()), flush=True)

    # ===== 3. Build same-format null pairs =====
    # KEY DIFFERENCE: same_format_null="json" → both base and source use JSON prompts
    print("\n[3/4] Building SAME-FORMAT NULL eval pairs...", flush=True)
    _, eval_entities = get_train_eval_split()
    eval_pairs = make_pairs_v3(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
                               shuffle_labels=False, seed=args.seed,
                               base_format="json",
                               same_format_null="json")
    print("  Null eval pairs: {} (both sides JSON)".format(len(eval_pairs)), flush=True)

    # ===== 4. Run evaluation (same as eval_only) =====
    print("\n[4/4] Running null evaluation...", flush=True)

    results = {
        "experiment": exp_name,
        "version": "same_format_null",
        "model": args.model, "model_path": cfg["path"],
        "layer": args.layer, "rank": args.rank, "seed": args.seed,
        "checkpoint": args.checkpoint,
        "null_type": "same_format_null=json",
        "started": datetime.now().isoformat(),
        "evaluations": [],
    }

    for i, pair in enumerate(eval_pairs):
        src_act = extract_source_activation(model, pair["source_inp"], args.layer)

        # A: no intervention (should produce JSON)
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)

        # B_continuous: DAS intervention (should NOT disrupt JSON since source is also JSON)
        hook_b_c = DASHook(R_das, src_act, mode="continuous")
        text_b_cont = generate_with_hook(model, tokenizer, pair["base_inp"],
                                          hook_b_c, args.layer, MAX_NEW_TOKENS)

        ev = {
            "idx": i, "category": pair["category"],
            "system_prompt": pair["system_prompt_key"],
            "desc": pair["desc"], "entities": pair["entities"],
            "base_system": pair["base_system"][:80],
            "source_system": pair["source_system"][:80],
            "A_no_intervention": {
                "output": text_a,
                "sc": check_sc_three_levels(text_a, fmt="json"),
            },
            "B_das_continuous": {
                "output": text_b_cont,
                "sc": check_sc_three_levels(text_b_cont, fmt="json"),
            },
        }

        if i % 10 == 0:
            print("  [{}/{}] {} A={} B_c={}".format(
                i + 1, len(eval_pairs), pair["desc"][:24],
                ev["A_no_intervention"]["sc"][:6],
                ev["B_das_continuous"]["sc"][:6]), flush=True)

        results["evaluations"].append(ev)

    results["completed"] = datetime.now().isoformat()

    # Summary
    n = len(results["evaluations"])
    a_sc = Counter(e["A_no_intervention"]["sc"] for e in results["evaluations"])
    b_sc = Counter(e["B_das_continuous"]["sc"] for e in results["evaluations"])
    a_raw = a_sc.get("raw_parseable", 0)
    b_disrupted = n - b_sc.get("raw_parseable", 0)

    print("\n" + "=" * 70)
    print("SAME-FORMAT NULL RESULTS")
    print("=" * 70)
    print("  A (no intervention): {}".format(dict(a_sc)))
    print("  B (DAS continuous):  {}".format(dict(b_sc)))
    print("  A raw_parseable: {}/{}".format(a_raw, n))
    print("  B disrupted (not raw_parseable): {}/{}".format(b_disrupted, n))
    print("")
    if b_sc.get("raw_parseable", 0) >= n * 0.9:
        print("  ★ PASS: DAS does NOT disrupt same-format pairs.")
        print("    This confirms the learned direction is format-specific,")
        print("    not a generic system-prompt direction.")
    else:
        print("  ✗ FAIL: DAS disrupts same-format pairs!")
        print("    The learned direction may capture system-prompt variation,")
        print("    not just format control.")
    print("=" * 70)

    results["summary"] = {
        "A_no_intervention": dict(a_sc),
        "B_das_continuous": dict(b_sc),
    }

    out_path = os.path.join(OUTPUT_DIR, exp_name + "_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nSaved: " + out_path, flush=True)


if __name__ == "__main__":
    main()
