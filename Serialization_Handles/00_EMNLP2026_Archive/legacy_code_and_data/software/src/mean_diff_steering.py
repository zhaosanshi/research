"""
mean_diff_steering.py — Emotion-vector-style format control direction

用 Anthropic emotion vector 的方法找格式控制方向：
  format_direction = mean(JSON activations) - mean(text activations)
然后用 steering（减去 α * direction）打穿格式。

和 DAS 的对比：
  - DAS: 梯度优化找方向，替换分量
  - Mean-diff: 简单平均差找方向，steering 减方向
  - 如果两者方向高度对齐（cos > 0.8），说明子空间是鲁棒的

Usage:
  python3 src/mean_diff_steering.py --model mistral-7b --layer 15 --alpha 3.0
"""

import argparse
import json
import os
import time
import torch
import numpy as np
from datetime import datetime

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from das_experiment_v3 import (
    MODEL_CONFIGS, SYSTEM_PROMPTS, TRAIN_SYSTEM_PROMPTS, EVAL_SYSTEM_PROMPTS,
    ENTITIES, get_train_eval_split, build_input_v3,
    check_semc_keywords,
    DEVICE, MAX_NEW_TOKENS,
)
from sc_classifier import classify_three_tier_json, classify_three_tier_xml

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def check_sc_three_levels(output, fmt="json"):
    """Three-tier parser diagnostic used by mean-diff steering."""
    if fmt == "xml":
        return classify_three_tier_xml(output)
    return classify_three_tier_json(output)


def extract_last_hidden(model, tokenizer, system_prompt, user_prompt, layer):
    text = build_input_v3(tokenizer, system_prompt, user_prompt)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    with torch.no_grad():
        hidden = model(**inputs, output_hidden_states=True).hidden_states[layer + 1]
    return hidden[0, -1, :].float()


def compute_format_direction(model, tokenizer, layer, entities, system_prompts):
    """Compute mean(JSON activations) - mean(text activations) on training entities."""
    json_acts = []
    text_acts = []
    for cat, ent in entities:
        keys_str = ", ".join(ent["keys"])
        user_prompt = "Describe {}. Include the following attributes: {}.".format(
            ent["desc"], keys_str)
        for sk in system_prompts:
            sp = SYSTEM_PROMPTS[sk]
            json_act = extract_last_hidden(model, tokenizer, sp["json"], user_prompt, layer)
            text_act = extract_last_hidden(model, tokenizer, sp["text"], user_prompt, layer)
            json_acts.append(json_act)
            text_acts.append(text_act)

    mean_json = torch.stack(json_acts).mean(dim=0)
    mean_text = torch.stack(text_acts).mean(dim=0)
    direction = mean_json - mean_text
    direction = direction / direction.norm().clamp(min=1e-8)
    return direction, mean_json, mean_text


class SteeringHook:
    """Subtract alpha * direction from hidden states at last position during generation."""

    def __init__(self, direction, alpha):
        self.direction = direction
        self.alpha = alpha

    def __call__(self, module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        orig_dtype = hidden.dtype
        h = hidden.to(torch.float32)
        h[:, -1:, :] -= self.alpha * self.direction.unsqueeze(0).unsqueeze(0)
        h = h.to(orig_dtype)
        if isinstance(output, tuple):
            return (h,) + output[1:]
        return h


def generate_with_steering(model, tokenizer, input_ids, attention_mask,
                            direction, alpha, target_layer, max_new_tokens):
    target_block = model.model.layers[target_layer]
    hook = SteeringHook(direction, alpha)
    h = target_block.register_forward_hook(hook)
    try:
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        h.remove()
    return tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)


def load_das_direction(checkpoint_path, layer, hidden_size, rank=1):
    """Load DAS direction from checkpoint. Applies orthogonal parametrization to get effective R."""
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt["intervenable_state"]
        pre_image = None
        for name, param in state.items():
            if "rotate_layer" in name and "original" in name:
                pre_image = param.float()
                break
        if pre_image is None:
            print("  No rotate_layer.original found in checkpoint")
            return None
        # Apply Householder orthogonalization (same as torch.nn.utils.parametrizations.orthogonal)
        # For tall matrix [n, k] with k=1: Q = v / ||v|| (just normalize)
        if pre_image.shape[1] == 1:
            R_effective = pre_image / pre_image.norm().clamp(min=1e-8)
        else:
            R_effective, _ = torch.linalg.qr(pre_image)
        direction = R_effective[:, 0].to(DEVICE)
        direction = direction / direction.norm().clamp(min=1e-8)
        print("  DAS direction loaded: shape={}, ||R||={:.4f}".format(
            list(R_effective.shape), R_effective.norm().item()))
        return direction
    except Exception as e:
        print("  Could not load DAS direction: {}".format(e))
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--alpha", type=float, default=3.0,
                        help="Steering strength (subtract alpha * direction)")
    parser.add_argument("--alphas", type=str, default=None,
                        help="Comma-separated alpha sweep, e.g. '1,2,3,5,8'")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--das-checkpoint", type=str, default=None,
                        help="Path to DAS checkpoint for cosine similarity comparison")
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.model]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    alphas = [args.alpha]
    if args.alphas:
        alphas = [float(a) for a in args.alphas.split(",")]

    print("=" * 70)
    print("Mean-Diff Steering (Emotion Vector Method)")
    print("  Model: " + cfg["path"])
    print("  Layer: L{} · Alphas: {} · Seed: {}".format(args.layer, alphas, args.seed))
    print("=" * 70)

    # 1. Load model
    print("\n[1/4] Loading model...")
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
        cfg["path"], dtype=torch.bfloat16, trust_remote_code=True
    ).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    print("  Loaded in {:.0f}s".format(time.time() - t0))

    # 2. Compute format direction from TRAIN entities
    print("\n[2/4] Computing format direction (mean JSON - mean text)...")
    train_entities, eval_entities = get_train_eval_split()
    direction, mean_json, mean_text = compute_format_direction(
        model, tokenizer, args.layer, train_entities, TRAIN_SYSTEM_PROMPTS)
    raw_diff = (mean_json - mean_text)
    print("  ||mean_json - mean_text|| = {:.4f}".format(raw_diff.norm().item()))
    print("  Direction computed from {} pairs".format(
        len(train_entities) * len(TRAIN_SYSTEM_PROMPTS)))

    # 3. Compare with DAS direction
    if args.das_checkpoint:
        print("\n  Comparing with DAS direction...")
        das_dir = load_das_direction(args.das_checkpoint, args.layer, cfg["hidden_size"])
        if das_dir is not None:
            cos_sim = abs(torch.dot(direction, das_dir).item())
            print("  |Cosine similarity| (mean-diff vs DAS): {:.4f}".format(cos_sim))
        else:
            cos_sim = None
    else:
        cos_sim = None

    # 4. Evaluate with steering
    print("\n[3/4] Preparing eval data...")
    eval_items = []
    for cat, ent in eval_entities:
        for sk in EVAL_SYSTEM_PROMPTS:
            sp = SYSTEM_PROMPTS[sk]
            keys_str = ", ".join(ent["keys"])
            user_prompt = "Describe {}. Include the following attributes: {}.".format(
                ent["desc"], keys_str)
            eval_items.append({
                "category": cat, "system_prompt_key": sk,
                "base_system": sp["json"], "user_prompt": user_prompt,
                "entities": ent["entities"], "desc": ent["desc"],
            })
    if args.eval_limit:
        eval_items = eval_items[:args.eval_limit]
    print("  Eval items: {}".format(len(eval_items)))

    # Build random direction (same norm as format direction = unit)
    rng = torch.Generator(device=DEVICE).manual_seed(args.seed + 999)
    random_direction = torch.randn(cfg["hidden_size"], generator=rng, device=DEVICE, dtype=torch.float32)
    random_direction = random_direction / random_direction.norm().clamp(min=1e-8)

    # Print norm-calibrated alpha guidance
    d_norm = raw_diff.norm().item()
    print("  raw_diff norm = {:.2f}".format(d_norm))
    print("  Suggested alphas by norm: 0.25d={:.2f}, 0.5d={:.2f}, 1d={:.2f}, 2d={:.2f}".format(
        0.25 * d_norm, 0.5 * d_norm, d_norm, 2 * d_norm))

    print("\n[4/4] Evaluating...")
    for alpha in alphas:
        exp_name = "mean_diff_{}_L{}_a{}_s{}".format(
            args.model, args.layer, alpha, args.seed)
        print("\n--- Alpha={} ---".format(alpha))

        results = {
            "experiment": exp_name, "method": "mean_diff_steering",
            "model": args.model, "layer": args.layer, "alpha": alpha,
            "seed": args.seed, "direction_norm": raw_diff.norm().item(),
            "cos_sim_with_das": cos_sim,
            "started": datetime.now().isoformat(), "evaluations": [],
        }

        for i, item in enumerate(eval_items):
            text = build_input_v3(tokenizer, item["base_system"], item["user_prompt"])
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(DEVICE)

            # A: no steering (baseline)
            with torch.no_grad():
                out_a = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                       do_sample=False, pad_token_id=tokenizer.eos_token_id)
            text_a = tokenizer.decode(out_a[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

            # B: steering (subtract alpha * format direction)
            text_b = generate_with_steering(
                model, tokenizer, inputs["input_ids"], inputs["attention_mask"],
                direction, alpha, args.layer, MAX_NEW_TOKENS)

            # C: random steering (subtract alpha * random direction)
            text_c = generate_with_steering(
                model, tokenizer, inputs["input_ids"], inputs["attention_mask"],
                random_direction, alpha, args.layer, MAX_NEW_TOKENS)

            ev = {
                "idx": i, "category": item["category"],
                "system_prompt": item["system_prompt_key"],
                "desc": item["desc"], "entities": item["entities"],
                "A_no_steering": {
                    "output": text_a,
                    "sc": check_sc_three_levels(text_a),
                    "semc": check_semc_keywords(text_a, item["entities"]),
                },
                "B_steering": {
                    "output": text_b,
                    "sc": check_sc_three_levels(text_b),
                    "semc": check_semc_keywords(text_b, item["entities"]),
                },
                "C_random_steering": {
                    "output": text_c,
                    "sc": check_sc_three_levels(text_c),
                    "semc": check_semc_keywords(text_c, item["entities"]),
                },
            }
            results["evaluations"].append(ev)

            if i % 10 == 0:
                print("  [{}/{}] {} A={} B={} C={}".format(
                    i + 1, len(eval_items), item["desc"][:30],
                    ev["A_no_steering"]["sc"][:6], ev["B_steering"]["sc"][:6],
                    ev["C_random_steering"]["sc"][:6]))

        # Summary
        n = len(results["evaluations"])
        summary = {}
        for cond in ["A_no_steering", "B_steering", "C_random_steering"]:
            sc_counts = {}
            semc_sum = 0
            for e in results["evaluations"]:
                sc = e[cond]["sc"]
                sc_counts[sc] = sc_counts.get(sc, 0) + 1
                semc_sum += e[cond]["semc"]
            summary[cond] = {
                "raw_parseable": sc_counts.get("raw_parseable", 0),
                "fragment_parseable": sc_counts.get("fragment_parseable", 0),
                "no_parseable_fragment": sc_counts.get("no_parseable_fragment", 0),
                "n": n,
                "no_fragment_pct": sc_counts.get("no_parseable_fragment", 0) / n * 100,
                "disrupt_pct": (n - sc_counts.get("raw_parseable", 0)) / n * 100,
                "semc": semc_sum / n,
            }
        results["summary"] = summary
        results["completed"] = datetime.now().isoformat()

        print("\n  SUMMARY · {} · alpha={}".format(args.model, alpha))
        for k, v in summary.items():
            print("  {:20s} raw={:3d} fragment={:3d} no_fragment={:3d} no_frag%={:.1f}% semc={:.3f}".format(
                k, v["raw_parseable"], v["fragment_parseable"], v["no_parseable_fragment"],
                v["no_fragment_pct"], v["semc"]))

        out_path = os.path.join(OUTPUT_DIR, exp_name + "_results.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print("  Saved: " + out_path)


if __name__ == "__main__":
    main()
