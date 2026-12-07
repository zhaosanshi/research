"""
das_continuous_hook.py — Task A 方案 X: 手写 forward hook 实现 DAS 持续干预

绕开 pyvene 的 generate bug（source_representations + intervene_on_prompt=False
行为反常，多数样本仍 raw-parseable 说明没真正持续干预）。

方案 X: 直接用 PyTorch forward hook 在每次 MistralDecoderLayer[15] forward 时
apply DAS rotation。完全透明可控。

数学（rank=1 DAS 的标准形式）：
  h_base 来自模型正常 forward
  z_base = R @ h_base[-1]                 # 把 last position 投到 rank=1 子空间
  z_src  = R @ h_source[-1]               # 预抽 source 的 last position 投影
  delta  = (z_src - z_base) * R.T         # 用 source 的第一维替换 base 的第一维
  h_base[-1] = h_base[-1] + delta.squeeze()

每次 forward hook 都这么做 = 持续干预。

五个条件：
  A: no intervention                (baseline)
  B_prompt:   DAS,    只在 prompt 最后一步 patch（复现原 DAS 行为）
  B_cont:     DAS,    每步持续 patch
  C_prompt:   Random, 只在 prompt 最后一步 patch
  C_cont:     Random, 每步持续 patch

Sanity checks:
  (1) 如果 continuous + 方向为 0 矩阵 → 输出等于 A
  (2) 如果 prompt_only hook 模式 → 输出等于原 pyvene B_prompt
  (3) hook 调用次数 = prompt 步数 + 生成步数

Usage:
  python3 src/das_continuous_hook.py \
    --model mistral-7b --layer 15 --rank 1 --seed 42 \
    --checkpoint <checkpoint-dir>/v3_das_real_mistral-7b_sysprompt_L15_r1_s42_epoch100.pt \
    --eval-limit 5
"""

import argparse
import json
import os
import re
import time
import random
import torch
import numpy as np
from datetime import datetime
from collections import Counter

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from das_experiment_v3 import (
    MODEL_CONFIGS, SYSTEM_PROMPTS, EVAL_SYSTEM_PROMPTS,
    USER_PROMPT_TEMPLATE, ENTITIES, get_train_eval_split,
    build_input_v3, check_semc_keywords,
    make_pairs_v3, DEVICE, OUTPUT_DIR, MAX_NEW_TOKENS,
)
from sc_classifier import classify_three_tier_json, classify_three_tier_xml


def check_sc_three_levels(output, fmt="json"):
    """Three-tier parser diagnostic used by continuous-hook experiments."""
    if fmt == "xml":
        return classify_three_tier_xml(output)
    return classify_three_tier_json(output)


def _unwrap_iv(iv):
    return iv[0] if isinstance(iv, (tuple, list)) else iv


def load_das_rotation(checkpoint_path, layer):
    """从 pyvene checkpoint 加载 rotation matrix R，返回 shape [hidden, rank]。

    Checkpoint 里存的是 parametrizations.weight.original (预图像)，需要还原成
    effective orthonormal weight。最直接的办法：重建 IntervenableModel，
    load_state_dict，然后读 rotate_layer.weight (经过 orthogonal parametrization
    forward 后的真实权重)。
    """
    import pyvene as pv
    from transformers import AutoModelForCausalLM

    # 临时加载一个小 dummy 用来获取权重形状 - 我们复用主 model 不再重建
    raise NotImplementedError("use load_rotation_from_intervenable instead")


def load_rotation_from_intervenable(intervenable, checkpoint_path, layer):
    """加载 checkpoint 到 intervenable，然后读出 effective rotation matrix."""
    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    state = ckpt["intervenable_state"]

    name_to_param = {n: p for n, p in intervenable.named_parameters()}
    loaded = 0
    for n, v in state.items():
        if n in name_to_param:
            with torch.no_grad():
                name_to_param[n].data.copy_(v.to(DEVICE))
            loaded += 1
    print("  Loaded {}/{} checkpoint params".format(loaded, len(state)), flush=True)

    # 读 effective W
    for mod_any in intervenable.interventions.values():
        mod = _unwrap_iv(mod_any)
        W = mod.rotate_layer.weight  # [hidden, rank], already orthonormal after parametrization
        print("  DAS W shape={}, ||W||_F={:.4f}".format(tuple(W.shape), W.norm().item()), flush=True)
        return W.detach().clone()


def build_random_rotation(hidden_size, rank, dtype, device):
    """QR + Haar correction."""
    qr_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    A = torch.randn(hidden_size, rank, device=device, dtype=qr_dtype)
    Q, R = torch.linalg.qr(A, mode="reduced")
    d = torch.diagonal(R, 0)
    Q = Q * torch.sign(d).unsqueeze(0)
    # Verify orthonormality
    I = torch.eye(rank, device=device, dtype=qr_dtype)
    err = (Q.T @ Q - I).abs().max().item()
    assert err < 1e-4, "Random rotation not orthonormal: err={:.2e}".format(err)
    return Q.to(dtype=dtype)


def extract_source_activation(model, source_inp, layer_idx):
    """Pre-extract source activation at layer_idx last position (block_output).

    DAS was trained on last-token block_output; extract that exact tensor.
    """
    cached = {}

    def hook(module, input, output):
        # MistralDecoderLayer output: tuple (hidden_states, ...) or just hidden_states
        out_tensor = output[0] if isinstance(output, tuple) else output
        # Take last position: [batch, 1, hidden]
        cached["act"] = out_tensor[:, -1:, :].clone().detach()

    target_block = model.model.layers[layer_idx]
    h = target_block.register_forward_hook(hook)
    try:
        with torch.no_grad():
            inputs = {k: v for k, v in source_inp.items() if k in ("input_ids", "attention_mask")}
            _ = model(**inputs)
    finally:
        h.remove()
    return cached["act"]


class DASHook:
    """Forward hook that applies DAS rotation to last-position of block output.

    Args:
        R: rotation matrix [hidden, rank]
        source_act: source activation at target layer, [1, 1, hidden]
        mode: 'prompt_only' or 'continuous'
              - prompt_only: only apply when output seq_len > 1 (prompt forward)
              - continuous: apply on every forward call
    """

    def __init__(self, R, source_act, mode="continuous"):
        self.R = R  # [hidden, rank]
        self.source_act = source_act  # [1, 1, hidden]
        self.mode = mode
        self.call_count = 0
        self.applied_count = 0

        # Pre-compute R @ source_act (constant across all forward calls)
        # source_act: [1, 1, hidden] @ R: [hidden, rank] -> [1, 1, rank]
        with torch.no_grad():
            self.z_src = source_act.to(R.device).to(R.dtype) @ R  # [1, 1, rank]

    def __call__(self, module, input, output):
        self.call_count += 1

        # Get hidden_states from layer output
        if isinstance(output, tuple):
            h = output[0]
            rest = output[1:]
        else:
            h = output
            rest = None

        seq_len = h.shape[1]

        # Decide whether to apply based on mode
        should_apply = False
        if self.mode == "prompt_only":
            # Only apply during prompt forward (seq_len > 1 in uncached mode)
            # With KV cache: first forward seq_len == full prompt length
            # Subsequent forwards seq_len == 1 (single new token)
            # prompt_only: apply ONLY when seq_len > 1
            should_apply = seq_len > 1
        elif self.mode == "continuous":
            should_apply = True

        if should_apply:
            # Cast h to R's dtype for computation consistency
            h_dtype = h.dtype
            h_last = h[:, -1:, :].to(self.R.dtype)  # [batch, 1, hidden]
            # z_base = R @ h_last: [batch, 1, rank]
            z_base = h_last @ self.R
            # DAS swap: in rank-r subspace, replace base's component with source's
            # delta_z = z_src - z_base: [batch, 1, rank] (broadcasting batch)
            # Apply back: delta_h = delta_z @ R.T: [batch, 1, hidden]
            z_src_broadcast = self.z_src.expand(h_last.shape[0], -1, -1)
            delta_h = (z_src_broadcast - z_base) @ self.R.T
            # Patch last position
            new_h_last = (h_last + delta_h).to(h_dtype)
            h_new = h.clone()
            h_new[:, -1:, :] = new_h_last
            self.applied_count += 1

            if rest is not None:
                return (h_new,) + rest
            else:
                return h_new

        # No-op: return original
        return output


def generate_with_hook(model, tokenizer, base_inp, hook_obj, target_layer, max_new_tokens):
    """Register hook, generate, remove hook. Returns generated text."""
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--sanity-check", action="store_true",
                        help="Run sanity checks: zero rotation → baseline, etc.")
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.model]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    exp_name = "taskA_hookX_{}_L{}_r{}_s{}".format(
        args.model, args.layer, args.rank, args.seed)

    print("=" * 70, flush=True)
    print("Task A Method X: Hook-based DAS Continuous Intervention · " + exp_name, flush=True)
    print("  Model: " + cfg["path"], flush=True)
    print("  Layer: L{} · Rank: {} · Seed: {}".format(args.layer, args.rank, args.seed), flush=True)
    print("=" * 70, flush=True)

    # ===== 1. Load model =====
    print("\n[1/5] Loading model...", flush=True)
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

    # ===== 2. Load DAS rotation from checkpoint =====
    print("\n[2/5] Loading DAS rotation from checkpoint...", flush=True)
    import pyvene as pv
    from pyvene_qwen3_patch import register_qwen3_with_pyvene
    register_qwen3_with_pyvene()
    # Rebuild intervenable just to load rotation via pyvene's parametrization handling
    config = pv.IntervenableConfig(representations=[
        pv.RepresentationConfig(
            layer=args.layer, component="block_output",
            low_rank_dimension=args.rank,
            intervention_type=pv.LowRankRotatedSpaceIntervention,
        )
    ])
    intervenable = pv.IntervenableModel(config, model)
    intervenable.set_device(DEVICE)
    R_das = load_rotation_from_intervenable(intervenable, args.checkpoint, args.layer)
    # R_das shape: [hidden, rank]

    # ===== 3. Build random rotation =====
    print("\n[3/5] Building random rotation control...", flush=True)
    R_rand = build_random_rotation(cfg["hidden_size"], args.rank,
                                    R_das.dtype, R_das.device)
    print("  Random rotation shape={}, ||R||_F={:.4f}".format(
        tuple(R_rand.shape), R_rand.norm().item()), flush=True)

    # ===== 4. Prepare eval data =====
    print("\n[4/5] Preparing eval data...", flush=True)
    _, eval_entities = get_train_eval_split()
    eval_pairs = make_pairs_v3(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
                               shuffle_labels=False, seed=args.seed)
    if args.eval_limit:
        eval_pairs = eval_pairs[:args.eval_limit]
    print("  Eval pairs: {}".format(len(eval_pairs)), flush=True)

    # ===== 4.5 Sanity checks =====
    if args.sanity_check:
        print("\n[4.5/5] Running sanity checks...", flush=True)
        test_pair = eval_pairs[0]

        # Sanity 1: zero rotation + continuous → output should match baseline A
        R_zero = torch.zeros_like(R_das)
        src_act = extract_source_activation(model, test_pair["source_inp"], args.layer)
        hook_zero = DASHook(R_zero, src_act, mode="continuous")
        text_zero = generate_with_hook(model, tokenizer, test_pair["base_inp"],
                                        hook_zero, args.layer, 50)

        # Baseline A
        base_text = build_input_v3(tokenizer, test_pair["base_system"], test_pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=50,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)

        print("  Sanity 1 (zero rotation == baseline):")
        print("    Hook calls={}, applied={}".format(hook_zero.call_count, hook_zero.applied_count))
        print("    Baseline:  " + text_a[:100].replace("\n", " "))
        print("    Null rotation:  " + text_zero[:100].replace("\n", " "))
        match = text_a[:50] == text_zero[:50]
        print("    MATCH (first 50 chars)?  " + ("YES" if match else "NO"))

        # Sanity 2: hook apply count == prompt_len + max_new_tokens
        # (with KV cache: prompt forward is 1 call with seq_len>1, then max_new_tokens calls)
        expected_min_calls = 51  # 1 prompt + 50 generations
        print("  Sanity 2 (hook called for each forward):")
        print("    Expected ~{} calls, got {}".format(expected_min_calls, hook_zero.call_count))

    # ===== 5. Main evaluation: 5 conditions =====
    print("\n[5/5] Evaluating 5 conditions x {} pairs...".format(len(eval_pairs)), flush=True)

    results = {
        "experiment": exp_name,
        "version": "taskA_method_X_hook",
        "model": args.model, "model_path": cfg["path"],
        "layer": args.layer, "rank": args.rank, "seed": args.seed,
        "checkpoint": args.checkpoint,
        "started": datetime.now().isoformat(),
        "evaluations": [],
    }

    for i, pair in enumerate(eval_pairs):
        # Extract source activation once per pair
        src_act = extract_source_activation(model, pair["source_inp"], args.layer)

        # A: no intervention
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)

        # B_prompt: DAS, prompt-only
        hook_b_p = DASHook(R_das, src_act, mode="prompt_only")
        text_b_prompt = generate_with_hook(model, tokenizer, pair["base_inp"],
                                            hook_b_p, args.layer, MAX_NEW_TOKENS)

        # B_cont: DAS, continuous
        hook_b_c = DASHook(R_das, src_act, mode="continuous")
        text_b_cont = generate_with_hook(model, tokenizer, pair["base_inp"],
                                          hook_b_c, args.layer, MAX_NEW_TOKENS)

        # C_prompt: Random, prompt-only
        hook_c_p = DASHook(R_rand, src_act, mode="prompt_only")
        text_c_prompt = generate_with_hook(model, tokenizer, pair["base_inp"],
                                            hook_c_p, args.layer, MAX_NEW_TOKENS)

        # C_cont: Random, continuous
        hook_c_c = DASHook(R_rand, src_act, mode="continuous")
        text_c_cont = generate_with_hook(model, tokenizer, pair["base_inp"],
                                          hook_c_c, args.layer, MAX_NEW_TOKENS)

        ev = {
            "idx": i, "category": pair["category"],
            "system_prompt": pair["system_prompt_key"],
            "desc": pair["desc"], "entities": pair["entities"],
            "user_prompt": pair["user_prompt"],
            "A_no_intervention": {
                "output": text_a,
                "sc": check_sc_three_levels(text_a),
                "semc": check_semc_keywords(text_a, pair["entities"])},
            "B_das_prompt": {
                "output": text_b_prompt,
                "sc": check_sc_three_levels(text_b_prompt),
                "semc": check_semc_keywords(text_b_prompt, pair["entities"]),
                "hook_calls": hook_b_p.call_count,
                "hook_applied": hook_b_p.applied_count},
            "B_das_continuous": {
                "output": text_b_cont,
                "sc": check_sc_three_levels(text_b_cont),
                "semc": check_semc_keywords(text_b_cont, pair["entities"]),
                "hook_calls": hook_b_c.call_count,
                "hook_applied": hook_b_c.applied_count},
            "C_random_prompt": {
                "output": text_c_prompt,
                "sc": check_sc_three_levels(text_c_prompt),
                "semc": check_semc_keywords(text_c_prompt, pair["entities"])},
            "C_random_continuous": {
                "output": text_c_cont,
                "sc": check_sc_three_levels(text_c_cont),
                "semc": check_semc_keywords(text_c_cont, pair["entities"])},
        }

        if i % 5 == 0:
            print("  [{}/{}] {} A={} B_p={}(app={}) B_c={}(app={}) C_p={} C_c={}".format(
                i + 1, len(eval_pairs), pair["desc"][:24],
                ev["A_no_intervention"]["sc"][:6],
                ev["B_das_prompt"]["sc"][:6], hook_b_p.applied_count,
                ev["B_das_continuous"]["sc"][:6], hook_b_c.applied_count,
                ev["C_random_prompt"]["sc"][:6],
                ev["C_random_continuous"]["sc"][:6]), flush=True)

        results["evaluations"].append(ev)

        if (i + 1) % 20 == 0:
            partial_path = os.path.join(OUTPUT_DIR, exp_name + "_partial.json")
            with open(partial_path, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    results["completed"] = datetime.now().isoformat()

    # Summary
    def summarize(key):
        sc = Counter(e[key]["sc"] for e in results["evaluations"])
        n = len(results["evaluations"])
        return {
            "raw_parseable": sc.get("raw_parseable", 0),
            "fragment_parseable": sc.get("fragment_parseable", 0),
            "no_parseable_fragment": sc.get("no_parseable_fragment", 0),
            "n": n,
            "no_fragment_pct": sc.get("no_parseable_fragment", 0) / n * 100 if n else 0,
            "disrupt_pct": (n - sc.get("raw_parseable", 0)) / n * 100 if n else 0,
        }

    summaries = {k: summarize(k) for k in [
        "A_no_intervention", "B_das_prompt", "B_das_continuous",
        "C_random_prompt", "C_random_continuous"
    ]}
    results["summary"] = summaries

    print("\n" + "=" * 70, flush=True)
    print("SUMMARY · " + exp_name, flush=True)
    print("=" * 70, flush=True)
    for k, s in summaries.items():
        print("  {:<24} raw={:3d}  fragment={:3d}  no_fragment={:3d}  no_frag%={:5.1f}%  disrupt%={:5.1f}%".format(
            k, s["raw_parseable"], s["fragment_parseable"], s["no_parseable_fragment"],
            s["no_fragment_pct"], s["disrupt_pct"]), flush=True)

    delta_no_fragment = summaries["B_das_continuous"]["no_parseable_fragment"] - summaries["B_das_prompt"]["no_parseable_fragment"]
    print("\n  DAS no-fragment Δ (continuous - prompt_only): {:+d}".format(delta_no_fragment), flush=True)
    print("  DAS no-fragment%: {:.1f}% -> {:.1f}%".format(
        summaries["B_das_prompt"]["no_fragment_pct"],
        summaries["B_das_continuous"]["no_fragment_pct"]), flush=True)
    print("  Selectivity (B_cont vs C_cont no-fragment%): {:.1f}% vs {:.1f}%".format(
        summaries["B_das_continuous"]["no_fragment_pct"],
        summaries["C_random_continuous"]["no_fragment_pct"]), flush=True)

    out_path = os.path.join(OUTPUT_DIR, exp_name + "_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n  Saved: " + out_path, flush=True)


if __name__ == "__main__":
    main()
