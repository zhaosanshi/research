"""
das_experiment_v4_multistep.py — Task B: Multi-step Teacher-Forced KL DAS

核心改动：训练 loss 从 "只对齐 prompt 最后一步 logits" →
"teacher-forced 对齐 source 前 T 步 token 序列的 logits"

原理：
1. 用 model (no intervention) 让 source prompt 生成 T 个 token → y^s = [y_1, ..., y_T]
2. 训练 DAS：把 y^s 逐步 append 到 base prompt，在每个 frontier position 做 DAS 替换
3. Loss = sum_t KL(p_intervened(.|base + y^s_{<t}), p_source(.|source + y^s_{<t}))

为保时间精简：
- T=16（前 16 步 teacher forcing）
- 每步 weight 相等
- 复用 v3 的 system prompts, entities, pairs 构造

评估：直接用 Task A 的 hook-based 持续干预方法（已验证正确）。

Usage:
  python3 src/das_experiment_v4_multistep.py \
    --model mistral-7b --layer 15 --rank 1 --seed 42 --epochs 20 --T 16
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
    make_pairs_v3, DEVICE, OUTPUT_DIR, CHECKPOINT_DIR, MAX_NEW_TOKENS,
)
from sc_classifier import classify_three_tier_json, classify_three_tier_xml
from das_continuous_hook import (
    _unwrap_iv, build_random_rotation, extract_source_activation,
    DASHook, generate_with_hook,
)


def check_sc_three_levels(output, fmt="json"):
    """Three-tier parser diagnostic used by v4 experiments."""
    if fmt == "xml":
        return classify_three_tier_xml(output)
    return classify_three_tier_json(output)


def compute_multistep_loss(model, intervenable, pair, target_layers, source_tokens_y, T):
    """Multi-step teacher-forced KL loss.

    For t=0..T-1:
      base_t    = base_inp + y[:t]
      source_t  = source_inp + y[:t]
      intervened_t = intervenable(base_t, source=source_t, patch at last pos)
      loss_t = KL(intervened_t.logits[-1], source_t.logits[-1])

    Total loss = mean over t.
    """
    total_loss = 0.0
    n_steps = 0

    # Prepare base and source input_ids / attention_mask
    base_ids = pair["base_inp"]["input_ids"].clone()
    base_mask = pair["base_inp"]["attention_mask"].clone()
    source_ids = pair["source_inp"]["input_ids"].clone()
    source_mask = pair["source_inp"]["attention_mask"].clone()

    for t in range(min(T, len(source_tokens_y))):
        # Append y[:t] to both base and source
        if t > 0:
            y_prefix = source_tokens_y[:t].unsqueeze(0)  # [1, t]
            base_ids_t = torch.cat([base_ids, y_prefix], dim=1)
            base_mask_t = torch.cat([base_mask, torch.ones_like(y_prefix, dtype=base_mask.dtype)], dim=1)
            source_ids_t = torch.cat([source_ids, y_prefix], dim=1)
            source_mask_t = torch.cat([source_mask, torch.ones_like(y_prefix, dtype=source_mask.dtype)], dim=1)
        else:
            base_ids_t = base_ids
            base_mask_t = base_mask
            source_ids_t = source_ids
            source_mask_t = source_mask

        base_inp_t = {"input_ids": base_ids_t, "attention_mask": base_mask_t}
        source_inp_t = {"input_ids": source_ids_t, "attention_mask": source_mask_t}

        seq_len_b = base_ids_t.shape[1]
        seq_len_s = source_ids_t.shape[1]
        last_pos_b = seq_len_b - 1
        last_pos_s = seq_len_s - 1

        # Source forward (no grad)
        with torch.no_grad():
            source_logits = model(**source_inp_t).logits

        # Intervened forward
        _, intervened = intervenable(
            base_inp_t, [source_inp_t],
            {"sources->base": ([[[last_pos_s]]] * len(target_layers),
                               [[[last_pos_b]]] * len(target_layers))},
        )

        # KL on last position
        loss_t = torch.nn.functional.kl_div(
            torch.nn.functional.log_softmax(intervened.logits[:, -1:, :].float(), dim=-1),
            torch.nn.functional.softmax(source_logits[:, -1:, :].float(), dim=-1),
            reduction="batchmean",
        )
        total_loss = total_loss + loss_t
        n_steps += 1

    return total_loss / max(n_steps, 1), n_steps


def get_source_teacher_tokens(model, tokenizer, source_inp, T):
    """Generate T tokens from source prompt with greedy decoding. Teacher forcing input."""
    with torch.no_grad():
        inputs = {k: v for k, v in source_inp.items() if k in ("input_ids", "attention_mask")}
        out = model.generate(
            **inputs,
            max_new_tokens=T,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    # Extract just the newly generated tokens
    prompt_len = source_inp["input_ids"].shape[1]
    new_tokens = out[0, prompt_len:]
    return new_tokens  # [T] or shorter if EOS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--T", type=int, default=16,
                        help="Number of teacher-forcing steps")
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--base-format", choices=["json", "xml"], default="json",
                        help="Base system prompt format (default: json)")
    parser.add_argument("--source-format", choices=["json", "xml", "text"], default="text",
                        help="Source system prompt format (default: text)")
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.model]
    assert 1 <= args.rank < cfg["hidden_size"]
    assert 0 <= args.layer < cfg["num_layers"]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.source_format == "text":
        fmt_suffix = "_base-{}".format(args.base_format) if args.base_format != "json" else ""
    else:
        fmt_suffix = "_base-{}_source-{}".format(args.base_format, args.source_format)
    exp_name = "v4_multistep_{}_L{}_r{}_T{}_e{}_s{}{}".format(
        args.model, args.layer, args.rank, args.T, args.epochs, args.seed, fmt_suffix)

    print("=" * 70, flush=True)
    print("Task B: Multi-step Teacher-Forced DAS · " + exp_name, flush=True)
    print("  Model: " + cfg["path"], flush=True)
    print("  Layer: L{} · Rank: {} · T: {} · Epochs: {} · Seed: {}".format(
        args.layer, args.rank, args.T, args.epochs, args.seed), flush=True)
    print("  Base format: {} · Source format: {}".format(
        args.base_format, args.source_format), flush=True)
    print("=" * 70, flush=True)

    # ===== 1. Load model =====
    print("\n[1/6] Loading model...", flush=True)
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
    print("  Loaded in {:.0f}s".format(time.time() - t0), flush=True)

    # ===== 2. Setup DAS =====
    print("\n[2/6] Setting up DAS...", flush=True)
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
    trainable_params = list(intervenable.get_trainable_parameters())
    print("  Trainable params: {}".format(sum(p.numel() for p in trainable_params)), flush=True)

    # ===== 3. Prepare train data =====
    print("\n[3/6] Preparing train/eval data...", flush=True)
    train_entities, eval_entities = get_train_eval_split()
    train_pairs = make_pairs_v3(train_entities, TRAIN_SYSTEM_PROMPTS, tokenizer,
                                shuffle_labels=False, seed=args.seed,
                                base_format=args.base_format,
                                source_format=args.source_format)
    eval_pairs = make_pairs_v3(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
                               shuffle_labels=False, seed=args.seed,
                               base_format=args.base_format,
                               source_format=args.source_format)
    if args.eval_limit:
        eval_pairs = eval_pairs[:args.eval_limit]
    print("  Train pairs: {} · Eval pairs: {}".format(len(train_pairs), len(eval_pairs)), flush=True)

    # ===== 4. Pre-generate source teacher tokens for each training pair =====
    print("\n[4/6] Pre-generating source teacher tokens (T={})...".format(args.T), flush=True)
    t0 = time.time()
    for pair in train_pairs:
        pair["source_tokens_y"] = get_source_teacher_tokens(
            model, tokenizer, pair["source_inp"], args.T
        )
    print("  Done in {:.0f}s".format(time.time() - t0), flush=True)

    # ===== 5. Train DAS with multi-step KL =====
    print("\n[5/6] Training DAS with multi-step KL ({} epochs)...".format(args.epochs), flush=True)
    optimizer = torch.optim.Adam(trainable_params, lr=1e-3)
    train_losses = []

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_steps = 0
        for pair in train_pairs:
            loss, n_steps = compute_multistep_loss(
                model, intervenable, pair, target_layers,
                pair["source_tokens_y"], args.T
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            epoch_steps += n_steps

        avg_loss = epoch_loss / len(train_pairs)
        avg_steps = epoch_steps / len(train_pairs)
        train_losses.append(avg_loss)
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print("  Epoch {:3d}/{}: loss={:.6f} (avg {:.1f} teacher steps)".format(
                epoch, args.epochs, avg_loss, avg_steps), flush=True)

    # Save checkpoint
    ckpt_path = os.path.join(CHECKPOINT_DIR, exp_name + "_final.pt")
    torch.save({
        "epoch": args.epochs,
        "T": args.T,
        "train_losses": train_losses,
        "intervenable_state": {n: p.data.clone() for n, p in intervenable.named_parameters() if p.requires_grad},
    }, ckpt_path)
    print("  Checkpoint saved: " + ckpt_path, flush=True)

    # ===== 6. Evaluate with hook-based continuous intervention =====
    print("\n[6/6] Evaluating (hook-based continuous intervention)...", flush=True)

    # Extract learned R
    R_das = None
    for mod_any in intervenable.interventions.values():
        mod = _unwrap_iv(mod_any)
        R_das = mod.rotate_layer.weight.detach().clone()
    print("  DAS W shape={}, ||W||_F={:.4f}".format(tuple(R_das.shape), R_das.norm().item()), flush=True)

    # Build random rotation
    R_rand = build_random_rotation(cfg["hidden_size"], args.rank, R_das.dtype, R_das.device)

    results = {
        "experiment": exp_name,
        "version": "v4_multistep_teacher_forced",
        "model": args.model, "model_path": cfg["path"],
        "layer": args.layer, "rank": args.rank, "T": args.T, "seed": args.seed,
        "epochs": args.epochs, "base_format": args.base_format,
        "source_format": args.source_format, "train_losses": train_losses,
        "n_train_pairs": len(train_pairs), "n_eval_pairs": len(eval_pairs),
        "started": datetime.now().isoformat(),
        "evaluations": [],
    }

    for i, pair in enumerate(eval_pairs):
        src_act = extract_source_activation(model, pair["source_inp"], args.layer)

        # A: no intervention
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        gen_len_a = out_a.shape[1] - base_raw["input_ids"].shape[1]
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)

        text_s = None
        gen_len_s = None
        if args.source_format in ("json", "xml") and args.source_format != args.base_format:
            with torch.no_grad():
                out_s = model.generate(**pair["source_inp"], max_new_tokens=MAX_NEW_TOKENS,
                                       do_sample=False, pad_token_id=tokenizer.eos_token_id)
            gen_len_s = out_s.shape[1] - pair["source_inp"]["input_ids"].shape[1]
            text_s = tokenizer.decode(out_s[0][pair["source_inp"]["input_ids"].shape[1]:],
                                      skip_special_tokens=True)

        # B_prompt: DAS, prompt-only
        hook_b_p = DASHook(R_das, src_act, mode="prompt_only")
        text_b_prompt = generate_with_hook(model, tokenizer, pair["base_inp"],
                                            hook_b_p, args.layer, MAX_NEW_TOKENS)

        # B_cont: DAS, continuous
        hook_b_c = DASHook(R_das, src_act, mode="continuous")
        text_b_cont = generate_with_hook(model, tokenizer, pair["base_inp"],
                                          hook_b_c, args.layer, MAX_NEW_TOKENS)

        # C_cont: Random, continuous (only cont since prompt_only was ~0 in Task A)
        hook_c_c = DASHook(R_rand, src_act, mode="continuous")
        text_c_cont = generate_with_hook(model, tokenizer, pair["base_inp"],
                                          hook_c_c, args.layer, MAX_NEW_TOKENS)

        sc_fmt = args.base_format
        source_sc_fmt = args.source_format if args.source_format in ("json", "xml") else None

        def pack_eval(output, semc_value, gen_tokens=None, hit_max=None):
            packed = {
                "output": output,
                "sc": check_sc_three_levels(output, fmt=sc_fmt),
                "semc": semc_value,
            }
            if source_sc_fmt and source_sc_fmt != sc_fmt:
                packed["source_format_sc"] = check_sc_three_levels(output, fmt=source_sc_fmt)
            if gen_tokens is not None:
                packed["gen_tokens"] = int(gen_tokens)
            if hit_max is not None:
                packed["hit_max"] = bool(hit_max)
            return packed

        ev = {
            "idx": i, "category": pair["category"],
            "system_prompt": pair["system_prompt_key"],
            "desc": pair["desc"], "entities": pair["entities"],
            "base_format": args.base_format,
            "source_format": args.source_format,
            "A_no_intervention": pack_eval(
                text_a, check_semc_keywords(text_a, pair["entities"]),
                gen_tokens=gen_len_a, hit_max=int(gen_len_a) >= MAX_NEW_TOKENS),
            "B_das_prompt": pack_eval(
                text_b_prompt, check_semc_keywords(text_b_prompt, pair["entities"])),
            "B_das_continuous": pack_eval(
                text_b_cont, check_semc_keywords(text_b_cont, pair["entities"])),
            "C_random_continuous": pack_eval(
                text_c_cont, check_semc_keywords(text_c_cont, pair["entities"])),
        }
        if text_s is not None:
            ev["S_source_no_intervention"] = pack_eval(
                text_s, check_semc_keywords(text_s, pair["entities"]),
                gen_tokens=gen_len_s, hit_max=int(gen_len_s) >= MAX_NEW_TOKENS)

        if i % 10 == 0:
            print("  [{}/{}] {} A={} B_p={} B_c={} C_c={}".format(
                i + 1, len(eval_pairs), pair["desc"][:22],
                ev["A_no_intervention"]["sc"][:6],
                ev["B_das_prompt"]["sc"][:6],
                ev["B_das_continuous"]["sc"][:6],
                ev["C_random_continuous"]["sc"][:6]), flush=True)

        results["evaluations"].append(ev)

        if (i + 1) % 20 == 0:
            partial_path = os.path.join(OUTPUT_DIR, exp_name + "_partial.json")
            with open(partial_path, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    results["completed"] = datetime.now().isoformat()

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
        "A_no_intervention", "B_das_prompt", "B_das_continuous", "C_random_continuous"
    ]}
    results["summary"] = summaries

    print("\n" + "=" * 70, flush=True)
    print("SUMMARY · " + exp_name, flush=True)
    print("=" * 70, flush=True)
    for k, s in summaries.items():
        print("  {:<24} raw={:3d}  fragment={:3d}  no_fragment={:3d}  no_frag%={:5.1f}%  disrupt%={:5.1f}%".format(
            k, s["raw_parseable"], s["fragment_parseable"], s["no_parseable_fragment"],
            s["no_fragment_pct"], s["disrupt_pct"]), flush=True)

    out_path = os.path.join(OUTPUT_DIR, exp_name + "_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n  Saved: " + out_path, flush=True)


if __name__ == "__main__":
    main()
