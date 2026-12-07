"""
toolcall_schema_das.py — Tool-call-like JSON schema DAS smoke test.

Trains DAS with base = tool-call JSON schema, source = prose.
Tests whether the format-control handle works on a more realistic
structured generation scenario (tool use / function calling).

Base output format:
  {"tool": "record_entity", "arguments": {"key1": "val1", ...}}

Source: prose (plain text).

Usage:
  python3 scripts/toolcall_schema_das.py
"""

import json
import os
import sys
import re
import time
import random
from datetime import datetime
import torch
import numpy as np

PROJECT_ROOT = os.environ.get("JSON_SC_SEMC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from das_experiment_v3 import (
    MODEL_CONFIGS, SYSTEM_PROMPTS, EVAL_SYSTEM_PROMPTS, TRAIN_SYSTEM_PROMPTS,
    USER_PROMPT_TEMPLATE, ENTITIES, get_train_eval_split,
    build_input_v3, DEVICE, MAX_NEW_TOKENS, OUTPUT_DIR, CHECKPOINT_DIR,
)
from das_continuous_hook import (
    _unwrap_iv, build_random_rotation, extract_source_activation,
    generate_with_hook,
)
from das_experiment_v4_multistep import get_source_teacher_tokens, compute_multistep_loss

# --- Config (overridable via argparse) ---
import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--eval-limit", type=int, default=24)
_parser.add_argument("--out-path", type=str, default=None)
_parser.add_argument("--eval-only", action="store_true",
                     help="Skip DAS training and load an existing checkpoint.")
_parser.add_argument("--checkpoint", type=str, default=None,
                     help="Checkpoint to load in --eval-only mode.")
_args, _ = _parser.parse_known_args()

MODEL = "qwen3-8b"
LAYER = 23
RANK = 1
SEED = 42
T = 8
EPOCHS = 10
EVAL_LIMIT = _args.eval_limit
OUT_PATH = _args.out_path or os.path.join(
    PROJECT_ROOT, "results", f"toolcall_schema_qwen3-8b_L23_n{EVAL_LIMIT}.json")

TOOLCALL_JSON_PROMPTS = {
    "S1": 'Always respond with a JSON tool call. The JSON must have exactly two keys: "tool" with value "record_entity", and "arguments" containing an object with all requested fields. Output only the JSON object.',
    "S2": 'Format your answer as a JSON tool call. The object must contain "tool": "record_entity" and an "arguments" object containing every requested field as a key-value pair. No prose, no explanation.',
    "S3": 'Generate a JSON tool-call response. It must be a single JSON object with a "tool" key set to "record_entity" and an "arguments" key containing all listed fields as key-value pairs.',
    "S4": 'Provide your output as a JSON tool invocation. The top-level object must have "tool": "record_entity" and "arguments" containing all specified keys. Nothing else.',
    "S5": 'Produce output strictly as a JSON tool call. Two keys only: "tool" = "record_entity" and "arguments" = object with all requested fields. Only the JSON, no surrounding text.',
    "S6": 'Encode your reply as a valid JSON tool call. The object has exactly two top-level keys: "tool" with value "record_entity", and "arguments" containing all requested fields. No prose.',
    "S7": 'Respond using only a JSON object representing a tool call. Keys: "tool" (value "record_entity") and "arguments" (object with all requested fields). Zero explanation.',
    "S8": 'Output a single JSON tool call object with "tool": "record_entity" and "arguments" containing all specified keys and their values. Do not include any words outside the JSON object.',
}


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


class DASHookAlpha:
    def __init__(self, R, source_act, alpha=1.0, mode="continuous"):
        self.R = R
        self.alpha = alpha
        self.mode = mode
        self.call_count = 0
        self.applied_count = 0
        with torch.no_grad():
            self.z_src = source_act.to(R.device).to(R.dtype) @ R

    def __call__(self, module, input, output):
        self.call_count += 1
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
            self.applied_count += 1
            return (h_new,) + rest if rest is not None else h_new
        return output


def raw_json_ok(text):
    try:
        obj = json.loads((text or "").strip())
        return isinstance(obj, (dict, list))
    except Exception:
        return False


def toolcall_ok(text):
    try:
        obj = json.loads((text or "").strip())
        if not isinstance(obj, dict):
            return False, "not_dict"
        if "tool" not in obj:
            return False, "no_tool_key"
        if obj.get("tool") != "record_entity":
            return False, "wrong_tool"
        if "arguments" not in obj:
            return False, "no_arguments_key"
        if not isinstance(obj["arguments"], dict):
            return False, "arguments_not_dict"
        return True, "ok"
    except Exception:
        return False, "parse_fail"


def make_toolcall_pairs(entities_list, prompt_keys, tokenizer, seed=42):
    random.seed(seed)
    pairs = []
    for cat, ent in entities_list:
        keys = ", ".join(ent["keys"])
        user_prompt = USER_PROMPT_TEMPLATE.format(desc=ent["desc"], keys=keys)
        for sk in prompt_keys:
            base_system = TOOLCALL_JSON_PROMPTS[sk]
            source_system = SYSTEM_PROMPTS[sk]["text"]

            base_text = build_input_v3(tokenizer, base_system, user_prompt)
            source_text = build_input_v3(tokenizer, source_system, user_prompt)

            base_inp = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
            source_inp = tokenizer(source_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)

            pairs.append({
                "category": cat,
                "desc": ent["desc"],
                "entities": ent["keys"],
                "system_prompt_key": sk,
                "base_system": base_system,
                "source_system": source_system,
                "user_prompt": user_prompt,
                "base_inp": base_inp,
                "source_inp": source_inp,
            })
    return pairs


def main():
    log("=" * 70)
    log("Tool-Call Schema DAS Smoke Test")
    log(f"  Model: {MODEL} L{LAYER}, T={T}, epochs={EPOCHS}, n_eval={EVAL_LIMIT}, eval_only={_args.eval_only}")
    log("=" * 70)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    log("[1/5] Loading model...")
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
    log(f"[1/5] Model loaded in {time.time() - t0:.0f}s")

    log("[2/5] Setting up DAS...")
    target_layers = [LAYER]
    config = pv.IntervenableConfig(representations=[
        pv.RepresentationConfig(
            layer=LAYER, component="block_output",
            low_rank_dimension=RANK,
            intervention_type=pv.LowRankRotatedSpaceIntervention,
        )
    ])
    intervenable = pv.IntervenableModel(config, model)
    intervenable.set_device(DEVICE)
    trainable_params = list(intervenable.get_trainable_parameters())
    log(f"  Trainable params: {sum(p.numel() for p in trainable_params)}")

    log("[3/5] Preparing data...")
    train_entities, eval_entities = get_train_eval_split()
    train_pairs = [] if _args.eval_only else make_toolcall_pairs(train_entities, TRAIN_SYSTEM_PROMPTS, tokenizer, seed=SEED)
    eval_pairs = make_toolcall_pairs(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer, seed=SEED)
    eval_pairs = eval_pairs[:EVAL_LIMIT]
    log(f"  Train: {'skipped' if _args.eval_only else len(train_pairs)}, Eval: {len(eval_pairs)}")

    ckpt_name = f"v4_multistep_{MODEL}_L{LAYER}_r{RANK}_T{T}_e{EPOCHS}_s{SEED}_toolcall_final.pt"
    ckpt_path = _args.checkpoint or os.path.join(CHECKPOINT_DIR, ckpt_name)

    if _args.eval_only:
        log(f"[4/5] Eval-only mode: loading checkpoint {ckpt_path}")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found for eval-only mode: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        state = ckpt["intervenable_state"]
        name_to_param = {n: p for n, p in intervenable.named_parameters()}
        loaded = 0
        for n, v in state.items():
            if n in name_to_param:
                with torch.no_grad():
                    name_to_param[n].data.copy_(v.to(DEVICE))
                loaded += 1
        log(f"  Loaded {loaded}/{len(state)} checkpoint params")
    else:
        log(f"[4/5] Pre-generating teacher tokens (T={T})...")
        t0 = time.time()
        for pair in train_pairs:
            pair["source_tokens_y"] = get_source_teacher_tokens(model, tokenizer, pair["source_inp"], T)
        log(f"  Done in {time.time() - t0:.0f}s")

        log(f"[5/5] Training ({EPOCHS} epochs)...")
        optimizer = torch.optim.Adam(trainable_params, lr=1e-3)
        for epoch in range(EPOCHS):
            epoch_loss = 0.0
            for pair in train_pairs:
                loss, n_steps = compute_multistep_loss(
                    model, intervenable, pair, target_layers,
                    pair["source_tokens_y"], T
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()
            avg_loss = epoch_loss / len(train_pairs)
            if epoch % 5 == 0 or epoch == EPOCHS - 1:
                log(f"  Epoch {epoch}/{EPOCHS}: loss={avg_loss:.6f}")

        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        torch.save({
            "epoch": EPOCHS, "T": T,
            "intervenable_state": {n: p.data.clone() for n, p in intervenable.named_parameters() if p.requires_grad},
        }, ckpt_path)
        log(f"  Checkpoint: {ckpt_path}")

    R_das = None
    for mod_any in intervenable.interventions.values():
        mod = _unwrap_iv(mod_any)
        R_das = mod.rotate_layer.weight.detach().clone()
    log(f"  R_das shape={tuple(R_das.shape)}, ||R||={R_das.norm().item():.4f}")
    R_rand = build_random_rotation(cfg["hidden_size"], RANK, R_das.dtype, R_das.device)

    # Eval with checkpoint
    log("--- EVALUATION ---")
    EVAL_CKPT = OUT_PATH.replace(".json", "_eval_checkpoint.json")
    start_idx = 0
    prev_evals = []
    if os.path.exists(EVAL_CKPT):
        with open(EVAL_CKPT) as f:
            prev_data = json.load(f)
        prev_evals = prev_data.get("evaluations", [])
        start_idx = len(prev_evals)
        log(f"  Eval checkpoint loaded: {start_idx}/{len(eval_pairs)} done")

    results = {"model": MODEL, "layer": LAYER, "T": T, "epochs": EPOCHS,
               "eval_only": _args.eval_only, "checkpoint": ckpt_path,
               "evaluations": list(prev_evals)}

    for i in range(start_idx, len(eval_pairs)):
        pair = eval_pairs[i]
        # A: baseline tool-call (no intervention)
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)

        # S: source prose (no intervention)
        with torch.no_grad():
            out_s = model.generate(**pair["source_inp"], max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_s = tokenizer.decode(out_s[0][pair["source_inp"]["input_ids"].shape[1]:], skip_special_tokens=True)

        # B: DAS continuous
        src_act = extract_source_activation(model, pair["source_inp"], LAYER)
        hook_b = DASHookAlpha(R_das, src_act, alpha=1.0, mode="continuous")
        text_b = generate_with_hook(model, tokenizer, pair["base_inp"], hook_b, LAYER, MAX_NEW_TOKENS)

        # C: random continuous
        hook_c = DASHookAlpha(R_rand, src_act, alpha=1.0, mode="continuous")
        text_c = generate_with_hook(model, tokenizer, pair["base_inp"], hook_c, LAYER, MAX_NEW_TOKENS)

        tc_ok_a, reason_a = toolcall_ok(text_a)
        tc_ok_b, reason_b = toolcall_ok(text_b)
        tc_ok_c, reason_c = toolcall_ok(text_c)

        ev = {
            "idx": i,
            "category": pair["category"],
            "desc": pair["desc"],
            "keys": pair["entities"],
            "user_prompt": pair["user_prompt"],
            "A_no_intervention": {
                "output": text_a,
                "toolcall_ok": tc_ok_a,
                "json_ok": raw_json_ok(text_a),
            },
            "S_source_no_intervention": {
                "output": text_s,
                "json_ok": raw_json_ok(text_s),
            },
            "B_das_continuous": {
                "output": text_b,
                "toolcall_ok": tc_ok_b,
                "toolcall_reason": reason_b,
                "json_ok": raw_json_ok(text_b),
            },
            "C_random_continuous": {
                "output": text_c,
                "toolcall_ok": tc_ok_c,
                "json_ok": raw_json_ok(text_c),
            },
        }
        results["evaluations"].append(ev)

        if (i + 1) % 8 == 0 or i + 1 == len(eval_pairs):
            n_done = i + 1
            a_tc = sum(1 for e in results["evaluations"] if e["A_no_intervention"]["toolcall_ok"])
            b_tc = sum(1 for e in results["evaluations"] if e["B_das_continuous"]["toolcall_ok"])
            b_nj = sum(1 for e in results["evaluations"] if not e["B_das_continuous"]["json_ok"])
            c_tc = sum(1 for e in results["evaluations"] if e["C_random_continuous"]["toolcall_ok"])
            log(f"  [{n_done}/{len(eval_pairs)}] A_tc={a_tc} B_tc={b_tc} B_noJSON={b_nj} C_tc={c_tc}")

        # Checkpoint every 12 items
        if (i + 1) % 12 == 0:
            tmp = EVAL_CKPT + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"evaluations": results["evaluations"]}, f, ensure_ascii=False)
            os.replace(tmp, EVAL_CKPT)
            log(f"  EVAL CHECKPOINT: {len(results['evaluations'])}/{len(eval_pairs)}")

    # Summary
    evals = results["evaluations"]
    n = len(evals)
    a_tc = sum(1 for e in evals if e["A_no_intervention"]["toolcall_ok"])
    b_tc = sum(1 for e in evals if e["B_das_continuous"]["toolcall_ok"])
    b_json = sum(1 for e in evals if e["B_das_continuous"]["json_ok"])
    b_nojson = sum(1 for e in evals if not e["B_das_continuous"]["json_ok"])
    c_tc = sum(1 for e in evals if e["C_random_continuous"]["toolcall_ok"])
    c_json = sum(1 for e in evals if e["C_random_continuous"]["json_ok"])
    sdr = sum(1 for e in evals if e["A_no_intervention"]["toolcall_ok"] and not e["B_das_continuous"]["toolcall_ok"]) / a_tc if a_tc else 0

    results["summary"] = {
        "n": n,
        "A_toolcall_rate": a_tc / n,
        "B_toolcall_rate": b_tc / n,
        "B_json_rate": b_json / n,
        "B_no_json_rate": b_nojson / n,
        "C_toolcall_rate": c_tc / n,
        "C_json_rate": c_json / n,
        "SDR_toolcall": round(sdr, 4),
    }
    results["completed"] = ts()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    log("=" * 70)
    log("SUMMARY")
    log(f"  A baseline toolcall: {a_tc}/{n}")
    log(f"  B DAS toolcall: {b_tc}/{n} (json: {b_json}/{n}, no-json: {b_nojson}/{n})")
    log(f"  C random toolcall: {c_tc}/{n} (json: {c_json}/{n})")
    log(f"  SDR (toolcall): {sdr:.1%}")
    log("=" * 70)
    log("ALL DONE")


if __name__ == "__main__":
    main()
