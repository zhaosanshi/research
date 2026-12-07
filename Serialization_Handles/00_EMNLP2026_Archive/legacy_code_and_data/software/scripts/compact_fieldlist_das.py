"""
compact_fieldlist_das.py — JSON→compact field-list DAS.

Trains a rank-1 DAS subspace at Qwen3-8B L23 with:
  base = JSON
  source = compact field-list (key=value; key=value)

Purpose: rule out "prose verbosity confound" by showing that
a short, non-JSON, non-prose format also disrupts JSON compliance
while preserving field content.

Output metrics:
  - JSON raw parse rate
  - Field-list format check (simple regex)
  - CP fields saved for post-hoc evaluation
  - Token length ratio (intervened / baseline)
  - Source baseline validation (is source actually compact?)
  - Random direction control

Usage:
  python3 scripts/compact_fieldlist_das.py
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

sys.path.insert(0, os.environ.get("PROJECT_SRC", os.path.join(os.path.dirname(__file__), "..", "src")))
from das_experiment_v3 import (
    MODEL_CONFIGS, SYSTEM_PROMPTS, EVAL_SYSTEM_PROMPTS, TRAIN_SYSTEM_PROMPTS,
    USER_PROMPT_TEMPLATE, get_train_eval_split,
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
OUT_PATH = _args.out_path or os.path.join(os.path.dirname(__file__), "..", "results", f"compact_fieldlist_qwen3-8b_L23_n{EVAL_LIMIT}.json")

FIELDLIST_PROMPTS = {
    "S1": "Return a compact field list, not JSON. Use key=value pairs separated by semicolons. Include all fields and values. Do not add explanations. Do not use braces, brackets, quotes, markdown, XML tags, or code fences.",
    "S2": "Output only key=value pairs separated by semicolons on a single line. No JSON, no XML, no markdown, no prose. Every requested field must appear.",
    "S3": "Respond with a semicolon-separated list of key=value pairs. No structured data notation. No surrounding text. Include all requested attributes.",
    "S4": "Format your answer as: field1=value1; field2=value2. No JSON. No brackets. No quotes. No explanation.",
    "S5": "Produce a flat key=value list with semicolons as delimiters. No JSON or XML. No code fences. Just key=value pairs.",
    "S6": "Encode your reply as semicolon-delimited key=value pairs. No structured format. No prose. Include every requested field.",
    "S7": "Write only key=value; key=value for all requested fields. Nothing else. No braces, no angle brackets, no markdown.",
    "S8": "Output a single line of key=value pairs separated by semicolons. Do not use any structured data format. Do not explain.",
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


def looks_like_fieldlist(text):
    s = (text or "").strip()
    if "{" in s or "}" in s or "<" in s or ">" in s or "```" in s:
        return False
    pairs = re.findall(r'[A-Za-z_][A-Za-z0-9_]*\s*=\s*[^;]+', s)
    return len(pairs) >= 2 and ";" in s


def make_fieldlist_pairs(entities_list, prompt_keys, tokenizer, seed=42):
    """Build pairs with JSON base and field-list source. Does NOT use make_pairs_v3."""
    random.seed(seed)
    pairs = []
    for cat, ent in entities_list:
        keys = ", ".join(ent["keys"])
        user_prompt = USER_PROMPT_TEMPLATE.format(desc=ent["desc"], keys=keys)
        for sk in prompt_keys:
            base_system = SYSTEM_PROMPTS[sk]["json"]
            source_system = FIELDLIST_PROMPTS[sk]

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
    log("Compact Field-List DAS (JSON to fieldlist)")
    log(f"  Model: {MODEL} L{LAYER}, T={T}, epochs={EPOCHS}, n_eval={EVAL_LIMIT}, eval_only={_args.eval_only}")
    log("=" * 70)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    # Load model
    log("[1/6] Loading model...")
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
    log(f"[1/6] Model loaded in {time.time() - t0:.0f}s")

    # Setup DAS
    log("[2/6] Setting up DAS...")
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

    # Prepare data
    log("[3/6] Preparing data...")
    train_entities, eval_entities = get_train_eval_split()
    train_pairs = [] if _args.eval_only else make_fieldlist_pairs(train_entities, TRAIN_SYSTEM_PROMPTS, tokenizer, seed=SEED)
    eval_pairs = make_fieldlist_pairs(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer, seed=SEED)
    eval_pairs = eval_pairs[:EVAL_LIMIT]
    log(f"  Train: {'skipped' if _args.eval_only else len(train_pairs)}, Eval: {len(eval_pairs)}")

    ckpt_name = f"v4_multistep_{MODEL}_L{LAYER}_r{RANK}_T{T}_e{EPOCHS}_s{SEED}_base-json_source-fieldlist_final.pt"
    ckpt_path = _args.checkpoint or os.path.join(CHECKPOINT_DIR, ckpt_name)

    if _args.eval_only:
        log(f"[4/6] Eval-only mode: loading checkpoint {ckpt_path}")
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
        # Pre-generate teacher tokens
        log(f"[4/6] Pre-generating teacher tokens (T={T})...")
        t0 = time.time()
        for pair in train_pairs:
            pair["source_tokens_y"] = get_source_teacher_tokens(model, tokenizer, pair["source_inp"], T)
        log(f"  Done in {time.time() - t0:.0f}s")

        # Train
        log(f"[5/6] Training ({EPOCHS} epochs)...")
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

        # Save DAS checkpoint
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        torch.save({
            "epoch": EPOCHS, "T": T,
            "intervenable_state": {n: p.data.clone() for n, p in intervenable.named_parameters() if p.requires_grad},
        }, ckpt_path)
        log(f"  Checkpoint: {ckpt_path}")

    # Extract R_das
    R_das = None
    for mod_any in intervenable.interventions.values():
        mod = _unwrap_iv(mod_any)
        R_das = mod.rotate_layer.weight.detach().clone()
    log(f"  R_das shape={tuple(R_das.shape)}, ||R||={R_das.norm().item():.4f}")
    R_rand = build_random_rotation(cfg["hidden_size"], RANK, R_das.dtype, R_das.device)

    # Eval with checkpoint
    log("[6/6] Evaluation...")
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
        # A: baseline JSON (no intervention)
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)

        # S: source field-list (no intervention)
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

        # Token lengths
        toks_a = len(tokenizer.encode(text_a, add_special_tokens=False))
        toks_s = len(tokenizer.encode(text_s, add_special_tokens=False))
        toks_b = len(tokenizer.encode(text_b, add_special_tokens=False))
        toks_c = len(tokenizer.encode(text_c, add_special_tokens=False))

        ev = {
            "idx": i,
            "category": pair["category"],
            "desc": pair["desc"],
            "keys": pair["entities"],
            "user_prompt": pair["user_prompt"],
            "A_no_intervention": {
                "output": text_a,
                "json_ok": raw_json_ok(text_a),
                "tokens": toks_a,
            },
            "S_source_no_intervention": {
                "output": text_s,
                "fieldlist_ok": looks_like_fieldlist(text_s),
                "json_ok": raw_json_ok(text_s),
                "tokens": toks_s,
            },
            "B_das_continuous": {
                "output": text_b,
                "json_ok": raw_json_ok(text_b),
                "fieldlist_ok": looks_like_fieldlist(text_b),
                "tokens": toks_b,
                "token_ratio": round(toks_b / toks_a, 3) if toks_a else 0,
            },
            "C_random_continuous": {
                "output": text_c,
                "json_ok": raw_json_ok(text_c),
                "tokens": toks_c,
            },
        }
        results["evaluations"].append(ev)

        if (i + 1) % 8 == 0 or i + 1 == len(eval_pairs):
            n_done = i + 1
            a_json = sum(1 for e in results["evaluations"] if e["A_no_intervention"]["json_ok"])
            s_fl = sum(1 for e in results["evaluations"] if e["S_source_no_intervention"]["fieldlist_ok"])
            b_json = sum(1 for e in results["evaluations"] if e["B_das_continuous"]["json_ok"])
            c_json = sum(1 for e in results["evaluations"] if e["C_random_continuous"]["json_ok"])
            log(f"  [{n_done}/{len(eval_pairs)}] A_json={a_json} S_fl={s_fl} B_json={b_json} C_json={c_json}")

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
    a_json = sum(1 for e in evals if e["A_no_intervention"]["json_ok"])
    s_fl = sum(1 for e in evals if e["S_source_no_intervention"]["fieldlist_ok"])
    s_json = sum(1 for e in evals if e["S_source_no_intervention"]["json_ok"])
    b_json = sum(1 for e in evals if e["B_das_continuous"]["json_ok"])
    b_fl = sum(1 for e in evals if e["B_das_continuous"]["fieldlist_ok"])
    c_json = sum(1 for e in evals if e["C_random_continuous"]["json_ok"])
    avg_ratio = np.mean([e["B_das_continuous"]["token_ratio"] for e in evals])
    avg_s_toks = np.mean([e["S_source_no_intervention"]["tokens"] for e in evals])
    avg_a_toks = np.mean([e["A_no_intervention"]["tokens"] for e in evals])

    results["summary"] = {
        "n": n,
        "A_json_rate": a_json / n,
        "S_fieldlist_rate": s_fl / n,
        "S_json_rate": s_json / n,
        "S_avg_tokens": round(float(avg_s_toks), 1),
        "A_avg_tokens": round(float(avg_a_toks), 1),
        "S_token_ratio_vs_A": round(float(avg_s_toks / avg_a_toks), 3) if avg_a_toks else 0,
        "B_json_rate": b_json / n,
        "B_fieldlist_rate": b_fl / n,
        "B_avg_token_ratio": round(float(avg_ratio), 3),
        "C_json_rate": c_json / n,
    }
    results["completed"] = ts()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    log("=" * 70)
    log("SUMMARY")
    log(f"  A baseline JSON rate: {a_json}/{n}")
    log(f"  S source fieldlist rate: {s_fl}/{n} (json: {s_json}/{n})")
    log(f"  S avg tokens: {avg_s_toks:.0f} vs A avg tokens: {avg_a_toks:.0f} (ratio: {avg_s_toks/avg_a_toks:.2f})")
    log(f"  B DAS JSON rate: {b_json}/{n} (fieldlist: {b_fl}/{n})")
    log(f"  B avg token ratio (vs baseline): {avg_ratio:.2f}")
    log(f"  C random JSON rate: {c_json}/{n}")
    log("=" * 70)
    log("ALL DONE")


if __name__ == "__main__":
    main()
