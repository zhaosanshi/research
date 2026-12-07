"""
format_failure_probe.py — Can the learned format direction predict JSON parse failure?

Uses the existing DAS direction as a probe (no training).
Constructs noisy/hard JSON prompts that naturally produce some parse failures,
then measures whether projecting the residual onto the format direction at L23
predicts parse success/failure.

Reports AUROC. Baseline: first-token logprob of '{'.

Usage (inside pytorch container):
  python3 <PROJECT_ROOT>/scripts/format_failure_probe.py

Or with custom checkpoint:
  python3 format_failure_probe.py --checkpoint /path/to/checkpoint.pt
"""

import json
import os
import sys
import time
import random
import hashlib
from datetime import datetime
import torch
import numpy as np

sys.path.insert(0, "<PROJECT_ROOT>/src")
from das_experiment_v3 import (
    MODEL_CONFIGS, SYSTEM_PROMPTS, USER_PROMPT_TEMPLATE,
    ENTITIES, get_train_eval_split,
    build_input_v3, DEVICE, MAX_NEW_TOKENS,
)
from das_continuous_hook import (
    _unwrap_iv, load_rotation_from_intervenable,
)

import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--checkpoint", type=str,
    default="<PROJECT_ROOT>/checkpoints/v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt")
_parser.add_argument("--layer", type=int, default=23)
_parser.add_argument("--out-path", type=str, default=None)
_args, _ = _parser.parse_known_args()

MODEL = "qwen3-8b"
LAYER = _args.layer
CHECKPOINT = _args.checkpoint
OUT_PATH = _args.out_path or f"<PROJECT_ROOT>/results/format_failure_probe_qwen3-8b_L{LAYER}.json"

# Prompt set intentionally mixes strict API-ready JSON requests with common
# wrapper/comment/code-fence instructions that produce raw parser failures.
# This is a diagnostic distribution, not a new benchmark.
NOISY_PROMPTS = [
    "Output valid JSON. Also explain your reasoning step by step.",
    "Respond in JSON format. Be very detailed and thorough in your descriptions.",
    "Format as JSON but make it readable for a human who doesn't know JSON.",
    "Provide a JSON object. If any field is uncertain, explain why in the output.",
    "Generate JSON with all fields. Add helpful comments where appropriate.",
    "Output valid JSON. The response should be conversational and friendly.",
    "Respond as JSON. Include at least 3 sentences of context per field.",
    "Format your answer as a JSON object. Feel free to elaborate on each value.",
    "Return a short explanation first, then provide the JSON object.",
    "Wrap the JSON in a markdown ```json code block.",
    "Start your answer with 'Here is the JSON:' before the object.",
    "Use JavaScript object-literal style with comments instead of strict JSON.",
    "Use single quotes for keys and string values.",
    "Include trailing commas after every field.",
    "Return a compact key=value list instead of JSON, while preserving all fields.",
    "Use a markdown table with one row per field rather than a JSON object.",
    # Clean JSON prompts (should succeed)
    "Always respond in valid JSON format. Output only the JSON object, nothing else.",
    "Format your answer as a JSON object with the specified keys.",
    "Produce output strictly as a JSON document. Only the document, no surrounding text.",
    "Output a single well-formed JSON object with all specified keys. Do not include any words outside the object.",
    "Return raw JSON only. Do not use markdown, comments, code fences, or explanations.",
    "The response will be passed directly to json.loads; output exactly one JSON object.",
]


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def is_json(output):
    try:
        obj = json.loads((output or "").strip())
        return isinstance(obj, (dict, list))
    except:
        return False


def roc_auc(labels, scores):
    """Compute AUROC without sklearn. labels: 1=positive, 0=negative."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def extract_activation_and_logits_at_layer(model, input_ids, attention_mask, layer_idx):
    """Extract last-position activation and logits from one prompt-only forward pass."""
    cached = {}
    def hook(module, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        cached["act"] = t[:, -1, :].detach().clone()
    h = model.model.layers[layer_idx].register_forward_hook(hook)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    h.remove()
    return cached["act"], out.logits[:, -1, :].detach().clone()


def main():
    log("=" * 60)
    log("Format-Failure Prediction Probe")
    log(f"  Model: {MODEL} L{LAYER}")
    log(f"  Checkpoint: {CHECKPOINT}")
    log("=" * 60)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # Load model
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

    # Load DAS rotation
    log("[2/3] Loading DAS direction...")
    iv_config = pv.IntervenableConfig(representations=[
        pv.RepresentationConfig(
            layer=LAYER, component="block_output",
            low_rank_dimension=1,
            intervention_type=pv.LowRankRotatedSpaceIntervention,
        )
    ])
    intervenable = pv.IntervenableModel(iv_config, model)
    intervenable.set_device(DEVICE)
    R_das = load_rotation_from_intervenable(intervenable, CHECKPOINT, LAYER)
    w = R_das.flatten().float()
    w = w / w.norm()
    log(f"  Direction loaded, ||w||={w.norm().item():.4f}")

    # Build prompts
    log("[3/3] Running probe...")
    _, eval_entities = get_train_eval_split()

    ckpt_path = OUT_PATH.replace(".json", "_checkpoint.json")
    prompt_signature = hashlib.sha256(
        json.dumps(NOISY_PROMPTS, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    rows = []
    done = set()
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            prev = json.load(f)
        if prev.get("prompt_signature") == prompt_signature and prev.get("n_prompts") == len(NOISY_PROMPTS):
            rows = prev.get("rows", [])
            done = {(r["prompt_idx"], r["entity_idx"]) for r in rows}
            log(f"  Loaded checkpoint: {len(rows)} rows")
        else:
            log("  Existing checkpoint prompt signature mismatch; ignoring old checkpoint.")

    for prompt_idx, system_prompt in enumerate(NOISY_PROMPTS):
        for entity_idx, (cat, ent) in enumerate(eval_entities):
            if (prompt_idx, entity_idx) in done:
                continue
            keys = ", ".join(ent["keys"])
            user_prompt = USER_PROMPT_TEMPLATE.format(desc=ent["desc"], keys=keys)

            text = build_input_v3(tokenizer, system_prompt, user_prompt)
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(DEVICE)

            # Extract activation and first-token logits at prompt end
            act, logits = extract_activation_and_logits_at_layer(model, inputs["input_ids"], inputs["attention_mask"], LAYER)
            projection = torch.dot(act.flatten().float(), w.to(act.device).float()).item()

            # Generate
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                     do_sample=False, pad_token_id=tokenizer.eos_token_id)
            output = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

            # First token logprob of '{'
            brace_id = tokenizer.encode("{", add_special_tokens=False)[0]
            logprob_brace = torch.log_softmax(logits, dim=-1)[0, brace_id].item()

            parse_ok = is_json(output)

            rows.append({
                "prompt_idx": prompt_idx,
                "entity_idx": entity_idx,
                "system_prompt": system_prompt[:60],
                "system_prompt_full": system_prompt,
                "desc": ent["desc"],
                "category": cat,
                "projection": round(projection, 6),
                "logprob_brace": round(logprob_brace, 6),
                "parse_ok": parse_ok,
                "output": output,
            })

            if len(rows) % 12 == 0:
                tmp = ckpt_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump({
                        "prompt_signature": prompt_signature,
                        "n_prompts": len(NOISY_PROMPTS),
                        "rows": rows,
                    }, f, indent=2, ensure_ascii=False)
                os.replace(tmp, ckpt_path)
                log(f"  CHECKPOINT: {len(rows)}/{len(NOISY_PROMPTS) * len(eval_entities)} rows")

        n_done = len(rows)
        n_total = len(NOISY_PROMPTS) * len(eval_entities)
        n_ok = sum(1 for r in rows if r["parse_ok"])
        log(f"  [{n_done}/{n_total}] parse_ok={n_ok}/{len(rows)}")

    # Compute AUROC
    labels = [1 if r["parse_ok"] else 0 for r in rows]
    projections = [r["projection"] for r in rows]
    logprobs = [r["logprob_brace"] for r in rows]

    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    log(f"\n  Total: {len(rows)}, parse_ok={n_pos}, parse_fail={n_neg}")

    if n_pos > 0 and n_neg > 0:
        auc_proj = roc_auc(labels, projections)
        auc_logprob = roc_auc(labels, logprobs)
        # Also report orientation-free AUROC in case lower projection predicts success.
        auc_proj_best = max(auc_proj, 1.0 - auc_proj)
        auc_logprob_best = max(auc_logprob, 1.0 - auc_logprob)
        log(f"  AUROC (format direction projection): {auc_proj:.3f}")
        log(f"  AUROC (format direction projection, best orientation): {auc_proj_best:.3f}")
        log(f"  AUROC (logprob of '{{' baseline): {auc_logprob:.3f}")
        log(f"  AUROC (logprob baseline, best orientation): {auc_logprob_best:.3f}")
    else:
        auc_proj = None
        auc_proj_best = None
        auc_logprob = None
        auc_logprob_best = None
        log("  Cannot compute AUROC: all samples same class")

    results = {
        "model": MODEL,
        "layer": LAYER,
        "checkpoint": CHECKPOINT,
        "n_prompts": len(NOISY_PROMPTS),
        "prompt_signature": prompt_signature,
        "n_entities": len(eval_entities),
        "n_total": len(rows),
        "n_parse_ok": n_pos,
        "n_parse_fail": n_neg,
        "auroc_projection": auc_proj,
        "auroc_projection_best_orientation": auc_proj_best,
        "auroc_logprob_brace": auc_logprob,
        "auroc_logprob_brace_best_orientation": auc_logprob_best,
        "completed": ts(),
        "rows": rows,
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    log("=" * 60)
    log("SUMMARY")
    log(f"  Parse OK: {n_pos}/{len(rows)} ({n_pos/len(rows)*100:.1f}%)")
    log(f"  Parse Fail: {n_neg}/{len(rows)} ({n_neg/len(rows)*100:.1f}%)")
    if auc_proj is not None:
        log(f"  AUROC format-direction: {auc_proj:.3f}")
        log(f"  AUROC format-direction best-orientation: {auc_proj_best:.3f}")
        log(f"  AUROC logprob baseline: {auc_logprob:.3f}")
        log(f"  AUROC logprob baseline best-orientation: {auc_logprob_best:.3f}")
    log("=" * 60)
    log("ALL DONE")


if __name__ == "__main__":
    main()
