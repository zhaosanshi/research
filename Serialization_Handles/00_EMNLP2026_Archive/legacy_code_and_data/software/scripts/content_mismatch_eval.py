"""
content_mismatch_eval.py — Content-mismatch control for CP.

Tests whether DAS intervention transfers source *content* or only source *format*.
Base uses entity A (JSON), source uses entity B (prose, different entity).
If the intervened output preserves A's field values and does not contain B's values,
the rank-1 subspace primarily controls format, not content.

Eval-only: uses existing Qwen3-8B L23 JSON-to-prose checkpoint.

Usage:
  python3 scripts/content_mismatch_eval.py --eval-limit 24
  python3 scripts/content_mismatch_eval.py --eval-limit 96
"""

import json
import os
import sys
import re
import unicodedata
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
_parser.add_argument("--eval-limit", type=int, default=24)
_parser.add_argument("--alpha", type=float, default=1.0)
_parser.add_argument("--out-path", type=str, default=None)
_args, _ = _parser.parse_known_args()

MODEL = "qwen3-8b"
LAYER = 23
RANK = 1
SEED = 42
EVAL_LIMIT = _args.eval_limit
ALPHA = _args.alpha
CHECKPOINT = os.environ.get("CHECKPOINT_DIR", "<checkpoint-dir>") + "/" + "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt"
alpha_tag = f"_alpha{ALPHA}" if ALPHA != 1.0 else ""
OUT_PATH = _args.out_path or os.path.join(os.path.dirname(__file__), "..", "results", f"content_mismatch_qwen3_L23{alpha_tag}_n{EVAL_LIMIT}.json")
CKPT_PATH = OUT_PATH.replace(".json", "_eval_checkpoint.json")
METRIC_VERSION = "content_mismatch_v2_source_entity_values"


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


def normalize_text(s):
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r"[\$€£¥,]", "", s)
    s = s.strip(" .\"'`")
    return s


def value_in_text(value, output_text):
    """Normalized containment used only as a smoke-test heuristic."""
    v = normalize_text(value)
    t = normalize_text(output_text or "")
    if not v:
        return False
    if len(v) > 1 and v in t:
        return True
    try:
        # Match short numbers such as 2 or 0 only on token boundaries.
        float(v)
        return re.search(rf"(?<![\w.]){re.escape(v)}(?![\w.])", t) is not None
    except:
        return False


def heuristic_containment(fields_dict, output_text):
    """Count how many baseline JSON field values appear in the output text."""
    total = len(fields_dict)
    found = sum(1 for value in fields_dict.values() if value_in_text(value, output_text))
    return found, total


def entity_value_leakage(entity_values, output_text, base_values=None):
    """Count source entity values that appear in the output.

    Values also present in the base JSON are ignored, so shared generic values do
    not count as source leakage.
    """
    base_norm = {normalize_text(v) for v in (base_values or [])}
    values = []
    seen = set()
    for v in entity_values:
        nv = normalize_text(v)
        if not nv or nv in base_norm or nv in seen:
            continue
        seen.add(nv)
        values.append(v)
    leaked = sum(1 for v in values if value_in_text(v, output_text))
    return leaked, len(values)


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


def main():
    log("=" * 60)
    log("Content-Mismatch Control")
    log(f"  Model: {MODEL} L{LAYER}, n_eval={EVAL_LIMIT}")
    log(f"  Alpha: {ALPHA}")
    log(f"  Checkpoint: {CHECKPOINT}")
    log("=" * 60)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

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
    log(f"  R_das shape={tuple(R_das.shape)}")
    R_rand = build_random_rotation(cfg["hidden_size"], RANK, R_das.dtype, R_das.device)

    # Build mismatched pairs
    log("[3/3] Building mismatched pairs...")
    _, eval_entities = get_train_eval_split()

    pairs = []
    for i, (cat_base, ent_base) in enumerate(eval_entities):
        # Source is the NEXT entity (shifted by 1)
        j = (i + 1) % len(eval_entities)
        cat_src, ent_src = eval_entities[j]

        keys_base = ", ".join(ent_base["keys"])
        keys_src = ", ".join(ent_src["keys"])
        user_prompt_base = USER_PROMPT_TEMPLATE.format(desc=ent_base["desc"], keys=keys_base)
        user_prompt_src = USER_PROMPT_TEMPLATE.format(desc=ent_src["desc"], keys=keys_src)

        for sk in EVAL_SYSTEM_PROMPTS:
            base_system = SYSTEM_PROMPTS[sk]["json"]
            source_system = SYSTEM_PROMPTS[sk]["text"]

            base_text = build_input_v3(tokenizer, base_system, user_prompt_base)
            source_text = build_input_v3(tokenizer, source_system, user_prompt_src)

            base_inp = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
            source_inp = tokenizer(source_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)

            pairs.append({
                "idx": len(pairs),
                "base_category": cat_base,
                "base_desc": ent_base["desc"],
                "base_keys": ent_base["keys"],
                "source_category": cat_src,
                "source_desc": ent_src["desc"],
                "source_keys": ent_src["keys"],
                "source_entities": ent_src.get("entities", []),
                "system_prompt": sk,
                "user_prompt_base": user_prompt_base,
                "base_inp": base_inp,
                "source_inp": source_inp,
            })

    pairs = pairs[:EVAL_LIMIT]
    log(f"  Eval pairs: {len(pairs)}")

    # Load checkpoint
    start_idx = 0
    prev_evals = []
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            prev_data = json.load(f)
        if prev_data.get("metric_version") == METRIC_VERSION:
            prev_evals = prev_data.get("evaluations", [])
            start_idx = len(prev_evals)
            log(f"  Checkpoint: {start_idx}/{len(pairs)} done")
        else:
            log("  Existing checkpoint metric version differs. Ignoring checkpoint.")

    results = {"model": MODEL, "layer": LAYER, "checkpoint": CHECKPOINT,
               "eval_limit": EVAL_LIMIT, "alpha": ALPHA,
               "metric_version": METRIC_VERSION,
               "evaluations": list(prev_evals)}

    for i in range(start_idx, len(pairs)):
        pair = pairs[i]

        # A: baseline JSON (no intervention)
        base_text = build_input_v3(tokenizer, SYSTEM_PROMPTS[pair["system_prompt"]]["json"], pair["user_prompt_base"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)

        # S: mismatched source prose (no intervention)
        with torch.no_grad():
            out_s = model.generate(**pair["source_inp"], max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_s = tokenizer.decode(out_s[0][pair["source_inp"]["input_ids"].shape[1]:], skip_special_tokens=True)

        # B: DAS continuous (mismatched source)
        src_act = extract_source_activation(model, pair["source_inp"], LAYER)
        hook_b = DASHook(R_das, src_act, alpha=ALPHA, mode="continuous")
        text_b = generate_with_hook(model, tokenizer, pair["base_inp"], hook_b, LAYER, MAX_NEW_TOKENS)

        # C: random continuous (mismatched source)
        hook_c = DASHook(R_rand, src_act, alpha=ALPHA, mode="continuous")
        text_c = generate_with_hook(model, tokenizer, pair["base_inp"], hook_c, LAYER, MAX_NEW_TOKENS)

        # Compute field containment
        base_fields = extract_kv(text_a)
        base_found_b, base_total_b = heuristic_containment(base_fields, text_b)
        source_found_b, source_total_b = entity_value_leakage(
            pair["source_entities"], text_b, base_values=base_fields.values()
        )

        ev = {
            "idx": pair["idx"],
            "base_desc": pair["base_desc"],
            "base_category": pair["base_category"],
            "source_desc": pair["source_desc"],
            "source_category": pair["source_category"],
            "source_entities": pair["source_entities"],
            "system_prompt": pair["system_prompt"],
            "A_output": text_a,
            "A_json_ok": raw_json_ok(text_a),
            "S_output": text_s,
            "B_das_output": text_b,
            "B_json_ok": raw_json_ok(text_b),
            "C_random_output": text_c,
            "C_json_ok": raw_json_ok(text_c),
            "base_fields_total": base_total_b,
            "base_fields_preserved": base_found_b,
            "source_fields_total": source_total_b,
            "source_fields_leaked": source_found_b,
        }
        results["evaluations"].append(ev)

        if (i + 1) % 8 == 0 or i + 1 == len(pairs):
            n = len(results["evaluations"])
            b_json = sum(1 for e in results["evaluations"] if e["B_json_ok"])
            c_json = sum(1 for e in results["evaluations"] if e["C_json_ok"])
            bf = sum(e["base_fields_preserved"] for e in results["evaluations"])
            bt = sum(e["base_fields_total"] for e in results["evaluations"])
            sf = sum(e["source_fields_leaked"] for e in results["evaluations"])
            st = sum(e["source_fields_total"] for e in results["evaluations"])
            base_cp = bf / bt if bt else 0
            src_leak = sf / st if st else 0
            log(f"  [{i+1}/{len(pairs)}] B_json={b_json}/{n} C_json={c_json}/{n} base_contain={base_cp:.3f} src_leak={src_leak:.3f}")

        if (i + 1) % 12 == 0:
            tmp = CKPT_PATH + ".tmp"
            with open(tmp, "w") as f:
                json.dump({
                    "metric_version": METRIC_VERSION,
                    "evaluations": results["evaluations"],
                }, f, ensure_ascii=False)
            os.replace(tmp, CKPT_PATH)
            log(f"  CHECKPOINT: {len(results['evaluations'])}/{len(pairs)}")

    # Summary
    evals = results["evaluations"]
    n = len(evals)
    b_json = sum(1 for e in evals if e["B_json_ok"])
    c_json = sum(1 for e in evals if e["C_json_ok"])
    a_json = sum(1 for e in evals if e["A_json_ok"])
    bf_total = sum(e["base_fields_total"] for e in evals)
    bf_preserved = sum(e["base_fields_preserved"] for e in evals)
    sf_total = sum(e["source_fields_total"] for e in evals)
    sf_leaked = sum(e["source_fields_leaked"] for e in evals)

    results["summary"] = {
        "n": n,
        "alpha": ALPHA,
        "A_json_rate": a_json / n if n else 0,
        "B_json_rate": b_json / n if n else 0,
        "C_json_rate": c_json / n if n else 0,
        "base_field_cp": bf_preserved / bf_total if bf_total else 0,
        "heuristic_base_containment": bf_preserved / bf_total if bf_total else 0,
        "source_field_contamination": sf_leaked / sf_total if sf_total else 0,
        "base_fields_total": bf_total,
        "base_fields_preserved": bf_preserved,
        "source_fields_total": sf_total,
        "source_fields_leaked": sf_leaked,
        "completed": ts(),
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    log("=" * 60)
    log("SUMMARY")
    log(f"  A baseline JSON parse: {a_json}/{n} ({a_json/n:.0%})")
    log(f"  B DAS JSON parse: {b_json}/{n} ({b_json/n:.0%})")
    log(f"  C random JSON parse: {c_json}/{n} ({c_json/n:.0%})")
    log(f"  Base-field containment: {bf_preserved}/{bf_total} ({bf_preserved/bf_total:.3f})" if bf_total else "  Base-field: N/A")
    log(f"  Source-field contamination: {sf_leaked}/{sf_total} ({sf_leaked/sf_total:.3f})" if sf_total else "  Source-field: N/A")
    log("=" * 60)
    log("ALL DONE")


if __name__ == "__main__":
    main()
