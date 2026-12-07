"""
json_symbol_control_eval.py — Test whether DAS can be explained by JSON structural token availability.

Conditions:
  A. JSON baseline (no DAS, no bias)
  B. DAS (no bias)
  C. Random direction (no bias)
  D. Symbol suppression: JSON prompt, no DAS, negative bias on { } [ ] : , "
  E. DAS + symbol rescue: DAS + positive bias on { } [ ] : , "
  F. No-DAS positive bias: JSON prompt, no DAS, positive bias on { } [ ] : , "
  G. Prose prompt + positive bias: prose prompt, no DAS, positive bias on { } [ ] : , "

No verdict in output. Only raw results.

Eval-only: uses existing Qwen3-8B L23 JSON-to-prose checkpoint.

Usage:
  python3 scripts/json_symbol_control_eval.py --eval-limit 24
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
    load_rotation_from_intervenable,
)

_parser = argparse.ArgumentParser()
_parser.add_argument("--eval-limit", type=int, default=24)
_parser.add_argument("--out-path", type=str, default=None)
_args, _ = _parser.parse_known_args()

MODEL = "qwen3-8b"
LAYER = 23
RANK = 1
SEED = 42
EVAL_LIMIT = _args.eval_limit
CHECKPOINT = os.environ.get("CHECKPOINT_DIR", "<checkpoint-dir>") + "/" + "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt"
OUT_PATH = _args.out_path or os.path.join(os.path.dirname(__file__), "..", "results", f"json_symbol_control_qwen3_L23_n{EVAL_LIMIT}.json")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")
METRIC_VERSION = "json_symbol_control_v2_balanced_full_checkpoint"

JSON_STRUCTURAL_CHARS = {"{", "}", "[", "]", ":", ",", '"'}
SUPPRESS_BIASES = [-2, -5, -10, -20]
RESCUE_BIASES = [+2, +5, +10, +20]
POSITIVE_CONTROL_BIASES = [+10, +20]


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


def has_json_fragment(text):
    s = (text or "").strip()
    decoder = json.JSONDecoder()
    for opener in ['{', '[']:
        idx = 0
        while idx < len(s):
            pos = s.find(opener, idx)
            if pos == -1:
                break
            try:
                decoder.raw_decode(s, pos)
                return True
            except:
                idx = pos + 1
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
    v = normalize_text(value)
    t = normalize_text(output_text or "")
    if not v:
        return False
    if len(v) > 1 and v in t:
        return True
    try:
        float(v)
        return re.search(rf"(?<![\w.]){re.escape(v)}(?![\w.])", t) is not None
    except:
        return False


def heuristic_containment(fields_dict, output_text):
    total = len(fields_dict)
    found = sum(1 for value in fields_dict.values() if value_in_text(value, output_text))
    return found, total


def count_structural_tokens(text, tokenizer, symbol_token_ids):
    tids = tokenizer.encode(text, add_special_tokens=False)
    return sum(1 for t in tids if t in symbol_token_ids)


def classify_break(text):
    if raw_json_ok(text):
        return "raw_parseable"
    if has_json_fragment(text):
        return "fragment_only"
    return "no_fragment"


def find_symbol_token_ids(tokenizer):
    ids = set()
    decodes = {}
    for tid in range(len(tokenizer)):
        try:
            s = tokenizer.decode([tid])
        except:
            continue
        stripped = s.strip()
        if stripped and all(ch in JSON_STRUCTURAL_CHARS for ch in stripped):
            ids.add(tid)
            decodes[tid] = s
    return ids, decodes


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


class SymbolLogitBiasProcessor:
    """LogitsProcessor that adds a fixed bias to specified token IDs."""
    def __init__(self, token_ids, bias):
        self.token_ids = list(token_ids)
        self.bias = bias

    def __call__(self, input_ids, scores):
        for tid in self.token_ids:
            scores[:, tid] += self.bias
        return scores


def generate_with_hook_and_bias(model, tokenizer, inp, hook_obj, target_layer, max_new_tokens, logits_processor=None):
    """Generate with optional DAS hook and optional logit bias."""
    handles = []
    if hook_obj is not None:
        target_block = model.model.layers[target_layer]
        handles.append(target_block.register_forward_hook(hook_obj))
    try:
        kwargs = dict(
            input_ids=inp["input_ids"],
            attention_mask=inp["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        if logits_processor is not None:
            from transformers import LogitsProcessorList
            kwargs["logits_processor"] = LogitsProcessorList([logits_processor])
        with torch.no_grad():
            out = model.generate(**kwargs)
    finally:
        for h in handles:
            h.remove()
    text = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    first_token_id = out[0][inp["input_ids"].shape[1]].item() if out.shape[1] > inp["input_ids"].shape[1] else None
    first_token = tokenizer.decode([first_token_id]) if first_token_id is not None else ""
    return text, first_token


def main():
    log("=" * 60)
    log("JSON Symbol Control Evaluation")
    log(f"  Model: {MODEL} L{LAYER}, n_eval={EVAL_LIMIT}")
    log("=" * 60)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    log("[1/4] Loading model...")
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
    log(f"[1/4] Model loaded in {time.time() - t0:.0f}s")

    log("[2/4] Finding symbol token IDs...")
    symbol_ids, symbol_decodes = find_symbol_token_ids(tokenizer)
    log(f"  Found {len(symbol_ids)} symbol token IDs")
    for tid, dec in sorted(symbol_decodes.items())[:20]:
        log(f"    {tid}: {dec!r}")

    log("[3/4] Loading DAS rotation...")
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

    log("[4/4] Preparing eval data...")
    from das_experiment_v3 import make_pairs_v3
    _, eval_entities = get_train_eval_split()
    if EVAL_LIMIT <= len(eval_entities):
        # Balanced smoke: 1 system prompt per entity, diagonal assignment
        all_pairs = make_pairs_v3(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
                                  shuffle_labels=False, seed=SEED)
        eval_pairs = []
        for entity_idx in range(len(eval_entities)):
            sk = EVAL_SYSTEM_PROMPTS[entity_idx % len(EVAL_SYSTEM_PROMPTS)]
            for p in all_pairs:
                if p["desc"] == eval_entities[entity_idx][1]["desc"] and p["system_prompt_key"] == sk:
                    eval_pairs.append(p)
                    break
        eval_pairs = eval_pairs[:EVAL_LIMIT]
    else:
        eval_pairs = make_pairs_v3(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
                                   shuffle_labels=False, seed=SEED)
        eval_pairs = eval_pairs[:EVAL_LIMIT]
    log(f"  Eval pairs: {len(eval_pairs)}")

    # Pre-extract source activations
    source_acts = [extract_source_activation(model, pair["source_inp"], LAYER) for pair in eval_pairs]

    # Define all conditions
    conditions = []

    # A: baseline
    conditions.append(("A_baseline", None, None, "json"))
    # B: DAS
    conditions.append(("B_das", "das", None, "json"))
    # C: random
    conditions.append(("C_random", "rand", None, "json"))
    # D: symbol suppression
    for bias in SUPPRESS_BIASES:
        conditions.append((f"D_suppress_{bias}", None, bias, "json"))
    # E: DAS + symbol rescue
    for bias in RESCUE_BIASES:
        conditions.append((f"E_das_rescue_{bias}", "das", bias, "json"))
    # F: no-DAS positive bias (json prompt)
    for bias in POSITIVE_CONTROL_BIASES:
        conditions.append((f"F_posbias_{bias}", None, bias, "json"))
    # G: prose prompt + positive bias
    for bias in POSITIVE_CONTROL_BIASES:
        conditions.append((f"G_prose_posbias_{bias}", None, bias, "prose"))

    log(f"  Conditions: {len(conditions)}")

    # Load checkpoint
    done_conds = set()
    results = {
        "model": MODEL, "layer": LAYER, "metric_version": METRIC_VERSION,
        "symbol_token_ids": sorted(symbol_ids),
        "symbol_token_decodes": {str(k): v for k, v in symbol_decodes.items()},
        "conditions": {},
    }
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            ckpt = json.load(f)
        if ckpt.get("metric_version") == METRIC_VERSION:
            results["conditions"] = ckpt.get("conditions", {})
            done_conds = set(results["conditions"].keys())
            log(f"  Checkpoint: {len(done_conds)} conditions done")

    # Generate baselines for heuristic content-containment reference.
    log("  Generating baselines for heuristic containment reference...")
    baselines = []
    for pair in eval_pairs:
        base_text = build_input_v3(tokenizer, pair["base_system"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)
        baselines.append({"text": text_a, "fields": extract_kv(text_a)})

    # Run conditions
    for cond_name, hook_type, bias, prompt_type in conditions:
        if cond_name in done_conds:
            log(f"--- {cond_name} SKIPPED ---")
            continue

        log(f"--- {cond_name} START ---")
        evals = []

        for i, pair in enumerate(eval_pairs):
            # Choose input
            if prompt_type == "prose":
                inp = pair["source_inp"]
            else:
                inp = pair["base_inp"]

            # Choose hook
            if hook_type == "das":
                hook = DASHook(R_das, source_acts[i], alpha=1.0, mode="continuous")
            elif hook_type == "rand":
                hook = DASHook(R_rand, source_acts[i], alpha=1.0, mode="continuous")
            else:
                hook = None

            # Choose logit bias
            lp = SymbolLogitBiasProcessor(symbol_ids, bias) if bias is not None else None

            text, first_tok = generate_with_hook_and_bias(
                model, tokenizer, inp, hook, LAYER, MAX_NEW_TOKENS, lp
            )

            base_fields = baselines[i]["fields"]
            bf, bt = heuristic_containment(base_fields, text)
            struct_count = count_structural_tokens(text, tokenizer, symbol_ids)

            evals.append({
                "idx": i,
                "category": pair["category"],
                "desc": pair["desc"],
                "output": text,
                "raw_json_ok": raw_json_ok(text),
                "json_fragment": has_json_fragment(text),
                "break_type": classify_break(text),
                "first_token": first_tok,
                "structural_token_count": struct_count,
                "base_fields_total": bt,
                "base_fields_preserved": bf,
            })

        n = len(evals)
        json_rate = sum(1 for e in evals if e["raw_json_ok"]) / n
        frag_rate = sum(1 for e in evals if e["json_fragment"]) / n
        bft = sum(e["base_fields_total"] for e in evals)
        bfp = sum(e["base_fields_preserved"] for e in evals)
        cp = bfp / bft if bft else 0
        mean_struct = sum(e["structural_token_count"] for e in evals) / n

        from collections import Counter
        break_counts = Counter(e["break_type"] for e in evals)
        cat_breakdown = {}
        for cat in sorted(set(e["category"] for e in evals)):
            cat_evals = [e for e in evals if e["category"] == cat]
            cn = len(cat_evals)
            cat_bt = Counter(e["break_type"] for e in cat_evals)
            cat_bft = sum(e["base_fields_total"] for e in cat_evals)
            cat_bfp = sum(e["base_fields_preserved"] for e in cat_evals)
            cat_breakdown[cat] = {
                "n": cn,
                "raw_json_rate": sum(1 for e in cat_evals if e["raw_json_ok"]) / cn,
                "fragment_only_rate": cat_bt.get("fragment_only", 0) / cn,
                "no_fragment_rate": cat_bt.get("no_fragment", 0) / cn,
                "heuristic_containment": cat_bfp / cat_bft if cat_bft else 0,
                "mean_structural_tokens": sum(e["structural_token_count"] for e in cat_evals) / cn,
                "break_types": dict(cat_bt),
            }

        frag_only_rate = break_counts.get("fragment_only", 0) / n
        no_frag_rate = break_counts.get("no_fragment", 0) / n

        results["conditions"][cond_name] = {
            "hook_type": hook_type,
            "bias": bias,
            "prompt_type": prompt_type,
            "n": n,
            "raw_json_rate": round(json_rate, 4),
            "any_json_fragment_rate": round(frag_rate, 4),
            "fragment_only_rate": round(frag_only_rate, 4),
            "no_fragment_rate": round(no_frag_rate, 4),
            "break_types": dict(break_counts),
            "heuristic_containment": round(cp, 4),
            "mean_structural_tokens": round(mean_struct, 1),
            "category_breakdown": cat_breakdown,
            "evaluations": evals,
        }
        done_conds.add(cond_name)

        # Checkpoint with full evaluations
        tmp = CKPT_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"metric_version": METRIC_VERSION, "conditions": results["conditions"]}, f, ensure_ascii=False)
        os.replace(tmp, CKPT_PATH)
        log(f"--- {cond_name} DONE: json={json_rate:.0%} frag={frag_rate:.0%} contain={cp:.3f} struct_toks={mean_struct:.0f} ---")

    # Save
    results["completed"] = ts()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    # Summary table
    log("=" * 70)
    log("SUMMARY")
    log(f"{'Condition':<25} {'JSON%':<8} {'Frag%':<8} {'Contain':<8} {'StructTok':<10}")
    log("-" * 59)
    for cond_name, _, _, _ in conditions:
        if cond_name in results["conditions"]:
            r = results["conditions"][cond_name]
            log(f"{cond_name:<25} {r['raw_json_rate']:.0%}{'':<4} {r['any_json_fragment_rate']:.0%}{'':<4} {r['heuristic_containment']:.3f}{'':<3} {r['mean_structural_tokens']:.0f}")
    log("=" * 70)
    log("ALL DONE")


if __name__ == "__main__":
    main()
