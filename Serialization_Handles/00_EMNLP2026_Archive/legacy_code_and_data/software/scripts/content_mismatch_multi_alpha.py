"""
content_mismatch_multi_alpha.py — Content-mismatch control across multiple alpha values.

Loads model once, sweeps alphas, finds optimal alpha where:
  heuristic base containment >= 0.95, source_leak <= 0.01, B_json_rate is minimized.

Eval-only: uses existing Qwen3-8B L23 JSON-to-prose checkpoint.

Usage:
  python3 scripts/content_mismatch_multi_alpha.py
  python3 scripts/content_mismatch_multi_alpha.py --alphas "0.8,0.85,0.9,0.95,1.0"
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
_parser.add_argument("--eval-limit", type=int, default=96)
_parser.add_argument("--alphas", type=str, default="0.8,0.85,0.9,0.95,1.0")
_parser.add_argument("--out-path", type=str, default=None)
_args, _ = _parser.parse_known_args()

MODEL = "qwen3-8b"
LAYER = 23
RANK = 1
SEED = 42
EVAL_LIMIT = _args.eval_limit
ALPHAS = [float(a.strip()) for a in _args.alphas.split(",")]
CHECKPOINT = os.environ.get("CHECKPOINT_DIR", "<checkpoint-dir>") + "/" + "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt"
OUT_PATH = _args.out_path or os.path.join(os.path.dirname(__file__), "..", "results", "content_mismatch_multi_alpha.json")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")
METRIC_VERSION = "mismatch_multi_alpha_v2_with_random"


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


def entity_value_leakage(entity_values, output_text, base_values=None):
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
    log("Content-Mismatch Multi-Alpha Sweep")
    log(f"  Model: {MODEL} L{LAYER}, n_eval={EVAL_LIMIT}")
    log(f"  Alphas: {ALPHAS}")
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

    log("[3/3] Building mismatched pairs...")
    _, eval_entities = get_train_eval_split()
    pairs = []
    for i, (cat_base, ent_base) in enumerate(eval_entities):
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
                "base_desc": ent_base["desc"],
                "base_keys": ent_base["keys"],
                "source_desc": ent_src["desc"],
                "source_entities": ent_src.get("entities", []),
                "category": cat_base,
                "system_prompt": sk,
                "user_prompt_base": user_prompt_base,
                "base_inp": base_inp,
                "source_inp": source_inp,
            })
    pairs = pairs[:EVAL_LIMIT]
    log(f"  Eval pairs: {len(pairs)}")

    # Pre-compute baselines (A) and source activations (shared across alphas)
    log("  Pre-computing baselines and source activations...")
    baselines = []
    source_acts = []
    for i, pair in enumerate(pairs):
        base_text = build_input_v3(tokenizer, SYSTEM_PROMPTS[pair["system_prompt"]]["json"], pair["user_prompt_base"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)
        baselines.append({"text": text_a, "fields": extract_kv(text_a), "json_ok": raw_json_ok(text_a)})
        source_acts.append(extract_source_activation(model, pair["source_inp"], LAYER))
    log(f"  Baselines and source acts done.")

    # Load checkpoint
    done_alphas = set()
    results = {"model": MODEL, "layer": LAYER, "metric_version": METRIC_VERSION, "alphas": {}}
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            ckpt = json.load(f)
        if ckpt.get("metric_version") == METRIC_VERSION:
            results["alphas"] = ckpt.get("alphas", {})
            done_alphas = set(results["alphas"].keys())
            log(f"  Checkpoint: {sorted(done_alphas)} done")

    # Sweep alphas
    for alpha in ALPHAS:
        alpha_key = str(alpha)
        if alpha_key in done_alphas:
            log(f"--- alpha={alpha} SKIPPED ---")
            continue

        log(f"--- alpha={alpha} START ---")
        evals = []
        for i, pair in enumerate(pairs):
            hook_b = DASHook(R_das, source_acts[i], alpha=alpha, mode="continuous")
            text_b = generate_with_hook(model, tokenizer, pair["base_inp"], hook_b, LAYER, MAX_NEW_TOKENS)
            hook_c = DASHook(R_rand, source_acts[i], alpha=alpha, mode="continuous")
            text_c = generate_with_hook(model, tokenizer, pair["base_inp"], hook_c, LAYER, MAX_NEW_TOKENS)

            base_fields = baselines[i]["fields"]
            bf, bt = heuristic_containment(base_fields, text_b)
            sf, st = entity_value_leakage(pair["source_entities"], text_b, base_values=base_fields.values())

            evals.append({
                "idx": i,
                "category": pair["category"],
                "base_desc": pair["base_desc"],
                "source_desc": pair["source_desc"],
                "A_baseline_output": baselines[i]["text"],
                "B_das_output": text_b,
                "C_random_output": text_c,
                "B_json_ok": raw_json_ok(text_b),
                "C_json_ok": raw_json_ok(text_c),
                "base_fields_total": bt,
                "base_fields_preserved": bf,
                "source_fields_total": st,
                "source_fields_leaked": sf,
            })

            if (i + 1) % 24 == 0 or i + 1 == len(pairs):
                n = len(evals)
                b_json = sum(1 for e in evals if e["B_json_ok"])
                c_json = sum(1 for e in evals if e["C_json_ok"])
                bft = sum(e["base_fields_total"] for e in evals)
                bfp = sum(e["base_fields_preserved"] for e in evals)
                sft = sum(e["source_fields_total"] for e in evals)
                sfk = sum(e["source_fields_leaked"] for e in evals)
                log(f"  [{i+1}/{len(pairs)}] B_json={b_json}/{n} C_json={c_json}/{n} base_contain={bfp/bft:.3f} src_leak={sfk/sft:.3f}" if sft else f"  [{i+1}/{len(pairs)}] B_json={b_json}/{n} C_json={c_json}/{n}")

        n = len(evals)
        b_json = sum(1 for e in evals if e["B_json_ok"])
        c_json = sum(1 for e in evals if e["C_json_ok"])
        bft = sum(e["base_fields_total"] for e in evals)
        bfp = sum(e["base_fields_preserved"] for e in evals)
        sft = sum(e["source_fields_total"] for e in evals)
        sfk = sum(e["source_fields_leaked"] for e in evals)

        results["alphas"][alpha_key] = {
            "alpha": alpha,
            "n": n,
            "A_json_rate": sum(1 for b in baselines[:n] if b["json_ok"]) / n,
            "B_json_rate": b_json / n,
            "C_json_rate": c_json / n,
            "base_field_cp": bfp / bft if bft else 0,
            "heuristic_base_containment": bfp / bft if bft else 0,
            "source_contamination": sfk / sft if sft else 0,
            "base_fields_total": bft,
            "base_fields_preserved": bfp,
            "source_fields_total": sft,
            "source_fields_leaked": sfk,
            "evaluations": evals,
        }
        done_alphas.add(alpha_key)

        # Checkpoint
        tmp = CKPT_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"metric_version": METRIC_VERSION, "alphas": {
                k: {kk: vv for kk, vv in v.items() if kk != "evaluations"}
                for k, v in results["alphas"].items()
            }}, f, ensure_ascii=False)
        os.replace(tmp, CKPT_PATH)

        per_alpha_path = os.path.join(os.path.dirname(__file__), "..", "results", f"content_mismatch_qwen3_L23_alpha{alpha}_n{EVAL_LIMIT}.json")
        with open(per_alpha_path + ".tmp", "w") as f:
            json.dump({
                "model": MODEL,
                "layer": LAYER,
                "metric_version": METRIC_VERSION,
                "summary": {kk: vv for kk, vv in results["alphas"][alpha_key].items() if kk != "evaluations"},
                "evaluations": evals,
            }, f, indent=2, ensure_ascii=False)
        os.replace(per_alpha_path + ".tmp", per_alpha_path)
        log(f"--- alpha={alpha} DONE: B_json={b_json}/{n} C_json={c_json}/{n} base_contain={bfp/bft:.3f} src_leak={sfk/sft:.3f} ---")

    # Find best alpha
    best = None
    for ak, r in results["alphas"].items():
        if r["base_field_cp"] >= 0.95 and r["source_contamination"] <= 0.01:
            if best is None or r["B_json_rate"] < results["alphas"][best]["B_json_rate"]:
                best = ak
            elif best is not None and r["B_json_rate"] == results["alphas"][best]["B_json_rate"] and r["base_field_cp"] > results["alphas"][best]["base_field_cp"]:
                best = ak
    results["best_alpha"] = best

    # Save
    results["completed"] = ts()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    # Summary
    log("=" * 60)
    log("SUMMARY")
    log(f"{'Alpha':<8} {'B_json':<10} {'C_json':<10} {'BaseContain':<12} {'Src Leak':<10}")
    log("-" * 38)
    for alpha in ALPHAS:
        ak = str(alpha)
        if ak in results["alphas"]:
            r = results["alphas"][ak]
            marker = " <-- BEST" if ak == best else ""
            log(f"{alpha:<8.2f} {r['B_json_rate']:.0%}{'':<6} {r['C_json_rate']:.0%}{'':<6} {r['base_field_cp']:.3f}{'':<5} {r['source_contamination']:.3f}{marker}")
    log(f"\nBest alpha: {best}")
    log("=" * 60)
    log("ALL DONE")


if __name__ == "__main__":
    main()
