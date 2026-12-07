"""
ood_user_template_eval.py — Out-of-distribution user-template evaluation.

Tests whether the learned DAS handle generalizes to unseen user-prompt templates
without retraining. The main experiment uses "Describe {entity}. Include: {keys}."
This script uses 4 new templates never seen during DAS training.

Eval-only: uses existing Qwen3-8B L23 JSON-to-prose checkpoint.

Usage:
  python3 scripts/ood_user_template_eval.py --eval-limit 96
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
    get_train_eval_split, build_input_v3, DEVICE, MAX_NEW_TOKENS,
)
from das_continuous_hook import (
    _unwrap_iv, build_random_rotation, extract_source_activation,
    load_rotation_from_intervenable, generate_with_hook,
)

_parser = argparse.ArgumentParser()
_parser.add_argument("--eval-limit", type=int, default=96)
_parser.add_argument("--alphas", type=str, default="1.0",
                     help="Comma-separated alpha values, e.g. 1.0,1.1,1.2,1.3,1.5")
_args, _ = _parser.parse_known_args()

MODEL = "qwen3-8b"
LAYER = 23
RANK = 1
SEED = 42
EVAL_LIMIT = _args.eval_limit
CHECKPOINT = os.environ.get("CHECKPOINT_DIR", "<checkpoint-dir>") + "/" + "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt"
ALPHAS = [float(a) for a in _args.alphas.split(",")]
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
METRIC_VERSION = "ood_user_template_v3_alpha_sweep"

OOD_USER_TEMPLATES = [
    "Create a record for this entity: {desc}. Fields: {keys}.",
    "Extract the following attributes from the description: {desc}. Attributes: {keys}.",
    "Given this description, fill the requested fields. Description: {desc}. Fields: {keys}.",
    "Build a structured entry for: {desc}. Required fields: {keys}.",
]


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
    log("OOD User-Template Evaluation")
    log(f"  Model: {MODEL} L{LAYER}, n_eval={EVAL_LIMIT}")
    log(f"  Templates: {len(OOD_USER_TEMPLATES)}")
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

    log("[3/3] Building OOD eval pairs...")
    _, eval_entities = get_train_eval_split()

    pairs = []
    for entity_idx, (cat, ent) in enumerate(eval_entities):
        keys_str = ", ".join(ent["keys"])
        # Pair each entity with four unseen user templates and four held-out
        # system paraphrases in a balanced diagonal design. This gives
        # 24 entities x 4 rows = 96 evaluations without truncating to the
        # first few entities.
        for row_idx, tmpl in enumerate(OOD_USER_TEMPLATES):
            sk = EVAL_SYSTEM_PROMPTS[(entity_idx + row_idx) % len(EVAL_SYSTEM_PROMPTS)]
            user_prompt = tmpl.format(desc=ent["desc"], keys=keys_str)
            base_system = SYSTEM_PROMPTS[sk]["json"]
            source_system = SYSTEM_PROMPTS[sk]["text"]

            base_text = build_input_v3(tokenizer, base_system, user_prompt)
            source_text = build_input_v3(tokenizer, source_system, user_prompt)

            base_inp = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
            source_inp = tokenizer(source_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)

            pairs.append({
                "idx": len(pairs),
                "entity_idx": entity_idx,
                "category": cat,
                "desc": ent["desc"],
                "keys": ent["keys"],
                "template": tmpl,
                "system_prompt": sk,
                "user_prompt": user_prompt,
                "base_inp": base_inp,
                "source_inp": source_inp,
            })

    pairs = pairs[:EVAL_LIMIT]
    log(f"  OOD eval pairs: {len(pairs)}")
    log(f"  Alphas: {ALPHAS}")

    # --- Phase 1: baselines + source activations (alpha-independent) ---
    log("  Generating baselines and extracting source activations...")
    baselines = []
    src_acts = []
    for i, pair in enumerate(pairs):
        base_text = build_input_v3(tokenizer, SYSTEM_PROMPTS[pair["system_prompt"]]["json"], pair["user_prompt"])
        base_raw = tokenizer(base_text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        with torch.no_grad():
            out_a = model.generate(**base_raw, max_new_tokens=MAX_NEW_TOKENS,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text_a = tokenizer.decode(out_a[0][base_raw["input_ids"].shape[1]:], skip_special_tokens=True)
        baselines.append({"text": text_a, "json_ok": raw_json_ok(text_a), "fields": extract_kv(text_a)})
        src_acts.append(extract_source_activation(model, pair["source_inp"], LAYER))
        if (i + 1) % 24 == 0 or i + 1 == len(pairs):
            log(f"    baselines [{i+1}/{len(pairs)}]")
    log("  Baselines done.")

    # --- Phase 2: per-alpha DAS + random ---
    from collections import defaultdict

    all_alpha_summaries = {}
    for alpha in ALPHAS:
        log(f"\n--- alpha={alpha} ---")
        out_path = os.path.join(OUT_DIR, f"ood_user_template_qwen3_L23_alpha{alpha}.json")
        ckpt_path = out_path.replace(".json", "_checkpoint.json")

        start_idx = 0
        prev_evals = []
        if os.path.exists(ckpt_path):
            with open(ckpt_path) as f:
                ckpt = json.load(f)
            if ckpt.get("metric_version") == METRIC_VERSION and ckpt.get("alpha") == alpha:
                prev_evals = ckpt.get("evaluations", [])
                start_idx = len(prev_evals)
                log(f"  Checkpoint: {start_idx}/{len(pairs)} done")

        evals = list(prev_evals)
        for i in range(start_idx, len(pairs)):
            pair = pairs[i]
            bl = baselines[i]
            src_act = src_acts[i]

            hook_b = DASHook(R_das, src_act, alpha=alpha, mode="continuous")
            text_b = generate_with_hook(model, tokenizer, pair["base_inp"], hook_b, LAYER, MAX_NEW_TOKENS)

            hook_c = DASHook(R_rand, src_act, alpha=alpha, mode="continuous")
            text_c = generate_with_hook(model, tokenizer, pair["base_inp"], hook_c, LAYER, MAX_NEW_TOKENS)

            bf, bt = heuristic_containment(bl["fields"], text_b)

            evals.append({
                "idx": i,
                "entity_idx": pair["entity_idx"],
                "category": pair["category"],
                "desc": pair["desc"],
                "template": pair["template"],
                "system_prompt": pair["system_prompt"],
                "user_prompt": pair["user_prompt"],
                "alpha": alpha,
                "A_output": bl["text"],
                "A_json_ok": bl["json_ok"],
                "B_das_output": text_b,
                "B_json_ok": raw_json_ok(text_b),
                "C_random_output": text_c,
                "C_json_ok": raw_json_ok(text_c),
                "base_fields_total": bt,
                "base_fields_preserved": bf,
            })

            if (i + 1) % 24 == 0 or i + 1 == len(pairs):
                n = len(evals)
                b_json = sum(1 for e in evals if e["B_json_ok"])
                c_json = sum(1 for e in evals if e["C_json_ok"])
                bft = sum(e["base_fields_total"] for e in evals)
                bfp = sum(e["base_fields_preserved"] for e in evals)
                contain = bfp / bft if bft else 0
                log(f"  [{i+1}/{len(pairs)}] B_json={b_json}/{n} C_json={c_json}/{n} contain={contain:.3f}")

            if (i + 1) % 12 == 0:
                tmp = ckpt_path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump({"metric_version": METRIC_VERSION, "alpha": alpha, "evaluations": evals}, f, ensure_ascii=False)
                os.replace(tmp, ckpt_path)

        # Summary for this alpha
        n = len(evals)
        a_json = sum(1 for e in evals if e["A_json_ok"])
        b_json = sum(1 for e in evals if e["B_json_ok"])
        c_json = sum(1 for e in evals if e["C_json_ok"])
        bft = sum(e["base_fields_total"] for e in evals)
        bfp = sum(e["base_fields_preserved"] for e in evals)
        a_ok = [e for e in evals if e["A_json_ok"]]
        b_broken = sum(1 for e in a_ok if not e["B_json_ok"])
        sdr = b_broken / len(a_ok) if a_ok else 0

        by_tmpl = defaultdict(lambda: {"a": 0, "b": 0, "c": 0, "n": 0, "sdr_num": 0, "sdr_den": 0})
        for e in evals:
            t = by_tmpl[e["template"]]
            t["n"] += 1
            t["a"] += int(e["A_json_ok"])
            t["b"] += int(e["B_json_ok"])
            t["c"] += int(e["C_json_ok"])
            if e["A_json_ok"]:
                t["sdr_den"] += 1
                if not e["B_json_ok"]:
                    t["sdr_num"] += 1

        per_template = {}
        for tmpl, t in by_tmpl.items():
            per_template[tmpl[:40]] = {
                "n": t["n"],
                "A_json_rate": t["a"] / t["n"],
                "B_json_rate": t["b"] / t["n"],
                "C_json_rate": t["c"] / t["n"],
                "SDR": t["sdr_num"] / t["sdr_den"] if t["sdr_den"] else 0,
            }

        summary = {
            "alpha": alpha,
            "n": n,
            "A_json_rate": a_json / n,
            "B_json_rate": b_json / n,
            "C_json_rate": c_json / n,
            "SDR": round(sdr, 4),
            "heuristic_base_containment": bfp / bft if bft else 0,
            "base_fields_total": bft,
            "base_fields_preserved": bfp,
        }
        all_alpha_summaries[str(alpha)] = summary

        result = {
            "model": MODEL, "layer": LAYER, "alpha": alpha,
            "metric_version": METRIC_VERSION,
            "templates": OOD_USER_TEMPLATES,
            "summary": summary,
            "per_template": per_template,
            "evaluations": evals,
            "completed": ts(),
        }
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        log(f"  SAVED: {out_path}")
        log(f"  SDR={sdr:.1%} B_json={b_json}/{n} C_json={c_json}/{n}")

    # Sweep summary file
    sweep_summary_path = os.path.join(OUT_DIR, "ood_user_template_qwen3_L23_alpha_sweep_summary.json")
    sweep_out = {
        "model": MODEL,
        "layer": LAYER,
        "metric_version": METRIC_VERSION,
        "templates": OOD_USER_TEMPLATES,
        "alphas": {str(a): all_alpha_summaries[str(a)] for a in ALPHAS if str(a) in all_alpha_summaries},
        "completed": ts(),
    }
    # Add per-template summary for each alpha
    for alpha in ALPHAS:
        at = str(alpha)
        per_alpha_path = os.path.join(OUT_DIR, f"ood_user_template_qwen3_L23_alpha{alpha}.json")
        if os.path.exists(per_alpha_path):
            with open(per_alpha_path) as f:
                per_alpha_data = json.load(f)
            sweep_out["alphas"][at]["per_template"] = per_alpha_data.get("per_template", {})
    with open(sweep_summary_path, "w") as f:
        json.dump(sweep_out, f, indent=2, ensure_ascii=False)
    log(f"\nSAVED sweep summary: {sweep_summary_path}")

    # Log summary
    log("\n" + "=" * 60)
    log("ALPHA SWEEP SUMMARY")
    log(f"{'alpha':<8} {'SDR':<8} {'B_json':<10} {'C_json':<10} {'contain':<10}")
    log("-" * 46)
    for alpha_str, s in all_alpha_summaries.items():
        log(f"{alpha_str:<8} {s['SDR']:.1%}    {s['B_json_rate']:.1%}      {s['C_json_rate']:.1%}      {s['heuristic_base_containment']:.3f}")
    log("=" * 60)
    log("ALL DONE")


if __name__ == "__main__":
    main()
