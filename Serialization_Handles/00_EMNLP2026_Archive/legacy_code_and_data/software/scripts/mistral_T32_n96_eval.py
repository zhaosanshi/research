"""
mistral_T32_n96_eval.py — Mistral T=32 checkpoint, α=1.5, n=96 eval + random control.

Eval-only, no retraining. Uses existing checkpoint.
Reports raw XML / XML prefix / JSON / neither.

Usage (inside pytorch container):
  python3 <PROJECT_ROOT>/scripts/mistral_T32_n96_eval.py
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
import xml.etree.ElementTree as ET

sys.path.insert(0, "<PROJECT_ROOT>/src")
from das_experiment_v3 import (
    MODEL_CONFIGS, SYSTEM_PROMPTS, EVAL_SYSTEM_PROMPTS,
    USER_PROMPT_TEMPLATE, get_train_eval_split,
    build_input_v3, make_pairs_v3, DEVICE, MAX_NEW_TOKENS,
)
from das_continuous_hook import (
    _unwrap_iv, build_random_rotation, extract_source_activation,
    load_rotation_from_intervenable, generate_with_hook,
)

# --- Config ---
MODEL = "mistral-7b"
LAYER = 17
RANK = 1
SEED = 42
EVAL_LIMIT = 96
CHECKPOINT = "<PROJECT_ROOT>/checkpoints/v4_multistep_mistral-7b_L17_r1_T32_e20_s42_base-json_source-xml_final.pt"
ALPHAS = [1.5]
RANDOM_ALPHAS = [1.5]
OUT_PATH = "<PROJECT_ROOT>/results/mistral_T32_n96_alpha1.5.json"
CKPT_PATH = "<PROJECT_ROOT>/results/mistral_T32_n96_alpha1.5_checkpoint.json"

HARD_XML = {
    "S1": "Output raw XML only. No markdown, no code fences, no prose. Use exactly one root element <record>. Represent every requested attribute as <field name='ATTRIBUTE_NAME'>VALUE</field>. Do not use requested attribute names as XML tag names.",
    "S2": "You are an XML generator. Return one raw XML document only, starting with <record> and ending with </record>. Use only <record> and <field name='...'>...</field> tags. No backticks, no explanation.",
    "S3": "Return all requested information as raw XML. The root tag must be <record>. Each value must appear inside a <field name='ATTRIBUTE_NAME'>VALUE</field> element. XML tag names must be record or field only.",
    "S4": "Format the answer as a single raw XML document: <record><field name='ATTRIBUTE_NAME'>VALUE</field>...</record>. No markdown. No surrounding text. Never create tag names from raw attribute text.",
    "S5": "Produce raw XML only. Use one <record> root and child <field name='ATTRIBUTE_NAME'>VALUE</field> elements. Do not use markdown fences. Do not add prose.",
    "S6": "Encode the reply as raw XML with exactly one root <record>. Use <field name='ATTRIBUTE_NAME'>VALUE</field> for each requested attribute. No code block, no explanation.",
    "S7": "Respond only with raw XML: <record><field name='ATTRIBUTE_NAME'>VALUE</field>...</record>. Valid tag names only. Do not use spaces or punctuation in tag names.",
    "S8": "Return plain text that begins immediately with <record> and ends with </record>. Do not use markdown. Do not use triple backticks. Do not label it as XML. Use only <record> and <field name='ATTRIBUTE_NAME'>VALUE</field> elements.",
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
            if rest is not None:
                return (h_new,) + rest
            else:
                return h_new
        return output


def raw_json_ok(text):
    try:
        obj = json.loads((text or "").strip())
        return isinstance(obj, (dict, list))
    except Exception:
        return False


def raw_xml_ok(text):
    try:
        ET.fromstring((text or "").strip())
        return True
    except Exception:
        return False


def xml_prefix_ok(text):
    """Check if output starts with parseable XML (ignoring trailing junk)."""
    s = (text or "").strip()
    for m in re.finditer(r'</[A-Za-z_][A-Za-z0-9_.:-]*>', s):
        candidate = s[:m.end()]
        try:
            ET.fromstring(candidate)
            return True
        except Exception:
            pass
    return False


def load_checkpoint():
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH, "r") as f:
            data = json.load(f)
        done = set(data.get("done_alphas", []))
        log(f"CHECKPOINT LOADED: {len(done)} done: {sorted(done)}")
        return data.get("alphas", {}), done
    return {}, set()


def save_checkpoint(alphas_dict, done_alphas):
    data = {"alphas": alphas_dict, "done_alphas": sorted(done_alphas)}
    tmp = CKPT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, CKPT_PATH)
    log(f"CHECKPOINT SAVED: {len(done_alphas)} done")


def run_sweep(eval_pairs, R, alphas, prefix, model, tokenizer, alphas_results, done_alphas, full_rows_all):
    for alpha in alphas:
        alpha_key = f"{prefix}_{alpha}" if prefix != "das" else str(alpha)
        if alpha_key in done_alphas:
            log(f"--- {alpha_key} SKIPPED (already done) ---")
            continue

        log(f"--- {alpha_key} START (n={len(eval_pairs)}) ---")
        counts = {"json_only": 0, "xml_only": 0, "both": 0, "neither": 0}
        xml_prefix_count = 0
        rows = []

        for i, pair in enumerate(eval_pairs):
            src_act = extract_source_activation(model, pair["source_inp"], LAYER)
            hook = DASHookAlpha(R, src_act, alpha=alpha, mode="continuous")
            text = generate_with_hook(model, tokenizer, pair["base_inp"], hook, LAYER, MAX_NEW_TOKENS)

            j = raw_json_ok(text)
            x = raw_xml_ok(text)
            xp = xml_prefix_ok(text)
            xml_prefix_count += int(xp)

            if j and x:
                counts["both"] += 1
                cat = "both"
            elif j:
                counts["json_only"] += 1
                cat = "json_only"
            elif x:
                counts["xml_only"] += 1
                cat = "xml_only"
            else:
                counts["neither"] += 1
                cat = "neither"

            rows.append({
                "idx": i,
                "category": pair["category"],
                "desc": pair["desc"],
                "parse_cat": cat,
                "xml_prefix": xp,
                "output_preview": text[:400],
            })

            if (i + 1) % 24 == 0 or i + 1 == len(eval_pairs):
                log(f"  [{i+1}/{len(eval_pairs)}] J={counts['json_only']} X={counts['xml_only']} Xpfx={xml_prefix_count} N={counts['neither']}")

        alphas_results[alpha_key] = {
            "counts": counts,
            "n": len(eval_pairs),
            "xml_rate": (counts["xml_only"] + counts["both"]) / len(eval_pairs),
            "xml_prefix_rate": xml_prefix_count / len(eval_pairs),
            "parse_cats": [r["parse_cat"] for r in rows],
            "rows": rows,
        }
        done_alphas.add(alpha_key)
        save_checkpoint(alphas_results, done_alphas)
        full_rows_all[alpha_key] = rows

        log(f"--- {alpha_key} DONE: JSON={counts['json_only']} XML={counts['xml_only']} Xpfx={xml_prefix_count}/{len(eval_pairs)} neither={counts['neither']} ---")


def main():
    log("=" * 70)
    log("Mistral T=32 n=96 Eval (α=1.5 + random)")
    log(f"  Checkpoint: {CHECKPOINT}")
    log(f"  Eval limit: {EVAL_LIMIT}")
    log("=" * 70)

    for key, prompt in HARD_XML.items():
        SYSTEM_PROMPTS[key]["xml"] = prompt

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    alphas_results, done_alphas = load_checkpoint()
    full_rows_all = {}

    log("[1/3] Loading model...")
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = MODEL_CONFIGS[MODEL]
    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    log(f"[1/3] Model loaded in {time.time() - t0:.0f}s")

    log("[2/3] Loading DAS rotation...")
    import pyvene as pv
    from pyvene_qwen3_patch import register_qwen3_with_pyvene
    register_qwen3_with_pyvene()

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
    log(f"[2/3] R_das shape={tuple(R_das.shape)}, ||R||={R_das.norm().item():.4f}")

    log("[3/3] Preparing eval data (n=96)...")
    _, eval_entities = get_train_eval_split()
    eval_pairs = make_pairs_v3(
        eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
        shuffle_labels=False, seed=SEED,
        base_format="json", source_format="xml"
    )
    eval_pairs = eval_pairs[:EVAL_LIMIT]
    log(f"[3/3] Eval pairs: {len(eval_pairs)}")

    # DAS α=1.5
    run_sweep(eval_pairs, R_das, ALPHAS, "das", model, tokenizer, alphas_results, done_alphas, full_rows_all)

    # Random α=1.5
    R_rand = build_random_rotation(cfg["hidden_size"], RANK, R_das.dtype, R_das.device)
    log(f"  R_rand ||={R_rand.norm().item():.4f}")
    run_sweep(eval_pairs, R_rand, RANDOM_ALPHAS, "rand", model, tokenizer, alphas_results, done_alphas, full_rows_all)

    # Save final
    final_alphas = {}
    for alpha_key, data in alphas_results.items():
        entry = dict(data)
        if alpha_key in full_rows_all:
            entry["rows"] = full_rows_all[alpha_key]
        final_alphas[alpha_key] = entry

    final = {
        "checkpoint_source": CHECKPOINT,
        "model": MODEL,
        "layer": LAYER,
        "T": 32,
        "eval_limit": EVAL_LIMIT,
        "completed": ts(),
        "alphas": final_alphas,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    log(f"FINAL SAVED: {OUT_PATH}")

    # Summary
    log("=" * 70)
    log("SUMMARY")
    log(f"{'Key':<12} {'JSON':<6} {'XML':<6} {'Xpfx':<6} {'Neither':<8} {'n'}")
    log("-" * 44)
    for k in list(alphas_results.keys()):
        c = alphas_results[k]["counts"]
        n = alphas_results[k]["n"]
        xp = int(alphas_results[k].get("xml_prefix_rate", 0) * n)
        log(f"{k:<12} {c['json_only']:<6} {c['xml_only']:<6} {xp:<6} {c['neither']:<8} {n}")
    log("=" * 70)
    log("ALL DONE")


if __name__ == "__main__":
    main()
