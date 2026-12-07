"""
llama_xml_smoke_n24.py — Llama-3.1-8B JSON→XML transfer smoke test.

Trains DAS at L16 (peak layer), then evaluates with α=1.0 and α=1.5, n=24.
Uses hard XML prompt. Includes random control.

If raw XML >= 10/24 and random = 0: worth expanding to n=96.
If raw XML < 6/24: Llama XML transfer is weak, don't pursue.

Usage:
  python3 scripts/llama_xml_smoke_n24.py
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

sys.path.insert(0, os.environ.get("PROJECT_SRC", os.path.join(os.path.dirname(__file__), "..", "src")))
from das_experiment_v3 import (
    MODEL_CONFIGS, SYSTEM_PROMPTS, EVAL_SYSTEM_PROMPTS, TRAIN_SYSTEM_PROMPTS,
    USER_PROMPT_TEMPLATE, get_train_eval_split,
    build_input_v3, make_pairs_v3, DEVICE, MAX_NEW_TOKENS, OUTPUT_DIR, CHECKPOINT_DIR,
)
from das_continuous_hook import (
    _unwrap_iv, build_random_rotation, extract_source_activation,
    generate_with_hook,
)
from das_experiment_v4_multistep import get_source_teacher_tokens, compute_multistep_loss

# --- Config ---
MODEL = "llama3.1-8b"
LAYER = 16
RANK = 1
SEED = 42
T = 8
EPOCHS = 10
EVAL_LIMIT = 24
EVAL_ALPHAS = [1.0, 1.5]
RANDOM_ALPHA = 1.5
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "llama_xml_smoke_n24_L16.json")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")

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
    s = (text or "").strip()
    for m in re.finditer(r'</[A-Za-z_][A-Za-z0-9_.:-]*>', s):
        candidate = s[:m.end()]
        try:
            ET.fromstring(candidate)
            return True
        except Exception:
            pass
    return False


def main():
    log("=" * 70)
    log("Llama-3.1-8B JSON→XML Smoke Test (train + eval)")
    log(f"  Layer: L{LAYER}, T={T}, epochs={EPOCHS}, n_eval={EVAL_LIMIT}")
    log(f"  Eval alphas: {EVAL_ALPHAS}, random: {RANDOM_ALPHA}")
    log("=" * 70)

    for key, prompt in HARD_XML.items():
        SYSTEM_PROMPTS[key]["xml"] = prompt

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    # --- Load model ---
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

    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    log(f"[1/5] Model loaded in {time.time() - t0:.0f}s")

    # --- Setup DAS ---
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

    # --- Prepare data ---
    log("[3/5] Preparing data...")
    train_entities, eval_entities = get_train_eval_split()
    train_pairs = make_pairs_v3(train_entities, TRAIN_SYSTEM_PROMPTS, tokenizer,
                                shuffle_labels=False, seed=SEED,
                                base_format="json", source_format="xml")
    eval_pairs = make_pairs_v3(eval_entities, EVAL_SYSTEM_PROMPTS, tokenizer,
                               shuffle_labels=False, seed=SEED,
                               base_format="json", source_format="xml")
    eval_pairs = eval_pairs[:EVAL_LIMIT]
    log(f"  Train: {len(train_pairs)}, Eval: {len(eval_pairs)}")

    # --- Pre-generate teacher tokens ---
    log("[4/5] Pre-generating teacher tokens (T={})...".format(T))
    t0 = time.time()
    for pair in train_pairs:
        pair["source_tokens_y"] = get_source_teacher_tokens(model, tokenizer, pair["source_inp"], T)
    log(f"  Done in {time.time() - t0:.0f}s")

    # --- Train ---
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

    # Save checkpoint
    ckpt_name = f"v4_multistep_{MODEL}_L{LAYER}_r{RANK}_T{T}_e{EPOCHS}_s{SEED}_base-json_source-xml_final.pt"
    ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_name)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.save({
        "epoch": EPOCHS,
        "T": T,
        "intervenable_state": {n: p.data.clone() for n, p in intervenable.named_parameters() if p.requires_grad},
    }, ckpt_path)
    log(f"  Checkpoint saved: {ckpt_path}")

    # --- Extract R_das ---
    R_das = None
    for mod_any in intervenable.interventions.values():
        mod = _unwrap_iv(mod_any)
        R_das = mod.rotate_layer.weight.detach().clone()
    log(f"  R_das shape={tuple(R_das.shape)}, ||R||={R_das.norm().item():.4f}")

    R_rand = build_random_rotation(cfg["hidden_size"], RANK, R_das.dtype, R_das.device)
    log(f"  R_rand ||={R_rand.norm().item():.4f}")

    # --- Eval with condition-level checkpoint ---
    log("--- EVALUATION ---")

    # Load eval checkpoint if exists
    eval_ckpt = {}
    done_conditions = set()
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            eval_ckpt = json.load(f)
        done_conditions = set(eval_ckpt.get("done", []))
        log(f"  Eval checkpoint loaded: {sorted(done_conditions)} done")

    results = eval_ckpt.get("results", {"model": MODEL, "layer": LAYER, "T": T, "epochs": EPOCHS, "conditions": {}})

    all_conditions = [(a, "das", R_das) for a in EVAL_ALPHAS] + [(RANDOM_ALPHA, "rand", R_rand)]

    for alpha, direction, R in all_conditions:
        key = f"{direction}_{alpha}"
        if key in done_conditions:
            log(f"--- {key} SKIPPED (already done) ---")
            continue

        log(f"--- {key} START ---")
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

            rows.append({"idx": i, "category": pair["category"], "desc": pair["desc"],
                         "parse_cat": cat, "xml_prefix": xp, "output_preview": text[:400]})

            if (i + 1) % 8 == 0 or i + 1 == len(eval_pairs):
                log(f"  [{i+1}/{len(eval_pairs)}] J={counts['json_only']} X={counts['xml_only']} Xpfx={xml_prefix_count} N={counts['neither']}")

        results["conditions"][key] = {
            "alpha": alpha,
            "direction": direction,
            "counts": counts,
            "n": len(eval_pairs),
            "xml_rate": (counts["xml_only"] + counts["both"]) / len(eval_pairs),
            "xml_prefix_rate": xml_prefix_count / len(eval_pairs),
            "rows": rows,
        }
        done_conditions.add(key)

        # Save condition checkpoint (atomic)
        tmp = CKPT_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"done": sorted(done_conditions), "results": results}, f, ensure_ascii=False)
        os.replace(tmp, CKPT_PATH)
        log(f"--- {key} DONE: JSON={counts['json_only']} XML={counts['xml_only']} Xpfx={xml_prefix_count}/{len(eval_pairs)} neither={counts['neither']} (checkpoint saved) ---")

    # Save final
    results["completed"] = ts()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"FINAL SAVED: {OUT_PATH}")

    # Summary
    log("=" * 70)
    log("SUMMARY")
    log(f"{'Key':<12} {'JSON':<6} {'XML':<6} {'Xpfx':<6} {'Neither':<8}")
    log("-" * 38)
    for k, v in results["conditions"].items():
        c = v["counts"]
        xp = int(v["xml_prefix_rate"] * v["n"])
        log(f"{k:<12} {c['json_only']:<6} {c['xml_only']:<6} {xp:<6} {c['neither']:<8}")
    log("=" * 70)
    log("ALL DONE")


if __name__ == "__main__":
    main()
