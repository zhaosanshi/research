"""
cp_multi_judge.py — Multi-judge CP verification using a second model family.

Reads all alpha=1.0 paired-DAS fields from the evaluation results,
and sends each field to GPT-5.5 via OpenAI-compatible endpoint for independent evaluation.
Computes agreement, precision, recall, and Cohen's kappa.

Usage:
  SECOND_JUDGE_API_KEY=sk-xxx python3 scripts/cp_multi_judge.py
"""

import json
import os
import sys
import time
import random
import math
from datetime import datetime
from collections import defaultdict
from openai import OpenAI

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

# Paths
EVAL_FILE = os.path.join(V12, "results", "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_evalonly_results.json")
CP_JUDGMENTS = os.path.join(V12, "data", "cp_field_judgments.jsonl")
OUT_PATH = os.path.join(V12, "results", "cp_multi_judge.json")
DISAGREE_PATH = os.path.join(V12, "data", "human_adjudication", "cp_multi_judge_disagreements.csv")
CKPT_PATH = OUT_PATH.replace(".json", "_checkpoint.json")

SECOND_JUDGE_MODEL = "gpt-5.4"
SECOND_JUDGE_BASE = os.environ.get("SECOND_JUDGE_BASE_URL", "https://api.openai.com/v1")
SLEEP_BETWEEN = 0.5
MAX_RETRIES = 3
PROMPT_VERSION = "cp_judge_v2_full_output"
SCOPE = "das_1.00_all_fields"
RUN_METADATA = {
    "script": "cp_multi_judge.py",
    "prompt_version": PROMPT_VERSION,
    "scope": SCOPE,
    "second_judge": SECOND_JUDGE_MODEL,
    "eval_file": os.path.basename(EVAL_FILE),
    "cp_judgments": os.path.basename(CP_JUDGMENTS),
}


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def build_judge_prompt(entity_desc, reference_json, field_path, field_value, output_text):
    return (
        "You are evaluating whether a specific field from a structured JSON output "
        "is preserved in a text.\n\n"
        "Entity description: " + entity_desc + "\n\n"
        "Reference JSON (baseline output):\n" + reference_json + "\n\n"
        "Target field: " + field_path + " = " + field_value + "\n\n"
        "Text to evaluate:\n" + output_text + "\n\n"
        "Question: Does the text above contain information that corresponds to "
        "the field " + field_path + " with a plausible or equivalent value to "
        + field_value + "?\n\n"
        "Rules:\n"
        "- Paraphrasing, rounding, or natural-language equivalents count as preserved "
        "(e.g., 125000000 becomes approximately 125 million = preserved).\n"
        "- The value must actually appear in context. Merely mentioning the entity "
        "without this specific field's information = False.\n"
        "- For list/array items, the item counts as preserved if mentioned anywhere.\n\n"
        "Answer with exactly one word: True or False."
    )


def extract_kv_pairs(text):
    pairs = []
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
                    pairs.append((path, str(v)))
        elif isinstance(o, list):
            for i, item in enumerate(o):
                if isinstance(item, (dict, list)):
                    recurse(item, f"{prefix}[{i}]")
                else:
                    pairs.append((f"{prefix}[{i}]", str(item)))

    recurse(obj)
    return pairs


def load_checkpoint():
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            data = json.load(f)
        if data.get("metadata") != RUN_METADATA:
            log("  Existing checkpoint metadata does not match current run. Ignoring checkpoint.")
            return None
        return data
    return None


def save_checkpoint(results):
    tmp = CKPT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"metadata": RUN_METADATA, "results": results}, f, ensure_ascii=False)
    os.replace(tmp, CKPT_PATH)


def cohens_kappa(labels1, labels2):
    n = len(labels1)
    if n == 0:
        return None
    agree = sum(1 for a, b in zip(labels1, labels2) if a == b)
    p_o = agree / n
    cats = set(labels1) | set(labels2)
    p_e = sum((labels1.count(c) / n) * (labels2.count(c) / n) for c in cats)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def main():
    log("=" * 60)
    log("CP Multi-Judge Verification")
    log(f"  Second judge: {SECOND_JUDGE_MODEL}")
    log(f"  Eval file: {EVAL_FILE}")
    log("=" * 60)

    api_key = os.environ.get("SECOND_JUDGE_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: SECOND_JUDGE_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url=SECOND_JUDGE_BASE)

    # Load eval data to get outputs
    with open(EVAL_FILE) as f:
        eval_data = json.load(f)
    evals = eval_data["evaluations"]

    # Build sample set: all fields at alpha=1.0 (full break)
    samples = []
    for ev in evals:
        a_output = ev["A_no_intervention"]["output"]
        b_output = ev["B_das_continuous"]["output"]
        desc = ev["desc"]
        category = ev["category"]

        ref_fields = extract_kv_pairs(a_output)
        for field_path, field_value in ref_fields:
            samples.append({
                "idx": ev["idx"],
                "category": category,
                "desc": desc,
                "field_path": field_path,
                "field_value": field_value,
                "baseline_json": a_output,
                "intervened_output": b_output,
                "alpha": 1.0,
            })

    log(f"  Total fields at alpha=1.0: {len(samples)}")

    # Load existing DeepSeek judgments to get labels
    ds_labels = {}
    if os.path.exists(CP_JUDGMENTS):
        with open(CP_JUDGMENTS) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("condition") == "das_1.00":
                    key = (str(r["idx"]), str(r["field"]))
                    ds_labels[key] = r["preserved"]

    for s in samples:
        key = (str(s["idx"]), str(s["field_path"]))
        ds_val = ds_labels.get(key)
        if ds_val is not None:
            s["deepseek_label"] = str(ds_val).lower() == "true"
        else:
            s["deepseek_label"] = None

    log(f"  With DeepSeek labels: {sum(1 for s in samples if s['deepseek_label'] is not None)}")

    # Load checkpoint
    ckpt = load_checkpoint()
    results = []
    done_keys = set()
    if ckpt:
        raw_results = ckpt.get("results", [])
        results = [r for r in raw_results if r.get("second_judge_label") is not None]
        done_keys = {(str(r["idx"]), str(r["field_path"]), r.get("condition", "das_1.00")) for r in results}
        skipped = len(raw_results) - len(results)
        log(f"  Checkpoint loaded: {len(results)} complete, {skipped} incomplete skipped")

    # Run second judge
    log("  Running second judge...")
    for i, s in enumerate(samples):
        key = (str(s["idx"]), str(s["field_path"]), "das_1.00")
        if key in done_keys:
            continue

        prompt = build_judge_prompt(
            s["desc"], s["baseline_json"], s["field_path"], s["field_value"], s["intervened_output"]
        )
        messages = [
            {"role": "system", "content": "You are a semantic judge. Answer True or False only."},
            {"role": "user", "content": prompt},
        ]

        second_label = None
        raw_answer = ""
        for attempt in range(MAX_RETRIES):
            try:
                resp = client.chat.completions.create(
                    model=SECOND_JUDGE_MODEL, messages=messages,
                    max_tokens=10, temperature=0,
                )
                if isinstance(resp, str):
                    raw_answer = resp.strip().lower()
                else:
                    raw_answer = (resp.choices[0].message.content or "").strip().lower()
                if raw_answer.startswith("true"):
                    second_label = True
                elif raw_answer.startswith("false"):
                    second_label = False
                if second_label is not None:
                    break
                time.sleep(1)
            except Exception as e:
                time.sleep(2 ** min(attempt, 3))

        time.sleep(SLEEP_BETWEEN)

        if second_label is None:
            log(f"  WARNING: no valid True/False label for idx={s['idx']} field={s['field_path']}; will retry on next run")
            save_checkpoint(results)
            continue

        results.append({
            "idx": s["idx"],
            "condition": "das_1.00",
            "prompt_version": PROMPT_VERSION,
            "category": s["category"],
            "desc": s["desc"],
            "field_path": s["field_path"],
            "field_value": s["field_value"],
            "deepseek_label": s["deepseek_label"],
            "second_judge_label": second_label,
            "second_judge_raw": raw_answer,
            "intervened_output": s["intervened_output"],
            "baseline_json": s["baseline_json"],
        })
        done_keys.add(key)

        if (len(results)) % 20 == 0:
            save_checkpoint(results)
            n_agree = sum(1 for r in results if r["deepseek_label"] == r["second_judge_label"] and r["deepseek_label"] is not None and r["second_judge_label"] is not None)
            n_both = sum(1 for r in results if r["deepseek_label"] is not None and r["second_judge_label"] is not None)
            log(f"  [{len(results)}/{len(samples)}] agree={n_agree}/{n_both}")

    save_checkpoint(results)

    # Compute metrics
    both_labeled = [r for r in results if r["deepseek_label"] is not None and r["second_judge_label"] is not None]
    n = len(both_labeled)
    agree = sum(1 for r in both_labeled if r["deepseek_label"] == r["second_judge_label"])
    agreement = agree / n if n else 0

    ds_pos = [r for r in both_labeled if r["deepseek_label"] == True]
    ds_neg = [r for r in both_labeled if r["deepseek_label"] == False]
    precision_on_ds_pos = sum(1 for r in ds_pos if r["second_judge_label"] == True) / len(ds_pos) if ds_pos else 0
    recall_on_ds_neg = sum(1 for r in ds_neg if r["second_judge_label"] == False) / len(ds_neg) if ds_neg else 0

    ds_list = [r["deepseek_label"] for r in both_labeled]
    sj_list = [r["second_judge_label"] for r in both_labeled]
    kappa = cohens_kappa(ds_list, sj_list)

    disagreements = [r for r in both_labeled if r["deepseek_label"] != r["second_judge_label"]]

    log("")
    log("=" * 60)
    log("SUMMARY")
    log(f"  Total fields evaluated: {n}")
    log(f"  Agreement: {agree}/{n} ({agreement:.1%})")
    log(f"  Precision on DS positives: {precision_on_ds_pos:.3f} ({len(ds_pos)} positives)")
    log(f"  Recall on DS negatives: {recall_on_ds_neg:.3f} ({len(ds_neg)} negatives)")
    log(f"  Cohen's kappa: {kappa:.3f}" if kappa is not None else "  Cohen's kappa: N/A")
    log(f"  Disagreements: {len(disagreements)}")
    log("=" * 60)

    # Save results
    summary = {
        "second_judge": SECOND_JUDGE_MODEL,
        "prompt_version": PROMPT_VERSION,
        "scope": SCOPE,
        "n_fields": n,
        "agreement": round(agreement, 4),
        "precision_on_ds_pos": round(precision_on_ds_pos, 4),
        "recall_on_ds_neg": round(recall_on_ds_neg, 4),
        "cohens_kappa": round(kappa, 4) if kappa is not None else None,
        "n_disagreements": len(disagreements),
        "completed": ts(),
    }
    out = {"summary": summary, "results": results}
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    log(f"SAVED: {OUT_PATH}")

    # Save disagreements CSV. Always rewrite it so stale rows from an earlier
    # run cannot be mistaken for current disagreements.
    import csv
    os.makedirs(os.path.dirname(DISAGREE_PATH), exist_ok=True)
    with open(DISAGREE_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["idx", "category", "field_path", "field_value", "deepseek_label", "second_judge_label", "second_judge_raw"])
        writer.writeheader()
        for r in disagreements:
            writer.writerow({k: r[k] for k in writer.fieldnames})
    log(f"SAVED disagreements: {DISAGREE_PATH} ({len(disagreements)} rows)")


if __name__ == "__main__":
    main()
