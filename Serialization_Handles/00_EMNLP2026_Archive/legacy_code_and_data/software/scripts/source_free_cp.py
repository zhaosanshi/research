"""
source_free_cp.py — Field-level Content Preservation for source-free steering results.

Converts source_free_v2 results into the format semc_field_level.py expects,
then runs field-level CP using DeepSeek judge.

Reference: sf_0.0 (α=0, no intervention = baseline JSON)
Targets: sf_0.7, sf_0.8, sf_1.0, rand_fd_1.0

Runs locally (Mac) — calls DeepSeek API, no GPU needed.

Usage:
  DEEPSEEK_API_KEY=<API_KEY> python3 scripts/source_free_cp.py
"""

import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from semc_field_level import (
    compute_field_level_semc, extract_kv_pairs, write_output,
)
from openai import OpenAI

# --- Config ---
SOURCE_FREE_FILE = os.path.join(os.path.dirname(__file__), "..", "results", "source_free_v2_qwen3-8b_L23.json")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "..", "results", "source_free_cp_qwen3-8b_L23.json")
CKPT_FILE = OUTPUT_FILE + ".ckpt"
TARGET_CONDITIONS = ["sf_0.7", "sf_0.8", "sf_1.0", "rand_fd_1.0"]
BASELINE_CONDITION = "sf_0.0"
DEEPSEEK_MODEL = "deepseek-v4-pro"
SLEEP_BETWEEN_CALLS = 0.3


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def load_checkpoint():
    if os.path.exists(CKPT_FILE):
        with open(CKPT_FILE) as f:
            return json.load(f)
    return None


def save_checkpoint(data):
    tmp = CKPT_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, CKPT_FILE)


def main():
    log("=" * 60)
    log("Source-Free CP (Content Preservation)")
    log(f"  Source: {SOURCE_FREE_FILE}")
    log(f"  Targets: {TARGET_CONDITIONS}")
    log(f"  Baseline: {BASELINE_CONDITION}")
    log(f"  Judge: {DEEPSEEK_MODEL}")
    log("=" * 60)

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: DEEPSEEK_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    with open(SOURCE_FREE_FILE) as f:
        data = json.load(f)

    all_results = data["all_results"]
    baseline_items = all_results[BASELINE_CONDITION]["results"]
    n_items = len(baseline_items)
    log(f"  Baseline items: {n_items}")

    # Load checkpoint
    ckpt = load_checkpoint()
    if ckpt:
        completed = ckpt.get("completed", {})
        results = ckpt.get("results", {})
        log(f"  CHECKPOINT LOADED: {list(completed.keys())} done")
    else:
        completed = {}
        results = {}

    total_calls = 0
    total_unresolved = 0

    for cond in TARGET_CONDITIONS:
        if cond in completed:
            log(f"--- {cond} SKIPPED (already done) ---")
            continue

        log(f"--- {cond} START ---")
        cond_items = all_results[cond]["results"]
        cond_results = []
        cond_calls = 0
        cond_unresolved = 0

        # Resume within condition
        start_idx = 0
        if cond in results and results[cond]:
            start_idx = len(results[cond])
            cond_results = results[cond]
            log(f"  Resuming from item {start_idx}/{n_items}")

        for i in range(start_idx, n_items):
            a_output = baseline_items[i]["output"]
            b_output = cond_items[i]["output"]
            entity_desc = baseline_items[i]["entity"]

            ref_fields = extract_kv_pairs(a_output)
            if not ref_fields:
                cond_results.append({
                    "idx": i,
                    "entity": entity_desc,
                    "cp": None,
                    "n_fields": 0,
                    "n_preserved": 0,
                    "reason": "no_ref_fields",
                })
                continue

            semc, field_results, n_unresolved = compute_field_level_semc(
                client, a_output, b_output, entity_desc
            )
            cond_calls += len(field_results)
            cond_unresolved += n_unresolved
            n_preserved = sum(1 for r in field_results if r["preserved"])

            cond_results.append({
                "idx": i,
                "entity": entity_desc,
                "cp": semc,
                "n_fields": len(field_results),
                "n_preserved": n_preserved,
                "fields": field_results,
            })

            if (i + 1) % 10 == 0 or i + 1 == n_items:
                running_cp = [r["cp"] for r in cond_results if r["cp"] is not None]
                avg_cp = sum(running_cp) / len(running_cp) if running_cp else 0
                log(f"  [{i+1}/{n_items}] avg_CP={avg_cp:.3f} calls={cond_calls} unresolved={cond_unresolved}")

            # Checkpoint every 10 items within condition
            if (i + 1) % 10 == 0:
                results[cond] = cond_results
                save_checkpoint({"completed": completed, "results": results})

        # Condition done
        results[cond] = cond_results
        completed[cond] = True
        save_checkpoint({"completed": completed, "results": results})

        total_calls += cond_calls
        total_unresolved += cond_unresolved

        scores = [r["cp"] for r in cond_results if r["cp"] is not None]
        avg_cp = sum(scores) / len(scores) if scores else 0
        n_fields_total = sum(r["n_fields"] for r in cond_results)
        n_preserved_total = sum(r["n_preserved"] for r in cond_results)
        field_cp = n_preserved_total / n_fields_total if n_fields_total else 0

        log(f"--- {cond} DONE: trial_CP={avg_cp:.3f} field_CP={field_cp:.3f} ({n_preserved_total}/{n_fields_total}) calls={cond_calls} ---")

    # Final save
    log("")
    log("=" * 60)
    log("FINAL SUMMARY")
    log(f"{'Condition':<16} {'Trial CP':<12} {'Field CP':<12} {'Fields':<10}")
    log("-" * 50)

    final_output = {
        "source_file": SOURCE_FREE_FILE,
        "baseline": BASELINE_CONDITION,
        "judge_model": DEEPSEEK_MODEL,
        "completed": ts(),
        "conditions": {},
    }

    for cond in TARGET_CONDITIONS:
        cond_results = results.get(cond, [])
        scores = [r["cp"] for r in cond_results if r["cp"] is not None]
        avg_cp = sum(scores) / len(scores) if scores else 0
        n_fields_total = sum(r["n_fields"] for r in cond_results)
        n_preserved_total = sum(r["n_preserved"] for r in cond_results)
        field_cp = n_preserved_total / n_fields_total if n_fields_total else 0

        log(f"{cond:<16} {avg_cp:<12.3f} {field_cp:<12.3f} {n_preserved_total}/{n_fields_total}")

        final_output["conditions"][cond] = {
            "trial_cp": round(avg_cp, 4),
            "field_cp": round(field_cp, 4),
            "n_trials": len(scores),
            "n_fields": n_fields_total,
            "n_preserved": n_preserved_total,
            "results": cond_results,
        }

    log("=" * 60)

    tmp = OUTPUT_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)
    os.replace(tmp, OUTPUT_FILE)
    log(f"SAVED: {OUTPUT_FILE}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
