"""
entity_held_out_audit.py — Entity-level held-out layer-selection audit.

Splits the 24 eval entities into dev (12) and test (12), balanced by category.
Uses dev entities to select the peak layer, reports test SDR at the frozen layer.

This complements the prompt-paraphrase held-out audit (S5/S6 vs S7/S8) by
holding out entities rather than prompt wordings.

Runs locally — reads existing result files, no GPU needed.

Usage:
  python3 scripts/entity_held_out_audit.py
"""

import json
import os
import re
import argparse
from datetime import datetime
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(__file__)
V12_RESULTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "results"))
DEFAULT_RESULTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "v11", "results"))

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR,
                    help="Directory containing full layer-profile result JSON files.")
parser.add_argument("--out-path", default=os.path.join(V12_RESULTS_DIR, "entity_held_out_audit.json"))
args = parser.parse_args()

RESULTS_DIR = args.results_dir
OUT_PATH = args.out_path

MODELS = {
    "qwen3-8b": {"prefix": "v4_multistep_qwen3-8b"},
    "mistral-7b": {"prefix": "v4_multistep_mistral-7b"},
    "llama3.1-8b": {"prefix": "v4_multistep_llama3.1-8b"},
}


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


def find_result_files(model_prefix):
    files = {}
    # Restrict to the main JSON->prose profile: rank=1, T=8, epochs=10, seed=42.
    # This avoids accidentally reading XML-transfer, eval-only, multiseed, or rank-ablation files.
    pat = re.compile(rf"^{re.escape(model_prefix)}_L(\d+)_r1_T8_e10_s42_results\.json$")
    for f in os.listdir(RESULTS_DIR):
        m = pat.match(f)
        if not m:
            continue
        layer = int(m.group(1))
        files[layer] = os.path.join(RESULTS_DIR, f)
    return files


def split_entities_by_category(evals):
    """Split 24 eval entities into dev (12) and test (12), balanced by category."""
    by_cat = defaultdict(list)
    for ev in evals:
        by_cat[ev["category"]].append(ev)

    dev_descs = set()
    test_descs = set()

    for cat, items in sorted(by_cat.items()):
        descs = sorted(set(ev["desc"] for ev in items))
        mid = len(descs) // 2
        for d in descs[:mid]:
            dev_descs.add(d)
        for d in descs[mid:]:
            test_descs.add(d)

    return dev_descs, test_descs


def compute_sdr_subset(evals, entity_set):
    subset = [e for e in evals if e["desc"] in entity_set]
    if not subset:
        return None, 0
    a_ok = [e for e in subset if is_json(e["A_no_intervention"]["output"])]
    if not a_ok:
        return None, 0
    b_broken = sum(1 for e in a_ok if not is_json(e["B_das_continuous"]["output"]))
    return b_broken / len(a_ok), len(a_ok)


def main():
    log("=" * 60)
    log("Entity-Level Held-Out Layer-Selection Audit")
    log(f"Results dir: {RESULTS_DIR}")
    log("=" * 60)

    all_results = {}

    for model_name, cfg in MODELS.items():
        log(f"\n--- {model_name} ---")
        files = find_result_files(cfg["prefix"])
        if not files:
            log(f"  No result files found for {model_name}")
            continue
        log(f"  Found {len(files)} layer files: L{min(files.keys())}..L{max(files.keys())}")

        # Use the first available file to determine entity split
        first_file = files[min(files.keys())]
        with open(first_file) as f:
            data = json.load(f)
        evals = data["evaluations"]
        dev_descs, test_descs = split_entities_by_category(evals)
        log(f"  Dev entities: {len(dev_descs)}, Test entities: {len(test_descs)}")

        dev_scores = {}
        test_scores = {}

        for layer in sorted(files.keys()):
            with open(files[layer]) as f:
                data = json.load(f)
            evals = data["evaluations"]

            dev_sdr, dev_n = compute_sdr_subset(evals, dev_descs)
            test_sdr, test_n = compute_sdr_subset(evals, test_descs)

            if dev_sdr is not None:
                dev_scores[layer] = (dev_sdr, dev_n)
            if test_sdr is not None:
                test_scores[layer] = (test_sdr, test_n)

        if not dev_scores:
            log("  No valid dev scores")
            continue

        # Plateau-based selection on dev
        sorted_layers = sorted(dev_scores.keys())
        best_plateau = []
        current_plateau = []
        for layer in sorted_layers:
            sdr, _ = dev_scores[layer]
            if sdr >= 1.0:
                current_plateau.append(layer)
            else:
                if len(current_plateau) > len(best_plateau):
                    best_plateau = current_plateau[:]
                current_plateau = []
        if len(current_plateau) > len(best_plateau):
            best_plateau = current_plateau[:]

        if best_plateau:
            selected = best_plateau[(len(best_plateau) - 1) // 2]
        else:
            selected = max(dev_scores, key=lambda l: dev_scores[l][0])

        dev_sel_sdr, dev_sel_n = dev_scores[selected]
        test_sel_sdr, test_sel_n = test_scores.get(selected, (None, 0))

        # Random control at selected layer
        with open(files[selected]) as f:
            data = json.load(f)
        evals = data["evaluations"]
        test_subset = [e for e in evals if e["desc"] in test_descs]
        a_ok = [e for e in test_subset if is_json(e["A_no_intervention"]["output"])]
        rand_broken = sum(1 for e in a_ok if not is_json(e.get("C_random_continuous", {}).get("output", "{}")))
        rand_sdr = rand_broken / len(a_ok) if a_ok else 0

        log(f"  Dev plateau: L{best_plateau[0]}--L{best_plateau[-1]} ({len(best_plateau)} layers)" if best_plateau else "  No 100% plateau")
        log(f"  Selected: L{selected}")
        log(f"  Dev SDR: {dev_sel_sdr*100:.1f}% (n={dev_sel_n})")
        log(f"  Test SDR: {test_sel_sdr*100:.1f}% (n={test_sel_n})" if test_sel_sdr is not None else "  Test SDR: NO DATA")
        log(f"  Random (test): {rand_sdr*100:.1f}%")

        all_results[model_name] = {
            "dev_entities": len(dev_descs),
            "test_entities": len(test_descs),
            "dev_plateau": f"L{best_plateau[0]}--L{best_plateau[-1]}" if best_plateau else "none",
            "selected_layer": selected,
            "dev_sdr": round(dev_sel_sdr * 100, 1),
            "dev_n": dev_sel_n,
            "test_sdr": round(test_sel_sdr * 100, 1) if test_sel_sdr is not None else None,
            "test_n": test_sel_n,
            "test_random_sdr": round(rand_sdr * 100, 1),
        }

    # Summary
    log("\n" + "=" * 60)
    log("SUMMARY: Entity-held-out audit")
    log(f"{'Model':<15} {'Selected':<10} {'Dev SDR':<10} {'Test SDR':<10} {'Rand':<8}")
    log("-" * 53)
    for model, r in all_results.items():
        log(f"{model:<15} L{r['selected_layer']:<8} {r['dev_sdr']}%{'':<5} {r['test_sdr']}%{'':<5} {r['test_random_sdr']}%")
    log("=" * 60)

    # Save
    with open(OUT_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    log(f"SAVED: {OUT_PATH}")


if __name__ == "__main__":
    main()
