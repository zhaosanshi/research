"""
held_out_layer_audit.py — Dev/test split layer selection audit.

Split eval prompts into dev (S5, S6) and test (S7, S8).
Use dev to select peak layer, report test SDR at that frozen layer.
This eliminates the "post-hoc peak selection" reviewer concern.

Runs locally — reads existing result files, no GPU needed.
"""

import json
import os
import glob
from datetime import datetime

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

MODELS = {
    "qwen3-8b": {
        "pattern": "v4_multistep_qwen3-8b_L*_r1_T8_e10_s42_*results.json",
        "layers": list(range(8, 36)),
    },
    "mistral-7b": {
        "pattern": "v4_multistep_mistral-7b_L*_r1_T8_e10_s42_results.json",
        "layers": list(range(7, 32)),
    },
    "llama3.1-8b": {
        "pattern": "v4_multistep_llama3.1-8b_L*_r1_T8_e10_s42_*results.json",
        "layers": list(range(7, 32)),
    },
}

DEV_PROMPTS = {"S5", "S6"}
TEST_PROMPTS = {"S7", "S8"}


def compute_sdr(evals, prompt_set):
    """Compute SDR on subset of evals filtered by system_prompt."""
    subset = [e for e in evals if e["system_prompt"] in prompt_set]
    if not subset:
        return None, 0
    # A compliant AND B not compliant
    a_compliant = [e for e in subset if e["A_no_intervention"]["sc"] == "raw_parseable"]
    if not a_compliant:
        return None, 0
    b_broken = sum(1 for e in a_compliant if e["B_das_continuous"]["sc"] != "raw_parseable")
    return b_broken / len(a_compliant), len(a_compliant)


def compute_sdr_raw_parse(evals, prompt_set):
    """Compute SDR using raw json.loads (stricter, matches paper definition)."""
    subset = [e for e in evals if e["system_prompt"] in prompt_set]
    if not subset:
        return None, 0

    def is_json(output):
        try:
            obj = json.loads((output or "").strip())
            return isinstance(obj, (dict, list))
        except:
            return False

    a_compliant = [e for e in subset if is_json(e["A_no_intervention"]["output"])]
    if not a_compliant:
        return None, 0
    b_broken = sum(1 for e in a_compliant if not is_json(e["B_das_continuous"]["output"]))
    return b_broken / len(a_compliant), len(a_compliant)


def find_result_files(model_name):
    """Find all layer result files for a model."""
    files = {}
    pattern_dir = RESULTS_DIR
    for f in os.listdir(pattern_dir):
        if not f.startswith(f"v4_multistep_{model_name}_L"):
            continue
        if not f.endswith("_results.json"):
            continue
        if "base-xml" in f or "source-xml" in f:
            continue
        # Extract layer number
        parts = f.split("_")
        for p in parts:
            if p.startswith("L") and p[1:].isdigit():
                layer = int(p[1:])
                # Prefer evalonly if exists, otherwise regular
                if layer not in files or "evalonly" in f:
                    files[layer] = os.path.join(pattern_dir, f)
                elif "evalonly" not in f and "evalonly" not in files[layer]:
                    files[layer] = os.path.join(pattern_dir, f)
                break
    return files


def main():
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Held-out Layer Selection Audit")
    print(f"  Dev prompts: {sorted(DEV_PROMPTS)}")
    print(f"  Test prompts: {sorted(TEST_PROMPTS)}")
    print("=" * 70)

    all_results = {}

    for model_name in ["qwen3-8b", "mistral-7b", "llama3.1-8b"]:
        print(f"\n--- {model_name} ---")
        files = find_result_files(model_name)
        print(f"  Found {len(files)} layer files: L{min(files.keys()) if files else '?'}..L{max(files.keys()) if files else '?'}")

        dev_scores = {}
        test_scores = {}

        for layer in sorted(files.keys()):
            with open(files[layer]) as f:
                data = json.load(f)
            evals = data["evaluations"]

            dev_sdr, dev_n = compute_sdr_raw_parse(evals, DEV_PROMPTS)
            test_sdr, test_n = compute_sdr_raw_parse(evals, TEST_PROMPTS)

            if dev_sdr is not None:
                dev_scores[layer] = (dev_sdr, dev_n)
            if test_sdr is not None:
                test_scores[layer] = (test_sdr, test_n)

        if not dev_scores:
            print("  No valid dev scores found!")
            continue

        # Plateau-based selection: find largest contiguous run of 100% SDR on dev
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

        # Select lower median of plateau
        if best_plateau:
            plateau_mid_idx = (len(best_plateau) - 1) // 2
            selected_layer = best_plateau[plateau_mid_idx]
        else:
            # Fallback: highest SDR layer
            selected_layer = max(dev_scores, key=lambda l: dev_scores[l][0])

        dev_sel_sdr, dev_sel_n = dev_scores[selected_layer]

        # Also record first-peak for diagnostics
        first_peak = max(dev_scores, key=lambda l: dev_scores[l][0])

        # Report test SDR at frozen selected layer
        if selected_layer in test_scores:
            test_sel_sdr, test_sel_n = test_scores[selected_layer]
        else:
            test_sel_sdr, test_sel_n = None, 0

        print(f"\n  Layer profile (dev S5/S6):")
        for layer in sorted(dev_scores.keys()):
            sdr, n = dev_scores[layer]
            markers = []
            if layer == selected_layer:
                markers.append("SELECTED")
            if layer in best_plateau:
                markers.append("plateau")
            marker = f" <-- {', '.join(markers)}" if markers else ""
            print(f"    L{layer:2d}: SDR={sdr*100:5.1f}% (n={n}){marker}")

        print(f"\n  Dev plateau: L{best_plateau[0]}--L{best_plateau[-1]} ({len(best_plateau)} layers at 100%)")
        print(f"  Selected (lower median): L{selected_layer} (SDR={dev_sel_sdr*100:.1f}%, n={dev_sel_n})")
        print(f"  Test SDR at L{selected_layer}: {test_sel_sdr*100:.1f}% (n={test_sel_n})" if test_sel_sdr is not None else f"  Test SDR at L{selected_layer}: NO DATA")

        # Also show test profile for context
        print(f"\n  Test (S7/S8) at nearby layers:")
        for layer in sorted(test_scores.keys()):
            if abs(layer - selected_layer) <= 3:
                sdr, n = test_scores[layer]
                marker = " <-- frozen" if layer == selected_layer else ""
                print(f"    L{layer:2d}: SDR={sdr*100:5.1f}% (n={n}){marker}")

        # Random control at selected layer
        with open(files[selected_layer]) as f:
            data = json.load(f)
        evals = data["evaluations"]
        test_subset = [e for e in evals if e["system_prompt"] in TEST_PROMPTS]

        def is_json(output):
            try:
                obj = json.loads((output or "").strip())
                return isinstance(obj, (dict, list))
            except:
                return False

        a_ok = [e for e in test_subset if is_json(e["A_no_intervention"]["output"])]
        rand_broken = sum(1 for e in a_ok if not is_json(e["C_random_continuous"]["output"]))
        rand_sdr = rand_broken / len(a_ok) if a_ok else 0

        print(f"  Random control (test): {rand_sdr*100:.1f}% (n={len(a_ok)})")

        all_results[model_name] = {
            "selection_rule": "lower_median_of_max_100%_plateau",
            "dev_plateau": f"L{best_plateau[0]}--L{best_plateau[-1]}",
            "dev_plateau_size": len(best_plateau),
            "selected_layer": selected_layer,
            "dev_sdr": round(dev_sel_sdr * 100, 1),
            "dev_n": dev_sel_n,
            "test_sdr": round(test_sel_sdr * 100, 1) if test_sel_sdr is not None else None,
            "test_n": test_sel_n,
            "test_random_sdr": round(rand_sdr * 100, 1),
            "dev_profile": {l: round(s * 100, 1) for l, (s, _) in dev_scores.items()},
            "test_profile": {l: round(s * 100, 1) for l, (s, _) in test_scores.items()},
        }

    # Save
    out_path = os.path.join(RESULTS_DIR, "held_out_layer_audit.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n{'='*70}")
    print(f"Saved: {out_path}")

    # Final summary
    print(f"\n{'='*70}")
    print("SUMMARY: Plateau-based layer selection, Test SDR")
    print(f"{'Model':<15} {'Plateau':<12} {'Selected':<10} {'Test SDR':<10} {'Rand':<8}")
    print("-" * 55)
    for model, r in all_results.items():
        print(f"{model:<15} {r['dev_plateau']:<12} L{r['selected_layer']:<8} {r['test_sdr']}%{'':<5} {r['test_random_sdr']}%")


if __name__ == "__main__":
    main()
