"""
geometric_analysis.py — Cosine similarity and principal angles between learned DAS directions.

Compares:
  1. JSON→prose vs JSON→XML directions (same model, same layer)
  2. Cross-seed directions (s42 vs s43 vs s44)
  3. Random baseline distribution (1000 Haar-random pairs)

No model loading needed — only reads rotation matrices from checkpoints.

Usage (inside pytorch container, or locally if torch available):
  python3 <PROJECT_ROOT>/scripts/geometric_analysis.py

Or locally:
  python3 scripts/geometric_analysis.py --checkpoint-dir /path/to/checkpoints
"""

import json
import os
import sys
import torch
import numpy as np
from datetime import datetime

CKPT_DIR = os.environ.get("CKPT_DIR", "<PROJECT_ROOT>/checkpoints")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "geometric_analysis.json")


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def load_rotation(ckpt_path):
    """Load the rotation vector from a DAS checkpoint. Returns shape [hidden, rank]."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["intervenable_state"]
    for name, param in state.items():
        if "rotate_layer" in name and "weight" in name:
            w = param.float()
            w = w / w.norm()
            return w
    raise ValueError(f"No rotation found in {ckpt_path}")


def cosine_sim(w1, w2):
    """Cosine similarity between two rank-1 rotation vectors."""
    w1 = w1.flatten().float()
    w2 = w2.flatten().float()
    return abs(torch.dot(w1 / w1.norm(), w2 / w2.norm()).item())


def random_cosine_distribution(hidden_size, n_samples=1000):
    """Distribution of cosine similarities between random unit vectors."""
    cosines = []
    for _ in range(n_samples):
        v1 = torch.randn(hidden_size)
        v2 = torch.randn(hidden_size)
        v1 = v1 / v1.norm()
        v2 = v2 / v2.norm()
        cosines.append(abs(torch.dot(v1, v2).item()))
    return cosines


def main():
    global CKPT_DIR
    if "--checkpoint-dir" in sys.argv:
        idx = sys.argv.index("--checkpoint-dir")
        CKPT_DIR = sys.argv[idx + 1]

    log("=" * 60)
    log("Geometric Analysis: DAS Direction Cosine Similarities")
    log(f"  Checkpoint dir: {CKPT_DIR}")
    log("=" * 60)

    results = {}

    # --- Qwen3-8B L23 ---
    log("\n--- Qwen3-8B L23 ---")
    qwen_prose_s42 = os.path.join(CKPT_DIR, "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_final.pt")
    qwen_xml = os.path.join(CKPT_DIR, "v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_base-json_source-xml_final.pt")

    if not os.path.exists(qwen_prose_s42):
        log(f"  SKIP: {qwen_prose_s42} not found")
    elif not os.path.exists(qwen_xml):
        log(f"  SKIP: {qwen_xml} not found")
    else:
        w_qwen_prose_42 = load_rotation(qwen_prose_s42)
        w_qwen_xml = load_rotation(qwen_xml)
        hidden_qwen = w_qwen_prose_42.shape[0]
        log(f"  Hidden size: {hidden_qwen}")

        cos_prose_xml = cosine_sim(w_qwen_prose_42, w_qwen_xml)
        log(f"  JSON→prose vs JSON→XML cosine: {cos_prose_xml:.4f}")
        results["qwen3_prose_vs_xml"] = cos_prose_xml

        # Cross-seed
        qwen_prose_s43 = os.path.join(CKPT_DIR, "v4_multistep_qwen3-8b_L23_r1_T8_e10_s43_final.pt")
        qwen_prose_s44 = os.path.join(CKPT_DIR, "v4_multistep_qwen3-8b_L23_r1_T8_e10_s44_final.pt")
        if os.path.exists(qwen_prose_s43) and os.path.exists(qwen_prose_s44):
            w_qwen_43 = load_rotation(qwen_prose_s43)
            w_qwen_44 = load_rotation(qwen_prose_s44)
            cos_42_43 = cosine_sim(w_qwen_prose_42, w_qwen_43)
            cos_42_44 = cosine_sim(w_qwen_prose_42, w_qwen_44)
            cos_43_44 = cosine_sim(w_qwen_43, w_qwen_44)
            log(f"  Seed 42-43 cosine: {cos_42_43:.4f}")
            log(f"  Seed 42-44 cosine: {cos_42_44:.4f}")
            log(f"  Seed 43-44 cosine: {cos_43_44:.4f}")
            results["qwen3_seed_cosines"] = {"42_43": cos_42_43, "42_44": cos_42_44, "43_44": cos_43_44}
        else:
            log("  Qwen3 multi-seed checkpoints not found, skipping cross-seed.")

        # Random baseline for Qwen
        random_cosines_qwen = random_cosine_distribution(hidden_qwen, 1000)
        results["random_baseline_qwen3"] = {
            "hidden": hidden_qwen,
            "mean": float(np.mean(random_cosines_qwen)),
            "std": float(np.std(random_cosines_qwen)),
            "p95": float(np.percentile(random_cosines_qwen, 95)),
            "p99": float(np.percentile(random_cosines_qwen, 99)),
        }
        log(f"  Random baseline: mean={results['random_baseline_qwen3']['mean']:.4f}, p95={results['random_baseline_qwen3']['p95']:.4f}, p99={results['random_baseline_qwen3']['p99']:.4f}")

    # --- Mistral-7B L17 ---
    log("\n--- Mistral-7B L17 ---")
    mistral_prose = os.path.join(CKPT_DIR, "v4_multistep_mistral-7b_L17_r1_T8_e10_s42_final.pt")
    mistral_xml = os.path.join(CKPT_DIR, "v4_multistep_mistral-7b_L17_r1_T32_e20_s42_base-json_source-xml_final.pt")

    if not os.path.exists(mistral_prose):
        log(f"  SKIP: {mistral_prose} not found")
    elif not os.path.exists(mistral_xml):
        log(f"  SKIP: {mistral_xml} not found")
    else:
        w_mistral_prose = load_rotation(mistral_prose)
        w_mistral_xml = load_rotation(mistral_xml)
        hidden_mistral = w_mistral_prose.shape[0]

        cos_mistral_prose_xml = cosine_sim(w_mistral_prose, w_mistral_xml)
        log(f"  JSON→prose vs JSON→XML cosine: {cos_mistral_prose_xml:.4f}")
        results["mistral_prose_vs_xml"] = cos_mistral_prose_xml

        # Mistral cross-seed
        mistral_s43 = os.path.join(CKPT_DIR, "v4_multistep_mistral-7b_L17_r1_T8_e10_s43_final.pt")
        mistral_s44 = os.path.join(CKPT_DIR, "v4_multistep_mistral-7b_L17_r1_T8_e10_s44_final.pt")
        if os.path.exists(mistral_s43) and os.path.exists(mistral_s44):
            w_m43 = load_rotation(mistral_s43)
            w_m44 = load_rotation(mistral_s44)
            cos_m42_43 = cosine_sim(w_mistral_prose, w_m43)
            cos_m42_44 = cosine_sim(w_mistral_prose, w_m44)
            cos_m43_44 = cosine_sim(w_m43, w_m44)
            log(f"  Seed 42-43 cosine: {cos_m42_43:.4f}")
            log(f"  Seed 42-44 cosine: {cos_m42_44:.4f}")
            log(f"  Seed 43-44 cosine: {cos_m43_44:.4f}")
            results["mistral_seed_cosines"] = {"42_43": cos_m42_43, "42_44": cos_m42_44, "43_44": cos_m43_44}
        else:
            log("  Mistral multi-seed checkpoints not found, skipping cross-seed.")

        # Random baseline for Mistral
        random_cosines_mistral = random_cosine_distribution(hidden_mistral, 1000)
        results["random_baseline_mistral"] = {
            "hidden": hidden_mistral,
            "mean": float(np.mean(random_cosines_mistral)),
            "std": float(np.std(random_cosines_mistral)),
            "p95": float(np.percentile(random_cosines_mistral, 95)),
            "p99": float(np.percentile(random_cosines_mistral, 99)),
        }
        log(f"  Random baseline: mean={results['random_baseline_mistral']['mean']:.4f}, p95={results['random_baseline_mistral']['p95']:.4f}, p99={results['random_baseline_mistral']['p99']:.4f}")

    # --- Llama-3.1-8B L16 ---
    log("\n--- Llama-3.1-8B L16 ---")
    llama_prose = os.path.join(CKPT_DIR, "v4_multistep_llama3.1-8b_L16_r1_T8_e10_s42_final.pt")
    llama_xml = os.path.join(CKPT_DIR, "v4_multistep_llama3.1-8b_L16_r1_T8_e10_s42_base-json_source-xml_final.pt")

    if not os.path.exists(llama_prose):
        log(f"  SKIP: {llama_prose} not found")
    elif not os.path.exists(llama_xml):
        log(f"  SKIP: {llama_xml} not found")
    else:
        w_llama_prose = load_rotation(llama_prose)
        w_llama_xml = load_rotation(llama_xml)
        hidden_llama = w_llama_prose.shape[0]

        cos_llama_prose_xml = cosine_sim(w_llama_prose, w_llama_xml)
        log(f"  JSON→prose vs JSON→XML cosine: {cos_llama_prose_xml:.4f}")
        results["llama_prose_vs_xml"] = cos_llama_prose_xml

        # Llama cross-seed
        llama_s43 = os.path.join(CKPT_DIR, "v4_multistep_llama3.1-8b_L16_r1_T8_e10_s43_final.pt")
        llama_s44 = os.path.join(CKPT_DIR, "v4_multistep_llama3.1-8b_L16_r1_T8_e10_s44_final.pt")
        if os.path.exists(llama_s43) and os.path.exists(llama_s44):
            w_l43 = load_rotation(llama_s43)
            w_l44 = load_rotation(llama_s44)
            cos_l42_43 = cosine_sim(w_llama_prose, w_l43)
            cos_l42_44 = cosine_sim(w_llama_prose, w_l44)
            cos_l43_44 = cosine_sim(w_l43, w_l44)
            log(f"  Seed 42-43 cosine: {cos_l42_43:.4f}")
            log(f"  Seed 42-44 cosine: {cos_l42_44:.4f}")
            log(f"  Seed 43-44 cosine: {cos_l43_44:.4f}")
            results["llama_seed_cosines"] = {"42_43": cos_l42_43, "42_44": cos_l42_44, "43_44": cos_l43_44}
        else:
            log("  Llama multi-seed checkpoints not found, skipping cross-seed.")

        # Random baseline for Llama
        random_cosines_llama = random_cosine_distribution(hidden_llama, 1000)
        results["random_baseline_llama"] = {
            "hidden": hidden_llama,
            "mean": float(np.mean(random_cosines_llama)),
            "std": float(np.std(random_cosines_llama)),
            "p95": float(np.percentile(random_cosines_llama, 95)),
            "p99": float(np.percentile(random_cosines_llama, 99)),
        }
        log(f"  Random baseline: mean={results['random_baseline_llama']['mean']:.4f}, p95={results['random_baseline_llama']['p95']:.4f}, p99={results['random_baseline_llama']['p99']:.4f}")

    # --- Summary ---
    log("\n" + "=" * 60)
    log("SUMMARY")
    import math
    for model in ["qwen3", "mistral", "llama"]:
        key_pv = f"{model}_prose_vs_xml"
        key_rb = f"random_baseline_{model}"
        if key_pv in results and key_rb in results:
            cos_val = results[key_pv]
            angle = math.degrees(math.acos(min(cos_val, 1.0)))
            rb = results[key_rb]
            above_p99 = cos_val > rb["p99"]
            log(f"  {model} JSON→prose vs JSON→XML: cosine={cos_val:.4f}, angle={angle:.1f} deg")
            log(f"    random baseline: mean={rb['mean']:.4f}, p99={rb['p99']:.4f}")
            log(f"    above random p99? {'YES' if above_p99 else 'NO'}")
            results[f"{model}_angle_deg"] = angle
            results[f"{model}_above_p99"] = above_p99
        key_sc = f"{model}_seed_cosines" if model == "qwen3" else f"{model}_seed_cosines"
        if key_sc in results:
            seed_cos = results[key_sc]
            log(f"  {model} cross-seed cosine range: {min(seed_cos.values()):.4f} - {max(seed_cos.values()):.4f}")
    log("=" * 60)

    # Save
    results["completed"] = ts()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    log(f"SAVED: {OUT_PATH}")


if __name__ == "__main__":
    main()
