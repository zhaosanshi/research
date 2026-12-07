"""
statistical_tests.py — Wilson CI, Fisher exact, and AUROC bootstrap CI.

Computes all statistical tests referenced in the paper.
No external dependencies beyond Python stdlib + numpy.

Usage:
  python3 scripts/statistical_tests.py
"""

import json
import os
import math
import random
from datetime import datetime

SCRIPT_DIR = os.path.dirname(__file__)
V12 = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
OUT_PATH = os.path.join(V12, "results", "statistical_tests.json")


def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0, 0, 0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (round(p, 4), round(max(0, center - half), 4), round(min(1, center + half), 4))


def fisher_exact_2x2(a, b, c, d):
    """Two-sided Fisher exact test. Returns p-value (sum of tables as or more extreme)."""
    n = a + b + c + d
    def log_fact(x):
        return sum(math.log(i) for i in range(1, x + 1))
    log_p_obs = (log_fact(a+b) + log_fact(c+d) + log_fact(a+c) + log_fact(b+d)
                 - log_fact(n) - log_fact(a) - log_fact(b) - log_fact(c) - log_fact(d))
    p_total = 0.0
    for aa in range(min(a+b, a+c) + 1):
        bb = (a + b) - aa
        cc = (a + c) - aa
        dd = n - aa - bb - cc
        if bb < 0 or cc < 0 or dd < 0:
            continue
        log_p = (log_fact(a+b) + log_fact(c+d) + log_fact(a+c) + log_fact(b+d)
                 - log_fact(n) - log_fact(aa) - log_fact(bb) - log_fact(cc) - log_fact(dd))
        if log_p <= log_p_obs + 1e-10:
            p_total += math.exp(log_p)
    return min(p_total, 1.0)


def roc_auc(labels, scores):
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def bootstrap_auroc_ci(labels, scores, n_boot=2000, alpha=0.05):
    random.seed(42)
    n = len(labels)
    aucs = []
    for _ in range(n_boot):
        idx = [random.randint(0, n - 1) for _ in range(n)]
        bl = [labels[i] for i in idx]
        bs = [scores[i] for i in idx]
        a = roc_auc(bl, bs)
        if a is not None:
            aucs.append(a)
    if not aucs:
        return None, None
    aucs.sort()
    lo = aucs[int(len(aucs) * alpha / 2)]
    hi = aucs[int(len(aucs) * (1 - alpha / 2))]
    return round(lo, 4), round(hi, 4)


def main():
    log("=" * 60)
    log("Statistical Tests")
    log("=" * 60)

    results = {}

    # Wilson CIs
    log("\n--- Wilson CIs ---")
    tests = [
        ("SDR_qwen3_L23", 96, 96),
        ("SDR_mistral_L17", 96, 96),
        ("SDR_llama_L16", 94, 94),
        ("CP_alpha1.0", 418, 424),
        ("CP_roundtrip", 407, 424),
        ("XML_qwen3", 58, 96),
        ("XML_mistral_1.5", 66, 96),
        ("XML_mistral_1.0", 42, 96),
        ("toolcall_SDR", 96, 96),
        ("positive_audit", 96, 96),
    ]
    for name, k, n in tests:
        p, lo, hi = wilson_ci(k, n)
        results[f"wilson_{name}"] = {"k": k, "n": n, "p": p, "ci_lo": lo, "ci_hi": hi}
        log(f"  {name}: {k}/{n} = {p:.3f} [{lo:.3f}, {hi:.3f}]")

    # Fisher exact tests
    log("\n--- Fisher Exact ---")
    fisher_tests = [
        ("XML_qwen3_DAS_vs_random", 58, 96 - 58, 0, 96),
        ("XML_mistral_1.5_DAS_vs_random", 66, 96 - 66, 0, 96),
        ("toolcall_DAS_vs_random", 0, 96, 96, 0),
    ]
    for name, a, b, c, d in fisher_tests:
        p = fisher_exact_2x2(a, b, c, d)
        results[f"fisher_{name}"] = {"table": [a, b, c, d], "p": round(p, 6)}
        log(f"  {name}: p = {p:.6f}")

    # AUROC bootstrap CI (load probe data if available)
    probe_file = os.path.join(V12, "results", "format_failure_probe_qwen3-8b_L23.json")
    if os.path.exists(probe_file):
        log("\n--- AUROC Bootstrap CI ---")
        with open(probe_file) as f:
            probe = json.load(f)
        labels = [1 if r["parse_ok"] else 0 for r in probe["rows"]]
        projections = [r["projection"] for r in probe["rows"]]
        logprobs = [r["logprob_brace"] for r in probe["rows"]]

        auc_proj = roc_auc(labels, projections)
        auc_proj_best = max(auc_proj, 1.0 - auc_proj) if auc_proj else None
        auc_lp = roc_auc(labels, logprobs)
        auc_lp_best = max(auc_lp, 1.0 - auc_lp) if auc_lp else None

        # Bootstrap on best-orientation (flip scores if needed so AUC >= 0.5)
        neg_proj = [-p for p in projections]
        best_proj = neg_proj if (1.0 - auc_proj) > auc_proj else projections
        lo_p, hi_p = bootstrap_auroc_ci(labels, best_proj)
        neg_lp = [-p for p in logprobs]
        best_lp = neg_lp if (1.0 - auc_lp) > auc_lp else logprobs
        lo_l, hi_l = bootstrap_auroc_ci(labels, best_lp)

        results["auroc_projection"] = {"auc": round(auc_proj_best, 4), "ci_lo": lo_p, "ci_hi": hi_p}
        results["auroc_logprob"] = {"auc": round(auc_lp_best, 4), "ci_lo": lo_l, "ci_hi": hi_l}
        log(f"  Projection AUROC: {auc_proj_best:.3f} [{lo_p}, {hi_p}]")
        log(f"  Logprob AUROC: {auc_lp_best:.3f} [{lo_l}, {hi_l}]")

        # Paired bootstrap difference CI
        random.seed(42)
        n_samples = len(labels)
        diffs = []
        for _ in range(2000):
            idx = [random.randint(0, n_samples - 1) for _ in range(n_samples)]
            bl = [labels[i] for i in idx]
            bp = [best_proj[i] for i in idx]
            blp = [best_lp[i] for i in idx]
            a1 = roc_auc(bl, bp)
            a2 = roc_auc(bl, blp)
            if a1 is not None and a2 is not None:
                diffs.append(a1 - a2)
        if diffs:
            diffs.sort()
            diff_lo = diffs[int(len(diffs) * 0.025)]
            diff_hi = diffs[int(len(diffs) * 0.975)]
            diff_mean = sum(diffs) / len(diffs)
            results["auroc_difference"] = {
                "point": round(auc_proj_best - auc_lp_best, 4),
                "bootstrap_mean": round(diff_mean, 4),
                "ci_lo": round(diff_lo, 4),
                "ci_hi": round(diff_hi, 4),
            }
            log(f"  AUROC difference (proj minus logprob): {auc_proj_best - auc_lp_best:.3f} [{diff_lo:.4f}, {diff_hi:.4f}]")
    else:
        log("  Probe file not found, skipping AUROC bootstrap.")

    results["completed"] = ts()
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    log(f"\nSAVED: {OUT_PATH}")


if __name__ == "__main__":
    main()
