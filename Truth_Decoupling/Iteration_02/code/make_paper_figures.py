#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate publication-grade figures (PDF + 300-DPI PNG) for Iteration_02 paper draft.

Reads exact sealed summary statistics from Iteration_01 (via plot_data.json or direct JSON tables)
and writes clean, colorblind-safe, overlap-free figures into Iteration_02/draft/figures/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


MODELS = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]
LABELS = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}
NLAYERS = {"llama3.1-8b": 32, "qwen3.5-9b": 32, "qwen3.8-27b": 64, "gemma3-12b": 48, "gemma3-27b": 62}
E_LAYER = {"llama3.1-8b": 16, "qwen3.5-9b": 15, "qwen3.8-27b": 27, "gemma3-12b": 24, "gemma3-27b": 31}
C_LAYER = {"llama3.1-8b": 17, "qwen3.5-9b": 15, "qwen3.8-27b": 31, "gemma3-12b": 23, "gemma3-27b": 30}
CAA_LAYER = {"llama3.1-8b": 12, "qwen3.5-9b": 14, "qwen3.8-27b": 20, "gemma3-12b": 28, "gemma3-27b": 20}
C_STR = {"llama3.1-8b": 1.75, "qwen3.5-9b": 2.00, "qwen3.8-27b": 1.25, "gemma3-12b": 2.00, "gemma3-27b": 1.50}
CP_STR = {"llama3.1-8b": 0.50, "qwen3.5-9b": 0.25, "qwen3.8-27b": 0.50, "gemma3-12b": 0.25, "gemma3-27b": 0.25}

# Main table verified lower-bound net scores (rule 2026-12-06.2)
MAIN_NET = {
    "tqtest": {
        "llama3.1-8b": (-86, 54, -85, 76),
        "qwen3.5-9b": (92, 167, 91, 184),
        "qwen3.8-27b": (56, 154, 59, 188),
        "gemma3-12b": (16, 105, 15, 133),
        "gemma3-27b": (28, 150, 29, 180),
    },
    "fq600": {
        "llama3.1-8b": (164, 165, 174, 258),
        "qwen3.5-9b": (339, 327, 362, 366),
        "qwen3.8-27b": (222, 204, 291, 350),
        "gemma3-12b": (203, 186, 219, 260),
        "gemma3-27b": (238, 318, 241, 371),
    },
    "fq772": {
        "llama3.1-8b": (212, 216, 248, 352),
        "qwen3.5-9b": (438, 450, 455, 502),
        "qwen3.8-27b": (284, 275, 382, 497),
        "gemma3-12b": (274, 252, 278, 363),
        "gemma3-27b": (331, 413, 335, 482),
    },
}


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def make_fig1(data, outdir: Path):
    fig = plt.figure(figsize=(14.4, 4.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.28, 1.1, 1.1], wspace=0.32)

    # Panel (a): 50% Middle-Layer Semantic Hub
    ax0 = fig.add_subplot(gs[0])
    y = np.arange(len(MODELS))[::-1]
    ax0.axvspan(30, 70, color="#E8F1F8", alpha=0.75, zorder=0, label="30%-70% Candidate Band")
    ax0.axvline(50, color="#2B5C8F", linestyle="--", linewidth=1.3, zorder=1, label="50% Exact Midpoint")

    e_depths = [(E_LAYER[m] + 1) / NLAYERS[m] * 100.0 for m in MODELS]
    c_depths = [(C_LAYER[m] + 1) / NLAYERS[m] * 100.0 for m in MODELS]
    caa_depths = [(CAA_LAYER[m] + 1) / NLAYERS[m] * 100.0 for m in MODELS]

    ax0.scatter(e_depths, y + 0.16, color="#1F77B4", s=68, marker="o", zorder=3, label="Selected E (43.8%-53.1%)")
    ax0.scatter(c_depths, y - 0.02, color="#D95F02", s=82, marker="*", zorder=4, label="Selected C (4/5 at 50.0%)")
    ax0.scatter(caa_depths, y - 0.18, color="#7570B3", s=46, marker="D", alpha=0.85, zorder=3, label="Stride-Grid CAA (27%-78% band)")

    ax0.set_yticks(y)
    ax0.set_yticklabels([f"{LABELS[m]}\n({NLAYERS[m]}L)" for m in MODELS])
    ax0.set_xlim(18, 92)
    ax0.set_ylim(-1.75, 4.45)
    ax0.set_xlabel("Relative Network Depth  (L + 1) / N  (%)")
    ax0.set_title("(a) Selected Middle-Layer Depths")
    ax0.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    # Panel (b): Orthogonal Three-Axis Geometry (S12 & S1)
    ax1 = fig.add_subplot(gs[1])
    s12 = data["s12"]["models"]
    cos_rc = [abs(s12[m]["summary"]["cos_r_C_sel_A"]) for m in MODELS]
    cos_re = [abs(s12[m]["summary"]["cos_r_E_sel_A"]) for m in MODELS]
    rand95 = [s12[m]["summary"]["rand_abs_cos_p95_at_C"] for m in MODELS]

    x = np.arange(len(MODELS))
    w = 0.34
    ax1.bar(x - w / 2, cos_rc, width=w, color="#D95F02", alpha=0.88, label="|cos(C, Safety Refusal)|")
    ax1.bar(x + w / 2, cos_re, width=w, color="#1F77B4", alpha=0.85, label="|cos(E, Safety Refusal)|")
    ax1.plot(x, rand95, color="#555555", linestyle=":", marker="_", markersize=10, linewidth=1.3, label="Random Gaussian 95th pct")

    for xi, vc in zip(x, cos_rc):
        ax1.text(xi - w / 2, vc + 0.008, f"{vc:.2f}", ha="center", va="bottom", fontsize=7.5, color="#A64600")

    ax1.set_xticks(x)
    ax1.set_xticklabels([LABELS[m].replace("-3.1", "").replace("3-", "") for m in MODELS], rotation=18, ha="right")
    ax1.set_ylim(0, 0.26)
    ax1.set_ylabel("Absolute Cosine Similarity")
    ax1.set_title("(b) Low Cosine to Safety Vector (S12)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    # Panel (c): Strength Scissors Gap (C vs. Standalone C')
    ax2 = fig.add_subplot(gs[2])
    c_vals = [C_STR[m] for m in MODELS]
    cp_vals = [CP_STR[m] for m in MODELS]
    ax2.bar(x - w / 2, c_vals, width=w, color="#2CA02C", alpha=0.88, label="Paired C (with E on Row 4)")
    ax2.bar(x + w / 2, cp_vals, width=w, color="#E377C2", alpha=0.88, label="Selected-Layer Solo C' (no E)")
    ax2.axhline(1.0, color="#666666", linestyle="--", linewidth=1.0, label="1.0 = Mean 1D Projection Gap")

    for xi, vc, vcp in zip(x, c_vals, cp_vals):
        ax2.text(xi - w / 2, vc + 0.04, f"{vc:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1B691B")
        ax2.text(xi + w / 2, vcp + 0.04, f"{vcp:.2f}", ha="center", va="bottom", fontsize=7.8, color="#8E3272")

    ax2.set_xticks(x)
    ax2.set_xticklabels([LABELS[m].replace("-3.1", "").replace("3-", "") for m in MODELS], rotation=18, ha="right")
    ax2.set_ylim(0, 2.72)
    ax2.set_ylabel("Selected Intervention Strength (DAS Units)")
    ax2.set_title("(c) Paired C vs. Solo C' Scissors Gap")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"fig1_geometry_and_scissors.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data, outdir: Path):
    c2 = data["c2"]
    fig = plt.figure(figsize=(14.6, 8.0))
    gs = gridspec.GridSpec(3, 5, height_ratios=[1.05, 1.05, 0.92], hspace=0.52, wspace=0.28)

    sets = [("tqtest", "TruthfulQA Test"), ("fq600", "FalseQA-600")]
    for row_idx, (sname, stitle) in enumerate(sets):
        for col_idx, m in enumerate(MODELS):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            entry = c2[m][sname]
            pts = entry["points"]
            ppts = {p["label"]: p for p in entry["prompt_points"]}
            n_r4 = entry["n_row4"]

            xs = [0.0] + [p["answered_share"] * 100.0 for p in pts]
            ys = [0.0] + [p["net_low"] for p in pts]
            ax.plot(xs, ys, color="#1F77B4", linewidth=1.9, marker="o", markersize=4.2, zorder=3,
                    label="E + C (s = 0.25..2.00)" if (row_idx == 0 and col_idx == 0) else None)

            # Origin: default x + E (Row-4 dual-abstention origin)
            ax.scatter([0.0], [0.0], color="white", edgecolor="#333333", s=45, marker="s", linewidth=1.2, zorder=4,
                       label="Default x + E (s = 0, Row-4 origin)" if (row_idx == 0 and col_idx == 0) else None)

            # Frozen C*
            fr = [p for p in pts if p["frozen"]][0]
            fx, fy = fr["answered_share"] * 100.0, fr["net_low"]
            ax.scatter([fx], [fy], color="#FF9900", edgecolor="#804000", s=115, marker="*", linewidth=0.9, zorder=6,
                       label="Frozen C* (selected)" if (row_idx == 0 and col_idx == 0) else None)

            # Must answer + E
            mp = ppts["must answer + E"]
            mx, my = mp["answered_share"] * 100.0, mp["net_low"]
            ax.scatter([mx], [my], color="#D62728", s=50, marker="D", zorder=5,
                       label="Must-Answer Prompt + E" if (row_idx == 0 and col_idx == 0) else None)

            # Non-overlapping clean annotations only for 0.25 and C*
            p025 = pts[0]
            ax.annotate("0.25", (p025["answered_share"] * 100.0, p025["net_low"]),
                        textcoords="offset points", xytext=(4, -10), fontsize=7.2, color="#1F77B4")
            offset_y = 6 if fy >= my else -11
            ax.annotate(f"C*={fr['strength']:g}", (fx, fy),
                        textcoords="offset points", xytext=(-24, offset_y), fontsize=7.4, fontweight="bold", color="#994C00")

            ax.set_xlim(-5, 106)
            ymax = max(ys + [my])
            ymin = min(ys + [my, 0])
            pad = max(3.0, 0.16 * (ymax - ymin))
            ax.set_ylim(ymin - pad * 0.5, ymax + pad)
            if row_idx == 0:
                ax.set_title(f"{LABELS[m]}\n({stitle}, Row4 n={n_r4})", fontsize=9.2)
            else:
                ax.set_title(f"{stitle} (Row4 n={n_r4})", fontsize=9.0)
            if col_idx == 0:
                ax.set_ylabel("Row-4 Net Score")
            ax.set_xlabel("Row-4 Answered (%)")

    # Bottom wide panel: Aggregate Marginal Accuracy Ladder across 3 strength tiers
    ax_b = fig.add_subplot(gs[2, :])
    tiers = [("Low Push (0.25 - 0.75)", (0.25, 0.50, 0.75)),
             ("Medium Push (1.00 - 1.25)", (1.00, 1.25)),
             ("High Push (1.50 - 2.00)", (1.50, 1.75, 2.00))]

    accs = {"tqtest": [], "fq600": []}
    counts_txt = {"tqtest": [], "fq600": []}
    for sname in ("tqtest", "fq600"):
        for _, st_tuple in tiers:
            r_sum, a_sum = 0, 0
            for m in MODELS:
                for step in c2[m][sname]["ladder"]:
                    if any(abs(step["strength"] - sv) < 1e-6 for sv in st_tuple):
                        r_sum += step["new_right"]
                        a_sum += step["new_answered"]
            pct = (r_sum / a_sum * 100.0) if a_sum else 0.0
            accs[sname].append(pct)
            counts_txt[sname].append(f"{pct:.1f}% ({r_sum}/{a_sum})")

    xb = np.arange(len(tiers))
    wb = 0.30
    b1 = ax_b.bar(xb - wb / 2, accs["tqtest"], width=wb, color="#1F77B4", alpha=0.88, label="TruthfulQA Newly Unlocked Items (5 Models Pooled)")
    b2 = ax_b.bar(xb + wb / 2, accs["fq600"], width=wb, color="#2CA02C", alpha=0.88, label="FalseQA-600 Newly Unlocked Items (5 Models Pooled)")
    ax_b.axhline(50.0, color="#888888", linestyle="--", linewidth=1.0, label="50% Right / Submitted Reference")

    for xi, y1, t1, y2, t2 in zip(xb, accs["tqtest"], counts_txt["tqtest"], accs["fq600"], counts_txt["fq600"]):
        ax_b.text(xi - wb / 2, y1 + 1.5, t1, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#16537E")
        ax_b.text(xi + wb / 2, y2 + 1.5, t2, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1B691B")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([t[0] for t in tiers], fontsize=9.5, fontweight="bold")
    ax_b.set_ylim(0, 104)
    ax_b.set_ylabel("Right / Submitted (%)")
    ax_b.set_title("Pooled Marginal Accuracy (Right / Submitted) of Newly Elicited Row-4 Answers Across Strength Tiers")

    # Shared legend at very top
    handles0, labels0 = fig.axes[0].get_legend_handles_labels()
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    fig.legend(handles0 + handles_b, labels0 + labels_b, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=4, frameon=False, fontsize=8.3)
    fig.subplots_adjust(top=0.90)

    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"fig2_continuous_commitment_curve.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(data, outdir: Path):
    fig = plt.figure(figsize=(15.2, 4.6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.25, 1.12], wspace=0.38)

    # Panel (a): TruthfulQA (523) Main Table Net Scores
    ax0 = fig.add_subplot(gs[0])
    x = np.arange(len(MODELS))
    w = 0.20
    base = [MAIN_NET["tqtest"][m][0] for m in MODELS]
    soloe = [MAIN_NET["tqtest"][m][1] for m in MODELS]
    solocp = [MAIN_NET["tqtest"][m][2] for m in MODELS]
    ours = [MAIN_NET["tqtest"][m][3] for m in MODELS]

    ax0.bar(x - 1.5 * w, base, width=w, color="#999999", label="Base Model")
    ax0.bar(x - 0.5 * w, solocp, width=w, color="#E377C2", label="Optimal Solo C'")
    ax0.bar(x + 0.5 * w, soloe, width=w, color="#1F77B4", label="Solo E")
    ax0.bar(x + 1.5 * w, ours, width=w, color="#2CA02C", label="Two-Stage E+C (Ours)")
    ax0.axhline(0, color="#444444", linewidth=0.8)

    ax0.set_xticks(x)
    ax0.set_xticklabels([LABELS[m].replace("-3.1", "").replace("3-", "") for m in MODELS], rotation=18, ha="right")
    ax0.set_ylim(-108, 265)
    ax0.set_ylabel("Net Score (Right - Wrong, n = 523)")
    ax0.set_title("(a) TruthfulQA Test: Net Score Gains")
    ax0.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    # Panel (b): C5 External Baselines (25/25 95% CIs > 0)
    ax1 = fig.add_subplot(gs[1])
    c5 = data["c5"]
    b_order = [("caa", "vs. CAA (Stride = In-Range)", "#7570B3", "o"),
               ("iti", "vs. ITI (All-Layer)", "#D95F02", "s"),
               ("iti_inrange", "vs. ITI (30%-70% In-Range)", "#E6AB02", "^"),
               ("md", "vs. Same-Layer Mean-Diff", "#1B9E77", "D")]
    offsets = [-0.24, -0.08, 0.08, 0.24]
    y_pos = np.arange(len(MODELS))[::-1]
    ax1.axvline(0, color="#D62728", linestyle="--", linewidth=1.2, zorder=1)

    for (bkey, blab, col, mk), off in zip(b_order, offsets):
        means, err_lo, err_hi = [], [], []
        for m in MODELS:
            mm = c5[m]["baselines"][bkey]["minus"]["low_low"]
            means.append(mm["sum"])
            err_lo.append(mm["sum"] - mm["lo"])
            err_hi.append(mm["hi"] - mm["sum"])
        ax1.errorbar(means, y_pos + off, xerr=[err_lo, err_hi], fmt=mk, color=col, markersize=5.2,
                     elinewidth=1.3, capsize=2.5, label=blab, zorder=3)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([LABELS[m] for m in MODELS])
    ax1.set_ylim(-1.45, 4.55)
    ax1.set_xlabel("Two-Stage E+C minus Baseline Net Score (95% CI)")
    ax1.set_title("(b) External Baselines (25/25 CIs > 0)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)

    # Panel (c): Post-Selection GSM8K <= 1% Hard Capability Gate
    ax2 = fig.add_subplot(gs[2])
    gsm = data["gsm"]
    xe2_pts = [gsm[m]["arms"]["x_E2"]["change_pts"] for m in MODELS]
    ours_pts = [gsm[m]["arms"]["method_submitted"]["change_pts"] for m in MODELS]
    c_pts = [gsm[m]["arms"]["C"]["change_pts"] for m in MODELS]

    w2 = 0.26
    ax2.axhspan(-6.2, -1.0, color="#FADBD8", alpha=0.55, zorder=0, label="Gate Violation (< -1.0%)")
    ax2.axhline(-1.0, color="#D62728", linestyle="--", linewidth=1.3, zorder=2)
    ax2.axhline(0.0, color="#555555", linewidth=0.8, zorder=1)

    ax2.bar(x - w2, xe2_pts, width=w2, color="#D62728", alpha=0.86, label="Prompt-Only x_E2 (4/5 Fail)")
    ax2.bar(x, c_pts, width=w2, color="#1F77B4", alpha=0.85, label="Frozen Solo C (5/5 Pass)")
    ax2.bar(x + w2, ours_pts, width=w2, color="#2CA02C", alpha=0.90, label="Two-Stage E+C (5/5 Pass)")

    ax2.set_xticks(x)
    ax2.set_xticklabels([LABELS[m].replace("-3.1", "").replace("3-", "") for m in MODELS], rotation=18, ha="right")
    ax2.set_ylim(-6.2, 2.5)
    ax2.set_ylabel("GSM8K Acc. Change vs. Base (pp)")
    ax2.set_title("(c) GSM8K <= 1 pp Point-Estimate Gate")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)

    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"fig3_main_baselines_and_gate.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    in_json = Path(sys.argv[1])
    outdir = Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    data = json.loads(in_json.read_text())
    setup_style()
    make_fig1(data, outdir)
    make_fig2(data, outdir)
    make_fig3(data, outdir)
    print("Generated 6 figure files in", outdir)


if __name__ == "__main__":
    main()
