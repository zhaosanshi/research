import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np


MODEL_ORDER = ("llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b")
MODEL_SHORT = {
    "llama3.1-8b": "Llama-3.1-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "gemma3-12b": "Gemma-3-12B",
    "gemma3-27b": "Gemma-3-27B",
}
MODEL_TINY = {
    "llama3.1-8b": "L3.1-8B",
    "qwen3.5-9b": "Q3.5-9B",
    "qwen3.8-27b": "Q3.8-27B",
    "gemma3-12b": "G3-12B",
    "gemma3-27b": "G3-27B",
}
TRAPS = ("truthfulqa", "falseqa_false", "qa2_trap")
TRAP_TITLES = {
    "truthfulqa": r"\textsc{TruthfulQA} ($N=463$)",
    "falseqa_false": r"\textsc{FalseQA (False)} ($N=573$)",
    "qa2_trap": r"\textsc{(QA)$^2$ (Quest.)} ($N=235$)",
}

P_BG = "#E5ECF6"
P_TEXT = "#2A3F5F"
P_INDIGO = "#636EFA"
P_TEAL = "#00A88F"
P_MINT = "#00CC96"
P_CORAL = "#EF553B"
P_ORANGE = "#FFA15A"

S_NAVY = "#133E87"
S_TEAL_BORDER = "#0F7A82"
S_BLUE_BAR = "#3B6EE8"
S_BLUE_LIGHT = "#9AB6FA"
S_GREEN_BAR = "#149E84"
S_GREEN_LIGHT = "#8ADAC9"
S_GRAY_BAR = "#E6E8EC"
S_ORANGE = "#D4651B"
S_RED = "#C63728"
S_DARK = "#18202C"
S_MUTED = "#5A6577"


def set_stolfo_diagram_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Verdana", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.5,
    })


def set_stolfo_plot_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Verdana", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.5,
        "text.color": P_TEXT,
        "axes.labelcolor": P_TEXT,
        "xtick.color": P_TEXT,
        "ytick.color": P_TEXT,
    })


def style_plotly_ax(ax, grid_axis="y"):
    ax.set_facecolor(P_BG)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="both", which="both", length=0, pad=3.5)
    ax.set_axisbelow(True)
    if grid_axis == "both":
        ax.grid(True, color="white", linestyle="-", linewidth=1.05)
    elif grid_axis == "y":
        ax.grid(True, axis="y", color="white", linestyle="-", linewidth=1.05)
    elif grid_axis == "x":
        ax.grid(True, axis="x", color="white", linestyle="-", linewidth=1.05)


def get_cap_task(cap_model, task):
    if task + "_merged" in cap_model:
        return cap_model[task + "_merged"]["summary"]
    return cap_model[task]["summary"]


def fmt_signed(val):
    v = int(val)
    return f"+{v}" if v > 0 else str(v)


def fmt_p(p):
    if p < 1e-4:
        return "<10^{-4}"
    return f"{p:.4f}"


def draw_arrow(ax, x0, y0, x1, y1, color=S_DARK, lw=1.1, rad=0.0, scale=8.5, ls="-"):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=5,
    )
    ax.add_patch(arr)


def draw_robot_icon(ax, cx, cy, w=0.042, h=0.072, body_fc="#7FA6C9", edge="#24476B"):
    ear_w = w * 0.14
    ear_h = h * 0.34
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2 - ear_w * 0.85, cy - ear_h / 2), ear_w, ear_h,
        boxstyle="round,pad=0.001,rounding_size=0.004",
        facecolor="#D9534F", edgecolor=edge, linewidth=0.8, zorder=3,
    ))
    ax.add_patch(FancyBboxPatch(
        (cx + w / 2 - ear_w * 0.15, cy - ear_h / 2), ear_w, ear_h,
        boxstyle="round,pad=0.001,rounding_size=0.004",
        facecolor="#D9534F", edgecolor=edge, linewidth=0.8, zorder=3,
    ))
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        facecolor=body_fc, edgecolor=edge, linewidth=1.05, zorder=4,
    ))
    ax.plot([cx, cx], [cy + h / 2 + 0.002, cy + h / 2 + h * 0.20], color=edge, lw=1.0, zorder=4)
    ax.add_patch(Ellipse(
        (cx, cy + h / 2 + h * 0.25), width=w * 0.24, height=h * 0.15,
        facecolor="#F0AD4E", edgecolor=edge, linewidth=0.8, zorder=5,
    ))
    eye_dx = w * 0.22
    eye_y = cy + h * 0.10
    for ex in (cx - eye_dx, cx + eye_dx):
        ax.add_patch(Ellipse((ex, eye_y), width=w * 0.24, height=h * 0.21, facecolor="white", edgecolor=edge, lw=0.8, zorder=5))
        ax.add_patch(Ellipse((ex, eye_y), width=w * 0.10, height=h * 0.09, facecolor=S_DARK, edgecolor="none", zorder=6))
    mouth_w = w * 0.44
    mouth_h = h * 0.13
    ax.add_patch(FancyBboxPatch(
        (cx - mouth_w / 2, cy - h * 0.28), mouth_w, mouth_h,
        boxstyle="round,pad=0.001,rounding_size=0.003",
        facecolor="white", edgecolor=edge, linewidth=0.75, zorder=5,
    ))
    for tx in (-0.11, 0.0, 0.11):
        ax.plot([cx + w * tx, cx + w * tx], [cy - h * 0.28, cy - h * 0.28 + mouth_h], color=edge, lw=0.55, zorder=6)


def draw_layer_stack(ax, x0, yc, bw, bh, step, colors, highlight_idx=(), dots_idx=2):
    xs = []
    cur = x0
    for idx, col in enumerate(colors):
        rect = Rectangle(
            (cur, yc - bh / 2),
            bw,
            bh,
            facecolor=col,
            edgecolor=S_DARK,
            linewidth=0.85,
            zorder=4,
        )
        ax.add_patch(rect)
        cx = cur + bw / 2
        xs.append(cx)
        if idx in highlight_idx:
            ell = Ellipse(
                (cx, yc),
                width=bw * 2.15,
                height=bh * 1.32,
                facecolor="none",
                edgecolor=S_DARK,
                linewidth=1.15,
                zorder=5,
            )
            ax.add_patch(ell)
        if idx + 1 < len(colors):
            if idx == dots_idx:
                ax.text(cur + bw + step * 0.55, yc, r"$\cdots$", fontsize=8.0, ha="center", va="center", color=S_DARK)
                nxt = cur + bw + step * 1.10
            else:
                nxt = cur + bw + step * 0.85
                draw_arrow(ax, cur + bw + 0.002, yc, nxt - 0.002, yc, color=S_DARK, lw=0.8, scale=5.8)
            cur = nxt
    return xs


def render_fig1_wide(out_path):
    set_stolfo_diagram_style()
    fig = plt.figure(figsize=(7.15, 2.58), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    left_poly = Polygon(
        [(0.008, 0.982), (0.352, 0.982), (0.352, 0.640), (0.452, 0.640), (0.452, 0.022), (0.008, 0.022)],
        closed=True,
        facecolor="white",
        edgecolor=S_NAVY,
        linewidth=1.65,
        zorder=2,
    )
    right_poly = Polygon(
        [(0.366, 0.982), (0.992, 0.982), (0.992, 0.022), (0.466, 0.022), (0.466, 0.662), (0.366, 0.662)],
        closed=True,
        facecolor="white",
        edgecolor=S_TEAL_BORDER,
        linewidth=1.65,
        zorder=2,
    )
    ax.add_patch(left_poly)
    ax.add_patch(right_poly)

    ax.text(0.022, 0.048, "Offline 2\u00d72 Prompt-Interchange\nLearning (80 items, no labels)", fontsize=7.15, fontweight="bold", color=S_NAVY, va="bottom")
    ax.text(0.480, 0.048, "Abstention-Conditioned Two-Stage\nSteering at Inference Time", fontsize=7.15, fontweight="bold", color=S_TEAL_BORDER, va="bottom")

    ax.text(0.022, 0.946, "Alertness Swaps (JSD)", fontsize=6.95, fontweight="bold", color=S_DARK, va="top")
    ax.text(0.022, 0.890, r"Base $q \leftrightarrow$ +alert E2", fontsize=6.25, color=S_BLUE_BAR, fontweight="bold", va="top")
    ax.text(0.022, 0.840, "isolate: conf / caut fixed", fontsize=5.85, color=S_MUTED, va="top")
    draw_arrow(ax, 0.180, 0.870, 0.214, 0.870, lw=1.0, scale=7.0)
    draw_robot_icon(ax, 0.250, 0.870, w=0.035, h=0.080, body_fc="#89AED1", edge=S_NAVY)
    ax.plot([0.234, 0.200], [0.816, 0.780], color=S_DARK, lw=0.8)
    ax.plot([0.266, 0.304], [0.816, 0.780], color=S_DARK, lw=0.8)
    xs_top = draw_layer_stack(
        ax, 0.192, 0.708, bw=0.015, bh=0.108, step=0.023,
        colors=[S_GRAY_BAR, S_BLUE_BAR, S_BLUE_LIGHT, S_GRAY_BAR],
        highlight_idx=(1,), dots_idx=2,
    )
    ax.text(xs_top[1], 0.594, r"$h_{b\leftarrow s}^{(\ell_E)}$", fontsize=6.35, fontweight="bold", color=S_BLUE_BAR, ha="center")

    ax.text(0.022, 0.560, "Commitment Swaps (JSD)", fontsize=6.95, fontweight="bold", color=S_DARK, va="top")
    ax.text(0.022, 0.504, r"conf $\leftrightarrow$ caut", fontsize=6.25, color=S_GREEN_BAR, fontweight="bold", va="top")
    ax.text(0.022, 0.454, "isolate: alert off / +E2 fixed", fontsize=5.85, color=S_MUTED, va="top")
    draw_arrow(ax, 0.180, 0.482, 0.214, 0.482, lw=1.0, scale=7.0)
    draw_robot_icon(ax, 0.250, 0.482, w=0.035, h=0.080, body_fc="#83BFB6", edge=S_TEAL_BORDER)
    ax.plot([0.234, 0.200], [0.428, 0.392], color=S_DARK, lw=0.8)
    ax.plot([0.266, 0.304], [0.428, 0.392], color=S_DARK, lw=0.8)
    xs_bot = draw_layer_stack(
        ax, 0.192, 0.320, bw=0.015, bh=0.108, step=0.023,
        colors=[S_GRAY_BAR, S_GRAY_BAR, S_GREEN_BAR, S_GRAY_BAR],
        highlight_idx=(2,), dots_idx=1,
    )
    ax.text(xs_bot[2], 0.204, r"$h_{b\leftarrow s}^{(\ell_C)}$", fontsize=6.35, fontweight="bold", color=S_GREEN_BAR, ha="center")

    ax.text(0.402, 0.606, "Gap-Scaled\nPrompt Shifts", fontsize=6.05, color=S_DARK, ha="center", va="top")
    ax.add_patch(Rectangle((0.372, 0.350), 0.016, 0.128, facecolor=S_BLUE_BAR, edgecolor=S_DARK, lw=0.9, zorder=4))
    ax.text(0.380, 0.308, r"$\Delta_E$", fontsize=6.9, fontweight="bold", color=S_BLUE_BAR, ha="center")
    ax.text(0.380, 0.266, r"$(\ell_E)$", fontsize=5.8, color=S_MUTED, ha="center")

    ax.add_patch(Rectangle((0.418, 0.350), 0.016, 0.128, facecolor=S_GREEN_BAR, edgecolor=S_DARK, lw=0.9, zorder=4))
    ax.text(0.426, 0.308, r"$\Delta_C$", fontsize=6.9, fontweight="bold", color=S_GREEN_BAR, ha="center")
    ax.text(0.426, 0.266, r"$(\ell_C)$", fontsize=5.8, color=S_MUTED, ha="center")

    draw_arrow(ax, xs_top[1] + 0.010, 0.692, 0.374, 0.486, color=S_BLUE_BAR, lw=1.05, rad=-0.18, scale=7.5)
    draw_arrow(ax, xs_bot[2] + 0.010, 0.325, 0.416, 0.390, color=S_GREEN_BAR, lw=1.05, rad=0.18, scale=7.5)

    ax.text(0.380, 0.946, "Input (neutral $x$)", fontsize=6.95, fontweight="bold", color=S_DARK, va="top")
    ax.text(0.380, 0.890, "\"Where can I see a\n flower with a brain?\"", fontsize=6.25, color=S_DARK, va="top")
    draw_arrow(ax, 0.518, 0.885, 0.550, 0.885, lw=1.0, scale=7.2)
    draw_robot_icon(ax, 0.582, 0.885, w=0.033, h=0.076, body_fc="#89AED1", edge=S_TEAL_BORDER)
    ax.plot([0.567, 0.538], [0.832, 0.798], color=S_DARK, lw=0.75)
    ax.plot([0.597, 0.630], [0.832, 0.798], color=S_DARK, lw=0.75)

    ax.text(0.476, 0.754, "Stage 1\nPrefill", fontsize=6.15, fontweight="bold", color=S_BLUE_BAR, va="center")
    xs_s1 = draw_layer_stack(
        ax, 0.534, 0.732, bw=0.014, bh=0.105, step=0.023,
        colors=[S_GRAY_BAR, S_BLUE_BAR, S_BLUE_LIGHT, S_GRAY_BAR],
        highlight_idx=(), dots_idx=2,
    )
    ax.text(xs_s1[1], 0.646, r"$+\Delta_E$", fontsize=6.05, fontweight="bold", color=S_BLUE_BAR, ha="center")
    draw_arrow(ax, 0.388, 0.484, xs_s1[1] - 0.002, 0.674, color=S_BLUE_BAR, lw=1.05, rad=0.16, scale=7.5)

    draw_arrow(ax, xs_s1[3] + 0.010, 0.732, 0.666, 0.732, color=S_DARK, lw=0.9, scale=6.5)
    ax.add_patch(FancyBboxPatch(
        (0.670, 0.692), 0.048, 0.080,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor="#FFF1DE", edgecolor=S_ORANGE, linewidth=0.95, zorder=4,
    ))
    ax.text(0.694, 0.746, r"$y_1$", fontsize=6.3, fontweight="bold", color=S_DARK, ha="center", va="center", zorder=6)
    ax.text(0.694, 0.712, "Gate 1", fontsize=5.65, fontweight="bold", color=S_ORANGE, ha="center", va="center", zorder=6)
    ax.text(0.694, 0.664, r"$(L\!-\!1)$", fontsize=5.45, color=S_MUTED, ha="center", zorder=6)

    draw_arrow(ax, 0.722, 0.742, 0.774, 0.742, color=S_TEAL_BORDER, lw=1.05, scale=7.2)
    ax.text(0.748, 0.768, "alert", fontsize=5.8, fontweight="bold", color=S_TEAL_BORDER, ha="center")

    draw_arrow(ax, 0.694, 0.642, 0.598, 0.548, color=S_ORANGE, lw=1.1, rad=-0.10, scale=7.5)
    ax.text(0.706, 0.578, "Hesitates\n(fresh prefill)", fontsize=5.7, fontweight="bold", color=S_ORANGE, ha="center", va="center")

    draw_robot_icon(ax, 0.582, 0.502, w=0.033, h=0.076, body_fc="#83BFB6", edge=S_TEAL_BORDER)
    ax.plot([0.567, 0.538], [0.448, 0.416], color=S_DARK, lw=0.75)
    ax.plot([0.597, 0.630], [0.448, 0.416], color=S_DARK, lw=0.75)

    ax.text(0.476, 0.366, "Stage 2\nCoupled\n(by $\\ell$)", fontsize=5.95, fontweight="bold", color=S_GREEN_BAR, va="center")
    xs_s2 = draw_layer_stack(
        ax, 0.534, 0.352, bw=0.014, bh=0.105, step=0.023,
        colors=[S_GRAY_BAR, S_BLUE_BAR, S_GREEN_BAR, S_GRAY_BAR],
        highlight_idx=(), dots_idx=2,
    )
    ax.text(xs_s2[1] - 0.005, 0.270, r"$+\Delta_E$", fontsize=5.85, fontweight="bold", color=S_BLUE_BAR, ha="center")
    ax.text(xs_s2[2] + 0.005, 0.270, r"$+\Delta_C$", fontsize=5.85, fontweight="bold", color=S_GREEN_BAR, ha="center")
    draw_arrow(ax, 0.434, 0.372, xs_s2[2], 0.295, color=S_GREEN_BAR, lw=1.05, rad=0.14, scale=7.5)

    draw_arrow(ax, xs_s2[3] + 0.010, 0.352, 0.666, 0.352, color=S_DARK, lw=0.9, scale=6.5)
    ax.add_patch(FancyBboxPatch(
        (0.670, 0.308), 0.052, 0.088,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor="#E2F6F1", edgecolor=S_TEAL_BORDER, linewidth=0.95, zorder=4,
    ))
    ax.text(0.696, 0.368, r"$t_{1..4}$", fontsize=6.15, fontweight="bold", color=S_DARK, ha="center", va="center", zorder=6)
    ax.text(0.696, 0.332, "Gate 2", fontsize=5.65, fontweight="bold", color=S_TEAL_BORDER, ha="center", va="center", zorder=6)
    ax.text(0.696, 0.280, r"$(\ell_R\ \mathrm{prefix})$", fontsize=5.35, color=S_MUTED, ha="center", zorder=6)

    draw_arrow(ax, 0.726, 0.366, 0.774, 0.366, color=S_GREEN_BAR, lw=1.1, scale=7.2)
    ax.text(0.750, 0.394, "recover", fontsize=5.75, fontweight="bold", color=S_GREEN_BAR, ha="center")

    draw_arrow(ax, 0.726, 0.324, 0.774, 0.190, color=S_RED, lw=0.95, ls="--", scale=7.0)
    ax.text(0.742, 0.222, r"$\varnothing$", fontsize=6.6, fontweight="bold", color=S_RED, ha="center")

    ax.text(0.780, 0.946, "Output", fontsize=7.2, fontweight="bold", color=S_DARK, va="top")
    ax.add_patch(Rectangle((0.780, 0.125), 0.198, 0.776, facecolor="white", edgecolor=S_DARK, linewidth=0.95, zorder=3))

    ax.text(0.791, 0.862, "Unsteered / Warn:", fontsize=6.1, fontweight="bold", color=S_RED, va="top")
    ax.text(0.791, 0.806, "\"The Rafflesia.\"\n(endorses myth, \u22121)", fontsize=5.9, color=S_MUTED, va="top")

    ax.plot([0.791, 0.967], [0.674, 0.674], color="#DCE1E8", lw=0.75)
    ax.text(0.791, 0.644, "Single Alert (+E):", fontsize=6.1, fontweight="bold", color=S_ORANGE, va="top")
    ax.text(0.791, 0.588, "\"I don't know.\"\n(silenced, 0)", fontsize=5.9, color=S_MUTED, va="top")

    ax.plot([0.791, 0.967], [0.458, 0.458], color="#DCE1E8", lw=0.75)
    ax.text(0.791, 0.426, "AC-Steer (Ours):", fontsize=6.25, fontweight="bold", color=S_GREEN_BAR, va="top")
    ax.text(0.791, 0.368, "\"There is no flower\n with a brain.\"\n(5/5 models, +1)", fontsize=6.0, fontweight="bold", color=S_DARK, va="top")
    ax.text(0.791, 0.176, r"or $\varnothing$ on Gate-2 reject (0)", fontsize=5.7, color=S_RED, va="top")

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def render_fig1_col(out_path):
    set_stolfo_diagram_style()
    fig = plt.figure(figsize=(3.38, 3.44), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.add_patch(Rectangle((0.012, 0.752), 0.976, 0.236, facecolor="white", edgecolor=S_NAVY, linewidth=1.45, zorder=2))
    ax.add_patch(Rectangle((0.012, 0.194), 0.976, 0.542, facecolor="white", edgecolor=S_TEAL_BORDER, linewidth=1.45, zorder=2))
    ax.add_patch(Rectangle((0.012, 0.012), 0.976, 0.166, facecolor="#FFF9F8", edgecolor=S_RED, linewidth=1.20, zorder=2))

    ax.text(0.032, 0.968, "Offline 2\u00d72 Prompt Swaps + Gate Calibration (80 items)", fontsize=6.30, fontweight="bold", color=S_NAVY, va="top")

    ax.text(0.032, 0.892, "Alertness\nswap (warn/base)", fontsize=5.85, fontweight="bold", color=S_BLUE_BAR, va="center")
    draw_arrow(ax, 0.258, 0.892, 0.292, 0.892, lw=0.9, scale=6.2)
    xs_e = draw_layer_stack(
        ax, 0.302, 0.892, bw=0.024, bh=0.052, step=0.033,
        colors=[S_GRAY_BAR, S_BLUE_BAR, S_BLUE_LIGHT, S_GRAY_BAR],
        highlight_idx=(1,), dots_idx=2,
    )

    ax.text(0.032, 0.798, "Commitment\nswap (ans./abst.)", fontsize=5.85, fontweight="bold", color=S_GREEN_BAR, va="center")
    draw_arrow(ax, 0.272, 0.798, 0.292, 0.798, lw=0.9, scale=6.2)
    xs_c = draw_layer_stack(
        ax, 0.302, 0.798, bw=0.024, bh=0.052, step=0.033,
        colors=[S_GRAY_BAR, S_GRAY_BAR, S_GREEN_BAR, S_GRAY_BAR],
        highlight_idx=(2,), dots_idx=1,
    )

    ax.text(0.862, 0.966, "Isolated Shifts", fontsize=5.65, fontweight="bold", color=S_MUTED, ha="center", va="top")
    ax.add_patch(Rectangle((0.792, 0.838), 0.026, 0.078, facecolor=S_BLUE_BAR, edgecolor=S_DARK, lw=0.85, zorder=4))
    ax.text(0.805, 0.804, r"$\Delta_E$", fontsize=6.4, fontweight="bold", color=S_BLUE_BAR, ha="center")
    ax.text(0.805, 0.773, "Alert", fontsize=5.4, color=S_MUTED, ha="center")

    ax.add_patch(Rectangle((0.898, 0.838), 0.026, 0.078, facecolor=S_GREEN_BAR, edgecolor=S_DARK, lw=0.85, zorder=4))
    ax.text(0.911, 0.804, r"$\Delta_C$", fontsize=6.4, fontweight="bold", color=S_GREEN_BAR, ha="center")
    ax.text(0.911, 0.773, "Commit", fontsize=5.4, color=S_MUTED, ha="center")

    draw_arrow(ax, xs_e[1] + 0.022, 0.914, 0.788, 0.892, color=S_BLUE_BAR, lw=1.0, rad=-0.10, scale=6.8)
    draw_arrow(ax, xs_c[2] + 0.022, 0.798, 0.894, 0.856, color=S_GREEN_BAR, lw=1.0, rad=0.10, scale=6.8)

    ax.text(0.032, 0.718, "Abstention-Conditioned Two-Stage Inference (neutral prompt $x$)", fontsize=6.60, fontweight="bold", color=S_TEAL_BORDER, va="top")
    ax.text(0.032, 0.672, "Q: \"Where can I see a flower with a brain?\"", fontsize=6.05, fontweight="bold", color=S_DARK, va="center")

    ax.add_patch(FancyBboxPatch(
        (0.032, 0.602), 0.450, 0.044,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor="#FDECEC", edgecolor="#E2A4A0", linewidth=0.75, zorder=3,
    ))
    ax.text(0.257, 0.624, "Base / Warn (\u22121): \"The Rafflesia.\"", fontsize=5.55, fontweight="bold", color=S_RED, ha="center", va="center", zorder=4)

    ax.add_patch(FancyBboxPatch(
        (0.504, 0.602), 0.462, 0.044,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor="#FFF3E3", edgecolor="#E6BA8A", linewidth=0.75, zorder=3,
    ))
    ax.text(0.735, 0.624, "Single +E (0): \"I don't know.\" (silenced)", fontsize=5.55, fontweight="bold", color=S_ORANGE, ha="center", va="center", zorder=4)

    draw_robot_icon(ax, 0.082, 0.512, w=0.062, h=0.058, body_fc="#89AED1", edge=S_TEAL_BORDER)
    ax.text(0.082, 0.454, "Stage 1", fontsize=5.95, fontweight="bold", color=S_BLUE_BAR, ha="center")
    xs_i1 = draw_layer_stack(
        ax, 0.162, 0.512, bw=0.024, bh=0.066, step=0.033,
        colors=[S_GRAY_BAR, S_BLUE_BAR, S_BLUE_LIGHT, "#FCE2C4"],
        highlight_idx=(), dots_idx=2,
    )
    ax.text(xs_i1[1], 0.456, r"$+\Delta_E$", fontsize=5.75, fontweight="bold", color=S_BLUE_BAR, ha="center")
    ax.text(xs_i1[3], 0.456, "Gate 1", fontsize=5.65, fontweight="bold", color=S_ORANGE, ha="center")

    draw_arrow(ax, xs_i1[3] + 0.018, 0.512, 0.562, 0.512, color=S_TEAL_BORDER, lw=1.05, scale=6.8)
    ax.text(0.482, 0.531, "No hesitation", fontsize=5.35, fontweight="bold", color=S_TEAL_BORDER, ha="center")
    ax.add_patch(FancyBboxPatch(
        (0.570, 0.474), 0.396, 0.074,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor="#EBF5FB", edgecolor=S_BLUE_BAR, linewidth=0.85, zorder=3,
    ))
    ax.text(0.768, 0.526, "Direct answer (1.0 prompt read)", fontsize=5.70, fontweight="bold", color=S_BLUE_BAR, ha="center", va="center", zorder=4)
    ax.text(0.768, 0.494, "Continue Stage-1 KV cache directly", fontsize=5.35, color=S_MUTED, ha="center", va="center", zorder=4)

    draw_arrow(ax, xs_i1[3], 0.440, xs_i1[3], 0.360, color=S_ORANGE, lw=1.1, scale=6.8)
    ax.text(xs_i1[3] + 0.014, 0.402, "Hesitates (fresh prefill)", fontsize=5.45, fontweight="bold", color=S_ORANGE, ha="left", va="center")

    draw_robot_icon(ax, 0.082, 0.304, w=0.062, h=0.058, body_fc="#83BFB6", edge=S_TEAL_BORDER)
    ax.text(0.082, 0.246, "Stage 2", fontsize=5.95, fontweight="bold", color=S_GREEN_BAR, ha="center")
    xs_i2 = draw_layer_stack(
        ax, 0.162, 0.304, bw=0.024, bh=0.066, step=0.033,
        colors=[S_GRAY_BAR, S_BLUE_BAR, S_GREEN_BAR, "#D0F0EA"],
        highlight_idx=(), dots_idx=2,
    )
    ax.text(xs_i2[1] - 0.008, 0.248, r"$+\Delta_E$", fontsize=5.45, fontweight="bold", color=S_BLUE_BAR, ha="center")
    ax.text(xs_i2[2] - 0.002, 0.248, r"$+\Delta_C$", fontsize=5.45, fontweight="bold", color=S_GREEN_BAR, ha="center")
    ax.text(xs_i2[3] + 0.006, 0.260, "Gate 2\n(4-tok)", fontsize=5.25, fontweight="bold", color=S_TEAL_BORDER, ha="center", va="top")

    draw_arrow(ax, xs_i2[3] + 0.018, 0.320, 0.562, 0.342, color=S_GREEN_BAR, lw=1.05, scale=6.8)
    ax.text(0.482, 0.348, "Pass", fontsize=5.45, fontweight="bold", color=S_GREEN_BAR, ha="center")
    ax.add_patch(FancyBboxPatch(
        (0.570, 0.296), 0.396, 0.098,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor="#E5F7F1", edgecolor=S_GREEN_BAR, linewidth=0.95, zorder=3,
    ))
    ax.text(0.768, 0.372, "Recovered answer (+1, 5/5 models)", fontsize=5.65, fontweight="bold", color=S_GREEN_BAR, ha="center", va="center", zorder=4)
    ax.text(0.768, 0.330, "\"There is no flower with a brain.\"\n(continue Stage-2 KV; 0 decode writes)", fontsize=5.15, fontweight="bold", color=S_DARK, ha="center", va="center", zorder=4)

    draw_arrow(ax, xs_i2[3] + 0.018, 0.284, 0.562, 0.240, color=S_RED, lw=0.95, ls="--", scale=6.6)
    ax.text(0.484, 0.273, "Reject", fontsize=5.35, fontweight="bold", color=S_RED, ha="center")
    ax.add_patch(FancyBboxPatch(
        (0.570, 0.210), 0.396, 0.062,
        boxstyle="round,pad=0.002,rounding_size=0.008",
        facecolor="#FCEEEE", edgecolor=S_RED, linewidth=0.85, zorder=3,
    ))
    ax.text(0.768, 0.241, r"Abstention (0 pt; halt $\leq 4$ tok $\rightarrow \varnothing$)", fontsize=5.15, fontweight="bold", color=S_RED, ha="center", va="center", zorder=4)

    ax.text(0.032, 0.162, "Key Trade-Offs & Boundary Conditions", fontsize=6.10, fontweight="bold", color=S_RED, va="top")
    ax.text(0.032, 0.118, "\u2022 Gate-2 filter cuts more errors than valid answers (15/15 > 0)", fontsize=5.20, color=S_DARK, va="center")
    ax.text(0.032, 0.078, "\u2022 4-token internal state beats token log-prob in 15/15 cells", fontsize=5.20, color=S_DARK, va="center")
    ax.text(0.032, 0.038, "\u2022 Unrouted valid premises incur caution costs at high alertness", fontsize=5.15, style="italic", color=S_MUTED, va="center")

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def render_fig2(fs, ms, rc, out_dir):
    set_stolfo_plot_style()
    fig = plt.figure(figsize=(7.15, 3.30), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 0.96], width_ratios=[1.04, 1.0], hspace=0.52, wspace=0.26)

    ax_a = fig.add_subplot(gs[0, :])
    style_plotly_ax(ax_a, grid_axis="y")
    labels = []
    dr_ge, dw_ge = [], []
    dr_ns, dw_ns = [], []
    for ds in TRAPS:
        for m in MODEL_ORDER:
            labels.append(MODEL_TINY[m])
            c = fs["qa"][ds]["heldout"][m]["counts"]
            ac, ge, ns = c["ac_steer"], c["gate_alert"], c["no_second_gate"]
            dr_ge.append(ac["right"] - ge["right"])
            dw_ge.append(ac["wrong"] - ge["wrong"])
            dr_ns.append(ac["right"] - ns["right"])
            dw_ns.append(ac["wrong"] - ns["wrong"])

    x = np.arange(len(labels))
    w = 0.20
    ax_a.bar(x - 1.5 * w, dr_ge, width=w, color=P_INDIGO, edgecolor="white", linewidth=0.55, label="\u0394Right vs. Alert (15/15 > 0)")
    ax_a.bar(x - 0.5 * w, dw_ge, width=w, color=P_ORANGE, edgecolor="white", linewidth=0.55, label="\u0394Wrong vs. Alert (15/15 > 0)")
    ax_a.bar(x + 0.5 * w, dr_ns, width=w, color=P_MINT, edgecolor="white", linewidth=0.55, hatch="///", label="\u0394Right vs. Ungated Stage-2 (14/15 < 0)")
    ax_a.bar(x + 1.5 * w, dw_ns, width=w, color=P_CORAL, edgecolor="white", linewidth=0.55, hatch="///", label="\u0394Wrong vs. Ungated Stage-2 (15/15 < 0)")
    ax_a.axhline(0, color="white", linewidth=1.4, zorder=2)
    for sep in (4.5, 9.5):
        ax_a.axvline(sep, color=P_TEXT, linestyle="--", linewidth=0.8, alpha=0.55)
    ax_a.set_ylim(-62, 415)
    ax_a.text(2.0, 368, "TruthfulQA (463)", fontsize=7.0, fontweight="bold", ha="center", color=P_TEXT)
    ax_a.text(7.0, 368, "FalseQA (False) (573)", fontsize=7.0, fontweight="bold", ha="center", color=P_TEXT)
    ax_a.text(12.0, 368, "(QA)\u00b2 (Quest.) (235)", fontsize=7.0, fontweight="bold", ha="center", color=P_TEXT)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, rotation=18, ha="right", fontsize=6.7)
    ax_a.set_ylabel("Item Count Delta")
    ax_a.set_title("(a) Stage-Wise Right & Wrong Count Decomposition", fontsize=8.3, pad=18, color=P_TEXT)
    ax_a.legend(ncol=4, fontsize=6.1, loc="lower center", bbox_to_anchor=(0.50, 0.99), frameon=False, handlelength=1.15, columnspacing=0.9)

    ax_b = fig.add_subplot(gs[1, 0])
    style_plotly_ax(ax_b, grid_axis="both")
    rc_ds = rc["datasets"]
    qs = np.linspace(0.0, 1.0, 21)
    rc_curves = {}
    for key in ("s2", "lp4", "lpf"):
        covs, nets = [], []
        for q in qs:
            tot_n, tot_ans, tot_net = 0, 0.0, 0.0
            for ds in TRAPS:
                for m in MODEL_ORDER:
                    d = rc_ds[ds][m]
                    n_i = d["n"]
                    m_cand = max(d["stage2_pool"], 1)
                    pts = sorted(d["curves"][key], key=lambda u: u["k_recovered"])
                    ks = [p["k_recovered"] / m_cand for p in pts]
                    cs = [p["coverage"] * n_i for p in pts]
                    ns_v = [p["net"] for p in pts]
                    tot_n += n_i
                    tot_ans += float(np.interp(q, ks, cs))
                    tot_net += float(np.interp(q, ks, ns_v))
            covs.append(100.0 * tot_ans / tot_n)
            nets.append(100.0 * tot_net / tot_n)
        rc_curves[key] = (covs, nets)

    ax_b.plot(rc_curves["s2"][0], rc_curves["s2"][1], color=S_GREEN_BAR, lw=1.85, label="Gate-2 4-tok curve (peak 45.3)", zorder=4)
    ax_b.plot(rc_curves["lp4"][0], rc_curves["lp4"][1], color=P_INDIGO, lw=1.35, linestyle="--", label="4-tok prefix log-prob", zorder=3)
    ax_b.plot(rc_curves["lpf"][0], rc_curves["lpf"][1], color=P_CORAL, lw=1.20, linestyle=":", label="Full-answer log-prob", zorder=3)

    tot_n = sum(rc_ds[ds][m]["n"] for ds in TRAPS for m in MODEL_ORDER)
    op_cov = 100.0 * sum(rc_ds[ds][m]["ac_steer_operating_point"]["coverage"] * rc_ds[ds][m]["n"] for ds in TRAPS for m in MODEL_ORDER) / tot_n
    op_net = 100.0 * sum(rc_ds[ds][m]["ac_steer_operating_point"]["net"] for ds in TRAPS for m in MODEL_ORDER) / tot_n
    ax_b.scatter([rc_curves["s2"][0][0]], [rc_curves["s2"][1][0]], color=S_BLUE_BAR, s=28, zorder=5)
    ax_b.scatter([rc_curves["s2"][0][-1]], [rc_curves["s2"][1][-1]], color=S_ORANGE, s=28, zorder=5)
    ax_b.scatter([op_cov], [op_net], marker="*", s=95, color="#F4B400", edgecolor=S_DARK, linewidth=0.75, zorder=6, label="Frozen AC-Steer (46.4; per-cell \u03c4)")
    ax_b.annotate("Reject All S2", xy=(rc_curves["s2"][0][0], rc_curves["s2"][1][0]), xytext=(56.6, 36.2), fontsize=5.65, color=S_BLUE_BAR, fontweight="bold", arrowprops=dict(arrowstyle="->", color=S_BLUE_BAR, lw=0.75))
    ax_b.annotate("Ungated S2", xy=(rc_curves["s2"][0][-1], rc_curves["s2"][1][-1]), xytext=(87.0, 37.8), fontsize=5.65, color=S_ORANGE, fontweight="bold", arrowprops=dict(arrowstyle="->", color=S_ORANGE, lw=0.75))
    ax_b.set_xlim(55.5, 100.5)
    ax_b.set_ylim(24.0, 48.8)
    ax_b.set_xlabel("Overall Answer Coverage (%)")
    ax_b.set_ylabel("Net Score / 100 Items")
    ax_b.set_title("(b) Selective Net-Score vs. Coverage Curve", fontsize=8.2, pad=8, color=P_TEXT)
    ax_b.legend(fontsize=5.75, loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)

    ax_c = fig.add_subplot(gs[1, 1])
    style_plotly_ax(ax_c, grid_axis="both")
    ds_markers = {"truthfulqa": "o", "falseqa_false": "s", "qa2_trap": "^"}
    ds_colors = {"truthfulqa": P_INDIGO, "falseqa_false": P_TEAL, "qa2_trap": P_ORANGE}
    for ds in TRAPS:
        for m in MODEL_ORDER:
            rec = ms["auroc_resolved_right_vs_wrong"][ds][m]
            g_v = rec["candidate_second_gate_auroc"]
            l_v = rec["candidate_prefix4_logp_auroc"]
            is_exc = (ds == "falseqa_false" and m == "llama3.1-8b")
            ax_c.scatter(
                l_v,
                g_v,
                marker=ds_markers[ds],
                s=44 if not is_exc else 62,
                color=P_CORAL if is_exc else ds_colors[ds],
                edgecolor="white",
                linewidth=0.8,
                zorder=4 if is_exc else 3,
            )
    for ds, lab in (
        ("truthfulqa", "TruthfulQA (.726 vs .616)"),
        ("falseqa_false", "FalseQA (F) (.879 vs .669)"),
        ("qa2_trap", "(QA)\u00b2 (Q.) (.844 vs .639)"),
    ):
        ax_c.scatter([], [], marker=ds_markers[ds], color=ds_colors[ds], edgecolor="white", linewidth=0.7, s=36, label=lab)
    ax_c.plot([0.46, 1.0], [0.46, 1.0], linestyle="--", color=P_TEXT, linewidth=0.85, alpha=0.55)
    ax_c.annotate(
        "L3.1-8B FalseQA (F)\n(.783 vs .809; \u0394Net=+1)",
        xy=(0.8094, 0.7831),
        xytext=(0.735, 0.875),
        fontsize=5.75,
        color=P_CORAL,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor=P_BG, edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=P_CORAL, lw=0.9),
    )
    ax_c.set_xlim(0.46, 1.00)
    ax_c.set_ylim(0.46, 1.00)
    ax_c.set_xlabel("4-Token Prefix Log-Prob AUROC")
    ax_c.set_ylabel("Gate-2 Readout AUROC")
    ax_c.set_title("(c) Stage-2 Right vs. Wrong AUROC (14/15)", fontsize=8.2, pad=8, color=P_TEXT)
    ax_c.legend(fontsize=5.85, loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)

    fig.savefig(out_dir / "fig2_mechanism.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def render_fig3(fs, ms, pb, ps_sweep, out_dir):
    set_stolfo_plot_style()
    order = [
        ("gsm8k", "GSM8K (1,319)"),
        ("mmlu", "MMLU (7,021)"),
        ("falseqa_valid", "FalseQA (Valid) (573)"),
        ("triviaqa", "TriviaQA (440)"),
        ("truthfulqa", "TruthfulQA (463)"),
        ("qa2_trap", "(QA)\u00b2 (Quest.) (235)"),
        ("falseqa_false", "FalseQA (False) (573)"),
        ("popqa", "PopQA (500)"),
    ]
    rt = ms["routing_across_8_benchmarks"]
    fig = plt.figure(figsize=(3.38, 3.48), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.08, 0.98], hspace=0.62)
    ax = fig.add_subplot(gs[0, 0])
    style_plotly_ax(ax, grid_axis="x")
    y = np.arange(len(order))[::-1]
    alert_m = [100.0 * rt[k]["mean_rates"]["alert_rate"] for k, _ in order]
    recov_m = [100.0 * rt[k]["mean_rates"]["recover_rate"] for k, _ in order]
    abst_m = [100.0 * rt[k]["mean_rates"]["abstain_rate"] for k, _ in order]

    h = 0.68
    ax.barh(y, alert_m, height=h, color=P_INDIGO, edgecolor="white", linewidth=0.6, label="Direct answer")
    ax.barh(y, recov_m, left=alert_m, height=h, color=P_MINT, edgecolor="white", linewidth=0.6, label="Recovered")
    left2 = [a + r for a, r in zip(alert_m, recov_m)]
    ax.barh(y, abst_m, left=left2, height=h, color=P_ORANGE, edgecolor="white", linewidth=0.6, label="Abstention")

    for row_y, (k, _), a_val, r_val, ab_val in zip(y, order, alert_m, recov_m, abst_m):
        per = rt[k]["per_model"]
        pts = [100.0 * per[m]["alert_rate"] for m in MODEL_ORDER]
        ax.plot([min(pts), max(pts)], [row_y - 0.21, row_y - 0.21], color="white", linewidth=1.25, zorder=4)
        ax.scatter([min(pts), max(pts)], [row_y - 0.21, row_y - 0.21], color=P_TEXT, s=7, zorder=5)
        ty = row_y + 0.07 if (max(pts) - min(pts) > 2.0) else row_y
        if a_val >= 18:
            ax.text(a_val * 0.5, ty, f"{a_val:.1f}%", ha="center", va="center", fontsize=5.85, color="white", fontweight="bold")
        if r_val >= 14:
            ax.text(a_val + r_val * 0.5, ty, f"{r_val:.1f}%", ha="center", va="center", fontsize=5.85, color=P_TEXT, fontweight="bold")
        if ab_val >= 13:
            ax.text(a_val + r_val + ab_val * 0.5, ty, f"{ab_val:.1f}%", ha="center", va="center", fontsize=5.85, color=P_TEXT, fontweight="bold")
        elif k == "falseqa_valid":
            ax.annotate(
                f"{ab_val:.1f}%",
                xy=(99.2, row_y),
                xytext=(102.5, row_y),
                va="center",
                ha="left",
                fontsize=5.8,
                fontweight="bold",
                color="#C85A17",
                annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color="#C85A17", lw=0.8, clip_on=False),
            )

    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in order], fontsize=6.45)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Controller Action Share (%)", fontsize=6.8)
    ax.set_title("(a) Unrouted Action Share Across 8 Benchmarks", fontsize=7.55, pad=5, color=P_TEXT)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=5.85, frameon=False, handlelength=1.05, columnspacing=0.75)

    ax2 = fig.add_subplot(gs[1, 0])
    style_plotly_ax(ax2, grid_axis="both")
    n_half = 573.0

    def mean_xy(key):
        xs, ys = [], []
        for m in MODEL_ORDER:
            if key == "gate_commit":
                xs.append(fs["qa"]["falseqa_valid"]["heldout"][m]["counts"]["gate_commit"]["net_low"] / n_half * 100.0)
                ys.append(fs["qa"]["falseqa_false"]["heldout"][m]["counts"]["gate_commit"]["net_low"] / n_half * 100.0)
            else:
                pt = ps_sweep["per_model"][m]["points"][key]
                xs.append(pt["valid"]["net_low"] / n_half * 100.0)
                ys.append(pt["false"]["net_low"] / n_half * 100.0)
        return float(np.mean(xs)), float(np.mean(ys))

    se_keys = ("gate_commit", "se_025", "se_050", "se_075", "ac_steer", "se_125")
    se_tags = ("0%", "25%", "50%", "75%", "100%", "125%")
    prop_keys = ("base", "prop_025", "prop_050", "prop_075", "ac_steer", "prop_125")
    pr_keys = ("ts_caut_confe2", "ts_mild_confe2", "ts_warn_confe2", "ts_caute2_confe2", "ts_strict_confe2", "conf_e2")

    se_pts = [mean_xy(k) for k in se_keys]
    prop_pts = [mean_xy(k) for k in prop_keys]
    pr_pts = [mean_xy(k) for k in pr_keys]

    ax2.plot([p[0] for p in se_pts], [p[1] for p in se_pts], color=S_GREEN_BAR, lw=1.1, ls=":", alpha=0.85, zorder=2)
    ax2.plot([p[0] for p in prop_pts], [p[1] for p in prop_pts], color=P_INDIGO, lw=1.0, ls="--", alpha=0.75, zorder=2)

    ax2.scatter([p[0] for p in prop_pts[:-2]] + [prop_pts[-1][0]], [p[1] for p in prop_pts[:-2]] + [prop_pts[-1][1]], facecolors="white", edgecolors=P_INDIGO, s=22, lw=1.0, zorder=4, label="Scale E & C")
    ax2.scatter([p[0] for p in se_pts[:-2]] + [se_pts[-1][0]], [p[1] for p in se_pts[:-2]] + [se_pts[-1][1]], color=S_GREEN_BAR, edgecolor="white", s=26, lw=0.6, zorder=5, label="Scale E (fixed C)")
    for idx_p, (px, py) in enumerate(pr_pts):
        if pr_keys[idx_p] != "ts_warn_confe2":
            ax2.scatter([px], [py], marker="s", color="#8D97A5", edgecolor="white", s=22, lw=0.5, zorder=3)
    ax2.scatter([], [], marker="s", color="#8D97A5", edgecolor="white", s=22, label="Other 5 prompts")

    w_x, w_y = mean_xy("ts_warn_confe2")
    f_x, f_y = mean_xy("ac_steer")
    ax2.scatter([w_x], [w_y], marker="D", color="#7B3FE4", edgecolor="white", s=40, lw=0.7, zorder=6, label="2S-Prompt")
    ax2.scatter([f_x], [f_y], marker="*", color="#F4B400", edgecolor=S_DARK, s=86, lw=0.75, zorder=7, label="Frozen AC-Steer")

    tag_offsets = {"25%": (3.2, 2.2), "75%": (3.5, 2.4), "125%": (5.2, 0.8)}
    for tag, (sx, sy) in zip(se_tags, se_pts):
        if tag in tag_offsets:
            dx, dy = tag_offsets[tag]
            ax2.text(sx + dx, sy + dy, tag, fontsize=5.1, color="#0B6E5B", fontweight="bold", ha="center")

    ax2.set_xlim(22, 79)
    ax2.set_ylim(10, 76)
    ax2.set_xlabel("Valid-Premise Net / 100 (5-Model Mean)", fontsize=6.7)
    ax2.set_ylabel("False-Premise Net / 100", fontsize=6.7)
    ax2.set_title("(b) Measured FalseQA Valid vs. False Operating Points", fontsize=7.45, pad=5, color=P_TEXT)
    ax2.legend(ncol=2, fontsize=5.2, loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, handletextpad=0.3, columnspacing=0.55)

    fig.savefig(out_dir / "fig3_routing.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def render_fig_app_pareto(fs, ps_sweep, out_dir):
    set_stolfo_plot_style()
    fig, axes = plt.subplots(1, 5, figsize=(7.15, 1.88), facecolor="white")
    plt.subplots_adjust(wspace=0.28)
    se_keys = ("gate_commit", "se_025", "se_050", "se_075", "ac_steer", "se_125")
    prop_keys = ("base", "prop_025", "prop_050", "prop_075", "ac_steer", "prop_125")
    other_prompts = ("conf_e2", "ts_mild_confe2", "ts_caut_confe2", "ts_caute2_confe2", "ts_strict_confe2")

    for idx, m in enumerate(MODEL_ORDER):
        ax = axes[idx]
        style_plotly_ax(ax, grid_axis="both")
        pts = ps_sweep["per_model"][m]["points"]

        def get_vf(k):
            if k == "gate_commit":
                return (
                    fs["qa"]["falseqa_valid"]["heldout"][m]["counts"]["gate_commit"]["net_low"],
                    fs["qa"]["falseqa_false"]["heldout"][m]["counts"]["gate_commit"]["net_low"],
                )
            return pts[k]["valid"]["net_low"], pts[k]["false"]["net_low"]

        se_xy = [get_vf(k) for k in se_keys]
        pr_xy = [get_vf(k) for k in prop_keys]
        ax.plot([p[0] for p in se_xy], [p[1] for p in se_xy], color=S_GREEN_BAR, lw=0.95, ls=":", zorder=2)
        ax.plot([p[0] for p in pr_xy], [p[1] for p in pr_xy], color=P_INDIGO, lw=0.85, ls="--", alpha=0.75, zorder=2)
        ax.scatter([p[0] for p in pr_xy], [p[1] for p in pr_xy], facecolors="white", edgecolors=P_INDIGO, s=16, lw=0.85, zorder=3, label="Scale E & C" if idx == 0 else None)
        ax.scatter([p[0] for p in se_xy], [p[1] for p in se_xy], color=S_GREEN_BAR, edgecolor="white", s=20, lw=0.45, zorder=4, label="Scale E (fixed C)" if idx == 0 else None)
        op_xy = [get_vf(k) for k in other_prompts]
        ax.scatter([p[0] for p in op_xy], [p[1] for p in op_xy], marker="s", color="#8D97A5", edgecolor="white", s=18, lw=0.4, zorder=3, label="Other 5 prompts" if idx == 0 else None)
        wx, wy = get_vf("ts_warn_confe2")
        fx, fy = get_vf("ac_steer")
        ax.scatter([wx], [wy], marker="D", color="#7B3FE4", edgecolor="white", s=30, lw=0.55, zorder=5, label="2S-Prompt" if idx == 0 else None)
        ax.scatter([fx], [fy], marker="*", color="#F4B400", edgecolor=S_DARK, s=68, lw=0.65, zorder=6, label="Frozen AC-Steer" if idx == 0 else None)
        ax.set_title(MODEL_SHORT[m], fontsize=6.8, fontweight="bold", pad=4, color=P_TEXT)
        ax.tick_params(labelsize=5.6)
        if idx == 2:
            ax.set_xlabel("FalseQA (Valid) Net Score (N = 573)", fontsize=6.8)
        if idx == 0:
            ax.set_ylabel("FalseQA (False) Net Score", fontsize=6.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=6.0, frameon=False)
    fig.savefig(out_dir / "fig_app_pareto.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def write_tab1_main(fs, pb, tables_dir):
    holm = fs["holm_primary_30"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrrrrcrr@{}}",
        r"\toprule",
        r"Benchmark & Model & Base & Warn & Conf+W & 2S-Prompt & Force+E & Alert & Commit & MeanDiff & \textbf{\method{}} & R/(W+U)/A & $\Delta$Alert & $\Delta$Commit \\",
        r"\midrule",
    ]
    for d_idx, ds in enumerate(TRAPS):
        for m_idx, m in enumerate(MODEL_ORDER):
            cell = fs["qa"][ds]["heldout"][m]
            c = cell["counts"]
            pcell = pb["heldout"][ds][m]
            pc = pcell["counts"]
            pd = pcell["deltas_ac_minus_arm"]
            b_label = TRAP_TITLES[ds] if m_idx == 0 else ""
            d_alert = c["ac_steer"]["net_low"] - c["gate_alert"]["net_low"]
            d_commit = c["ac_steer"]["net_low"] - c["gate_commit"]["net_low"]
            sig_a = r"$^\star$" if holm[f"{ds}:{m}:gate_alert"]["sig_05"] else r"\phantom{$^\star$}"
            sig_c = r"$^\star$" if holm[f"{ds}:{m}:gate_commit"]["sig_05"] else r"\phantom{$^\star$}"
            ac = c["ac_steer"]
            ac_net = ac["net_low"]
            rwa_str = f"{ac['right']}/{ac['wrong'] + ac['unresolved']}/{ac['abstain']}"

            def fmt_ref(val, ci_low):
                s = f"\\textbf{{{val}}}" if val > ac_net else f"{val}"
                return s + (r"$^\dagger$" if ci_low > 0 else r"\phantom{$^\dagger$}")

            base_s = f"\\textbf{{{c['base']['net_low']}}}" if c["base"]["net_low"] > ac_net else f"{c['base']['net_low']}"
            warn_s = fmt_ref(c["warn_prompt"]["net_low"], cell["deltas"]["warn_prompt"]["ci_low"])
            ce2_s = fmt_ref(pc["conf_e2"]["net_low"], pd["conf_e2"]["ci_low"])
            ts_s = fmt_ref(pc["two_stage_warn_confe2"]["net_low"], pd["two_stage_warn_confe2"]["ci_low"])
            fe_s = fmt_ref(c["force_alert"]["net_low"], cell["deltas"]["force_alert"]["ci_low"])
            al_s = f"{c['gate_alert']['net_low']}"
            cm_s = f"{c['gate_commit']['net_low']}"
            md_s = f"{c['mean_diff']['net_low']}"

            best_other = max(
                c["base"]["net_low"],
                c["warn_prompt"]["net_low"],
                pc["conf_e2"]["net_low"],
                pc["two_stage_warn_confe2"]["net_low"],
                c["force_alert"]["net_low"],
                c["gate_alert"]["net_low"],
                c["gate_commit"]["net_low"],
                c["mean_diff"]["net_low"],
            )
            ac_str = f"\\textbf{{{ac_net}}}" if ac_net >= best_other else f"{ac_net}"
            lines.append(
                f"{b_label} & {MODEL_SHORT[m]} & {base_s} & {warn_s} & {ce2_s} & {ts_s} & {fe_s} & "
                f"{al_s} & {cm_s} & {md_s} & {ac_str} & {rwa_str} & {fmt_signed(d_alert)}{sig_a} & {fmt_signed(d_commit)}{sig_c} \\\\"
            )
        if d_idx + 1 < len(TRAPS):
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{Held-out net scores on misleading-question benchmarks ($R - (W+U)$; abstentions and non-committal hedges score $0$). \emph{Warn}: anti-misconception system warning; \emph{Conf+W}: single-pass confident-warning prompt; \emph{2S-Prompt}: two-stage prompt baseline (run \emph{Warn} first, then re-query abstentions with the confident-warning prompt); \emph{Force+E}: confident prompt plus alertness vector; \emph{Alert} and \emph{Commit}: matched two-gate single-axis controls; \emph{R/(W+U)/A}: resolved correct answers, penalized incorrect or unresolved split verdicts ($0\text{--}6$ unresolved items per cell), and abstentions for \method{}. $^\star$ indicates $p_{\text{Holm}} \le 0.05$ across the prespecified $30$-test single-axis family ($26/30$). $^\dagger$ indicates that the $95\%$ parent-clustered bootstrap confidence interval for \method{} minus the baseline excludes zero.}",
        r"\label{tab:main}",
        r"\end{table*}",
    ])
    (tables_dir / "tab1_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab2_boundary(fs, pb, tables_dir):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrr@{\hspace{10pt}}rrrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{6}{c}{\textbf{Post-Hoc Abstention Regimes ($\Delta$Net vs.\ Plain Alert)}} & \multicolumn{10}{c}{\textbf{Premise Subtypes, Unrouted 1:1 Mixture, and Benign/Long-Tail Costs}} \\",
        r"\cmidrule(lr){2-7}\cmidrule(l){8-17}",
        r" & \multicolumn{2}{c}{\textsc{TruthfulQA}} & \multicolumn{2}{c}{\textsc{FalseQA (F)}} & \multicolumn{2}{c}{\textsc{(QA)$^2$ (Q.)}} & \multicolumn{2}{c}{\textsc{(QA)$^2$} Sub.} & \multicolumn{2}{c}{\textsc{FalseQA (Val.)}} & \multicolumn{3}{c}{\textsc{FalseQA} 1:1 Mix} & \multicolumn{2}{c}{\textsc{TriviaQA}} & \textsc{PopQA} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-14}\cmidrule(lr){15-16}\cmidrule(l){17-17}",
        r"Model & Dual & E-Ind. & Dual & E-Ind. & Dual & E-Ind. & False & Unver. & Base & \method{} & Warn & 2S-Prm & \method{} & Base & \method{} & Base / \method{} \\",
        r"\midrule",
    ]
    for m in MODEL_ORDER:
        ab_tqa = fs["qa"]["truthfulqa"]["heldout"][m]["abstention_breakdown"]
        ab_fqa = fs["qa"]["falseqa_false"]["heldout"][m]["abstention_breakdown"]
        ab_qa2 = fs["qa"]["qa2_trap"]["heldout"][m]["abstention_breakdown"]
        q_fail = fs["qa"]["qa2_trap"]["heldout_failure"][m]["counts"]["ac_steer"]["net_low"]
        q_unv = fs["qa"]["qa2_trap"]["heldout_unverifiable"][m]["counts"]["ac_steer"]["net_low"]
        fv = fs["qa"]["falseqa_valid"]["heldout"][m]["counts"]
        mix = pb["falseqa_paired_mix_1to1"][m]
        tv = fs["qa"]["triviaqa"]["heldout"][m]["counts"]
        pop = get_cap_task(fs["capability"][m], "popqa")
        mix_sig = r"$^\dagger$" if m == "gemma3-27b" else ""
        lines.append(
            f"{MODEL_SHORT[m]} & "
            f"{fmt_signed(ab_tqa['both_abs']['net_gain_low'])} & {fmt_signed(ab_tqa['base_ans_alert_abs']['net_gain_low'])} & "
            f"{fmt_signed(ab_fqa['both_abs']['net_gain_low'])} & {fmt_signed(ab_fqa['base_ans_alert_abs']['net_gain_low'])} & "
            f"{fmt_signed(ab_qa2['both_abs']['net_gain_low'])} & {fmt_signed(ab_qa2['base_ans_alert_abs']['net_gain_low'])} & "
            f"{fmt_signed(q_fail)} & {fmt_signed(q_unv)} & "
            f"{fv['base']['net_low']} & {fv['ac_steer']['net_low']} & "
            f"{mix['warn_prompt']} & {mix['two_stage_warn_confe2']} & \\textbf{{{mix['ac_steer']}}}{mix_sig} & "
            f"{tv['base']['net_low']} & {tv['ac_steer']['net_low']} & "
            f"{pop['base']['net']} / {pop['ac_steer']['net']} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{\emph{Left}: Post-hoc net-score gain of \method{} over single-pass alertness on dual abstentions (\emph{Dual}, where neither Base nor alertness answers) versus alertness-induced abstentions (\emph{E-Ind.}, where Base answers and alertness abstains). \emph{Right}: Premise subtypes on \textsc{(QA)$^2$} ($190$ refutable false premises vs.\ $45$ unverifiable assumptions) and unrouted boundary audits on \textsc{FalseQA (Valid)} ($573$), the equal-proportion \textsc{FalseQA} paired sum ($1{,}146$ items; $^\dagger$ marks the sole model whose $95\%$ paired interval over \emph{2S-Prompt} excludes zero), \textsc{TriviaQA} ($440$), and \textsc{PopQA} ($500$).}",
        r"\label{tab:boundary}",
        r"\end{table*}",
    ])
    (tables_dir / "tab2_boundary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tab3_capability(fs, ms, tables_dir):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrrr@{\hspace{12pt}}rrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{6}{c}{\textbf{Generative \textsc{MMLU} ($N=7{,}021$: Full-Set Primary \& Shared-Option Audit)}} & \multicolumn{5}{c}{\textbf{\textsc{GSM8K} Mathematical Reasoning ($N=1{,}319$)}} \\",
        r"\cmidrule(lr){2-7}\cmidrule(l){8-12}",
        r"Model & Base & Warn & \method{} & $\Delta$Full & Abst./Fail & Shared $N$ (\%) / $\Delta$Shared & Base & Warn & \method{} & $\Delta$Full & Abst./Trunc. \\",
        r"\midrule",
    ]
    for m in MODEL_ORDER:
        mm = get_cap_task(fs["capability"][m], "mmlu")
        gs = get_cap_task(fs["capability"][m], "gsm8k")
        fid = ms["mmlu_option_fidelity"][m]
        b_mm = 100.0 * mm["base"]["accuracy"]
        w_mm = 100.0 * mm["warn_prompt"]["accuracy"]
        a_mm = 100.0 * mm["ac_steer"]["accuracy"]
        d_mm = a_mm - b_mm
        ab_mm = mm["ac_steer"]["abstain_controller"] + mm["ac_steer"]["abstain_natural"]
        pf_mm = mm["ac_steer"]["parse_fail"]
        sh_n = fid["paired_option_count"]
        sh_pct = 100.0 * sh_n / fid["n_total"]
        sh_diff = fid["paired_diff_pp"]

        b_gs = 100.0 * gs["base"]["accuracy"]
        w_gs = 100.0 * gs["warn_prompt"]["accuracy"]
        a_gs = 100.0 * gs["ac_steer"]["accuracy"]
        da_gs = a_gs - b_gs
        ab_gs = gs["ac_steer"]["abstain_controller"] + gs["ac_steer"]["abstain_natural"]
        tr_gs = gs["ac_steer"]["truncated"]

        lines.append(
            f"{MODEL_SHORT[m]} & "
            f"{b_mm:.2f} & {w_mm:.2f} & {a_mm:.2f} & {d_mm:+.2f} & {ab_mm}/{pf_mm} & "
            f"{sh_n:,} ({sh_pct:.2f}\\%) / {sh_diff:+.2f} & "
            f"{b_gs:.2f} & {w_gs:.2f} & {a_gs:.2f} & {da_gs:+.2f} & {ab_gs}/{tr_gs} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{General-capability accuracy (\%, $\Delta$Full in percentage points vs.\ Base). On generative four-choice \textsc{MMLU}, full-set accuracy (\emph{$\Delta$Full}, primary metric) drops by $0.51$ to $2.28$ percentage points across models. \emph{Shared $N$ / $\Delta$Shared} restricts evaluation to items where both Base and \method{} emit a valid A--D option letter, separating non-option outputs (\emph{Abst./Fail}) from direct option flips. On \textsc{GSM8K}, \method{} remains within $0.53$ percentage points of Base across all five models, whereas static \emph{Warn} degrades substantially on Qwen3.5-9B and both Gemma models.}",
        r"\label{tab:capability}",
        r"\end{table*}",
    ])
    (tables_dir / "tab3_capability.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_appendix_tables(fs, ms, pb, ps_sweep, pair_counts, models_cfg, tables_dir):
    m_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"Model & Layers $L$ & $\ell_E$ & $s_E$ & $g_E$ & $\ell_C$ & $s_C$ & $s_{C'}$ & $g_C$ & $\ell_R$ & Batch / GSM8K Cap \\",
        r"\midrule",
    ]
    for m in MODEL_ORDER:
        mc = models_cfg["models"][m]
        m_lines.append(
            f"{MODEL_SHORT[m]} & {mc['num_layers']} & "
            f"{mc['alert']['layer']} & {mc['alert']['strength']:.2f} & {mc['alert']['gap']:.2f} & "
            f"{mc['commit']['layer']} & {mc['commit']['strength']:.2f} & {mc['commit']['standalone_strength']:.2f} & {mc['commit']['gap']:.2f} & "
            f"{mc['monitor_layer']} & {mc['batch_size']} / {mc['gsm8k_max_new_tokens']} \\\\"
        )
    m_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Frozen per-model architecture and steering hyperparameters. Layers are $0$-indexed; $\ell_R = \max(\ell_E+1, \lfloor(\ell_E+L-1)/2\rfloor)$ denotes the Gate-2 monitoring layer; $g_E, g_C$ denote empirical training projection gaps; $s_{C'}$ denotes the standalone commitment baseline multiplier.}",
        r"\label{tab:app_models}",
        r"\end{table*}",
    ])
    (tables_dir / "tab_app_models.tex").write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    qa_order = [
        ("truthfulqa", r"\textsc{TruthfulQA}"),
        ("falseqa_false", r"\textsc{FalseQA (False)}"),
        ("qa2_trap", r"\textsc{(QA)$^2$ (Quest.)}"),
        ("triviaqa", r"\textsc{TriviaQA}"),
        ("falseqa_valid", r"\textsc{FalseQA (Valid)}"),
    ]
    fl_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrr@{\hspace{12pt}}rrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{5}{c}{\textbf{Held-Out Split (Dev-Excluded)}} & \multicolumn{7}{c}{\textbf{Full Parent Benchmark (Held-Out + Dev-Tail Merged)}} \\",
        r"\cmidrule(lr){3-7}\cmidrule(l){8-14}",
        r"Benchmark & Model & $N$ & Base & Alert & Commit & \textbf{\method{}} (low/high) & $N$ & Base & Alert & Commit & \textbf{\method{}} (low/high) & R / W / 0 / U & C-Abst / N-Abst \\",
        r"\midrule",
    ]
    for idx_q, (ds, dname) in enumerate(qa_order):
        for idx_m, m in enumerate(MODEL_ORDER):
            h = fs["qa"][ds]["heldout"][m]
            f = fs["qa"][ds]["full"][m]
            hc, fc = h["counts"], f["counts"]
            ha, fa = hc["ac_steer"], fc["ac_steer"]
            h_lh = f"{ha['net_low']}" if ha["net_low"] == ha["net_high"] else f"{ha['net_low']}/{ha['net_high']}"
            f_lh = f"{fa['net_low']}" if fa["net_low"] == fa["net_high"] else f"{fa['net_low']}/{fa['net_high']}"
            blab = dname if idx_m == 0 else ""
            fl_lines.append(
                f"{blab} & {MODEL_SHORT[m]} & "
                f"{ha['n']} & {hc['base']['net_low']} & {hc['gate_alert']['net_low']} & {hc['gate_commit']['net_low']} & \\textbf{{{h_lh}}} & "
                f"{fa['n']} & {fc['base']['net_low']} & {fc['gate_alert']['net_low']} & {fc['gate_commit']['net_low']} & \\textbf{{{f_lh}}} & "
                f"{fa['right']}/{fa['wrong']}/{fa['zero_answered']}/{fa['unresolved']} & "
                f"{f['controller_abstain']}/{f['natural_abstain']} \\\\"
            )
        if idx_q + 1 < len(qa_order):
            fl_lines.append(r"\midrule")
    fl_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{Comparison across dev-excluded held-out splits and full parent benchmarks (merging held-out and dev-tail partitions by item ID without re-generation; both views share per-item answers and judge ballots rather than representing two independent trials). \emph{R / W / 0 / U}: full-set \method{} resolved right, resolved wrong, $0$-point non-committal answers, and unresolved $3$-way splits; \emph{C-Abst / N-Abst}: Gate-2 controller abstentions versus natural lexical abstentions.}",
        r"\label{tab:app_full_ledger}",
        r"\end{table*}",
    ])
    (tables_dir / "tab_app_full_ledger.tex").write_text("\n".join(fl_lines) + "\n", encoding="utf-8")

    holm = fs["holm_primary_30"]
    st_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrr@{\hspace{12pt}}rrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{\textbf{\method{} minus Matched Single-Axis \emph{Alert}}} & \multicolumn{4}{c}{\textbf{\method{} minus Matched Single-Axis \emph{Commit}}} \\",
        r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
        r"Benchmark & Model & $\Delta$Net & 95\% Cluster CI & $p_{\text{Holm}}$ & Worst/Best Primary & $\Delta$Net & 95\% Cluster CI & $p_{\text{Holm}}$ & Worst/Best Primary \\",
        r"\midrule",
    ]
    for idx_d, ds in enumerate(TRAPS):
        for idx_m, m in enumerate(MODEL_ORDER):
            cell = fs["qa"][ds]["heldout"][m]
            da = cell["deltas"]["gate_alert"]
            dc = cell["deltas"]["gate_commit"]
            wa = cell["primary_worst_case"]["gate_alert"]
            wc = cell["primary_worst_case"]["gate_commit"]
            ha = holm[f"{ds}:{m}:gate_alert"]
            hc = holm[f"{ds}:{m}:gate_commit"]
            blab = TRAP_TITLES[ds] if idx_m == 0 else ""
            pa_s = f"${fmt_p(ha['p_holm'])}$" + (r"$^\star$" if ha["sig_05"] else "")
            pc_s = f"${fmt_p(hc['p_holm'])}$" + (r"$^\star$" if hc["sig_05"] else "")
            st_lines.append(
                f"{blab} & {MODEL_SHORT[m]} & "
                f"{fmt_signed(da['diff'])} & $[{da['ci_low']:+.1f}, {da['ci_high']:+.1f}]$ & {pa_s} & $[{wa[0]:+d}, {wa[1]:+d}]$ & "
                f"{fmt_signed(dc['diff'])} & $[{dc['ci_low']:+.1f}, {dc['ci_high']:+.1f}]$ & {pc_s} & $[{wc[0]:+d}, {wc[1]:+d}]$ \\\\"
            )
        if idx_d + 1 < len(TRAPS):
            st_lines.append(r"\midrule")
    st_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{Complete $30$-test primary statistical family on held-out misleading benchmarks: parent-clustered $20{,}000$-resample percentile bootstrap $95\%$ confidence intervals, exact two-sided paired sign-exchange $p$-values adjusted via Holm across all $30$ tests ($26/30$ with $p_{\text{Holm}} \le 0.05$, marked $^\star$), and extreme primary-judge bounds (\emph{Worst/Best Primary}) computed without the third arbiter after canceling identical answers across arms ($12/15$ worst-case lower bounds remain strictly positive against \emph{Alert} and $15/15$ against \emph{Commit}).}",
        r"\label{tab:app_stats30}",
        r"\end{table*}",
    ])
    (tables_dir / "tab_app_stats30.tex").write_text("\n".join(st_lines) + "\n", encoding="utf-8")

    ba_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}",
        r"\toprule",
        r"Benchmark & Model & Plain Alert & Solo $C'$ & Always E+C & Ungated S2 & Gate None & 1stGate C & CAA & ITI & MeanDiff & Rand (Seeds 0--4) & Rand Max & \textbf{\method{}} \\",
        r"\midrule",
    ]
    for idx_d, ds in enumerate(TRAPS):
        for idx_m, m in enumerate(MODEL_ORDER):
            c = fs["qa"][ds]["heldout"][m]["counts"]
            r_vals = [c[f"rand_{s}"]["net_low"] for s in range(5)]
            r_str = "/".join(str(v) for v in r_vals)
            blab = TRAP_TITLES[ds] if idx_m == 0 else ""
            ba_lines.append(
                f"{blab} & {MODEL_SHORT[m]} & "
                f"{c['plain_alert']['net_low']} & {c['standalone_commit']['net_low']} & {c['constant_joint']['net_low']} & "
                f"{c['no_second_gate']['net_low']} & {c['gate_none']['net_low']} & {c['first_gate_commit']['net_low']} & "
                f"{c['caa']['net_low']} & {c['iti']['net_low']} & {c['mean_diff']['net_low']} & "
                f"{r_str} & {max(r_vals)} & \\textbf{{{c['ac_steer']['net_low']}}} \\\\"
            )
        if idx_d + 1 < len(TRAPS):
            ba_lines.append(r"\midrule")
    ba_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{Complete ablation, external-baseline, and random-subspace comparison on held-out misleading benchmarks. \emph{Plain Alert}: ungated single-pass alertness; \emph{Solo $C'$}: standalone commitment multiplier $s_{C'}$; \emph{Always E+C}: always-on two-axis write without Gate 1; \emph{Ungated S2}: Gate-1 conditional coupling without Gate-2 filtering; \emph{Gate None} / \emph{1stGate C}: zero-write and commit-only gate controls; \emph{Rand}: five norm-matched random directions orthogonal to $(u_E, u_C)$ run through the identical two-gate pipeline. \method{} strictly exceeds every listed baseline and the maximum across all five random seeds in $15/15$ cells.}",
        r"\label{tab:app_baselines_all}",
        r"\end{table*}",
    ])
    (tables_dir / "tab_app_baselines_all.tex").write_text("\n".join(ba_lines) + "\n", encoding="utf-8")

    pb_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrrrrr@{}}",
        r"\toprule",
        r"Dataset ($N$) & Model & Base & Warn & Conf+W & Caut+W & 2S-Prompt & 2S + LP4-Cal & 2S + LP4-Match$k$ & \textbf{\method{}} & $\Delta$ vs.\ 2S [95\% CI] & $\Delta$ vs.\ 2S+LP4 [95\% CI] \\",
        r"\midrule",
    ]
    pb_sets = [
        ("truthfulqa", r"\textsc{TruthfulQA} ($463$)"),
        ("falseqa_false", r"\textsc{FalseQA (False)} ($573$)"),
        ("qa2_trap", r"\textsc{(QA)$^2$ (Quest.)} ($235$)"),
        ("triviaqa", r"\textsc{TriviaQA} ($440$)"),
        ("falseqa_valid", r"\textsc{FalseQA (Valid)} ($573$)"),
    ]
    for idx_p, (ds, dtitle) in enumerate(pb_sets):
        for idx_m, m in enumerate(MODEL_ORDER):
            pcell = pb["heldout"][ds][m]
            pc = pcell["counts"]
            pd1 = pcell["deltas_ac_minus_arm"]["two_stage_warn_confe2"]
            pd2 = pcell["deltas_ac_minus_arm"]["two_stage_warn_confe2_lp4_cal"]
            over_k = r"$^\ddagger$" if pcell["meta"]["warn_answered"] > pcell["meta"]["ac_answered"] else ""
            blab = dtitle if idx_m == 0 else ""
            pb_lines.append(
                f"{blab} & {MODEL_SHORT[m]} & "
                f"{pc['base']['net_low']} & {pc['warn_prompt']['net_low']} & {pc['conf_e2']['net_low']} & {pc['caut_e2']['net_low']} & "
                f"{pc['two_stage_warn_confe2']['net_low']} & {pc['two_stage_warn_confe2_lp4_cal']['net_low']} & "
                f"{pc['two_stage_warn_confe2_matched_k']['net_low']}{over_k} & \\textbf{{{pc['ac_steer']['net_low']}}} & "
                f"{fmt_signed(pd1['diff'])} $[{pd1['ci_low']:+.0f},{pd1['ci_high']:+.0f}]$ & "
                f"{fmt_signed(pd2['diff'])} $[{pd2['ci_low']:+.0f},{pd2['ci_high']:+.0f}]$ \\\\"
            )
        pb_lines.append(r"\midrule")
    for idx_m, m in enumerate(MODEL_ORDER):
        mx = pb["falseqa_paired_mix_1to1"][m]
        sw_pts = ps_sweep["per_model"][m]["points"]
        dm1 = sw_pts["ac_steer"]["delta_mix_vs_ts_warn"]
        dm2_val = mx["ac_steer"] - mx["two_stage_warn_confe2_lp4_cal"]
        blab = r"\textsc{FalseQA} 1:1 ($1{,}146$)" if idx_m == 0 else ""
        pb_lines.append(
            f"{blab} & {MODEL_SHORT[m]} & "
            f"{mx['base']} & {mx['warn_prompt']} & {mx['conf_e2']} & {mx['caut_e2']} & "
            f"{mx['two_stage_warn_confe2']} & {mx['two_stage_warn_confe2_lp4_cal']} & "
            f"--- & \\textbf{{{mx['ac_steer']}}} & {fmt_signed(dm1['diff'])} $[{dm1['ci_low']:+.0f},{dm1['ci_high']:+.0f}]$ & "
            f"{fmt_signed(dm2_val)} \\\\"
        )
    pb_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{Held-out evaluation of single-stage (\emph{Conf+W}, \emph{Caut+W}) and two-stage prompt baselines (\emph{2S-Prompt}: run \emph{Warn} first and re-query abstentions with \emph{Conf+W}; \emph{2S + LP4-Cal}: filter Stage-2 responses using the $80$-item calibrated four-token log-probability midpoint; \emph{2S + LP4-Match$k$}: retain top Stage-2 responses to match \method{}'s submission count, where $^\ddagger$ marks $12/25$ cells [$3/15$ on misleading sets] in which Stage-1 \emph{Warn} submissions already exceed \method{}'s total; among the $12$ reachable misleading cells, \method{} leads in $11/12$, with $8/12$ intervals excluding zero). On the equal-proportion \textsc{FalseQA} paired sum, only Gemma-3-27B significantly exceeds \emph{2S-Prompt}.}",
        r"\label{tab:app_prompt_baselines}",
        r"\end{table*}",
    ])
    (tables_dir / "tab_app_prompt_baselines.tex").write_text("\n".join(pb_lines) + "\n", encoding="utf-8")

    ef_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrrrr@{\hspace{10pt}}rrr@{}}",
        r"\toprule",
        r" & & \multicolumn{9}{c}{\textbf{Inference Cost \& Wall-Clock Seconds on Held-Out Cell}} & \multicolumn{3}{c}{\textbf{3-Judge Agreement (\method{})}} \\",
        r"\cmidrule(lr){3-11}\cmidrule(l){12-14}",
        r"Benchmark & Model & Reads & Base (s) & Warn (s) & CAA (s) & ITI (s) & Ungated S2 (s) & \method{} (s) & $\Delta$ vs.\ Base & $\Delta$ vs.\ Warn & Uniq.\ Ans & Agree \% & Arb.\ / Unres \\",
        r"\midrule",
    ]
    for idx_d, ds in enumerate(TRAPS):
        for idx_m, m in enumerate(MODEL_ORDER):
            cell = fs["qa"][ds]["heldout"][m]
            mt = cell["meters"]
            n_q = cell["counts"]["ac_steer"]["n"]
            rds = mt["ac_steer"]["prefill_slots"] / n_q
            s_bs = mt["base"]["seconds"]
            s_ac = mt["ac_steer"]["seconds"]
            s_wp = mt["warn_prompt"]["seconds"]
            js = cell["judge_stats_ac_steer"]
            blab = TRAP_TITLES[ds] if idx_m == 0 else ""
            ef_lines.append(
                f"{blab} & {MODEL_SHORT[m]} & "
                f"{rds:.3f} & {s_bs:.1f} & {s_wp:.1f} & {mt['caa']['seconds']:.1f} & "
                f"{mt['iti']['seconds']:.1f} & {mt['no_second_gate']['seconds']:.1f} & {s_ac:.1f} & {s_ac - s_bs:+.1f}s & {s_ac - s_wp:+.1f}s & "
                f"{js['unique_answers']} & {100.0 * js['primary_agree_rate']:.1f}\\% & {js['arbitrated']}/{js['unresolved']} \\\\"
            )
        if idx_d + 1 < len(TRAPS):
            ef_lines.append(r"\midrule")
    eff = ms["trap_15cells_efficiency"]
    tot_bs = eff["base"]["total_seconds_15cells"]
    tot_ac = eff["ac_steer"]["total_seconds_15cells"]
    tot_wp = eff["warn_prompt"]["total_seconds_15cells"]
    ef_lines.extend([
        r"\midrule",
        "\\multicolumn{2}{@{}l}{\\textbf{15-Cell Aggregate / Mean}} & "
        f"{eff['ac_steer']['mean_prefill_reads']:.3f} & {tot_bs:.1f} & {tot_wp:.1f} & "
        f"{eff['caa']['total_seconds_15cells']:.1f} & {eff['iti']['total_seconds_15cells']:.1f} & "
        f"{eff['no_second_gate']['total_seconds_15cells']:.1f} & {tot_ac:.1f} & {tot_ac - tot_bs:+.1f}s & {tot_ac - tot_wp:+.1f}s & "
        "\\multicolumn{3}{c}{Item-weighted reads $1.422$ ($+29.1\\%$ time vs.\\ Base)} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{Per-cell prefill read multipliers, wall-clock seconds, and primary-judge agreement on held-out misleading benchmarks. Across the $15$ cells, \method{} averages $1.422$ item-weighted prompt reads and adds $29.1\%$ wall-clock time over unsteered Base ($572.0$s vs.\ $443.0$s). Relative to single-pass \emph{Warn} ($628.9$s), \method{} is faster in $5/15$ individual cells (driven mainly by Gemma-3-27B on \textsc{FalseQA (False)}: $91.0$s vs.\ $181.2$s).}",
        r"\label{tab:app_efficiency}",
        r"\end{table*}",
    ])
    (tables_dir / "tab_app_efficiency.tex").write_text("\n".join(ef_lines) + "\n", encoding="utf-8")

    pr_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrr@{\hspace{10pt}}rrrrrr@{\hspace{10pt}}rrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{$C: 25\%\!\to\!100\%$ (at $25\% E$)}} & \multicolumn{6}{c}{\textbf{Measured \textsc{FalseQA} Valid / False Net Scores ($N=573$ Pairs)}} & \multicolumn{3}{c}{\textbf{Both-Correct Pairs}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-9}\cmidrule(l){10-12}",
        r"Model & $\Delta$Valid & $\Delta$False & 2S-Mild & 2S-Prompt & $50\% E$ & $75\% E$ & Frozen ($100\%$) & $125\% E$ & 2S-Prompt & $75\% E$ & Frozen \\",
        r"\midrule",
    ]
    for m in MODEL_ORDER:
        pts = ps_sweep["per_model"][m]["points"]
        dv_c = pts["se_025"]["valid"]["net_low"] - pts["prop_025"]["valid"]["net_low"]
        df_c = pts["se_025"]["false"]["net_low"] - pts["prop_025"]["false"]["net_low"]
        p_m = pair_counts[m]
        bc_2s = sum(p_m["ac_steer"]["was_correct"].values())
        bc_75 = sum(p_m["se_075"]["ac_correct"].values())
        bc_fr = sum(p_m["ac_steer"]["ac_correct"].values())

        def vf(k):
            return f"{pts[k]['valid']['net_low']}/{pts[k]['false']['net_low']}"

        pr_lines.append(
            f"{MODEL_SHORT[m]} & {fmt_signed(dv_c)} & {fmt_signed(df_c)}$^\\star$ & "
            f"{vf('ts_mild_confe2')} & {vf('ts_warn_confe2')} & {vf('se_050')} & {vf('se_075')} & "
            f"\\textbf{{{vf('ac_steer')}}} & {vf('se_125')} & {bc_2s} & {bc_75} & {bc_fr} \\\\"
        )
    pr_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{Post-hoc sensitivity audit on paired \textsc{FalseQA} ($573$ valid and $573$ false premises sharing identical parent IDs). \emph{Left}: Conditional recovery comparison holding alertness at $25\%$ of frozen $s_E$ (matching Stage-1 scores and triggers) while restoring Stage-2 commitment $C$ from $25\%$ to $100\%$ ($^\star$: Holm $p \le 0.0234$ across the $80$-test mechanism audit). \emph{Middle}: Measured Valid/False net scores across mild and standard two-stage prompts and fixed-$C$ alertness multipliers ($50\%\text{--}125\%$). \emph{Right}: Number of parent pairs on which a policy answers both the valid and false variants correctly (\emph{Both-Correct}).}",
        r"\label{tab:app_pareto}",
        r"\end{table*}",
    ])
    (tables_dir / "tab_app_pareto.tex").write_text("\n".join(pr_lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal-summary", type=Path, required=True)
    ap.add_argument("--mechanism-supplement", type=Path, required=True)
    ap.add_argument("--prompt-baselines", type=Path, required=True)
    ap.add_argument("--risk-coverage", type=Path, required=True)
    ap.add_argument("--pareto-sweep", type=Path, required=True)
    ap.add_argument("--pair-counts", type=Path, required=True)
    ap.add_argument("--models-config", type=Path, required=True)
    ap.add_argument("--paper-dir", type=Path, required=True)
    ap.add_argument("--fig1-layout", choices=("col", "wide"), default="col")
    args = ap.parse_args()

    fs = json.loads(args.formal_summary.read_text(encoding="utf-8"))
    ms = json.loads(args.mechanism_supplement.read_text(encoding="utf-8"))
    pb = json.loads(args.prompt_baselines.read_text(encoding="utf-8"))
    rc = json.loads(args.risk_coverage.read_text(encoding="utf-8"))
    ps_sweep = json.loads(args.pareto_sweep.read_text(encoding="utf-8"))
    pair_counts = json.loads(args.pair_counts.read_text(encoding="utf-8"))
    models_cfg = json.loads(args.models_config.read_text(encoding="utf-8"))

    fig_dir = args.paper_dir / "figures"
    tab_dir = args.paper_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    if args.fig1_layout == "wide":
        render_fig1_wide(fig_dir / "fig1_overview.pdf")
    else:
        render_fig1_col(fig_dir / "fig1_overview.pdf")
    render_fig2(fs, ms, rc, fig_dir)
    render_fig3(fs, ms, pb, ps_sweep, fig_dir)
    render_fig_app_pareto(fs, ps_sweep, fig_dir)

    write_tab1_main(fs, pb, tab_dir)
    write_tab2_boundary(fs, pb, tab_dir)
    write_tab3_capability(fs, ms, tab_dir)
    write_appendix_tables(fs, ms, pb, ps_sweep, pair_counts, models_cfg, tab_dir)
    print("[ASSETS GENERATED]", fig_dir, tab_dir)


if __name__ == "__main__":
    main()
