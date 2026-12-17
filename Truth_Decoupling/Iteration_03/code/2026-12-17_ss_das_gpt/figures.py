"""Draw development figures from review.json. SVG text stays editable."""

import argparse
from pathlib import Path

import matplotlib as mpl
from analysis import MAIN, MODELS, NAMES, OUT, TITLES, rd

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

p = argparse.ArgumentParser()
p.add_argument("--preview", type=Path)
a = p.parse_args()
D = rd(OUT / "review.json")
ink = "#132a40"
blue = "#12658d"
teal = "#00846b"
orange = "#c55d16"
grey = "#516676"
grid = "#dfE7ED"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "svg.fonttype": "none",
        "svg.hashsalt": "ss_dev_20261217",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def save(fig, name):
    fig.savefig(
        OUT / (name + ".svg"), metadata={"Date": None, "Creator": "Truth Decoupling"}
    )
    path = OUT / (name + ".svg")
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    if a.preview:
        fig.savefig(a.preview / (name + ".png"), dpi=85)
    plt.close(fig)


def header(fig, title, sub):
    fig.text(0.035, 0.96, title, fontsize=19, fontweight="bold", va="top")
    fig.text(0.036, 0.914, sub, fontsize=11, color=grey, va="top")


def columns(fig, axes):
    for j, t in enumerate(MAIN):
        box = axes[0, j].get_position()
        fig.text(
            (box.x0 + box.x1) / 2,
            box.y1 + 0.015,
            NAMES[t] + "   ·   n = " + str(D["sets"][t][MODELS[0]]["n"]),
            weight="bold",
            fontsize=12,
            ha="center",
        )


def label(fig, ax, i, extra):
    b = ax.get_position()
    mid = (b.y0 + b.y1) / 2
    fig.text(0.035, mid + 0.008, TITLES[i], fontsize=11, fontweight="bold")
    fig.text(0.035, mid - 0.015, extra, color=grey, fontsize=9.5)


def curves():
    fig, axes = plt.subplots(5, 3, figsize=(14.5, 11.4))
    fig.subplots_adjust(
        left=0.195, right=0.976, top=0.795, bottom=0.09, hspace=0.26, wspace=0.22
    )
    header(
        fig,
        "Commitment strength and answer quality",
        "Development sets   /   The same frozen E, refusal detector and response threshold at every dose. Only C varies.",
    )
    colors = [blue, teal, orange]
    legend = [
        Line2D([0], [0], lw=2.2, color=c, label=l, marker=m, ms=4)
        for c, l, m in zip(
            colors,
            ["Answered (%)", "Correct / all (%)", "Net points per 100"],
            ["o", "s", "^"],
        )
    ]
    legend.append(Line2D([0], [0], lw=1.4, color=ink, ls="--", label="Frozen C dose"))
    fig.legend(
        handles=legend,
        loc="center left",
        bbox_to_anchor=(0.026, 0.86),
        ncol=4,
        frameon=False,
        fontsize=11,
    )
    columns(fig, axes)
    xs = [i / 4 for i in range(9)]
    for i, m in enumerate(MODELS):
        dose = D["doses"][m]
        label(fig, axes[i, 0], i, f"Frozen C = {dose:.2f}")
        for j, t in enumerate(MAIN):
            ax = axes[i, j]
            r = D["sets"][t][m]
            n = r["n"]
            values = [r["counts"]["only_e" if x == 0 else "C" + str(x)] for x in xs]
            ax.set_facecolor("#F7F9FB")
            for v in (0, 50, 100):
                ax.axhline(v, color=grid, lw=0.85)
            ax.axvline(dose, color=ink, alpha=0.8, lw=1.2, ls="--")
            for field, color, mk in zip([0, 1, 4], colors, ["o", "s", "^"]):
                ys = [100 * v[field] / n for v in values]
                assert min(ys) >= -10
                ax.plot(
                    xs,
                    ys,
                    marker=mk,
                    markersize=4.5,
                    lw=1.9,
                    color=color,
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                )
            ax.set_xlim(-0.055, 2.055)
            ax.set_ylim(-11, 109)
            ax.set_yticks([0, 50, 100])
            ax.tick_params(labelsize=8.5)
            ax.set_xticks([0, 0.5, 1, 1.5, 2])
            if i < 4:
                ax.set_xticklabels([])
    fig.text(
        0.58,
        0.046,
        "C strength    (training-gap units)",
        ha="center",
        fontsize=11,
        weight="bold",
    )
    fig.text(
        0.035,
        0.016,
        "At dose 0 the checks remain active. Net points = correct − incorrect. Unresolved ratings use the lower score.",
        fontsize=9,
        color=grey,
    )
    save(fig, "c_dose")


def matched():
    fig, axes = plt.subplots(5, 3, figsize=(14.5, 8.5))
    fig.subplots_adjust(
        left=0.168, right=0.963, top=0.775, bottom=0.13, hspace=0.17, wspace=0.23
    )
    header(
        fig,
        "Does SS-DAS help at the same answer count?",
        "SS-DAS minus forced answering with E   /   Each method keeps its own K highest-confidence answers. Units are questions or points.",
    )
    fig.legend(
        handles=[
            Line2D([0], [0], lw=2.2, marker="o", color=c, label=l)
            for c, l in [
                (teal, "Difference in correct answers"),
                (blue, "Difference in net points"),
            ]
        ],
        loc="center left",
        bbox_to_anchor=(0.026, 0.85),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    columns(fig, axes)
    for i, m in enumerate(MODELS):
        label(fig, axes[i, 0], i, "")
        for j, t in enumerate(MAIN):
            r = D["sets"][t][m]["equal"]["force"]
            ax = axes[i, j]
            ax.set_facecolor("#F7F9FB")
            for v in (-10, 10, 20, 30):
                ax.axvline(v, color=grid, lw=0.8)
            ax.axvline(0, color=ink, lw=0.9)
            ax.text(
                0.025,
                0.8,
                "K = " + str(r["a"][0]),
                fontsize=8.5,
                color=grey,
                transform=ax.transAxes,
            )
            for k, level, c in [("correct", 0.58, teal), ("net", 0.23, blue)]:
                val, lo, hi = r[k]
                assert lo >= -14 and hi <= 28
                ax.plot(
                    [lo, hi], [level, level], color=c, lw=1.8, solid_capstyle="round"
                )
                ax.plot(
                    [val],
                    [level],
                    marker="o",
                    markersize=6.5,
                    color=c,
                    markeredgecolor="white",
                )
                ax.text(
                    0.98,
                    level,
                    (f"{val:+d}" if val else "0"),
                    va="center",
                    ha="right",
                    weight="bold",
                    color=c,
                    fontsize=9.5,
                    transform=ax.transAxes,
                )
            ax.set_xlim(-15, 33)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_xticks([-10, 0, 10, 20, 30])
            if i < 4:
                ax.set_xticklabels([])
    fig.text(
        0.57,
        0.062,
        "←  Forced E ahead                          SS-DAS ahead  →",
        ha="center",
        weight="bold",
    )
    fig.text(
        0.035,
        0.02,
        "Development data. Bars show pointwise 95% paired intervals with fixed selections. Each panel reports a separate comparison.",
        color=grey,
        fontsize=9.5,
    )
    save(fig, "answer_count")


curves()
matched()
