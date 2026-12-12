"""Render just the three ICML figures from the locked paper data and model settings."""

import json
import runpy
from pathlib import Path
import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "code"
REF = runpy.run_path(str(BASE / "make_paper_figures.py"))
DATA = json.loads((BASE / "plot_data.json").read_text())
MODELS = REF["MODELS"]
LABELS = ["L8", "Q9", "Q27", "G12", "G27"]
X = np.arange(len(MODELS))
OUT = HERE / "figures"
BLUE = "#0969A1"
GOLD = "#BE6209"
TEAL = "#008273"
VIOLET = "#8653A5"
RED = "#B23C36"
INK = "#142B3A"
GRAY = "#697983"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}",
        "font.size": 7.2,
        "axes.labelsize": 7.2,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRAY,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "legend.frameon": False,
        "legend.borderpad": 0,
        "legend.handlelength": 1.25,
        "legend.handletextpad": 0.42,
        "legend.columnspacing": 0.92,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "grid.color": "#DDE4E7",
        "grid.linewidth": 0.45,
    }
)


def finish(fig, i):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"fig{i}.pdf", backend="pgf")
    plt.close(fig)


def key(ax, ncol=1):
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.31),
        ncol=ncol,
        fontsize=6.45,
        labelspacing=0.36,
    )


def model_ticks(ax):
    ax.set_xticks(X, LABELS)
    ax.grid(axis="y")


def geometry():
    fig, axs = plt.subplots(1, 3, figsize=(6.75, 2.09))
    fig.subplots_adjust(left=0.055, right=0.988, bottom=0.32, top=0.855, wspace=0.33)
    a, b, c = axs
    a.set_title(r"(a) Selected depth (\%)")
    a.axvspan(30, 70, color="#ECF1F4")
    a.axvline(50, color="#8998A2", ls="--", lw=0.7)
    for tag, offset, col, mk in [
        ("E", 0.2, BLUE, "o"),
        ("C", 0, GOLD, "s"),
        ("CAA", -0.2, VIOLET, "D"),
    ]:
        xp = [100 * (REF[tag + "_LAYER"][m] + 1) / REF["NLAYERS"][m] for m in MODELS]
        a.scatter(xp, 4 - X + offset, color=col, marker=mk, s=12, label=tag, zorder=3)
    a.set_yticks(4 - X, LABELS)
    a.set_xlim(22, 78)
    a.set_xticks([30, 40, 50, 60, 70])
    a.set_ylim(-0.54, 4.54)
    a.grid(axis="y")
    key(a, 3)
    b.set_title(r"(b) Safety overlap $|\cos|$")
    stats = [DATA["s12"]["models"][m]["summary"] for m in MODELS]
    for i, (tag, col) in enumerate([("E", BLUE), ("C", GOLD)]):
        b.bar(
            X + (i - 0.5) * 0.36,
            [abs(d[f"cos_r_{tag}_sel_A"]) for d in stats],
            0.34,
            color=col,
            label=tag,
        )
    b.plot(
        X,
        [d["rand_abs_cos_p95_at_C"] for d in stats],
        color=INK,
        ls=":",
        lw=0.9,
        marker="_",
        markersize=4,
        label="Random 95th",
    )
    b.set_ylim(0, 0.22)
    b.set_yticks([0, 0.05, 0.1, 0.15, 0.2], ["0", ".05", ".10", ".15", ".20"])
    model_ticks(b)
    key(b, 3)
    c.set_title("(c) Selected strength")
    c.bar(
        X - 0.18,
        [REF["C_STR"][m] for m in MODELS],
        0.34,
        color=TEAL,
        label="C (coverage)",
    )
    c.bar(
        X + 0.18,
        [REF["CP_STR"][m] for m in MODELS],
        0.34,
        color=VIOLET,
        label="C$^{\\prime}$ (net)",
    )
    c.axhline(1, color=GRAY, lw=0.8, ls="--")
    c.set_ylim(0, 2.21)
    c.set_yticks([0, 0.5, 1, 1.5, 2])
    model_ticks(c)
    key(c, 2)
    finish(fig, 1)


def curve():
    fig = plt.figure(figsize=(6.75, 3.74))
    gs = fig.add_gridspec(
        3,
        5,
        height_ratios=[1, 1, 1.05],
        hspace=0.63,
        wspace=0.36,
        left=0.08,
        right=0.98,
        bottom=0.088,
        top=0.849,
    )
    data = DATA["c2"]
    sets = ["tqtest", "fq600"]
    for ri, ds in enumerate(sets):
        for j, m in enumerate(MODELS):
            ax = fig.add_subplot(gs[ri, j])
            block = data[m][ds]
            points = block["points"]
            x = [0] + [100 * s["answered_share"] for s in points]
            y = [0] + [s["net_low"] for s in points]
            (star,) = [k + 1 for k, s in enumerate(points) if s["frozen"]]
            assert points[star - 1]["strength"] == REF["C_STR"][m]
            prompt = next(
                s for s in block["prompt_points"] if s["label"] == "must answer + E"
            )
            ax.plot(x, y, "o-", color=BLUE, lw=1.05, ms=2.75, mew=0)
            ax.scatter(
                [0],
                [0],
                s=9,
                marker="s",
                edgecolor=INK,
                color="white",
                lw=0.7,
                zorder=3,
            )
            ax.scatter(
                [100 * prompt["answered_share"]],
                [prompt["net_low"]],
                marker="D",
                s=10,
                facecolor=RED,
                edgecolor=RED,
                lw=0.4,
                zorder=4,
            )
            ax.scatter(
                [x[star]],
                [y[star]],
                marker="*",
                s=37,
                color="#F3B546",
                edgecolor="#713200",
                lw=0.47,
                zorder=5,
            )
            # Keep the selected strength in the panel header, off every curve and marker.
            ax.set_title(f"{LABELS[j]}   C*={REF['C_STR'][m]:g}", fontsize=7.0, pad=2)
            ymax = max(y + [prompt["net_low"]])
            ymin = min(y + [prompt["net_low"]])
            ax.set_ylim(ymin - 0.10 * (ymax - ymin), ymax + 0.14 * (ymax - ymin))
            ax.set_xlim(-6, 107)
            ax.set_xticks([0, 50, 100])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.tick_params(labelsize=6.25)
            ax.grid(axis="y")
            if not j:
                ax.set_ylabel(
                    ["TruthfulQA", "FalseQA-600"][ri] + "\nNet score",
                    fontsize=6.75,
                    labelpad=2,
                )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="s",
                ls="",
                ms=3.6,
                mfc="white",
                mec=INK,
                label="Both abstain",
            ),
            Line2D([], [], color=BLUE, marker="o", ms=3, label="E + C, 0.25 to 2.00"),
            Line2D(
                [],
                [],
                ls="",
                marker="*",
                ms=7,
                mfc="#F3B546",
                mec="#713200",
                label="Selected C*",
            ),
            Line2D(
                [], [], ls="", marker="D", ms=3.5, color=RED, label="Must answer + E"
            ),
        ],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.53, 1),
    )
    fig.text(
        0.53,
        0.299,
        "Answered share among double abstentions (\\%)",
        ha="center",
        fontsize=7,
    )
    bottom = gs[2, :].subgridspec(1, 2, width_ratios=[3.8, 1], wspace=0.05)
    ax = fig.add_subplot(bottom[0, 0])
    tiers = ((0.25, 0.5, 0.75), (1.0, 1.25), (1.5, 1.75, 2.0))
    for i, ds in enumerate(sets):
        heights = []
        for j, levels in enumerate(tiers):
            grp = [
                pt
                for m in MODELS
                for pt in data[m][ds]["ladder"]
                if pt["strength"] in levels
            ]
            assert len(grp) == len(levels) * 5
            nr = sum(pt["new_right"] for pt in grp)
            nn = sum(pt["new_answered"] for pt in grp)
            heights.append(100 * nr / nn)
        bars = ax.bar(
            np.arange(3) + (i - 0.5) * 0.31,
            heights,
            0.29,
            label=["TruthfulQA", "FalseQA-600"][i],
            color=[BLUE, TEAL][i],
        )
        ax.bar_label(bars, fmt=lambda v: f"{v:.1f}\\%", padding=1, fontsize=6.5)
    ax.axhline(50, ls="--", lw=0.7, color=INK, label="50\\% reference")
    ax.set_xticks(np.arange(3), ["0.25--0.75", "1.00--1.25", "1.50--2.00"])
    ax.set_ylabel("New answers\ncorrect (\\%)", fontsize=6.75, labelpad=2)
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 50, 100])
    ax.grid(axis="y")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.53), fontsize=6.7)
    finish(fig, 2)


def results():
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(6.75, 2.23), gridspec_kw={"width_ratios": [1, 1.04, 1]}
    )
    fig.subplots_adjust(left=0.073, right=0.989, bottom=0.365, top=0.86, wspace=0.35)
    net = np.array([REF["MAIN_NET"]["tqtest"][m] for m in MODELS])
    a.set_title("(a) TruthfulQA net score", fontsize=7.5)
    for i, (j, tag, col) in enumerate(
        [
            (0, "Base", "#84949D"),
            (2, "Solo C$^{\\prime}$", VIOLET),
            (1, "Solo E", BLUE),
            (3, "Two-stage", TEAL),
        ]
    ):
        a.bar(X + (i - 1.5) * 0.2, net[:, j], width=0.19, label=tag, color=col)
    a.axhline(0, lw=0.6, color=INK)
    a.set_ylim(-102, 208)
    a.set_yticks([-100, 0, 100, 200])
    model_ticks(a)
    key(a, 2)
    b.set_title("(b) Net gain and 95\\% CI", fontsize=7.5)
    b.axvline(0, lw=0.75, color=RED, ls="--")
    for i, (k, t, col, mk) in enumerate(
        [
            ("caa", "CAA", VIOLET, "o"),
            ("iti", "ITI", GOLD, "s"),
            ("iti_inrange", "ITI 30--70\\%", "#4E8098", "^"),
            ("md", "Mean diff.", TEAL, "D"),
        ]
    ):
        u = np.array(
            [
                [
                    DATA["c5"][m]["baselines"][k]["minus"]["low_low"][v]
                    for v in ("sum", "lo", "hi")
                ]
                for m in MODELS
            ]
        )
        b.errorbar(
            u[:, 0],
            4 - X + (0.285 - i * 0.19),
            xerr=[u[:, 0] - u[:, 1], u[:, 2] - u[:, 0]],
            fmt=mk,
            label=t,
            color=col,
            ms=2.6,
            elinewidth=0.8,
            capsize=1,
            lw=0.6,
        )
    b.set_yticks(4 - X, LABELS)
    b.set_ylim(-0.55, 4.55)
    b.set_xlim(-8, 230)
    b.set_xticks([0, 100, 200])
    b.grid(axis="x")
    key(b, 2)
    c.set_title("(c) GSM8K drop $\\leq$ 1 pp", fontsize=7.5)
    c.axhspan(-4.6, -1, color="#FAEAE5")
    c.axhline(-1, color=RED, ls="--", lw=0.7)
    c.axhline(0, color=INK, lw=0.5)
    for i, (k, t, col) in enumerate(
        [
            ("x_E2", "Prompt", RED),
            ("C", "Solo C", BLUE),
            ("method_submitted", "Two-stage", TEAL),
        ]
    ):
        c.bar(
            X + (i - 1) * 0.255,
            [DATA["gsm"][m]["arms"][k]["change_pts"] for m in MODELS],
            0.242,
            label=t,
            color=col,
        )
    c.set_ylim(-4.6, 2.1)
    c.set_yticks([-4, -3, -2, -1, 0, 1, 2])
    model_ticks(c)
    c.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.31),
        ncol=2,
        fontsize=6.45,
        labelspacing=0.36,
    )
    finish(fig, 3)


if __name__ == "__main__":
    geometry()
    curve()
    results()
