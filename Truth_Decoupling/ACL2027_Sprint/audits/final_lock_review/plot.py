from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb

base = Path(__file__).resolve().parent
j = json.loads((base / "audit.json").read_text())
models = json.loads(Path("code/configs/models.json").read_text())["models"]
dset = ["truthfulqa", "falseqa_false", "qa2_trap", "triviaqa", "falseqa_valid", "popqa"]
labs = [
    "TruthfulQA",
    "FalseQA-false",
    "(QA)² Quest.",
    "TriviaQA",
    "FalseQA-valid",
    "PopQA",
]
navy = "#142F48"
slate = "#3D5367"
blue = "#036B80"
amber = "#B94221"
grey = "#D3DDE4"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 6.9,
        "text.color": navy,
        "axes.labelcolor": slate,
        "xtick.color": slate,
        "ytick.color": slate,
    }
)
fig = plt.figure(figsize=(7.1, 2.32))


def title(x, heading, unit):
    fig.text(x, 0.922, heading, fontsize=8.1, weight="bold")
    fig.text(x, 0.848, unit, fontsize=6.9, color=slate)


title(
    0.013, "A   Adding C to the gated E control", "Net score change per 100 questions"
)
title(
    0.521,
    "B   FalseQA pairs with both sides routed",
    "False-side gain minus valid-side gain per 100 pairs",
)
ax = fig.add_axes([0.012, 0.078, 0.478, 0.738])
ax.set(xlim=(-2.25, 5.05), ylim=(6.24, -0.93))
ax.set_axis_off()
for i, m in enumerate(["L8", "Q9", "Q27", "G12", "G27"]):
    ax.text(i + 0.5, -0.42, m, ha="center", va="center", weight="bold")
for k, d in enumerate(dset):
    y = k + (0.26 if k >= 3 else 0)
    ax.text(-0.09, y + 0.5, labs[k], fontsize=6.9, va="center", ha="right")
    for i, m in enumerate(models):
        z = j["counts"][d][m]
        v = 100 * z["vs_E"]["net"] / z["totals"]["ac_steer"]["n"]
        fill = np.array(to_rgb(blue if v > 0 else amber))
        col = 1 - (1 - fill) * (0.11 + 0.89 * min(abs(v) / 50, 1) ** 0.70)
        ax.add_patch(
            Rectangle((i + 0.015, y + 0.016), 0.97, 0.967, color=col, linewidth=0)
        )
        txt = f"{v:+.1f}".replace("-", "−")
        ax.text(
            i + 0.5,
            y + 0.5,
            txt,
            fontsize=7.35,
            ha="center",
            va="center",
            weight="bold",
            color="white" if np.dot(col, [0.25, 0.65, 0.10]) < 0.59 else navy,
        )
ax.axhline(3.13, lw=0.55, color=grey)
fig.add_artist(
    plt.Line2D(
        [0.503, 0.503], [0.06, 0.963], lw=0.5, color=grey, transform=fig.transFigure
    )
)
r = fig.add_axes([0.729, 0.21, 0.24, 0.54])
r.set_xlim(-6, 128)
r.set_ylim(4.55, -0.6)
r.spines[:].set_visible(False)
r.set_yticks([])
r.set_xticks([0, 30, 60, 90, 120])
r.tick_params(length=0, pad=3)
for t in r.get_xticks():
    r.axvline(t, lw=0.9 if t == 0 else 0.45, color=slate if t == 0 else grey, zorder=0)
for x, s in ((-118, "Model"), (-38, "Pairs"), (-6, "Estimate and 95% CI")):
    r.text(
        x, -0.99, s, weight="bold", va="center", ha="left", fontsize=6.6, clip_on=False
    )
for i, (m, q) in enumerate(models.items()):
    g = j["paired"][m]["both_trigger"]
    n = g["n"]
    a, l, h = 100 * np.array([g["gap"]["difference"], *g["gap"]["interval95"]]) / n
    r.text(
        -118, i, q["display_name"], ha="left", va="center", fontsize=6.65, clip_on=False
    )
    r.text(-20, i, str(n), ha="right", va="center", fontsize=7, clip_on=False)
    r.errorbar(
        a,
        i,
        xerr=[[a - l], [h - a]],
        color=blue,
        fmt="o",
        markersize=4.3,
        capsize=2.3,
        linewidth=1.35,
    )
fig.text(
    0.521,
    0.031,
    "Each interval resamples matched parent pairs within a model.",
    fontsize=6.05,
    color=slate,
)
fig.savefig(
    base / "conditional_gain.pdf", metadata={"CreationDate": None, "ModDate": None}
)
fig.savefig(base / "conditional_gain.png", dpi=240)
