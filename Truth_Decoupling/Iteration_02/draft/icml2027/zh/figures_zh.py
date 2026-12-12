"""Use the English chart functions and the same frozen arrays. Translate labels only."""

from pathlib import Path
import runpy
import matplotlib

root = Path(__file__).resolve().parent
figs = runpy.run_path(str(root.parent / "figures.py"))
plt = figs["plt"]
from matplotlib.text import Text

matplotlib.rcParams.update(
    {
        "pgf.texsystem": "xelatex",
        "pgf.rcfonts": False,
        "pgf.preamble": r"""\usepackage{xeCJK}
\setCJKmainfont[BoldFont=FandolHei-Bold.otf]{FandolHei-Regular.otf}
\setCJKsansfont[BoldFont=FandolHei-Bold.otf]{FandolHei-Regular.otf}
\setsansfont[BoldFont=texgyreheros-bold.otf]{texgyreheros-regular.otf}""",
    }
)
labels = {
    r"(a) Selected depth (\%)": r"(a) 选中层的相对深度（\%）",
    r"(b) Safety overlap $|\cos|$": r"(b) 与安全拒答方向的 $|\cos|$",
    "(c) Selected strength": "(c) 选定干预强度",
    "Random 95th": "随机第95百分位",
    "C (coverage)": "C（作答率）",
    r"C$^{\prime}$ (net)": r"C$^{\prime}$（净分）",
    "TruthfulQA\nNet score": "TruthfulQA\n净分",
    "FalseQA-600\nNet score": "FalseQA-600\n净分",
    "Both abstain": "两次均弃答",
    "E + C, 0.25 to 2.00": "E + C，0.25 至 2.00",
    "Selected C*": "选定 C*",
    "Must answer + E": "必须作答 + E",
    r"Answered share among double abstentions (\%)": r"两次均弃答的问题中最终作答的比例（\%）",
    r"50\% reference": r"50\% 参考线",
    "New answers\ncorrect (\\%)": "新增作答\n正确率（\\%）",
    "(a) TruthfulQA net score": "(a) TruthfulQA 净分",
    "Base": "原模型",
    r"Solo C$^{\prime}$": r"单 C$^{\prime}$",
    "Solo E": "单 E",
    "Two-stage": "两阶段",
    r"(b) Net gain and 95\% CI": r"(b) 净增分及 95\% 置信区间",
    "Mean diff.": "均值差",
    r"(c) GSM8K drop $\leq$ 1 pp": r"(c) GSM8K 降幅 $\leq$ 1 个百分点",
    "Prompt": "提示词",
    "Solo C": "单 C",
}
used = set()


def finish(fig, i):
    for text in fig.findobj(match=Text):
        v = text.get_text()
        if v in labels:
            used.add(v)
            text.set_text(labels[v])
            if v.startswith("(c) GSM"):
                text.set_fontsize(7.05)
    fig.savefig(root / "figures" / f"fig{i}.pdf", backend="pgf")
    plt.close(fig)


if __name__ == "__main__":
    for s in ("geometry", "curve", "results"):
        figs[s].__globals__["finish"] = finish
        figs[s]()
    if labels.keys() - used:
        raise ValueError(labels.keys() - used)
