"""Paginate the translation at paragraph boundaries and verify each source line."""

from pathlib import Path
import re
from collections import Counter
import sys

here = Path(__file__).resolve().parent


def checked(name):
    a = (here.parent / (name + ".tex")).read_text().splitlines()
    b = (here / (name + "_zh.tex")).read_text().splitlines()
    if len(a) != len(b):
        raise ValueError("source line count changed")
    for i, (en, zh) in enumerate(zip(a, b), 1):
        if bool(en.strip()) != bool(zh.strip()):
            raise ValueError((name, i, "missing paragraph"))
        for item in (
            r"\d+(?:\.\d+)?",
            r"\$[^$\n]+\$",
            r"\\(?:label|ref|citep|citet|begin|end|includegraphics)\{[^}]+\}",
            r"&",
            r"\\(?:toprule|midrule|bottomrule)",
        ):
            if Counter(re.findall(item, en)) != Counter(re.findall(item, zh)):
                raise ValueError((name, i, item))
        if "&" in en and re.findall(r"[-+]?\d+(?:\.\d+)?", en) != re.findall(
            r"[-+]?\d+(?:\.\d+)?", zh
        ):
            raise ValueError((name, i, "column order"))
    return b


def bibliography():
    tex = (here.parent / "build/public.bbl").read_text()
    chunks = tex.split("\\bibitem[")
    entries = (here / "titles_zh.txt").read_text().splitlines()
    titles = dict(entry.split("\t", 1) for entry in entries)
    if len(titles) != len(entries):
        raise ValueError("duplicate translated bibliography key")
    out = [chunks[0]]
    for i, chunk in enumerate(chunks[1:]):
        lines = chunk.splitlines()
        key = re.search(r"\]\{([^}]+)\}$", lines[0])[1]
        title = titles.pop(key)
        assert lines[2].startswith(r"\newblock ")
        lines[0] = "\\bibitem[" + lines[0]
        lines[2] = r"\newblock " + title + "。"
        if i == 13:
            out.append(r"\clearpage\fontsize{9.25}{12.2}\selectfont")
        out.extend(lines)
    if titles:
        raise ValueError(("uncited translations", sorted(titles)))
    s = "\n".join(out)
    s = s.replace("arXiv preprint arXiv:", "arXiv 预印本 arXiv:")
    s = (
        s.replace("In \\emph{", "载于\\emph{")
        .replace("volume~", "卷~")
        .replace("volume ", "卷 ")
        .replace("pp.\\  ", "页码 ")
    )
    s = s.replace(
        " of \\emph{Proceedings of Machine Learning Research}",
        "，\\emph{机器学习研究论文集}",
    )
    s = re.sub(
        r"Proceedings of the (4\d)(?:st|nd|rd) International Conference on Machine Learning",
        r"第 \1 届国际机器学习大会论文集",
        s,
    )
    s = re.sub(
        r"Proceedings of the (\d+)(?:st|nd|rd|th) Annual Meeting of the Association for Computational Linguistics \(Volume 1: Long Papers\)",
        r"第 \1 届计算语言学协会年会论文集（第 1 卷，长文）",
        s,
    )
    for u, v in [
        ("International Conference on Learning Representations", "国际学习表征会议"),
        (
            "Findings of the Association for Computational Linguistics: ACL 2024",
            "计算语言学协会研究成果集，ACL 2024",
        ),
        ("Advances in Neural Information Processing Systems", "神经信息处理系统进展"),
        (
            "Proceedings of the Third Conference on Causal Learning and Reasoning (CLeaR)",
            "第三届因果学习与推理会议论文集（CLeaR）",
        ),
        (
            "Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies",
            "2024 年计算语言学协会北美分会会议论文集，人类语言技术",
        ),
        ("Nature Machine Intelligence", "自然·机器智能"),
        ("URL ", "网址 "),
        ("²", r"$^2$"),
    ]:
        s = s.replace(u, v)
    return s


def paginate():
    b = checked("body")
    app = checked("appendix")
    first = (here / "front_zh.tex").read_text()
    statements = (here / "statements_zh.tex").read_text()
    # Preserve floating material on its printed English page, placing split paragraphs whole.
    mapping = [
        (10.8, 15.2, [(1, 11)]),
        (9.45, 12.9, [(12, 45)]),
        (9.45, 12.6, [(46, 52), (53, 68), (69, 104)]),
        (9.65, 13.5, [(105, 109), (116, 139), (160, 164)]),
        (9.6, 13.0, [(110, 115), (140, 159), (165, 177)]),
        (8.9, 12.0, [(184, 196), (203, 239)]),
        (9.25, 12.3, [(178, 183), (240, 267)]),
        (10.8, 15.8, [(197, 202), (268, 279)]),
    ]
    content = []
    included = []
    for i, (size, skip, ranges) in enumerate(mapping):
        content.append(r"\zpage{" + str(size) + "}{" + str(skip) + "}")
        if i == 0:
            content.append(first)
        for x, y in ranges:
            content.extend(b[x - 1 : y])
            included.extend(range(x, y + 1))
    assert sorted(included) == list(range(1, len(b) + 1))
    content += [
        r"\zpage{10.5}{14.5}",
        statements,
        r"\setlength{\bibsep}{4pt}\fontsize{9.5}{12.4}\selectfont",
        bibliography(),
    ]
    content += [r"\clearpage\appendix\renewcommand{\arraystretch}{1.04}"]
    slices = "\n".join(app).split(r"\clearpage")
    assert len(slices) == 9
    for q, (size, skip) in zip(
        slices,
        [
            (10.2, 14.3),
            (9.4, 12.8),
            (10, 14),
            (10, 14),
            (11, 16),
            (9.8, 13.6),
            (11, 16),
            (11, 16),
            (10, 14.5),
        ],
    ):
        content.extend([r"\zpage{" + str(size) + "}{" + str(skip) + "}", q])
    text = "\n".join(content)
    text = text.replace("{table*}", "{table}").replace("{figure*}", "{figure}")
    text = re.sub(
        r"\\begin\{(figure|table)\}\[ht?\]|\\begin\{(figure|table)\}\[t\]",
        lambda m: r"\begin{" + (m[1] or m[2]) + "}[H]",
        text,
    )
    text = text.replace(
        r"\begin{tabular}", r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}"
    ).replace(r"\end{tabular}", r"\end{tabular}\end{adjustbox}")
    text = text.replace("区块", "层").replace("候选块", "候选层")
    text = text.replace(
        r"\includegraphics[width=\textwidth]{figures/fig2.pdf}",
        r"\includegraphics[width=.91\textwidth]{figures/fig2.pdf}",
    )
    text = text.replace(
        r"\includegraphics[width=\textwidth]{figures/fig1.pdf}",
        r"\includegraphics[width=.92\textwidth]{figures/fig1.pdf}",
    )
    text = text.replace(
        r"\label{app:scores}", r"\label{app:scores}\renewcommand{\arraystretch}{.99}"
    )
    text = text.replace(
        r"\label{app:scores}\renewcommand{\arraystretch}{.99}",
        r"\label{app:scores}\renewcommand{\arraystretch}{.98}",
    )
    text = text.replace(
        r"\section{配对差值与不确定性}",
        r"\renewcommand{\arraystretch}{1.09}\section{配对差值与不确定性}",
    )
    return text


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(paginate())
