"""Check the two compiled layouts and published arithmetic without private records."""

import json
import re
from pathlib import Path
import fitz

here = Path(__file__).resolve().parent


def test_build():
    s = (
        (here / "main.tex")
        .read_text()
        .split(r"\begin{abstract}")[1]
        .split(r"\end{abstract}")[0]
        .strip()
    )
    assert 145 <= len(s.split()) <= 185 and len(s.splitlines()) == 5
    print("abstract words", len(s.split()))
    for fn in ("paper.pdf", "build/main.pdf"):
        doc = fitz.open(here / fn)
        text = [p.get_text() for p in doc]
        assert len(doc) == 19 and all(
            (p.rect.width, p.rect.height) == (612, 792) for p in doc
        )
        assert "Limitations and Conclusion" in text[7]
        assert all(
            t in text[8]
            for t in ("AI Disclosure Statement", "Impact Statement", "References")
        )
        assert not any(
            t in "".join(text)
            for t in (
                "AUTHORERR",
                "??",
                "Title Suppressed",
                "Undefined control sequence",
            )
        )
        assert all(font[2] == "Type1" for p in doc for font in p.get_fonts())
        assert any("Table 18." in t for t in text)
        assert (
            "Under review" not in "".join(text)
            if fn == "paper.pdf"
            else "Under review" in "".join(text)
        )
        print(fn, len(doc), "pages, 8 main, Type 1")


def test_counts():
    j = json.loads((here / "judge_agreement.json").read_text())
    assert (
        j["complete"] == j["agree"] + j["different"]
        and j["unique"] == j["complete"] + j["incomplete"]
    )
    assert j["third"] == j["different"] + j["incomplete"]
    assert round(100 * j["agree"] / j["complete"], 2) == j["agreement_percent"] == 93.63
    a = json.loads((here / "paired_check.json").read_text())
    for k, v in a.items():
        if not isinstance(v, dict):
            continue
        t = {i: e["total"] for i, e in v.items()}
        assert (
            t["difference"]
            == t["EC_invalid"] - t["C_invalid"] - t["EC_valid"] + t["C_valid"]
        )
    assert a["pooled"]["difference"] == {"total": 110, "ci95": [71.0, 151.0]}
    assert (
        sum(
            v["included"]["total"]
            for k, v in a.items()
            if isinstance(v, dict) and k != "pooled"
        )
        == 197
    )
    body = (here / "body.tex").read_text()

    def model_rows(label):
        return [
            r
            for r in body.split(r"\label{tab:" + label + "}")[1]
            .split(r"\end{tabular}")[0]
            .splitlines()
            if re.match(r"^(L8|Q9|Q27|G12|G27)\s*&", r)
        ]

    cost = model_rows("cost")
    mix = model_rows("mix")
    assert len(cost) == len(mix) == 5
    for row, rates in zip(cost, mix):
        i, j, k, l = map(int, re.findall(r"\d+", row.split("&", 1)[1])[:4])
        assert [
            round(100 * z, 1)
            for z in (j / (i + j), l / (k + l), (j + l) / (i + j + k + l))
        ] == list(map(float, re.findall(r"\d+\.\d+", rates)))


if __name__ == "__main__":
    test_counts()
    test_build()
