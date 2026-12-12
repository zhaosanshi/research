"""Create one bilingual PDF spread per printed page, preserving vectors."""

from pathlib import Path
import fitz
import re

here = Path(__file__).resolve().parents[1]


def make():
    en = fitz.open(here / "paper.pdf")
    zh = fitz.open(here / "paper_zh.pdf")
    if len(en) != 19 or len(zh) != len(en):
        raise ValueError("page alignment")
    out = fitz.open()
    out.set_metadata(
        dict(title="误导警觉与作答承诺的双轴控制 · 英中对照", author="匿名作者")
    )
    toc = []
    captions = [
        "摘要与引言",
        "相关工作与方向学习",
        "四种状态与选择规则",
        "评估与干预方向",
        "几何、主结果及同题对照",
        "力度与替代解释",
        "连续曲线与能力边界",
        "题型比例、局限与结论",
        "影响声明、人工智能使用披露与参考文献",
        "参考文献（续）",
        "附录 A　干预与评估",
        "附录 B　得分与状态",
        "附录 C　差值与区间",
        "附录 C.1 与 D　真假配对、外部对照",
        "附录 D.1　选定设置与提示词对照",
        "附录 E　力度与方向几何",
        "附录 F　通用能力",
        "附录 F.1　算术能力",
        "附录 G　作答率与边界",
    ]
    for i in range(len(en)):
        for doc in (en, zh):
            t = doc[i].get_text()
            if any(x in t for x in ("AUTHORERR", "??", "Title Suppressed", "�")):
                raise ValueError((i, "text check"))
        if not re.search(
            "对应英文第" + str(i + 1) + "页", re.sub(r"\s+", "", zh[i].get_text())
        ):
            raise ValueError(i)
        page = out.new_page(width=1236, height=792)
        page.show_pdf_page(fitz.Rect(0, 0, 612, 792), en, i)
        page.draw_rect(fitz.Rect(612, 0, 624, 792), color=None, fill=(0.93, 0.94, 0.95))
        page.show_pdf_page(fitz.Rect(624, 0, 1236, 792), zh, i)
        toc.append([1, str(i + 1) + "　" + captions[i], i + 1])
    out.set_toc(toc)
    out.save(here / "paper_en_zh.pdf", garbage=4, deflate=True)
    out.close()


if __name__ == "__main__":
    make()
