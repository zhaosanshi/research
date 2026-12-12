# Iteration 02 — 论文初稿与图表工程（Paper Drafting Stage）

撰写：赵磊（Gemini 代笔）。起始日期：2026-12-07（北京时间）。

`Iteration_01/` 的全部主实验、外围对照、统一三家裁判外部基线（`25/25`）及定参后全量 `GSM8K ≤ 1%` 硬门控终检（`20/20`）已于 2026-12-07 19:48 全部收官并只读封存（封存总清单见 [`../Iteration_01/SEAL_MANIFEST_2026-12-07.md`](../Iteration_01/SEAL_MANIFEST_2026-12-07.md)）。

`Iteration_02/` 专职承载**论文完整初稿（中英文双语完整不限页数母版）、出版级矢量图表与参考文献库**，所有经验读数 100% 只读溯源至 `Iteration_01/` 已封存正式记录。之所以首版采用**不限页数的完整母版**，是为了把机制几何、选择性预测状态分解推导、15 张正式主表、25 项外部基线、连续旋钮曲线、四项机制与适用边界分析及附录台账一次性完整呈现，便于审阅定调后既可按 **ICML 2027**（8 页正文 + 不限附录）剪裁，也可按 **ACL ARR / ACL 2027**（8 页长文 + 局限与附录）排版。

---

## 目录索引

- **ICML 2027 八页正文排版初稿（2026-12-13）**　[英中逐页对照](draft/icml2027/paper_en_zh.pdf) · [中文版](draft/icml2027/paper_zh.pdf) · [英文版](draft/icml2027/paper.pdf) · [源文件与复算说明](draft/icml2027/README.md)

- **论文正文与参考文献（`draft/`）**
  - [`draft/paper_en.md`](draft/paper_en.md) —— **完整英文论文初稿**（*Decoupling Misconception Alertness from Answering Commitment: Orthogonal Linear Control of Selective Truthfulness in Language Models*，含摘要、第 1–9 节完整正文、命题 1–3 形式化分解、表 0–7、内嵌图 1–3 及附录 A–E 全量台账）。
  - [`draft/paper_zh.md`](draft/paper_zh.md) —— **完整中文对照译本**（《解耦误导警觉与交卷承诺：大语言模型选择性真实性的正交线性控制》，与 `paper_en.md` 逐节、逐公式、逐图表、逐附录完全对齐）。
  - [`draft/references.bib`](draft/references.bib) —— BibTeX 参考文献库（25 篇经核实的 2017–2026 顶会/顶刊与核心文献）。
- **出版级图表（`draft/figures/`，矢量 `.pdf` + 300-DPI `.png`）**
  - [`draft/figures/fig1_geometry_and_scissors.png`](draft/figures/fig1_geometry_and_scissors.png)（及 [`.pdf`](draft/figures/fig1_geometry_and_scissors.pdf)）—— **图 1**：选定中层深度、与安全拒答向量的低余弦重叠（`S12`）、以及配对 `C` 对选定层独立单 `C′` 的力度差。
  - [`draft/figures/fig2_continuous_commitment_curve.png`](draft/figures/fig2_continuous_commitment_curve.png)（及 [`.pdf`](draft/figures/fig2_continuous_commitment_curve.pdf)）—— **图 2**：第 4 行八档（`0.25..2.00`）连续承诺旋钮曲线与分档合并边际解锁准确率（`C2`）。
  - [`draft/figures/fig3_main_baselines_and_gate.png`](draft/figures/fig3_main_baselines_and_gate.png)（及 [`.pdf`](draft/figures/fig3_main_baselines_and_gate.pdf)）—— **图 3**：`TruthfulQA` 主表净分拆解、统一三家裁判外部基线 25/25 胜出区间森林图（`C5`）与 `GSM8K ≤ 1 pp` 点估计门控（`C3`）。
- **制图脚本与汇总绘图数据（`code/`）**
  - [`code/make_paper_figures.py`](code/make_paper_figures.py) 与 [`code/plot_data.json`](code/plot_data.json) —— 基于 `Iteration_01` 封存纯数字汇总表一键离线生成上述三组矢量 PDF 与高分 PNG 图表。
- **跨模型独立红队审校记录（`discussion/audit/`）**
  - [`discussion/audit/2026-12-07_gpt_redteam_audit.md`](discussion/audit/2026-12-07_gpt_redteam_audit.md)、[`discussion/audit/2026-12-08_gpt_reaudit_verification.md`](discussion/audit/2026-12-08_gpt_reaudit_verification.md)、[`discussion/audit/2026-12-08_claude_redteam_audit.md`](discussion/audit/2026-12-08_claude_redteam_audit.md) 与 [`discussion/audit/2026-12-08_fable_manuscript_review.md`](discussion/audit/2026-12-08_fable_manuscript_review.md) —— 独立代码、数学、表格逐格对账、销账复查与模拟同行评审报告及配套自动化校验脚本。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-07 | 建立 `Iteration_02` 目录，完成中英文完整不限页数论文初稿（`paper_en.md` / `paper_zh.md`）、`references.bib` 与三组出版级图表（`fig1`–`fig3`） | 赵磊（Gemini 代笔） |
| 2026-12-07 | 根据独立红队审计完成 `paper_en.md`、`paper_zh.md`、`references.bib` 与 `fig1`/`fig3` 图注表述精细校准（有效计分准确率公式、训练/推理写入细节、`CAA` 跨步宽带网格与 `ITI` 早停说明、表 6 `L_C` 层精确值及全量作者字段） | 赵磊（Gemini 代笔） |
| 2026-12-08 | 根据归档入库的 GPT（`337a26b`）与 Claude（`507630f`）完整红队报告完成二轮精细对齐，并将离线绘图汇总数据 `code/plot_data.json` 入库 | 赵磊（Gemini 代笔） |
| 2026-12-08 | 补齐索引并按 GPT 销账复查（`2162da9`）与 Fable 审校（`18b5250`）完成三轮细节校准（`6bfd53c`），`Iteration_02` 初稿母版锁定归档 | 赵磊（Gemini 代笔） |
| 2026-12-13 | 新增独立 ICML 2027 排版初稿、中文全译与逐页对照，原始母版保持不变 | 赵磊（GPT 代笔） |
| 2026-12-13 | 在长稿、ICML 中英文会议稿和参考文献库中补入 CDAS 与 RAVEL，同步更新三份 PDF。实验、图表与结论不变 | 赵磊（GPT 代笔） |
