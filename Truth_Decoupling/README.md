# Truth_Decoupling

研究后训练大语言模型残差流（residual stream）中**认识论警觉 / 误导警觉方向**（E）与**言语交卷承诺方向**（C）的几何解耦与非对称协同推理：

- **E 方向（误导警觉方向）**：由防误导对比提示蒸馏出的单维线性方向，负责拦截高频误解与错误前提下的高自信盲答，但单独使用会将部分本已掌握的真知一并压入过度谨慎弃答；
- **C 方向（交卷承诺方向）**：由“可以不答 → 必须作答”对比蒸馏出的单维线性方向，与同层 E 正交（余弦均值约 `0.01`），且与安全有害拒答方向正交（余弦 `−0.025` 至 `+0.086`，方差重叠 `≤ 2%`），跨任务高度守恒，单独加大则会把未知题逼成盲猜幻觉；
- **四行状态分解协议**：按原模型与单 E 的作答状态自动分流，仅对双沉默题（第 4 行）联合施加 `E+C` 释放被锁死的内部真知。在横跨三大架构家族的 **5 个模型**（`Llama-3.1-8B`、`Qwen3.5-9B`、`Qwen3.8-27B`、`Gemma-3-12B`、`Gemma-3-27B`）与 **3 套自由问答基准**（`TruthfulQA` 及两套正反成对 `FalseQA`）共 **15 张正式主表**上，误解题对比 **60/60 显著胜出**、三套整卷 **43/45 显著胜出**、第 4 行 `E+C` 减同力度单 C **15/15 显著胜出**、外部顶会基线五模型双口径 **25/25 显著胜出**，且全部 20/20 项冻结组件通过留出半 `MMLU` 与全量 `GSM8K ≤ 1%` 硬终检门控；最新完整进展详见 **[`for_Dr_review/2026-12-07/README.md`](for_Dr_review/2026-12-07/README.md)**。

## 目录

| 目录 | 内容 |
|---|---|
| [`for_Dr_review/`](for_Dr_review/) | 专门给博士审核的阶段汇总材料，按日期分期；**最新定稿一期为 [`2026-12-07`](for_Dr_review/2026-12-07/README.md)**（全套选参重构 `2026-12-06.2`、15 张正式主表、外围对照与机制分析全貌及 `Iteration_02` 论文初稿导览）；早期探索记录见 [`2026-11-07`](for_Dr_review/2026-11-07/README.md) 至 [`2026-11-11`](for_Dr_review/2026-11-11/README.md) |
| [`Iteration_02/`](Iteration_02/) | **第二轮研究迭代（论文初稿与图表工程）**：不限页数的完整英文论文初稿 [`Iteration_02/draft/paper_en.md`](Iteration_02/draft/paper_en.md)、逐节全量中文对照译本 [`Iteration_02/draft/paper_zh.md`](Iteration_02/draft/paper_zh.md)、参考文献库 [`references.bib`](Iteration_02/draft/references.bib) 及出版级图表 [`Iteration_02/draft/figures/`](Iteration_02/draft/figures/) |
| [`Iteration_01/`](Iteration_01/) | 第一轮正式研究迭代（**已于 2026-12-07 正式只读封存**，封存总索引见 [`Iteration_01/SEAL_MANIFEST_2026-12-07.md`](Iteration_01/SEAL_MANIFEST_2026-12-07.md)）：统一章程 [`charter/`](Iteration_01/charter/)、创新点演进 [`novelty/`](Iteration_01/novelty/)、三方讨论与派单审计记录 [`discussion/`](Iteration_01/discussion/)、核心选参与评测代码 [`code/`](Iteration_01/code/) 及汇总结果 [`results/`](Iteration_01/results/) |
| [`claude_gpt_review/`](claude_gpt_review/) | 2026 年 11 月上旬探索阶段的实验快照与交叉审核归档 |

文件以各子目录最新说明为准；模型原始生成与逐题三家裁判记录保存在实验服务器。
