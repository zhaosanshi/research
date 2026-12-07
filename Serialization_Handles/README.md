# Serialization_Handles

研究大语言模型结构化生成（Structured Generation）中**格式轨迹承诺机制（Trajectory Commitment）**与**无格式税的内部表征格式救援（Internal Format Rescue）**。

本项目脱胎于 2026 年 5 月提交 ARR / EMNLP 2026 的前序探索工作（*Low-Rank Causal Handles for Serialization Mode in LLM Structured Generation*，初审得分 `2.0 / 2.5 / 3.0`，元审 `2.5 = Borderline Findings`，未录用）。当前启动 **`Iteration_01` 主会级（Main Conference）全面重构**——目标不是博取 Findings，而是通过机制纵深与正向实用闭环的双重升级，直取 **ACL 2027 Main（1 月 ARR）** 或 **COLM 2027（3 月底截稿）**。

> ⚠️ **双盲匿名提醒**：在论文正式提交进入双盲审稿期前，需将本仓库切换为 `Private`（私有），防止实名 GitHub 路径破坏匿名审稿规则。

---

## 一、从前序探索（v0）到主会重构（Iteration_01）的核心跃迁

- **前序探索（[`00_EMNLP2026_Archive/`](00_EMNLP2026_Archive/)）**：
  利用分布式对齐搜索（DAS）在 `Llama-3.1-8B`、`Mistral-7B`、`Qwen3-8B`（及讨论期补跑的 `Qwen 14B/32B/72B`）残差流中定位出一根秩一方向（Rank-1 Subspace），施加干预可将 96 对合成实体样本的严格 JSON 解析通过率从 `100%` 压至 `0%`，同时保留 `98.6%` 的基线字段内容。
  - **拒稿核心症结**：① **动机倒挂**——工业界已有外部语法约束解码（`Outlines` / `XGrammar`），把原本合法的 JSON 搞坏成默认散文缺乏正向应用痛点；② **机制越界**——打破状态机退回散文不等于定位了原生格式模块；③ **评测局限与工程硬伤**——60 个合成实体的字段值直接暴露在提示词中、探针脚本混入非 JSON 指令、LaTeX 标题粗体编译丢失、OpenReview `Datasets` 字段漏填。

- **`Iteration_01` 主会重构双支柱（[`Iteration_01/charter/CHARTER.md`](Iteration_01/charter/CHARTER.md)）**：
  1. **支柱一（机制纵深：从静态方向打穿到“前 4 词元轨迹承诺窗口 + 格式路由注意力头”）**：证明模型并非全程靠独立模块维持 JSON 状态机，而是在**“提示词末尾 → 生成前 4 个词元”的极窄窗口内完成序列化轨道锁定**，一旦入轨后续即由自回归上下文惯性维持；并通过归因修补（Attribution Patching）向下定位将系统格式指令写入该方向的源头注意力头（Format-Routing Heads）。
  2. **支柱二（正向工程闭环：无“格式税”的内部格式救援 vs. 外部词元硬屏蔽）**：将干预方向掉头，用于**救活真实复杂任务中的自然格式崩溃**（多步数学/逻辑推理直出 JSON、长文档嵌套信息抽取、BFCL 原生函数调用）。正面对比外部语法约束解码（Token Masking 常在复杂推理下引发准确率下跌即“格式税” Format Tax），验证“零开销风险探针预警 + 承诺窗口期免源内部引导（Source-Free Steering）”能否在救活格式合规率的同时完整保留推理与抽取准确率。

---

## 二、目录结构

| 目录 | 定位与内容 |
|---|---|
| **[`rules/`](rules/)** | **【最高优先级活规则库】** 随项目推进持续追加。<br>• [`00_INDEX.md`](rules/00_INDEX.md)：规则总索引<br>• [`01_roles_and_command_chain.md`](rules/01_roles_and_command_chain.md)：Gemini 总指挥拆单 → GPT 写算子/钩子兼红队 → Claude 只跑顶层 Shell 统计与写作<br>• [`02_anti_gpt_dogma_and_stateless_api.md`](rules/02_anti_gpt_dogma_and_stateless_api.md)：破除 GPT 事前死规则教条与无状态 LLM API 黑盒拟人假象<br>• [`03_anti_claude_false_pessimism.md`](rules/03_anti_claude_false_pessimism.md)：严防 Claude 见低数字就报丧的假消极病<br>• [`04_github_commit_communication.md`](rules/04_github_commit_communication.md)：三模型全链路通过 GitHub Commit 沟通留痕铁律<br>• [`05_operator_hook_routing_and_claude_isolation.md`](rules/05_operator_hook_routing_and_claude_isolation.md)：**防 Opus 5.5 降级物理隔离铁律（算子+钩子全交 GPT，Claude 不提不看只跑 Shell）** |
| **[`00_EMNLP2026_Archive/`](00_EMNLP2026_Archive/)** | **【只读历史归档 · 团队新人必读教材】** 严禁在此目录修改代码或混入新实验数据。<br>• [`ONBOARDING_FOR_YUXIAO.md`](00_EMNLP2026_Archive/ONBOARDING_FOR_YUXIAO.md)：**雨潇入职与写作导读手册（第一站先读这篇）**<br>• [`paper_emnlp2026/`](00_EMNLP2026_Archive/paper_emnlp2026/)：原投稿英文 PDF、中文对照 PDF、LaTeX 源码与完整图表<br>• [`reviews_and_rebuttal/`](00_EMNLP2026_Archive/reviews_and_rebuttal/)：按序编号的 10 份权威审稿意见、正式答辩稿、元审意见与事故复盘<br>• [`legacy_code_and_data/`](00_EMNLP2026_Archive/legacy_code_and_data/)：原投稿脱敏代码（`software/`）、完整评测集与人工裁决表（`data/`） |
| **[`Iteration_01/`](Iteration_01/)** | **【保 Main 重构主战场】** 新一轮实验、讨论与论文写作唯一工作区。<br>• [`charter/CHARTER.md`](Iteration_01/charter/CHARTER.md)：保 Main 科学重构总章程、3 天生死验证门、五方协作协议与排期<br>• [`charter/LEGACY_LANDMINES_CHECKLIST.md`](Iteration_01/charter/LEGACY_LANDMINES_CHECKLIST.md)：旧稿 5 大历史暗雷清零核查表<br>• [`discussion/`](Iteration_01/discussion/)：Gemini + Claude + GPT 交叉方案讨论与独立红队审校记录<br>• [`code/`](Iteration_01/code/)：重构后的实验、归因分析与图表自动导出代码<br>• [`data/`](Iteration_01/data/)：真实下游任务评测集与双自动裁判 + 人工盲审记录<br>• [`results/`](Iteration_01/results/)：唯一权威汇总结果 JSON（大体积原始日志与权重留存算力服务器）<br>• [`paper/`](Iteration_01/paper/)：新论文写作主目录（雨潇主笔区，严格执行代码直出图表与字体加粗门禁） |
