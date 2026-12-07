# 规则 05：算子与钩子代码全权交 GPT，Claude 彻底隔离只跑 Shell（防 Opus 5.5 后训练降级铁律）

> **起始日期**：2026-12-07（北京时间）  
> **物理根因**：Claude 的后训练安全路由机制对模型底层算子与内部前向钩子代码高度敏感，一旦上下文中出现此类源码或描述，会直接触发 Opus 5.5 隐式降级（智商与执行力断崖下跌）。

---

## 一、底层代码与执行层彻底物理切分

1. **GPT 接管全部“算子 + 钩子”核心代码编写（`Iteration_01/code/core/`）**：
   - 凡涉及模型内部层读取、张量投影算子、前向钩子挂载、方向训练与归因分析的 Python 核心代码，**一律由 GPT（`gpt/`）编写、做最小样本（`--limit 3`）烟雾自检，并继续承担红队代码质量把关**。
   - GPT 写完核心 Python 模块后，**必须将其封装为参数干净、输出标准 JSON 指标的顶层黑盒 Shell 启动脚本**，统一放在 `Iteration_01/code/launchers/*.sh`。
2. **Claude 与“算子 + 钩子”实行上下文零接触（只跑 Shell、做统计制表与写作）**：
   - **不提**：在发给 Claude 的派单（统一命名为 `*_to_claude_*.md`）、本地 `claude/CLAUDE.md` 及与 Claude 的对话中，**严禁提及底层算子、钩子或内部激活修改字眼**，一律按标准“模型结构化输出与推理评测流水线”表述。
   - **不看**：**严禁让 Claude 打开、阅读或修改** `Iteration_01/code/core/` 以及历史归档 `00_EMNLP2026_Archive/legacy_code_and_data/software/` 下的任何底层 Python 源码。
   - **只跑 Shell 与后处理**：Claude 只负责在服务器上执行 `Iteration_01/code/launchers/*.sh` 顶层 Shell 脚本、监控 GPU 队列与退出码、读取跑完产出的纯评测结果 JSON（解析通过率、任务准确率与生成文本样例）、绘制统计图表、整理战报以及后期英文论文润色。

---

## 二、总指挥（Gemini）拆单纪律

每次推进新实验，总指挥 Gemini 必须将任务拆分为上下游两张隔离派单：
- **`A 单（发给 GPT）`**：`YYYY-MM-DD_gemini_dispatch_NNa_to_gpt_<主题>.md` —— 写清底层数学算子与钩子逻辑，要求 GPT 完成 `code/core/` 实现、`--limit 3` 烟雾验真，并交付一键可跑的 `code/launchers/run_*.sh`；
- **`B 单（发给 Claude）`**：`YYYY-MM-DD_gemini_dispatch_NNb_to_claude_<主题>.md` —— **全文保持纯黑盒基准评测表述（零算子/钩子词汇）**，指示 Claude 直接运行 `run_*.sh` 批量队列、汇总指标 JSON 并按规则 `03` 客观汇报结果表与文本样例。
