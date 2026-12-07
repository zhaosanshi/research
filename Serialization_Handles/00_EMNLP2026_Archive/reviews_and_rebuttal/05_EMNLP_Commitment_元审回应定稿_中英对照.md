# EMNLP 2026 Commitment 元审回应（Response to Meta-Review）最终提交稿 · 中英对照

> 提交日期：2026-08-01  
> 提交目标：EMNLP 2026 Main Conference Commitment（绑定 ARR 2026 May Submission 2357）  
> 赛道：`Interpretability and Analysis of Models for NLP`

---

## 一、英文最终提交原文（1,723 字符，上限 2,000 字符）

```text
Thank you for the meta-review. Reviewer NwnL proposed framing the work as a localized intervention and probe rather than an architectural claim. We accepted this framing and supplied a manuscript-wide revision plan that makes this claim boundary explicit. For the camera-ready, we will retitle the paper “Controlling and Probing Parser Compliance with a Rank-1 Residual-Stream Direction”; define the direction as a learned intervention handle, not a native component, module, or circuit; state that the disrupted-generator account remains compatible with the evidence; and treat the probe only as a controlled association. We will also improve DAS exposition, writing, formatting, artifact indexing, and Appendix S traceability.

We highlight two factual clarifications from the discussion. First, the scale checks show that the joint parser-disruption/content-preservation result is not confined to 7–8B: it also appears in Qwen models at 14B, 32B, and 72B (n=96 per reported layer), with matched random-direction SDR of 0% and field preservation scored independently by two automatic judges (DeepSeek and GPT-5.4), with all disagreements manually adjudicated. We do not claim a scale trend, task generalization, or comparable-size cross-family replication. Second, the original submission's complete dataset and scripts were present at submission in the Software ZIP; we failed to additionally register the archive under the separate Datasets field, which caused the empty metadata entry. Exact paths and contents were documented in our public response.

Accordingly, we ask the Senior Area Chairs to interpret the mechanistic concern under the narrowed claim and weigh the discussion evidence alongside the meta-review.
```

---

## 二、逐句中文翻译

1. **Thank you for the meta-review.**  
   感谢这份元审稿意见。

2. **Reviewer NwnL proposed framing the work as a localized intervention and probe rather than an architectural claim.**  
   审稿人 `NwnL` 建议将这项工作定位为局部干预和探针，而不是关于模型原生架构的主张。

3. **We accepted this framing and supplied a manuscript-wide revision plan that makes this claim boundary explicit.**  
   我们接受了这一定位，并给出了覆盖全文的修订计划，以明确这一主张边界。

4. **For the camera-ready, we will retitle the paper “Controlling and Probing Parser Compliance with a Rank-1 Residual-Stream Direction”; define the direction as a learned intervention handle, not a native component, module, or circuit; state that the disrupted-generator account remains compatible with the evidence; and treat the probe only as a controlled association.**  
   在最终定稿中，我们将把论文标题改为 *“Controlling and Probing Parser Compliance with a Rank-1 Residual-Stream Direction”*；将该方向定义为学习得到的干预把手，而非原生组件、模块或回路；明确说明“生成器被扰乱后退回散文”的解释仍与现有证据相容；并仅将探针结果视为受控关联。

5. **We will also improve DAS exposition, writing, formatting, artifact indexing, and Appendix S traceability.**  
   我们还将改进 DAS 方法讲解、行文、排版、研究材料索引以及附录 S 的可追溯性。

6. **We highlight two factual clarifications from the discussion.**  
   我们提请注意讨论期间澄清的两个事实。

7. **First, the scale checks show that the joint parser-disruption/content-preservation result is not confined to 7–8B: it also appears in Qwen models at 14B, 32B, and 72B (n=96 per reported layer), with matched random-direction SDR of 0% and field preservation scored independently by two automatic judges (DeepSeek and GPT-5.4), with all disagreements manually adjudicated.**  
   第一，规模检查表明，“破坏解析器合规性同时保留内容”这一联合结果并不局限于 7–8B 模型：它同样出现在 14B、32B 和 72B 的 Qwen 模型上（每个报告层 `n=96`）；匹配的随机方向对照结构破坏率均为 `0%`，字段保留率由两个自动判定模型（DeepSeek 与 GPT-5.4）独立评分，所有分歧均经过人工裁决。

8. **We do not claim a scale trend, task generalization, or comparable-size cross-family replication.**  
   我们不声称存在随规模单调变化的趋势，也不声称已实现任务级泛化或同等大尺寸下的跨模型家族复现。

9. **Second, the original submission's complete dataset and scripts were present at submission in the Software ZIP; we failed to additionally register the archive under the separate Datasets field, which caused the empty metadata entry.**  
   第二，原始投稿的完整数据集和脚本在投稿时就已包含在 `Software` 字段上传的 ZIP 压缩包中；我们的归档失误是没有再把数据单独登记到 `Datasets` 字段，导致审稿界面的数据集元数据为空。

10. **Exact paths and contents were documented in our public response.**  
    我们已在公开作者回复中列明了精确路径和记录数。

11. **Accordingly, we ask the Senior Area Chairs to interpret the mechanistic concern under the narrowed claim and weigh the discussion evidence alongside the meta-review.**  
    因此，我们请求高级领域主席按照收缩后的主张来评估机制层面的顾虑，并在参考元审意见的同时权衡讨论期间提交的证据。

---

## 三、结局与后续启示

- **结果**：EMNLP 2026 未录用（元审维持 `2.5 = Borderline Findings`，在 Commitment 终审池中落选）。
- **核心教训**：讨论期向 `NwnL` 妥协的“收缩主张版”虽然诚实安全，但也把论文天花板锁死在了 `3.0`（Findings 级别）。要在下一轮稳进 **Main（主会）**，不能靠单纯退缩主张，必须在 `Iteration_01` 中补齐**深层时间窗口/注意力头机制**与**正向无损格式救援的真实下游收益**。
