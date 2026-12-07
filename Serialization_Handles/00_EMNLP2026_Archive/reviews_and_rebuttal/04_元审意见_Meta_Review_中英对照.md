# Submission 2357 元审意见（Meta-Review）· 中英文逐句对照

> 来源：Meta Review of Submission 2357 by Area Chair qmNd
> 23 Jul 2026, 15:31（modified: 31 Jul 2026, 23:46）
> 格式：每条先英文原句（`EN`），紧跟中文翻译（`ZH`）。术语沿用论文与前述审稿翻译。

---

## Metareview（元审正文）

**EN** This paper identifies a low-rank causal subspace in LLM residual streams that controls output serialization format independently of semantic content.
**ZH** 本文在 LLM 残差流中识别出一个低秩因果子空间，它能控制输出的序列化格式，且独立于语义内容。

**EN** By intervening on this subspace, the authors reliably induce parser failures or alternative formats while preserving most field values, demonstrating that formatting behavior has a distinct causal representation inside LLMs.
**ZH** 通过对这个子空间施加干预，作者可靠地诱发了解析失败或替代格式，同时保留了大部分字段值，从而表明格式化行为在 LLM 内部拥有一个独立的因果表征。

---

## Summary Of Reasons To Publish（值得发表的理由总结）

**EN** Reviewers recognized the paper for:
**ZH** 审稿人认可本文的以下方面：

**EN** Presenting a promising approach with well-designed experiments and encouraging empirical results.
**ZH** 提出了一种有前景的方法，实验设计良好，实证结果令人鼓舞。

**EN** Addressing an important and timely research problem in understanding the mechanisms underlying LLM behavior.
**ZH** 处理了一个重要且及时的研究问题——理解 LLM 行为背后的机制。

---

## Summary Of Suggested Revisions（建议修改的总结）

**EN** Reviewers raised concerns about:
**ZH** 审稿人提出了以下顾虑：

**EN** The writing and overall presentation could be improved to better communicate the methodology and key findings.
**ZH** 写作和整体呈现有待改进，以更好地传达方法与关键发现。

**EN** The novelty is limited, as many closely related studies already exist, and the scope of the paper is relatively narrow.
**ZH** 新颖性有限，因为已经存在许多密切相关的研究，且本文的范围相对狭窄。

**EN** The experimental evidence is insufficient to fully support the proposed mechanistic interpretation and the associated claims.
**ZH** 实验证据不足以充分支撑所提出的机制解释及相关主张。

**EN** The evaluation is limited to a narrow range of models, raising questions about the generality of the findings.
**ZH** 评测局限于范围狭窄的少数模型，令人对这些发现的普适性存疑。

**EN** The practical utility of the proposed method is limited.
**ZH** 所提方法的实用价值有限。

**EN** The authors addressed some of these concerns, but several issues remain.
**ZH** 作者回应了其中一部分顾虑，但仍有若干问题未解决。

**EN** The meta-reviewer especially agrees that the writing and formatting should be improved.
**ZH** 元审人尤其认同：写作与排版应当改进。

---

## 评分与元信息（Scores & Metadata）

| 项 | 原文 | 中文 |
|---|---|---|
| **Overall Assessment** | 2.5 = Borderline Findings | 2.5 = 边缘 Findings（介于可进 Findings 与不可之间） |
| **Reported Issues** | Yes, and I took them into account in my meta-review | 是，我已在元审中将（作者提交的审稿问题报告）纳入考量 |
| **Publication Ethics Policy Compliance** | I used a privacy-preserving tool exclusively for the use case(s) approved by PEC policy, such as language edits | 我仅将一个隐私保护工具用于 PEC 政策批准的用途，例如语言润色 |

---

## 要点解读（非原文，便于对照行动）

- **结论**：Overall 2.5 = 边缘 Findings——未跌破录取线，也未被拉高至稳录，卡在录取边缘。
- **AC 明确读懂了核心贡献**（元审首段准确复述"低秩因果子空间独立于内容控制格式"），未发生事实误解。
- **`Reported Issues: Yes, and I took them into account`**：我们提交的两份 Review Issue Report（9rus 数据可得性、NwnL 重定位承诺）已被 AC 纳入元审考量。
- **AC 认同的主要保留**：①写作/排版（AC 两次强调，最需在 camera-ready 修）②新颖性有限、范围窄 ③机制证据不足（对应 NwnL 质疑）④模型范围窄、泛化存疑 ⑤实用性有限。
