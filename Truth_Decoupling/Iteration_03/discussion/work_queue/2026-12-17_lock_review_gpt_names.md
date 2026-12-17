# 两阶段问答控制的候选名称与英文标题

撰写人　赵磊（GPT-6 代笔）　｜　2026-12-17　｜　[提案第三节](2026-12-17_gemini_final_lock_and_ai_review_audit.md#L85-L103) · [文献与重名核验](2026-12-17_lock_review_gpt_prior.md) · [终审结论](2026-12-17_lock_review_gpt_report.md)

## 先排除容易被误解的方案

1. **CEDAR**。已有 [ACL 2026 中文论辩数据集](https://aclanthology.org/2026.acl-long.238/) 和 [EMNLP 2026 Findings 具身控制方法](https://aclanthology.org/2026.findings-emnlp.652/) 使用该名。缩写依靠连词补 A。“释放”预设正确知识在干预前已经存在，当前实验还不能直接证明这一点。
2. **DECAF**。有直接的[问答领域同名方法 DecAF](https://arxiv.org/abs/2210.00063)，另见 [ACL 2025 语料工具](https://aclanthology.org/2025.acl-demo.34/)。读者还可能把两个英文词连读成“对某个命题的确信程度”，忽略愿不愿回答与判断真假之间的区别。
3. **DEC-Loop**。三个旧名中最可取，暂未查到完全同名的同领域方法。但“环”容易暗示持续迭代到收敛。这里实际是两个有限判断。若坚持使用这个名字，摘要首段就应说明这一点。

## 四个独立提案

| 方法简称 | 英文全称 | 中文直译和具体含义 | 主要代价 |
|---|---|---|---|
| **ACTS-QA** | Abstention-Conditioned Two-Axis Steering for Question Answering | 以弃答为条件的双轴问答引导 · 预测可能弃答时才启动促答试探 | 须在定义中写明条件是预测信号，模型尚未正式交出弃答 |
| **DACS-QA** | Dual-Axis Control for Selective Question Answering | 选择性问答的双轴控制 · 分别调整误导警觉和作答承诺 | 表达稳健，读者仅看名称还不知道何时触发第二次判断 |
| **PRCS-QA** | Prefix-Regulated Commitment Steering for Question Answering | 由回答开头调节的作答承诺引导 · 用短前缀决定是否交卷 | 容易误解为在生成词元处连续写入，实际只在读提示时写入 |
| **TACIT-QA** | Two-Axis Control with Internal Tests for Question Answering | 带内部检验的双轴问答控制 · 两次观察模型内部状态 | 易记，但“内部检验”不够具体，单独搜索 TACIT 也不够专一 |

按完整英文名及含 QA 后缀的候选简称做公开检索，未定位到完全同名的相关论文。不保证唯一，也不建议截掉 QA 后缀。命名时没有把底层方向提取算法、严格正交、知识已被准确定位或运行一定更快写进名称。

## 三个整篇标题

| 取向 | 英文标题 | 中文含义 |
|---|---|---|
| **首选，ACL** | **When Should a Language Model Answer After Hesitating? Two-Axis Steering for Misleading Questions** | 语言模型犹豫后何时应当回答？针对误导性问题的双轴引导 |
| **次选，ICML** | **Abstention-Conditioned Two-Axis Steering for Selective Question Answering** | 以弃答信号为条件的选择性问答双轴引导 |
| 机制分析 | **Separating Misconception Alertness from Answering Commitment in Language Models** | 在语言模型中区分误导警觉与作答承诺 |

## 排名与取舍

**第一名 ACTS-QA**，配第二个标题时定义最准确。投语言处理方向时我更推荐第一个标题，先提出问题，再说干预手段。把犹豫操作化为 E 条件下的首词弃答读数，不能泛化成模型的心理状态。

**第二名 DACS-QA**，可配第三个标题。如果后续更强调跨模型的两种弃答现象与力度权衡，这个名字更耐用。若稿件只能证明作答量变化，就把第三个标题的强分离表述降为研究问题。

其余次序为 PRCS-QA、TACIT-QA、DEC-Loop、CEDAR、DECAF。选名不改变程序或数据。SS-DAS 继续作为旧结果检索代号，待作者确认后再统一改展示名。

## 变更记录

| 日期 | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-17 | 提交四个新方案、三个标题及七个名称的统一比较 | 赵磊（GPT-6 代笔） |
