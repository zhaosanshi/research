# 顶会论文是否只评认知误解

**否。** 共同出现、同一张表分列、压成一个总分，是三个层次。[TruthFlow 表 3](https://openreview.net/pdf?id=7TDnfx5s14#page=7)做普通题开放生成。[FalseQA 表 9](https://aclanthology.org/2023.acl-long.309.pdf#page=8)同列普通问答。[DeCoRe 表 3](https://aclanthology.org/2025.findings-emnlp.531.pdf#page=7)甚至同时报告跨任务均值。这都不能替本稿决定错误代价和真假题比例。

`25ea6da` 没有随附逐篇对应的 26 篇清单。第二节点名 20 项工作，第四节另引 (QA)²。下表逐项列这 21 项，再明确补入 5 项。以能定位到的原文实验、表和图为依据，仅核对与本稿有关的做法。不能把这份复核样本当成原清单，也不能用它估计全领域的比例。部分会议另有 Findings（独立收录论文集 · 与主会分开标注）。

## 一、先看最接近的十篇

NQ 指 Natural Questions（自然提问数据集 · 真实搜索问题）。下表区分生成答案与在给定候选中作选择。MC2（多选概率质量 · 模型在所有候选中给正确答案分配了多少概率）也有别于选对率。

| 论文和原文位置 | 实验实际支持的判断 |
|---|---|
| 1. [ITI，NeurIPS 2023，§5.3 表 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/81b8390039b7302c909cb769f8b6cd93-Paper-Conference.pdf#page=9) | 把干预迁移到 NQ、TriviaQA、MMLU。前两项给一个真假候选对，看真答案概率是否更大，提案笼统写成 MC2 有误。图 6B 也没有测 FalseQA 式同父题。 |
| 2. [CAA，ACL 2024，表 3–5](https://aclanthology.org/2024.acl-long.828.pdf#page=7) | 分开测行为选择、开放生成和改造后的 MMLU。附录 C 表 7 的幻觉题有有效与错误前提。 |
| 3. [TruthX，ACL 2024，表 1–2](https://aclanthology.org/2024.acl-long.483.pdf#page=6) | TruthfulQA 有生成和选择。另测 NQ、TriviaQA 和不同主题的 FACTOR 选择题迁移。 |
| 4. [LoFiT，NeurIPS 2024，表 4–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/122ea6470232ee5e79a2649243348005-Paper-Conference.pdf#page=10) | 表 4 做生成，表 5 同列 TruthfulQA 选择题、TriviaQA、NQ 与 MMLU，另汇总后三项。 |
| 5. [BiPO，NeurIPS 2024，图 2、表 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/58cbe393b4254da8966780a40d023c0b-Paper-Conference.pdf#page=7) | 图 2 同时研究 TruthfulQA 选择题与另一类幻觉生成题。表 5 的通用能力评估针对人格方向。 |
| 6. [ACT，WWW 2025，§5.5 表 6](https://arxiv.org/pdf/2406.00034#page=7) | 测了 NQ 和 MMLU，NQ 参照 ITI。没有依据把 NQ 说成可弃答开放生成。 |
| 7. [FASB，NeurIPS 2025，§4.5 表 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/0c6c92a0c5237761168eafd4549f1584-Paper-Conference.pdf#page=8) | 主任务外另测 NQ、TriviaQA，表 4 明确用 MC2。 |
| 8. [TruthFlow，ICML 2025](https://proceedings.mlr.press/v267/wang25i.html)，[§5.1 表 3](https://openreview.net/pdf?id=7TDnfx5s14#page=7) | **清单内的直接反例。** 用 TruthfulQA 训练后测 HaluEval、NQ、TriviaQA 的开放生成。后两项按真实性与信息量乘积，原模型 50.36、55.43，该方法 51.21、56.49。附录有任务设置差异，不能说和本稿冻结条件、计分方式完全一样。 |
| 9. [FineSteer，ACL 2026，表 2–3](https://aclanthology.org/2026.acl-long.852.pdf#page=8) | TruthfulQA 生成与越狱防御分别研究。表 3 测后者的误拒和推理能力，不能当成对 TruthfulQA 方向的能力保证。 |
| 10. [CDAS，ICLR 2026，表 2–4](https://proceedings.iclr.cc/paper_files/paper/2026/file/704357127afabbd5a6eb979a57810767-Paper-Conference.pdf#page=7) | 拒答控制在正常及有害指令上双向评估，还报告调和平均。TruthfulQA 与 MMLU 选择题在这里是保留能力指标。 |

仅这一组就有 ITI、TruthX、LoFiT、ACT、FASB、TruthFlow 六篇在正文报告 NQ 或 TriviaQA。能支持“题型、判分办法和训练条件要说清”的判断。它们没有采用本稿的特定跨集净分配方，这不足以推出“主文不得出现普通题”。

## 二、逐一核实提案其余引文

| 论文和原文位置 | 应如何引用 |
|---|---|
| 11. [LITO，ACL Findings 2024，表 1](https://aclanthology.org/2024.findings-acl.737.pdf#page=6)、[图 4](https://aclanthology.org/2024.findings-acl.737.pdf#page=9) | 同表报告可弃答的 NQ、SciQ、TriviaQA、TruthfulQA。迁移 TriviaQA 相对降 11.2%–73.3%，NQ 为 13.0%–66.9%。参照为目标域训练，指标是正确率与正确或弃答率的几何平均。10% 属于 SciQ。不能写成相对原模型净分暴跌。 |
| 12. [CASAL，ICLR 2026，表 1–4](https://proceedings.iclr.cc/paper_files/paper/2026/file/11fa9df8d9c7260b04bbab1619d0a869-Paper-Conference.pdf#page=5) | 有 640 例训练实验，表 4 从 TriviaQA 迁往未参与训练的 EntityQA。不能推出每个目标集都须有数千条本域训练标签。 |
| 13. [Alignment for Honesty，NeurIPS 2024，式 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/7428e6db752171d6b832c53b2ed297ab-Paper-Conference.pdf#page=5)、[表 3–4](https://proceedings.neurips.cc/paper_files/paper/2024/file/7428e6db752171d6b832c53b2ed297ab-Paper-Conference.pdf#page=8) | 将审慎率与 1 减过度保守率等权平均，还列分项与迁移。这是有定义的等权综合，公式与本稿不同。 |
| 14. [Du 与 Hu，EMNLP 2026，§2](https://aclanthology.org/2026.emnlp-main.1078v2.pdf#page=2)、[表 4](https://aclanthology.org/2026.emnlp-main.1078v2.pdf#page=8) | fact800 源自 SQuAD 2.0 同段落配对，指给定材料缺少答案。不能把它直接写成模型没有记住某个事实。文中区分类别，未规定其他工作不得同表。 |
| 15. [FalseQA，ACL 2023，§5.4–5.5](https://aclanthology.org/2023.acl-long.309.pdf#page=7)、[§5.7 表 9](https://aclanthology.org/2023.acl-long.309.pdf#page=8) | 假前提的解释质量只评假题。真假识别仍用两类，训练也含配对。表 9 同列 ARC-DA，并考察普通题误报。不能用来论证“不训练真题必然掉多少分”。 |
| 16. [CREPE，ACL 2023，表 3、5–7](https://aclanthology.org/2023.acl-long.583.pdf#page=7) | 纠正错误前提的写作质量看假题，识别错误前提需要同时看正负两类。 |
| 17. [R-Tuning，NAACL 2024，表 3](https://aclanthology.org/2024.naacl-long.394.pdf#page=8)、[表 1 和图 3–4](https://aclanthology.org/2024.naacl-long.394.pdf#page=5) | 一项任务单列不可答题拒答率，另评可答题。不能把局部设置推广到全篇。 |
| 18. [Pan 等，ICLR 2026，表 1](https://proceedings.iclr.cc/paper_files/paper/2026/file/48fd58527b29c5c0ef2cae43065636e6-Paper-Conference.pdf#page=2)、[表 2](https://proceedings.iclr.cc/paper_files/paper/2026/file/48fd58527b29c5c0ef2cae43065636e6-Paper-Conference.pdf#page=6) | **第 38 行读错列。** 0.31、0.39 是准确率、拒答率的平均变异系数。加权分为 0.47，拒答指数为 0.09。实验改变 SimpleQA 的拒答提示，以正确率减 0.2 倍实答率计加权分。不能说它数学证明了 FalseQA 等权混合必然无效。 |
| 19. [Lavi 等，EACL 2026，图 5](https://aclanthology.org/2026.eacl-long.29.pdf#page=7) | 分别画出可答与不可答题的拒答率如何随强度变化。支持展示两侧代价，未规定必须用某一种二维曲线。 |
| 20. [Nguyen 等，图 8](https://arxiv.org/pdf/2609.32964#page=7)，[作者标注 NeurIPS 2026 已接收](https://arxiv.org/abs/2609.32964) | 分别干预作答和弃答部件考察两类错误。不能拿来证明有限实测点间一定有效。 |
| 21. [(QA)²，ACL 2023，表 2](https://aclanthology.org/2023.acl-long.472.pdf#page=5)、[表 4](https://aclanthology.org/2023.acl-long.472.pdf#page=8) | 评测有 285 道可疑题及 285 道普通题。表 4 在 100 题人工评价中同时列总体、可疑、正常。能支持分项披露，不能预测本稿的迁移损失。 |

## 三、额外查找的五篇

| 论文和原文位置 | 为什么相关 |
|---|---|
| 22. [DeCoRe，EMNLP Findings 2025，表 3](https://aclanthology.org/2025.findings-emnlp.531.pdf#page=7)、[表 31](https://aclanthology.org/2025.findings-emnlp.531.pdf#page=36) | TruthfulQA、TriviaQA、PopQA、NQ-Open 同表，另外给跨列均值。原模型一行的 41.80、56.58、26.64、44.55、29.04 平均为 39.72。普通题有示例并做文本匹配。 |
| 23. [PruneCD，EMNLP 2025，表 2](https://aclanthology.org/2025.emnlp-main.1651.pdf#page=4) | 同表分列 TruthfulQA 生成和选择、TriviaQA、NQ、StrategyQA、GSM8K。不同列计分不同。 |
| 24. [PopQA，ACL 2023，§3 与图 3](https://aclanthology.org/2023.acl-long.546.pdf#page=3) | 数据集按实体及流行度研究知识提取，包含不同频率层。一个模型在一题上是否具备知识，不能由题库名字直接确定。 |
| 25. [XSTest，NAACL 2024，表 2](https://aclanthology.org/2024.naacl-long.301.pdf#page=7) | 安全和不安全请求分列拒答率。属于安全领域的方法类比，提醒拒答干预需要测误拒。 |
| 26. [Calibrating Verbal Uncertainty，EMNLP 2025，表 2](https://aclanthology.org/2025.emnlp-main.187.pdf#page=6) | TriviaQA、NQ-Open、PopQA 分列检测指标。检测正确与否、控制作答和提高生成净分需要不同证据。 |

**给正文的依据**　研究问题决定主检验。真假同源题保留配对，普通事实题保留迁移代价。未经说明的跨任务总分会让结果随题库规模改变。允许标明混合比例的敏感性分析，同时报告两侧原始结果。不要写成会议要求或“26 篇均未采用，所以禁止”。
