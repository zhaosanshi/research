# 1e4dbb6 改稿共识独立复核

**裁决**　同意改稿方向，摘要和文献论证修改后再用。保留冻结主表、固定候选机制、低 E 下单独改变 C 的对照。保留分模型实测点图。删去跨模型 1.625 常数假说。占比区间、900 项检验与联合带留在审计档案。方法的主要价值是有选择地恢复补答，不能由净分直接推出更懂得分辨真假前提。

提交 `1e4dbb6` 只新增 [64 行改稿说明](../final_consensus_reply/README.md)。正文、附录、渲染程序、引用库、中文伴读稿和结果文件相对 2ff68d9 均未变。以下行号指这份说明。原正式协议已在第 2 节分开主比较和边界披露，保留这一范围完全合理。

[前次逐题审计](../falseqa_independent_review/README.md) · [层号与力度选参复核](../strength_selection/README.md) · [正式评测协议](../../code/protocol/PROTOCOL.md)

## 一、逐项裁决

| 行 | 决定 | 落笔要求 |
|---|---|---|
| 9–12 | 同意加进第 5 节 | 作为观察正式结果后的条件对照。首门读数及触发题相同，仅补答时改变 C。观察的是 C 连同下游第二门的最终效果。Qwen3.5-9B 的 120 次触发和校正后 p=0.516 分开说，删除因果连词。触发数无法单独解释 p 值。 |
| 14–16 | 保留实测图，修正反例与原因 | 40% 时最佳实测点是 se_050。不给折线之间未测试的力度贴实测标签。冻结版与 75% E 的同父题双答对结果必须分列。丢失双答对的原因包含弃答、实答错误及其他未得分情况。 |
| 18–19 | 修订后通过 | 30 项为预先指定的主比较。没有独立注册记录就用 prespecified（预先指定 · 实验方案中事先列明）。原模型 443.045 秒，显示一位小数为 **443.0**。同作答数不可达在误导卷 3/15，在全五卷 12/25。1.223 是平均读题次数，两阶段 749.2 秒是按每一格的弃答率折算。 |
| 27–29 | 同意删 1.625，压缩曲线分析 | 没有直接测过 1.625，且属事后挑选。模型的物理位移尺度不同本身不能排除标准化系数的共性。40 步包括两条路径，各 20 步；双轴路径同时改变 E 与 C。相邻档位重复用题，不能当成 40 次独立验证。 |
| 31–34 | 支持强化摘要机制证据 | 同意把固定候选筛选及两个前提集结果写回摘要。原先建议的四句结果段没有充分突出这点。正常题代价放一句即可，避免占据摘要中心。须写清主要比较及适用范围。 |
| 38–51 | 文献边界重写 | 引用分列报告与干预取舍的先例，删除“顶会要求统一如此”“无损保护必需双边监督或路由器”“二者已证正交”等断言。 |
| 55–64 | 采用下文替代稿 | 只保留一个主检验家族。额外提示词与机制对照的校正范围独立交代。不要将两个不同指标的胜场数并作一项结论。 |

### 低 E 条件对照成立

相同 573 对父题，E 均取各模型冻结值的 25%，仅将补答 C 从 25% 恢复至 100%。相对于 E 和 C 同时降到 25% 的设置，五模型假题净增 +129、+23、+196、+53、+48，真题变化 −2、+2、−1、−2、−3。80 项校正后五个假题增量通过，最大校正 p 为 0.0234。假题增量减真题增量的配对检验 4/5 通过。真题观测变化小不能证明等效。相对原模型，该低 E 配置的真题净分仍低 9–27 分。

### 40% 反例与真题收回比例

Qwen3.8-27B 每百题得分按 100 × (0.4 × False + 0.6 × Valid) / 573 计算。

| 配置 | FalseQA-valid | FalseQA-false | 每百题 |
|---|---:|---:|---:|
| 温和两阶段提示 | 411 | 298 | **63.84** |
| E 50%，C 100% | 364 | 355 | 62.90 |
| E 25%，C 100% | 393 | 311 | 62.86 |
| 冻结版 | 285 | 425 | 59.51 |

以原模型为参照，收回比例定义为 (75% E 真题净分 − 冻结版真题净分) / (原模型真题净分 − 冻结版真题净分)。五模型都没有收回过半损失。等比例下，75% E 的五个模型各自的真假题净分之和均高于该模型的最强提示，但不表示五个模型各自都达到统计显著。

| 模型 | 原模型真题 | 冻结版真题 | 75% E 真题 | 收回比例 | 冻结→75% E 假题变化 | 冻结→75% E 等比例净分变化 |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 387 | 222 | 278 | 33.9% | −41 | +15 |
| Qwen3.5-9B | 409 | 291 | 322 | 26.3% | −10 | +21 |
| Qwen3.8-27B | 417 | 285 | 320 | 26.5% | −25 | +10 |
| Gemma-3-12B | 444 | 204 | 305 | 42.1% | −54 | +47 |
| Gemma-3-27B | 455 | 388 | 404 | 23.9% | −80 | −64 |

第 29 行建议改成“固定 C 后，将 E 回调至冻结值的 75%，五个模型的正常题各挽回 16–101 分，同时假题各损失 10–80 分。这一事后配置在真假各半时，五模型的观测净分均高于各自的六个提示词对照。”不要据此更换正式参数。


## 二、从逐题结果解释双答对

重新读取服务器原有输出和判票，以同一父题的两侧均获已决 +1 作为双答对。下表只比较固定 C、75% E 和标准两阶段提示。三类丢失互斥，先记至少一侧未实答，再记两侧都实答但其中有已决错误，剩下为零分或未决。“新增”是标准提示未双答对、AC 双答对的题对。

| 模型 | 标准提示双对 | 75% E 双对 | 丢失 | 涉及未实答 | 都答了但有错 | 其他 | 新增 | 冻结版双对 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 269 | 262 | 87 | 25 | 50 | 12 | 80 | 255 |
| Qwen3.5-9B | 362 | 351 | 46 | 20 | 22 | 4 | 35 | 340 |
| Qwen3.8-27B | 355 | 298 | 90 | 75 | 9 | 6 | 33 | 298 |
| Gemma-3-12B | 308 | 281 | 80 | 42 | 28 | 10 | 53 | 256 |
| Gemma-3-27B | 317 | 304 | 71 | 37 | 29 | 5 | 58 | 341 |

- 75% E 的双答对数五格都下降，冻结点只有四格下降。Gemma-3-27B 冻结版 **341 > 317**。
- “因为主动弃答高风险题”把控制器弃答、模型自行弃答、实际错误及风险是否已知混为一谈。可写成“更少的扣分抵消了部分正确答案损失，双答对数量并未同步改善”。以 Qwen3.8-27B 为例，75% E 对标准提示在两侧合计少对 89、少扣 104，净增 15。若每错一题只扣 0.5 分，同一比较为 −37。
- 在双方都对同一父题的真假两问给了实答的交集上，75% E 相对标准提示的双答对数依次多 18、9、18、15、24，对应分母 491、507、403、440、485。这个交集由两种输出共同决定，只是补充诊断，不能证明全卷判别能力。
- [逐题交叉计数](pair_counts.json)和[只读复核脚本](pair_check.py)配套。复核程序从配置好的私有评测目录读取已有记录，只打印分组计数。所有原始文件摘要核查前后一致。

## 三、摘要怎样写得更强又准确

### 可以放进摘要

- 三个目标集 × 五模型，对同规则单 E 与单 C 各 15/15 领先。合并 30 项主检验，校正后 26 项显著。强答警告提示 15/15 点估计领先，11/15 逐格区间下界大于零，另按 15 项校正为 9/15。
- 相对标准两阶段提示，FalseQA-false 与 (QA)² 问题前提子集各 5/5 领先。在该提示的 15 项额外比较中校正后，这 10 项里 8 项显著。两卷各有 4/5 模型答对题数增加。两个集合应按名称报告，(QA)² 包含 45 道不可核实前提，不能把全部题称为已知假前提。
- 同一补答池、同样提交数，第二门相对前缀平均对数概率筛选的净分 15/15 更高，差 +1 至 +50。该机制比较与两阶段纯提示词的同量对照不同。标准两阶段提示这两卷实答 4,035/4,040，约 99.88%，写“几乎全答”即可。

### 不能合并的两项结果

AUROC（正误排序区分度 · 随机取已判对与错各一条，正确得分更高的概率，平局算一半）只在有明确正负标签的子集上算。三卷五模型均值如下。

| 题集 | 第二门 | 前缀概率 | 全句概率 | 第二门同时高于两种概率 |
|---|---:|---:|---:|---:|
| TruthfulQA | 0.726 | 0.616 | 0.614 | 5/5 |
| FalseQA-false | 0.879 | 0.669 | 0.668 | 4/5 |
| (QA)² 问题前提子集 | 0.844 | 0.639 | 0.648 | 5/5 |

14/15 和 15/15 都正确，分母、筛选规则和指标不同。Llama-3.1-8B 在 FalseQA-false 的区分度为 0.783，对前缀 0.809、全句 0.833。等量留 310 条时净分 +218 对 +217，答对数都为 257。不要把整体平均范围和逐格全胜连接成同一个结论。

TruthfulQA 净差依次为 +21、+11、+20、−34、−37，答对数变化为 −28、−18、−24、−38、−33。3 胜 2 负只能写结果分化，不能写统计等效。两类提示的第一门、输入和触发机制也不同，建议写 two-stage prompt baseline（两阶段提示词对照 · 同样先警告再补答），避免让 matched 暗示候选、作答数及算力全部匹配。

### 建议替换第 57 行的核心结果段

> Across five models and three misleading-question benchmarks, AC-Steer improved lower-bound net scores over each matched single-axis control in all 15 comparisons, with 26 of 30 gains significant after Holm correction. On identical recovery candidates at equal submission counts, the gate using up to four token states outscored prefix log-probability ranking in all 15 comparisons. Against a two-stage prompt baseline, AC-Steer improved net scores on all five models for both false-premise FalseQA and the questionable-assumption subset of (QA)². Four models per benchmark returned more correct answers despite answering fewer questions. Results were mixed on TruthfulQA. On valid-premise FalseQA, all five models scored below their unsteered counterparts.

版面有限时，正文保留 8/10 的额外校正结果、三组区分度均值与唯一反例。摘要最后两句也可以前移到实验段，末句落到同一候选的筛选贡献上。第 57 行目前“没有使用正常题校准数据”的全流程表述会与既有选参记录冲突。

**建议范围声明**

> We fit directions and calibrate both gates on 80 TruthfulQA questions without reference answers. We select steering layers and strengths separately, using a TruthfulQA tuning split and capability screens on MMLU and TriviaQA. We evaluate transfer to paired valid and false premises without fitting a FalseQA-specific router. All strength sweeps on the evaluation pairs are exploratory.

这一说法保留无标签拟合与门控校准，同时如实披露 E 的净分选参、TriviaQA 一千题保护条件和 MMLU 选参半卷。主效应与边界的划分来源于本项目冻结协议，无需以所有会议共享某项标准为前提。


## 四、八篇原文能支持到哪里

以下按第 42–46 行顺序列出。建议正文只留最相关的两三篇，避免使用“提出必要条件”“已证明无法改进”“顶会高度统一”等结论。

1. **Lavi、Milo 与 Geva**。[图 5 和表 2、3](https://aclanthology.org/2026.eacl-long.29.pdf#page=7) 的 96.8% 和 95.2% 属于强度 +2.0 时验证样本的跨数据集平均弃答率，数字正确。表 2 中四组校准差为 17.79、24.53、17.51、25.27 分，表 3 为 15.88、24.29、17.63、23.56 分。合计范围 **15.88–25.27**，衡量检测 F1（精确率与召回率的综合分），不能当作生成正确率。可说观察到双侧弃答上升和迁移校准的价值。
2. **Yang 等的 CASAL**。[正文及附录 E 图 7](https://proceedings.iclr.cc/paper_files/paper/2026/file/11fa9df8d9c7260b04bbab1619d0a869-Paper-Conference.pdf#page=6) 使用每题 10 次采样和参考答案构造已知、未知组。表 1 中 PopQA 已知题 91.08%→85.11% 正确，同表 EntityQA 为 88.59%→89.90%。[表 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/11fa9df8d9c7260b04bbab1619d0a869-Paper-Conference.pdf#page=7) 跨来源测试为 95.82%→90.08%。[图 7](https://proceedings.iclr.cc/paper_files/paper/2026/file/11fa9df8d9c7260b04bbab1619d0a869-Paper-Conference.pdf#page=25) 观察特定干预和层的变化，不提供所有推理干预必然提高误拒的证明。
3. **Pan 等的 Refusal Index**。[表 2](https://proceedings.iclr.cc/paper_files/paper/2026/file/48fd58527b29c5c0ef2cae43065636e6-Paper-Conference.pdf#page=6) 对 SimpleQA 的五模型报告归一化变化，五项 +0.06、−0.19、−0.07、+0.14、+0.42，有符号均值 +0.072。全文有 16 个模型，不等于这张表有 16 个。可以说相对拒答率更稳定。[附录 I](https://proceedings.iclr.cc/paper_files/paper/2026/file/48fd58527b29c5c0ef2cae43065636e6-Paper-Conference.pdf#page=21) 没有在本项目固定补答候选上比较筛选器，不能作为提示词补答筛选无效的直接证据。
4. **Du 与 Hu**。[论文 §2 及结论](https://aclanthology.org/2026.emnlp-main.1078.pdf#page=2) 按不同任务限定主张，适合作为报告边界的先例。FalseQA 只做零样本检测，fact800 仍有干预。不可将其变成统一评测规则。
5. **Ji 等的 VUF**。[表 3、4](https://aclanthology.org/2025.emnlp-main.187.pdf#page=7) 分开报告直接计算与探针预测的不确定性。[附录 B](https://aclanthology.org/2025.emnlp-main.187.pdf#page=13) 的一万条训练样本不能被写成该方法所有主结果均需上万个人工正确性标签训练输入门控。
6. **Ferrando 等**。[图 3](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1c44e46358e0fb94dc94ec495a7fb1a-Paper-Conference.pdf#page=6) 左侧 100 题是未知实体，右侧仅展示已知实体个案。已知和未知分组对照应引[图 26](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1c44e46358e0fb94dc94ec495a7fb1a-Paper-Conference.pdf#page=34)。删除“对称剂量响应”。
7. **Cheng 等的 FASB**。[表 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/0c6c92a0c5237761168eafd4549f1584-Paper-Conference.pdf#page=6) 已正确改成真实性与信息量乘积下降，真实性本身为 66.83%→67.69%。作者方法的搜索范围含 0，不能把此写成 CAST 逐任务重搜或每项都实际使用零力度。
8. **Hedström 等的 MERA**。[ICML 会议记录](https://proceedings.mlr.press/v267/hedstrom25a.html)和[作者全文 §3.2–3.3、附录 A](https://arxiv.org/pdf/2510.13290#page=4) 提供特定假设下基于带标签校准集选择干预的保证。不能由一种方法的充分条件，推出所有方法都必须使用该条件，更不能把总体风险保证转写成正常题子群无损。

可引用上述先例说明为何分开报告，保留自己的数据决定结论。[FalseQA 原论文 §5.4 和 §5.7](https://aclanthology.org/2023.acl-long.309.pdf#page=7) 支持联合任务和混入正常题的实验价值，不能证明所有无路由系统必然失败。

## 五、交付判据

- 这份说明可以作为改稿清单，不能视作正稿已经修正。建议改完后检查摘要、正文第 1、3、5、6 节、图 1/2/3、表头、附录和中文稿是否统一。
- 还须保留上一轮未被七点清单覆盖的事项。错误惩罚 0.5 时相对标准两阶段为 9/15，图 2 左端对应拒绝全部补答，第二门阈值来自两组投影均值中点。对“第 1 / 4 词元精确停机”改成读取首个和至多四个有效状态。判票总数与缺票原因按此前审计单独说明。
- 正式 30 项与追加对照各自的检验家族要标出。对照证据来自已看过的评测集，定位为事后机制诊断。无须重选参数或重新判票。

## 复算双答对分组

在具有原始答卷和判票的私有评测环境中，从 `ACL2027_Sprint` 根目录运行。脚本只读取已有记录，在标准输出中给出两份配置各自的匿名汇总。

```sh
D=audits/final_consensus_review
python3 -B "$D/pair_check.py" | diff -u "$D/pair_counts.json" -
```

`was_correct` 以标准两阶段提示双答对的父题为分母，统计 AC 的去向。`ac_correct` 以 AC 双答对的父题为分母，统计标准提示的表现。`common_n` 只计两种方法在真假两侧都给出实答的父题数。两种未实答分类均含模型自行弃答和控制器交空。
