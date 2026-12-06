# 引用纠错与使用边界（2026-12-07；基线1e7b266）

撰写：赵磊（GPT-6 Astra 代笔）。2026-12-07，北京时间。

这是书目审计的附属纠错表。只提出改法，没有修改锦囊、博士材料、规则或运行文件。行号以基线为准；博士README由Git对象读取。事实与建议分开，未把文献审计扩成新的实验要求。

| 位置 | 事实核查 | 建议改法 |
|---|---|---|
| `Iteration_01/discussion/paper_writing_tips.md:31` | (QA)² 的正式论文在 **ACL 2023**，并非 EMNLP 2023。一作 Najoung Kim，完整标题为 *(QA)²: Question Answering with Questionable Assumptions*。[ACL正式条目](https://aclanthology.org/2023.acl-long.472/) | 把 EMNLP 2023 改为 ACL 2023。 |
| `for_Dr_review/2026-12-07/README.md:33` | Arditi附录C.1的条件为 **层号 l < 0.8L**，没有30%下限；并非30%–70%。[正式PDF附录C.1](https://proceedings.neurips.cc/paper_files/paper/2024/file/f545448535dfde4f9786555403ab7c49-Paper-Conference.pdf) | 删除“上限与Arditi一致”。30%–70%标作本项目设定。 |
| 锦囊:29–30；博士README:38、155 | Arditi选方向时最小化bypass_score，并约束induce_score>0、kl_score<0.1与上述层界；MMLU是§4.2/附录G.1的评估，不是“掉分≤1%”的筛选线。[同一正式PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/f545448535dfde4f9786555403ab7c49-Paper-Conference.pdf) | 改为“借鉴功能目标与正常输入副作用检查”，不要写“一比一同构”或把本项目1%阈值归给该论文。 |
| 锦囊:103 | Arditi表5的层位置并不全部在中点：如Llama-2 70B为层号21/80，Qwen72B为62/80。[正式PDF表5](https://proceedings.neurips.cc/paper_files/paper/2024/file/f545448535dfde4f9786555403ab7c49-Paper-Conference.pdf) | 删除“与Arditi拒答方向中点峰值一致”作为普遍规律的证据。 |
| 锦囊:24；博士README:38 | CAA有专门的§4.2自由生成实验，并报告扩大力度会降低生成文本质量；其TruthfulQA迁移实验不能代表整篇论文没有自由生成。[CAA正式PDF§4.2、附录H](https://aclanthology.org/2024.acl-long.828.pdf) | 删除“没有自由生成空间、暴露不出退化”。可准确区分我们的具体副作用测法与CAA的既有覆盖。 |
| 锦囊:25；博士README:38 | ITI §4.3/Fig.4扫描K与α，得分随力度呈倒U；§5.4/Fig.6讨论力度与帮助性的取舍。并非仅测温和固定档位。[ITI正式PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/81b8390039b7302c909cb769f8b6cd93-Paper-Conference.pdf) | 改成“前人已研究力度取舍；本项目补充自己的模型、题型与选参口径下的检验”。不能以对前作的错误概括制造新颖性。 |
| 博士README:170 | RepE本轮核到的是Zou等2023预印本，arXiv页面2025修订不等于正式2025发表；未核到能支持其顶会身份的正式会录。[RepE作者预印本](https://arxiv.org/abs/2310.01405) | 在ITI/Arditi之后把RepE标明“相关预印本”，不要一并称“同赛道录用论文”。 |
| 博士README:184 | Geifman与El-Yaniv分别有2017 *Selective Classification for Deep Neural Networks*、2019 *SelectiveNet* 两篇；“Selective Prediction”本身不是唯一书目。这些来源不等于已经证明本项目四行法严格支配任意全局平移。[2017正式条目](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)、[2019正式条目](https://proceedings.mlr.press/v97/geifman19a.html) | 指明实际引用哪篇；把+1/0/−1记为本项目采用的收益定义。具体占优命题的证明另核，不让文献署名替代推导。 |
| 近期笔记与后续bib建库 | CAA正式ACL版一作署名 **Nina Rimsky**，2023 arXiv版署名 **Nina Panickssery**。[ACL正式条目](https://aclanthology.org/2024.acl-long.828/)、[对应预印本](https://arxiv.org/abs/2312.06681) | 正式版统一用Rimsky et al., 2024；历史预印本可保留其版本署名与年份，不按两个成果重复计数。 |
| 近期笔记与后续bib建库 | DAS原论文正式CLeaR2024；LITO是Findings of ACL2024；GSM8K原文仅核到2021预印本。正式与预印本元数据详见主表。 | 不把DAS概括为NeurIPS/ICLR2023，不把LITO写成ACL主会，不给GSM8K补造会名。 |
| 近期2025/2026比较文献 | TruthRL、KAPPA、Empty Shelves已有ICML2026正式PMLR条目；CASAL、Refusal Index已有ICLR2026正式条目。 | 可更新旧笔记的“待核/仅预印本”状态；不能从旧匿名投稿页推断录用会。链接与第一作者均见主表。 |

## 本轮明确没有核到的事项

1. 没有宣称核过仓库全部75篇或数百条引用；这次为32条明确列出的核心及直接相关补充。
2. GSM8K、RepE：有可核的作者预印本，未找到足以写入正式会名的证据。“未核到”不等于声称它们绝不可能另有发表版本。
3. 两篇NeurIPS2026新文（Commit-Abstain Circuit、Feeling of Knowing）：官方会议索引及海报页已经确认，但本轮未核正式论文集页码/DOI，不填不存在或未核的字段。
4. 本轮以书目与上述直接误引为主，没有重新复现文献的实验表，不用“我们已经逐项复现”之类措辞。
5. “本项目实验结果能支持多强的机制/理论结论”由主报告单列；不能因书目年份正确就视作相应论证成立。

## 可直接采用的简短替换句（建议）

> 我们参考了既有激活干预研究对目标行为与正常输入副作用的区分。Arditi等（NeurIPS2024）的方向选择使用功能分数和正常输入分布偏移约束；本项目采用自己的候选层范围和MMLU阈值，并另检验自由生成中的事实性代价。CAA与ITI已经研究自由生成或干预力度取舍，我们的贡献应由本项目的对照结果界定。


## 变更记录

| 日期（北京时间） | 内容 | 修改人 |
|---|---|---|
| 2026-12-07 | 只读封存前审计附件；原文件与运行目录未修改 | 赵磊（GPT-6 Astra 代笔） |
