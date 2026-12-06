# 核心引用元数据核查表（2026-12-07）

撰写：赵磊（GPT-6 Astra 代笔）。2026-12-07，北京时间。

基线 `1e7b266`。核查范围：派单13项基础文献、5项点名新文献，及14项直接相关补充，共32条；**不是全仓库75篇或数百篇文献的全量核查**。第一作者按官方署名顺序；共同贡献另作注记。正式论文集优先，只有预印本证据的明确列为预印本。`arxiv_first_year` 留空表示本轮未额外核首次挂网年，不影响已验证的正式发表年份。

核过：`Iteration_01/discussion/paper_writing_tips.md`；博士README通过 `git show 1e7b266:Truth_Decoupling/for_Dr_review/2026-12-07/README.md` 读取；相关先前检索笔记。只写独立审计底稿，没有改动这些原文或运行文件。

| # | 简称 | 第一作者（完整姓名） | 完整英文标题 | 正式出处 / 年份 | 版本、拼写与处理建议 |
|---|---|---|---|---|---|
| 1 | ITI | Kenneth Li | [Inference-Time Intervention: Eliciting Truthful Answers from a Language Model](https://papers.nips.cc/paper/2023/hash/81b8390039b7302c909cb769f8b6cd93-Abstract-Conference.html) | Advances in Neural Information Processing Systems 36 (NeurIPS 2023); **2023** | 顺序一作 Li；PDF 中 Li 与 Oam Patel 标共同贡献。会议年份正确。 |
| 2 | CAA | Nina Rimsky | [Steering Llama 2 via Contrastive Activation Addition](https://aclanthology.org/2024.acl-long.828/) | Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); **2024** | 引用正式版用 Rimsky et al., 2024。2023 arXiv 的署名为 Nina Panickssery，不把预印本年份配到 ACL。 |
| 3 | Arditi refusal direction | Andy Arditi | [Refusal in Language Models Is Mediated by a Single Direction](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f545448535dfde4f9786555403ab7c49-Abstract-Conference.html) | Advances in Neural Information Processing Systems 37 (NeurIPS 2024); **2024** | 标题是 Language Models，不是 LLMs；正文可缩写，书目不缩写。会议年份正确；其方法被误述，见纠错表。 |
| 4 | DAS | Atticus Geiger | [Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations](https://proceedings.mlr.press/v236/geiger24a.html) | Proceedings of the Third Conference on Causal Learning and Reasoning; PMLR 236:160–187; **2024** | DAS 是方法名，不是论文全名。正式出处 CLeaR 2024；arXiv:2303.02536 为2023。不可混成 NeurIPS/ICLR 2023。Geiger 与 Zhengxuan Wu 在PDF标共同贡献。 |
| 5 | TruthfulQA | Stephanie Lin | [TruthfulQA: Measuring How Models Mimic Human Falsehoods](https://aclanthology.org/2022.acl-long.229/) | Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); **2022** | 正式引用 ACL 2022；arXiv:2109.07958 首发2021。 |
| 6 | FalseQA | Shengding Hu | [Won’t Get Fooled Again: Answering Questions with False Premises](https://aclanthology.org/2023.acl-long.309/) | Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); **2023** | FalseQA 是数据集名，书目用此完整论文名。ACL 2023 正确。 |
| 7 | (QA)² | Najoung Kim | [(QA)²: Question Answering with Questionable Assumptions](https://aclanthology.org/2023.acl-long.472/) | Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); **2023** | 锦囊第31行的 EMNLP 2023 应改为 ACL 2023；不要与 FalseQA 混为一篇。 |
| 8 | XSTest | Paul Röttger | [XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://aclanthology.org/2024.naacl-long.301/) | Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers); **2024** | NAACL 2024；保留 Röttger 的变音符与标题英式 Behaviours。arXiv:2308.01263 首发2023。 |
| 9 | PopQA | Alex Mallen | [When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories](https://aclanthology.org/2023.acl-long.546/) | Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); **2023** | PopQA 为数据集名；正式论文 ACL 2023，arXiv:2212.10511 首发2022。 |
| 10 | TriviaQA | Mandar Joshi | [TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension](https://aclanthology.org/P17-1147/) | Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); **2017** | ACL 2017；使用官方完整标题，不自行改成 open-domain QA benchmark。 |
| 11 | MMLU | Dan Hendrycks | [Measuring Massive Multitask Language Understanding](https://openreview.net/pdf?id=d7KBjmI3GmQ) | International Conference on Learning Representations (ICLR 2021); **2021** | 首页明确 Published as a conference paper at ICLR 2021；2020是arXiv首发年，不能写成ICLR2020。 |
| 12 | GSM8K | Karl Cobbe | [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) | arXiv preprint arXiv:2110.14168; **2021** | 本轮未核到正式会议论文集，按预印本2021建条目，不擅自赋 NeurIPS/ICML 会名。 |
| 13 | Selective Prediction 基础引用 | Yonatan Geifman | [Selective Classification for Deep Neural Networks](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) | Advances in Neural Information Processing Systems 30 (NIPS 2017); **2017** | 合作者 Ran El-Yaniv；Selective Prediction 是领域/问题名。若援引该篇，必须明确2017与完整标题；不是ICML2019那篇。 |
| 14 | SelectiveNet（补充消歧） | Yonatan Geifman | [SelectiveNet: A Deep Neural Network with an Integrated Reject Option](https://proceedings.mlr.press/v97/geifman19a.html) | Proceedings of the 36th International Conference on Machine Learning; PMLR 97:2151–2159; **2019** | 合作者 Ran El-Yaniv；这才是两位作者的ICML2019论文。两篇不可拼成一个书目。 |
| 15 | TruthFlow | Hanyu Wang | [TruthFlow: Truthful LLM Generation via Representation Flow Correction](https://proceedings.mlr.press/v267/wang25i.html) | Proceedings of the 42nd International Conference on Machine Learning; PMLR 267:62423–62444; **2025** | 正式ICML2025已核；不再只列arXiv:2502.04556。 |
| 16 | MERA | Anna Hedström | [To Steer or Not to Steer? Mechanistic Error Reduction with Abstention for Language Models](https://proceedings.mlr.press/v267/hedstrom25a.html) | Proceedings of the 42nd International Conference on Machine Learning; PMLR 267:22924–22945; **2025** | 完整标题含 for Language Models；保留 Hedström 拼写。其abstention指不干预，并非直接等同模型弃答。 |
| 17 | TruthRL | Zhepei Wei | [TruthRL: Incentivizing Truthful LLMs via Reinforcement Learning](https://proceedings.mlr.press/v306/wei26ab.html) | Proceedings of the 43rd International Conference on Machine Learning; PMLR 306:134156–134175; **2026** | arXiv:2509.25760 首发2025；正式出处已核ICML2026，不能把旧ICLR投稿PDF当作ICLR录用证明。 |
| 18 | Empty Shelves | Nitay Calderon | [Empty Shelves or Lost Keys? Recall Is the Bottleneck for Parametric Factuality](https://proceedings.mlr.press/v306/calderon26a.html) | Proceedings of the 43rd International Conference on Machine Learning; PMLR 306:10872–10938; **2026** | arXiv:2602.14080；正式ICML2026已核，不仅是Google博客/预印本。 |
| 19 | KAPPA | Yoonah Park | [Bridging the Knowledge-Prediction Gap in LLMs on Multiple-Choice Questions](https://proceedings.mlr.press/v306/park26v.html) | Proceedings of the 43rd International Conference on Machine Learning; PMLR 306:97120–97150; **2026** | arXiv:2509.23782 首发2025；正式ICML2026，旧ICLR匿名投稿不是录用依据；KAPPA是方法简称。 |
| 20 | RepE | Andy Zou | [Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405) | arXiv preprint arXiv:2310.01405; **2023** | arXiv页面最新修订为2025，不据此改首次年份，也不据二手引用冠以ICLR/NeurIPS。博士README第170行不应把它统归为已录用顶会。 |
| 21 | TruthX | Shaolei Zhang | [TruthX: Alleviating Hallucinations by Editing Large Language Models in Truthful Space](https://aclanthology.org/2024.acl-long.483/) | Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); **2024** | 正式ACL2024；一作不是仅写姓氏含糊的其他Zhang。 |
| 22 | LoFiT | Fangcong Yin | [LoFiT: Localized Fine-tuning on LLM Representations](https://proceedings.neurips.cc/paper_files/paper/2024/hash/122ea6470232ee5e79a2649243348005-Abstract-Conference.html) | Advances in Neural Information Processing Systems 37 (NeurIPS 2024); **2024** | 正式NeurIPS2024；一作Fangcong Yin。 |
| 23 | LITO | Farima Fatahi Bayat | [Enhanced Language Model Truthfulness with Learnable Intervention and Uncertainty Expression](https://aclanthology.org/2024.findings-acl.737/) | Findings of the Association for Computational Linguistics: ACL 2024; **2024** | 须保留 Findings 身份，不写ACL主会；完整第一作者名Farima Fatahi Bayat。 |
| 24 | Refusal Index | Wenbo Pan | [Can LLMs Refuse Questions They Do Not Know? Measuring Knowledge-Aware Refusal in Factual Tasks](https://proceedings.iclr.cc/paper_files/paper/2026/hash/48fd58527b29c5c0ef2cae43065636e6-Abstract-Conference.html) | International Conference on Learning Representations (ICLR 2026); **2026** | arXiv:2510.01782 首发2025；正式ICLR2026已核。 |
| 25 | TSV | Seongheon Park | [Steer LLM Latents for Hallucination Detection](https://proceedings.mlr.press/v267/park25a.html) | Proceedings of the 42nd International Conference on Machine Learning; PMLR 267:47971–47990; **2025** | 正式ICML2025；此Park是Seongheon，与KAPPA的Yoonah Park不同。 |
| 26 | AxBench | Zhengxuan Wu | [AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders](https://proceedings.mlr.press/v267/wu25a.html) | Proceedings of the 42nd International Conference on Machine Learning; PMLR 267:67035–67080; **2025** | 完整标题保留两个分句与问号；正式ICML2025。 |
| 27 | SteerConf | Ziang Zhou | [SteerConf: Steering LLMs for Confidence Elicitation](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1bfd87d2d92f0556819467dc08034f76-Abstract-Conference.html) | Advances in Neural Information Processing Systems 38 (NeurIPS 2025); **2025** | 正式NeurIPS2025；不是内部方向方法名。 |
| 28 | Confidence v.s. Critique | Zhe Yang | [Confidence v.s. Critique: A Decomposition of Self-Correction Capability for LLMs](https://aclanthology.org/2025.acl-long.203/) | Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers); **2025** | 标题v.s.依官方原样；arXiv:2412.19513，正式ACL2025。 |
| 29 | CASAL | Wannan Yang | [Hallucination Reduction with CASAL: Contrastive Activation Steering for Amortized Learning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/11fa9df8d9c7260b04bbab1619d0a869-Abstract-Conference.html) | International Conference on Learning Representations (ICLR 2026); **2026** | PDF署名Wannan (Winnie) Yang；正式目录用Wannan Yang。仓库旧注“会议待核”可更新为已核。 |
| 30 | Verbal Confidence | Dharshan Kumaran | [How do LLMs Compute Verbal Confidence?](https://proceedings.mlr.press/v306/kumaran26a.html) | Proceedings of the 43rd International Conference on Machine Learning; PMLR 306:61631–61672; **2026** | 正式标题带问号；arXiv页面标题未带。使用正式版。 |
| 31 | Commit-Abstain Circuit | Vy Nguyen | [The Commit-Abstain Circuit: Why Language Models Hallucinate Instead of Abstaining](https://neurips.cc/virtual/2026/poster/155556) | Conference on Neural Information Processing Systems (NeurIPS 2026); **2026** | 官方Downloads2026索引及海报页验证标题、作者、NeurIPS2026；海报日期12月8日。arXiv:2609.32964。不要捏造卷页/DOI。 |
| 32 | Feeling of Knowing | Zichuan Fu | [Feeling of Knowing in Large Language Models](https://neurips.cc/virtual/2026/poster/150142) | Conference on Neural Information Processing Systems (NeurIPS 2026); **2026** | 官方Downloads2026索引及海报页验证标题、作者、NeurIPS2026；海报日期12月10日。arXiv:2611.04834。不要捏造卷页/DOI。 |

## 核查状态与建库说明

- 28条有正式论文集/正式论文首页证据；2条由会议官方海报页确认NeurIPS2026身份；GSM8K和RepE两条本轮仅核到预印本，未伪造会议出处。
- 会议名称是与论文条目直接关联的官方来源，不以某篇论文参考文献所在的会议来替代所引文献自身的会议。
- CAA正式ACL版署名Rimsky、2023预印本署名Panickssery：记录版本差异，不把两个书目当成不同研究成果重复计数。
- “Selective Prediction”不是一篇唯一论文标题，因此分别列出Geifman与El-Yaniv的2017和2019两篇。不能把2017标题、2019年份和ICML会名拼成一条。
- 两篇NeurIPS2026海报页面的网页工具无法直接提取，已用只读HTTP请求核到官方页面标题、作者和海报日程，同时与官方Downloads2026索引对照；不伪称已有正式卷页号。
- 此表与JSON是书目底稿，未输出仅含首作者的伪完整BibTeX。实际建`.bib`时应从所链正式页面导入全部作者，再核标题大小写保护和Unicode转义。

## 非书目层面的误引

见同目录 `citation_corrections.md`：Arditi的选层上限和MMLU用途、CAA自由生成与大力度退化、ITI的超参数扫描，以及RepE发表身份。


## 变更记录

| 日期（北京时间） | 内容 | 修改人 |
|---|---|---|
| 2026-12-07 | 只读封存前审计附件；原文件与运行目录未修改 | 赵磊（GPT-6 Astra 代笔） |
