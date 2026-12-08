# references.bib 逐项核对（bbdd946）

对象：Iteration_02/draft/references.bib，共23条。下面区分已证实错误、信息不完整及已确认真实的2026新论文；不因前轮没见过某篇新文章就把它判作伪造。

## 已证实的9条作者字段错误

| 行号 / key | 当前问题 | 正确元数据与主源 |
|---|---|---|
| 11 / Hu2023FalseQA | 第二作者写Luo, Yuhang | 应为 **Luo, Yifan**。其他列出的作者、标题、ACL2023和页码一致。[ACL原始BibTeX](https://aclanthology.org/2023.acl-long.309.bib) |
| 19 / Kim2023QA2 | 除第一作者以外整组作者写错，多出无关姓名 | 正确为 **Najoung Kim; Phu Mon Htut; Samuel R. Bowman; Jackson Petty**。对应BibTeX：Kim, Najoung and Htut, Phu Mon and Bowman, Samuel R. and Petty, Jackson。[ACL原始BibTeX](https://aclanthology.org/2023.acl-long.472.bib) |
| 99 / Zou2023RepE | Koyuncu, Sanmi错误；增加Sakaguchi、Tadepalli；遗漏Fredrikson、Kolter | 正确尾部为 **Sanmi Koyejo; Dawn Song; Matt Fredrikson; J. Zico Kolter; Dan Hendrycks**，前面至Steven Basart的次序一致。[作者预印本](https://arxiv.org/abs/2310.01405) |
| 121 / Orgad2025KnowMore | Haim Kotek错误 | 应为 **Hadas Kotek**。正式ICLR2025，标题与其余作者一致。[ICLR正式条目](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a712d461e57201efe35d429a6f1731c1-Abstract-Conference.html) |
| 128 / Kumaran2026Confidence | 列了不在该文作者表中的Stephen M. Fleming | 正确为 **Dharshan Kumaran; Nathaniel Daw; Simon Osindero; Petar Veličković; Viorica Patraucean**。文章确实存在：Nature Machine Intelligence **8, 1411–1425 (2026)**，2026-09-07发布，DOI **10.1038/s42256-026-01293-x**。[期刊正式页](https://www.nature.com/articles/s42256-026-01293-x) |
| 136 / Pan2026RefusalIndex | 一作写成Xiang Pan | 应为 **Wenbo Pan**。正式ICLR2026身份正确，arXiv:2510.01782首发2025。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/48fd58527b29c5c0ef2cae43065636e6-Abstract-Conference.html) |
| 144 / Bayat2024LITO | BibTeX把复姓拆错，记为Bayat, Farima Fatahi | 正确家族名/名字字段为 **Fatahi Bayat, Farima**。作者全体为Farima Fatahi Bayat、Xin Liu、H. V. Jagadish、Lu Wang；ACL元数据写Jagadish, H.，PDF写H. V.。正式Findings of ACL2024，12388–12400页。[ACL原始BibTeX](https://aclanthology.org/2024.findings-acl.737.bib) |
| 151 / Zhou2025SteerConf | 一作写成Kaitlyn Zhou | 应为 **Ziang Zhou**；其余作者为Tianyuan Jin、Jieming Shi、Qing Li。NeurIPS2025卷38正确。[NeurIPS正式条目](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1bfd87d2d92f0556819467dc08034f76-Abstract-Conference.html) |
| 173 / Zong2026ICALM | 一作缩写成Y.，不对应真实名字 | 应为 **Haotian Zong**，其余为Binze Li、Yufei Long、Sinyin Chang、Jialong Wu、Gillian K. Hadfield。标题、arXiv:2604.03904及2026年份可核。[作者预印本](https://arxiv.org/abs/2604.03904) |

## 2026版本消歧：Kumaran是两篇文章，不应误合并

本稿的 *Causal evidence that language models use confidence to drive behaviour* 是真实期刊文章。此前已核的 *How do LLMs Compute Verbal Confidence?* 是另一篇ICML2026论文，两篇作者组合不同。不能为了对齐旧清单把本稿期刊条目替换为ICML条目。

本稿所引Gemma3-27B弃答范围66.5%到7.0%可在期刊正式论文图3及其正文找到，范围本身不是捏造；需要修的是作者字段。其图1阶段4还明确使用0%–100%的文字阈值指令，不能一面引用此文，一面声称任何提示只能二档。[期刊正式PDF](https://www.nature.com/articles/s42256-026-01293-x.pdf)；[另篇ICML论文](https://proceedings.mlr.press/v306/kumaran26a.html)

访问证据补充：Nature落地页及PDF的直接网页打开在本轮返回不可访问；作者/日期最初来自网页工具对该官方页与PDF第1页的索引抽取，数值范围来自官方PDF第3页、图3b的索引抽取。随后已成功直接读取Crossref的该DOI登记，独立确认题名、五作者、期刊、卷页与2026-09-07日期。保存文件为kumaran_nmi_crossref_metadata.json、kumaran_nmi_access_evidence.json；不称成功下载或完整阅读Nature全文，数值范围的证据级别明确限定为出版方PDF检索抽取。

## 信息不完整，宜补齐但不是已证实的错误

- 166 / Luo2026YOPO：Z.与一作 **Ziyang Luo** 相容，不能判错。完整作者为Ziyang Luo、Zhongyao Chu、Xinjie He、Youting Wang、Xukui Qin、Runxiong Wu、Yan-Syuan Chen；前两位共同贡献。标题及2026预印本ID真实。[arXiv:2608.14465](https://arxiv.org/abs/2608.14465)
- 159 / Yang2025Critique：一作Zhe Yang正确，缺其余作者；正式名单为Zhe Yang、Yichang Zhang、Yudong Wang、Ziyao Xu、Junyang Lin、Zhifang Sui。标题中v.s.为官方原样，ACL2025正确。[ACL正式条目](https://aclanthology.org/2025.acl-long.203/)
- 多条“and others”只适合临时占位，定稿宜导入官方完整BibTeX；不能仅补对第一作者就宣称作者表已完整核准。
- XSTest会名可补官方的“(Volume 1: Long Papers)”；Hannah Rose Kirk / 官方元数据Hannah Kirk属于完整名与目录缩写差别，本轮不把它列为硬错误。
- 23条均缺正式URL/DOI字段，主要不是事实错误，但补上能避免再次失去版本来源。
- RepE及GSM8K目前按预印本引用，符合本轮能核到的出处；不说它们绝无正式发表版本。

## 未发现硬错误的现有字段

Lin2022TruthfulQA、Rottger2024XSTest、Joshi2017TriviaQA、Mallen2023PopQA、Hendrycks2021MMLU、Cobbe2021GSM8K、Geiger2024DAS、Li2023ITI、Rimsky2024CAA、Arditi2024Refusal、Geifman2017Selective、Kadavath2022MostlyKnow的现有标题/署名/年份及已填页码，结合前轮官方核查与本轮补核未发现需列为硬错误的字段。DAS正式CLeaR2024、CAA正式版Rimsky2024均保持正确。

本轮没有生成一份替换生产文件的references.bib，也没有修改原稿。建议逐条按上述原始入口导入，而不是继续手工补写不确定的人名。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-08 | 归档2026-12-07审计报告及轻量核验结果，整理链接并完成发布卫生检查；未重跑审计 | 赵磊（GPT 代笔） |
