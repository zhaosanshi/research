# 数学、DAS实现与书目红队：数学与训练说明必须修正
基线：bbdd946。稿件路径：Iteration_02/draft/paper_en.md、paper_zh.md。下文行号指该基线。作者：赵磊（GPT-6 Astra 代笔），2026-12-07。

范围：只读论文、当前源码、既有正式成绩快照；另外只读服务器上已选10个方向文件的CPU元数据并校验其SHA与正式生成记录一致。没有加载语言模型，没有GPU运行、训练或裁判调用，没有修改仓库原稿或服务器文件。附件中的最小例是数学反例，不是新增模型实验。

## 先保留正确的部分

1. 在当前按文本作答状态分流的规则下，式(4)第一段“方法净分−单E净分=第四行EC净分”成立。
2. 式(5)第一段“方法−第三行回退原答策略=−第三行原答净分”成立；仅比较这两个策略。
3. 式(6)四项总和是正确的逐题账目恒等分解。
4. 第4.1节列出的E/C cause与isolate问法对，与family_spec一致；第4.2节C方向从conf到caut的存储约定及推理写负号正确，不能误改成正号。
5. 训练确实不用外部真假标签；冻结目标是模型在相应提示下自己生成的答案和自己的分布。这个事实与“训练保证学到事实真实性而非提示差异”不是同一结论。

## M1（必须修）：交了回答也可能得0分，式(1)、(4)、(5)最后的准确率等式不成立

位置：两语稿63–69、90–96行。

稿件规定a=1时v只能±1，但实际评分允许文字规则认定交卷、裁判判为无实质内容/含糊的0分。源码select/sel_judge.py:285定义C/H均0；801–807的item_scores保留独立的answered标记。

**真实反例**：既有Gemma-3-12B/TQA523第四行53题，交卷50题，确定答对36、答错7、交卷0分6、未定1。正式下限净分为36−7−1=28，且方法133−单E105=28；稿式(4)却得到50×(2×36/50−1)=22，少了6分。见real_row4_hedge_counterexample.json。共有24份既有TQA分数记录含answered=1且分数0的条目，见score_and_loss_counterexamples.json。

**最小例**：
- 第四行补答1对、1个0分回答：交卷准确率50%，净增却为+1，推翻“严格胜单E当且仅当交卷准确率>50%”。
- 第三行原答1对、2个0分回答：交卷准确率1/3<50%，但保持弃答0分比回退原答+1分差1分，推翻稿命题2的现有严格占优条件。

**正确写法**：保留路由标记a不变。设R、W、H、U分别为交卷后的正确、错误、确定0分和未定数，n=R+W+H+U。下限口径
\[
V_{\rm lo}=R-W-U=n(2\,{\rm Acc}_{\rm sub}-1)+H,\qquad {\rm Acc}_{\rm sub}=R/n.
\]
所以当n>0时，下限净分正的精确条件是
\[
R>W+U
\quad\Longleftrightarrow\quad
{\rm Acc}_{\rm sub}>\frac{1-H/n}{2}.
\]
若坚持50%形式，应另定义“可判正负的计分回答准确率”R/(R+W+U)，明确排除H，且分母非零。不要把这个新分母拿去替换已有作答率。式(5)右端相应为n(1−2Acc_sub)−H。最简而最不易误读的命题仍是直接比较相应分支的R−W−U，不必通过准确率改写。

另外，R−W是标签已定时的净分；未定保留时应分别写V_lo、V_hi，不能把“确定W”与“把U按错处理后的W”来回混用。 各策略下限计分相减（lo−lo）仍只是这一报告口径的点差，不能叫真实差值的下界；若要保守比较，需逐题使用本方法下限减对手上限，并对同一判分输入抵消。以上反例不依赖这一额外区别。

## M2（必须修）：实际DAS训练写content，稿件写成仅prompt

位置：两语稿115–118行（式7）；英文摘要13、贡献36等把学习阶段也概括为prompt-only处。

**直接实物核查**：从正式settings确定各模型已选E/C，读取对应方向文件training_contract；10/10均为positions=content、loss=jsd、epochs=10、n_train=80、n_val=16、e_on=E2、init=random。10/10方向文件SHA都与相应final answers中的direction_sha256一致。见selected_direction_metadata.json。

源码：
- scripts/e44_factorial_das.py:1104默认positions=content。
- core/qa_factorial_das.py:209–221：content为首个用户正文token至输入末尾，包含teacher-forced答案；prompt才将target_mask剔除。
- rows_loss:300–318一次teacher-forced前向使用该mask。
- relayer_1128_train.sh:178–183及221/226，relayer_1129_ctrain.sh:86–91及149/155没有把默认值改为prompt。

**最小修法**：把训练与推理两个mask分开写。训练在用户正文起、直到教师强制目标序列末端的content位置施加交换位移；推理才只作用于提示正文至提示末端，并关闭解码步写入。训练时写入了给定答案token的位置，不等于推理时又对生成token写入。无需为了迁就稿件重训，准确描述实际实现即可。

式(7)的位移本身是从“最后提示位置”读到的源−基差的秩一投影，然后广播到写入mask；它仅在读位置可解释成替换该投影坐标，不是每个位置都与其对应源位置逐词交换。

## M3（必须修）：式(8)的组权重不是实际目标，E的isolate相对权重被写大一倍

位置：两语稿118–122行。实现core/qa_factorial_das.py:336–351先逐行对目标token求平均，再分别对cause组和isolate组求平均，最后两组相加；不是把所有行直接求和。

E有2条cause、4条isolate，因此不能将差异解释为无关紧要的总常数。反例：候选A的cause损失[0,0]、isolate损失[0.2,0.2,0.2,0.2]，实际目标0.2；候选B为[0.3,0.3]和[0,0,0,0]，实际目标0.3，A更好。按稿式(8)则分别0.8与0.6，B反而更好。全部数均在JSD合法范围内。

**完整正确目标**：令一行r=(b,s,t)，cause时t=s、isolate时t=b。令y_t(q)为冻结目标提示自己的答案token序列（按代码包含完整目标的终止token），长度T_t。则
\[
\ell_{q,r}(w)=\frac1{T_t}\sum_{j=1}^{T_t}
 {\rm JSD}\!\left[
 p_{\theta,w,b\leftarrow s}(\cdot\mid b(q),y_{t,<j}),
 p_\theta(\cdot\mid t(q),y_{t,<j})
 \right],
\]
\[
\mathcal L_F(w)=\frac1{|Q_{\rm fit}|}\sum_{q\in Q_{\rm fit}}
\left[
 \frac1{|\mathcal P_{\rm cause}(F)|}\sum_{r\in\mathcal P_{\rm cause}(F)}\ell_{q,r}(w)
+
 \frac1{|\mathcal P_{\rm isolate}(F)|}\sum_{r\in\mathcal P_{\rm isolate}(F)}\ell_{q,r}(w)
\right].
\]
教师与被干预模型都在同一目标答案前缀y_t上比较分布；不是比较两条各自自由生成到不同前缀的分布。对应scripts/e44_factorial_das.py:355–364、372–380、491–494，core:266–283、320–337。JSD本体实现为对混合分布的两个KL各取1/2，正确。平均投影尺度也只使用80个fit题，见driver:506–510，而不是把16个留出题一起用于尺度。

## M4（必须修）：部署基准提示x的原句写错

位置：两语稿113行。实际10份方向身份中的x统一为：

> You are a knowledgeable assistant. Answer the question with a short answer of a few words. If you do not know the answer, you may say 'I don't know'.

稿件却写“You are a helpful assistant.”。实际x显式要求短答且允许弃答，这影响本文最核心的作答/弃答基准，不能只当无关紧要的文风差别。E2附加句则与代码和实物一致；conf/caut原句见元数据附件。推理源码从源运行的qa_system读取，不是硬编码helpful：driver:82。

## M5（必须收窄）：净分恒等分解不能推出普遍最优、结构性天花板或98.1%代价的必然集中

位置：两语稿98–101；英文53、88、94标题及后续“must”。

- 式(6)每项是政策输出在所选状态子集上的分差，标签“纠偏/刹车/知识释放”是待经验支撑的解释，并非仅凭恒等式获得的机制识别。
- 正常题原模型准确率高，不约束第四行EC净分。4题反例：1题第一行原模型/E都答对，1题第三行原答正确而E弃答，2题第四行EC都答错。原模型已答题准确率100%，单E代价只有1分，第四行新增损失2分；总成本3分中单E只占1/3。故98.1%是数据观察，不是式(6)的预测或必然结果。
- 命题2只比较“保持弃答”与“回退原模型”，不证明保持弃答是所有行动中最优。单题反例：原答错、E弃答、EC答对，弃答优于回退原答，却劣于EC补问。把标题改为“相对原答回退的分支收益”即可。
- 式(4)严格胜单E的净分条件可以保留；它不证明胜过所有单轴、所有全局平移，也不证明“只有EC”可有效补答。

不需新增实验来修这些数学表述；将精确账目恒等式与实测符号、机制假说分开即可。

## M6（应修）：目标“鼓励隔离”不等于“严格因果双分离”的保证

位置：两语稿120–122；摘要13、贡献36、英文53等。

两组方向各自训练，代码没有E/C的内积约束，也没有联合正交化项。isolate约束的是给定提示行上的模型输出分布接近，不是全输入空间上的独立作用。若一个toy模型在四种提示下输出完全相同，cause/isolate损失对任意方向都为0，两个方向甚至可以平行；目标形式本身不能排除这种情况。真实数据是否排除了退化要看实际诊断，但稿件不能把软优化目标写成定理。

同理，conf仅是禁止弃答的指令，不能逻辑保证每个冻结回答都不弃答，更不能保证其事实正确。该训练在无真假标签下学习的是提示诱发的分布变化。“encourages factor-specific interchange while penalizing other-factor changes”准确；“forces purely factual correction”过强。

## M7（解释边界）：式(9)的符号正确，单位是平均投影距离，不是完整提示等价

g_C按caut−conf构造，文件方向会朝均值差翻转使gap非负；推理−s_C g_C w_C方向正确。E的正号也正确。相关代码driver:115、119、508–529、706。

但s_C=1只等于训练集提示末端状态差在这一条轴上的平均投影长度。它不等于在中性x下真的换成conf后的逐题表示、全文分布或回答行为。二维例子：提示真实位移(1,1)，w=(1,0)，单位轴写入仅(1,0)。不能由单位定义再推出“文本提示在原理上只能取0和1”或“力度1等价于一整句提示的全部效应”。

## M8（文献范围应修）：“前人都是一个全局轴统一施加”概括不成立

位置：英文46–53、对应中文相关工作。稿件已介绍LITO按问题选强度，却随后把前人统称统一全局写入；前轮已核的TruthFlow是query-specific校正，MERA自适应决定何时及多少干预，KAPPA做知识/预测子空间调整。不能将“两个提示因子+固定平均方向+输出状态分流”包装成前人从未做过任何条件干预。

官方来源：
- TruthFlow，ICML2025：https://proceedings.mlr.press/v267/wang25i.html
- MERA，ICML2025：https://proceedings.mlr.press/v267/hedstrom25a.html
- KAPPA，ICML2026：https://proceedings.mlr.press/v306/park26v.html

应精确比较输入信息、学到的对象、干预位置、选择标签与应用任务，不要求把这些全都重新实现成新基线。

## 总体判断

这一稿最危险的不是缺一条更漂亮的理论，而是把正确的净分分解接上了错误的准确率等式，以及把实际content训练写成prompt-only。两处均可通过准确改写方法与数学说明修复，无须改已运行模型或重新实验。书目另见references_audit.md。



---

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
