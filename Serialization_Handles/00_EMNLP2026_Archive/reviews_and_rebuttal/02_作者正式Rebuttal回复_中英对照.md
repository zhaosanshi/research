> **本文件只给赵磊自己读，不发出去。** 发 OpenReview 时**只复制每段 `[EN]` 后面的英文**，中文（`[中]`）一律不带。全文一共**三条 Official Comment**（正式评论 · 正常答辩帖）：NwnL 一条、Ya4T 一条、9rus 一条——**没有 General Response（总回复），本轮不在论文主题页发东西**。每条从它的 `## RESPONSE TO REVIEWER X` 标题开始，复制到下一条 `---` 之前（9rus 复制到文件末尾）。英文与主稿第 53 行起的正文**逐字一致**——弯引号、`代码`、$公式$、粗体、脚注标记 [1] [2] 都没动。中文只是给你对照看意思用的。

---

## RESPONSE TO REVIEWER NwnL / 回复审稿人 NwnL

---

**[EN]** We thank the reviewer for identifying the central gap in our framing: a learned direction can be sufficient to control behavior without being the model's own representation of that behavior. We agree that the introduction asks for an architectural conclusion that the experiments do not establish. We therefore take the reviewer's recommended reframing path rather than argue for the stronger mechanistic interpretation.

**[中]** 感谢审稿人点出我们框架里最要命的一个缺口：一根学出来的方向（direction），能足够地控制行为，但这不等于它就是模型自己对这个行为的表征（representation）。我们承认，引言里要的是一个架构层面的结论，可实验根本没证到那一步。所以我们接受审稿人建议的重定性路线，不再硬撑那个更强的机制解释。

---

### 1. Title, abstract, and claims will be reframed around localized control and probing / 标题、摘要和主张都会围绕「局部控制 + 探测」重新定性

---

**[EN]** We will retitle the paper **“Controlling and Probing Parser Compliance with a Rank-1 Residual-Stream Direction.”** The revised abstract and introduction will ask two narrower questions: whether a compact learned direction can selectively control raw parser compliance while baseline-relative field content is evaluated separately, and whether projection onto that direction predicts unintervened parse outcomes.

**[中]** 我们会把论文改名成 **“Controlling and Probing Parser Compliance with a Rank-1 Residual-Stream Direction.”**（用一根秩一（rank-1 · 只用一根方向）残差流（residual stream · 每个 token 逐层携带的主干隐状态）方向去控制并探测解析器合规性）。改后的摘要和引言只问两个更小的问题：第一，一根紧凑的学出来的方向，能不能有选择地控制 raw parser compliance（原样可解析 · json.loads 直接能过），同时把 baseline-relative field content（相对基线的字段内容）单独另算；第二，把激活投影到这根方向上，能不能预测「不干预时」的解析结果。

---

**[EN]** The revision will make the control-versus-explanation boundary explicit throughout the paper:

- `handle` will mean a learned direction sufficient to alter behavior under intervention, not a recovered native representation, module, or circuit;
- the architectural question about a compact internal “component” will be removed;
- the separately trained XML result will be described as target-conditioned steering, not evidence of a universal serialization component;
- model-native “component,” “module,” and “serialization mode” language will be removed or rewritten in the Results, Discussion, Conclusion, Limitations, Ethics, captions, and appendices.

**[中]** 改后的稿子会在全文里把「控制」和「解释」这条界划清楚：

- `handle`（把手 · 能拨动行为的杠杆，不等于模型原生零件）今后只表示「在干预下足以改变行为的一根学出来方向」，不表示我们挖出了模型的原生表征、原生模块（module）或回路（circuit · 真正执行该功能的计算路径）；
- 那个关于「模型内部有个紧凑 component（组件）」的架构问题，直接删掉；
- 单独训出来的 XML 结果，改叫 target-conditioned steering（面向目标的定向操控），不再当成「存在一个通用序列化组件」的证据；
- Results、Discussion、Conclusion、Limitations、Ethics、图表说明和附录里，凡是「模型原生的 component / module / serialization mode（序列化模式）」这类说法，全部删掉或改写。

---

**[EN]** The revised abstract's core result will be correspondingly limited: at selected layers, the rank-1 intervention makes every compliant baseline fail raw parsing for each tested 7–8B model on the 96-pair split; separately, Qwen3-8B retains 418/424 (98.6%) baseline-relative fields after adjudication. This establishes intervention sufficiency at the tested layers. It does not localize an endogenous representation or identify a circuit.

**[中]** 摘要里的核心结果也相应收窄：在选定的若干层上，这个 rank-1 干预能让每一个原本合规的 baseline（基线 · 不干预时的正常输出）都过不了原样解析——这对每个受测的 7–8B 模型、在 96 对的评测切分上都成立；另外单独看，Qwen3-8B 在人工裁决（adjudication · 两个自动评判不一致时人来定）之后，保住了 418/424（98.6%）个相对基线的字段。这只证明了「在受测层上，干预足以做到这件事」，并没有定位到一个 endogenous representation（内生表征 · 模型自己本来在用的编码），也没有指认出任何回路。

---

### 2. The disrupted-generator interpretation is fully compatible with the evidence / 「被打断的生成器」这个解释，跟证据完全兼容

---

**[EN]** We agree with the reviewer's alternative reading and will state it directly.

**[中]** 审稿人给的另一种读法，我们同意，而且会在文里直接讲明。

---

**[EN]**
- **Sufficiency versus native representation.** DAS optimizes a direction that makes the intervened distribution follow the source behavior. Success therefore identifies an effective lever; it does not show that the unmodified model normally uses that direction as its serialization representation.
- **Table 15.** The symbol intervention rules out only direct suppression of the tested JSON punctuation logits. It does not rule out the broader class of disrupted-generator explanations.
- **XML and direction similarity.** The separately optimized XML handle shows that the intervention method can steer toward a non-default target. The weaker XML success rate and the cosine similarity between learned directions do not establish a shared native structural component, and we will no longer present them that way.
- **Table 16.** Forcing four tokens from each sample's counterfactual baseline restores raw parseability in 93.8% of outputs while DAS remains applied at the same strength. This is consistent with the reviewer's trajectory-level account. Because the prefix is sample-specific and privileged, the result neither identifies the disrupted computation nor constitutes a deployable repair.

**[中]**
- **「足够」不等于「原生表征」。** DAS（分布式对齐搜索 · 学一根方向，把两个输入在这方向上的分量互换）优化出的是一根方向，它让「被干预后的分布」去跟着 source（源）行为走。所以做成了，只说明找到了一根有效的杠杆；它并不能说明「没被改过的模型」平时就把这根方向当作它的序列化表征在用。
- **Table 15（表 15）。** 那个符号（symbol）干预只排除了「直接压制受测的 JSON 标点 logits」这一种可能，它排除不掉「被打断的生成器」这一大类更宽的解释。
- **XML 和方向相似度。** 单独优化出来的那个 XML 把手，说明这套干预方法能朝一个非默认目标去操控。XML 那边成功率更低、加上两根学出来方向之间的余弦相似度（cosine similarity），这些都撑不起「存在一个共享的原生结构组件」的结论——今后我们不再这么写。
- **Table 16（表 16）。** 从每个样本各自的 counterfactual baseline（反事实基线 · 同一样本不干预时本来会输出的东西）里强塞进头 4 个 token，在 DAS 仍然以同等强度施加的情况下，93.8% 的输出恢复了原样可解析。这跟审稿人「轨迹层面（trajectory · 生成轨迹）」的说法一致。但因为这个前缀是每个样本专属、且是「开了天眼」硬塞的，所以这个结果既没指认出「到底哪段计算被打断了」，也算不上一个能上线的修复。

---

### 3. What the remaining controls support / 剩下那些对照实验能撑住什么

---

**[EN]** The submitted content-mismatch control supports only selective behavioral control. At alpha=0.9, raw JSON compliance is 0/96, both independent judges mark 422/424 base-entity fields as preserved, and heuristic containment finds 0/400 exact source-entity values. Thus parser behavior changes while measured base content remains and no exact source-value carryover is detected. This does not establish a native format representation.

**[中]** 已提交的 content-mismatch（内容错配）对照，只能撑起「有选择的行为控制」这一条。在 alpha=0.9 时，原样 JSON 合规率是 0/96，两个独立评判（judge）都判定 422/424 个 base（基线实体）字段被保住了，而启发式（heuristic）包含检测在 400 个里找到 0 个原样照搬的 source 实体值。也就是说：解析器行为变了，但测到的基线内容还在，也没检测到任何 source 值被原样带过来。这撑不起「存在一个原生的格式表征」。

---

**[EN]** The submitted probe is likewise compatible with disrupted generation. On 528 unintervened generations elicited by 22 deliberately clean, noisy, or conflicting system prompts, the final-prompt-token projection separates raw-parse successes from failures with sign-invariant AUROC 0.911, versus 0.814 for first-token-`{` log probability (paired-bootstrap difference 0.097, 95% CI [0.048, 0.149]). We treat this as a controlled association only: it is one model and layer, the prompts are deliberately constructed rather than production failures, and the baseline is weaker than a trained linear probe. Why a direction optimized through intervention also predicts unintervened outcomes remains an open association to explain, not evidence that the direction is the model's native serialization representation.

**[中]** 已提交的那个 probe（探针 · 不干预，只看投影能否预测成败）同样跟「被打断的生成」兼容。在由 22 条「故意做干净、做嘈杂、或做互相冲突」的系统提示引出的 528 条「不干预」生成上，把最后一个提示 token 的激活做投影，能把「原样解析成功」和「失败」分开，符号无关 AUROC 达到 0.911，而拿首 token 是 `{` 的对数概率当基线只有 0.814（配对自助法（paired-bootstrap）差值 0.097，95% 置信区间 [0.048, 0.149]）。我们只把这当成一个「受控的相关性」：只有一个模型、一层，提示是故意构造的、不是线上真实故障，而且这个基线比一个训练过的线性探针还弱。至于「一根靠干预优化出来的方向，为什么也能预测不干预时的结果」，这仍是一个待解释的开放相关性，不能当成「这根方向就是模型原生序列化表征」的证据。

---

**[EN]** We agree that successful transplantation into a JSON-naive model would support the substantially stronger component claim described by the reviewer. We have not performed that experiment. The revision will present it as future work and will not imply that the present interventions establish component identity.

**[中]** 我们同意：如果能成功把它移植（transplantation）到一个没见过 JSON 的（JSON-naive）模型里，那确实能撑起审稿人说的那个强得多的「组件」主张。这个实验我们没做。改后的稿子会把它写成未来工作，绝不会暗示「现在这些干预已经确立了组件身份」。

---

## RESPONSE TO REVIEWER Ya4T / 回复审稿人 Ya4T

---

**[EN]** We thank the reviewer for the accurate summary and concrete suggestions. We address each concern below: dataset availability, model scale, task scope and downstream generalization, practical utility, prediction baselines, method novelty, and abstract presentation.

**[中]** 感谢审稿人准确的总结和具体的建议。下面逐条回应：数据可获取性、模型规模、任务范围与下游泛化、实用性、预测基线、方法新颖性、以及摘要的呈现方式。

---

### 1. Dataset availability / 数据可获取性

---

**[EN]** **The complete dataset underlying the submitted paper was already included in the original ZIP attached to the submission's `Software` field; it is neither institution-only nor being supplied for the first time during discussion.** We bundled code and data in that archive but did not also register it under the separate `Datasets` field, so the reviewer-facing metadata displayed no dataset entry. That filing error is ours.

**[中]** **支撑本论文的完整数据集，原本就已经打包在投稿时挂到 `Software` 字段的那个 ZIP 里了；它既不是「只有本机构内部才拿得到」，也不是「答辩期间才第一次给出来」。** 我们把代码和数据一起打进了那个压缩包，但没有同时在单独的 `Datasets` 字段里也登记一份，所以审稿人看到的元数据里没有数据条目。这个填表失误是我们的。

---

**[EN]** After downloading the ZIP from the `Software` field, the `data/` directory contains:

- `data/instances/entities_all_60.jsonl`: all 60 synthetic entities, categories, field keys, and train/evaluation splits;
- `data/instances/eval_instances_96.jsonl`: all 96 held-out evaluation pairs, including baseline, DAS, and random-control outputs with parser labels;
- `data/instances/cp_field_judgments.jsonl`: all 2,120 field-level content-preservation judgments;
- `data/instances/roundtrip_outputs.jsonl`: all 96 round-trip extraction records;
- `data/results/`: 57 result JSON files supporting the submitted tables and appendices;
- `data/human_adjudication/`: 10 audit CSVs plus a README, including annotator sheets, disagreement records, and adjudicated outcomes.

**[中]** 从 `Software` 字段把 ZIP 下下来后，`data/` 目录里有：

- `data/instances/entities_all_60.jsonl`：全部 60 个合成实体、类别、字段键，以及训练/评测切分；
- `data/instances/eval_instances_96.jsonl`：全部 96 对留出（held-out）评测对，含 baseline、DAS 和随机对照的输出，带解析器标签；
- `data/instances/cp_field_judgments.jsonl`：全部 2,120 条逐字段的内容保留判定；
- `data/instances/roundtrip_outputs.jsonl`：全部 96 条往返抽取（round-trip extraction）记录；
- `data/results/`：57 个结果 JSON 文件，支撑已提交的表格和附录；
- `data/human_adjudication/`：10 个审计 CSV 加一个 README，含标注员表格、分歧记录和裁决结果。

---

**[EN]** The ZIP also contains the core experiment implementations (`software/src/das_experiment_v3.py`, `das_experiment_v4_multistep.py`, and `das_continuous_hook.py`), control and analysis scripts, and a software README. All evaluated models are named public checkpoints. No institution-internal dataset or consortium access is required to inspect the records or recompute the submitted metrics. We will add a prominent artifact manifest mapping every table to its script and result file. We hope this resolves the apparent dataset-availability concern created by the empty form field.

**[中]** 这个 ZIP 里还有核心实验的实现代码（`software/src/das_experiment_v3.py`、`das_experiment_v4_multistep.py` 和 `das_continuous_hook.py`）、对照和分析脚本，以及一个 software README。所有被评测的模型都是有名字的公开 checkpoint。要检视这些记录、或者重算已提交的指标，不需要任何机构内部数据集，也不需要什么联盟（consortium）权限。我们会加一份醒目的 artifact manifest（成果清单），把每张表都映射到它对应的脚本和结果文件。希望这能解掉那个因为表单字段空着而产生的「数据拿不到」的表面顾虑。

---

### 2. Model scale and architecture / 模型规模与架构

---

**[EN]** The scale checks below were run in direct response to this concern and are separate from the original-submission archive described above. To test whether direction-specific raw-parser disruption is confined to 7–8B models, we applied the same rank-1 objective and held-out train/evaluation split to larger Qwen-family models. Here, SDR is the fraction of compliant baselines made raw-unparseable; field CP is baseline-relative field preservation.

**[中]** 下面这些规模检查，是专门冲着这条顾虑补跑的，跟上面说的原投稿压缩包是两回事。为了检验「特定方向造成的原样解析破坏」是不是只发生在 7–8B 模型上，我们把同样的 rank-1 目标和同样的留出训练/评测切分，用到了更大的 Qwen 家族模型上。这里，SDR（结构破坏率 · 原本能解析的 JSON 被打坏多少）是「原本合规的 baseline 里、被打到原样解析不了的比例」；field CP（字段内容保留率 · 干预后基线字段还保住多少）是「相对基线的字段保留」。

---

**[EN]**
| Model | Layer | n | SDR (raw parse) | No parseable fragment | Random SDR | Field CP |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-14B | L27 | 96 | **100.0%** | 96/96 | 0.0% | **415/423 (98.1%)** [1] |
| Qwen3-32B | L45 | 96 | **97.9%** | 94/96 | 0.0% | **413/421 (98.1%)** [2] |
| Qwen3-32B | L49 | 96 | **97.9%** | 93/96 | 0.0% | **414/421 (98.3%)** [2] |
| Qwen2.5-72B-Instruct | L59 | 96 | **90.6%** | 80/96 | 0.0% | **424/424 (100.0%)** [1] |
| Qwen2.5-72B-Instruct | L63 | 96 | **89.6%** | 80/96 | 0.0% | **423/424 (99.8%)** [1] |

**[中]**（下表数字与上表一格不差，仅表头译成中文；「无可解析片段」= No parseable fragment，即连能解析的 JSON 碎片都没剩）
| 模型 | 层 | n | SDR（原样解析口径） | 无可解析片段 | 随机 SDR | 字段 CP |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-14B | L27 | 96 | **100.0%** | 96/96 | 0.0% | **415/423 (98.1%)** [1] |
| Qwen3-32B | L45 | 96 | **97.9%** | 94/96 | 0.0% | **413/421 (98.1%)** [2] |
| Qwen3-32B | L49 | 96 | **97.9%** | 93/96 | 0.0% | **414/421 (98.3%)** [2] |
| Qwen2.5-72B-Instruct | L59 | 96 | **90.6%** | 80/96 | 0.0% | **424/424 (100.0%)** [1] |
| Qwen2.5-72B-Instruct | L63 | 96 | **89.6%** | 80/96 | 0.0% | **423/424 (99.8%)** [1] |

---

**[EN]** [1] For 14B, DeepSeek and GPT-5.4 agreed on all 423 field judgments, yielding 415/423 (98.1%) with no adjudication needed. For 72B, they agreed on 421/424 judgments at both L59 and L63. We manually adjudicated all six disagreements, yielding 424/424 (100.0%) and 423/424 (99.8%), respectively.

**[中]** [1] 对 14B，DeepSeek 和 GPT-5.4 在全部 423 个字段判定上完全一致，得 415/423（98.1%），不需要人工裁决。对 72B，两者在 L59 和 L63 上都是 421/424 一致。我们把全部 6 个分歧逐一人工裁决，分别得到 424/424（100.0%）和 423/424（99.8%）。

---

**[EN]** [2] For 32B, DeepSeek and GPT-5.4 agreed on 419/421 field judgments at L45 and 420/421 at L49. We manually adjudicated all three disagreements, yielding 413/421 (98.1%) and 414/421 (98.3%), respectively.

**[中]** [2] 对 32B，DeepSeek 和 GPT-5.4 的一致数是：L45 上 419/421，L49 上 420/421。我们把全部 3 个分歧都做了人工裁决，分别得到 413/421（98.1%）和 414/421（98.3%）。

---

**[EN]** The 14B result is not confined to one layer: among 23 tested layers, L24–L38 are all at or above 95.8% SDR, and nine layers reach 100%.

**[中]** 14B 的结果不局限于某一层：在 23 个受测层中，L24–L38 全部达到或超过 95.8% SDR，其中有九层达到 100%。

---

**[EN]** For Qwen3-32B, L45 and L49 each achieve 97.9% SDR, with adjudicated field CP of 98.1% and 98.3%, respectively; matched random-direction SDR is 0.0% at both layers.

**[中]** 对 Qwen3-32B，L45 和 L49 都达到 97.9% SDR，裁决后的字段 CP 分别为 98.1% 和 98.3%；两层匹配随机方向的 SDR 都是 0.0%。

---

**[EN]** Field CP for every reported 14B, 32B, and 72B row was independently checked by DeepSeek and GPT-5.4, with disagreements manually adjudicated.

**[中]** 报告出来的 14B、32B 和 72B 每一行字段 CP，都由 DeepSeek 和 GPT-5.4 独立复核过，分歧均经人工裁决。

---

**[EN]** The two 72B rows are separately trained layer-specific rank-1 DAS runs on the same evaluation split, not a layer sweep or independent-data replications. L59 was chosen in advance as the three-quarter-depth candidate; L63 was an additional exploratory late-layer check. After two-judge evaluation and adjudication, the runs preserve 100.0% and 99.8% of baseline fields while producing direction-specific parser disruption. At both reported 72B layers, 80/96 outputs retain no parseable JSON fragment; within these subsets, adjudicated field preservation is 329/329 at L59 and 329/330 at L63. The two runs establish the joint structural/content observation at the tested points, not its prevalence, peak strength, or depth profile across 72B layers.

**[中]** 那两行 72B 是在同一评测切分上、分别针对各自层单独训练的 rank-1 DAS 运行，不是层扫描（layer sweep），也不是两个独立数据集的复现。L59 是运行前选定的「四分之三深度」候选；L63 是额外补的一个探索性晚层检查。经过双评判评测加裁决后，这两次运行分别保住了 100.0% 和 99.8% 的基线字段，同时造成了特定方向的解析破坏。在报告的两个 72B 层上，均有 80/96 条输出不保留任何可解析 JSON 片段；在这些子集中，裁决后的字段保留分别为 L59 的 329/329 和 L63 的 329/330。这两次运行只在受测点上确立了「结构和内容的联合观察」，并没有确立它在 72B 全部层上的普遍性、峰值强度或深度剖面。

---

**[EN]** These additions show that direction-specific disruption with substantial baseline-field preservation is not confined to 7–8B models: it is also observed in Qwen models at 14B, 32B, and 72B. They do not establish monotonic improvement with scale, a universal depth law, or replication in another model family of comparable size. At the two tested Qwen2.5-72B layers, SDR is lower than at the reported 14B and 32B points, while adjudicated CP remains high. We therefore claim only that the joint observation occurs at those two 72B points, not that either metric improves with model size or generalizes across model families.

**[中]** 这些新增结果说明：「特定方向的破坏 + 大量保住基线字段」这个联合现象，不是 7–8B 模型专属的；我们在 14B、32B 和 72B 的 Qwen 模型上也观察到了它。这些数据不能说明效果会随规模单调变好，不能建立通用的深度律，也不能说明该现象已在规模相近的其他模型家族上复现。在 Qwen2.5-72B 实测的两层上，SDR 低于表中的 14B 和 32B 点，但经裁决的 CP 仍然很高。因此我们只主张这个联合现象出现在这两个 72B 测试点，不主张任何指标会随模型变大而改善，也不主张它已经跨模型家族普遍成立。

---

### 3. Task scope and realistic downstream settings / 任务范围与真实下游场景

---

**[EN]** The reviewer is correct that the main experiment uses one user-prompt template and synthetic entity descriptions. The controlled design nevertheless includes four training and four non-overlapping evaluation system-prompt paraphrases, a disjoint 36/24 entity split, six schema-complexity categories, and an appendix test on four held-out user-prompt templates. These controls test wording and schema complexity within the synthetic entity task; they do not establish task-level generalization.

**[中]** 审稿人说得对，主实验只用了一个用户提示模板加合成的实体描述。不过这个受控设计里，还包含四个训练用、四个互不重叠的评测用系统提示改写，一个 36/24 互不相交的实体切分，六个 schema 复杂度类别，以及一个在四个留出用户提示模板上做的附录测试。这些对照检验的是「合成实体任务内部」的措辞和 schema 复杂度，它们确立不了任务层面的泛化。

---

**[EN]** Neither the function-call-style wrapper nor the held-out user-template experiment is a realistic downstream evaluation. The former changes the output schema while retaining the same entity-content task; the latter changes wording rather than task. We will narrow the generalization claim and explicitly identify document extraction, multi-turn function calling, and naturally occurring production failures as untested settings.

**[中]** 那个函数调用风格（function-call-style）的封装，和留出用户模板实验，都算不上真实的下游评测。前者改的是输出 schema，但底下还是同一个实体内容任务；后者改的是措辞，不是任务。我们会把泛化主张收窄，并明确点出：文档抽取、多轮函数调用、以及自然发生的线上故障，都是没测过的场景。

---

### 4. Practical utility / 实用性

---

**[EN]** The current paper does not demonstrate an end-to-end production recovery system. Two submitted results provide bounded system-relevant evidence:

**[中]** 现在这篇论文并没有展示一个端到端的线上恢复系统。已提交的两个结果，提供了有限的、与系统相关的证据：

---

**[EN]**
- **Pre-generation risk candidate.** The probe uses no intervention and its final-prompt-token projection is available before decoding, reaching sign-invariant AUROC 0.911 in the controlled prompt set. However, it requires white-box activation access, has no calibrated operating threshold, and has not been evaluated on a representative production-failure distribution. We therefore present it as a diagnostic candidate, not a deployment-ready gate.
- **Prefix-forcing mitigation candidate.** Table 16 shows that forcing the first four tokens of each sample's counterfactual baseline output restores raw parseability in 93.8% of DAS-disrupted outputs while the intervention remains applied at α=1.0. This is consistent with a trajectory-commitment account, not an operational mitigation or a mechanistic identification. A deployment-oriented study must first test whether a fixed or schema-derived prefix, available without generating the counterfactual baseline, has a comparable effect on naturally occurring failures.

**[中]**
- **生成前的风险预警候选。** 这个 probe 不做任何干预，而且它「最后一个提示 token 的投影」在解码之前就能拿到，在受控提示集上达到符号无关 AUROC 0.911。但是它需要白盒（white-box）激活访问权限，没有标定过的工作阈值，也没在一个有代表性的线上故障分布上评过。所以我们把它当成一个诊断候选，而不是一个能直接上线的闸门（gate）。
- **前缀强制的缓解候选。** Table 16 显示：在干预仍以 α=1.0 施加的情况下，强塞进每个样本 counterfactual baseline 输出的头 4 个 token，能让 93.8% 被 DAS 打坏的输出恢复原样可解析。这跟「轨迹一旦定型就回不了头（trajectory-commitment）」的说法一致，但它既不是一个可操作的缓解手段，也不是机制上的指认。一个面向部署的研究，得先检验：一个固定的、或从 schema 推出来的前缀（不需要先生成 counterfactual baseline 就能拿到的那种），在自然发生的故障上是不是也有类似效果。

---

**[EN]** Neither result establishes end-to-end practical utility. We will present them as concrete diagnostic and mitigation candidates with explicit prerequisites, not as deployed fixes.

**[中]** 这两个结果都确立不了端到端的实用性。我们会把它们写成「带有明确前提条件的具体诊断候选和缓解候选」，而不是已经上线的修复。

---

### 5. Prediction experiment / 预测实验

---

**[EN]** The prediction result is a single-model pilot on 528 unintervened generations elicited by 22 deliberately clean, noisy, or conflicting system prompts. We will replace “natural failures” with this exact description. We have not completed the requested multi-model evaluation, a trained linear-probe baseline, or a production-failure dataset. We will therefore restrict the claim to predictive association in this controlled setting and identify those three extensions as important next validations.

**[中]** 这个预测结果是一个单模型的初步试验（pilot），基于由 22 条「故意做干净、做嘈杂、或做互相冲突」的系统提示引出的 528 条不干预生成。我们会把原文里的 “natural failures”（自然故障）换成上面这句精确的描述。审稿人要求的多模型评测、一个训练过的线性探针基线、以及一个线上故障数据集，我们都还没做完。所以我们会把主张限制在「这个受控场景里的预测相关性」，并把那三项扩展点名为接下来重要的验证。

---

### 6. Method novelty and abstract presentation / 方法新颖性与摘要呈现

---

**[EN]** We agree that DAS is an existing method; the contribution is not a new optimizer. The new empirical target is the causal separation between raw parser compliance and baseline-relative field preservation under a paired intervention that holds the entity, requested fields, and user prompt fixed. This distinction is operationally consequential: a parser failure with preserved fields motivates evaluating format repair or constrained decoding, whereas measured content loss motivates regeneration or retrieval. The matched random direction, same-format null, content-mismatch control, XML target, function-call-style wrapper, and unintervened prediction experiment test different boundaries of that distinction. We will state this empirical and diagnostic contribution directly rather than imply methodological novelty.

**[中]** 我们同意 DAS 是一个现成方法；我们的贡献不是一个新优化器。真正新的经验性靶子是：在一个把实体、所请求字段、用户提示都固定住的配对（paired）干预下，「原样解析合规」和「相对基线的字段保留」之间的因果分离。这个区分在实操上是有后果的：字段还在但解析器失败，就该去评估格式修复（format repair）或约束解码（constrained decoding）；而测到内容真丢了，就该去重生成（regeneration）或检索（retrieval）。配对的随机方向、同格式空对照（same-format null）、内容错配对照、XML 目标、函数调用风格封装、以及不干预的预测实验，各自检验的是这个区分的不同边界。我们会把这个「经验性 + 诊断性」的贡献直接讲出来，而不是暗示方法上的新颖性。

---

**[EN]** We also agree that the abstract is too dense with numbers. The revision will lead with the conceptual point that parser failure does not by itself imply field-content loss, retain only the headline intervention and content-preservation results, and move secondary XML and prediction numbers to the main text.

**[中]** 我们也同意摘要里数字堆得太密。改后的摘要会先亮出那个概念要点——「解析器失败本身并不意味着字段内容丢失」，只保留最主要的干预结果和内容保留结果，把次要的 XML 和预测数字挪到正文里去。

---

## RESPONSE TO REVIEWER 9rus / 回复审稿人 9rus

---

**[EN]** We thank the reviewer for identifying the exact presentation, scope, and documentation issues that made the paper harder to assess than it should have been. We address each point below: dataset availability and reproducibility, writing and formatting, DAS exposition, novelty and scope, qualitative-example selection, and train/evaluation construction.

**[中]** 感谢审稿人精确点出了那些让论文比它本该有的样子更难评估的呈现、范围和文档问题。下面逐点回应：数据可获取性与可复现性、写作与排版、DAS 讲解、新颖性与范围、定性示例的选取、以及训练/评测的构造。

---

### 1. Dataset availability and reproducibility / 数据可获取性与可复现性

---

**[EN]** **The complete dataset underlying the submitted paper was already included in the original ZIP attached to the submission's `Software` field; it is neither institution-only nor being supplied for the first time during discussion.** We bundled code and data in that archive but did not also register it under the separate `Datasets` field, so the reviewer-facing metadata displayed no dataset entry. That filing error is ours.

**[中]** **支撑本论文的完整数据集，原本就已经打包在投稿时挂到 `Software` 字段的那个 ZIP 里了；它既不是「只有本机构内部才拿得到」，也不是「答辩期间才第一次给出来」。** 我们把代码和数据一起打进了那个压缩包，但没有同时在单独的 `Datasets` 字段里也登记一份，所以审稿人看到的元数据里没有数据条目。这个填表失误是我们的。

---

**[EN]** After downloading the ZIP from the `Software` field, the `data/` directory contains:

- `data/instances/entities_all_60.jsonl`: all 60 synthetic entities, categories, field keys, and train/evaluation splits;
- `data/instances/eval_instances_96.jsonl`: all 96 held-out evaluation pairs with baseline, DAS, and random-control outputs plus parser labels;
- `data/instances/cp_field_judgments.jsonl`: all 2,120 field-level content-preservation judgments;
- `data/instances/roundtrip_outputs.jsonl`: all 96 round-trip extraction records;
- `data/results/`: 57 result JSON files supporting the submitted tables and appendices;
- `data/human_adjudication/`: 10 audit CSVs plus a README containing annotator sheets, disagreement records, and adjudicated outcomes.

**[中]** 从 `Software` 字段把 ZIP 下下来后，`data/` 目录里有：

- `data/instances/entities_all_60.jsonl`：全部 60 个合成实体、类别、字段键，以及训练/评测切分；
- `data/instances/eval_instances_96.jsonl`：全部 96 对留出评测对，带 baseline、DAS 和随机对照的输出，外加解析器标签；
- `data/instances/cp_field_judgments.jsonl`：全部 2,120 条逐字段的内容保留判定；
- `data/instances/roundtrip_outputs.jsonl`：全部 96 条往返抽取记录；
- `data/results/`：57 个结果 JSON 文件，支撑已提交的表格和附录；
- `data/human_adjudication/`：10 个审计 CSV 加一个 README，含标注员表格、分歧记录和裁决结果。

---

**[EN]** The same ZIP contains the core experiment implementations (`software/src/das_experiment_v3.py`, `das_experiment_v4_multistep.py`, and `das_continuous_hook.py`), control and analysis scripts, and a software README. All evaluated models are named public checkpoints. No institution-internal dataset or private consortium resource is required to inspect the records or recompute the submitted metrics. We will add a top-level artifact manifest mapping every reported table and appendix result to its script and result file. We hope this resolves the apparent data-availability and institution-access concerns created by the empty form field.

**[中]** 同一个 ZIP 里还有核心实验的实现代码（`software/src/das_experiment_v3.py`、`das_experiment_v4_multistep.py` 和 `das_continuous_hook.py`）、对照和分析脚本，以及一个 software README。所有被评测的模型都是有名字的公开 checkpoint。要检视这些记录、或者重算已提交的指标，不需要任何机构内部数据集，也不需要什么私有联盟资源。我们会加一份顶层的 artifact manifest，把每一张报告出来的表和附录结果，都映射到它对应的脚本和结果文件。希望这能解掉那个因为表单字段空着而产生的「数据拿不到、机构才有权限」的表面顾虑。

---

### 2. Writing and formatting / 写作与排版

---

**[EN]** We traced the non-bold headings to a font-shape substitution during PDF compilation: the LaTeX source requests bold section shapes, but the compiler log reports the bold Times shape as unavailable and substitutes regular glyphs. We will rebuild with the current ACL template and an engine-compatible Times family, then verify the generated PDF's actual font weights and embeddings.

**[中]** 我们把「标题不加粗」这个问题追到了 PDF 编译时的字形替换：LaTeX 源码请求的是加粗的小节字形，但编译日志报告说加粗的 Times 字形拿不到，于是拿常规字形顶替了。我们会用当前的 ACL 模板加一个与引擎兼容的 Times 字族重新编译，然后核验生成 PDF 里实际的字重和字体嵌入。

---

**[EN]** We will also revise the abstract, introduction, result interpretation, captions, and appendix cross-references; shorten overloaded paragraphs; define each metric at first use; and verify the final PDF against the current ACL formatting requirements. The revision will make claim boundaries visible where results are presented rather than relying on a later limitations paragraph.

**[中]** 我们还会修订摘要、引言、结果解读、图表说明和附录交叉引用；把过载的段落缩短；每个指标首次出现时给出定义；并对照当前 ACL 排版要求核验最终 PDF。改后的稿子会在「摆出结果的地方」就把主张边界写清楚，而不是靠后面某个 limitations 段落来兜。

---

### 3. DAS exposition / DAS 的讲解

---

**[EN]** The reviewer is right that DAS is too central to leave implicit. Our current presentation introduces notation before giving the reader a concrete account of what is trained, what is replaced, and what remains unchanged. We will make the explanation self-contained rather than require prior familiarity with DAS or reconstruction from citations.

**[中]** 审稿人说得对，DAS 太核心了，不能含糊带过。我们现在的写法是先抛符号，却没先给读者讲清楚「到底训练了什么、替换了什么、又有什么保持不变」。我们会把讲解写成自足的，不再要求读者事先熟悉 DAS，或者靠翻引用文献自己拼出来。

---

**[EN]** In plain language, each trial starts with two prompts asking for exactly the same facts. For example, both describe the Nile and request the fields `river` and `length`; the base system prompt asks for JSON, while the source system prompt asks for prose. The entity, requested fields, and user wording are identical, so the intended contrast is output format.

**[中]** 说人话：每一次试验都从两个提示开始，这两个提示问的是完全一样的事实。举例，两个都在描述尼罗河，都请求 `river` 和 `length` 两个字段；base（基线）系统提示要 JSON，source（源）系统提示要散文（prose）。实体、所请求字段、用户措辞全都一样，所以刻意留出来的唯一差别就是输出格式。

---

**[EN]** The rank-1 DAS procedure then has four steps:

1. **Choose what can be changed.** At one model layer, DAS learns a single unit direction $w$ in the residual stream, the per-token hidden state carried from that layer into later computation. “Rank 1” means that only the scalar component along this one direction can be exchanged; every component orthogonal to $w$ is left unchanged.
2. **Measure the two prompts along that direction.** The base and source activations are each projected onto $w$, producing one scalar for the JSON prompt and one for the prose prompt.
3. **Interchange only that scalar.** In the base activation, DAS replaces the JSON scalar with the prose scalar: $h'_{base}=h_{base}+((h_{src}-h_{base})\cdot w)w$. The rest of the base activation is untouched.
4. **Learn the direction.** For the first $T=8$ source-output positions, both the source and intervened-base distributions are evaluated under the same forced source prefix. This prevents different previously generated tokens from confounding the comparison. Training adjusts $w$ to minimize the forward KL divergence $D_{KL}(p_{src}\|p_{int})$, a probability-distribution mismatch penalty that is small when the intervened base predicts the source continuation.

**[中]** 然后 rank-1 DAS 的流程分四步：

1. **先定「什么能改」。** 在某一个模型层上，DAS 在残差流里学一根单位方向 $w$——残差流就是每个 token 从这一层带进后续计算的隐状态。「秩一」的意思是：只有沿着这一根方向的那个标量分量能被交换；所有跟 $w$ 正交的分量原封不动。
2. **把两个提示沿这根方向量一下。** 把 base 和 source 的激活分别投影到 $w$ 上，JSON 提示得一个标量，散文提示得一个标量。
3. **只把那一个标量互换。** 在 base 激活里，DAS 把 JSON 的标量换成散文的标量：$h'_{base}=h_{base}+((h_{src}-h_{base})\cdot w)w$。base 激活的其余部分不碰。
4. **学出这根方向。** 对前 $T=8$ 个 source 输出位置，把 source 分布和「被干预后的 base」分布都放在同一个强制的 source 前缀下评估。这么做是为了防止「之前生成的 token 不同」这件事污染对比。训练调整 $w$，去最小化前向 KL 散度（forward KL divergence · 分布不匹配惩罚，越小越像）$D_{KL}(p_{src}\|p_{int})$——当被干预的 base 能预测出 source 的续写时，这个惩罚就小。

---

**[EN]** At evaluation, the learned direction is frozen. The source activation from the last source-prompt position is held fixed, the base prompt is decoded greedily, and the scalar interchange is applied at each decoding step in the main condition. If the output stops being raw-parseable JSON while the requested Nile and 6650 values remain, the experiment shows that this learned one-dimensional intervention is sufficient to change parser compliance while measured content is retained. It does not show that $w$ is the model's native format representation.

**[中]** 到评测阶段，学出来的方向被冻住。source 提示最后一个位置的激活保持固定，base 提示用贪心（greedy）解码，主条件下在每个解码步都施加这个标量互换。如果输出不再是原样可解析的 JSON、但所请求的 Nile 和 6650 这两个值还在，那这个实验就说明：这个学出来的一维干预，足以改变解析器合规性、同时把测到的内容保住。它并不说明 $w$ 就是模型原生的格式表征。

---

**[EN]** The account above answers the reviewer's question directly. In the revision, one compact paragraph before the existing equations will state what is learned, what scalar is exchanged, how $w$ is trained, and what is frozen at evaluation. It will also define the random-direction and same-format controls. Thank you for identifying that the current paper did not explain this central procedure clearly enough.

**[中]** 上面的说明直接回答了审稿人的问题。修订时，我们会在现有公式前放一个紧凑段落，说清学的是什么、交换哪个标量、$w$ 怎么训练，以及评测时哪些东西固定不变；同时定义随机方向和同格式两个对照。感谢审稿人指出当前论文没有把这个核心流程讲清楚。

---

### 4. Novelty and scope / 新颖性与范围

---

**[EN]** The reviewer proposes two paths: deeper mechanistic characterization, or broader coverage of formats, languages, and styles. We take the first path in a bounded way. We have not produced a circuit-level account, but the submitted archive contains two causal tests that constrain how the intervention acts and define a controlled next experiment.

**[中]** 审稿人给了两条路：要么把机制刻画得更深，要么把格式、语言、风格覆盖得更广。我们选第一条，但走得有节制。我们没做出回路层面的解释，不过已提交的压缩包里有两个因果测试，它们约束了「这个干预到底怎么起作用」，也定义了一个受控的下一步实验。

---

**[EN]** The submitted result files already contain an intervention-schedule comparison that the paper did not discuss. At Qwen3-8B L23 and Mistral-7B L17 ($n=96$ each), applying the learned interchange only at the final prompt position and applying it continuously during decoding both produce 100% raw SDR. Prompt-only outputs retain a parseable JSON fragment in 42/96 Qwen and 88/96 Mistral cases, versus 0/96 and 2/96 under continuous intervention. Llama-3.1-8B shows the same ordering: prompt-only disrupts 88/94 compliant baselines (93.6%) versus 94/94 continuously, while outputs retaining raw or fragment-parseable JSON fall from 76/96 to 5/96. Thus one prompt-boundary interchange is sufficient to break strict raw compliance at the tested Qwen and Mistral layers, while less residual JSON structure survives under continuous intervention across all three models. Because schedule and application count change together, this comparison does not localize the effect in time or identify a native serialization mechanism. For Qwen3, the matched prompt-only random condition remains 96/96 raw-parseable.

**[中]** 已提交的结果文件里有一个论文未讨论的干预调度对比。在 Qwen3-8B L23 和 Mistral-7B L17 上（各 $n=96$），只在最后一个提示位置施加一次互换和在解码期间持续施加，原样 SDR 都是 100%。提示处单次施加时，Qwen 和 Mistral 分别有 42/96 和 88/96 的输出仍保留可解析 JSON 片段，连续干预时分别降到 0/96 和 2/96。Llama-3.1-8B 也呈相同顺序：单次施加打坏 88/94 个合规 baseline（93.6%），连续施加为 94/94；仍保留原样或片段可解析 JSON 的输出从 76/96 降到 5/96。因此，在受测的 Qwen 和 Mistral 层上，一次提示边界互换已经足以打破严格原样合规，而连续干预后三个模型残留的 JSON 结构更少。由于调度和施加次数同时变化，这个比较不能定位时间效应，也不能识别模型原生的序列化机制。Qwen3 的匹配 prompt-only 随机条件仍为 96/96 原样可解析。

---

**[EN]** Table 16 adds a second observation: despite continuous intervention, forcing the first four tokens from each sample's counterfactual baseline restores raw parseability in 93.8% of outputs. Together, the results suggest that early tokens may commit the generation trajectory, but they do not establish that mechanism because timing, application count, and token type differ between conditions, and the altered prompt state can propagate through later computation. A controlled next test will equalize application count and compare prompt-boundary, early-generation, and late-generation interventions with matched random-subspace schedules.

**[中]** Table 16 提供第二个观察：即使持续干预仍在施加，强制每个样本反事实 baseline 的前 4 个 token，也能让 93.8% 的输出恢复原样可解析。两组结果共同提示早期 token 可能决定生成轨迹，但还不能确立这个机制，因为各条件的时机、施加次数和 token 类型不同，而且被改动的提示状态还会影响后续计算。下一步受控实验将对齐施加次数，比较提示边界、生成早期和生成晚期的干预，并使用匹配的随机子空间调度。

---

**[EN]** We agree that DAS is an existing method and that the task domain is focused. Our contribution is empirical and diagnostic: a rank-1 intervention can remove raw-parser compliance while most baseline-relative field content remains, showing why structured-generation evaluation should not collapse these outcomes into one pass/fail number. When `json.loads` fails, the malformed output alone does not show whether field content was lost or merely serialized differently. That distinction motivates different remedies to test: format repair or constrained decoding when fields remain, versus regeneration or retrieval when content is lost. The submitted XML, function-call-style wrapper, and prediction experiments extend the tested conditions, but they do not constitute a broad survey of formats or a circuit-level explanation. The narrow paired design holds the entity, requested fields, and user prompt fixed while changing the system instruction from JSON to prose. Multiple paraphrases and the same-format null constrain ordinary paraphrase sensitivity, but instruction wording still covaries with requested format; we therefore limit the conclusion to this controlled prompt family.

**[中]** 我们同意 DAS 是现成方法，任务领域也偏窄。我们的贡献是经验性和诊断性的：一个 rank-1 干预能拿掉原样解析合规、同时大部分相对基线的字段内容还在——这说明了为什么结构化生成的评测不该把这些结果压成一个「过/不过」的数字。当 `json.loads` 失败时，光看这个坏掉的输出，看不出字段内容到底是丢了、还是只是换了个序列化方式。这个区分促使我们去检验不同的补救手段：字段还在就试格式修复或约束解码，内容丢了就试重生成或检索。已提交的 XML、函数调用风格封装和预测实验，扩展了受测的条件，但它们既不构成对格式的广泛普查，也不是回路层面的解释。这个窄的配对设计把实体、所请求字段、用户提示固定住，只把系统指令从 JSON 换成散文。多个改写加上同格式空对照，约束了普通的改写敏感性，但指令措辞仍然和所请求的格式共变（covary）；所以我们把结论限制在这个受控的提示家族里。

---

### 5. Qualitative-example selection and traceability / 定性示例的选取与可追溯性

---

**[EN]** The intended selection rule for Appendix S was one illustrative case for each of five distinct outcome categories, including both successful and unsuccessful cases, rather than a random or statistically representative sample. We should have stated that rule and preserved the source mapping. We thank the reviewer for asking how the examples were selected. The question prompted us to trace every displayed excerpt back to its machine-readable source record.

**[中]** Appendix S（附录 S）原本想用的选取规则是：为五个不同的结果类别各挑一个示例，成功和不成功的都包含在内，而不是随机抽样、也不是统计上有代表性的样本。我们本该把这条规则写清楚，并保留到源记录的映射。感谢审稿人追问示例是怎么选的。这个问题促使我们把每一段展示出来的摘录，都追回到它对应的机器可读源记录。

---

**[EN]** All five underlying experimental records were already present in the originally submitted ZIP. We assembled Appendix S by manually copying and shortening outputs from several result files, but did not perform a final row-by-row check against those files. That led to one misstated field count, one wrong model label, one paraphrased excerpt, and one output copied from the wrong condition. The original machine-readable records were intact; the transcription mistakes are ours.

**[中]** 那五条底层实验记录，原本就都在最初提交的 ZIP 里。我们做 Appendix S 时，是从几个结果文件里手动复制并缩短输出拼出来的，但没有对着那些文件做最后一遍逐行核对。结果导致了：一处字段计数说错、一处模型标签标错、一处摘录被意译、一处输出从错误的条件里复制过来。原始的机器可读记录是完好的；转录上的错是我们的。

---

**[EN]** We will make the following record-level corrections; none requires a new experiment or a newly constructed example:

- **Example A:** retain the current example verbatim; it matches `eval_instances_96.jsonl`, `sample_id=0`.
- **Example B:** replace “two fields were not preserved” with “four fields were not preserved” and identify them as `stages[0].config.input`, `stages[0].config.timeout`, `stages[1].config.output`, and `stages[1].config.timeout`, as recorded in `cp_field_judgments.jsonl`, `idx=92`, condition `das_1.00`.
- **Example C:** remove the condensed Mistral excerpt that was mislabeled as Qwen3 and replace it with the exact submitted Qwen3 Nile row, `<document><river>Nile</river><length>6650</length></document>` (with the original line breaks), from `v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_base-json_source-xml_evalonly_results.json`, evaluation 0, condition `B_das_continuous`. Its XML parse-success label is unchanged. The currently displayed `<record><field name=...>` text is a genuine raw-parseable Mistral-7B alpha=1.0 output from `mistral_T32_n96_alpha1.0.json`, row 0, but it was condensed, its quote style and spacing were normalized, and its model attribution was wrong.
- **Example D:** replace the normalized XML prefix and paraphrased trailing sentence with the exact submitted Mistral-7B alpha=1.5 row from `mistral_T32_n96_alpha1.5.json`, row 3. The corrected excerpt will retain its recorded trailing sentence beginning “This data object uses XML-like syntax...” verbatim. The run and raw-parse-failure outcome remain unchanged.
- **Example E:** replace the adjacent `S_source_no_intervention` prose with the exact `B_das_continuous` output from `toolcall_schema_qwen3-8b_L23_n96.json`, evaluation 1, beginning “The Nile is a famous river that is 6650 km long.” The corrected row is the intervened tool-call condition; it produces prose, fails the tool-call parser, and retains the requested values.

**[中]** 我们会做以下记录级的修正；没有一处需要新实验或新造的示例：

- **示例 A：** 原样保留当前示例；它与 `eval_instances_96.jsonl` 的 `sample_id=0` 相符。
- **示例 B：** 把「有两个字段没保住」改成「有四个字段没保住」，并指明它们是 `stages[0].config.input`、`stages[0].config.timeout`、`stages[1].config.output` 和 `stages[1].config.timeout`，依据 `cp_field_judgments.jsonl` 的 `idx=92`、条件 `das_1.00`。
- **示例 C：** 删掉那段被误标成 Qwen3 的、缩写过的 Mistral 摘录，换成已提交的那条确切的 Qwen3 Nile 行 `<document><river>Nile</river><length>6650</length></document>`（保留原有换行），来自 `v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_base-json_source-xml_evalonly_results.json`，evaluation 0，条件 `B_das_continuous`。它的 XML 解析成功标签不变。目前展示的那段 `<record><field name=...>` 文本，是一条真实的、原样可解析的 Mistral-7B alpha=1.0 输出，来自 `mistral_T32_n96_alpha1.0.json` 第 0 行，但它被缩写了、引号风格和间距被规整过、模型归属也标错了。
- **示例 D：** 把规整过的 XML 前缀和意译过的结尾句，换成已提交的那条确切的 Mistral-7B alpha=1.5 行，来自 `mistral_T32_n96_alpha1.5.json` 第 3 行。修正后的摘录会原样保留它记录在案的、以 “This data object uses XML-like syntax...” 开头的结尾句。该运行和原样解析失败的结果不变。
- **示例 E：** 把旁边那段 `S_source_no_intervention` 的散文，换成来自 `toolcall_schema_qwen3-8b_L23_n96.json` 的确切 `B_das_continuous` 输出，evaluation 1，以 “The Nile is a famous river that is 6650 km long.” 开头。修正后的这一行是被干预的工具调用条件；它产生散文、过不了工具调用解析器、并且保住了所请求的值。

---

**[EN]** No reported statistic is computed from Appendix S. We rechecked the aggregate JSON-to-prose, XML, tool-call, and content-preservation results directly from the submitted machine-readable files; all reported aggregate values are unchanged. In the revision, Appendix S will be generated programmatically from those submitted rows rather than copied by hand. Each example will preserve the recorded output verbatim and display its sample ID, model, condition key, and source file; the export will fail if the displayed text does not exactly match the referenced record. We appreciate the reviewer's question: it exposed a real weakness in our presentation workflow and led to a concrete, auditable correction.

**[中]** 没有任何报告出来的统计量是从 Appendix S 算出来的。我们直接从已提交的机器可读文件里，重新核对了 JSON 转散文、XML、工具调用和内容保留的聚合结果；所有报告出来的聚合值都没变。在改后的稿子里，Appendix S 会从那些已提交的记录行「程序化生成」，而不是手工复制。每个示例都会原样保留记录在案的输出，并显示它的 sample ID、模型、条件键和源文件；一旦显示的文本跟被引用的记录对不上，导出就会失败。我们很感激审稿人这个问题：它暴露了我们呈现流程里一个真实的弱点，并促成了一个具体、可审计的修正。

---

### 6. Training and evaluation sample construction / 训练与评测样本的构造

---

**[EN]** Training uses **144 paired trials**: 36 synthetic training entities multiplied by 4 training system-prompt paraphrases (S1–S4). Evaluation uses 24 different entities multiplied by 4 non-overlapping paraphrases (S5–S8), yielding **96 held-out pairs**. Neither entities nor system-prompt wording overlap across splits. The 60 entities span six predefined schema-complexity categories, and the complete entity list, fields, category labels, and split assignments are already provided in `data/instances/entities_all_60.jsonl`.

**[中]** 训练用了 **144 对配对试验**：36 个合成训练实体乘以 4 个训练系统提示改写（S1–S4）。评测用了 24 个不同的实体乘以 4 个互不重叠的改写（S5–S8），得到 **96 对留出对**。跨切分之间，实体和系统提示措辞都不重叠。这 60 个实体覆盖六个预定义的 schema 复杂度类别，而完整的实体清单、字段、类别标签和切分分配，已经在 `data/instances/entities_all_60.jsonl` 里给出。

---

**[EN]** Taken together, these revisions make the claim boundary, DAS procedure, sample split, qualitative examples, and full evidence chain directly auditable from the paper and the originally submitted archive. We appreciate the reviewer's concrete questions; they identified presentation and indexing gaps that we can fix without changing the underlying aggregate results.

**[中]** 把这些修订合在一起，主张边界、DAS 流程、样本切分、定性示例和完整的证据链，都能直接从论文和最初提交的压缩包里审计出来。我们很感激审稿人具体的问题；它们指出了呈现和索引上的缺口，而这些缺口我们都能修掉，不用改动底层的聚合结果。
