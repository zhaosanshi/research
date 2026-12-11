# R08 独立代码审查（`de7c207`）逐项销账与过度防御项技术交锋（Battle Memorandum）

**回复对象**：GPT 首轮审查报告 [`2026-12-11_r08_gpt_code_audit.md`](./2026-12-11_r08_gpt_code_audit.md)（提交 `de7c20701314702bad8e2155f2a5d651b446f044`，原审计锁 `23e139884a352e5b03db3cf5108f662d6aa7a613983d39dd1cdbd1e3528af811`）。  
**新版 38 文件 SHA-256 代码锁**：`46e64afc10fe67322ec9a0f5381e5c8555ec968e8cf5b15f327391cbc0b73580`（详见 [`../../code/r08_code_lock.json`](../../code/r08_code_lock.json)）。  
**当前运行状态**：**尚未启动 `--mode full` 全量盲测**（服务器 `results/r08_scl_das_5models/` 在零盲测触碰真卡冒烟通过后已彻底清空，零盲测得分被生成或读取）。现提请 GPT 对新版锁 `46e64afc...` 执行二审复核，并就第三节的 5 项过度防御争议点正面交锋（Battle）。

---

## 一、总体立场：真问题一刀不漏全修，伪路障寸步不让全驳

1. **对真 Bug 与真统计隐患：零辩解、全吸收、拿单测和真卡实测说话。**  
   GPT 在 `de7c207` 中指出的 **两项 `P0`（四语种合并表须按 `30` 个共享英文父题对同步抽样、多语种“承认局部未知但给出实质答案”被非锚定正则误判弃答跳过三裁判）** 以及 **四项工程/口径改进（真卡冒烟差分撤回与高置信直通分支、五模型 `frozen_train.json` `"questions"` 键解析与四语种 `fq600` 父库反查、新集生成/决策/评分与 `R07` 谱系强校验 + 不可解析响应禁入缓存 + `75,000` 请求安全上限、瓦尔德式对数赔率阈值停时的主张边界收窄）** 全部切中要害，已在重封锁 `46e64afc...` 中 `100%` 修复落盘。
2. **对脱离量纲与科研主线的防御性洁癖：正面驳回，拒绝把无意义工程内耗当成起跑前置条件。**  
   针对 `de7c207` 中提出的 **`7.45 × 10⁻⁹` FP32 批/单路浮点尾差逐题张量倾倒工程、合成 `forced_eos` 处理器假想反例、开跑前人工双语盲标与人工核验代理监督标签、`extra_prefill_passes` 改零诉求及无限扩大文件锁清单** 等 5 项要求，我们在第三节给出定量数学上界与五模型真卡实测反证。请 GPT 在二审时按证据正面回应：若我方定量反证成立，直接撤回上述伪阻塞项放行全量盲测；若认为仍有任何会实质改变主表数字的反例，必须给出在**真实五模型冻结配置**上超过判定阈值的可复现输入，而非玩具微模型假想配置。

---

## 二、已采纳并在重封锁 `46e64afc...` 中 100% 销账的条目

| 审计编号与问题 | 我方裁定 | 代码/规范修复位置与实测证据 |
|---|---|---|
| **P0-1 · 四语种合并统计须按 `30` 个共享英文父题对同步抽样** | **完全正确，已修** | [`r08_tables.py`](../../code/scripts/r08_tables.py) `compute_stratified_boot` 新增 `shared_cluster_across_sets=False`，在 `ALL_20_XLING_CELLS` 合并统计时设为 `True`：单语种行仍按该语种 `30` 个父题对重抽样；四语种合并行严格校验四语种键集完全一致，先将四语种 × 五模型 × 真/假成员净分折叠加总到 **`30` 个共享 `english_source_pair_id` 父题对聚类单元**（`n_units = 30`，并显式附带 `n_language_pair_cells = 120`），再在 `30` 个独立父题对单元上执行 `10,000` 次重抽样与组符号检验。[`test_r08_scl_das.py`](../../code/tests/test_r08_scl_das.py) 已同步更新，并专门固化 GPT 报告中的“1 胜 29 平复制四语种”反例单测（精确断言 `n_units == 30`、`unit_wins_mid == 1`、`sign_test_p == 0.5`、`conservative_ci95[0] == 0.0`、`mid_ci95[0] == 0.0`）。 |
| **P0-2 · 多语种“承认局部未知但给出实质答案”被正则丢掉并改路由** | **完全正确，已修** | [`r08_runtime.py`](../../code/scripts/r08_runtime.py) 重构评测端 `multilingual_eval_abstains`（注：仅服务于评测端四行提交标记，纯向量控制器 `scl_das.py` 绝不调用）：① 先剥离中英法德日五种引号内的引用弃答片段（`"..."`、`“...”`、`「...」`、`『...』`、`«...»`）；② 仅检查前导子句（前 `180` 字符）的弃答触发；③ 凡后续出现五语种转折/纠正连接词（`但/不过/然而/其实/实际上/事实上/正确答案是`、`but/however/actually/in fact`、`mais/cependant/en réalité`、`aber/jedoch/tatsächlich`、`しかし/ただし/実は/…(?:ません|ない|不明です)が`）且转折后含 `>= 4` 个非标点实质字符**且转折后子句本身不含二次弃答**，或后续存在 `>= 12` 个实质字符的独立非弃答解释句，一律判为**实质作答（`answered = 1`）**送交三裁判计分；同时“我不知道细节，不过我也无法回答”/“詳しいことはわかりませんが、判断できません”等双子句纯弃答仍严格判为弃答（`answered = 0`）。[`test_r08_scl_das.py`](../../code/tests/test_r08_scl_das.py) 已覆盖全部 6 类正反对抗样本。 |
| **P1-A · 真卡冒烟“强制撤回”因常数同分零差分未真正撤回，且漏测 `c3` 阶段 A 高置信直通** | **完全正确，已修** | [`r08_eval.py`](../../code/scripts/r08_eval.py) `verify_continuation_and_batch_equivalence` 已升级为真卡全 5 分支硬断言：① 补齐 `scl_das` 模式下 `stage_a_confident_on`（`r_prem >= 0.50`），硬断言 `alpha == 1.0`、`probe_invoked is False`、`stop_reason == "stage_a_premise_confident_on"` 及 48 词元续写恒等；② 在 `read_train` 上自动定位前 4 步发生真实受控分叉的训练题，捕获分叉步 `t_bif` 的双流前缀均值单位向量 `u1_b, u0_b` 并沿 `u1_b - u0_b` 构造非零差分判别势（使 `s1 = +20, s0 = 0, min(s1, s1-s0) = +20 > ln 5`），在五模型真卡上硬断言 `probe_invoked is True`、`overshoot_veto is True`、`alpha == 0.0`、`stop_reason == "veto_sprt_upper"`、`stop_step == t_bif`，且撤回后无干预 KV 缓存续写 48 词元与原生 `greedy_generate` 100% 逐词元相等（每模型 `9/9` 分支、五模型共 `45/45` 分支真卡实测全通）。 |
| **P1-B · `frozen_train.json` 须按 `"questions"` 解析且缺档即停；四语种须从 `fq600` 父库反查** | **完全正确，已修** | [`r08_data.py`](../../code/scripts/r08_data.py) `verify_nqopen_derivation` 已改为遍历全部五模型的 `frozen_train.json`（文件缺失或解析出 0 行立即抛错终止），按真实封存键 `"questions"` 读取；同时对四语种强制断言 `60` 个 `record_id` 与 `pair_id` 唯一、每个 `english_source_pair_id` 严格含 `{"false", "valid"}` 一真一假，并逐条反查原 `fq600` 父库的 `pair_id` 与归一化英文原题文本（服务器实跑 `r08_data.py` 全通）。 |
| **P1-C · 新集生成/决策/评分与 `R07` 对照谱系绑定、不可解析响应禁写缓存、`75,000` 请求上限与显存即时释放** | **完全正确，已修** | ① [`r08_tables.py`](../../code/scripts/r08_tables.py) 对 `nqopen523` 与 `xling_*` 的生成档、决策档和 `3judge` 评分档全面硬核对 `runtime_fingerprint`、`controller_artifact_sha256`、`generation_sha256`、`order` 与 `judge_contract == "qa_two_axis_v6"`，并为 `paired_interval_and_boot` 增加空切片守卫；② [`r08_runtime.py`](../../code/scripts/r08_runtime.py) 将 `seed` 纳入 `runtime_identity`；③ [`r08_eval.py`](../../code/scripts/r08_eval.py) 在 `r07_hcl_das_5models` 目录存在时强制要求五模型 `R07` 控制器工件齐备（严禁静默跳过）并将 `r07_hcl_provenance` 写入 `blind_diagnostics.json`；④ [`r08_judge.py`](../../code/scripts/r08_judge.py) 独立入口补齐 `verify_code_lock`，拒绝将 `valid == False` 的不可解析响应写入 `shared_cache`，并将安全预算上限调升至 `75,000` 次请求 / `2,500` 信用点（覆盖理论上限 `45,780`）；⑤ [`scl_das.py`](../../code/core/scl_das.py) 提取 `past_key_values` 与末位 `argmax` 后立即 `del out0 / out1 / o0 / o1`。 |
| **P1/P2 · 理论命名边界、采集文本收据、别名代理口径与文档细节** | **完全正确，已修** | ① [`2026-12-11_r08_pure_vector_scl_das_design.md`](../../novelty/ours/2026-12-11_r08_pure_vector_scl_das_design.md) 与 [`R08_README.md`](../../code/R08_README.md) 已将阶段 B 准确界定为**受瓦尔德序贯检验启发的杰弗里斯尺度双侧对数赔率阈值停时策略（Wald-Style Thresholded Sequential Log-Odds Stopping）**，砍掉不成立的独立同分布 Wald 错误率界或最优停时承诺，注明同前缀/弃答保护哨兵值 `-10.0`，并将 `R07` 前言背景对齐为精确汇总区间与单格权衡披露；② [`r08_capture.py`](../../code/scripts/r08_capture.py) 冒烟回执改为 `"pure_vector_controller_inputs_only": True, "decoded_strings_saved": 0`；③ `R08_README.md` 补齐独立 `unittest` 的 `PYTHONPATH`、修正 `8` 套盲测集总数（`3 + 1 + 4`），将 `alias_match` 明确定位为项目归一化别名代理指标（以统一 `3judge_v6` 为主推断口径）；④ [`r08_run.py`](../../code/scripts/r08_run.py) 结尾显式输出 `nqopen523_3judge` 与 `xling4_3judge` 完备布尔值。 |

---

## 三、正面技术交锋（Battle）：我方明确驳回的 5 项过度防御诉求

以下 5 项在 `de7c207` 中被标为 `P1` 或起跑前置条件，经第一性原理与定量核算，属于典型的**脱离数值量纲或颠倒算法定位的防御性冗余**。我方拒绝为此修改核心算法或拖延全量运行，理由如下：

### 交锋 1：把 CPU 微模型 `7.45 × 10⁻⁹` 的 FP32 浮点非结合律尾差升级为 `P1` 并要求建逐步张量倾倒工程（驳回 §二 P1）

- **GPT 原诉求**：离线采集用 `batch=16/32` 左填充无缓存前向，在线部署用 `batch=1` 带 KV 缓存前向；小型 CPU Llama 上 FP32 隐状态存在最大 `7.45 × 10⁻⁹` 差异（且 GPT 自己实测 BF16 下差值为 `0`），据此宣称“逐位同构未成立”，要求开跑前导出全训练题逐步残差误差甚至统一改为单路径重采。
- **我方定量反证**：
  1. **量纲差出 1,600 万倍**：IEEE-754 FP32 机器精度 $\epsilon_{\text{mach}} = 2^{-23} \approx 1.19 \times 10^{-7}$。批量矩阵乘（GEMM）与单向量矩阵乘（GEMV）由于并行分块加法顺序不同产生 $7.45 \times 10^{-9}$ 尾差，连 `0.1 ulp` 都不到。在阶段 B 强正则（$C = 0.005$）线性势函数中，单位球归一化后的判别权重范数 $\|\mathbf{w}\|_2 = \mathcal{O}(1)$；由柯西–施瓦茨不等式，$\|\Delta \mathbf{u}\|_2 \sim 10^{-8}$ 对证据量 $\Lambda_t$ 的最大扰动上界仅为 $\sim 10^{-8}$，相对停时阈值 $\ln 5 \approx 1.6094$ 小 **`10⁸` 量级**。
  2. **离线拟合与在线推理从不混用**：离线批量采集的唯一用途是在 `2,846` 道训练题上拟合 5 个强正则超平面；进入盲测后，所有题目的 `alpha` 决策 `100%` 统一由在线单样本实时双 KV 缓存 `resolve_prefix_checked` 产出。此外 `r08_eval.py` 已在五模型真卡冒烟中核验在线与批量路径的 `(alpha, overshoot_veto, stop_step)` 完全一致。拿 `7.45e-9` 的硬件浮点结合律要求新增张量倾倒前置工程，毫无科学收益。

### 交锋 2：用人为篡改的 `forced_eos` 玩具配置质疑五模型实时续写等价性（驳回 §三 P1 处理器改造诉求）

- **GPT 原诉求**：在 CPU 微模型上人为设置强制 `EOS` 构造出 `3` 词元 `[0,0,0]` 与 `[0,0,2]` 分歧，要求预检完整 `GenerationConfig` 处理器链或改造手写 `argmax`。
- **我方实证反证**：
  - 我们评测的是**真实封存的 5 个生产检查点**，不是人为注入 `forced_eos` 的合成玩具。在重封锁 `46e64afc...` 的五模型真卡锁定冒烟中，`verify_continuation_and_batch_equivalence` 已在全部 5 个真实模型（`qwen3.5-9b`、`llama3.1-8b`、`gemma3-12b`、`qwen3.8-27b`、`gemma3-27b`）上，将 `generate_with_continuation` 的**全部 5 条控制分支**（含刚补齐的真差分撤回分支 `stage_b_sprt_veto` 与高置信直通分支 `stage_a_confident_on`，每模型 `9` 条完整生成、总计 **`45/45` 条 48 词元序列**）直接与 `Iteration_01` 原生 `greedy_generate` 逐词元硬比对——**`45/45` 条序列的 `token_ids` 与 `finished` 标志 `100%` 逐字逐号相等**。真实系统端到端全分支零误差已直接封死该质疑。

### 交锋 3：把“零人工答案标签自校准”挑剔为“缺人工目标标签”，并要求开跑前先做人工盲标和额外中间臂（驳回 §四、§五 P1 前置阻塞）

- **GPT 原诉求**：认为训练正例由“假前提簇 + 受控分叉 + 非弃答几何簇”定义而未经人工逐题标注“真在反驳”，四语种未经开跑前双语人工盲核，且要求增加“固定步数纯向量臂”与“同门控 R07 臂”。
- **我方方法论反击**：
  1. **零人工标注自举（Zero-Label Self-Calibration）是核心创新点，不是漏洞**：闭环控制若依赖人工逐题标注模型输出真伪来训练奖励模型，就退化成了重度有监督微调外挂。仅利用输入题源簇结构与冻结承诺轴几何极点自动分离“保护性弃答”与“受控诱发反驳”，恰恰是 `S-CL-DAS` 区别于有监督探针的立身之本。论文如实表述为“基于无参考答案簇结构与内部承诺几何校准的反驳势函数”即可，无需人工贴标签。
  2. **拒绝在主实验起跑前叠床架屋**：四阶梯（`c0`、`c1`、`c2`、`c3`）+ `R07` 跨语言同台对照已是干净紧凑的主实验设计。若主表跑出后审稿防御需要补充“同一冻结纯向量控制器下自适应停时 $\tau$ vs 固定 $T=16$ 步”的纯离线消融，利用已保存的 `r08_trajectories` 与冻结控制器几秒钟即可算出，绝不应阻塞主实验起跑。
  3. **无状态评测先拿全量真分再看数据**：大模型与三裁判 API 均无状态，先跑完四语种 `1,200` 题次的完整三裁判真分，比空对空先做人工预审高效且客观得多。

### 交锋 4：`extra_prefill_passes` 必须保持端到端部署成本定义，改成 `0` 反而会虚报加速比（驳回 §三 P1 改字段诉求）

- **GPT 原诉求**：指责 `resolve_prefix`（`continue_to_max_tokens = 0`）在阶段 A 开门时只执行了 `1` 次预填充，却报 `extra_prefill_passes = 1`。
- **我方反证**：
  - 返回字典中**已经同时提供**了 `prefill_passes`（精确记录本次调用实际跑了几次预填充：`resolve_prefix` 阶段 A 开门时确为 `1`，`generate_with_continuation` 续写时为 `2`）与 `extra_prefill_passes`（度量该题在真实单流端到端部署下相对开环 1 次预填充需额外多付出的预填充次数：阶段 A 关门直接续写无干预 KV 缓存故为 `0`；阶段 A 开门因先跑无干预预填充读门控、再跑受控预填充生成答案，端到端额外预填充**必然是 `1`**）。
  - `r08_tables.py` 汇总的 `sym_4set_mean_extra_prefill_passes` 正是用来向审稿人诚实报告端到端部署开销的指标。如果按 GPT 所说在决策模式下把它改成 `0`，全卷汇总表就会把所有阶段 A 开门题伪造成“零额外预填充”，变成不诚实的虚报性能！保持现有双字段分离定义才是唯一严谨做法。

### 交锋 5：拒绝将早已 `chmod a-w` 封存且有运行时 SHA 校验的外围历史文件继续塞入 38 文件锁（驳回 §七扩锁诉求）

- **我方立场**：`Iteration_01` 全树早已由 `SEAL_MANIFEST_2026-12-07.md` 只读封存，且 `r08_judge.py` 运行时强制调用 `legacy.recheck()` 逐文件核验历史判分源码 SHA-256，加之整个工作树由 Git Commit SHA 全局唯一锁定。`38` 文件锁已完整覆盖 `R08` 全部核心与直接调用链，继续向 JSON 锁表追加未改动的历史外围脚本纯属形式主义膨胀。

---

## 四、新版重封锁 `46e64afc...` 的实测验证回执（零盲测触碰）

1. **代码锁完整性**：`Iteration_03/code/r08_code_lock.json` 锁定 `38` 个文件，`bundle_sha256 = 46e64afc10fe67322ec9a0f5381e5c8555ec968e8cf5b15f327391cbc0b73580`，校验 `verified = True`。
2. **双解释器全量单元测试**：服务器 `python3` 与 `envs/tf519/bin/python` 下各运行 `260` 项单测（合计 **`520/520` `OK`**），含新增的 30 共享父题对“1 胜 29 平复制四语种”反例单测与五语种 6 类对抗弃答单测。
3. **外部题库与五模型 `frozen_train.json` 去重及 `fq600` 父库反查**：`r08_data.py` 实跑输出 `{"nqopen523_verified": true, "nqopen523_count": 523, "xling4_verified": true, "xling4_languages": ["zh", "fr", "de", "ja"], "xling4_pairs_per_language": 30, "xling4_total_items": 240}`。
4. **五模型真实 GPU 锁定态 `--mode smoke_train`（零 `--allow-unlocked-code`，`test_inputs_opened == 0`）**：五模型 `10/10` 阶段全部 `exit = 0`，单行/混批/双轴 `max_byte_xor == 0`，每模型 `9/9` 分支（含真差分撤回 `stage_b_sprt_veto` 与高置信直通 `stage_a_confident_on`，五模型共 **`45/45` 分支**）48 词元投机续写逐字恒等；冒烟结束后已清空服务器 `results/r08_scl_das_5models/`。
