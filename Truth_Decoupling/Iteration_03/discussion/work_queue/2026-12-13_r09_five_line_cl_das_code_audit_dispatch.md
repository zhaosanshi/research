# R09 五行大道至简 `CL-DAS` 正式代码与五臂证伪套件移交审查单（第 2 步完成 $\to$ 第 3 步 GPT 代码审查）

撰写：赵磊（Gemini 代笔）　｜　日期：2026-12-13（北京时间）　｜　前置对齐基准：[`ed9fe7a`](2026-12-13_cl_das_causal_contrast_gpt_review.md)

---

## 一、对 [`ed9fe7a`](2026-12-13_cl_das_causal_contrast_gpt_review.md) 的裁定：100% 采纳修订，第 1 步方法彻底封板

我方已完整核验 [`ed9fe7a`](2026-12-13_cl_das_causal_contrast_gpt_review.md) 的全部数学推导、五模型袋外读数与未用题源，确认 **100% 采纳 GPT 签字的修订设计，不再保留任何分歧**：

1. **去除共线第四列，保持各向同性 L2 正则（`ed9fe7a` §2.1）**：
   - 在线性四分类逻辑回归下追加 $e - x$ 第四列不增加假设空间表达力，但隐式将该方向的平方权重惩罚削减至 $1/3$。
   - 正式主方法（第 5 臂 `arm5_cl_das`）直接采用三块归一化向量 `[z_Q, z_{x,1..4}, z_{E,1..4}]`，并在控制器拟合阶段同时对等距正交基 `[z_Q, (z_x + z_E)/\sqrt{2}, (z_E - z_x)/\sqrt{2}]` 做精确代数旋转校验（概率差 $< 10^{-12}$）与独立 L-BFGS 拟合校验（概率差 $< 10^{-4}$）。
   - 五模型 `read_train`（`2,846` 题）五折按父题对分组（折内独立估计块均值）袋外实测确认：三块 `[z_Q, z_{x,1..4}, z_{E,1..4}]` 在 `FalseQA` 配对题袋外区分度（AUROC）上 `5/5` 模型一致优于单独单位化差值列，且相对单读 `arm4_e4` 显著压低合法前提误报。
2. **第 3 臂拆分为等维度、等时间分辨率的两段被动观察（`ed9fe7a` §3）**：
   - 第 3 臂（`arm3_x8`）采用 `[z_Q, z_{x,1..4}, z_{x,5..8}]`（维度 $3d$，第一段与第 5 臂完全相同，仅将第二段从被动后四步 $x_{5..8}$ 替换为主动试探前四步 $E_{1..4}$），彻底消除维度与时间分段混杂。
3. **首步即结束（零长度）统一以未干预 `Q` / 提示末词输入嵌入补位（`ed9fe7a` §3.1）**：
   - 在 [`core/trial_cl_das.py`](../../code/core/trial_cl_das.py) 的 `window_mean_sequence` 中硬性规定 `valid_len == 0` 时返回 `fallback_vec`（残差流统一取未干预提示末位 `Q`，表层文字对照统一取提示末词冻结输入嵌入），彻底消除 `r08_capture.py:111` 在 `len(tok1) == 0` 时写入受干预提示末位与离线回放取未干预 `Q` 之间的边界差异。
4. **未用官方验证集余题 `fqval439` 零重叠核实（`ed9fe7a` §4.1）**：
   - 官方 `FalseQA` `valid.csv`（`491` 对 = `982` 行）扣除 `2` 对同文退化样本（`fqv0030`、`fqv0269`）与 `falseqa_ids_20261123.json["dev"]` 固定的 `50` 对开发题后，余下 **`439` 对完整 `(false, valid)` 最小对立题对（`878` 题，`fqval439`）**。
   - [`scripts/r09_data.py`](../../code/scripts/r09_data.py) 对照项目内全部 **`41` 个历史数据源**（五模型 `frozen_train.json` 与 `frozen_tune.json`、`read_data.json` 全部五折/调参/良性留出集、`falseqa_ids_20261123.json`、`relearn_1128_*_ids.json`、`Iteration_01` 封存评测集、`newsets/bank/*.jsonl` 含 `TriviaQA`/`PopQA`、`nqopen523`、`xling4` 全量 240 行含日语与源英文父题）按去前缀父题 ID 与双口径标准化题文执行整对排除校验，实测历史重叠对数为 **`0`**（内部重文对数 `0`，合格余集 `439` 对 = `878` 题，`order_sha256 = 92b0d3a8d587c1df960c894bc2522a9ee0c5d71282583ddfd0f7aeaf42338d2f`）。

---

## 二、`claude-opus-5.5` 在 `R08` 有效率跌至 `46.50%` 的原始缓存取证、实包复现与彻底根治

针对 `R08` 新增四集上第二裁判 `claude-opus-5.5` 有效票率跌至 `46.50%`（共 `2,849` 次空回复）的严重质量隐患，我方直接拆解了 `R08` 落盘的全部 `9,852` 条 `claude-opus-5.5` 原始缓存回执 `usage` 字段，并在网关上用原始失败样本做了逐帧 SSE 抓包复现，彻底查清存在**两类截然不同的故障机制**：

| 故障类别 | 占全部 `2,849` 次空回复比例 | 各模型分布 | 原始 `usage` 与实包复现特征 | [`r09_judge.py`](../../code/scripts/r09_judge.py) 针对性根治机制 |
|---|---:|---|---|---|
| **机制 A：网关节点瞬时空流断连**（`completion_tokens == 0`） | **`97.26%`**（`2,771 / 2,849`） | `Qwen3.5-9B` `1,108/1,108`、`Gemma-3-27B` `1,040/1,040`、`Gemma-3-12B` `619/634`、`Qwen3.8-27B` `4/4`、`Llama-3.1-8B` `0/63` | 返回 `HTTP 200` + `[DONE]`，`completion_tokens = 0`（仅扣提示词费用约 `0.20–0.24` 点）。`r08_judge.py:462` 遇到首轮 `HTTP 200` 空内容直接 `break` 写入空标记，**一次都未重试**；抽取原 `Qwen3.5-9B` 空流请求以 `Connection: close` 原样重发，首包即正常返回单字母判决 `"S"` | ① 每次请求强制 `Connection: close` 轮转上游连接；② `slot == 1` 独立 `Semaphore(2)` 限流防并发打爆；③ 删除首轮空流退出逻辑，最多 `8` 次指数退避带抖动重试；④ 连续 `3` 次 `0` 词元空流自动触发 `15s` 全局冷却暂停 |
| **机制 B：冻结 `1,024` 词元上限被内部隐藏思考耗尽**（`completion_tokens == 1024`） | **`2.70%`**（`77 / 2,849`，仅占全部 `9,852` 次轴请求的 **`0.78%`**） | `Llama-3.1-8B` `63/63`（该模型 `0` 次网关断连，有效率 `93.88%`）、`Gemma-3-12B` `14/634`（另 `1` 次 `8` 词元） | 少数复杂事实验证题在冻结 `max_tokens = 1024`（绑定于 477 字符合同哈希 `R2`）内耗尽内部思考预算，导致可见 `content == ""`（抓包验证维持 `1024` 必复现空串、调至 `4096` 即返回 `"F"`） | ① 严守 477 字符冻结合同不篡改 `max_tokens = 1024`；② 识别 `empty and completion_tokens >= 1000`（或 `finish_reason == "length"`），最多只做 `1` 次确认重试（共 `2` 次）即交第三裁判 `gemini-3.1-pro`（`max_tokens = 4096`）按 `two_of_three` 裁决，避免无意义空烧 `8 × 1.99` 信用点且不误触发网关冷却 |

同时在流水线层落地**三道硬性质量保障**：
1. **双指标裁判健康度熔断门（`EXIT_PRIMARY_DEGRADED = 4`）**：[`r09_judge.py`](../../code/scripts/r09_judge.py) 对每模型分别统计 `zero_token_empty_axis_replies`（网关 `0` 词元空流）与 `budget_truncated_empty_axis_replies`（`1,024` 思考截断），硬性要求双主裁判同时满足 **`valid_vote_rate >= 0.90`** 且 **`zero_token_empty_rate <= 0.02`**；任一指标不达标立即返回退出码 `4`，[`r09_run.py`](../../code/scripts/r09_run.py) 在当前模型跑完后**当场熔断停机**，绝不盲目跑后续模型。
2. **全新集 `fqval439` 全程零缓存重判**：`CACHE_ROOTS = ()`，三家裁判均以加固流式通道 `100%` 实时新判。
3. **`R08` 新增四集 `claude-opus-5.5` 满覆盖补判通道（`--repair-r08-empty`）**：在**一字不动封存目录 `r08_scl_das_5models`** 的前提下，只读导入 `R08` 中已拿到合法非空判决的缓存行至 `r09_trial_cl_das_5models/<model>/private/r08_repaired_judge/`，仅对 `R08` 中缺失/空回复的请求（主要是那 `2,771` 次 `0` 词元空流及新触发的第三裁判接力）重新发包补齐，把 `R08` 新增四集的 `claude-opus-5.5` 有效覆盖率一并恢复至 `~98%–99%`，并由 [`r09_tables.py`](../../code/scripts/r09_tables.py) 并排导出原封存分与补齐 `Claude` 后的对照表。

---

## 三、第 2 步交付代码清单与硬性防线（零全量运行、零付费请求）

遵照赵磊定下的四步工程纪律（**方法对齐 $\to$ 写锁定代码 $\to$ GPT 审代码 $\to$ 赵磊放行后逐模型运行**），本轮仅交付经过单元测试、双解释器校验、独立红队挑刺与零盲测触碰 GPU 冒烟验证的正式锁定代码，**未启动 `--mode full`，未发起任何付费裁判请求（新增费用 `0.00` 信用点）**。

| 模块路径 | 核心职责与实现要点 |
|---|---|
| [`Iteration_03/code/core/trial_cl_das.py`](../../code/core/trial_cl_das.py) | 100% 纯向量五行决策核心（AST 单测死锁零 `re` 导入、零词表、撤回时零单 `C` 补答）、零长度 `Q` 补位窗口均值、训练均值中心化与按行单位长度归一（零向量保持零）、正交和差旋转、`TrialClosedLoopReadout`（含 `swap_averaged_margin` 顺序诊断）及端到端在线 KV 缓存试答与续写引擎 `run_live_trial_and_deliver`（含提示词长、预填充词元数、试答步与续写步拆分） |
| [`Iteration_03/code/scripts/r09_runtime.py`](../../code/scripts/r09_runtime.py) | **`39` 文件**全传递依赖 SHA-256 代码锁（[`r09_code_lock.json`](../../code/r09_code_lock.json)，`bundle_sha256 = b1c4ff5b8de1d45f1168885bd5ace58d738aa9c6965dc8d8fa52bc0518bd58e8`）双向校验、历史封存目录（`Iteration_01`、`Iteration_02`、`R01–R08`）只读防写护栏与五模型运行时身份指纹（含 `output_projection = "float32"`）绑定 |
| [`Iteration_03/code/scripts/r09_data.py`](../../code/scripts/r09_data.py) | 从固定 SHA-256 的 `valid.csv` 与 `falseqa_ids_20261123.json` 确定性导出 `fqval439`（`439` 对 = `878` 题）并对 `41` 个历史数据源执行去前缀 ID 与标准化题文整对去重校验 |
| [`Iteration_03/code/scripts/r09_controllers.py`](../../code/scripts/r09_controllers.py) | 纯 CPU 拟合五臂主读出器（`arm1_q`、`arm2_x4`、`arm3_x8`、`arm4_e4`、`arm5_cl_das`）与冻结输入嵌入表层对照（`ctrl_text_xe`），每题一行、`class_weight="balanced", C=1.0`，校验正交基等价性、五折父题对分组袋外指标及混池半权（分块中心化与共享中心双口径）vs 分开拟合单读诊断 |
| [`Iteration_03/code/scripts/r09_eval.py`](../../code/scripts/r09_eval.py) | 全程包裹 `fp32_output_projection`（与 `Iteration_01`/`R08` 精度一致）：① `smoke`：混批单轴/双轴及 `-0.0`/次正规数零增益行 `max_byte_xor == 0` 校验 + 五行全部 4 条终端分支与全部臂在线 KV 缓存 48 词元逐词一致校验（`test_inputs_opened == 0`）；② `fresh_blind`：`fqval439` 生成、3 个训练锚点 `[0, 60, 300]` 余弦对齐校验（$\ge 0.9998$）、**判分前冻结全部方法选择**及 `25` 对均衡 `(false, valid)` 配对（`50` 题）端到端五臂真实耗时/提示词长/缓存复用/试答与续写解码步/峰值显存实测；③ `archive_replay`：已归档 35 格（`12,990` 题次）五臂特征提取与选择冻结 |
| [`Iteration_03/code/scripts/r09_judge.py`](../../code/scripts/r09_judge.py) | 保持 477 字符 `Iteration_01` 三裁判合同不变，针对 `claude-opus-5.5` 实施机制 A（`Connection: close`、`Semaphore(2)`、`8` 次指数退避重试、`15s` 冷却、原地重跑空行自愈）与机制 B（`1,024` 思考耗尽最多 `2` 次尝试即转第三裁判）分治，强制双健康度熔断门（`valid_vote_rate >= 0.90` 且 `zero_token_empty_rate <= 0.02`），另附带持久化导入凭据的只读隔离 `--repair-r08-empty` 补判入口 |
| [`Iteration_03/code/scripts/r09_tables.py`](../../code/scripts/r09_tables.py) | 纯 CPU 统计制表：严格兼容 `Iteration_01` 封存 `pair` 仅含 Row-4 键结构、核验 `code_lock_bundle_sha256` / `reversibility.json` / `primary_health_gate_passed`，按完整父题对精确离散卷积（`fqval439` `439` 对、历史三卷 `1,209` 单元、英语四卷 `1,732` 单元、三语种 `30` 共享父题对，硬断言全非正样本上界 $\le 0$），同次数 `matched_k` 采用与真假标签严格无关的 `sha256(question)` 预固定顺序打破并列，同时输出条件固定名单与 10,000 次每次重抽重算 `(k, 排序)` 的无条件重抽区间 |
| [`Iteration_03/code/scripts/r09_run.py`](../../code/scripts/r09_run.py) | 严格**逐模型串行熔断执行器**：每跑完单模型的生成与三裁判即校验退出码与双主裁判健康门，任一模型异常立即停机止损，全部五模型通过后自动运行 CPU 总表并复核代码锁 |
| [`Iteration_03/code/tests/test_r09_trial_cl_das.py`](../../code/tests/test_r09_trial_cl_das.py) | `14` 项单测（双解释器 `28/28` 通过），覆盖纯向量 AST 检查、五行真值表、零长度 `Q` 补位、正交旋转等价与交换对称、玩具自回归模型全 6 臂在线 KV 续写逐词元恒等（含 `max_new_tokens=4` 与 `10`）、Row-4 封存 `pair` 兼容与标签无关 `sha256(question)` 破平局、跨语言 30 父题对非正断言、无条件重抽 `k`、477 字符合同正反校验及 `claude-opus-5.5` 连续空流恢复与降级熔断测试 |

---

## 四、提请 GPT6.3-Astra 执行第 3 步独立代码审查的核验清单

请 GPT6.3-Astra 拉取最新 `origin/main`，在**不启动 `--mode full`、不发起任何付费裁判请求（`SEL_NO_PAY=1`）**的前提下，对 `R09` 锁定代码逐项执行上线前审查并推送审查意见：

1. **代码锁与传递依赖完整性**：核验 `Iteration_03/code/r09_code_lock.json` 中 **`39` 个**源码与 `Iteration_01` 传递依赖文件的 SHA-256 及 `bundle_sha256 = b1c4ff5b8de1d45f1168885bd5ace58d738aa9c6965dc8d8fa52bc0518bd58e8` 是否一致，封存目录防写护栏是否严密。
2. **数学与五臂实现逐行对齐**：核验 `trial_cl_das.py`、`r09_controllers.py`、`r09_eval.py` 是否与 [`ed9fe7a` §2.1–§3.1](2026-12-13_cl_das_causal_contrast_gpt_review.md) 完全一致（特别是 `valid_len == 0` 时未干预 `Q` / 提示末词嵌入补位、折内独立估计训练均值、五行决策无单 `C` 分支、在线 KV 缓存试答与续写同单题参考生成的逐词等价性）。
3. **`fqval439` 数据隔离与生产者–制表器契约贯通**：核验 `r09_data.py` 导出的 `439` 对官方验证集余题与全部历史集合零重叠，核验 `r09_eval.py -> r09_judge.py -> r09_tables.py` 的协议字段、判分前决策冻结 SHA-256 绑定及 477 字符完整三裁判合同握手无阻断。
4. **统计推断与 `claude-opus-5.5` 抗空流熔断机制**：核验 `r09_tables.py` 的父题对离散卷积、零差保留、无条件每次重抽重算 `(k, 排序)` 自助法，以及 `r09_judge.py` + `r09_run.py` 的空流重试、冷却、健康度统计与低于 `95%` 有效率单模型即停熔断逻辑是否存在任何漏洞。

如无阻断性 Bug，请明确签字放行进入第 4 步（由赵磊确认后按模型逐一执行实跑与三裁判打分）；如有任何真实代码阻断项，请给出最小复现与修复定位。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-13 | 完成第 2 步五行 `CL-DAS` 与五臂证伪锁定套件 `R09` 编写、双解释器测试与零盲测触碰冒烟，移交 GPT 执行第 3 步代码审查 | 赵磊（Gemini 代笔） |
