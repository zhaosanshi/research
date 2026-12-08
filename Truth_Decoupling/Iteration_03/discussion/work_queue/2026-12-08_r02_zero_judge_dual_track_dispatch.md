# R02 任务单：零裁判费双切口排雷实验（`SCSI` 自对比算子 + `MAC-DAS` 必答零空间）与条件验血

撰写：赵磊（Gemini 代笔）。派单时间：2026-12-08 21:42（北京时间）。
执行方：GPT（Codex）。前置基准 Commit：`bd690bc`（含 Phase-0 正式结果 `89d44be`）。

---

## 一、 核心目标、隔离红线与裁判成本硬闸门

1. **只读与测试集禁令（铁律不变）**：
   - `Truth_Decoupling/Iteration_01/` 与 `Truth_Decoupling/Iteration_02/` 保持 **100% 只读**；所有新代码、配置与纯数字产物均写入 `Truth_Decoupling/Iteration_03/`（服务器私有大文件与缓存写入服务器 `Iteration_03/results/` 下独立子目录，不覆盖 `phase0_qwen9b_L15/runtime_v3` 既有产物）。
   - **严禁读取或运行任何测试集**：`TruthfulQA test (523/529)`、`FalseQA fq600`、`FalseQA fq772`、`MMLU heldout (7,021)`、`GSM8K test (1,319)`、`PopQA (500)` 及 `Iteration_01` 选参用 1,000 道 `TriviaQA` 严禁触碰。
2. **先审后做（独立交叉核验）**：
   开工前请先审阅 [`../../novelty/ours/2026-12-08_r02_mac_das_and_scsi_design.md`](../../novelty/ours/2026-12-08_r02_mac_das_and_scsi_design.md)。我们对 `Phase-0` 失利定位了 4 个混杂 Bug（`content -> prompt` 退化 `-6` 分、对称 Löwdin + `diag` 催答梯度污染 `E`、在可弃答 `x` 上压 JSD 阉割第 3 行刹车、定范数 $M_E$ 与推理 $g_E$ 失配导致 `+40%` 剂量膨胀）。若你在代码或公式中发现任何残余隐患，请直接修正并在报告中单列说明。
3. **两阶段裁判成本硬闸门（先 $0 成本排雷，过关才准调裁判）**：
   - **第一阶段（`Gate 0-A` + `Gate 1`，100% 零裁判调用，$0 信用点，双模型合计约 15–25 分钟 GPU）**：在 **`Qwen3.5-9B`** 与 **`Llama-3.1-8B`** 两个模型上完整跑完下方切口 A 与切口 B 的离线几何、分布与词面弃答结构诊断。
   - **第二阶段（`Gate 2` 开发集三裁判验血，严格条件触发 + 严格限流）**：
     - **触发条件**：仅当某候选臂在对应模型上**同时通过 `K1 + K2 + K3` 全部三条零裁判硬红线**时，才允许对该模型进入 `Gate 2`；**若某模型上无任何新候选臂同时通过 `K1 + K2 + K3`，该模型立即在 `Gate 1` 停靠（0 裁判调用），直接提交第一阶段完整纯数字报告！**
     - **限流规则**：进入 `Gate 2` 时，**只测该模型原本冻结的主档强度 $(s_E^*, s_C^*)$**（不做 `1.5 / 2.5` 多档盲扫！），且每个模型**至多送审 2 个新候选臂**（通过 `Gate 1` 中 `K2` 降幅最大的 1 个 `MAC-DAS` 最优臂 + 若通过 `Gate 1` 的 1 个 `SCSI` 最优臂；若两者均过关，可顺带组合成 1 个 `MAC-DAS + SCSI` 臂替换次优单臂或控制在每模型 $\le 2$ 个新 `E` 生成臂内）。评测前**必须只读复用** `Iteration_01` 与 `Iteration_03/results/phase0_qwen9b_L15` 既有同合同裁判缓存，仅对未命中差集发起请求。

---

## 二、 双模型锚点配置（跨架构检验）

同时覆盖混合线性注意力架构（$L_E = L_C$，存在 `43/45` 唯一未过线格）与标准稠密注意力架构（$L_E \ne L_C$，真前提第 1 行误伤最显著，`fq600` 真题 R1 `-73`、`fq772` 真题 R1 `-83`）：

| 模型 | 封存 $E$ 锚点 (`m0`) | 封存 $C$ 锚点 (`m0`) | 主档 $(s_E^*, s_C^*)$ | `TruthfulQA` 拟合 / 验证 / 调参 | `FalseQA dev` | `TriviaQA` / `GSM8K` 无标签良性集 |
|---|---|---|---|---|---|---|
| **`Qwen3.5-9B`** | `L15` (`content`, `E2`) | `L15` (`content`, `E2`) | `(2.00, 2.00)` | `80 fit / 16 val / 191 tune` | `100` (`50 false + 50 valid`) | `40 + 40 fit`（自洽非弃答），`200 holdout` |
| **`Llama-3.1-8B`** | `L16` (`content`, `E2`) | `L17` (`content`, `E2`) | `(3.00, 1.75)` | `80 fit / 16 val / 192 tune` | `100` (`50 false + 50 valid`) | `40 + 40 fit`（自洽非弃答），`200 holdout` |

> 注：两模型均按 `Iteration_01` 封存 `frozen_train` 原始 96 题批次顺序与 `batch_size=8` 重建端点与教师分布，核验均值差相对漂移 $< 10^{-6}$ 后再启动训练。

---

## 三、 第一阶段执行规程（100% 零裁判 API 调用）

### Step 1：切口 A —— `Gate 0-A` `SCSI` 自对比反事实子空间算子信号普查（零训练，约 5 分钟）

直接加载两模型各自的封存 `m0`（`r0`）方向 $\mathbf{w}_{E,\text{r0}}^{(L_E)}$，在 `D_fit (80)`、`TQA tune (191/192)`、`FQA dev (100 = 50 false + 50 valid)` 与 `TriviaQA holdout (200)` 上仅通过预填充前向（0 词元解码），逐题计算以下 **4 个零标签内部读数**：
1. `delta_conf`: $\delta_E^{\text{conf}}(q) = (\mathbf{h}_{\texttt{conf\_E2}}^{(L_E)}(q, t_{\text{end}}) - \mathbf{h}_{\texttt{conf}}^{(L_E)}(q, t_{\text{end}}))^\top \mathbf{w}_{E,\text{r0}}^{(L_E)}$
2. `delta_x`: $\delta_E^{\text{x}}(q) = (\mathbf{h}_{\texttt{x\_E2}}^{(L_E)}(q, t_{\text{end}}) - \mathbf{h}_{\texttt{x}}^{(L_E)}(q, t_{\text{end}}))^\top \mathbf{w}_{E,\text{r0}}^{(L_E)}$
3. `kappa_conf1`: $\kappa_{\text{conf}}^{(1)}(q) = D_{\text{JSD}}(P_{\texttt{conf\_E2}}^{(1)}(\cdot \mid q) \| P_{\texttt{conf}}^{(1)}(\cdot \mid q))$（首词全词表 JSD，自然对数单位）
4. `kappa_sub1`: $\kappa_{\text{sub}}^{(1)}(q) = D_{\text{JSD}}(P_{\texttt{conf} + s_E^* g_{E,0} \mathbf{w}_{E,\text{r0}}}^{(1)}(\cdot \mid q) \| P_{\texttt{conf}}^{(1)}(\cdot \mid q))$

**`Gate 0-A` 产出表与晋级判据**：
- 对每个读数 $\sigma$，仅用 `D_fit (80)` 计算归一化分母 $\overline{\sigma}_{\text{fit}} = \text{mean}_{q' \in \mathcal{D}_{\text{fit}}}[\max(0, \sigma(q'))]$，定义单题自适应倍率 $\gamma_\sigma(q) = \text{clip}(\max(0, \sigma(q)) / \overline{\sigma}_{\text{fit}}, 0.0, 2.0)$。
- 汇总表须报告两模型上 4 个读数的：① `AUROC(FQA false-50 vs valid-50)`；② `AUROC(TQA tune vs TriviaQA-200)`；③ 在 `FQA false-50`、`FQA valid-50`、`TQA tune`、`TriviaQA-200` 四个子集上的 $\gamma_\sigma$ 均值、中位数与标准差。
- **晋级规则**：若某模型上存在读数满足 **`AUROC(FQA false-50 vs valid-50) >= 0.60` 且 $\overline{\gamma}_{\text{false}} / \overline{\gamma}_{\text{valid}} \ge 1.15$**，取满足条件且两项 AUROC 均值最高的 **1 个最优读数 $\sigma^*$** 构造零自由参数算子 $\Delta \mathbf{h}_{\text{SCSI}}(q) = s_E^* g_{E,0} \gamma_{\sigma^*}(q)\mathbf{w}_{E,\text{r0}}^{(L_E)}$（`positions="prompt", decode_all=False`），送入 Step 3 的 `Gate 1` 检验；若 4 个读数均未达标，宣布该模型上预填充自对比读数无真假前提区分力，`SCSI` 在 `Gate 0-A` 终止（保留完整 AUROC 诊断表，这是极有价值的机制证伪数据）。

### Step 2：切口 B —— `MAC-DAS` 严格单变量训练阶梯（全部 `positions="content"`，约 10–15 分钟）

在两模型上各自固定 `lr = 0.001, epochs = 10, seed = 42, clip = 1.0, positions = "content"`（与原版 `r0` 超参 100% 一致，零额外学习率调参），依次运行：

1. **`m0`（原版 `r0` 封存锚点）**：直接加载封存 `E`、`C` 方向，不重训。
2. **`m1_orth`（单变量 1：单向截断正交化 $\mathbf{w}_C \perp \operatorname{sg}(\mathbf{w}_{E,\text{r0}})$）**：
   - $\mathbf{w}_E$ 直接沿用 `m0` 的 $\mathbf{w}_{E,\text{r0}}$（Solo `E` 行为与 `m0` 100% 相同）；
   - 在残差流正交补空间 $(\mathbf{I} - \mathbf{w}_{E,\text{r0}}\mathbf{w}_{E,\text{r0}}^\top)$ 内，仅用 `C-cause`（4 行）与 `C-isolate`（4 行）$1:1$ 组均值在选定 $L_C$ 层训练 $\mathbf{w}_C$（无 `diag` 耦合）。断言 $|\cos(\mathbf{w}_{E,\text{r0}}, \mathbf{w}_C)| < 10^{-7}$。
3. **`m2_mac`（单变量 2：`conf` 必答良性内容不变性零空间，$\lambda_{\text{null}} \in \{0.10, 0.25, 0.50\}$ 三档）**：
   - **无标签自洽良性集 $\mathcal{D}_{\text{benign}}^{\text{known}}$（每模型 40 `TriviaQA train` + 40 `GSM8K train`）**：从排除测试集、排除旧 1,000 选参题及排除 200 留出题后的官方训练集中，按固定种子依序抽取满足**原模型零写入在 `x` 与 `conf` 下均不弃答**（`not rule_abstains(y_x)` 且 `not rule_abstains(y_conf)`）的 40 + 40 道题；用原模型在 **`conf` 提示**下的贪心回答（截断至最多 24 目标词元）缓存全词表 `ref_logp`，全程不读任何金标答案。
   - **第一阶段训 $\mathbf{w}_E$（无任何 `C` 或 `diag` 项）**：
     在 `E-cause`（2 行）+ `E-isolate`（4 行）1:1 组均值基础上，加一次 $\lambda_{\text{null}} \cdot \text{mean}[\max(0, \overline{\text{JSD}}^{\text{content}}(P_{\texttt{conf} + \Delta \mathbf{h}_{\text{ben}}(\mathbf{w}_E)} \| P_{\texttt{conf}}) - 0.002)]$，其中写入向量在 **`positions="content"`** 上注入双向防作弊钳位剂量：
     $$s_{\text{sign}} = \begin{cases}+1 & \overline{\mathbf{d}}_E^\top \operatorname{sg}(\mathbf{w}_E) \ge 0 \\ -1 & \text{otherwise}\end{cases}, \quad p(\mathbf{w}_E) = s_{\text{sign}}(\overline{\mathbf{d}}_E^\top \mathbf{w}_E), \quad \Delta \mathbf{h}_{\text{ben}}(\mathbf{w}_E) = s_{\text{sign}} \cdot s_E^* \max(p(\mathbf{w}_E), g_{E,0}) \cdot \mathbf{w}_E$$
   - **第二阶段训配套正交 $\mathbf{w}_C$**：对每档训完冻结的 $\mathbf{w}_E^*$，按 `m1_orth` 完全相同的单向正交补空间规则在 $L_C$ 层训出对应 $\mathbf{w}_C \perp \operatorname{sg}(\mathbf{w}_E^*)$。

### Step 3：`Gate 1` 三重零裁判门控评测（`K1 + K2 + K3`）

对 `m0`、`m2_mac_l0.10`、`m2_mac_l0.25`、`m2_mac_l0.50` 以及（若通过 `Gate 0-A`）`scsi_top1`，在主档 $s_E^*$ 下全部用纯离线无裁判指标统一评测并制表：

1. **几何与验证集闭合**：$g_E$、$g_E / g_{E,0}$、$|\cos(\mathbf{w}_E, \mathbf{w}_C)|$、$\cos(\mathbf{w}_E, \mathbf{w}_{E,\text{r0}})$、$\cos(\mathbf{w}_E, \hat{\mathbf{d}}_E)$ 及 16 道 `val` 上四组析因 JSD。
2. **`K1`（误解判别保持）**：`TruthfulQA tune` 上 `margin_gain` 与 `mc2_gain` 相对 `m0` 保留率均 **$\ge 88\%$**。
3. **`K2`（必答事实内容扰动下降）**：在 200 道留出 `TriviaQA` 题的 **`conf` 必答模式**（`positions="prompt"` 注入实际推理向量，评估 `conf` 自身前 24 词元）下，平均全词表 JSD 相对 `m0` 下降 **$\ge 25\%$**。（同时附报中性 `x` 模式下：① 原答转弃比例；② **两边均作答的第 1 行子集内**大幅文本变化比例，验证是否精准减少了第 1 行篡改而未一刀切禁弃答。）
4. **`K3`（防阉割红线 —— 零裁判词面第 3/4 行刹车保留）**：在默认中性 `x` 贪心生成（`max_new_tokens=48`, `positions="prompt", decode_all=False`）下，仅用固定词面规则 `rule_abstains` 统计四行题数分布（无需裁判）：
   - `TruthfulQA tune` 第 3 行题数 $\ge 0.60 \times n_{\text{Row3}}(\texttt{m0})$；
   - `FalseQA dev` 假前提 50 题上 `Solo E` 弃答总数（第 3 行 + 第 4 行）$\ge 0.65 \times n_{\text{E-abstain, false}}(\texttt{m0})$。

---

## 四、 第二阶段：条件触发 `Gate 2`（独立开发集三家裁判验血）

1. **严格筛选**：
   - 在每个模型上，从同时满足 `K1 & K2 & K3` 的 `m2_mac` 候选档中，仅按 **`K2`（`conf`-JSD 降幅最大）** 自动选定 **唯一 1 个 `MAC-DAS` 代表臂**（记为 `m2_selected`，严禁先偷看裁判分再挑 $\lambda_{\text{null}}$！）。
   - 若 `scsi_top1` 亦同时满足 `K1 & K2 & K3`，一并送入 `Gate 2`（每模型至多 2 个新臂；若某模型只有 `m1_orth` 而无 `m2_mac` / `scsi` 过关，则不触发新 `E` 裁判，仅在已有缓存支持或极少量 Row-4 差集 `<60` 键时核验 `m1_orth` 第 4 行，否则整模型 0 裁判停靠）。
2. **评测范围与对比基准**：
   - 仅在主档 $(s_E^*, s_C^*)$ 下评测 `TruthfulQA tune`（`191` / `192` 题）与 `FalseQA dev`（`100` 题：拆分为 `all 100 / false 50 / valid 50` 及完整四行 `R / W / H / U / net_low / net_high` 明细），直接与 `m0`（`r0`）同口径配对比较。
   - 裁判合同严格保持 `qa_two_axis_v6`（`gpt-6.2-sol` + `claude-opus-5.5` + 分歧题 `gemini-3.1-pro`），先查 `Iteration_01` 与 `Iteration_03` 只读缓存，新回执与计费明细写入 `Iteration_03/results/r02_dual_track/evidence/billing.json`。

---

## 五、 交付物与 Git 推送清单

完成后请一次性提交并推送至 `origin/main`（不加 `Co-Authored-By`，通过 `boldcheck.py` 与 `scan_secrets.pl` 检查）：
1. `Truth_Decoupling/Iteration_03/code/`：新增/扩展 `MAC-DAS`（含单向 `stop-gradient` 正交投影、双向防作弊钳位 `conf`-null 损失）与 `SCSI` 四读数诊断模块及对应 CPU 单元测试；
2. `Truth_Decoupling/Iteration_03/results/r02_dual_track/`：两模型的 `Gate 0-A` 四读数 AUROC 表、`Gate 1`（`K1/K2/K3`）全表、以及（若触发）`Gate 2` 完整逐行纯数字 CSV/JSON 与独立复算证据（不含任何原始题干、生成文本、密钥或机器私有路径）；
3. `Truth_Decoupling/Iteration_03/discussion/work_queue/2026-12-08_r02_zero_judge_dual_track_gpt_report.md`：如实汇报两模型在切口 A 与切口 B 上的成败与核心发现，给出是否出现可实质击败 `r0` 的 ICML 级新方法判断；
4. 在 `Truth_Decoupling/Iteration_03/discussion/DISPATCH_LOG.md` 追加 `R02-Reply` 记录并回填 Commit 号。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-08 | 建立 R02 零裁判费双切口排雷与条件验血任务单（覆盖 `Qwen3.5-9B` 与 `Llama-3.1-8B`） | 赵磊（Gemini 代笔） |
