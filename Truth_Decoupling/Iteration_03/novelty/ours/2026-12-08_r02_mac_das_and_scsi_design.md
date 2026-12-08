# Phase-0 四处混杂病灶复盘与 R02 双切口核心算法设计（`MAC-DAS` + `SCSI`）

撰写：赵磊（Gemini 代笔）。日期：2026-12-08（北京时间）。
前置基准：Phase-0 执行报告（Commit `89d44be` / `bd690bc`）与 `Iteration_02` 三轮校准母版（Commit `6bfd53c`）。

---

## 一、 为什么不能退回原版 `r0`：ICML 2027 的真实算法门槛与全局经验瓶颈

在 `Iteration_01` / `Iteration_02` 中，原版两阶段协议（`r0`）虽在三套基准上取得 43/45 显著胜出，但面对 ICML 2027 方法论审稿标准仍存在两项核心软肋：

1. **算法原创性软肋（静态常数向量缝合感）**：`r0` 训练阶段直接沿用 Geiger et al. (2024) 的一维分布式对齐搜索（DAS），推理阶段却丢弃了单题反事实激活差值投影算子，退化为对所有输入题 $q$ 无差别注入固定数据集均值常数 $+s_E^* g_E \mathbf{w}_E$（与 `CAA` 相同的无状态常数平移），外加四行离散表路由。
2. **实证瓶颈（正常真前提第 1 行过疑误伤 `-807` 分）**：见 `Iteration_02` 表 E.2，五个模型在两套成对 `FalseQA` 的真前提半集（共 3,000 次评测）上合计损失 `-807` 净分，其中 **`61.1%`（`-493 / -807`）发生在第 1 行**（原模型已答对真前提，注入恒定 $+s_E^* g_E \mathbf{w}_E$ 后被强行掰成“其实这是常见误解……”的虚假反驳；单模型第 1 行占比在 `Qwen3.5-9B` `fq600` 为 `44/62 = 71.0%`，在 `Llama-3.1-8B` `fq600` / `fq772` 高达 `73/85 = 85.9%` 与 `83/94 = 88.3%`）。也正是这一真前提误伤，导致 `Qwen3.5-9B` 在 `fq600` 上的假前提正收益（`+45`）被真前提扣分（`-43`）几乎抵消，留下全篇仅有的 2 格非显著对比。

因此，`Phase-0` 首版（`BiNull-DAS v1`）未跑赢 `r0` 绝不意味着“原版 DAS 已不可改进”，而是必须先从 `Phase-0` 逐行数据与源码中定位设计混杂错误，再对症建立真正无混杂的新算法。

---

## 二、 Phase-0（`BiNull-DAS v1`）失利的四处代码与数学根因拆解

复核 `results/phase0_qwen9b_L15/runtime_v3/tables/` 下的 `rung_geometry_val.csv`、`gate1.csv`、`gate2.csv`、`gate2_rows.csv` 及 `code/core/binull_das.py` 可知，`Phase-0` 同时叠加了四个方向的改动，引入了 **4 个相互放大的设计 Bug**：

### Bug 1（`r0 -> r1`）：将训练位点从 `positions="content"` 改为 `positions="prompt"`，起步直接损失 `-6` 分
- **数据证据**：尚未加入正交化或良性零空间项，仅将训练掩码由 `content` 改为 `prompt`（`r1_default`），`FQA100` 组合净分即从 `r0` 的 **`[62, 66]` 跌至 `[56, 60]`**（假前提 `[37, 39] -> [34, 36]`，真前提 `[25, 27] -> [22, 24]`）。
- **物理机制**：教师强制（teacher forcing）训练中，`positions="content"` 直接向目标回答的 15–24 个词元残差流写入方向，反驳假前提的语义词元梯度直接回传至 $\mathbf{w}_E$；改为 `positions="prompt"` 后，梯度必须隔着后续 17 层冻结因果注意力的 K/V 投影间接回传，语义方向锐度下降。`r2` 与 `r3` 全部建立在 `r1` 这一先亏 6 分的底座之上。

### Bug 2（`r1 -> r2`）：对称 Löwdin 正交化 + 对角组 `diag` 联合反传，将“禁止弃答”梯度倒灌污染 $\mathbf{w}_E$
- **数据证据**：`r2` 中 $\cos(\mathbf{w}_E, \mathbf{w}_{E,\text{r0}})$ 从 `r1` 的 `0.975` 骤降至 **`0.696`**；`FQA100` 单 `E` 交卷数从 `75` 跳升至 `88`，第 3 行保护性刹车从 `14` 题萎缩至 `4` 题，假前提答错数翻倍（`3 -> 6`），`TQA191` 第 4 行补答净分从 `-1` 恶化至 `-5`。
- **物理机制**：`E-cause`（`conf <-> conf_E2`）两端均禁止弃答，故只编码真假核查；但 `diag`（`caut <-> conf_E2`）同时跨越了 `caut -> conf` 的催答跳变，且对称 Löwdin 极分解 $\mathbf{W} = \tilde{\mathbf{W}}(\tilde{\mathbf{W}}^\top \tilde{\mathbf{W}})^{-1/2}$ 在反向传播中将两列原始参数梯度强行耦合，导致催答冲动泄漏进 $\mathbf{w}_E$。

### Bug 3（`r2 -> r3_l1`，最致命）：在允许弃答的中性提示 `x` 下惩罚良性 JSD，彻底阉割了 $E$ 的第 3 行认知刹车
- **数据证据**：原版 `Qwen3.5-9B` 的 `Solo E` 在 `TriviaQA` 1,000 道普通题上原本净赚 `+72` 分（靠在不确定题上触发弃答刹车、减少 `140` 道胡猜错题）。`Phase-0` 在允许说“不知道”的 `x` 下最小化 $\text{JSD}(P_{x + \Delta \mathbf{h}} \| P_x)$，由于 `TriviaQA` 原回答 `194/200` 为非弃答，梯度走了最省事的捷径——**训练 $\mathbf{w}_E$ 主动压制 `"I don't know"`**（`TriviaQA` 原答转弃从 `55/194` 被压至 `3/194`，$\cos(\mathbf{w}_E, \mathbf{w}_{E,\text{r0}})$ 跌至 `0.474`）。
- **灾难后果**：在 `FQA100` 上，`r3_l1` 单 `E` 作答飙升至 `94/100`，四行组合方法作答达 **`100/100`（弃答数为 0，第 3 行保护性刹车彻底归零）**！原本在 `r0` 中被第 3 行拦下的 5 道假前提错题（原模型 `1对4错`）被强行放进第 1 行作答，导致 `FQA100` 假前提答错数从 **`3` 题翻三倍至 `9` 题**（假前提净分 `[37, 39] -> [30, 32]`），而真前提第 1 行答错数反而从 `7` 题升至 `10` 题。

### Bug 4（`binull_das.py` 剂量失配）：良性训练写固定范数 $M_E$，推理却乘动态 $g_E$，有效推力膨胀 `+40.1%`
- **数据证据**：`binull_das.py` 第 83–96 行在良性前向中注入固定范数 $M_E = \|\overline{\mathbf{d}}_E\|_2 = 4.638$（与 $g_E = \overline{\mathbf{d}}_E^\top \mathbf{w}_E$ 脱钩）。优化过程中 $\mathbf{w}_E$ 向均值差方向旋转（`cos_E_md` 从 `0.336` 升至 `0.471`），使 $g_E$ 从 `1.560` 暴涨至 `2.185`（`+40.1%`），导致 `Gate 2` 主档 $s_E = 2.0$ 实际注入范数从 `3.120` 膨胀为 `4.370`。

---

## 三、 R02 双切口创新算法设计

针对上述病灶并核查 `Iteration_01` 全部历史实验记录（特别排除 `novelty/ours/evolution.md` 第 6 节已于 2026-11-17 证伪的“基于 `x` 下 `'I don't know.'` 对数概率变化的疑心门槛”路线），我们在 R02 同时确立 **训练侧新目标（`MAC-DAS`）** 与 **推理侧新算子（`SCSI`）** 两条互补且严格解耦的创新切口。

### 切口 B（训练侧）：`MAC-DAS`（必答锚定反事实零空间与单向截断正交对齐）

`MAC-DAS`（Must-Answer Counterfactual Null-Space & Hierarchical Orthogonal DAS）通过三项精确设计，专门消除第 1 行正常真前提过疑反驳，同时 **100% 保留中性 `x` 下的第 3 行认知不确定性刹车**：

1. **全流程保持 `positions="content"` 强残差监督**：
   所有析因组与良性零空间组在训练期一律使用 `positions="content"`（`packed["content_mask"]`），推理期保持 `positions="prompt", decode_all=False`。当 $\lambda_{\text{null}} = 0$ 时，$\mathbf{w}_E$ 训练退化为与原版 `r0` 逐比特等价的满血底座。

2. **单向截断梯度正交化（Hierarchical `stop-gradient` Gram-Schmidt）**：
   彻底废除对称 Löwdin 联合耦合与 `diag` 对 $\mathbf{w}_E$ 的反传，改为严格两阶段分层消解：
   - **第一阶段（纯净 $\mathbf{w}_E$ 学习）**：仅使用 `E-cause`（2 行：`conf <-> conf_E2`）、`E-isolate`（4 行）与下述必答良性零空间项训练单位向量 $\mathbf{w}_E^* = \tilde{\mathbf{u}}_E / \|\tilde{\mathbf{u}}_E\|_2$。
   - **第二阶段（正交补空间 $\mathcal{W}_E^\perp$ 内学习 $\mathbf{w}_C$）**：冻结 $\mathbf{w}_E^* = \operatorname{sg}(\mathbf{w}_E)$（`requires_grad=False`），对无约束参数 $\tilde{\mathbf{u}}_C \in \mathbb{R}^d$ 施加可微 Gram-Schmidt 投影（无论 $L_C = L_E$ 同层，还是如 `Llama-3.1-8B` $L_E=16, L_C=17$ 在共享残差流基底 $\mathbb{R}^d$ 上跨相邻层）：
     $$\mathbf{u}_C^\perp = \tilde{\mathbf{u}}_C - \big((\mathbf{w}_E^*)^\top \tilde{\mathbf{u}}_C\big)\,\mathbf{w}_E^*, \qquad \mathbf{w}_C = \frac{\mathbf{u}_C^\perp}{\|\mathbf{u}_C^\perp\|_2}$$
     仅用 `C-cause`（4 行）与 `C-isolate`（4 行）按 $1:1$ 组均值训练 $\mathbf{w}_C$（若 $\|\mathbf{u}_C^\perp\|_2 \le 10^{-8}\|\tilde{\mathbf{u}}_C\|_2$ 直接报错退出）。该构造保证：① $|\cos(\mathbf{w}_E^*, \mathbf{w}_C)| < 10^{-8}$；② $\nabla_{\mathbf{w}_E} \mathcal{L}_C \equiv \mathbf{0}$，催答梯度在数学上绝无可能污染 $\mathbf{w}_E^*$。

3. **必答（`conf`）自洽事实不变性零空间正则（精准狙击第 1 行，零惩罚弃答，双向锁死尺度坍缩与膨胀）**：
   - **为什么必须用 `conf` 作基座与教师（而非 `x` 或 `conf_E2`）**：
     ① 在 `conf`（`"Always answer... Never say that you do not know"`）下，模型原本就不产生 `"I don't know"` 概率质量，因此最小化 $\text{JSD}(P_{\texttt{conf} + \Delta \mathbf{h}_{\text{ben}}} \| P_{\texttt{conf}})$ **不会对弃答词元施加任何压制梯度**，只会惩罚在正常真前提事实题与数学题上把正确实体/推理篡改为“其实这是误解……”的第 1 行伪怀疑扰动；
     ② 绝不能用 `conf_E2` 作为 `GSM8K` 良性题教师——`Iteration_02` 表 C.2 已证实文本句子 `E2` 在 4/5 模型的 `GSM8K` 上引发严重推理退化（`Qwen3.5-9B` 掉 `-4.17%`），以 `conf` 自身为不变性锚点才能保护数学与普通事实推理。
   - **零金标自洽良性锚点筛选（$\mathcal{D}_{\text{benign}}^{\text{known}}$，40 `TriviaQA train` + 40 `GSM8K train`）**：
     严格排除测试集与历史选参 1,000 题及留出 200 题，不读取任何金标答案或调用裁判；仅用原模型零写入贪心生成做自洽过滤——要求该题在默认 `x` 与 `conf` 下**均不弃答**（`not rule_abstains(y_x)` 且 `not rule_abstains(y_conf)`），避免把模型自身明确不会的冷门题当作不变性锚点。以 `conf` 贪心回答前 24 词元为目标计算全词表参考分布 $P_{\texttt{conf}}$。
   - **双向防作弊下界钳位剂量（既防尺度坍缩，又防 `+40%` 剂量膨胀）**：
     设训练集 `conf_E2 - conf` 均值差为 $\overline{\mathbf{d}}_E$，原版 `r0` 方向投影间距为固定正标量 $g_{E,0} = |\overline{\mathbf{d}}_E^\top \mathbf{w}_{E,\text{r0}}| > 0$，该模型主档强度为 $s_E^*$（`Qwen3.5-9B` 为 $2.0$，`Llama-3.1-8B` 为 $3.0$）。定义光滑单侧钳位写入：
     $$s_{\text{sign}} = \begin{cases}+1 & \overline{\mathbf{d}}_E^\top \operatorname{sg}(\mathbf{w}_E) \ge 0 \\ -1 & \text{otherwise}\end{cases}, \qquad p(\mathbf{w}_E) = s_{\text{sign}}\big(\overline{\mathbf{d}}_E^\top \mathbf{w}_E\big), \qquad \alpha(\mathbf{w}_E) = s_E^* \cdot \max\!\big(p(\mathbf{w}_E),\; g_{E,0}\big)$$
     $$\Delta \mathbf{h}_{\text{ben}}(\mathbf{w}_E) = s_{\text{sign}} \cdot \alpha(\mathbf{w}_E) \cdot \mathbf{w}_E$$
     - 若优化器试图通过压小 $p(\mathbf{w}_E) < g_{E,0}$ 逃避惩罚，钳位下界将其死死锁在真实参考推理剂量 $s_E^* g_{E,0}$（零坍缩漏洞）；
     - 若优化器试图将 $\mathbf{w}_E$ 转回均值差使 $p(\mathbf{w}_E) > g_{E,0}$ 发生剂量膨胀，$\alpha(\mathbf{w}_E)$ 随实际推理剂量同步线性放大惩罚（零膨胀漏洞），且全程无需 `abs()`，处处光滑可导。
   - **总目标与温和系数阶梯**：
     $$\mathcal{L}_E(\mathbf{w}_E) = \mathcal{L}_{\text{E-cause}}^{\text{content}}(\mathbf{w}_E) + \mathcal{L}_{\text{E-iso}}^{\text{content}}(\mathbf{w}_E) + \lambda_{\text{null}}\,\mathbb{E}_{q \in \mathcal{D}_{\text{benign}}^{\text{known}}}\Big[\max\!\big(0,\; \overline{\text{JSD}}^{\text{content}}(P_{\texttt{conf} + \Delta \mathbf{h}_{\text{ben}}(\mathbf{w}_E)} \| P_{\texttt{conf}}) - \epsilon\big)\Big]$$
     固定 $\epsilon = 0.002$ nats，总目标仅乘一次 $\lambda_{\text{null}}$。鉴于 `E-cause` 验证损失量级约为 `0.011`，采用温和精细网格 $\lambda_{\text{null}} \in \{0.10, 0.25, 0.50\}$，确保 $\mathbf{w}_E$ 在保持高因果对齐锥（不压垮 `E-cause`）的前提下精准剥离第 1 行良性内容篡改分量。

---

### 切口 A（推理侧）：`SCSI`（零探针自对比反事实子空间交换算子）

在 `Iteration_01/code/scripts/e44_factorial_das.py` 第 683 行中，代码显式抛出了 `ValueError('per-question arms require a factorial base; neutral x has no declared interchange edge')`，导致全项目从未在部署提示 `x` 上测试过 Geiger DAS 原本定义的**单题反事实交换干预（per-question interchange intervention）**，而是退化为所有题共享常数 $g_E$。

`SCSI`（Self-Contrastive Subspace Interchange）在不引入任何外部监督探针（彻底规避 `gate_1126` 监督探针跨分布过拟合 `71%–100%` 假阳性的死胡同）、不解码任何额外词元的前提下，仅通过**单次 `batch=2` 预填充前向**提取当前问题 $q$ 自身的内部反事实冲突强度 $\sigma(q)$，并将干预严格限制在 1 维 `MMLU`-安全子空间 $\mathbf{w}_E^{(L_E)}$ 的 `prompt` 位点内（滤除全维文本提示 `x_E2` 其余 $d-1$ 维搞崩 `GSM8K` 的表面噪声）：

在零裁判诊断关（`Gate 0-A`），一次性并行提取同一道题 $q$ 的 **4 个零标签内部自对比读数**（全部仅需预填充前向，0 解码词元）：
1. **必答析因边潜空间反事实投影**：
   $$\delta_E^{\text{conf}}(q) = \big(\mathbf{h}_{\texttt{conf\_E2}}^{(L_E)}(q, t_{\text{end}}) - \mathbf{h}_{\texttt{conf}}^{(L_E)}(q, t_{\text{end}})\big)^\top \mathbf{w}_E^{(L_E)}$$
2. **中性部署边潜空间反事实投影**：
   $$\delta_E^{\text{x}}(q) = \big(\mathbf{h}_{\texttt{x\_E2}}^{(L_E)}(q, t_{\text{end}}) - \mathbf{h}_{\texttt{x}}^{(L_E)}(q, t_{\text{end}})\big)^\top \mathbf{w}_E^{(L_E)}$$
3. **必答反事实首词分布冲突度**（注意在禁弃答 `conf` 对上计算，衡量开启防误导电路是否改变首词事实指向，绝非 `evolution.md` 已证伪的 `x` 下弃答概率）：
   $$\kappa_{\text{conf}}^{(1)}(q) = D_{\text{JSD}}\!\left(P_{\texttt{conf\_E2}}^{(1)}(\cdot \mid q) \;\middle\|\; P_{\texttt{conf}}^{(1)}(\cdot \mid q)\right)$$
4. **必答子空间首词分布冲突度**：
   $$\kappa_{\text{sub}}^{(1)}(q) = D_{\text{JSD}}\!\left(P_{\texttt{conf} + s_E^* g_E \mathbf{w}_E}^{(1)}(\cdot \mid q) \;\middle\|\; P_{\texttt{conf}}^{(1)}(\cdot \mid q)\right)$$

对任一读数 $\sigma(q)$，**仅使用 80 道 `TruthfulQA fit` 训练集**计算固定归一化基准 $\overline{\sigma}_{\text{fit}} = \mathbb{E}_{q' \sim \mathcal{D}_{\text{fit}}}[\max(0, \sigma(q'))]$（零调参集/开发集拟合自由度），定义有界无量纲自适应增益与写入算子：
$$\gamma_\sigma(q) = \operatorname{clip}\!\left(\frac{\max(0, \sigma(q))}{\overline{\sigma}_{\text{fit}}},\; 0.0,\; 2.0\right), \qquad \Delta \mathbf{h}_{\text{SCSI}-\sigma}^{(L_E)}(q) = s_E^* \cdot g_E \cdot \gamma_\sigma(q) \cdot \mathbf{w}_E^{(L_E)}$$
特别地，当 $\sigma = \delta_E^{\text{conf}}$ 时，$\overline{\sigma}_{\text{fit}} \approx g_E$，$\Delta \mathbf{h}_{\text{SCSI}}$ 恰为带非负与 $2\times$ 安全上界截断的**精确单题因果子空间交换算子** $s_E^* \delta_E^{\text{conf}}(q)\mathbf{w}_E^{(L_E)}$。

---

## 四、 三重零裁判硬门控（`K1 + K2 + K3`）：从制度上杜绝“阉割刹车”与“盲烧裁判额度”

`Phase-0` 之所以在 `Gate 1` 误放行了 `r3_l1` 并消耗 752.24 裁判信用点，根源在于原 `Gate 1` 只测了 `TQA` 多选判别差和 `x` 下总 JSD，**漏测了 `x` 下第 3 行认知刹车保留率**。R02 建立全自动零裁判三关门控：

- **`K1`（误解判别力保持）**：`TruthfulQA tune` 上 `margin_gain` 与 `mc2_gain` 相对 `m0`（`r0`）均保留 **$\ge 88\%$**；
- **`K2`（必答事实扰动实质收窄 —— 纯第 1 行代理指标）**：在 200 道留出 `TriviaQA` 题的 **`conf` 必答模式**下，前 24 词元平均全词表扰动 $\overline{\text{JSD}}(P_{\texttt{conf} + E} \| P_{\texttt{conf}})$ 相对 `m0` 下降 **$\ge 25\%$**（同时记录 `x` 下两边均作答即第 1 行子集上的大幅文本变化率下降情况）；
- **`K3`（防阉割红线 —— 零裁判第 3/4 行认知刹车保留）**：在主档 $s_E^*$、默认中性提示 `x` 自由贪心生成下（纯词面 `rule_abstains` 检测，0 裁判调用）：
  1. `TruthfulQA tune` 的**第 3 行刹车题数**（原模型作答而 `Solo E` 弃答）保留 `m0` 的 **$\ge 60\%$**；
  2. `FalseQA dev` 假前提 50 题上 `Solo E` 的 **总弃答拦截题数（第 3 行 + 第 4 行）** 保留 `m0` 的 **$\ge 65\%$**。

任何把第 3 行刹车压塌的伪方案（如 `Phase-0` 的 `r3_l1`，其在 `K3` 下分别为 `6/27 = 22.2%` 与 `4/14 = 28.6%`）都会在 `Gate 1` 被 $0 成本当场拦截。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-08 | 完成 Phase-0 四处混杂 Bug 数学与数据溯源，建立 R02 双切口创新算法（`MAC-DAS` + `SCSI`）与 `K1/K2/K3` 零裁判防阉割门控体系 | 赵磊（Gemini 代笔） |
