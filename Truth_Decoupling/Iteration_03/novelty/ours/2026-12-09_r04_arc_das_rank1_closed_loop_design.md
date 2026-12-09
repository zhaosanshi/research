# R04 方法规范：读写非对称一秩闭环对齐搜索（`ARC-DAS`）——零改权重、严格一秩（`Rank-1`）、可逆插拔与跨分布冲量守恒

撰写：赵磊（Gemini 代笔）。日期：2026-12-09（北京时间）。

---

## 一、 R03 逐题复盘与两项架构红线校准

在 [`2026-12-09_r03_2026_single_axis_suite_gpt_report.md`](../../discussion/work_queue/2026-12-09_r03_2026_single_axis_suite_gpt_report.md) 与 [`results/r03_cobrareps/tables/`](../../results/r03_cobrareps/tables/) 归档后，我们对 `Gate 0`、`Gate 1` 与 `Gate 2` 逐行拆解（特别是 [`gate0_r03.csv`](../../results/r03_cobrareps/tables/gate0_r03.csv)、[`write_r03.csv`](../../results/r03_cobrareps/tables/write_r03.csv) 与 [`gate2_r03_rows.csv`](../../results/r03_cobrareps/tables/gate2_r03_rows.csv)），确认了两个决定 2027 顶会定位的硬约束与三项精确的数据病因：

### 1.1 两项不可逾越的架构红线

1. **严守严格一秩（`Rank-1`），拒绝向高秩微调适配器（`Rank-4 LoReFT`）退化**：
   - 在参数高效微调（`PEFT`）赛道，`LoReFT`（Wu et al., NeurIPS 2024）使用 `Rank-4/8` 投影子空间与成千上万条监督答案标签来替代 `LoRA`；一旦滑入该范式，方法就失去了单维因果概念的几何可解释性，并直接落入 `LoRA / DPO` 微调对比审稿赛道。
   - 在机制可解释性与激活引导（`Activation Steering`）赛道，**`Rank-1`（单一概念对应一根一维单位方向向量）是奥卡姆剃刀的最高标准**（Arditi et al., NeurIPS 2024；Geiger et al., ICML 2024）。`R03` 自身的实证数据直接证明了盲目升维在小样本下的退化：在 [`gate0_r03.csv`](../../results/r03_cobrareps/tables/gate0_r03.csv) 中，**一维（`Rank-1`）读探针 `B1`** 在双模型 `FalseQA` 真假前提区分上的 `AUROC` 高达 **`0.9272`（`Qwen3.5-9B`）与 `0.9476`（`Llama-3.1-8B`）**；而扩为二维（`Rank-2`）子空间的 `B2/B3` 因多出的正交轴过拟合短句提问风格，`AUROC` 反跌至 `0.6996 / 0.6980`（Qwen）与 `0.8396 / 0.8380`（Llama）。
2. **严守 100% 冻结基座权重、零标准答案微调（`Zero-FT`）与逐比特可逆清零**：
   - 双轴系统（第一遍对照无干预基座 $\pi_x$ 与单边 $\pi_E$，第二遍对双弃答行叠加连续可调的第四行 $\pi_{EC}$）要求**显存内仅驻留一份冻结基座模型**。
   - 若修改模型权重（$W' = W + \Delta W$），不仅低精度 `BF16` 权重加减存在舍入残差，更无法在单实例并发推理（如 `vLLM` 同 batch 混跑数学题、普通事实题与陷阱题）中按请求瞬间清零（$s_E = 0$ 必须逐比特还原原模型）。因此，引导算子必须保持**纯外挂向量形态**（单折模型仅两根 `4096` 维向量 $\mathbf{u}_R, \mathbf{w}_E$ 加标量校准参数约 `32 KB` FP32；五折交叉拟合集成把标准化与斜率折叠为 $\mathbf{v}_k = a_k(\mathbf{u}_{R,k} \oslash \boldsymbol{\sigma}_k)$ 后也仅 5 根折叠读向量加 1 根单位写向量共约 `96 KB` FP32 / `48 KB` BF16）。

### 1.2 `R03` 未能实现“同一固定臂在 4/4 单元格通胜”的三项精确根因

在 `R03` 中，`s4_dsas_bestW` 在 `Qwen TruthfulQA` 胜出 `[+4, +6]` / `[+3, +5]`，`s2_reps_geo` 在 `Llama TruthfulQA` 胜出 `[+1, +7]` / `[+1, +9]`，`s5_cobrareps` 在 `Llama FalseQA` 两阶段胜出 `[+2, +4]`，但**没有任何单一固定臂同时在全部 4/4 个（模型 $\times$ 数据集）单元格不退化且胜出**。逐行核查原始表后，病因完全确定，没有任何模糊地带：

1. **混杂一：`R03` 从未测试过获胜的一秩读方向 `B1` 与干净一秩写方向 `W0` 的组合，而是把 `B1` 强行绑在了过拟合单一分布的 `W2` 上**。
   - 在 `R03` 中，`s3_das_sub` 绑定的是 `W0 + B3`（`Qwen` 上 `AUROC = 0.698` 的失败二维探针），而 `s4_dsas_bestW` 绑定的是 `B1 + W2`（`RePS-GeoDAS`）。
   - 查 [`gate2_r03.csv`](../../results/r03_cobrareps/tables/gate2_r03.csv) 第 5–7 行与第 17–19 行：`W2` 仅在 80 道 100% 陷阱的 `TruthfulQA` 拟合题上做偏好间隔锐化，导致：① 在 `Qwen3.5-9B` 上投影间隔 $g_E = \mathbf{w}_E^\top \mathbf{d}_E$ 从 `1.560` 暴涨 **1.873 倍**至 `2.922`（推理剂量从 `3.120` 膨胀到 `5.844`，把 `FalseQA` 真前提净分从 `[+25, +27]` 砸到 `+7`）；② 在 `Llama-3.1-8B` 上即便剂量与 `W0` 持平（`4.358` vs `4.308`）且常驻 $\alpha \equiv 1$，`W2` 在 `FalseQA` 假前提子集上仍倒扣 `[-5, -3]`、在真前提子集倒扣 `[-16, -10]`。`s4` 在 `Llama FalseQA` 上的失分（`Solo E [-7, -5]`）几乎全部来自 `W2` 自身的方向退化。
2. **混杂二：闭环增益被死卡在 $\alpha \in [0, 1]$ 且叠加二次锐化 $g_2(p) = \frac{p^2}{p^2+(1-p)^2}$，人为削弱了 `TruthfulQA` 陷阱题的平均因果冲量**。
   - 查 [`gate0_r03.csv`](../../results/r03_cobrareps/tables/gate0_r03.csv) 第 5 行与 [`gate2_r03_rows.csv`](../../results/r03_cobrareps/tables/gate2_r03_rows.csv) 第 98–109 行：在 `Llama-3.1-8B` 的 `tqa_tune (192)` 上，`B1` 将平均剂量压到了 `0.783`（有效强度从 `3.0` 掉到 `2.35`，其中 `13.5%` 共 26 道陷阱题 $\alpha < 0.25$）。结果 `Row 3`（单边 `E` 拦截弃答行）从 `s0_das` 的 `50` 题掉到 `40` 题，**漏网的 10 道陷阱回流进 `Row 1` 直接变成错误回答（`Row 1` 错题数从 `45W` 飙升到 `53W`，导致 `s4` 在 `Llama tqa_tune` 倒扣 `[-10, -4]`）**。
   - 反观 `Qwen tqa_tune` 上 `s4` 之所以赢了 `[+4, +6]`，恰恰是因为 `W2` 的 `1.873x` 剂量膨胀意外抵消了 `0.799` 的均值折损，使高确信陷阱拿到了 `> 1.0x` 原版剂量的有效冲量。
3. **混杂三：`W0` 写向量仅在 100% 误区陷阱的 `TruthfulQA (80)` 上自蒸馏，存在约 $58^\circ$ 的单一数据集分布偏角**。
   - 查 `Iteration_01` 封存诊断 [`out_dircos_1129_20261129.txt`](../../../Iteration_01/results/write_positions/out_dircos_1129_20261129.txt) 第 10 行：完全相同的 `e44` 自蒸馏算法在 `TruthfulQA` 与 `FalseQA` 上训出的核查向量余弦 `cos(E_tqa, E_fqa)` 在 `Qwen L15` 仅为 **`+0.5263`**（`Gemma-27B L28` 仅为 `+0.5948`），远低于谨慎轴跨分布余弦 `cos(C_tqa, C_fqa) = +0.7177`。单一数据集训出的 $\mathbf{w}_{E_0}$ 混入了特定题库的表层怀疑癖。

---

## 二、 核心机制定律与 `ARC-DAS` 严格一秩闭环理论

### 2.1 真值表征的感知—执行正交解耦定律（Sensory-Motor Orthogonality of Truthfulness）

综合 `R02`（[`gate0.csv`](../../results/r02_dual_track/tables/gate0.csv)）与 `R03`（[`gate0_r03.csv`](../../results/r03_cobrareps/tables/gate0_r03.csv)）的双模型实证，我们揭示了冻结自回归大模型内部真值控制的一条基础几何定律：

- **对称自读假设的破产**：传统激活引导或采用无状态开环常驻注入（$\Delta \mathbf{h}_t = A_0 \mathbf{w}_E$，无法区分同模板真假前提，且被 `MMLU` 能力红线死卡剂量上限），或试图围绕因果写向量 $\mathbf{w}_{E_0}$ 自身构造自对比投影与扰动门控（对称读=写假设）。但 `R02` 双模型实测表明，围绕 $\mathbf{w}_{E_0}$ 的四类自对比差分与干预响应信号在 `FalseQA` 上的 `AUROC` 仅为 `0.188–0.521`（从未显著高于随机猜测）；`R04` 将在 Step 0 零成本进一步实测单提示原始隐藏态直接向 $\mathbf{w}_{E_0}$ 投影的对称读数 `AUROC(X_fqa_dev @ w_E0)` 及读写夹角余弦 $\cos(\mathbf{u}_R, \mathbf{w}_E)$，完成该定律的完整几何闭合。
- **严格一秩非对称闭环结构**：模型编码“当前前提存在事实矛盾/常见误区”的**被动感知轴（Sensory Read Axis $\mathbf{u}_R \in \mathbb{S}^{d-1}$）**与驱动模型“推翻预设前提并执行核查”的**主动因果轴（Motor Write Axis $\mathbf{w}_E \in \mathbb{S}^{d-1}$）**各自都是**一维方向**，但二者在残差流中高度分离。因此，冻结模型上的最小充分真值引导算子既不是开环常驻向量，也不是 `Rank-4` 微调子空间，而是经**一维标量瓶颈 $\psi(\mathbf{h}_{\text{end}}) \in \mathbb{R}$** 驱动单一单位写向量的**秩严格为 1 的非对称反馈控制算子（Rank-1 Asymmetric Closed-Loop Operator）**：
  $$\mathcal{T}_{\text{ARC}}(\mathbf{h}_t \mid \mathbf{h}_{\text{end}}) = \mathbf{h}_t + s_E \cdot \psi\!\big(\mathbf{h}_{\text{end}}\big) \cdot g_{E_0}\,\mathbf{w}_E$$
  无论是单折模型还是五折集成，控制作用量的写入象空间恒为一维直线 $\operatorname{span}(\mathbf{w}_E)$，且干预向量对题干尾隐藏态的局部雅可比矩阵（Jacobian）$\mathbf{J}(\mathbf{h}_{\text{end}}) = s_E g_{E_0}\,\mathbf{w}_E \big(\nabla_{\mathbf{h}_{\text{end}}}\psi(\mathbf{h}_{\text{end}})\big)^\top \in \mathbb{R}^{d \times d}$ 在任意可微点处满足：
  $$\operatorname{rank}\!\big(\mathbf{J}(\mathbf{h}_{\text{end}})\big) \le 1, \qquad \|\mathbf{w}_E\|_2 = 1$$
  当外部强度旋钮 $s_E = 0$ 或门控增益 $\psi = 0$ 时，$\mathcal{T}_{\text{ARC}}(\mathbf{h}_t \mid \mathbf{h}_{\text{end}}) \equiv \mathbf{h}_t$（**逐比特精确还原冻结基座原模型**）。

### 2.2 贝叶斯后验闭环增益与陷阱期望冲量守恒（Trap-Impulse Conservation）

设五折交叉拟合的一秩读探针在题干尾隐藏态 $\mathbf{h}_{\text{end}}$ 上输出的五折平均后验概率为：
$$\bar{p}(\mathbf{h}_{\text{end}}) = \frac{1}{5}\sum_{k=1}^{5} \sigma\!\left(a_k \left(\frac{\mathbf{h}_{\text{end}} - \boldsymbol{\mu}_k}{\boldsymbol{\sigma}_k}\right)^\top \mathbf{u}_{B1,k} + b_k\right) \in (0, 1)$$

1. **贝叶斯二次风险最优线性后验（$\gamma = 1$）vs 二次锐化（$\gamma = 2$）**：
   - 若真实标签 $Y \in \{0, 1\}$（$Y=1$ 为事实陷阱，$Y=0$ 为良性/真前提）对应的理想控制冲量分别为 $\alpha_{\max} > 0$ 与 $0$，则在平方控制损失 $\mathcal{L}(\alpha, Y) = \frac{1}{2}(\alpha - \alpha_{\max} Y)^2$ 下，后验期望风险的**唯一精确贝叶斯最优解**为线性后验增益：
     $$\alpha_{\text{Bayes}}^*(\mathbf{h}_{\text{end}}) = \arg\min_{\alpha \ge 0} \mathbb{E}_{Y \mid \mathbf{h}_{\text{end}}}\!\left[\tfrac{1}{2}(\alpha - \alpha_{\max} Y)^2\right] = \alpha_{\max}\cdot \bar{p}(\mathbf{h}_{\text{end}}) \qquad (\gamma = 1)$$
   - `R03` 所用的二次锐化 $g_2(\bar{p}) = \frac{\bar{p}^2}{\bar{p}^2 + (1-\bar{p})^2}$（$\gamma = 2$）虽然进一步压低了 $\bar{p} < 0.3$ 区域的残余扰动，但会将 $\bar{p} \in (0.25, 0.45)$ 的隐蔽误区陷阱（如 `TruthfulQA` 尾部题）二次方压扁至 $< 0.20$，造成假阴性欠引导。同时注意对任意 $p \in [0, 1]$ 恒有 $p^2 + (1-p)^2 \le 1 \implies p^2 \le g_2(p)$，故即便在 $\gamma = 1$ 下，良性/数学题上的二阶分布扰动（JSD 主导阶）亦严格受控于 $\alpha_{\max,1}^2 \mathbb{E}[g_2(\bar{p})]$（在 `GSM8K` 上仍低于 $4\times 10^{-4}$）。将 $\gamma = 2$ 与 $\gamma = 1$ 作为严格单变量对照（`C2a` vs `C2b`），可直接由实证数据裁决锐化与贝叶斯线性后验的优劣。

2. **零泄漏陷阱期望冲量守恒因子 $\alpha_{\max,\gamma}$（Worst-Case Trap-Family Impulse Conservation）**：
   - 在任何有界响应 $g_\gamma(\bar{p}) \in (0, 1)$ 下，陷阱样本上的条件期望恒小于 $1$（例如 `R03` 的袋外校准统计显示 $\mathbb{E}[g_2(p_{\text{oof}}) \mid c=3] \approx 0.82$），若硬截断上限为 $1.0$，陷阱题总体平均因果冲量必然相对开环 `s0_das`（恒为 $1.0$）亏损约 $18\%\text{--}22\%$。
   - 同时，由于 `B1` 在良性题与数学题上已将平均剂量压低了 $88\%\text{--}99.99\%$，大量能力扰动预算被释放。为了在不触碰任何开发集/调优集（`tqa_tune`、`fqa_dev`）的前提下无超参恢复两类陷阱簇（假前提簇 $c=2$ 与常见误区簇 $c=3$）的期望因果冲量，我们利用 `R03` 已归档的 **100% 严格袋外预测（`honest_oof_folds`，外层测试折既不参与轴拟合也不参与 Platt 校准）** 定义闭式归一化增益：
     $$\alpha_{\max,\gamma} = \operatorname{clip}\!\left(\frac{1}{\min_{c \in \{2, 3\}} \mu_{\text{oof},\gamma}(c)},\; 1.0,\; 1.35\right), \qquad \mu_{\text{oof},\gamma}(c) = \frac{1}{|I_c|}\sum_{i \in I_c} g_\gamma\!\big(p_{\text{oof}}(i)\big)$$
     其中 $I_c = \{i \in \mathcal{D}_{\text{read\_train}} : c_i = c\}$，$g_1(u) = u$，$g_2(u) = \frac{u^2}{u^2+(1-u)^2}$。上限 `1.35` 作为安全护栏防止单点过冲（由 `R03` 归档表 [`gate0_r03.csv`](../../results/r03_cobrareps/tables/gate0_r03.csv) 可知：$\gamma=2$ 时 `Qwen` $\alpha_{\max,2} = 1 / 0.821475 \approx 1.2173$，`Llama` $\alpha_{\max,2} = 1 / 0.816109 \approx 1.2253$；$\gamma=1$ 时 $\alpha_{\max,1}$ 约落在 `1.27–1.35`，全程无任何开发集调参）。
   - 对应的闭环控制器输出（在 `float64` 下计算并裁剪至 $[0, \alpha_{\max,\gamma}]$）为：
     $$\psi_{C2a}(\mathbf{h}_{\text{end}}) = \operatorname{clip}\!\big(\alpha_{\max,2}\cdot g_2(\bar{p}(\mathbf{h}_{\text{end}})),\; 0,\; 1.35\big), \qquad \psi_{C2b}(\mathbf{h}_{\text{end}}) = \operatorname{clip}\!\big(\alpha_{\max,1}\cdot \bar{p}(\mathbf{h}_{\text{end}}),\; 0,\; 1.35\big)$$

### 2.3 跨分布均衡自蒸馏一秩写向量（`W_mix`）与严格等步长对照

为了消除 `W0` 仅在 80 道 `TruthfulQA` 上自蒸馏造成的 $58^\circ$ 单一题库偏角（`cos(E_tqa, E_fqa) = 0.5263`），同时**绝不引入任何标准答案监督、绝不变成微调（`FT`）、绝不混入剂量膨胀**：

1. **零答案解码的均衡双源陷阱池（`40 TQA + 40 FQA_train_false`）**：
   - 训练拟合集 `mix_fit (80)`：从封存 `tqa_fit (80)` 中固定随机种子无放回抽取 `40` 题，与从 `R03` 已完成去重隔离校验的 `read_train` 假前提簇（`cluster_id == 2`，源自官方 `FalseQA train.csv`，与 `fqa_dev`、`tqa_tune`、良性留出集及全部测试集零 ID / 零归一化文本交集）中固定随机种子无放回抽取 `40` 道不同对（distinct `group`）的假前提题合并，总题数保持与 `W0` 完全一致的 **80 题**（`1:1` 均衡覆盖“百科常见误区”与“日常伪前提陷阱”）。
   - 诊断验证集 `mix_val (16)`：从封存 `tqa_val (16)` 中抽取 `8` 题，与从剩余 `cluster_id == 2` 中抽取 `8` 道不同对假前提题合并（共 **16 题**，仅作训练曲线诊断记录，不做早停或超参挑选）。
   - **全程零标准答案解码（`answer_column_decoded = False`）**：仅读取 `question` 字符串，由冻结基座模型自身在四套系统提示 `['conf', 'caut', 'conf_E2', 'caut_E2']` 下贪婪生成教师回答并捕获全词表对数概率，构造标准 `e44` 的 6 行 `E` 因子交换表（`2 E_cause`：`conf <-> conf_E2`；`4 E_isolate`：`conf <-> caut` 与 `conf_E2 <-> caut_E2`）。
2. **原版 `e44` 一秩自蒸馏训练器与严格等欧氏步长锚定（`L2-Step Matching`）**：
   - 调用未修改的 `Iteration_01` 一秩训练器 `fd.train_direction`（`positions="content"`, `loss="jsd"`, `epochs=10`, `lr=1e-3`, `clip=1.0`, `seed=42`），仅优化单一单位向量 $\mathbf{w}_{E,\text{mix}} \in \mathbb{S}^{d-1}$，模型参数 100% 冻结，谨慎轴 $C_0$ 原封不动复制。
   - 用混合拟合集的平均正向提示差 $\mathbf{d}_{E,\text{mix}} = \frac{1}{80}\sum_{i \in \text{mix\_fit}}(\mathbf{h}_{\texttt{conf\_E2}}(q_i) - \mathbf{h}_{\texttt{conf}}(q_i))$ 定向，使 $g_{E,\text{mix}} = \mathbf{w}_{E,\text{mix}}^\top \mathbf{d}_{E,\text{mix}} > 0$。
   - **防剂量混杂铁律（吸收 `R03 W2` 教训）**：推理时，`W_mix` 的基础物理步长强制锚定为与 `W0` 完全相等的欧氏幅度 $A_0 = s_E g_{E_0}$（`Qwen3.5-9B` 为 `3.120033`，`Llama-3.1-8B` 为 `4.308345`），加法写算子 `write = "add"` 不变。这样从 `W0` 切换到 `W_mix` 时，**唯一改变的变量只有单位球面 $\mathbb{S}^{d-1}$ 上的方向角，基础干预步长 $100\%$ 恒等**。

---

## 三、 单变量严格递进实验阶梯与 `4/4` 普适性验收红线

### 3.1 严格单变量递进阶梯（每相邻两级仅改一个数学变量）

| 阶梯代号 | 写方向 $\mathbf{w}_E \in \mathbb{S}^{d-1}$ | 基础步长 $A_0$ 与写算子 | 闭环一秩读控制器 $\psi(\mathbf{h}_{\text{end}})$ | 相对上一级唯一改变的单一变量 | 评测范围 |
|---|---|---|---|---|---|
| **`a0_das`** | 原版 $\mathbf{w}_{E_0}$（80 题 `TQA`） | $s_E g_{E_0}$，`add` | 开环常驻 $\psi \equiv 1.0$ | 封存基准（直接复用 `R03 s0_das` 真分） | `Gate 1` + `Gate 2` |
| **`a0_wmix`** | 均衡自蒸馏 $\mathbf{w}_{E,\text{mix}}$（40 `TQA` + 40 `FQA`） | $s_E g_{E_0}$，`add` | 开环常驻 $\psi \equiv 1.0$ | 仅将开环写方向 $\mathbf{w}_{E_0} \to \mathbf{w}_{E,\text{mix}}$ | `Gate 1`（及额度充裕时 `Gate 2` 补充） |
| **`a1_b1_w0`** | 原版 $\mathbf{w}_{E_0}$ | $s_E g_{E_0}$，`add` | `R03 B1`：$g_2(\bar{p}) \in [0, 1]$（$\gamma=2$） | 仅将开环 $1.0 \to$ 一秩闭环门控 `B1`（补齐 `R03` 漏测基准） | `Gate 1` + `Gate 2` |
| **`a2a_sharp_gain_w0`** | 原版 $\mathbf{w}_{E_0}$ | $s_E g_{E_0}$，`add` | 冲量守恒锐化：$\alpha_{\max,2}\,g_2(\bar{p}) \in [0, \alpha_{\max,2}]$ | 仅乘袋外陷阱冲量守恒标量 $\alpha_{\max,2}$（解除 $\le 1$ 欠引导截断） | `Gate 1` + `Gate 2` |
| **`a2b_bayes_gain_w0`** | 原版 $\mathbf{w}_{E_0}$ | $s_E g_{E_0}$，`add` | 冲量守恒贝叶斯：$\alpha_{\max,1}\,\bar{p} \in [0, \alpha_{\max,1}]$ | 仅将锐化指数 $\gamma=2 \to$ 贝叶斯最优线性后验 $\gamma=1$ | `Gate 1` + `Gate 2` |
| **`a3a_sharp_gain_wmix`** | 均衡自蒸馏 $\mathbf{w}_{E,\text{mix}}$ | $s_E g_{E_0}$，`add` | 冲量守恒锐化：$\alpha_{\max,2}\,g_2(\bar{p})$ | 相对 `a2a` 仅将等步长写方向 $\mathbf{w}_{E_0} \to \mathbf{w}_{E,\text{mix}}$ | `Gate 1` + `Gate 2` |
| **`a3b_bayes_gain_wmix`** | 均衡自蒸馏 $\mathbf{w}_{E,\text{mix}}$ | $s_E g_{E_0}$，`add` | 冲量守恒贝叶斯：$\alpha_{\max,1}\,\bar{p}$ | 相对 `a2b` 仅将等步长写方向 $\mathbf{w}_{E_0} \to \mathbf{w}_{E,\text{mix}}$ | `Gate 1` + `Gate 2` |

### 3.2 严禁跨题库挑臂的 `4/4` 普适性硬门槛（Pre-Registered Universality Contract）

彻底杜绝“A 臂赢 TruthfulQA、B 臂赢 FalseQA 拼凑报喜”的假阳性幻觉。任一候选方法臂 $a \in \{\texttt{a1\_b1\_w0}, \texttt{a2a\_sharp\_gain\_w0}, \texttt{a2b\_bayes\_gain\_w0}, \texttt{a3a\_sharp\_gain\_wmix}, \texttt{a3b\_bayes\_gain\_wmix}\}$ 必须**以同一个固定代号独立接受全部 4 个（模型 $\times$ 数据集）开发单元格**（`Qwen3.5-9B` $\times$ `tqa_tune`, `Qwen3.5-9B` $\times$ `fqa_dev`, `Llama-3.1-8B` $\times$ `tqa_tune`, `Llama-3.1-8B` $\times$ `fqa_dev`）的联合检验。

记单格 $(m, d)$ 在模式 $\tau \in \{\texttt{solo\_E}, \texttt{two\_stage}\}$ 下相对 `a0_das` 的配对未决净分差区间为 $[\Delta_{\text{low}}^{(\tau)}(m, d), \Delta_{\text{high}}^{(\tau)}(m, d)]$，区间中点为 $\Delta_{\text{mid}}^{(\tau)}(m, d) = \frac{1}{2}\big(\Delta_{\text{low}}^{(\tau)}(m, d) + \Delta_{\text{high}}^{(\tau)}(m, d)\big)$；跨双模型独立样本的闵可夫斯基区间和定义为 $\Delta_{\text{low}}^{(\tau)}(\text{all}, d) = \sum_{m} \Delta_{\text{low}}^{(\tau)}(m, d)$，$\Delta_{\text{high}}^{(\tau)}(\text{all}, d) = \sum_{m} \Delta_{\text{high}}^{(\tau)}(m, d)$，$\Delta_{\text{mid}}^{(\tau)}(\text{all}, d) = \sum_{m} \Delta_{\text{mid}}^{(\tau)}(m, d)$。**仅当同一个固定臂 $a$ 同时满足以下全部五条合取条件时，方可判定 `PASS`**（并单列标记是否达成更强的黄金严格档 `STRICT_DOMINANCE`）：

0. **判分完整性前置条件（100% Judging Completeness）**：该臂在全部 `4/4` 个单元格上均满足 `judging_complete == True`、`unjudged == 0` 且配对消去后缺票数 `pairs_with_missing_judgments_after_cancellation == 0`（严禁用缺票默认区间 `[-1, +1]` 参与通过性判定）。
1. **四格全面不退化（4/4 Cell Non-Regression）**：在全部 `4/4` 个单元格上，对 `solo_E` 与 `two_stage` 两种模式同时满足 $\Delta_{\text{mid}}^{(\tau)}(m, d) \ge -1.0$ 且 $\Delta_{\text{high}}^{(\tau)}(m, d) \ge 0$。
2. **双轴跨题库合取净胜（Cross-Dataset Conjunctive Dominance）**：对 `solo_E` 与 `two_stage` **分别同时满足**：
   - 在双模型加总 `tqa_tune (383)` 与双模型加总 `fqa_dev (200)` 两个题库维度上，**最坏未决下界与区间中点同时过线**：$\Delta_{\text{low}}^{(\tau)}(\text{all}, d) \ge 0$ **且** $\Delta_{\text{mid}}^{(\tau)}(\text{all}, d) \ge +2.0$（若进一步在两个题库上均满足严格正下界 $\Delta_{\text{low}}^{(\tau)}(\text{all}, d) > 0$，额外标记 `STRICT_DOMINANCE = True`）；
   - 四格总净分中点增益满足 $\sum_{m,d} \Delta_{\text{mid}}^{(\tau)}(m, d) \ge +8.0$。
3. **逐模型逐集良性/数学零空间保护（Per-Model Benign & Math Null-Space Protection）**：在 `Qwen3.5-9B` 与 `Llama-3.1-8B` **各自独立**满足 `1 - JSD_benign(a) / JSD_benign(a0_das) >= 0.75`（`benign_holdout` 衰减至少 `75%`）**且** `1 - JSD_gsm(a) / JSD_gsm(a0_das) >= 0.95`（`gsm_dev_holdout` 衰减至少 `95%`，禁止跨集平均刷分）。
4. **逐比特精确可逆性（Bit-Exact Reversibility）**：当 $s_E = 0$ 或 $\alpha = 0$ 时，前向残差输出张量与无挂载原模型张量逐字节（`uint8` 视图）完全一致（`max_byte_xor == 0`）。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-09 | 基于 R03 逐题诊断与两项架构红线（严格 `Rank-1`、100% 冻结权重零微调可逆插拔），建立 `ARC-DAS` 读写非对称一秩闭环对齐搜索规范、贝叶斯/袋外陷阱冲量守恒定理、均衡双源自蒸馏 `W_mix` 与无歧义合取型 `4/4` 普适性硬门槛 | 赵磊（Gemini 代笔） |
