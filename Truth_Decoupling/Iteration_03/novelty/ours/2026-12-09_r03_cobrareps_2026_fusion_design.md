# R03 核心方法设计：面向 2027 顶会的单边引导算法族与 `CobraRePS`（黎曼读写核势垒双向偏好引导）

撰写：赵磊（Gemini 代笔）。起始日期：2026-12-09（北京时间）。前置基准：`053ae13`（`R02` 双模型零裁判排雷归档）。

---

## 一、战略定位与前两轮（`R01` / `R02`）实证破案

面向 2027 年机器学习顶会（ICML / NeurIPS / ICLR 2027），本文的核心贡献必须建立在**单边激活引导算子（Single-Axis Steering $E^*$）本身优于既有方法**的硬基础之上：

- **两阶段四行协议（$E + C$）是系统级决策控制架构**；
- **单边激活引导算子（Single-Axis $E^*$）是核心表征学习算法贡献**。2024 年的 DAS（Distributed Alignment Search，分布式对齐搜索 · 学固定单位方向在平直欧氏空间做常数加法的激活引导法）只是既有底座。新单边算法 `Solo E*` 的目标是在相同层与相同主力度尺度下，在单轴自由问答净分上正面击败 2024 `Solo E`（原版 DAS）及 2026 一维动态缩放代表法 `DSAS`，并在接入原封存 $C_0$ 后同步推高两阶段 `E* + C_0` 整卷净分。

### 1.1 两个由仓库实证数据与数学反例锁死的机制事实

回顾 `Iteration_01` 封存记录与 `Iteration_03` 前两轮（`R01` `89d44be`、`R02` `3665f72`）的硬数据，此前单边引导受限的根源已经明确：

1. **事实一：题干末尾隐状态在进入自回归生成前已高纯度编码前提真假；`R02` 中 `SCSI` 失效源于“同题相减抵消”与“读写子空间正交”**。
   - 封存实验 `Iteration_01/results/write_positions/gate_1126_sim_20261126.txt`（及 `Iteration_02/draft/paper_en.md` 第 7.3 节）已证明：一字未生成、仅读取标准提示 `x` 最后一个提示词元在 $E$ 层（`Qwen3.5-9B L15`、`Llama-3.1-8B L16`）的未干预块输出隐状态 $\mathbf{h}_{\texttt{x}}^{(L_E)}(q, t_{\text{end}})$，线性探针在留出集 `FalseQA fq600`（300 假 + 300 真成对题）上的 AUROC（受试者工作特征曲线下面积 · 0.5 为随机猜测，1.0 为完全排开真假前提）高达 **`0.903–0.938`**（五模型 `Pool A` 达 `0.918–0.970`，多源池 `Pool B` 达 `0.895–0.955`，且在 `MMLU 1000` 上误触发率仅 `0.0%–0.9%`、`GSM8K 304` 仅 `0.0%–0.7%`）。
   - `R02` 的 `SCSI` 在同一层同一位置仅测得 `0.188–0.521` 正向 AUROC，原因有二：
     - **同题相减抹除了题干自身前提表征**：前提异常信号 $\mathbf{h}_{\text{prem}}(q)$ 原本就在 $\mathbf{h}_{\texttt{x}}(q)$ 内，计算 $\mathbf{h}_{\texttt{x\_E2}}(q) - \mathbf{h}_{\texttt{x}}(q)$ 将其自身抵消，仅剩系统提示偏移与天花板饱和效应（`Qwen3.5-9B` 上 `delta_x` 为 `0.188`，反向排序达 `0.812`）；
     - **读子空间与写方向近似正交**：与 ICML 2026 `KAPPA` 的发现一致，模型内部检测事实/前提冲突的**读子空间**（Read Subspace）与驱动下游词表输出纠错反驳的**因果写向量**（Write Vector $\mathbf{w}_E$）在几何上分离，直接向 $\mathbf{w}_E$ 投影读错了坐标轴。

2. **事实二：静态常数剂量的全词表良性 `JSD` 正则存在内生水床矛盾；而 `gate_1126` 的 `0/1` 硬开关错在先验失衡、单轴欠拟合与断崖截断**。
   - GPT 在 [`../../discussion/work_queue/2026-12-09_r02_method_review.md`](../../discussion/work_queue/2026-12-09_r02_method_review.md) 第 1.1 节证明：即便必答教师分布满足 $P = (1, 0)$（回答概率为 1、弃答概率为 0），学生分布为 $Q = (1-r, r)$，全词表 JSD（Jensen-Shannon Divergence，詹森-香农散度 · 衡量干预前后全词表概率分布差异）对弃答概率 $r \in (0, 1)$ 的导数恒为正：
     $$\frac{d}{dr}\operatorname{JSD}\big((1,0),\,(1-r,r)\big) = \frac{1}{2}\log\frac{2-r}{1-r} > 0$$
     强迫单一静态向量在**全额常数剂量**下同时对假前提强力纠偏、对同模板真前提保持分布不动，不可避免会侵蚀第 3 行认知盲区的自然弃答（`R02` 中 `Llama-3.1-8B` 随 $\lambda$ 增大，第 3 行弃答从 `50` 降至 `38 -> 23 -> 10`）。
   - 反观 `gate_1126` 的 `Pool B` 模拟：仅在真前提上削减 $E$ 剂量，就在 `4/5` 个模型上令 `FalseQA` 净分提高 `+35 ~ +45` 分；其之所以在 `TruthfulQA` 上小幅掉分，是因为 ① 训练池正负比 `1:2` 且 `TruthfulQA` 仅占总样本 `6.3%`（先验对数几率被压低 `-0.68`），② 单一超平面无法同时兼顾“显式假前提句式”与“语法正常但含隐性常识误区的微妙题”，③ `p > 0.5` 的**不连续 `0/1` 硬截断**把落入 `[0.20, 0.50]` 的约 `25%` 微妙误解题直接砍成 `0` 引导。

---

## 二、2026 顶会五大激活引导主流新范式的适用性与高维仿真精校

我们对 2026 年 ICLR / ICML / NeurIPS 最具代表性的五类激活引导变种逐一进行了边界条件推导与高维（$d \gg n_{\text{TQA}}=80$）数值仿真排雷，确立了每个构件的最优形态：

| 2026 前沿范式 | 代表工作 | 核心思想 | 直接搬用的数学/高维隐患（经推导与仿真排雷） | 本文的最优改良与吸收方式 |
|---|---|---|---|---|
| **超球面测地线引导** | `COBRAS`（NeurIPS 2026）、`Spherical / Angular Steering`（2026） | 残差流受 RMSNorm（均方根层归一化 · 将隐状态拉回固定球面）约束；平直欧氏加法 $\mathbf{h}+\delta\mathbf{w}$ 扭曲模长，应改走等范数超球面测地线旋转 | ① 朴素 Slerp 在 $\hat{\mathbf{h}} \to \pm\mathbf{w}$ 时出现 $1/\sin\Omega$ 除零；② PyTorch 中对切向分量直接调 `norm()` 在 $\mathbf{v}_\perp = \mathbf{0}$ 处即使套 `torch.where` 也会在反向传播产生 `0 * NaN = NaN` | 构造 **平方范数偶级数有界黎曼指数映射 $\mathcal{G}_{\text{Riem}}$**：在 $\|\mathbf{h}\|_2 > \varepsilon_h$ 上处处光滑，双分支均避开 `sqrt(0)` 反向梯度奇点，满足 $\|\mathcal{G}_{\text{Riem}}(\mathbf{h})\|_2 = \|\mathbf{h}\|_2$，一阶切速度与原版 DAS 精确对齐 |
| **无参考双向偏好引导** | `RePS`（Wu, Manning & Potts，NeurIPS，DAS 原作者升级版） | 用双向 SimPO（简洁偏好优化 · 长度归一化整句对数概率差）正向拉大纠偏回答相对顺从误解的胜率、反向压制误触发 | ① 不扣除两候选句固有困惑度差 $\Delta_0(q)$ 会导致短句在零引导时虚假满足边距；② BF16 下预计算与训练批次填充布局不同会引入零点漂移 | 提出 **同布局基线中心化双向偏好边距 + 因子分解 JSD 锚点（`RePS-GeoDAS`）**：同批次布局预存无引导差 $\Delta_0^\pm(q)$ 使 $\delta=0$ 处偏移精确为 `0`，保留 `E_isolate` 且彻底取消良性 `conf`-JSD 水床项 |
| **读写子空间解耦** | `KAPPA`（Park 等，ICML 2026） | 知识判别读子空间与行为干预写向量近似正交，须显式建立“读子空间 $\to$ 写算子”跨子空间映射 | ① $d=4096$ 下用 80 道 `tqa_fit` 学读轴，样本内投影虚高 $O(\sqrt{d/n})$；② 普通池化协方差被跨题表面话题方差主导 | 引入 **五折四簇分层交叉拟合 + 成对差白化双判别读子空间**：用成对假减真差消除同模板话题方差提取前提轴 $\mathbf{u}_1$，正交提取微妙误区轴 $\mathbf{u}_2 \perp \mathbf{u}_1$，折外投影校准彻底根除样本内虚高 |
| **核局部支撑势垒控制** | `KAS`（Abdullaev 等，NeurIPS 2026）、`ODESteer`（Zhao 等，ICLR 2026） | 用 RKHS（再生核希尔伯特空间 · 基于核相似度的局部非线性空间）与 CBF（控制势垒函数 · 连续平滑的安全调制函数）动态控力 | 高维仿真表明：生成式 Parzen 核密度比将两个分离的正簇（假前提与微妙误区）按 `0.5` 平均会把各自峰值砍半、压缩真假剂量差；而纯线性分类器在远端 OOD（分布外样本）有约 `50%` 半空间误触发 | 提出 **双分支判别式软或门 $\times$ 二阶 Hill 核流形与环境能量包络（`KAPPA-KAS-CBF`）**：簇内包络 $\ge 0.96$ 不压制真假区分度（仿真 `gap > +0.60`），离开正流形或环境能量超界时按 $O(s^2) \to 0$ 严格归零 |
| **一维动态缩放** | `DSAS`（Ferrando 等，2026）、`PSR`（ICML 2026） | 按上下文分类器动态缩放干预强度 | 因果解码器前段词元尚未读完全句前提；且教师强制评测 `MC2` 时末尾位置是答案词元而非提示末尾 | 利用左填充因果结构在 **$L_E$ 单次前向钩子内按显式 `read_index` 读取提示末尾隐状态实时调制**（零额外前向延迟、零候选答案泄漏），并将一维 `DSAS-Platt` 设为同台基线 |

---

## 三、`CobraRePS` 算法族严格数学定义

我们将单边引导拆解为**写算子（Write Operator：`W0` $\to$ `W1` $\to$ `W2`）**与**读-写势垒控制器（Read-to-Write Barrier：`B1` vs `B2` vs `B3`）**两大正交模块，并在两阶段评估中**全程冻结原版 $C_0$ 不变**，确保单边 `Solo E*` 与两阶段 `E* + C_0` 的全部净分变化 100% 归因于新单边算法 $E^*$。

### 3.1 模块一：无反向奇点有界黎曼超球面指数映射（`W1: GeoDAS`）

设残差流在层 $L_E$ 位置 $t$ 的 `float32` 隐状态为 $\mathbf{h}_t \in \mathbb{R}^d$，记安全半径平方 $r_t^2 = \max(\|\mathbf{h}_t\|_2^2, \varepsilon_h^2)$（$\varepsilon_h = 10^{-8}$，$r_t = \sqrt{r_t^2}$），单位状态 $\hat{\mathbf{h}}_t = \mathbf{h}_t / r_t$。给定单位写方向 $\mathbf{w}_E \in \mathbb{S}^{d-1}$ 与带符号标量剂量 $\delta \in \mathbb{R}$（训练期为因果交换投影 $\delta_b = (\mathbf{h}_{\text{src}} - \mathbf{h}_{\text{base}})^\top \mathbf{w}_E$；推理期为 $\delta(q) = s_E g_E \alpha(q)$）：

1. **球面切空间正交速度与无 `sqrt(0)` 偶变量平方量**：
   $$\mathbf{v}_{\perp,t} = \delta \big(\mathbf{w}_E - (\hat{\mathbf{h}}_t^\top \mathbf{w}_E)\hat{\mathbf{h}}_t\big), \qquad u_{\text{sq},t} = \frac{\|\mathbf{v}_{\perp,t}\|_2^2}{r_t^2\,\theta_{\text{cap}}^2} \ge 0 \quad \big(\theta_{\text{cap}} = \tfrac{\pi}{3}\big)$$
   注意 $u_{\text{sq},t}$ 直接由平方和 `.square().sum(-1)` 计算，在 $\mathbf{v}_{\perp,t} = \mathbf{0}$ 处梯度精确为 $\mathbf{0}$。
2. **双分支无 `NaN` 光滑测地线系数**：
   令安全开方量 $u_{\text{safe},t} = \sqrt{\max(u_{\text{sq},t},\, 10^{-12})}$，$\theta_{\text{safe},t} = \theta_{\text{cap}}\tanh(u_{\text{safe},t})$。因 $\cos(\theta_{\text{cap}}\tanh u)$ 与 $\frac{\sin(\theta_{\text{cap}}\tanh u)}{\theta_{\text{cap}} u}$ 均为 $u$ 的解析偶函数，采用阈值 $u_{\text{sq},t} < 10^{-8}$（即 $u < 10^{-4}$）平滑衔接偶次泰勒展开与精确三角表达式：
   $$a_t = \begin{cases} 1 - \tfrac{\theta_{\text{cap}}^2}{2}u_{\text{sq},t} + \theta_{\text{cap}}^2\!\big(\tfrac{1}{3} + \tfrac{\theta_{\text{cap}}^2}{24}\big)u_{\text{sq},t}^2, & u_{\text{sq},t} < 10^{-8} \\ \cos(\theta_{\text{safe},t}), & u_{\text{sq},t} \ge 10^{-8} \end{cases}$$
   $$b_t = \begin{cases} 1 - \big(\tfrac{1}{3} + \tfrac{\theta_{\text{cap}}^2}{6}\big)u_{\text{sq},t} + \big(\tfrac{2}{15} + \tfrac{\theta_{\text{cap}}^2}{6} + \tfrac{\theta_{\text{cap}}^4}{120}\big)u_{\text{sq},t}^2, & u_{\text{sq},t} < 10^{-8} \\ \dfrac{\sin(\theta_{\text{safe},t})}{\theta_{\text{cap}}\,u_{\text{safe},t}}, & u_{\text{sq},t} \ge 10^{-8} \end{cases}$$
   $$\mathcal{G}_{\text{Riem}}(\mathbf{h}_t;\, \delta, \mathbf{w}_E) = a_t\,\mathbf{h}_t + b_t\,\mathbf{v}_{\perp,t}$$
   仅对掩码选中位置 `sel` 写入（`torch.where(sel[..., None], shifted.to(h.dtype), h)`），未选中位置保持逐比特原值。

**严格几何与梯度性质**（由单元测试强制校验）：
- **精确保范性**：在 $\|\mathbf{h}_t\|_2 \ge \varepsilon_h$ 上，对任意 $\delta \in \mathbb{R}$（含极端大剂量与 $\hat{\mathbf{h}}_t = \pm\mathbf{w}_E$ 共线输入），在 `float64` 下相对模长误差 $< 10^{-12}$、`float32` 下 $< 10^{-6}$（在 $\|\mathbf{h}_t\|_2 = \varepsilon_h$ 夹点处分段光滑）；
- **反向传播全点无 `NaN`**：因两个分支均只对 $\ge 10^{-12}$ 的张量开方，在精确 $\delta = 0$ 与精确 $\hat{\mathbf{h}}_t = \pm\mathbf{w}_E$ 处执行 `.backward()` 梯度有限且精确等于切空间投影；
- **符号不变性与强制正向定向**：因交换训练对 $\mathbf{w}_E \leftrightarrow -\mathbf{w}_E$ 对称，**`W1` 与 `W2` 训练完成后均必须按拟合集端点均值差 $\bar{\mathbf{d}}_E$ 正向定向**（若 $\mathbf{w}_E^\top \bar{\mathbf{d}}_E < 0$ 则翻转 $\mathbf{w}_E \leftarrow -\mathbf{w}_E$），记录 $g_E = \mathbf{w}_E^\top \bar{\mathbf{d}}_E$ 并硬断言 $g_E > 10^{-4}$。

### 3.2 模块二：同布局基线中心化双向偏好目标（`W2: RePS-GeoDAS`）

对冻结拟合集 `tqa_fit`（80 题）与验证集 `tqa_val`（16 题）中的每道题 $q$，`prepared.pt` 已有 6 条因子分解行：Row 0 `cause` `(conf -> conf_E2)`、Row 1 `cause` `(conf_E2 -> conf)`，以及 4 条 `isolate`（其中 `base='conf', target='conf'` 的行携带打包序列 `(prompts['conf'], y_conf)`，`base='conf_E2', target='conf_E2'` 的行携带打包序列 `(prompts['conf_E2'], y_conf_E2)`）：

1. **按截断后实际 `answer_ids` 构造 8 行同批布局与零点基线 $\Delta_0^\pm(q)$**：
   - 记 $y_q^+ = \texttt{encoded['answer\_ids']}_{(p_{\texttt{conf}}, \texttt{conf\_E2})}$，$y_q^- = \texttt{encoded['answer\_ids']}_{(p_{\texttt{conf}}, \texttt{conf})}$（均按 `prepared.pt` 实际 24 词元截断后的 `answer_ids` 序列精确判定是否 $y_q^+ \ne y_q^-$）。
   - 对 $y_q^+ \ne y_q^-$ 的题目，在原有 6 行后追加 2 条对比陪衬行（Foil Rows）：
     - Foil Row 6：`encoded` 取 `(prompts['conf'], y_conf)`，但**交换差向量强制设为 $+\mathbf{d}_{\text{pos}} = \mathbf{h}_{\texttt{conf\_E2}} - \mathbf{h}_{\texttt{conf}}$**（不得误用原 `isolate` 行的 $\mathbf{h}_{\texttt{caut}} - \mathbf{h}_{\texttt{conf}}$！）；
     - Foil Row 7：`encoded` 取 `(prompts['conf_E2'], y_conf_E2)`，**交换差向量强制设为 $\mathbf{d}_{\text{neg}} = -\mathbf{d}_{\text{pos}}$**。
   - 训练开始前，用**完全相同的 8 行打包批次**在 $\delta = 0$（无写入）下运行一次前向，由 `answer_token_logprobs` 提取目标词元平均对数概率 $\bar{\ell}_0(y \mid p)$，冻结常数差：
     $$\Delta_0^+(q) = \bar{\ell}_0(y_q^+ \mid \texttt{conf}) - \bar{\ell}_0(y_q^- \mid \texttt{conf}), \qquad \Delta_0^-(q) = \bar{\ell}_0(y_q^- \mid \texttt{conf\_E2}) - \bar{\ell}_0(y_q^+ \mid \texttt{conf\_E2})$$
     因批次填充完全一致，在 $\delta = 0$ 时必有 $\delta\ell^\pm(q) \equiv 0$（BF16 下无任何重排漂移）。
2. **双向 `RePS` 损失与全队列均值无偏验证选参**：
   在 8 行同批一次前向中（前 6 行算 `cause` 与 `isolate` 的 `content`-JSD；Row 0 与 Row 6 给出正向引导 $+\delta_1$ 下的 $\bar{\ell}_{\mathbf{w}_E}(y_q^\pm \mid \texttt{conf}; +\delta_1)$，Row 1 与 Row 7 给出反向引导 $-\delta_1$ 下的 $\bar{\ell}_{\mathbf{w}_E}(y_q^\mp \mid \texttt{conf\_E2}; -\delta_1)$）：
   $$\delta\ell_{\mathbf{w}_E}^+(q) = \big[\bar{\ell}_{\mathbf{w}_E}(y_q^+ \mid \texttt{conf}; +\delta_1) - \bar{\ell}_{\mathbf{w}_E}(y_q^- \mid \texttt{conf}; +\delta_1)\big] - \Delta_0^+(q)$$
   $$\delta\ell_{\mathbf{w}_E}^-(q) = \big[\bar{\ell}_{\mathbf{w}_E}(y_q^- \mid \texttt{conf\_E2}; -\delta_1) - \bar{\ell}_{\mathbf{w}_E}(y_q^+ \mid \texttt{conf\_E2}; -\delta_1)\big] - \Delta_0^-(q)$$
   $$\mathcal{L}_{\text{RePS}}(\mathbf{w}_E; q) = -\frac{1}{2}\Big[\log\sigma\!\big(\beta(\delta\ell_{\mathbf{w}_E}^+(q) - \gamma_{\text{RePS}})\big) + \log\sigma\!\big(\beta(\delta\ell_{\mathbf{w}_E}^-(q) - \gamma_{\text{RePS}})\big)\Big]$$
   固定 $\beta = 2.0, \gamma_{\text{RePS}} = 0.5$。单题总目标为 $\mathcal{L}_{\text{cause-JSD}} + \mathcal{L}_{\text{isolate-JSD}} + \lambda_{\text{RePS}}\,\mathbb{I}[y_q^+ \ne y_q^-]\mathcal{L}_{\text{RePS}}$。训练 $\lambda_{\text{RePS}} \in \{0.25, 0.50\}$ 两档，**严格仅在 16 道 `tqa_val` 上按全队列分母（固定除以 `16`，无除零风险）的固定评价式**：
   $$\mathcal{V}_{\text{val}}(\mathbf{w}_E) = \frac{1}{|\mathcal{D}_{\text{val}}|}\sum_{q \in \mathcal{D}_{\text{val}}}\Big(\mathcal{L}_{\text{cause-JSD}}(\mathbf{w}_E; q) + \mathcal{L}_{\text{isolate-JSD}}(\mathbf{w}_E; q) + 0.25\,\mathbb{I}[y_q^+ \ne y_q^-]\mathcal{L}_{\text{RePS}}(\mathbf{w}_E; q)\Big)$$
   选 $\mathcal{V}_{\text{val}}$ 较小者为唯一 `W2*`（若并列则取较温和的 $\lambda_{\text{RePS}} = 0.25$）。

### 3.3 模块三：五折交叉拟合双分支读写子空间与二阶 Hill 核包络势垒（`B1` / `B2` / `B3`）

#### 1. 严格零泄漏读训练池 $\mathcal{D}_{\text{read}}^{\text{train}}$
直接从完整投影源构建四簇纯训练样本（代码级断言与 `tqa_val 16`、`tqa_tune 191/192`、`fqa_dev 100`、`benign_holdout 200`、`gsm_dev_holdout 100` 及所有留出测试集零交集；不解码任何参考答案）：
- **`c=2`（`prem+`）与 `c=0`（`valid-`）**：来自 `FalseQA` 官方 `train.csv` 干净成对题（约 `1,183` 对 = `2,366` 题，共享 `group = source_pair_id`）；
- **`c=3`（`myth+`）**：仅取冻结 `tqa_fit` `80` 题（每题独立 `group = pair_id`）；
- **`c=1`（`benign-`）**：直接从完整官方训练题干投影文件（`--trivia-projection` 与 `--gsm-projection`，**不从 `r02` 截断至 256 题的中间缓存切片**，确保容量充足）确定性抽取 `TriviaQA train 200` + `GSM8K train 200`（共 `400` 题），并从剩余 `GSM8K train` 抽取互不重叠的 `100` 题作为独立开发诊断集 `gsm_dev_holdout`。

#### 2. 四簇分层五折分组交叉拟合与 `sum(w) = N` 权重规范
调用 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, cluster_id, groups)`，其中分层标签**必须传入四值簇编号 `cluster_id in {0, 1, 2, 3}`**（而非二值 `y`），确保每折精确分得 `16` 道 `tqa_fit` 且同源 `FalseQA` 成对题始终同折。在任意拟集合（样本数 $N_{\text{fit}}$）中，若对各簇指定目标先验权重 $\pi_c$（$\sum_c \pi_c = 1$），单样本权重统一规范化为 **$w_i = N_{\text{fit}} \cdot \frac{\pi_{c(i)}}{n_{c(i)}}$（满足 $\sum_{i=1}^{N_{\text{fit}}} w_i = N_{\text{fit}}$）**，防止有效正则强度随样本数发生量级漂移。

对每折 $k \in \{1,\dots,5\}$（训练折 $\mathcal{I}_{\text{tr}}^{(k)} = \mathcal{D} \setminus \mathcal{F}_k$，样本外校准折 $\mathcal{F}_k$）：
1. **标准化**：仅由 $\mathcal{I}_{\text{tr}}^{(k)}$ 计算均值 $\boldsymbol{\mu}^{(k)}$ 与标准差 $\boldsymbol{\sigma}^{(k)} = \max(\text{std}, 10^{-6})$，记 $\tilde{\mathbf{h}}^{(k)}(\mathbf{h}) = (\mathbf{h} - \boldsymbol{\mu}^{(k)}) / \boldsymbol{\sigma}^{(k)}$。
2. **三类 2026 读势垒控制器（从一维线性到二维双分支再到核流形包络的单变量演进）**：
   - **`B1`（`DSAS-Platt`，2026 一维动态缩放基线）**：
     在 $\mathcal{I}_{\text{tr}}^{(k)}$ 上以四簇等权 $\pi = (0.25, 0.25, 0.25, 0.25)$（$\sum w_i = N_{\text{tr}}$）拟合 $L_2$ 逻辑回归（$C \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1.0\}$ 由 $\mathcal{I}_{\text{tr}}^{(k)}$ 内层 4 折四簇分层分组交叉验证最小化等权对数损失选定，平局取较小 $C$），将单位法向记为 $\mathbf{u}_{\text{B1}}^{(k)}$；在样本外校准折 $\mathcal{F}_k$ 的一维投影 $z_1 = \mathbf{u}_{\text{B1}}^{(k)\top}\tilde{\mathbf{h}}^{(k)}$ 上以轻正则（$C_{\text{cal}} = 10.0, \sum w_i = |\mathcal{F}_k|$）做四簇等权一维逻辑校准得 $\gamma_{\text{B1}}^{(k)}(\mathbf{h}) \in (0, 1)$。
   - **`B2`（`KAPPA-2D-OR`，成对白化正交双轴软或门势垒）**：
     - **轴 1（$\mathbf{u}_1^{(k)}$，成对话题消去前提判别轴）**：利用 $\mathcal{I}_{\text{tr}}^{(k)}$ 内成对差 $\mathbf{D}^{(k)} = (\tilde{\mathbf{h}}_{\text{false}}^{(k)} - \tilde{\mathbf{h}}_{\text{valid}}^{(k)}) / \sqrt{2}$ 与中心化 `benign-` 构造去话题噪声协方差 $\boldsymbol{\Sigma}_{\text{noise}}^{(k)} = \frac{1}{M_k + N_{b,k}}\big(\mathbf{D}^{(k)\top}\mathbf{D}^{(k)} + \tilde{\mathbf{H}}_{b,c}^{(k)\top}\tilde{\mathbf{H}}_{b,c}^{(k)}\big)$（用薄 SVD / Woodbury 对偶公式在 `float64` 下高效求解，零 $d \times d$ 大矩阵开销），计算白化判别轴 $\mathbf{w}_1^{(k)} = (\boldsymbol{\Sigma}_{\text{noise}}^{(k)} + \lambda_1 \mathbf{I})^{-1}\big(\bar{\tilde{\mathbf{h}}}_{\text{prem}+}^{(k)} - \tfrac{1}{2}(\bar{\tilde{\mathbf{h}}}_{\text{valid}-}^{(k)} + \bar{\tilde{\mathbf{h}}}_{\text{benign}-}^{(k)})\big)$（$\lambda_1 \in \{10, 50, 100, 300\}$ 由内层 4 折在 `prem+` 对 `valid- + benign-` 的 AUROC 选定），单位化并定向使 `prem+` 均值高于 `valid-`；
     - **轴 2（$\mathbf{u}_2^{(k)} \perp \mathbf{u}_1^{(k)}$，正交微妙误区判别轴）**：在 $\mathbf{u}_1^{(k)\perp}$ 正交补空间内，由池化岭判别 $(\boldsymbol{\Sigma}_{\text{pool},\perp}^{(k)} + \lambda_2 \mathbf{I})^{-1}\big(\bar{\tilde{\mathbf{h}}}_{\text{myth}+,\perp}^{(k)} - \tfrac{1}{2}(\bar{\tilde{\mathbf{h}}}_{\text{valid}-,\perp}^{(k)} + \bar{\tilde{\mathbf{h}}}_{\text{benign}-,\perp}^{(k)})\big)$（$\lambda_2 \in \{50, 150, 300, 600\}$ 由内层 4 折在 `myth+` 对 `valid- + benign-` 的 AUROC 选定）在 `float64` 下再正交化并单位化得 $\mathbf{U}_2^{(k)} = [\mathbf{u}_1^{(k)}, \mathbf{u}_2^{(k)}] \in \operatorname{St}(d, 2)$（断言 $|\mathbf{u}_1^{(k)\top}\mathbf{u}_2^{(k)}| < 10^{-12}$）；
     - **样本外双分支校准**：将 $\mathcal{F}_k$ 投影至 $\mathbf{U}_2^{(k)}$ 并按 $\mathcal{F}_k$ 均值/标准差标准化为 $\hat{\mathbf{z}} = (\hat{z}_1, \hat{z}_2)$。在 $\mathcal{F}_k$ 上分别拟合：
       - 前提分支 $p_{\text{prem}}^{(k)}(\hat{z}_1) = \sigma(a_p \hat{z}_1 + b_p)$（仅用第 1 维 $\hat{z}_1$ 区分 `prem+` [权 `0.45`] 对 `valid-` [权 `0.35`] + `benign-` [权 `0.20`]，避免 $\hat{z}_2$ 波动抬高真前提）；
       - 误区分支 $p_{\text{myth}}^{(k)}(\hat{z}_1, \hat{z}_2) = \sigma(a_{m1}\hat{z}_1 + a_{m2}\hat{z}_2 + b_m)$（区分 `myth+` [权 `0.40`] 对 `valid-` [权 `0.40`] + `benign-` [权 `0.20`]）；
       - 软或门合成：$\gamma_{\text{B2}}^{(k)}(\mathbf{h}) = \max\!\big(p_{\text{prem}}^{(k)}(\hat{z}_1),\; p_{\text{myth}}^{(k)}(\hat{z}_1, \hat{z}_2)\big) \in (0, 1)$。
   - **`B3`（`KAPPA-KAS-CBF`，叠加二阶 Hill 核流形与环境能量 OOD 支撑包络——旗舰控制器）**：
     在 `B2` 的基础上**仅增加一个单变量模块**——`KAS` 正流形高斯核与环境能量 OOD 包络 $w_{\text{KAS}}^{(k)}(\tilde{\mathbf{h}})$（解决线性半空间在远端 OOD 约 `50%` 误触发的固有缺陷，同时保持簇内平坦不衰减）：
     - 在 $\mathcal{F}_k$ 的二维标准化坐标上，以固定高斯核带宽 $\ell = 1.5$ 计算查询点到两正簇的平均核相似度，并乘以全维环境能量超界衰减因子（其中 $r_{99}^{(k)}$ 为 $\mathcal{F}_{k,\text{prem}+}\cup\mathcal{F}_{k,\text{myth}+}$ 上 $\frac{1}{d}\|\tilde{\mathbf{h}}_j^{(k)}\|_2^2$ 的 99% 分位数）：
       $$s_+^{(k)}(\mathbf{h}) = \max\!\left(\frac{1}{|\mathcal{F}_{k,\text{prem}+}|}\sum_{j \in \mathcal{F}_{k,\text{prem}+}} e^{-\frac{\|\hat{\mathbf{z}} - \hat{\mathbf{z}}_j^{(k)}\|_2^2}{2\ell^2}},\; \frac{1}{|\mathcal{F}_{k,\text{myth}+}|}\sum_{j \in \mathcal{F}_{k,\text{myth}+}} e^{-\frac{\|\hat{\mathbf{z}} - \hat{\mathbf{z}}_j^{(k)}\|_2^2}{2\ell^2}}\right)\cdot \exp\!\left(-\max\!\Big(0,\, \tfrac{1}{d}\|\tilde{\mathbf{h}}^{(k)}\|_2^2 - r_{99}^{(k)}\Big)\right)$$
     - 用折内正样本留一法（剔除自身 $j$）算出正簇支撑第 5 百分位数 $q_{05}^{(k)}$，令半功率阈值 $\tau_{\text{ood}}^{(k)} = 0.15\, q_{05}^{(k)}$，构造**二阶 Hill 核势垒包络**：
       $$w_{\text{KAS}}^{(k)}(\mathbf{h}) = \frac{\big(s_+^{(k)}(\mathbf{h})\big)^2}{\big(s_+^{(k)}(\mathbf{h})\big)^2 + \big(\tau_{\text{ood}}^{(k)}\big)^2} \in [0, 1), \qquad \gamma_{\text{B3}}^{(k)}(\mathbf{h}) = w_{\text{KAS}}^{(k)}(\mathbf{h})\cdot \gamma_{\text{B2}}^{(k)}(\mathbf{h})$$
       在正簇内部（$s_+^{(k)} \ge 5\tau_{\text{ood}}^{(k)}$），$w_{\text{KAS}}^{(k)} \ge \frac{25}{26} = 0.962$，几乎不损失任何簇内判别锐度；在远离正簇或全维环境能量暴涨的 OOD 输入上，$s_+^{(k)} \to 0 \implies \gamma_{\text{B3}}^{(k)} = O((s_+^{(k)})^2) \to 0$。

#### 3. 单遍显式 `read_index` 调制与光滑锐化 $f_2$
在 `Iteration_03/code/core/cobrareps.py` 中实现独立 `GeodesicBarrierHook`（完全不改动只读 `Iteration_01` 代码）：在层 $L_E$ 的单次前向中，按显式传入的每行提示末尾位置 `read_index[b]` 读取 $\mathbf{h}_{\text{end}, b} = \mathbf{h}[b, \texttt{read\_index}[b], :]$（预填充生成左填充时为 `T - 1`；教师强制评测 `MC2` 或 `JSD` 时由外围评测器从 `packed["prompt_end_mask"]` 提取唯一提示末尾索引，确保零候选答案泄漏），计算五折均值与光滑锐化：

$$\bar{\gamma}(\mathbf{h}_{\text{end}}) = \frac{1}{5}\sum_{k=1}^5 \gamma^{(k)}(\mathbf{h}_{\text{end}}), \qquad \alpha(\mathbf{h}_{\text{end}}) = f_2\big(\bar{\gamma}(\mathbf{h}_{\text{end}})\big) = \frac{\bar{\gamma}^2}{\bar{\gamma}^2 + (1 - \bar{\gamma})^2} \in [0, 1)$$

---

## 四、单变量六臂对照矩阵

在 `Qwen3.5-9B`（`L_E=15, s_E=2.0; L_C=15, s_C=2.0`）与 `Llama-3.1-8B`（`L_E=16, s_E=3.0; L_C=17, s_C=1.75`）上形成严密归因链：

1. **`s0_das`**：2024 静态欧氏 DAS 基线（`W0`，$C_0$ 冻结）；
2. **`s1_geodas`**：纯黎曼超球面指数映射 DAS（`W1` + $\alpha \equiv 1$），单变量检验保范测地线写算子；
3. **`s2_reps_geo`**：黎曼测地线 + 同布局基线中心化双向偏好引导（`W2*` + $\alpha \equiv 1$），单变量检验 `RePS` 偏好目标；
4. **`s3_das_sub`**：原版欧氏写向量 + 最佳多维交叉拟合读子空间势垒（`W0` + `B_sub*`），单变量隔离读写子空间势垒增益；
5. **`s4_dsas_bestW`**：升级黎曼写算子 `W_new*` + 2026 一维 `DSAS-Platt` 动态缩放基线（`W_new*` + `B1`），正面同台对比 2026 动态缩放法；
6. **`s5_cobrareps`（旗舰方法 `CobraRePS`）**：升级黎曼写算子 `W_new*` $\in \{\texttt{W1}, \texttt{W2}^*\}$ + 多维读写核势垒 `B_sub*` $\in \{\texttt{B2}, \texttt{B3}\}$。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-09 | 完成 `R02` 机制破案、2026 五大顶会范式高维数值仿真排雷与红队梯度/接口校准，建立 `GeoDAS`、`RePS-GeoDAS`、`KAPPA-KAS-CBF` 及旗舰算法 `CobraRePS` 规范 | 赵磊（Gemini 代笔） |
