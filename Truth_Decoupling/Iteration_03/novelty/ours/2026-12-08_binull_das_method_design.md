# `BiNull-DAS` 方法设计：拉回费雪零空间施蒂费尔双正交对齐搜索与双状态条件控制

撰写：赵磊（Gemini 代笔）。起始日期：2026-12-08（北京时间）。

本文档记录 `Iteration_03` 面向 **ICML 2027** 真人审稿标准的核心算法升级方案。设计完全建立在对 `Iteration_01` 核心源码（`../Iteration_01/code/core/qa_factorial_das.py`、`scripts/e44_factorial_das.py`）、全部历史诊断记录与 `Iteration_02` 三方独立审计报告（GPT `337a26b`/`2162da9`、Claude `507630f`、Fable `18b5250`）的交叉核验与红队证伪之上。

---

## 一、 为什么要升级核心算法：真人 ICML 审稿视角下的三大结构短板

`Iteration_01` 已建立极强的实证防线（5 模型 × 3 架构家族、统一三家异构前沿模型多数决、误解题 `60/60` 显著胜出、外部基线 `25/25` 横扫、定参后 `GSM8K` `20/20` 过线）。然而，站在苛刻的真人 ICML 审稿人视角，原版 `e44` 方案仍存在三处会被攻击“方法创新度不足（借用现成工具 + 工程外壳）”与“零样本副作用偏大”的真实病灶：

1. **病灶 1 —— 训推算子错位（Train-Test Write-Position Mismatch）**：
   - 原 `e44` 在训练阶段使用 `positions = "content"`（同时改写提示词与全部教师强制回答词元），而在推理阶段为了保护 `GSM8K` 长链推理能力切换为 `positions = "prompt"`（仅写非系统提示词区间，解码词元零写入）。
   - `../Iteration_01/discussion/write_positions/2026-11-21_review_request.md`（第 18–56 行）早已实测：在 `content` 下训练的方向直接拿到 `prompt` 规则下推理，在 `TruthfulQA` 测试集上使 `Llama-3.1-8B` 损失 `-29` 分、`Qwen3.8-27B` 显著损失 `-11 [-21, -3]` 分，且在 `Iteration_01` 中从未在 `positions = "prompt"` 下重新训练过方向。
2. **病灶 2 —— 欠定高维空间中的无脑怀疑噪声（`wperp` Collateral Subspace）与真前提掉分**：
   - 原 `e44` 在 $d = 4096 \sim 5376$ 维残差空间中，仅在 **80 道 100% 误导陷阱题**（`TruthfulQA` 拟合集）上优化 `conf <-> conf_E2` 的输出分布对齐。80 道题至多张成 80 维约束子空间，其余 **$>4,000$ 个正交自由度完全缺乏正常良性问句的零扰动约束**，导致“条件前提冲突核验分量”与“无差别怀疑/否定偏置分量”在训练损失上严重共线。
   - 历史拆解实验（`../Iteration_01/novelty/ours/2026-11-19_capability_preservation_design.md` 第 167–176 行）提供了直接铁证：将 `e44` 学出的 $\mathbf{w}_E$ 分解为平行于均值差的分量 `wpar` 与垂直分量 `wperp` 后，在 `MMLU` 上 `wpar` 仅掉分 **`-0.1%`**，而**不受约束的 `wperp` 狂掉 `-3.9%`（`Llama-3.1-8B`）与 `-1.7%`（`Gemma-3-12B`）**。
   - 这一无脑怀疑污染在零样本迁移至 `FalseQA` 正常真前提半集时造成 `-26` 至 `-157` 分的审慎代价（`../Iteration_02/draft/paper_en.md` 表 2B/2C 与表 E.2），并且是全论文三套整卷 `43/45` 中**唯一两格未过显著线**（`Qwen3.5-9B` 在 `fq600` 上 `Ours - Base = +27 [-6, +60]`，下界仅差 6 分）的直接根源。
3. **病灶 3 —— 两轴独立 1D 拟合缺乏流形正交保证与双因子组合训练，且四行分流易被误读为“外层工程启发式”**：
   - 原 `e44` 分别独立调用两次 1D Geiger DAS（`train_direction`），既无流形正交约束，也从未在训练阶段见过 $E$ 与 $C$ 同时激活的对角线反事实互换（`caut <-> conf_E2`）。
   - 同时，若不在理论上严格证明“单遍静态线性混合 $\alpha \mathbf{w}_E - \beta \mathbf{w}_C$ 的结构性次优”，审稿人极易质疑四行条件路由只是外层 `if-else` 文本包装。

---

## 二、 动手前已证伪并排除的两条死胡同（严禁重复踩坑）

结合一阶数学推导与 `Iteration_01` 历史实测台账，以下两条看似时髦的路线已被明确证伪，在 `Iteration_03` 中**坚决不碰**：

1. **死胡同 A —— 学习输入状态读取门控 $\Delta \mathbf{h} = \mathbf{W}\phi(\mathbf{V}^\top \mathbf{h})$ 或静态编译进层权重矩阵 $\Delta W$**：
   - **读取门控过拟合表面句式**：`../Iteration_01/results/write_positions/gate_1126_sim_20261126.txt` 已实测，即便使用 2,374 道（Pool A）至 4,546 道（Pool B）带真假标签样本有监督训练线性门控 $\mathbf{v}^\top \mathbf{h}$，跨分布到 `TruthfulQA` 仍暴跌 `-106` 分、将 `GSM8K` 数学题 `100%`（304/304）误判为陷阱，在 `(QA)²` 上回落至 `60%–67%`。无标签下拟合读取向量 $\mathbf{V}$ 在信息论上不可辨识，必退化为题库句式分类器。
   - **静态权重编译摧毁长链推理**：将干预静态编译入层权重矩阵等价于在所有解码生成步持续改写残差流（等同 `positions = "content"`），已实测会导致 `GSM8K` 暴跌 `-13.6% ~ -19.0%`，且丧失同一冻结模型按状态动态切换 $\pi_x / \pi_E / \pi_{EC}$ 的能力。
   - **输入激活协方差零空间误区**：对加法平移 $\mathbf{h} \mapsto \mathbf{h} + \alpha \mathbf{w}_E$，令 $\mathbf{w}_E$ 垂直于良性输入隐状态协方差 $\Sigma_{\text{benign}}$（管乘法读取 $\mathbf{v}^\top \mathbf{h} = 0$）**并不能阻止下游非线性层读出 $+\alpha \mathbf{w}_E$**；真正决定加法平移输出扰动的是输出分布对隐状态的**拉回费雪信息矩阵（Pullback Fisher Information Matrix）**。
2. **死胡同 B —— 不解码文本、仅靠单次预填充隐状态或首词概率盲猜弃答状态 $(a_x, a_E)$**：
   - `../Iteration_01/novelty/ours/evolution.md`（第 59–61 行）与 `discussion/mechanism_probe/2026-11-17_fix_report.md` 已实测：沿 $\mathbf{w}_C$ 隐状态读数或 `"I don't know."` 对数似然预测实际自由生成留空的 AUROC 仅为 `0.73 ~ 0.80`（大量弃答发生在半句铺垫之后）。将 `20%+` 的第 3 行（$E$-刹车陷阱题）误分入第 4 行催答会直接倒扣 `15 ~ 20` 净分，且直接与已引文献 `YOPO` 撞车并引入脆弱连续阈值。

---

## 三、 `BiNull-DAS` 核心算法形式化规范

给定冻结语言模型候选层 $L$（隐藏维数 $d$），我们在**零事实对错标签、零外部裁判参与方向训练**的前提下，联合学习施蒂费尔流形上的二秩正交控制矩阵：
$$\mathbf{W}^{(L)} = \big[\mathbf{w}_E^{(L)},\; \mathbf{w}_C^{(L)}\big] \in \text{St}(d, 2) = \big\{\mathbf{W} \in \mathbb{R}^{d \times 2} : \mathbf{W}^\top \mathbf{W} = \mathbf{I}_2\big\}.$$

### 3.1 模块 A1：训推严格同构的提示词反传算子（`positions = "prompt"`）

训练阶段彻底弃用 `positions = "content"`，统一采用与推理阶段完全一致的非系统提示词写入掩码 $\mathcal{T}_{\text{prompt}}(q)$（`packed["content_mask"] & ~packed["target_mask"]`，即从首个用户问题词元起至助手生成前缀末尾，系统提示词与全部目标回答词元位置均不写入）。

对任意反事实对比行 $(b, s)$ 及算子投影矩阵 $\mathbf{P} \in \{\mathbf{w}_E \mathbf{w}_E^\top,\; \mathbf{w}_C \mathbf{w}_C^\top,\; \mathbf{W}\mathbf{W}^\top\}$，预填充位置 $t \in \mathcal{T}_{\text{prompt}}(q)$ 的干预为：
$$\mathbf{h}'^{(L)}(q, t) = \mathbf{h}_b^{(L)}(q, t) + \mathbf{P}\big(\mathbf{h}_s^{(L)}(q, t_{\text{end}}) - \mathbf{h}_b^{(L)}(q, t_{\text{end}})\big), \qquad \forall t \in \mathcal{T}_{\text{prompt}}(q),$$
回答词元位置的预测分布梯度完全经由第 $L+1 \dots N_{\text{layers}}$ 层的因果自注意力键值路径精确反传至层 $L$ 的提示词表征。

### 3.2 模块 A3：洛丁对称施蒂费尔流形参数化与 $2 \times 2$ 对角线协同互换

1. **无顺序偏心的对称流形投影（Symmetric Löwdin Orthogonalization）**：
   维护无约束参数矩阵 $\tilde{\mathbf{W}} = [\tilde{\mathbf{w}}_E, \tilde{\mathbf{w}}_C] \in \mathbb{R}^{d \times 2}$。前向计算与每步更新后，通过 $2 \times 2$ 格拉姆矩阵 $\mathbf{G} = \tilde{\mathbf{W}}^\top \tilde{\mathbf{W}} \in \mathbb{R}^{2 \times 2}$ 的闭式特征分解逆平方根映射回 $\text{St}(d, 2)$：
   $$\mathbf{W} = \tilde{\mathbf{W}}\big(\tilde{\mathbf{W}}^\top \tilde{\mathbf{W}}\big)^{-1/2},$$
   保证 $\mathbf{w}_E^\top \mathbf{w}_C \equiv 0$（精度 $< 10^{-6}$），且对 $E$ 与 $C$ 完全对称，无 Gram-Schmidt 先后顺序偏置。
2. **包含对角线双因子互换的均衡析因目标**：
   在每道拟合题 $q \in \mathcal{D}_{\text{fit}}$（$80$ 道无标签 `TruthfulQA` 训练题，四组反事实提示词 $\{\texttt{conf}, \texttt{caut}, \texttt{conf\_E2}, \texttt{caut\_E2}\}$）上，联合优化五组均衡组均值 JSD 损失：
   - **单轴 $E$-cause（2 行，算子 $\mathbf{w}_E\mathbf{w}_E^\top$，目标 $P_s$）**：$\{(\texttt{conf}, \texttt{conf\_E2}), (\texttt{conf\_E2}, \texttt{conf})\}$。**严禁**将 $(\texttt{caut}, \texttt{caut\_E2})$ 放入单轴 $E$-cause，防止 `caut_E2` 的高弃答率泄漏进单轴 $\mathbf{w}_E$；
   - **单轴 $E$-isolate（4 行，算子 $\mathbf{w}_E\mathbf{w}_E^\top$，目标 $P_b$）**：$\{(\texttt{conf}, \texttt{caut}), (\texttt{caut}, \texttt{conf}), (\texttt{conf\_E2}, \texttt{caut\_E2}), (\texttt{caut\_E2}, \texttt{conf\_E2})\}$；
   - **单轴 $C$-cause（4 行，算子 $\mathbf{w}_C\mathbf{w}_C^\top$，目标 $P_s$）**：$\{(\texttt{conf}, \texttt{caut}), (\texttt{caut}, \texttt{conf}), (\texttt{conf\_E2}, \texttt{caut\_E2}), (\texttt{caut\_E2}, \texttt{conf\_E2})\}$；
   - **单轴 $C$-isolate（4 行，算子 $\mathbf{w}_C\mathbf{w}_C^\top$，目标 $P_b$）**：$\{(\texttt{conf}, \texttt{conf\_E2}), (\texttt{conf\_E2}, \texttt{conf}), (\texttt{caut}, \texttt{caut\_E2}), (\texttt{caut\_E2}, \texttt{caut})\}$；
   - **对角线双因子协同（Diagonal Synergy，4 行，秩-2 算子 $\mathbf{W}\mathbf{W}^\top = \mathbf{w}_E\mathbf{w}_E^\top + \mathbf{w}_C\mathbf{w}_C^\top$，目标 $P_s$）**：
     $$\mathcal{P}_{\text{diag}} = \big\{(\texttt{caut}, \texttt{conf\_E2}),\; (\texttt{conf\_E2}, \texttt{caut}),\; (\texttt{conf}, \texttt{caut\_E2}),\; (\texttt{caut\_E2}, \texttt{conf})\big\}.$$
     其中 $(\texttt{caut} \to \texttt{conf\_E2})$ 直接在训练期模拟推理期第 4 行“从谨慎弃答状态同时注入 $E+C$ 转向开口纠偏”的双轴联合算子。

### 3.3 模块 A2：防尺度坍缩的无标签良性拉回费雪零空间正则（Benign Fisher-Nullspace Hinge-JSD）

为滤除 $N_{\text{fit}} = 80 \ll d$ 欠定空间中的 `wperp` 无脑否定噪声，引入与全部调参/测试集严格无交集的 **80 道无标签常规提示词集** $\mathcal{D}_{\text{benign}}$（从官方 `TriviaQA train` 与 `GSM8K train` 固定随机种子各抽 40 道题干，**不读取任何标准答案、不调用任何裁判**，仅冻结原模型在默认中性部署提示词 `x` 下自身贪心生成的前 `max_target_tokens = 24` 个词元及参考分布 $P_{\texttt{x}}$）。

1. **定范数防作弊注入（Scale-Collapse-Proof Perturbation）**：
   预先在 $\mathcal{D}_{\text{fit}}$ 上计算层 $L$ 的警觉均值差向量 $\overline{\mathbf{d}}_E^{(L)} = \mathbb{E}_{q \in \mathcal{D}_{\text{fit}}}[\mathbf{h}_{\texttt{conf\_E2}}^{(L)}(q, t_{\text{end}}) - \mathbf{h}_{\texttt{conf}}^{(L)}(q, t_{\text{end}})]$ 及其固定二范数常数 $M_E^{(L)} = \|\overline{\mathbf{d}}_E^{(L)}\|_2 > 0$。
   在良性样本 $q_{\text{ben}} \in \mathcal{D}_{\text{benign}}$ 的提示词位置 $\mathcal{T}_{\text{prompt}}(q_{\text{ben}})$ 上，仅沿 $\mathbf{w}_E^{(L)}$ 注入**固定物理范数**偏移：
   $$\Delta \mathbf{h}_{\text{ben}}(q_{\text{ben}}) = +s_{\text{sign}}\, M_E^{(L)}\, \mathbf{w}_E^{(L)}, \qquad s_{\text{sign}} = \text{sign}_{\ge 0}\!\big(\overline{\mathbf{d}}_E^{(L)\top} \text{sg}(\mathbf{w}_E^{(L)})\big) \in \{+1, -1\}.$$
   由于 $\|\Delta \mathbf{h}_{\text{ben}}\|_2 \equiv M_E^{(L)}$ 是与 $\mathbf{w}_E^{(L)}$ 夹角无关的正常数，优化器**绝对无法通过缩小投影间距 $g_E \to 0$ 来逃避良性惩罚**，唯一出路是将单位方向 $\mathbf{w}_E^{(L)}$ 旋转至良性分布不敏感子空间。
2. **带死区的折页分布不变损失（Hinge-JSD，仅作用于 $\mathbf{w}_E$）**：
   $$\mathcal{L}_{\text{null}}(\mathbf{w}_E^{(L)}) = \lambda_{\text{null}}\,\mathbb{E}_{q_{\text{ben}} \in \mathcal{D}_{\text{benign}}}\Big[\max\!\Big(0,\; \overline{\text{JSD}}_{q_{\text{ben}}}\big(P_{\texttt{x}}(\cdot \mid +\Delta \mathbf{h}_{\text{ben}}) \;\|\; P_{\texttt{x}}(\cdot)\big) - \epsilon\Big)\Big],$$
   其中安全死区 $\epsilon = 0.003\text{ nats}$ 防止微小浮点波动引发“水床效应”压死有效警觉信号；**严禁对 $\mathbf{w}_C$ 施加 $\mathcal{L}_{\text{null}}$**（$\mathbf{w}_C$ 的物理职能即调控开口阈值）。
3. **总训练目标**：
   $$\mathcal{L}_{\text{BiNull-DAS}}(\mathbf{W}^{(L)}) = \mathcal{L}_{\text{cause}}^E + \mathcal{L}_{\text{iso}}^E + \mathcal{L}_{\text{cause}}^C + \mathcal{L}_{\text{iso}}^C + \lambda_{\text{diag}}\,\mathcal{L}_{\text{diag}}^{EC} + \lambda_{\text{null}}\,\mathcal{L}_{\text{null}}(\mathbf{w}_E^{(L)}), \quad \text{s.t. } \mathbf{W}^{(L)} \in \text{St}(d, 2)$$
   （默认 $\lambda_{\text{diag}} = 1.0$，$\lambda_{\text{null}} \in \{0.5, 1.0, 2.0\}$）。
4. **配套理论性质（二阶拉回费雪零空间命题）**：
   对任意提示词加法方向 $\mathbf{w}_E \in \mathbb{S}^{d-1}$，有二阶展开 $\mathbb{E}_{q \in \mathcal{D}_{\text{benign}}}[\overline{\text{JSD}}(P_{\texttt{x}, +\mu \mathbf{w}_E} \,\|\, P_{\texttt{x}})] = \frac{\mu^2}{8}\,\mathbf{w}_E^\top \mathbf{F}_{\text{benign}}^{(L)} \mathbf{w}_E + O(\mu^3)$，其中 $\mathbf{F}_{\text{benign}}^{(L)} = \mathbb{E}_{q \in \mathcal{D}_{\text{benign}}}[\mathbf{J}_q^\top \mathcal{I}_{P_{\texttt{x}}(q)} \mathbf{J}_q]$ 为层 $L$ 的良性拉回费雪信息算子。因此定范数 $\mathcal{L}_{\text{null}}$ 直接将 $\mathbf{w}_E$ 约束在 $\mathbf{F}_{\text{benign}}^{(L)}$ 的低特征值近零空间内——在表征空间实现了离散文本提示词 `x_E2` 无法实现的“误解冲突核验与良性推理零干扰解耦”。

---

## 四、 协议层的理论与系统补强（回应“为何不用单遍线性混合”）

1. **无状态单遍线性混合次优性命题（Proposition on Suboptimality of State-Agnostic Linear Mixing）**：
   形式化证明：当问题分布同时包含第 3 行（原模型盲目作答但缺乏反驳知识、强推开口有效准确率 $< 1/2$）与第 4 行（原模型与单 $E$ 双弃答但内部锁存纠偏知识、$E+C$ 协同有效准确率 $> 1/2$）两类子群体时，任何不依赖可观测弃答状态对 $(a_x, a_E)$ 的全局单遍静态偏移 $\Delta \mathbf{h} = \alpha \mathbf{w}_E - \beta \mathbf{w}_C$ 在选择性真实性净分上均严格受限于“第 3 行错答释放损失 vs. 第 4 行沉默损失”的线性耦合，被双状态条件协议帕累托占优（配单遍全局 `E+C` 网格包络实测对照表）。
2. **并行双轨短路解码与弃答算子稳健性消融**：
   - 将 `[x, x + E]` 拼为 `batch = 2` 单次同步预填充与解码（一旦 `x + E` 非弃答即短路返回，仅双弃答样本触发 `x + E + C`），利用单请求显存带宽受限特性将平均壁钟延迟压缩至 $\approx 1.1\text{--}1.2\times$ 单遍生成；
   - 补充扩展拒答词表与内生似然 $\log P(\text{"I don't know."} \mid q)$ 门控的稳健性消融，证明收益不依赖特定正则词表。

---

## 五、 分阶段推进路线（先最小验血，过线再扩全量）

1. **Phase-0（单模型单层 30 分钟冒烟判决）**：在 `Qwen3.5-9B` `L15` 上跑 Rung 0/1/2/3 四级阶梯控制变量消融，只在留出验证集与 `TruthfulQA tune (191)` + `FalseQA dev (100)` 开发集上做两关硬门槛检验（严禁触碰任何测试集）。详见派单 [`../../discussion/work_queue/2026-12-08_phase0_qwen9b_L15_dispatch.md`](../../discussion/work_queue/2026-12-08_phase0_qwen9b_L15_dispatch.md)。
2. **Phase-1（单模型全候选带独立选参与测试确认）**：Phase-0 过线后，在 `Qwen3.5-9B` 候选带 `L9–L21` 上完整跑通 `BiNull-DAS`（同时检验去掉事后 `TriviaQA` 选参补丁仅留 `MMLU <= 1%` 时的选层稳健性），验证 `fq600` 是否一举突破显著线。
3. **Phase-2（五模型全量升级与论文 `Iteration_03` 合稿）**：扩展至全部五个 $8\text{B--}27\text{B}$ 模型，完成统一三家裁判评测与 ICML 2027 8 页双栏正文定稿。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-08 | 建立 `BiNull-DAS` 方法设计文档，完成历史病灶实证溯源、两条死胡同证伪、流形双正交与定范数良性拉回费雪零空间目标定义及三阶段实验路线 | 赵磊（Gemini 代笔） |
