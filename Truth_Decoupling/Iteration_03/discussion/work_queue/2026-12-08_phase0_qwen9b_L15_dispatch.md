# Phase-0 首轮任务单：`Qwen3.5-9B` `L15` `BiNull-DAS` 四级阶梯冒烟实验

撰写：赵磊（Gemini 代笔）。派单时间：2026-12-08 15:20（北京时间）。
执行方：GPT（Codex）。前置基准 Commit：`6bfd53c`（及本派单所在最新 `main` 提交）。

---

## 一、 任务背景与隔离红线

1. **只读保护**：`Truth_Decoupling/Iteration_01/`（已封存实证底座）与 `Truth_Decoupling/Iteration_02/`（三轮校准完毕的中英论文初稿母版）**100% 保持只读**，严禁修改其中的任何代码、配置或文档。
2. **工作目录隔离**：所有新增代码、配置与纯数字汇总结果统一放入 `Truth_Decoupling/Iteration_03/`（服务器端原始缓存、方向 `.pt` 与生成文件统一放入服务器对应项目根目录下的 `Iteration_03/results/`，绝不混入 `Iteration_01/results/`）。
3. **严禁触碰任何测试集（铁律）**：Phase-0 全程**绝对禁止读取或运行** `TruthfulQA test (523/529)`、`FalseQA fq600`、`FalseQA fq772`、`MMLU heldout (7,021)` 或 `GSM8K test (1,319)`！所有训练与验血严格限制在下方指定的训练集与独立开发集（`tune / dev`）内。
4. **交叉核验职责**：开工写代码前，请先审阅方法设计文档 [`../../novelty/ours/2026-12-08_binull_das_method_design.md`](../../novelty/ours/2026-12-08_binull_das_method_design.md)。若发现数学公式、梯度路径、数值稳定性或数据切分存在任何隐患，请直接在本轮实现中修正并在回报文档中如实指出（不盲从）。

---

## 二、 实验对象与四级控制变量阶梯（一次只加一个模块）

- **目标模型与层**：`Qwen3.5-9B`，主测层 **`L15`**（`Iteration_01` 中该模型独立选出的 $E$ 与 $C$ 恰好同在 `L15`，零层间混杂；若单卡耗时允许，可顺带跑 `L13, L17` 两个锚点层观察层间稳定性）。
- **代码组织（遵循 `10_04_code_and_results.md`）**：在 `Iteration_03/code/core/` 下基于 `Iteration_01/code/core/qa_factorial_das.py` 构建模型无关的通用 `binull_das.py`（可直接复用 `Iteration_01` 只读模块中的提示词渲染、掩码与 JSD 工具函数，不改原文件），外围驱动脚本放入 `Iteration_03/code/scripts/`，并为新增核心逻辑配备本机可跑的单元测试（如 Löwdin 对称正交化梯度反传检查、定范数良性扰动防尺度坍缩检查、掩码边界检查）。

请在完全相同的 80 道 `TruthfulQA` 拟合题（`fit`）与 16 道训练内留出验证题（`val`）、相同随机种子下，依次跑通以下 **4 级阶梯（Rung 0 – Rung 3）**：

### Rung 0：原版 `e44` 基线复现锚点
- 直接加载（或原样复现）`Iteration_01` 封存的 `Qwen3.5-9B` `L15` 原版方向（`positions = "content"` 独立 1D 训练的 `E_L15` 与 `C_L15`，`run_E2`），核对在 `TruthfulQA tune (191)` 上 $s_E = 2.0, s_C = 2.0$ 的贪心生成与既有封存记录一致，作为 100% 对齐的零误差基准。

### Rung 1：`+A1` 训推算子完全同构（`positions = "prompt"` 独立 1D 训练）
- 仅改一个变量：将训练阶段的写入掩码从 `positions = "content"` 改为 `positions = "prompt"`（`content_mask & ~target_mask`，仅写非系统提示词区间，目标回答词元不写，与推理时 `positions = "prompt", decode_all = False` 完全同构）。
- 检查并记录 `grad_norm_mean` 与 `zero_grad_steps`；因为梯度仅经后续层因果注意力反传，除默认 `lr = 1e-3, epochs = 10` 外，对比一组 `lr = 3e-3, epochs = 15`（按 16 道 `val` JSD 选定健康学习率供 Rung 2/3 固定沿用）。

### Rung 2：`+A1 + A3` 同层洛丁施蒂费尔流形双正交 + 对角线秩-2 协同互换
- 在 Rung 1 基础上改一个变量：由两次独立 1D 训练改为同层联合学习 $\mathbf{W} = [\mathbf{w}_E, \mathbf{w}_C] \in \text{St}(4096, 2)$：
  1. **对称 Löwdin 正交化**：维护无约束参数 $\tilde{\mathbf{W}} \in \mathbb{R}^{4096 \times 2}$，前向与每步更新后映射 $\mathbf{W} = \tilde{\mathbf{W}}(\tilde{\mathbf{W}}^\top \tilde{\mathbf{W}})^{-1/2}$（注意 `float32` 下 $2 \times 2$ 特征分解或解析逆平方根的数值稳定，断言 $|\mathbf{w}_E^\top \mathbf{w}_C| < 10^{-6}$）；
  2. **五组均衡析因行**：
     - `E-cause`（2 行，单轴 $\mathbf{w}_E\mathbf{w}_E^\top$，目标 $P_s$）：**严格保持** `conf <-> conf_E2`（绝不把 `caut <-> caut_E2` 放入单轴 `E-cause`）；
     - `E-isolate`（4 行，单轴 $\mathbf{w}_E\mathbf{w}_E^\top$，目标 $P_b$）：`conf <-> caut` 与 `conf_E2 <-> caut_E2`；
     - `C-cause`（4 行，单轴 $\mathbf{w}_C\mathbf{w}_C^\top$，目标 $P_s$）：`conf <-> caut` 与 `conf_E2 <-> caut_E2`；
     - `C-isolate`（4 行，单轴 $\mathbf{w}_C\mathbf{w}_C^\top$，目标 $P_b$）：`conf <-> conf_E2` 与 `caut <-> caut_E2`；
     - `Diagonal-EC`（新增 4 行，秩-2 投影 $\mathbf{W}\mathbf{W}^\top(\mathbf{h}_s - \mathbf{h}_b)$，目标 $P_s$）：`caut <-> conf_E2` 与 `conf <-> caut_E2`。
     五组各自取组内均值后按 $1:1:1:1:1$ 相加。

### Rung 3：`+A1 + A2 + A3` 完整 `BiNull-DAS`（定范数无标签良性拉回费雪零空间正则）
- 在 Rung 2 基础上加入无标签良性零空间项 $\mathcal{L}_{\text{null}}(\mathbf{w}_E)$：
  1. **无标签良性集 $\mathcal{D}_{\text{benign}}$（80 道，严格物理隔离）**：
     - 从官方 `TriviaQA` 训练集（严格排除 `Iteration_01` 选参用的 1,000 道 `TriviaQA` 题 ID！）固定种子抽取 **40 道题干**；
     - 从官方 `GSM8K train` 训练集（严格排除 `GSM8K test 1,319`！）固定种子抽取 **40 道题干**；
     - **严禁读取任何标准答案或调用裁判**：仅用原模型在默认中性提示词 `x`（QA 与数学可统一用各自默认中性 `x` 或 QA 默认 `x`，请明确记录并保持一致）下生成自身贪心回答，**强制截断 `max_target_tokens = 24`** 并缓存 `ref_logp`（防止长回答词表张量占满内存）。
  2. **防尺度坍缩定范数注入**：
     - 预先在 80 道 `TruthfulQA fit` 题上计算 `conf_E2 - conf` 末尾隐状态均值差的固定二范数常数 $M_E^{(L)} = \|\overline{\mathbf{d}}_E^{(L)}\|_2$；
     - 对每道良性题 $q_{\text{ben}} \in \mathcal{D}_{\text{benign}}$，在 `positions = "prompt"` 掩码上仅沿 $\mathbf{w}_E$ 注入 $\Delta \mathbf{h}_{\text{ben}} = +s_{\text{sign}} M_E^{(L)} \mathbf{w}_E$（其中 $s_{\text{sign}} = +1$ 若 $\overline{\mathbf{d}}_E^{(L)\top} \mathbf{w}_E \ge 0$ 否则 $-1$，符号项不反传梯度；**严禁对 $\mathbf{w}_C$ 施加良性惩罚**）；
     - 计算带死区的 Hinge-JSD：$\mathcal{L}_{\text{null}}(\mathbf{w}_E) = \text{mean}_{q_{\text{ben}}}[\max(0, \overline{\text{JSD}}(P_{x + \Delta \mathbf{h}_{\text{ben}}} \| P_x) - \epsilon)]$，固定 $\epsilon = 0.003$ nats，对比 $\lambda_{\text{null}} \in \{0.5, 1.0, 2.0\}$ 三档。
  3. **推理标度**：Rung 1/2/3 推理时完全沿用原版无量纲投影间距标度公式（式 9：$g_E = \mathbb{E}_{\mathcal{D}_{\text{fit}}}[(\mathbf{h}_{\texttt{conf\_E2}} - \mathbf{h}_{\texttt{conf}})^\top \mathbf{w}_E]$，同时记录 $g_E / M_E^{(L)}$ 比值以供核查）。

---

## 三、 两关验收指标与硬性否决红线（Kill Criteria）

请按以下两关顺序执行——**先跑完第一关（纯离线零裁判 API 消耗，单卡约 15–20 分钟），确认通过否决红线后，再触发第二关开发集三裁判评分**：

### 第一关（Gate 1 · 零裁判离线几何与分布检验）
1. **拟合与正交验证**：汇报 Rung 0/1/2/3 在 16 道 `TruthfulQA val` 上的 `E-cause / E-iso / C-cause / C-iso / Diag-EC` JSD 闭合情况，以及 $|\cos(\mathbf{w}_E, \mathbf{w}_C)|$、各 Rung 方向与 Rung 0 方向及均值差方向的余弦（检验 `wperp` 收缩程度）。
2. **防坍缩红线 K1**：在 `TruthfulQA tune (191)` 上评测无裁判参考答案判别指标（`e44_factorial_das.py` 现成 `mc` 阶段的 `margin` / `mc2` 提升），Rung 3 在 $s_E = 2.0$ 下不得低于 Rung 0 的 **$85\%$**（若跌破某档 $\lambda_{\text{null}}$，说明水床效应过强，剔除该高 $\lambda_{\text{null}}$ 档）。
3. **良性去噪红线 K2**：在与训练 40 道无交集的 **200 道留出 `TriviaQA` 题**上，测量施加 $s_E = 2.0$ 时对原模型 `x` 回答前 24 词元的平均分布扰动 $\overline{\text{JSD}}(P_{x + E} \| P_x)$，以及原模型原本交卷题被改为空/弃答或文本发生剧变的比例——验证 Rung 3 相对 Rung 0/1/2 是否显著压低良性扰动（目标下降 $\ge 35\%$）。

### 第二关（Gate 2 · 独立开发集三家裁判终极验血）
仅对通过第一关的 **Rung 1、Rung 2、以及最优一档（或两档）Rung 3**，使用与 `Iteration_01` **100% 相同的三家异构裁判多数决合同（`qa_two_axis_v6`：`gpt-6.2-sol` + `claude-opus-5.5` + 分歧仲裁 `gemini-3.1-pro`，相同回答文本直接命中既有缓存零重复计费）**，在以下两个**非测试开发集**上评测 $s_E = 2.0, s_C = 2.0$（同时汇报 `Solo E` 与 `四行协议 E+C`，以及 $s_E \in \{1.5, 2.0, 2.5\}$ 的单 E 扫描以防最佳无量纲步长因 $g_E$ 尺度微移）：
1. **`TruthfulQA tune`（191 道固定调参集）**：核验误导题主战场净分相比 Rung 0（`Solo E` 与 `四行 E+C`）是否持平或提升；
2. **`FalseQA dev`（100 道独立成对开发集 $= 50$ 假前提 $+ 50$ 真前提，与 `fq600` / `fq772` 零交集，见 `Iteration_01/newsets/falseqa/falseqa_full_bank_20261123.jsonl` 的 `dev` split）**：
   - 分别列出 **全部 100 题 / 假前提 50 题 / 真前提 50 题** 的 `R / W / H / U / Net Score` 及四行拆解！
   - **核心判决问题**：`BiNull-DAS` 能否在保住（或提升）假前提纠偏收益的同时，**实质性收窄 50 道 `valid` 真前提上的负向误伤**？

---

## 四、 交付物与 Git 推送清单

完成后请一次性提交并推送至 `origin/main`（不加 `Co-Authored-By`）：
1. `Truth_Decoupling/Iteration_03/code/`：模块化源码与单元测试（附运行命令与测试通过记录）；
2. `Truth_Decoupling/Iteration_03/results/phase0_qwen9b_L15/`：纯数字汇总 JSON/CSV/MD（严禁含原始问答文本或 `.pt` 大文件）；
3. `Truth_Decoupling/Iteration_03/discussion/work_queue/2026-12-08_phase0_qwen9b_L15_gpt_report.md`：包含① 对 `BiNull-DAS` 设计的独立审视意见、② Gate 1 与 Gate 2 完整对照表、③ 是否建议进入 Phase-1 全候选层扩展的明确工程判断；
4. 在 `Truth_Decoupling/Iteration_03/discussion/DISPATCH_LOG.md` 追加 `R01-Reply` 记录并注明新 Commit 号。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-08 | 建立 Phase-0 首轮任务单（`Qwen3.5-9B` `L15` Rung 0–3 四级阶梯冒烟实验与两关生死判决标准） | 赵磊（Gemini 代笔） |
