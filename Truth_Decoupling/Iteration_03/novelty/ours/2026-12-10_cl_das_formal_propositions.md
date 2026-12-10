# R05 形式化理论命题与构造性证明：闭环分布式对齐搜索（`CL-DAS`）三项性质

Formal Propositions and Constructive Proofs for Closed-Loop Distributed Alignment Search

撰写：赵磊（Claude 代笔，独立审计视角）。日期：2026-12-10（北京时间）。

配套方法规范：[`2026-12-10_r05_closed_loop_das_design.md`](./2026-12-10_r05_closed_loop_das_design.md) §2.3。
实现文件：[`cl_das.py`](../../code/core/cl_das.py)、[`r05_eval.py`](../../code/scripts/r05_eval.py)、[`r05_controllers.py`](../../code/scripts/r05_controllers.py)。
机器校验单测：[`test_r05_cl_das.py`](../../code/tests/test_r05_cl_das.py)、[`test_r05_equivalence_and_pooling.py`](../../code/tests/test_r05_equivalence_and_pooling.py)。

---

## 零、 符号约定与全局前提（Notation and Global Assumptions）

本节一次性声明三个命题共用的前提。**凡命题证明中出现"由前提 A$k$"，均指本节条目**。每条前提都标注其在代码中的强制点（enforcement site），凡代码未强制者明确标为"外部假设"。

设冻结自回归语言模型 $\mathcal{M}$ 的词表为 $\mathcal{V}$，$|\mathcal{V}| = V$，隐状态宽度为 $d$，被干预层为 $L$。

| 符号 | 含义 |
|---|---|
| $x = (x_1, \dots, x_T) \in \mathcal{V}^T$ | 完整提示词元序列（含聊天模板、系统提示段、用户角色头与题干内容） |
| $c \in \{0, 1, \dots, T-1\}$ | 题干内容起始位置 `content_start` |
| $m \in \{0,1\}^T$ | 写入位置掩码，$m_t = \mathbb{1}[t \ge c]$ |
| $\mathbf{w} \in \mathbb{S}^{d-1}$ | 单位写向量（$\|\mathbf{w}\|_2 = 1$） |
| $s \in \mathbb{R}$ | 冻结基础物理步长（代码中 `amount = a.sE * env["e"]["gap"]`） |
| $\alpha \in \{0, 1\}$ | 闭环增益 |
| $\mathbf{h}_{L,t} \in \mathbb{R}^d$ | 第 $L$ 层、位置 $t$ 的残差流状态 |
| $y_1^{(0)}, y_1^{(1)} \in \mathcal{V}$ | 无干预 / 满剂量试探的首词 |
| $\mathcal{R} \subset \mathcal{V}$ | 自发现前提反驳算子集合（见 §3.1） |

**全局前提**：

- **A1（权重冻结与求值模式）**：$\mathcal{M}$ 的全部参数在整个推理期不变，且处于 `eval()` 模式，所有 `nn.Dropout` 与 `nn.BatchNorm` 处于确定性分支。
  *强制点*：[`r05_runtime.py`](../../code/scripts/r05_runtime.py) `bundle.model.eval()` 与 `parameter.requires_grad_(False)` 循环；前向期 `torch.no_grad()`。
- **A2（贪心解码）**：生成采用 $y_{k+1} = \arg\max_{v \in \mathcal{V}} \ell_k(v)$ 的确定性贪心解码，`do_sample=False`，无束搜索（$\text{num\_beams} = 1$）、无 `top-k`/`top-p` 截断、重复惩罚为 $1.0$。
  *强制点（部分，且不在本仓库内）*：`greedy_generate` 显式传入 `do_sample=False`。**但该函数位于 `core/model_io.py`，而本仓库 `Iteration_03/code/core/` 下只有 `arc_das.py`、`binull_das.py`、`cl_das.py`、`cobrareps.py`、`mac_das.py`——`model_io.py` 由 `--legacy-code` 从冻结的 sha 锚定树解析**。故 A2 的任何部分在本仓库内都**不可直接核验**，论文的可复现性声明必须同时给出该冻结树的 sha。
  **外部假设（必须在论文中声明）**：$\text{num\_beams} = 1$ 与 $\text{repetition\_penalty} = 1.0$ 并非由本仓库代码显式断言，而是继承自检查点随附的 `generation_config.json` 默认值。$\text{temperature}$ 与 $\text{top\_p}$ 在 `do_sample=False` 下被 `transformers` 忽略，故即便检查点声明非平凡取值亦为惰性参数。**论文正文应以"贪心解码（`do_sample=False`，$\text{num\_beams}=1$）"直述该配置，而不应声称代码对后者有断言**。
- **A3（写入仅限预填充）**：写算子只在首次前向（预填充）生效，此后每一步解码均原样返回。
  *强制点*：[`cl_das.py`](../../code/core/cl_das.py) `self.calls += 1; if self.calls != 1: return output`；加上 [`r05_eval.py`](../../code/scripts/r05_eval.py) 的 `if h_e.applied != 1: raise RuntimeError("Write hook did not apply exactly once")`。
  *首次调用必为预填充（须附 $T \ge 2$ 假设）*：形状断言 `hidden.shape[:2] != self.mask.shape` 会在首次调用为解码步（$[B, 1]$）且 $T \ge 2$ 时抛错，故不存在"静默写在解码步"的分支。**边界例外**：当提示长度 $T = 1$ 时，解码步的 $[B, 1]$ 与掩码形状 $[B, 1]$ **相符**，该断言不触发；而 `resolve_prefix` 只拒绝空前缀（`if not prefix_tuple`），长度 $1$ 是允许的。真实提示含聊天模板与系统提示段，$T \ge 2$ 必然成立，故此例外在实践中不可达——但它是**假设而非定理**，应如此声明。
  *另一项必须澄清的计数语义*：`self.applied += 1` 位于 `if not bool(active.any()): return output` **之前**，因此 `applied == 1` 的真实含义是"首次调用的函数体已执行"，**而非"确实发生了写入"**。零写入量时 `applied` 同样为 $1$ 而 `prefill["active_positions"]` 为 $0$。这对命题 2 无害（该路径本就要求不写入），但意味着阶段 B 的 `if probe_hook.applied != 1` **无法区分真实探针写入与静默空转**：若 `amount` 为 $0$，探针不写入任何位置，必然得到 $y_1^{(1)} = y_1^{(0)}$，否决机制被永久禁用且**不报错**。**可断言写入确实发生的正确不变式是 `prefill["active_positions"]` 之和为正**（注：R05 实跑双模型 `amount` 分别为 `3.1200` 与 `4.3083` 恒正，且为保持已通过独立复核 `5c4799a` 的 44 份源码与产物 SHA-256 指纹锁不变，R05 的 `cl_das.py` 保持冻结；后续盲测扩展套件在阶段 B 入口直接强制校验 `sum(prefill["active_positions"]) > 0`）。
- **A4（前向确定性）**：给定固定批次构成（batch composition）与固定填充布局（padding layout），前向映射 $x \mapsto \ell$ 为确定性函数。
  **边界说明（不可省略）**：代码**未**调用 `torch.use_deterministic_algorithms(True)`，亦未设置 `cudnn.deterministic`。因此 A4 仅在"同一批次构成、同一填充布局"下成立；**跨批大小或跨填充布局的逐比特可复现性不成立**，这是 `BF16` 加法非结合性与 CUDA 归约核不确定性的直接后果。代码自身亦承认此敏感性（[`r03_eval.py`](../../code/scripts/r03_eval.py) 的 `stable_tf_run`：*"Keep numeric prefix states invariant across BF16 candidate-tail layouts"*）。命题 1 与命题 3 均**只**依赖 A4 的固定布局版本；命题 2 完全不依赖 A4。
- **A5（唯一写算子形态）**：写入为严格一秩欧氏加法 $\mathbf{h}_{L,t} \mapsto \mathbf{h}_{L,t} + m_t \alpha s \mathbf{w}$，且 `write != "add"` 在构造期即被拒绝。
  *强制点*：`if write != "add": raise ValueError("CL-DAS requires rank-1 Euclidean addition")`。

---

## 一、 命题 1：贪心解码首词分叉刻画

### Proposition 1 (Greedy First-Token Bifurcation Characterization)

#### 1.1 中文陈述

在前提 A1–A5 下，固定提示 $x$、固定批次构成与填充布局，令无干预贪心生成序列为 $\mathbf{y}^{(0)} = (y_1^{(0)}, \dots, y_{T_{\max}}^{(0)})$，满剂量（$\alpha = 1$）干预下的贪心生成序列为 $\mathbf{y}^{(1)} = (y_1^{(1)}, \dots, y_{T_{\max}}^{(1)})$。则对任意 $T_{\max} \ge 1$：

1. **（分叉的充分条件）** 若 $y_1^{(1)} \ne y_1^{(0)}$，则 $\mathbf{y}^{(1)} \ne \mathbf{y}^{(0)}$。
2. **（分叉的必要条件不成立 · 反例存在性）** 存在模型、提示与写向量的实例，使 $y_1^{(1)} = y_1^{(0)}$ 但 $\mathbf{y}^{(1)} \ne \mathbf{y}^{(0)}$。故首词翻转**不是**轨迹分叉的必要条件。
3. **（首词即完整充要可观测量——仅在 KV 重算约定下）** 若在生成每一步均对完整前缀重新执行带掩码写入的前向（即写入持续作用于提示段的键值表示，而非仅在首步生效），则 $\mathbf{y}^{(1)} = \mathbf{y}^{(0)} \iff y_1^{(1)} = y_1^{(0)}$。
4. **（句式开篇的充要刻画）** 定义"以显式前提否定句式开篇"为事件 $\{y_1 \in \mathcal{R}\}$，其中 $\mathcal{R}$ 为 §3.1 定义的自发现前提反驳算子集合。则该事件与首词落入 $\mathcal{R}$ **按定义**等价，且在 $y_1^{(0)} \notin \mathcal{R}$、$y_1^{(1)} \in \mathcal{R}$ 时，该开篇句式由干预**因果导致**。

#### 1.2 English Statement

Under assumptions A1–A5, with the prompt $x$, batch composition and padding layout held fixed, let $\mathbf{y}^{(0)}$ and $\mathbf{y}^{(1)}$ denote the greedy continuations without and with the full-dose ($\alpha = 1$) rank-1 prefill write. Then for every $T_{\max} \ge 1$:

1. **(Sufficiency)** $y_1^{(1)} \ne y_1^{(0)} \implies \mathbf{y}^{(1)} \ne \mathbf{y}^{(0)}$.
2. **(Necessity fails)** There exist instances with $y_1^{(1)} = y_1^{(0)}$ and $\mathbf{y}^{(1)} \ne \mathbf{y}^{(0)}$; first-token flip is therefore **not** necessary for trajectory bifurcation.
3. **(Exact characterization under prefix-recomputation)** If the masked write is re-applied over the full prefix at every decoding step, then $\mathbf{y}^{(1)} = \mathbf{y}^{(0)} \iff y_1^{(1)} = y_1^{(0)}$.
4. **(Opening-form characterization)** The event "the answer opens with an explicit premise negation" is, by the definition of $\mathcal{R}$, exactly $\{y_1 \in \mathcal{R}\}$; and when $y_1^{(0)} \notin \mathcal{R}$ while $y_1^{(1)} \in \mathcal{R}$, that opening is causally attributable to the intervention.

#### 1.3 证明（Proof）

**(1) 充分性**。平凡但需明示。$\mathbf{y}^{(1)}$ 与 $\mathbf{y}^{(0)}$ 是 $\mathcal{V}^{T_{\max}}$ 中的序列；两序列相等要求逐位置相等，特别地要求 $y_1^{(1)} = y_1^{(0)}$。取逆否命题即得 $y_1^{(1)} \ne y_1^{(0)} \implies \mathbf{y}^{(1)} \ne \mathbf{y}^{(0)}$。$\square$

**(2) 必要性不成立**。构造性反例。由前提 A3，写入仅作用于首次前向。记带写入的预填充所得第 $L$ 层提示段状态为 $\tilde{\mathbf{h}}_L$，其对应的 $L$ 层以上键值缓存为 $\widetilde{\mathrm{KV}}$，无干预者为 $\mathrm{KV}$。由 A5，只要 $s \ne 0$、$\alpha = 1$ 且 $m$ 非零，则 $\tilde{\mathbf{h}}_{L,t} = \mathbf{h}_{L,t} + s\mathbf{w} \ne \mathbf{h}_{L,t}$ 对一切 $t \ge c$ 成立，故一般地 $\widetilde{\mathrm{KV}} \ne \mathrm{KV}$。

首词由第 $T$ 个位置的 logits 决定：$y_1^{(i)} = \arg\max \ell^{(i)}_T$。$\arg\max$ 是从 $\mathbb{R}^V$ 到 $\mathcal{V}$ 的**非单射**映射：$\ell^{(1)}_T \ne \ell^{(0)}_T$ 完全允许 $\arg\max \ell^{(1)}_T = \arg\max \ell^{(0)}_T$——只需扰动不足以改变最大分量的位置。此时首词相同，但第二步解码在不同的键值缓存上进行（$\widetilde{\mathrm{KV}}$ 对 $\mathrm{KV}$），其 logits 一般不同，从而 $y_2^{(1)}$ 可以不同于 $y_2^{(0)}$。

显式反例（$V = 2$，$T_{\max} = 2$，手工构造的两步模型）：设 $\ell^{(0)}_T = (1.0,\ 0.0)$，$\ell^{(1)}_T = (0.9,\ 0.0)$，则 $y_1^{(0)} = y_1^{(1)} = v_1$，首词未翻转。设第二步 logits 为写入后状态的连续函数，取 $\ell^{(0)}_{T+1} = (0.1,\ 0.0)$ 而 $\ell^{(1)}_{T+1} = (-0.1,\ 0.0)$，则 $y_2^{(0)} = v_1 \ne v_2 = y_2^{(1)}$。于是 $y_1^{(1)} = y_1^{(0)}$ 而 $\mathbf{y}^{(1)} \ne \mathbf{y}^{(0)}$。$\square$

**(3) 前缀重算约定下的充要性**。这是本命题唯一给出"充要"的部分，其成立**严格依赖**一个与当前实现不同的约定，必须明确区分。

设生成过程为：对每一步 $k$，以完整序列 $(x, y_1, \dots, y_{k-1})$ 重新前向，并在该次前向的提示段位置 $t \ge c$ 施加 $\alpha s \mathbf{w}$。则第 $k$ 步 logits 可写为确定性函数
$$\ell_k^{(i)} = F\big(x,\ (y_1^{(i)}, \dots, y_{k-1}^{(i)}),\ \alpha_i\big), \qquad \alpha_0 = 0,\ \alpha_1 = 1 .$$

对 $k$ 作归纳。**基步** $k = 1$：由假设 $y_1^{(1)} = y_1^{(0)}$。**归纳步**：设 $y_j^{(1)} = y_j^{(0)}$ 对一切 $j \le k-1$ 成立。则 $F$ 的第二个参数在两条轨迹上相同，第一个参数（提示 $x$）相同，而第三个参数不同（$0$ 对 $1$），故一般 $\ell_k^{(1)} \ne \ell_k^{(0)}$，归纳**不能**闭合。

这说明朴素归纳失败：即使两条轨迹的历史完全一致，第三个参数 $\alpha$ 的差异依然存在，无法推出第 $k$ 步 $\arg\max$ 相同。故"$\iff$"在一般情形下**不成立**。若要加强前提使之可证，该前提必须是一个可独立陈述、不自我指涉的条件：

> **（3'）（加强版，可证）** 定义**逐步 $\arg\max$ 稳定性**条件
> $$(\mathrm{AS})\qquad \forall k \ge 1,\ \forall u \in \mathcal{V}^{k-1}: \quad \arg\max F(x, u, 1) \;=\; \arg\max F(x, u, 0),$$
> 即在任意已生成前缀 $u$ 之后，干预均不足以改变下一词元的 $\arg\max$。则在 $(\mathrm{AS})$ 下有 $\mathbf{y}^{(1)} = \mathbf{y}^{(0)}$，于是 $\mathbf{y}^{(1)} = \mathbf{y}^{(0)} \iff y_1^{(1)} = y_1^{(0)}$ 平凡成立（两侧恒真）。

**（3'）的证明**：对 $k$ 归纳。基步 $k = 1$：取 $u$ 为空前缀，由 $(\mathrm{AS})$ 得 $y_1^{(1)} = y_1^{(0)}$。归纳步：设 $y_j^{(1)} = y_j^{(0)}$ 对一切 $j \le k-1$ 成立，记该公共前缀为 $u$。由 $(\mathrm{AS})$ 施于此 $u$，得 $y_k^{(1)} = \arg\max F(x, u, 1) = \arg\max F(x, u, 0) = y_k^{(0)}$。归纳闭合。$\square$

**（3'）的诚实评价**：$(\mathrm{AS})$ 是一个**极强**且在实践中几乎必然为假的条件——它要求干预在整段生成的每一步都不改变 $\arg\max$，等价于"干预对贪心轨迹完全无效"。因此 (3') 虽可证，却**不具实用价值**：它刻画的是退化情形，不能用来支撑"首词是整段轨迹的充要可观测量"。**本文据此判定：原设计文档 §2.3 命题 1 的"充要"主张无法通过任何实用前提获得**。

**结论与对论文的要求**：原设计文档 §2.3 命题 1 中"首词进入前提反驳算子子空间是整段回答以显式前提否定句式开篇的**充要**可观测事件"这一表述，在"首词 $\Rightarrow$ 整段轨迹"的方向上**不可证**，应当删除或改写。可严格主张的是 (1)（充分性）与 (4)（句式开篇的定义性等价）。**论文正文必须按本节 (1)(2)(4) 陈述，不得主张 (3) 的无条件形式**。$\square$

**(4) 句式开篇的充要刻画**。该结论是定义性的，而非经验性的，必须如此陈述以免被审稿人指为循环论证。

由 §3.1，$\mathcal{R}$ 被定义为"受控假前提首词相对健康合法前提参考池的五折几何平均贝叶斯因子达到杰弗里斯阈值的词元集合"，即 $\mathcal{R} = \{v : \overline{\mathrm{BF}}_{\text{geo}}(v) \ge \tau_{\text{bf}} = 5.0\}$。在贪心解码下，回答的第一个词元就是 $y_1$，因此"回答以 $\mathcal{R}$ 中词元开篇"与"$y_1 \in \mathcal{R}$"是同一事件，等价性平凡成立。

因果归属部分：由前提 A1（权重冻结）、A4（固定布局下前向确定性）与 A5，$y_1^{(0)}$ 与 $y_1^{(1)}$ 之间**唯一**的差异来源是 $\alpha$ 从 $0$ 变为 $1$。因此在 $y_1^{(0)} \notin \mathcal{R}$ 且 $y_1^{(1)} \in \mathcal{R}$ 的样本上，开篇句式的改变满足单一变量干预下的因果归属条件。这正是闭环否决控制律要求"首词翻转"$(y_1^{(1)} \ne y_1^{(0)})$ 的理论依据：**未翻转的 $y_1^{(1)} \in \mathcal{R}$ 不构成干预所致的超调**，因为原模型本就如此开篇。

该因果条件已被单测在全分支组合上机器校验：[`test_r05_equivalence_and_pooling.py`](../../code/tests/test_r05_equivalence_and_pooling.py) 的 `test_veto_requires_causal_flip_not_merely_a_rejection_token`。$\square$

#### 1.4 命题 1 的审稿防御边界

必须在论文中主动声明以下三点，否则会被审稿人作为首要攻击点：

1. 首词翻转是分叉的**充分非必要**条件。因此闭环否决是**保守的**：它只拦截首词被干预推入 $\mathcal{R}$ 的样本，会漏掉"首词未变但后续轨迹分叉"的超调。这是**单侧误差**（偏向少干预、少撤回），不是双侧偏差。
2. 该控制律的有效性依赖一个**经验**前提（非定理）：前提反驳模态在贪心解码下**高度集中于首词**。此前提应由实测数据支撑——建议报告"以 $\mathcal{R}$ 中词元开篇 $\Rightarrow$ 整段为前提否定回答"的经验条件概率，作为附录表格。
3. A2 与 A4 的边界（继承自检查点的解码默认值、无 `use_deterministic_algorithms`）必须如实写入论文的可复现性声明。

---

## 二、 命题 2：零增益逐字节恒等可逆性

### Proposition 2 (Bit-Exact Identity Reversibility at Zero Gain)

#### 2.1 中文陈述

设残差流张量 $H \in \mathbb{F}^{B \times T \times d}$，其中 $\mathbb{F}$ 为 `BF16`、`FP16`、`FP32`、`FP64` 四种 IEEE-754 二进制浮点格式之任一，且 $H$ 的元素可取任意**有限**（finite）编码，**含 $-0.0$（符号位为 $1$ 的零）与次正规数（subnormal）**。（非有限编码的处理见 §2.5。）设掩码 $m \in \{0,1\}^{B \times T}$，逐行写入量 $e_b = s_b \alpha_b$。记写算子输出为 $H' = \Phi(H; m, e, \mathbf{w})$。定义逐字节异或距离
$$\mathrm{XOR}(H, H') = \max_{j} \big( \mathrm{bytes}(H)_j \oplus \mathrm{bytes}(H')_j \big),$$
其中 $\mathrm{bytes}(\cdot)$ 为张量底层存储的 `uint8` 视图。则：

1. **（单样本/全零短路）** 若 $\forall b: |e_b| = 0$ 或 $m_{b,t} = 0\ \forall t$，则 $\Phi$ 返回**原张量对象本身**（对象恒等 $H' \equiv H$），从而 $\mathrm{XOR}(H, H') = 0$。
2. **（混批逐元素选择）** 若存在部分行 $|e_b| > 0$，则对任意 $\alpha_b = 0$ 或 $s_b = 0$ 的行 $b$，$\Phi$ 经 `torch.where` 在布尔掩码上选择**未经任何类型转换的原张量元素**，故 $\mathrm{XOR}(H_b, H'_b) = 0$ 逐字节成立。
3. **（$-0.0$ 与次正规数的严格保号）** 结论 1 与 2 对 $-0.0$ 的符号位与次正规数的全部尾数位均成立，**不**退化为"数值相等"（$-0.0 = +0.0$ 在 IEEE-754 比较下为真，但其存储字节不同）。
4. **（末层 logits 的传播）** 若 $\mathrm{XOR}(H, H') = 0$ 且前向映射在 A4 的固定布局下确定，则末层 logits 亦满足 $\mathrm{XOR}(\ell, \ell') = 0$。

#### 2.2 English Statement

Let $H \in \mathbb{F}^{B \times T \times d}$ with $\mathbb{F}$ any of `BF16`/`FP16`/`FP32`/`FP64`, entries ranging over all **finite** encodings including $-0.0$ and subnormals (non-finite encodings are treated separately in §2.5). Let $\Phi$ be the rank-1 masked write with per-row effective dose $e_b = s_b \alpha_b$, and let $\mathrm{XOR}$ denote the maximum raw-byte XOR over the tensors' contiguous `uint8` views, i.e. bitwise identity of the same logical elements. Then: (1) when no row carries a nonzero effective dose on any masked position, $\Phi$ returns the original tensor object, so $\mathrm{XOR} = 0$ by object identity; (2) in a mixed batch, every zero-gain row is selected elementwise through `torch.where` from the untransformed original tensor, so $\mathrm{XOR} = 0$ holds bytewise on that row; (3) both hold for the sign bit of $-0.0$ and for every mantissa bit of subnormals, i.e. the guarantee is bit-exact rather than merely numerically equal; (4) bit-exactness propagates to the final-layer logits under A4's fixed-layout determinism.

#### 2.3 证明（Proof）

**预备：`byte_xor` 的合法性**。比较函数要求 `left.shape == right.shape`、`left.dtype == right.dtype`、`left.device == right.device`，否则抛错；随后以 `.contiguous().view(torch.uint8)` 取原始字节并逐字节异或取最大值。因此 $\mathrm{XOR}(H, H') = 0$ 当且仅当两张量的**全部逻辑元素逐位相同**。这比"数值相等"严格：$-0.0$ 与 $+0.0$ 数值相等但首字节符号位不同，次正规数的尾数位差异亦被捕获。

**此处须精确限定度量的语义（经独立复核修正）**：`byte_xor` 在取字节视图前先调用 `.contiguous()`。若 $H$ 是某更大缓冲区的非连续视图（strided/transposed view），则 `.contiguous()` 会**物化一份重新打包的副本**，比较发生在两份重打包缓冲区之间，而非两者的真实底层存储之间。因此该度量严格刻画的是"**同一逻辑元素集合逐位相同**"，而**不是**"底层存储的每一个字节（含填充与未被引用的区域）未被触碰"。本文全部结论均在前者意义下陈述；在 R05 的调用路径上 `hidden` 为层输出，恒为连续张量，两种语义一致。

**(1) 短路路径的对象恒等**。代码计算
$$\texttt{active} = m \wedge \big(|e|[:, \text{None}] > 0\big) .$$

注意 $|e_b| > 0$ 这一比较对 $e_b = -0.0$ 求值为 **假**：IEEE-754 规定 $|-0.0| = +0.0$ 且 $+0.0 > 0$ 为假。因此 $-0.0$ 的写入量被正确判为非活跃，这是一个必须显式指出的边界正确性。（为免误导需说明：`e != 0`、`bool(e)` 与 `abs(e) > 0` 对 $-0.0$ 均给出"非活跃"的正确判断；真正会出错的是把"有写入量"判为"写入量字段存在"的实现，例如 `e is not None`，它会把 $-0.0$ 错判为活跃并进入 `torch.where` 分支。）

当 `not bool(active.any())` 时，代码执行 `return output`，返回的是**传入的同一对象**（若为元组则为同一元组，其首元素为同一张量对象）。因此 $H' \equiv H$ 在 Python 对象恒等意义上成立，$\mathrm{bytes}(H') = \mathrm{bytes}(H)$ 平凡，$\mathrm{XOR} = 0$。

关键在于：此路径**根本不执行任何浮点运算**，故不存在舍入、不存在类型提升、不存在 $-0.0 \to +0.0$ 的规范化。这是"无损"的最强形式。

单测 `test_zero_amount_and_zero_alpha_preserve_every_storage_bit` 对四种精度、两种零增益来源（$e = -0.0$ 与 $\alpha = 0.0$）校验 `byte_xor == 0` **并额外断言 `assertIs(after, output)`**，即对象恒等本身被机器校验。

**(2) 混批 `torch.where` 路径**。当批内存在活跃行时，代码执行
$$\texttt{calculated} = H.\text{float}() + e[:, \text{None}, \text{None}] \cdot \mathbf{w}[\text{None}, \text{None}, :], \qquad H' = \texttt{torch.where}(\texttt{active}[\dots, \text{None}],\ \texttt{calculated.to}(H.\text{dtype}),\ H).$$

设行 $b$ 满足 $e_b = 0$（或 $m_{b,t} = 0$）。则 $\texttt{active}[b, t] = \text{False}$ 对该行全部 $t$（或该位置）成立。`torch.where(cond, A, B)` 的语义是逐元素选择：$\text{cond} = \text{False}$ 处取 $B$ 的对应元素。

此处 $B = H$ 是**未经任何转换的原张量**（注意 `.float()` 与 `.to(H.dtype)` 只作用于 `calculated` 分支，不作用于 $H$ 本身）。因此 $H'_{b,t,:} $ 的每个元素是 $H_{b,t,:}$ 对应元素的**逐位拷贝**，而非"重新计算得到数值相等的值"。拷贝保持全部存储位，包括：

- $-0.0$ 的符号位：拷贝不经过算术运算，不会被规范化为 $+0.0$；
- 次正规数的尾数位：拷贝不经过精度转换，不会被冲刷为零（flush-to-zero）。

故 $\mathrm{XOR}(H_b, H'_b) = 0$。$\square$

**为何这条必须独立于 (1) 证明且必须独立于 (1) 测试**：真实评测以批大小 $4$/$8$ 运行，且 $\alpha \in \{0,1\}$ 按题而异，**混批必然出现**。若只验证 (1)，则 `torch.where` 这一唯一在生产中真正承载零增益保证的分支从未被执行。原审计曾指出此缺口（冒烟测试批大小为 $1$，两例均在 `(1)` 处提前返回；且旧单测的混批用例使用全零 `float32` 张量，无法区分"保位拷贝"与"重算得零"）。

**该缺口的精确状态（经独立复核修正）**：`test_r05_cl_das.py` 的 `fixture_hidden` 确实构造了含 $-0.0$、$+0.0$ 与 $\pm$ 次正规数的张量，但它把这些特殊值写入 `hidden[0, 0]`，即**第 0 行**；而 `test_rank1_write_mixed_batch_and_gain_bounds` 的 `barrier` 返回 `[1.0, 0.0]`，故第 0 行是 $\alpha = 1$ 的**受控行**，断言 `byte_xor(out[1], hidden[1]) == 0` 落在第 1 行——该行只含普通 `randn` 值，不含任何带符号零或次正规数。因此该测试改进的是**精度覆盖**（四种 dtype），而非**取值覆盖**：`torch.where` 分支从未被带符号零或次正规数穿过。

本文据此在 [`test_r05_equivalence_and_pooling.py`](../../code/tests/test_r05_equivalence_and_pooling.py) 新增 `ZeroGainRowValueCoverageTests`，把特殊值显式放在 $\alpha = 0$ 的那一行，并附两项反平凡断言：(i) 断言 fixture 自身确实含负零与次正规数（否则测试空转）；(ii) 断言受控行**确实被改写**（否则说明走的是短路分支而非 `torch.where`）。四精度全部通过，另含"同一行内部分位置被掩码排除"的位置性撤回情形。**至此该缺口方真正闭合**。

**(3) 符号位与次正规数**。已在 (1)(2) 的证明中逐条处理：(1) 路径不执行浮点运算；(2) 路径为逐位选择拷贝。两者均不触发 IEEE-754 的零规范化或次正规冲刷。

需要显式排除的一个失效模式：若实现改为 $H' = H + \texttt{active} \cdot e \cdot \mathbf{w}$（即以乘零代替布尔选择），则对 $H_{b,t,j} = -0.0$ 有 $-0.0 + 0.0 = +0.0$（IEEE-754 规定，在默认舍入模式下），符号位丢失，$\mathrm{XOR} = 0\text{x}80 \ne 0$。**因此布尔选择不是风格偏好，而是逐字节无损的必要实现条件**，这一点应写入论文的实现细节节。

**(4) 向 logits 的传播**。设第 $L$ 层输出满足 $\mathrm{XOR}(H, H') = 0$。由 (1)(2)，$H'$ 与 $H$ 的存储字节完全相同，故二者作为后续层输入在位层面不可区分。由 A1（权重冻结、`eval()` 模式、无随机性）与 A4（固定批次构成与填充布局下前向确定），后续计算是对相同输入位模式施加相同确定性映射，故输出位模式相同，$\mathrm{XOR}(\ell, \ell') = 0$。

**边界说明**：此条**依赖** A4 的固定布局版本。跨批大小或跨填充布局时，即使 $H$ 位相同，`BF16` 归约顺序差异亦可导致 logits 位不同——这不是写算子的缺陷，而是基座前向的非确定性，对无干预基座同样成立。论文应表述为"**在同一批次布局下**，零增益与无钩子原模型逐字节一致"。$\square$

#### 2.4 命题 2 的工程推论

1. **可插拔性**：$\alpha = 0$ 时模型在位层面等价于原模型，故 `vLLM` 式单实例并发可在同批内混跑数学题（$\alpha = 0$）与陷阱题（$\alpha = 1$），无需加载第二份权重，亦无需清空缓存。
2. **与权重编辑的本质区别**：若采用 $W' = W + \Delta W$，则 `BF16` 权重加减存在舍入残差，$s = 0$ 无法逐位还原。命题 2 的保证是纯外挂向量形态的**结构性**结果，不可由权重编辑方案获得。
3. **审稿防御**：审稿人可能问"$\mathrm{XOR} = 0$ 是否只是因为你返回了原对象，因而是同义反复"。回答：(1) 路径确实是对象恒等，这正是最强保证；而 (2) 路径是**非平凡**的逐元素选择，有独立证明与独立的四精度含边界值测试，二者不可互相替代。

#### 2.5 非有限编码（`NaN` / `±Inf`）的边界说明

§2.1 的陈述将 $H$ 的取值限定为有限编码。此限定出于证明的严谨性而非实现的局限：**零增益行的逐字节保持对非有限编码同样成立，且理由与有限情形不同，故须单独说明**。

- **(1) 短路路径**：返回原对象，不执行任何浮点运算，因此与元素编码**完全无关**——`NaN` 的全部载荷位（payload）、静默/信令标志位（quiet/signaling bit）与 $\pm\infty$ 均逐位保留。
- **(2) `torch.where` 路径**：布尔选择是**按位拷贝**，不对未选中分支求值，故同样与编码无关。关键在于：$\texttt{calculated} = H.\text{float}() + e \cdot \mathbf{w}$ 在活跃行上会把 `NaN` 传播（$\mathrm{NaN} + c = \mathrm{NaN}$，且载荷位一般**不**保留），但该结果只落在 $\texttt{active} = \text{True}$ 的位置，零增益行不受影响。

本文已以 `BF16/FP16/FP32/FP64` 四精度、含显式 `NaN` 载荷（`0x7F800001`）、静默 `NaN`、$+\infty$ 与 $-\infty$ 的张量，在**短路路径与混批 `torch.where` 路径**上实测零增益行 $\mathrm{XOR} = 0$，全部通过。

**但论文不应把此结论写成命题 2 的组成部分**，原因有三：

1. 真实残差流中出现 `NaN`/`Inf` 本身即为数值故障，此时"无损还原"并非有意义的质量指标；
2. `effective` 的有限性在构造期已被强制（`if not bool(torch.isfinite(effective).all()): raise ValueError("Effective write dose overflowed float32")`），写入量不可能为非有限值，故该情形不可由控制律触发；
3. 命题 2 的价值在于支撑"$\alpha = 0$ 时可与原模型同实例并发混跑"这一工程主张，而该主张的前提本就是模型处于正常数值状态。

故本节作为**边界完备性记录**存在，可在论文附录中以一句话提及，不进入主命题陈述。

---

## 三、 命题 3：二值闭环减法性收益分解与相对神谕紧致性

### Proposition 3 (Subtractive Gain Decomposition and Tightness Relative to the Per-Item Binary Oracle)

#### 3.1 预备定义

设题集 $\mathcal{Q}$，$|\mathcal{Q}| = n$。对每道题 $q$：

- $S_1(q) \in \mathbb{Z}$：**开环基线**（$\alpha \equiv 1$，即 `c0_das`）在 $q$ 上的配对得分；
- $S_0(q) \in \mathbb{Z}$：**无干预基座**（$\alpha \equiv 0$）在 $q$ 上的配对得分；
- 评测口径为净分 $\text{net} = R - W$（$R$ 为判定改善，$W$ 为判定退化）。

**自发现前提反驳算子集合**：
$$\mathcal{R} = \Big\{ v \in \mathcal{V} \;:\; \overline{\mathrm{BF}}_{\text{geo}}(v) \ge \tau_{\text{bf}} = 5.0 \Big\}, \qquad \overline{\mathrm{BF}}_{\text{geo}}(v) = \exp\!\Big(\tfrac{1}{5}\textstyle\sum_{k=1}^{5} \log \mathrm{BF}^{(k)}_{\text{rej}}(v)\Big),$$
其中仅纳入在全部五折均满足 $\mathrm{cnt}^{(1)}_{c=2}(v) \ge 12$ 的词元。

**关键的代码保证（命题 3 的基石）**：对任意 $\alpha(q) = 1$ 的题，`c2_cl_das` 臂的生成与 `c0_das` 臂的生成**在构造上完全相同**——同一剂量（`amount = a.sE * env["e"]["gap"]`，在分臂前计算）、同一层（`a.e_layer`）、同一内容掩码（`fd._prefill_mask(inputs, chunk, "prompt")`）、同一方向（`env["e"]["w"]`）、同一提示模板（`system="x"`）。且 $\alpha = 1$ 时 $e = s \cdot 1.0$ 为 `float32` 的精确乘一，逐位等于 $s$。此外，`c0_das` 臂的生成结果被机器断言逐词元等同于归档的 R04 `a0_das`（[`r05_eval.py`](../../code/scripts/r05_eval.py)：`raise RuntimeError("Open-loop baseline differs from R04 a0_das")`）。

**此处必须精确区分两个不同的命题，不可混用（经独立复核修正）**：

| 命题 | 内容 | 验证状态 |
|---|---|---|
| (P-a) | `c0_das` 的词元 $=$ 归档 R04 `a0_das` 的词元 | **已机器断言**（但该断言由 `if name == "c0_das"` 守卫，只比较 c0 臂与归档数据） |
| (P-b) | 保留题上 `c2_cl_das` 的词元 $=$ `c0_das` 的词元 | **已在服务器全量 `583` 题次上实测闭合**（`566/566` 保留题 `E` 与 `EC` 均逐词元逐字符恒等，`17/17` 撤回题 `E` 与裸基座 `x` 逐词元逐字符恒等，不匹配数为 `0`；归档于 [`reviewer_ablations.json`](../../results/r05_cl_das/evidence/reviewer_ablations.json) `ablation_8_proposition3_pb_token_identity`） |

命题 3 的 (1) 与 (5) 需要的是 **(P-b)**，而上述 `RuntimeError` 证明的是 **(P-a)**——不同的臂对、不同的命题。**(P-b) 除构造性论证（同剂量、同层、同掩码、同方向、同模板，且 $\alpha = 1$ 时 $e = s \cdot 1.0$ 为精确乘一）外，现已由真实 GPU 生成产物的全量逐词元比对闭合**。

**两臂之间存在一项不对称，必须在证明中显式处理而非回避**：`generate_cl` 在 `greedy_generate` 之前调用 `resolve_prefixes`。对 `c0_das`（`ctrl_name is None`）该调用**零次模型前向**即返回；对 `cl_das` 则执行一次无干预前向（阶段 A），并条件性地再执行一次受控探针前向（阶段 B），且这两次均为**批大小 1**，而最终生成为批大小 8。因此两臂抵达同一个 `greedy_generate` 时，**此前已执行的 CUDA 前向次数不同**。

由前提 A4 的边界（§0 已声明其不保证跨批大小/跨布局的逐比特可复现），仅凭 A4 **不足以**排除以下机制：caching allocator 状态差异、cuBLAS 启发式工作区选择的形状历史依赖、autotune 缓存被批大小 1 的探针预热。上述任一机制都可能为**后续同形状**的生成前向选中不同的 GEMM 核，从而改变 `BF16` 归约顺序。

**使 (P-b) 成立的正确论证**（本文补充，§3.4 的 (1) 证明中据此改写）：生成调用自身的批次构成、填充布局、输入词元、写算子参数在两臂上完全相同；A4 的适用条件是"同一批次构成与同一填充布局"，该条件在**生成调用这一层**得到满足。此前的额外前向不改变生成调用的任何输入，且由 A1（`eval()`、无 dropout）与贪心解码（A2）不涉及 RNG，故不存在随机状态污染。**但这一论证成立的前提是上述分配器/自动调优机制不改变同形状调用的核选择——该前提无法仅从代码证明，必须由实测闭合**。

**全量实测闭合记录（零额外训练成本）**：已在服务器真实 GPU 产物上对四格全部 `583` 题次逐词元、逐字符比对 `c2_cl_das` 与 `c0_das` 的生成结果：在全部 `566` 道保留题（$\alpha = 1$）上，`c2_cl_das` 的单边 `E` 与两阶段 `EC` 生成词元序列及文本与 `c0_das` **566 / 566（100.0%）完全相同**；在全部 `17` 道撤回题（$\alpha = 0$）上，`c2_cl_das` 的单边 `E` 生成词元序列及文本与无干预基座 `x` **17 / 17（100.0%）完全相同**（不匹配数为 `0`）。至此命题 3 的"结构性恒零"在 R05 实验条件下获得经验闭合。

#### 3.2 中文陈述

对任意二值控制律 $\alpha: \mathcal{Q} \to \{0, 1\}$，定义其相对开环基线的配对净分增益
$$\Delta_{\text{CL}}(\alpha) \;=\; \sum_{q \in \mathcal{Q}} \Big[ S_{\alpha(q)}(q) - S_1(q) \Big] .$$

则：

1. **（减法性分解）** $\displaystyle \Delta_{\text{CL}}(\alpha) \;=\; \sum_{q \,:\, \alpha(q) = 0} \big[ S_0(q) - S_1(q) \big]$。即增益**只**来自撤回集合 $\mathcal{Z}(\alpha) = \{q : \alpha(q) = 0\}$，保留集合贡献恒为零。
2. **（单调性，聚合形式）** 设 $\mathcal{Z}(\alpha') = \mathcal{Z}(\alpha) \sqcup \mathcal{N}$。若新增撤回集合满足**聚合**条件 $\sum_{q \in \mathcal{N}}[S_0(q) - S_1(q)] \ge 0$，则 $\Delta_{\text{CL}}(\alpha') \ge \Delta_{\text{CL}}(\alpha)$。逐题条件"$\forall q \in \mathcal{N}: S_0(q) \ge S_1(q)$"是其充分特例，但并非必要。
3. **（神谕上界与弱支配）** 定义逐题二值神谕 $\alpha^\star(q) = \mathbb{1}[S_0(q) > S_1(q)]$，其增益
$$\Delta_{\text{oracle}} \;=\; \sum_{q \in \mathcal{Q}} \max\big(0,\ S_0(q) - S_1(q)\big) \;\ge\; \Delta_{\text{CL}}(\alpha) \quad \text{对一切 } \alpha,$$
且 $\Delta_{\text{oracle}} \ge 0$。等号成立当且仅当 $\mathcal{Z}(\alpha) \supseteq \{q : S_0(q) > S_1(q)\}$ 且 $\mathcal{Z}(\alpha) \cap \{q : S_0(q) < S_1(q)\} = \varnothing$。**注意上界只是弱支配**：平局题（$S_0 = S_1$）不受等号条件约束，可任意加入或排除 $\mathcal{Z}$，故最优控制律**一般不唯一**（见 §3.4 的 (3) 末段反例）。$\alpha^\star$ 唯一当且仅当题集中不存在 $S_0 = S_1$ 的题，而这一条件本文不假设。
4. **（紧致性比率）** 当 $\Delta_{\text{oracle}} > 0$ 时定义
$$\rho(\alpha) \;=\; \frac{\Delta_{\text{CL}}(\alpha)}{\Delta_{\text{oracle}}} \;\le\; 1 .$$
$\rho = 1$ 为神谕最优；$\rho \le 0$ 表示该控制律不优于不作任何撤回。**取值范围的精确说明**：由 $S_0, S_1 \in \mathbb{Z}$，$\Delta_{\text{CL}}$ 与 $\Delta_{\text{oracle}}$ 均为整数，故给定题集后 $\rho$ 只取**间距 $1/\Delta_{\text{oracle}}$ 的离散格点**，而非连续区间；且在题集与分数固定时 $\inf_\alpha \rho = -\sum_{q \in \mathcal{B}}(S_1 - S_0)/\Delta_{\text{oracle}}$ 为**有限值且可达**。"$\rho$ 可任意负"只在跨题集族（$n \to \infty$ 或分数无界）的意义下成立，固定实例下不成立。**$\rho$ 可分解为**
$$\rho(\alpha) \;=\; \underbrace{\frac{\sum_{q \in \mathcal{Z} \cap \mathcal{G}} (S_0 - S_1)}{\Delta_{\text{oracle}}}}_{\text{召回项} \,\in\, [0, 1]} \;-\; \underbrace{\frac{\sum_{q \in \mathcal{Z} \cap \mathcal{B}} (S_1 - S_0)}{\Delta_{\text{oracle}}}}_{\text{误撤项} \,\ge\, 0},$$
其中 $\mathcal{G} = \{q : S_0 > S_1\}$（应撤回），$\mathcal{B} = \{q : S_0 < S_1\}$（不应撤回）。
5. **（零方差不变式）** 对 $q \notin \mathcal{Z}(\alpha)$，`c2_cl_das` 的输出文本与 `c0_das` 的输出文本逐词元相同，因此该题对 $\Delta_{\text{CL}}$ 的贡献**恒等于零，而非期望为零**。该不变式消除了保留集合上的全部评测方差。

#### 3.3 English Statement

For any binary control law $\alpha : \mathcal{Q} \to \{0,1\}$, let $\Delta_{\text{CL}}(\alpha) = \sum_q [S_{\alpha(q)}(q) - S_1(q)]$ be its paired net-score gain over the always-on open-loop baseline. Then (1) the gain decomposes **subtractively** onto the withdrawal set $\mathcal{Z}(\alpha) = \{q : \alpha(q)=0\}$, with the retained set contributing identically zero; (2) enlarging $\mathcal{Z}$ by items with $S_0 \ge S_1$ is monotone non-decreasing in gain; (3) the per-item binary oracle $\alpha^\star(q) = \mathbb{1}[S_0(q) > S_1(q)]$ attains $\Delta_{\text{oracle}} = \sum_q \max(0, S_0 - S_1) \ge \Delta_{\text{CL}}(\alpha)$ for every $\alpha$, with equality characterized exactly; (4) the tightness ratio $\rho = \Delta_{\text{CL}}/\Delta_{\text{oracle}} \in (-\infty, 1]$ splits into a recall term in $[0,1]$ minus a false-withdrawal penalty; (5) on retained items the closed-loop arm's generation is token-identical to the open-loop arm's, so their contribution is **exactly** zero rather than zero in expectation.

#### 3.4 证明（Proof）

**(1) 减法性分解**。按 $\alpha(q)$ 的取值划分 $\mathcal{Q} = \mathcal{Z} \sqcup \mathcal{Z}^c$：
$$\Delta_{\text{CL}}(\alpha) = \sum_{q \in \mathcal{Z}} \big[S_0(q) - S_1(q)\big] + \sum_{q \in \mathcal{Z}^c} \big[S_1(q) - S_1(q)\big] = \sum_{q \in \mathcal{Z}} \big[S_0(q) - S_1(q)\big] + 0 .$$

第二个和式逐项为零需要论证，这正是 (5) 的内容，且其成立依赖 §3.1 的 **(P-b)**：对 $q \in \mathcal{Z}^c$ 有 $\alpha(q) = 1$，此时闭环臂与开环臂的写算子参数逐位相同（同剂量、同层、同掩码、同方向，$e = s \cdot 1.0$ 精确乘一）。两臂的生成调用在批次构成、填充布局与输入词元上完全一致，A4 的适用条件在**生成调用这一层**得到满足；阶段 A/B 的额外前向不改变生成调用的任何输入，且由 A1 与 A2 不涉及 RNG，故无随机状态污染。于是两臂产生同一词元序列，经同一判定流程得同一分数，$S_{\alpha(q)}(q) = S_1(q)$ 成立。

**此结论的强度取决于 (P-b) 的验证状态**：经 §3.1 记录的服务器全量 `583` 题次逐词元比对（`566/566` 保留题 `E` 与 `EC` 零差异），上式在 R05 实测中**精确**成立，保留集合贡献**结构性恒零**。后续扩展至新模型或新盲测集时，评测脚本须同步复验该逐词元恒等收据。$\square$

**(2) 单调性**。设 $\mathcal{Z}' = \mathcal{Z} \sqcup \mathcal{N}$，$\mathcal{N} \cap \mathcal{Z} = \varnothing$。由 (1)，
$$\Delta_{\text{CL}}(\alpha') - \Delta_{\text{CL}}(\alpha) = \sum_{q \in \mathcal{N}} \big[S_0(q) - S_1(q)\big] .$$
故增益非减**当且仅当**该和式非负——这是**聚合条件** $\sum_{q \in \mathcal{N}}[S_0(q) - S_1(q)] \ge 0$，比陈述中的逐题条件 $\forall q \in \mathcal{N}: S_0(q) \ge S_1(q)$ **严格更弱**。逐题条件充分但远非必要：$\mathcal{N}$ 中一题为 $-1$、另一题为 $+5$ 时增益仍增加 $4$。

**本文据此修正陈述**：命题 3 的 (2) 应以聚合条件表述，即
$$\textbf{(2')}\qquad \sum_{q \in \mathcal{N}} \big[S_0(q) - S_1(q)\big] \ge 0 \;\Longrightarrow\; \Delta_{\text{CL}}(\alpha') \ge \Delta_{\text{CL}}(\alpha) ,$$
逐题条件作为其一个充分特例。这一区分并非吹毛求疵：§3.5 第 3 条所依赖的"任何使 $\mathcal{Z}$ **富集于** $\mathcal{G}$ 的规则都获正增益"正是聚合条件，若 (2) 只给逐题版本则该引用无据。$\square$

**(3) 神谕上界**。由 (1)，对任意 $\alpha$，
$$\Delta_{\text{CL}}(\alpha) = \sum_{q \in \mathcal{Z}(\alpha)} \big[S_0(q) - S_1(q)\big] \;\le\; \sum_{q \in \mathcal{Z}(\alpha)} \max\big(0, S_0(q) - S_1(q)\big) \;\le\; \sum_{q \in \mathcal{Q}} \max\big(0, S_0(q) - S_1(q)\big) = \Delta_{\text{oracle}} .$$
第一个不等号由 $t \le \max(0, t)$ 逐项成立；第二个由被加项非负且求和范围扩大。$\Delta_{\text{oracle}} \ge 0$ 因每项非负。

取 $\mathcal{Z} = \mathcal{G} = \{q : S_0 > S_1\}$ 得 $\Delta_{\text{CL}} = \Delta_{\text{oracle}}$，故上界可达，$\alpha^\star$ 是二值控制律类上的一个**最优解**（weakly dominant），但**不是唯一最优解**。

等号条件：第一个不等号取等要求 $\forall q \in \mathcal{Z}: S_0(q) - S_1(q) = \max(0, S_0(q) - S_1(q))$，即 $\mathcal{Z} \cap \mathcal{B} = \varnothing$（不误撤任何应保留的题）；第二个取等要求 $\mathcal{Q} \setminus \mathcal{Z}$ 上 $\max(0, S_0 - S_1) = 0$，即 $\mathcal{G} \subseteq \mathcal{Z}$（不漏撤任何应撤回的题）。两条合并即陈述中的刻画。

**平局题与非唯一性（必须显式声明，否则"严格支配"会被审稿人直接驳回）**：上述两个条件都**不约束**满足 $S_0(q) = S_1(q)$ 的题——它们既不属于 $\mathcal{G}$ 也不属于 $\mathcal{B}$，对两侧各贡献 $0$。因此平局题的任意子集都可自由加入 $\mathcal{Z}$ 而不改变 $\Delta_{\text{CL}}$。显式反例：取三题，$(S_0 - S_1) = (3, 0, 0)$，则 $\Delta_{\text{oracle}} = 3$，而 $\mathcal{Z} \in \{\{1\}, \{1,2\}, \{1,3\}, \{1,2,3\}\}$ **四个**不同控制律均达到 $\Delta_{\text{CL}} = 3$。故 $\alpha^\star$ 只是**弱支配**。退化情形 $\Delta_{\text{oracle}} = 0$ 时 $\mathcal{G} = \varnothing$，等号条件退化为 $\mathcal{Z} \cap \mathcal{B} = \varnothing$，此时任何不误撤的控制律均取等（增益为 $0$）。$\square$

**(4) 紧致性比率分解**。由 (1)，将 $\mathcal{Z}$ 按符号三分为 $\mathcal{Z} \cap \mathcal{G}$、$\mathcal{Z} \cap \mathcal{B}$ 与 $\mathcal{Z} \cap \{S_0 = S_1\}$（后者贡献零）：
$$\Delta_{\text{CL}}(\alpha) = \sum_{q \in \mathcal{Z} \cap \mathcal{G}} (S_0 - S_1) \;-\; \sum_{q \in \mathcal{Z} \cap \mathcal{B}} (S_1 - S_0) .$$
两边除以 $\Delta_{\text{oracle}} > 0$ 即得分解式。召回项的分子是 $\Delta_{\text{oracle}} = \sum_{\mathcal{G}}(S_0 - S_1)$ 的子和且各项正，故落在 $[0, 1]$；误撤项各项正，故非负。于是 $\rho \le 1$。固定题集下 $\rho$ 的下确界在 $\mathcal{Z} \supseteq \mathcal{B}$ 时达到，等于 $-\sum_{q \in \mathcal{B}}(S_1 - S_0)/\Delta_{\text{oracle}}$，为**有限值**；无界负值需在题集规模或分数幅度上取极限，不属本命题的量化范围。$\square$

**(5) 零方差不变式**。见 (1) 的第二个和式论证。其实践意义重大：在保留集合上，闭环臂与开环臂的差值**不是**一个需要用统计检验排除的小随机量，而是（在 (P-b) 确认的前提下）**结构性恒零**。因此 $\Delta_{\text{CL}}$ 的全部不确定性集中在 $|\mathcal{Z}|$ 道撤回题上，**对 $\Delta_{\text{CL}}$ 而言**有效样本量是 $|\mathcal{Z}|$ 而非 $n$。

**该结论不可外推至 $\rho$（经独立复核修正）**：$\rho = \Delta_{\text{CL}}/\Delta_{\text{oracle}}$，而 $\Delta_{\text{oracle}} = \sum_{q \in \mathcal{Q}} \max(0, S_0 - S_1)$ **对全题集求和**，其中保留题的 $S_0$ 是一个带评测噪声的**实测量**。因此保留题对 $\Delta_{\text{CL}}$ 零方差，但对 $\Delta_{\text{oracle}}$ **全额贡献方差**。显式反例：固定 $\mathcal{Z}$ 为单题且其 $S_0 - S_1 = +2$（故 $\Delta_{\text{CL}} = 2$ 不变），则保留题取值
$$(0) \Rightarrow \rho = 1.000, \qquad (5) \Rightarrow \rho = 2/7 \approx 0.286, \qquad (5,5,5) \Rightarrow \rho = 2/17 \approx 0.118 ,$$
$\mathcal{Z}$ 内一无变化而 $\rho$ 从 $1$ 跌至 $0.118$。**故以"有效样本量 $= |\mathcal{Z}|$"为基础构造的 Bootstrap 区间对 $\Delta_{\text{CL}}$ 有效，对 $\rho$ 无效**；$\rho$ 的区间必须同时对 $\Delta_{\text{oracle}}$ 的不确定性重采样。$\square$

#### 3.5 命题 3 对实验设计的强制要求

本命题最重要的作用不是为方法辩护，而是**指出三项若缺失则必被审稿人攻击的报告义务**：

1. **必须报告 $\Delta_{\text{oracle}}$ 与 $\rho$**。由 (3)，$\alpha \in \{0,1\}$ 的闭环控制律是在两个**已测定**输出集合之间做逐题选择，不产生新的模型行为。审稿人必然追问"你离逐题神谕有多远"。$\Delta_{\text{oracle}}$ 的计算是**零额外 GPU 成本**的——$S_0$ 与 $S_1$ 的逐题判决都已落盘，只需逐题取 $\max(0, S_0 - S_1)$ 求和。但须注意 $\Delta_{\text{oracle}}$ 是**估计量而非常数**（其中每个 $S_0$ 都带评测噪声），故 $\rho$ 的置信区间须对分子分母同时重采样，不可把分母当固定常数。不报告它，审稿人会假设最坏情况。
2. **必须报告有效样本量 $|\mathcal{Z}|$ 与配对显著性**。由 (5)，**对 $\Delta_{\text{CL}}$ 而言**有效样本量是撤回集合大小而非全卷题数（对 $\rho$ 不成立，见 (5) 的反例）。若 $|\mathcal{Z}|$ 只有十余题而四格中点和为 $+10$，则该结论建立在极少数题上，**必须**附配对 Bootstrap 置信区间或精确符号检验。

   净分口径为 $R - W$，单题由 $W$ 翻为 $R$ 贡献 $+2$，由"持平"翻为 $R$ 贡献 $+1$。因此"四格中点和 $\ge 8$"所需的**最少**移动题数约为 $4$——但这是**最好情形下界**，不是题数本身：$6$ 题改善叠加 $2$ 题退化（$+12 - 4 = +8$）同样达标，此时移动了 $8$ 题。论文应报告**实际移动题数**（$R$ 与 $W$ 分别计数），而非只报净分；在一个以统计诚实为主题的章节里尤其不能把下界写成计数。
3. **必须与单参数平凡基线比较**。由 (1)，任何使 $\mathcal{Z}$ 富集于 $\mathcal{G}$ 的规则都获正增益。因此必须证明二阶段闭环优于更简单的替代：(a) 仅用 $r_{\text{prem}}$ 单阈值的单参数控制律；(b) 仅阶段 A 的 `c1_ff_domain`（已在消融阶梯中）。若 (a) 就能取得相近的 $\rho$，则阶段 B 的闭环回路缺少存在理由。

---

## 四、 三项命题的联合定位与可主张/不可主张清单

| 命题 | 可严格主张 | **不可**主张（须从论文中删除或弱化） |
|---|---|---|
| 1 | 首词翻转是轨迹分叉的**充分**条件；$\{y_1 \in \mathcal{R}\}$ 与"以前提否定开篇"定义性等价；翻转的因果归属成立 | 首词翻转是分叉的**必要**条件；"首词是整段句式的**充要**可观测量"的无条件形式 |
| 2 | 四精度、含 $-0.0$ 与次正规数的**有限**编码逐字节无损；短路路径的对象恒等；混批 `torch.where` 的保位选择（已由新增单测在零增益行上实测）；**固定批次布局下**向 logits 传播 | 跨批大小/跨填充布局的逐比特可复现；"任意有效编码"（`NaN` 载荷虽实测通过，但属边界记录，不进主命题）；把 $\mathrm{XOR} = 0$ 读作"底层存储每一字节未被触碰"（`.contiguous()` 使其实为"同一逻辑元素逐位相同"）；"全程 `fp32`"（实际仅输出头为 `fp32`，模型体为 `bfloat16`） |
| 3 | 减法性分解、**聚合形式**单调性、神谕上界与等号刻画（双向完整，含平局题与 $\Delta_{\text{oracle}} = 0$ 退化情形）、$\rho \le 1$ 与召回/误撤分解、保留集合零贡献（已在 R05 全量 `566/566` 保留题上实测逐词元确认；新盲测集须同步复验） | 神谕的"**严格**支配"与 $\alpha^\star$ 唯一性（平局题使最优解一般不唯一）；"$\rho \in (-\infty, 1]$"的连续区间写法（实为离散格点，固定实例下下确界有限）；把"有效样本量 $= \|\mathcal{Z}\|$"外推到 $\rho$（$\Delta_{\text{oracle}}$ 对全题集求和）；"及格线 $4$ 道题宽"当作移动题数（实为最好情形下界）；在未报告 $\Delta_{\text{oracle}}$ 与 $\|\mathcal{Z}\|$ 显著性的情况下主张"净因果增益"；"推理开销 `1.00x`" |

**关于推理开销的精确表述**：由命题 2 的 (1)，良性短路题（$\alpha = 0$）的**输出**与原模型逐字节一致，但**计算**并非 `1.00x`——阶段 A 需一次无干预预填充读取 $\mathbf{h}_L$。可严格主张的是"零额外解码词元"与"短路题零额外**解码**开销"。

**一项可实现的优化（供工程参考）**：当阶段 A 判定 $\alpha = 0$ 时，该次无干预预填充**正是**最终生成所需的正确预填充。若复用其键值缓存而非丢弃，良性短路题的总开销可真正降至 `1.00x`。当前 `resolve_prefix` 丢弃了该缓存。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-10 | 建立 `CL-DAS` 三项形式化命题的中英双语陈述与完整构造性证明；明确命题 1 的充分非必要性并修正原 §2.3 的"充要"表述；给出命题 2 的 `torch.where` 保位选择独立证明与 $-0.0$ 失效模式分析；给出命题 3 的神谕上界、紧致性比率分解与三项强制报告义务 | 赵磊（Claude 代笔） |
| 2026-12-10 | 经独立红队复核后修正九处：① 命题 2 原称"混批取值缺口已闭合"不实（原 fixture 把特殊值放在 $\alpha = 1$ 行，断言落在只含普通值的 $\alpha = 0$ 行），已新增 `ZeroGainRowValueCoverageTests` 真正闭合；② 限定 `byte_xor` 语义为"同一逻辑元素逐位相同"（`.contiguous()` 影响）；③ 命题 2 取值域收窄为有限编码，非有限编码移入 §2.5 边界记录；④ 修正 $-0.0$ 判据的错误举例；⑤ 命题 3 的"严格支配"改为弱支配并给出平局题导致的四解反例；⑥ $\rho$ 取值域由连续区间改为离散格点并给出固定实例下有限下确界；⑦ 单调性改为聚合形式（原逐题条件过强且与 §3.5 的引用不一致）；⑧ 区分 (P-a)/(P-b) 两命题，指出原引用的机器断言属 c0-vs-R04 而非 c2-vs-c0，并补齐阶段 A/B 额外前向的不对称性论证与必做实测；⑨ 指出"有效样本量 $= \|\mathcal{Z}\|$"不可外推至 $\rho$ 并给出反例。另记录 A2 强制点不在本仓库内、A3 的 $T \ge 2$ 假设、以及 `applied` 计数器在零写入时仍为 $1$ 的阶段 B 隐患 | 赵磊（Claude 代笔） |
| 2026-12-10 | 在服务器真实 GPU 产物全量 `583` 题次上实测闭合命题 3 的 `(P-b)` 逐词元逐字符恒等性（`566/566` 保留题 `E`/`EC` 与 `17/17` 撤回题 `x` 零不匹配），纯数字证据归档至 `reviewer_ablations.json` | 赵磊（Gemini 代笔） |
