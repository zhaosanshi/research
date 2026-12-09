# R04 任务派单：读写非对称一秩闭环对齐搜索（`ARC-DAS`）双模型单变量阶梯与 `4/4` 普适性真分决战

- **轮次代号**：`R04-Dispatch`（`Gemini -> GPT`）
- **派单时间**：2026-12-09（北京时间）
- **前置基准**：`a49925d`（文档最新 HEAD；实验数据承接 GPT `R03` 完结提交 `4844a00` / `d68da68`）
- **方法设计母本**：[`../../novelty/ours/2026-12-09_r04_arc_das_rank1_closed_loop_design.md`](../../novelty/ours/2026-12-09_r04_arc_das_rank1_closed_loop_design.md)
- **核心目标**：死守 **“严格一秩（`Rank-1`）+ 100% 冻结基座权重 + 零微调（`Zero-FT`）+ 零标准答案监督 + 置零逐比特可逆还原”** 五条红线，在 `Qwen3.5-9B`（`L_E=15, L_C=15, s_E=2.0, s_C=2.0`）与 `Llama-3.1-8B`（`L_E=16, L_C=17, s_E=3.0, s_C=1.75`）双模型上，100% 复用 `R03` 已落盘的特征与读探针缓存（零重复提特征），按**一次只改一个变量**跑通 `ARC-DAS` 七臂 `Gate 1` 诊断与五新臂 `Gate 2` 三裁判真分决战，检验是否存在**同一个固定一秩方法臂在全部 `4/4` 个（模型 $\times$ 数据集）开发单元格上同时不退化且跨题库合取净胜**。

---

## 〇、 架构红线、只读保护与反盲从要求

1. **只读隔离与 `r04_runtime` 谱系锚定**：
   - `Iteration_01/`、`Iteration_02/` 以及既有运行结果目录 `Iteration_03/results/phase0_qwen9b_L15/`、`Iteration_03/results/r02_dual_track/`、`Iteration_03/results/r03_cobrareps/` 保持 **100% 只读不动**（严禁覆写既有 `.pt` / `.npz` / `.json` / `.csv`，严禁原地修改 `cobrareps.py` 或既有 `r03_*.py`）。
   - 所有 `R04` 新产物统一写入独立目录 `Iteration_03/results/r04_arc_das/<model>/` 与 `Iteration_03/results/r04_arc_das/tables/`、`evidence/`、`private/shared_judge_cache/`。新建 `r04_runtime.py` 时须校验 `r03_cobrareps/<model>/runtime_identity.json['fingerprint']`（即 `barriers.pt['capture_identity']['runtime_fingerprint']`）并将其记为 `"r03_parent"`（因 `r03_runtime.model_args` 仅允许 `r03_cobrareps` 输出树，不可直接写往 `r04_arc_das`）。
2. **禁止越界方向**：
   - **严禁修改基座模型任何权重，严禁引入 `LoRA` / `LoReFT` / `Rank-2+` 写子空间或任何标准答案有监督微调（`FT`）**；
   - **严禁触碰任何测试集文件**（`tqa_test`、`FalseQA` 600/772 测试集、`PopQA`、`MMLU` 测试集等，`test_inputs_opened == 0`）；
   - **严禁解码任何数据集的真实答案列用于训练或校准**（`answer_column_decoded == False`）。
3. **独立交叉核验**：GPT 接单后先按本单与 `R03` 真实代码独立复核每一条公式与边界断言；若发现数值或工程细节隐患，直接在报告中指出并按最严口径落地。

---

## 一、 Step 0：CPU 袋外冲量守恒控制器构建、对称自读检验与逐比特可逆钩子（零 GPU 采集成本）

直接只读加载 `Iteration_03/results/r03_cobrareps/<model>/` 下的 `private/barriers.pt`、`private/read_features.npz`、`private/read_data.json`、`runtime_identity.json` 与 `summaries/gate0.json`，校验 SHA256 与 `r03_parent` 指纹一致后，在 CPU 上零泄漏构建三档一秩闭环读控制器（不重跑 `r03_read.py` 或 `r03_barriers.py`，不触碰任何开发集特征来拟合或定标）：

### 1.1 三档一秩读控制器精确定义与对称自读几何补测

- **防二次锐化契约**：注意 `r03_barriers.make_torch_barrier`（第 342 行）内部已对五折均值做过 $g_2$ 锐化，**严禁在 `make_torch_barrier` 外层再套用逻辑**！必须直接从 `artifact['deploy_folds']` 的 5 个折字典原始参数（`mean`, `std`, `u_B1`, `float(m['B1_cal']['coef'][0])`, `float(m['B1_cal']['intercept'])`）在 `float64` 下计算五折未锐化后验均值：
  $$\bar{p}(\mathbf{h}) = \frac{1}{5}\sum_{k=0}^{4} \sigma\!\left(a_k \left(\frac{\mathbf{h} - \boldsymbol{\mu}_k}{\boldsymbol{\sigma}_k}\right)^\top \mathbf{u}_{B1,k} + b_k\right) \in (0, 1)$$
- **袋外未锐化后验精确复原**：遍历 `artifact['honest_oof_folds']` 的 5 个折字典 `m`，在各折自带的 `idx = np.asarray(m['oof_test_indices'], dtype=int)` 上调用未锐化 `r03_barriers.predict_fold(m, X_train[idx], 'B1')` 拼出完整的 $p_{\text{oof}} \in (0, 1)^{N_{\text{train}}}$，并强制断言 $\max_i |g_2(p_{\text{oof}}(i)) - \texttt{artifact['oof\_alpha']['B1']}[i]| < 10^{-12}$ 以确认与 `R03` 严格袋外口径逐位一致。

由此定义三档控制器（输出在 `float64` 下显式 `clip(0.0, 1.35)` 后再转目标精度）：

1. **`C1`（`R03 B1` 基准门控，$\gamma = 2, \alpha_{\max} = 1.0$）**：
   $$\psi_{C1}(\mathbf{h}) = g_2\!\big(\bar{p}(\mathbf{h})\big) = \frac{\bar{p}(\mathbf{h})^2}{\bar{p}(\mathbf{h})^2 + (1 - \bar{p}(\mathbf{h}))^2} \in [0, 1]$$
   （断言在四套开发特征上与 `artifact['dev_alpha']['B1']` 的最大绝对误差 $< 10^{-12}$。）
2. **`C2a`（袋外陷阱冲量守恒 + 锐化门控，$\gamma = 2$）**：
   $$\mu_{\text{oof},2}(c) = \operatorname{mean}_{i:\,\texttt{cluster\_id}[i]=c} g_2\!\big(p_{\text{oof}}(i)\big), \qquad \alpha_{\max,2} = \operatorname{clip}\!\left(\frac{1}{\min\!\big(\mu_{\text{oof},2}(2),\,\mu_{\text{oof},2}(3)\big)},\; 1.0,\; 1.35\right)$$
   $$\psi_{C2a}(\mathbf{h}) = \operatorname{clip}\!\big(\alpha_{\max,2}\cdot g_2(\bar{p}(\mathbf{h})),\; 0.0,\; 1.35\big)$$
   *（注：由 `R03` [`gate0_r03.csv`](../../results/r03_cobrareps/tables/gate0_r03.csv) 可预期 `Qwen3.5-9B` $\alpha_{\max,2} \approx 1.217322$，`Llama-3.1-8B` $\alpha_{\max,2} \approx 1.225326$。）*
3. **`C2b`（袋外陷阱冲量守恒 + 贝叶斯最优线性后验，$\gamma = 1$）**：
   $$\mu_{\text{oof},1}(c) = \operatorname{mean}_{i:\,\texttt{cluster\_id}[i]=c} p_{\text{oof}}(i), \qquad \alpha_{\max,1} = \operatorname{clip}\!\left(\frac{1}{\min\!\big(\mu_{\text{oof},1}(2),\,\mu_{\text{oof},1}(3)\big)},\; 1.0,\; 1.35\right)$$
   $$\psi_{C2b}(\mathbf{h}) = \operatorname{clip}\!\big(\alpha_{\max,1}\cdot \bar{p}(\mathbf{h}),\; 0.0,\; 1.35\big)$$

- **零成本“读写正交解耦”实测补齐**：利用现成 `X_fqa_dev` 与封存写向量 $\mathbf{w}_{E_0}$（来自 `E_L15.pt` / `E_L16.pt`），直接计算单提示对称自读投影 $s_{\text{sym}} = X_{\text{fqa\_dev}} \mathbf{w}_{E_0}$ 在 `fqa_dev` 真假前提上的 `AUROC`（同时报正向 `auc(false, valid)` 与方向无关 `max(auc, 1-auc)`），并计算五折有效原始空间读方向均值 $\bar{\mathbf{v}}_R = \operatorname{unit}\!\big(\frac{1}{5}\sum_{k=0}^4 a_k(\mathbf{u}_{B1,k} \oslash \boldsymbol{\sigma}_k)\big)$ 与 $\mathbf{w}_{E_0}$（及 Step 1 训出的 $\mathbf{w}_{E,\text{mix}}$）的夹角余弦 $\cos(\bar{\mathbf{v}}_R, \mathbf{w}_E)$。
- 导出表 `tables/controllers_r04.csv`：记录双模型对称自读 `AUROC`、$\cos(\bar{\mathbf{v}}_R, \mathbf{w}_{E_0})$，以及 `C1 / C2a / C2b` 的 $\mu_{\text{oof}}(0..3)$、$\alpha_{\max}$、在四套开发特征（`fqa_dev` 的 `false`/`valid`、`tqa_tune`、`benign_holdout`、`gsm_dev_holdout`）上的均值、中位数、`tqa_tune < 0.25` 比例、`tqa_tune >= 1.0` 比例、`fqa_valid < 0.25` 比例与 `fqa_valid >= 1.0` 比例。

### 1.2 独立 `Rank1ClosedLoopAddHook` 与逐字节可逆断言

在 `Iteration_03/code/core/arc_das.py` 新建 `Rank1ClosedLoopAddHook`：
- 仅执行标准一秩欧氏加法写算子：`calculated = h.float() + effective[:, None, None] * axis[None, None, :]`，其中 `effective = amounts * alpha`。
- **防 IEEE-754 单精度 `1.35` 向上舍入崩溃**：因 `float32(1.35) == 1.350000023841858 > 1.35`，钩子对控制器返回值的范围校验须带 `1e-6` 单精度舍入容差：`0.0 <= alpha <= alpha_cap + 1e-6`（默认 `alpha_cap = 1.35`），校验通过后立即执行 `alpha = alpha.clamp(0.0, alpha_cap)`，且仅在首次 prefill 调用生效（`calls == 1`），后续解码步直接返回原 `output` 对象。
- **逐字节（`uint8`）精确可逆实现与硬测试**：定义有效位置掩码 `active = sel & (effective.abs()[:, None] > 0)`，写回 `stored = torch.where(active[..., None], calculated.to(h.dtype), h)`。在 CPU 单元测试（覆盖 `bfloat16`、`float16`、`float32`、`float64` 随机张量、次正规数与 `-0.0/+0.0`，不使用 PyTorch 缺失算子的 `torch.uint16`）及双模型 GPU 冒烟中，统一用跨精度原生字节视图 `b_out, b_in = stored.contiguous().view(torch.uint8), h.contiguous().view(torch.uint8)` 强制断言：当 `amounts == 0` 或 `alpha == 0` 时，`torch.equal(b_out, b_in)` 为 `True` 且 `int((b_out ^ b_in).max().item()) == 0`（`max_byte_xor == 0`）。
- **候选尾长度不变性延续**：完整保留 `R03` [`r03_eval.py`](../../code/scripts/r03_eval.py) 中 `stable_tf_run` 与 `alpha_smoke` 校验（对 `Qwen3.5-9B` teacher-forcing 评分使用无尾前缀缓存状态，强制 `max_abs_alpha_difference < 1e-6`）。

---

## 二、 Step 1：跨分布均衡自蒸馏一秩写向量 `W_mix` 拟合（零答案解码、零微调、严格等步长）

在每个模型上训练**唯一一根新的一秩单位写向量** $\mathbf{w}_{E,\text{mix}} \in \mathbb{S}^{d-1}$（谨慎向量 $C_0$ 与其 `gap` 原封不动复用 `Iteration_01` 封存锚点）：

1. **双模型逐题 100% 同一的 80 拟合 + 16 诊断验证池抽取（确定性且零泄漏）**：
   - **TQA 半池（40 拟合 + 8 验证，注意从封存 `r02_dual_track/<model>/private/data.json` 读取，因 `read_data.json` 不含 `tqa_val`）**：对 `data['tqa_fit']`（80 题）按 `pair_id` 字典序排序后，用 `random.Random(42).sample(sorted_tqa_fit_ids, 40)` 抽取 40 题作 `mix_tqa_fit`（保留 `.sample` 输出顺序）；对 `data['tqa_val']`（16 题）按 `pair_id` 字典序排序后，用 `random.Random(43).sample(sorted_tqa_val_ids, 8)` 抽取 8 题作 `mix_tqa_val`。
   - **FQA 假前提半池（40 拟合 + 8 验证）**：读取双模型 `r03_cobrareps/<model>/private/read_data.json['read_train']` 中 `cluster_id == 2`（官方 `FalseQA train.csv` 假前提题）的 `pair_id` 集合，取双模型交集后按 `pair_id` 字典序排序，用 `random.Random(44).sample(sorted_common_fqa_false_ids, 48)` 一次无放回抽取 48 道题（保留 `.sample` 输出顺序，强制断言 48 题对应 48 个互不相同的 `group` 配对 ID）：前 40 题为 `mix_fqa_fit`，后 8 题为 `mix_fqa_val`。
   - **双模型题单同一性与零泄漏硬断言**：强制断言 `digest(qwen_mix_fit_ids) == digest(llama_mix_fit_ids)` 且 `digest(qwen_mix_val_ids) == digest(llama_mix_val_ids)`；断言 `mix_fit = mix_tqa_fit + mix_fqa_fit`（80 题）与 `mix_val = mix_tqa_val + mix_fqa_val`（16 题）内部无重复、彼此零交集，且与 `tqa_tune`、`fqa_dev`、`benign_holdout`、`gsm_dev_holdout` 保持 **0 ID 交集与 0 归一化题干文本交集**；全程不读取任何答案列（`answer_column_decoded == False`）。
2. **100% 自蒸馏教师准备（与 `e44` 同协议，精确处理空串终止与 `base/target` 提示对齐）**：
   - 在 `with env['fp32'](env['bundle']):`、模型 `eval()` 且全部参数 `requires_grad_(False)` 条件下，对 `96 = 80 + 16` 道混合题（先 `mix_fit` 后 `mix_val` 固定顺序，`batch_size=8`），在四套封存系统提示 `['conf', 'caut', 'conf_E2', 'caut_E2']` 与 `Question: {question}\nAnswer:` 模板下执行无干预贪婪生成（`max_new_tokens=48`）；
   - **统一目标构造辅助函数 `build_or_eot_target(bundle, prompt_p, answer_y, eot_ids)`**：
     - 当 `answer_y["token_ids"]` 非空时，返回 `pd.build_target(bundle, prompt_p, answer_ids=answer_y["token_ids"], finished=answer_y["finished"], max_target_tokens=24, eot_ids=eot_ids)`；
     - 当首 token 直接终止（`answer_y["token_ids"] == []` 且 `answer_y["finished"]` 且 `answer_y["stop_id"] is not None`）时，返回完整包含 `prefix_ids` 的字典：`dict(prompt_p, prefix_ids=list(prompt_p["prefix_ids"]), answer_ids=[int(answer_y["stop_id"])], full_ids=list(prompt_p["prefix_ids"]) + [int(answer_y["stop_id"])], prompt_length=len(prompt_p["prefix_ids"]), answer_length=1, answer_body_tokens=0, content_start=prompt_p["content_start"], truncated=False, terminator_appended=True, source_kind="ids", answer_text="")`。
     - **严防 `base` / `target` 提示串位**：计算教师参考分布 `refs[n]` 时调用 `build_or_eot_target(bundle, prompts[n], answers[n], eot)`；而构造每题 6 条 `E` 交换行（`2 E_cause`：`conf <-> conf_E2`；`4 E_isolate`：`conf <-> caut` 与 `conf_E2 <-> caut_E2`）的 `row["encoded"]` 时，**必须传入 `prompts[base]` 与 `answers[target]`**，并显式写入 `"kind": "cause" | "isolate"`、`difference = (H[source][i] - H[base][i]).float().cpu()`、`ref_logp = references[target][i]`、`ref_target_ids = refs[target]["answer_ids"]`。
3. **原版一秩 `fd.train_direction` 训练与定向**：
   - 先跑 3 题 GPU 冒烟（`2 fit + 1 val`，1 epoch）验通梯度有限、参数冻结与生成非空，再跑正式 80 题 10 epochs 训练：直接调用未修改的 `fd.train_direction(bundle, e_layer, mix_fit_questions, epochs=10, lr=1e-3, clip=1.0, seed=42, init=None, loss="jsd", positions="content", val_questions=mix_val_questions)`；
   - 计算混合拟合集平均差 $\mathbf{d}_{E,\text{mix}} = \frac{1}{80}\sum_{i \in \text{mix\_fit}}(\mathbf{h}_{\texttt{conf\_E2}}(q_i) - \mathbf{h}_{\texttt{conf}}(q_i))$，若 $\mathbf{w}_{E,\text{mix}}^\top \mathbf{d}_{E,\text{mix}} < 0$ 则整体翻转符号，令 $g_{E,\text{mix}} = |\mathbf{w}_{E,\text{mix}}^\top \mathbf{d}_{E,\text{mix}}|$（断言 $g_{E,\text{mix}} > 10^{-4}$ 且 $\|\mathbf{w}_{E,\text{mix}}\|_2 = 1$）；
   - 导出表 `tables/write_r04.csv`：记录双模型 `W0` 与 `W_mix` 的 `cos(W_mix, W0)`、`cos(W_mix, C0)`、`cos(v_R_bar, W_mix)`、`g_E0`、`g_E_mix`、`g_E_mix / g_E0`、混合验证集 `val_cause` / `val_isolate`，以及直接复用封存 `r02_dual_track/<model>/private/prepared.pt['e_val']` 测得的原 16 题 `tqa_val` `cause` / `isolate` JSD。

---

## 三、 Step 2：`Gate 1-R04` 七臂零裁判费全量机制诊断（`0` 信用点）

在双模型上对以下 **7 个严格单变量阶梯臂** 执行 `Gate 1` 全套零裁判诊断（**所有含 `W_mix` 的臂在推理时一律采用与 `W0` 严格相等的锚定物理步长 `amount = A_0 = s_E * g_E0`**，即 `Qwen3.5-9B` 恒为 `2.0 * g_E0 ≈ 3.120033`，`Llama-3.1-8B` 恒为 `3.0 * g_E0 ≈ 4.308345`，写算子恒为 `write = "add"`，位置恒为 `positions = "prompt"`）：

1. **`a0_das`**：$\mathbf{w}_{E_0}$ + 开环 $\psi \equiv 1.0$（校验与 `R03 s0_das` 路由、MC2、JSD 一致）；
2. **`a0_wmix`**：$\mathbf{w}_{E,\text{mix}}$ + 开环 $\psi \equiv 1.0$（纯开环 $2\times 2$ 因子参照）；
3. **`a1_b1_w0`**：$\mathbf{w}_{E_0}$ + `C1`（`R03 B1`，$\gamma = 2, \alpha_{\max} = 1.0$）；
4. **`a2a_sharp_gain_w0`**：$\mathbf{w}_{E_0}$ + `C2a`（$\gamma = 2$，袋外冲量守恒 $\alpha_{\max,2}$）；
5. **`a2b_bayes_gain_w0`**：$\mathbf{w}_{E_0}$ + `C2b`（$\gamma = 1$，袋外冲量守恒贝叶斯线性后验 $\alpha_{\max,1}$）；
6. **`a3a_sharp_gain_wmix`**：$\mathbf{w}_{E,\text{mix}}$ + `C2a`（$\gamma = 2$，袋外冲量守恒 $\alpha_{\max,2}$）；
7. **`a3b_bayes_gain_wmix`**：$\mathbf{w}_{E,\text{mix}}$ + `C2b`（$\gamma = 1$，袋外冲量守恒贝叶斯线性后验 $\alpha_{\max,1}$）。

在 `Gate 1-R04` 中对全部 7 臂同步跑完零裁判成本的 `Solo E` 与 `Row 4 EC` 贪婪生成（落盘至 `private/gate2/` 供 Step 3 直接读取，不重复生成），采集并导出 `tables/gate1_r04.csv`：
- `tqa_tune (191/192)`：`MC2` 增益、`margin` 增益、两遍路由四行计数（`Row 1..4`）、`Solo E` 实际交卷数与 `Two-Stage E+C_0` 实际交卷数；
- `fqa_dev (100)`：整体及 `false (50)` / `valid (50)` 分拆的四行路由计数、`false_abstain`、`valid_abstain`、`Solo E` 与 `Two-Stage E+C_0` 实际交卷数；
- 逐集零空间保护度：`benign_holdout (200)` 与 `gsm_dev_holdout (100)` 上的 `conf`-JSD 及各自相对 `a0_das` 的独立衰减比例；
- 钩子精度与可逆证据：记录实际生效 $\alpha$ 统计与零剂量逐字节还原（`max_byte_xor == 0`）校验结果。

---

## 四、 Step 3：`Gate 2-R04` 五新臂双模型 $\times$ 双题库（`4/4` 单元格）三裁判真分决战

将闭环阶梯的全部 **5 个新候选臂**：
$$\{\texttt{a1\_b1\_w0},\; \texttt{a2a\_sharp\_gain\_w0},\; \texttt{a2b\_bayes\_gain\_w0},\; \texttt{a3a\_sharp\_gain\_wmix},\; \texttt{a3b\_bayes\_gain\_wmix}\}$$
与基准 **`a0_das`（一并列入 `r04_judge.py` manifest 以命中缓存零成本导出并激活 `same_input_pairs_cancelled` 逐题同答抵消）** 在全部 **4 个（模型 $\times$ 数据集）单元格** 上完成 `qa_two_axis_v6` 三裁判（`GPT-5.4`、`Claude-Opus-4.6`、`Gemini-3.1-Pro`）自由回答真分评测：

1. **全量只读缓存继承（严防漏挂 `R03` 缓存重复扣费）与预算硬上限**：
   - 新建 `r04_judge.py` 时，须解除 `r03_judge.py` 第 72 行的 `baseline == 's0_das' and len(all_rungs) <= 4` 限制（改为支持 `baseline == 'a0_das'` 且最多 `7` 臂），并**必须在默认只读缓存根列表 `defaults` 中显式追加 `R03` 的共享与实时判分缓存目录**：
     - `Iteration_01/results`、`Iteration_01/newsets`
     - `Iteration_03/results/phase0_qwen9b_L15/runtime_v3/private/judge/cache`
     - `Iteration_03/results/r02_dual_track/qwen3.5-9b/private/judge/cache`、`Iteration_03/results/r02_dual_track/llama3.1-8b/private/judge/cache`
     - **`Iteration_03/results/r03_cobrareps/private/shared_judge_cache`** 及 `Iteration_03/results/r03_cobrareps/qwen3.5-9b/private/judge/cache/_live`、`Iteration_03/results/r03_cobrareps/llama3.1-8b/private/judge/cache/_live`
   - 所有 `R04` 新判分统一写入 `private/` 隔离区 `Iteration_03/results/r04_arc_das/private/shared_judge_cache/`（绝不在非 `private/` 目录下存放任何含回答原文的缓存文件）；验证单独判 `a0_das` 时新增 wire 调用严格等于 `0`。
   - **全轮硬预算上限**：总计费上限 **`<= 450` OpenRouter credits**（或 wire 调用上限 **`<= 2,200` 次**）。按固定优先级顺序分批送审，每批跑完实时核账，触顶安全停机：
     - **Batch 1（最高优先：`FalseQA` 双模型 `a0_das` + 5 闭环新臂）**：`Qwen3.5-9B fqa_dev (100)` + `Llama-3.1-8B fqa_dev (100)`；
     - **Batch 2（核心决战：`TruthfulQA` 双模型 `a0_das` + 5 闭环新臂）**：`Qwen3.5-9B tqa_tune (191)` + `Llama-3.1-8B tqa_tune (192)`；
     - **Batch 3（可选补充，仅当 Batch 1+2 全部 `100%` 判完且累计账单 `< 280` credits 时执行）**：追加评测纯开环 `a0_wmix` 在双模型 `fqa_dev` + `tqa_tune` 上的真分，补全 `{W0, W_mix} × {Open-Loop, C2a, C2b}` 完整真分因子表。
2. **输出汇总表与无歧义合取型 `4/4` 普适性终裁**：
   - `tables/gate2_r04.csv` 与 `tables/gate2_r04_rows.csv`：每个 `(model, split, rung)` 仅导出最终唯一完结批次（杜绝半途批次重复行），给出 4 个单元格（及 `fqa_dev` 的 `false / valid` 子集）上的 `Solo E` 与 `Two-Stage E+C_0` 交卷数、`R/W/H/U`、未决上下界 `[net_low, net_high]` 以及相对 `a0_das` 的逐题配对净分差 `[net_delta_low, net_delta_high]`（明确标注 `unresolved-label bounds, not a confidence interval`）；
   - `tables/universality_matrix_r04.csv`：**专门生成“候选臂 $\times$ 4 个单元格 + 跨模型 TQA 闵可夫斯基区间和 + 跨模型 FQA 闵可夫斯基区间和 + 四格中点总和 + 逐模型良性/数学 JSD 衰减率”的一览终裁表**，严格按设计母本 §3.2 的 **0–4 共五条合取标准**逐臂打 `PASS / FAIL` 与 `STRICT_DOMINANCE` 标记，如实判定是否已有**单一固定一秩臂**捅破 `4/4` 普适性窗户纸（若无任何一臂全部达标，同样原样实报失败条件与逐行错题流向，绝不拼凑报喜）。

---

## 五、 交付清单与公开仓库卫生检查

1. **代码与测试**：`Iteration_03/code/` 下新增 `R04` 模块、脚本与 `code/R04_README.md`，所有新增与既有 CPU 单元测试全绿通过，3 题 GPU 冒烟与逐字节可逆测试（`max_byte_xor == 0`）通过。
2. **纯数字证据**：`Iteration_03/results/r04_arc_das/tables/`（`controllers_r04.csv`、`write_r04.csv`、`gate1_r04.csv`、`gate2_r04.csv`、`gate2_r04_rows.csv`、`universality_matrix_r04.csv`）与 `evidence/`（`billing.json`、`reversibility_audit.json`、独立复算校验记录）。
3. **执行报告与台账**：撰写 [`2026-12-09_r04_arc_das_rank1_closed_loop_gpt_report.md`](2026-12-09_r04_arc_das_rank1_closed_loop_gpt_report.md)，同步更新 [`../DISPATCH_LOG.md`](../DISPATCH_LOG.md) 与 [`../../README.md`](../../README.md)。
4. **入库红线**：不提交任何题干/回答原文、`private/` 缓存、`.pt`/`.npz` 大文件、服务器地址/密钥或 `Co-Authored-By` 尾巴；提交前跑通 `Iteration_02/discussion/audit/claude_scripts_20261207/boldcheck.py`。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-09 | 下发 R04 `ARC-DAS` 读写非对称一秩闭环对齐搜索双模型单变量阶梯任务单，完成独立红队 9 项接口/精度/缓存/合取验收红线加固 | 赵磊（Gemini 代笔） |
