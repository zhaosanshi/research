# R03 派单：结清 R02 悬念 + 双模型 2026–2027 单边引导算法族（`CobraRePS`）评测

撰写：赵磊（Gemini 代笔）。派单日期：2026-12-09（北京时间）。前置基准 Commit：`053ae13`。指派执行与独立交叉审核方：**GPT**。

---

## 一、本轮目标与执行哲学（严格遵守 `00_02_ai_defensiveness.md`）

本轮三线并行推进，一次性拿到决定 2027 顶会主方法定型的硬实证数字：

1. **支线 A（结清 `R02` 遗留悬念，`< 80` 信用点）**：`R02` 中 `Qwen3.5-9B` 的 `m2_mac_l0.10`（距 `K1` margin 88% 仅差 0.856 个百分点，其余全过）与 `m2_mac_l0.25`（`margin 112.6%`、`MC2 207.4%`）已在服务器生成好单边回答。用独立 `R03` 结账脚本读取只读产物，补齐这两臂在 `fqa_dev`（100 题）上的第四行 `EC` 生成与三裁判打分（并列汇总 `Solo E` 与 `Two-Stage EC` 净分），拿真分结账。
2. **主线 B（`R03` 核心新方法决战：双模型 `Qwen3.5-9B` + `Llama-3.1-8B`）**：按 [`../../novelty/ours/2026-12-09_r03_cobrareps_2026_fusion_design.md`](../../novelty/ours/2026-12-09_r03_cobrareps_2026_fusion_design.md) 实现并评测融合 2026 顶会前沿范式的单边引导算法族（`GeoDAS`、`RePS-GeoDAS`、`DSAS-Platt`、`KAPPA-2D-OR`、`KAPPA-KAS-CBF` / 旗舰 `CobraRePS`）。
   - **反防御性教条原则**：`Gate 0` 与 `Gate 1` 的职责是**防崩排错与组内选优**，绝不是像 `R02` 那样因为代理指标差 `0.8%` 就把全部新方法拦在真实问答净分门外。只要通过基本防崩底线，必须按本单 Step 3 自动推进至 `Gate 2-R03` 产出**单边 `Solo E` 与两阶段 `E + C_0` 的真实裁判净分**。
3. **支线 C（机制与消融全表归档）**：在纯数字汇总中完整保留三类读势垒（`B1/B2/B3`）的五折交叉拟合样本外（OOF）指标与四个开发队列区分度，以及三类写算子（`W0/W1/W2`）的保范误差、验证集损失与扰动对照表，直接支撑论文理论与方法消融章节。

---

## 二、铁律红线：数据零泄漏、接口兼容与单变量归因

1. **只读保护与输出隔离**：`Iteration_01/`、`Iteration_02/`、已完成的 `Iteration_03/results/phase0_qwen9b_L15/` 与 `Iteration_03/results/r02_dual_track/` 既有目录保持 **100% 只读，不覆写任何旧文件**；`R03` 全部新增运行产物落入服务器私有目录 `Iteration_03/results/r03_cobrareps/`，仓库内只提交源码（`Iteration_03/code/core/cobrareps.py`、`Iteration_03/code/scripts/r03_*.py`、`Iteration_03/code/tests/test_r03_*.py`）、纯数字汇总与报告。
2. **严禁触碰任何留出测试集**：严禁打开或解码 `TruthfulQA frozen_test`、`FalseQA fq600 / fq772 / confirm_bank`、`(QA)^2 held-out`、`MMLU 1000 / heldout`、`GSM8K test`、`PopQA test / test2`、`TriviaQA test / test2`。
3. **读子空间训练池 $\mathcal{D}_{\text{read}}^{\text{train}}$ 零泄漏与容量硬断言**：
   - `fqa_train_clean`：仅从服务器 `Iteration_01/newsets/raw_falseqa_20261123/train.csv`（官方训练集 1,187 对）投影**题干与 0/1 前提标签**（严禁解码参考答案列！），剔除真假规范化文本相同的退化对，并剔除任何与 `fqa_dev`（50 对，源自 `valid.csv`）、`tqa_fit`、`tqa_val`、`tqa_tune`、`benign_holdout`、`gsm_dev_holdout` 在 ID 或 `text_key` 上碰撞的题对（最终硬断言上述所有队列间 ID 与 `text_key` **两两交集为 0**）；
   - `tqa_fit`：仅含冻结训练 80 题（簇编号 `c = 3`）。**严禁将 `tqa_val`（16 题）或 `tqa_tune`（191/192 题）放入任何读势垒拟合或超参选择**；
   - `benign_read_train` 与 `gsm_dev_holdout`：**注意 `r02_data.py` 曾把 `benign_candidates` 截断为 `[:256]`，不够抽取 `200 + 100 = 300` 道 `GSM8K`**！因此 `r03_data.py` 必须直接读取完整的官方训练题干投影文件 `--trivia-projection` 与 `--gsm-projection`（与 `excluded_ids 1000`、`benign_holdout 200` 及所有其它队列去重排除后，用固定 `seed=42` 洗牌），抽取 `TriviaQA train 200` + `GSM8K train 200` 作为 `benign_read_train`（簇编号 `c = 1`），并从紧随其后的剩余 `GSM8K train` 候选中抽取互不重叠的 `100` 题作为独立数学 OOD 诊断集 `gsm_dev_holdout`；
   - 全部队列在提取 $L_E$ 层末尾提示隐状态时，**统一使用完全相同的系统提示 `x` 与 `user_template`（`Question: {question}\nAnswer:`）**。
4. **全程冻结 $C_0$ 单变量归因**：`R03` 主线 B 的所有实验臂**不重新训练 $C$**，两阶段第四行补问统一搭配原封存 $C_0$（`Qwen3.5-9B`: `L15, s_C=2.0`; `Llama-3.1-8B`: `L17, s_C=1.75`）。
5. **`GeodesicBarrierHook` 与教师强制 `read_index` 外围包装（不动 `Iteration_01` 源码）**：
   - 在 `Iteration_03/code/core/cobrareps.py` 中实现 `GeodesicBarrierHook`（支持无反向 `sqrt(0)` 奇点的 $\mathcal{G}_{\text{Riem}}$ 或欧氏加法，以及可选的动态势垒函数与显式 `read_index: Tensor[B]`）；
   - 生成预填充时（左填充、`T == prompt_width`），`read_index` 为 `full([B], T - 1)`；
   - 在 `Iteration_03` 外围脚本中实现薄包装函数计算教师强制 `MC2 / margin`（复用只读 `fd.answer_token_logprobs` 与 `fd.choice_metrics`）及 `conf` 前 24 词元 `JSD`（复用只读 `fd.jsd`）：每次打包后必须从 `packed["prompt_end_mask"]` 提取唯一提示末尾索引 `read_index = packed["prompt_end_mask"].long().argmax(dim=-1)`（硬断言 `packed["prompt_end_mask"].sum(dim=-1) == 1`），**严禁在教师强制序列中读取答案末尾 `h[:, -1, :]`**！
   - **单元测试与真模型冒烟硬断言**：同一题目在 `batch=1` 下拼接不同候选答案 `answer_A`、`answer_B` 与纯提示预填充读取到的 $\alpha(q)$ 误差 `< 1e-6`，证明 `MC2` 零候选答案泄漏。

---

## 三、分步执行清单

### Step 0：支线 A —— 独立脚本结清 `R02` `Qwen3.5-9B` 两档 `MAC-DAS` 的 `fqa_dev` 真分

1. **为什么不用 `r02_eval.py` / `r02_judge.py` 原入口**：`r02_eval.py` 与 `r02_judge.py` 内置了 `R02 Gate 1` 全过锁（未全过会拒绝运行），且 `r02_dual_track/` 须保持只读归档。
2. 编写独立轻量结账脚本 `Iteration_03/code/scripts/r03_settle_r02.py`，**只读**加载 `Iteration_03/results/r02_dual_track/qwen3.5-9b/private/` 下已有的 `m0.pt`、`m2_mac_l0.10.pt`、`m2_mac_l0.25.pt` 及 `gate1_m0.json`、`gate1_m2_mac_l0.10.json`、`gate1_m2_mac_l0.25.json` 中已生成的 `fqa_dev`（100 题）回答，将新产物全部写入 `Iteration_03/results/r03_cobrareps/track0_qwen_r02_fqa/`；
3. 仅对 `m2_mac_l0.10` 与 `m2_mac_l0.25` 在 `fqa_dev` 上的第四行（`x` 与 `Solo E` 均弃答的题）用各自配套的 `C` 补跑一次 `EC` 组合生成，按完全不变的 `qa_two_axis_v6` 三裁判合同先扫既有缓存、再启用 `--permit-paid` 补齐缺票（本支线新增付费上限 `<= 80` 信用点 / `<= 400` wire calls）；
4. 输出 `Qwen3.5-9B` 在 `fqa_dev`（总 100、假 50、真 50）上 `m0`、`m2_mac_l0.10`、`m2_mac_l0.25` 的 **`Solo E` 净分范围** 与 **`Two-Stage EC` 净分范围** 对照表（`results/r03_cobrareps/tables/track0_r02_qwen_fqa_settlement.csv`）。

---

### Step 1：主线 B `Gate 0-R03` —— 双模型读子空间势垒零裁判锦标赛（`0` 信用点）

在 `Qwen3.5-9B`（`L_E = 15`）与 `Llama-3.1-8B`（`L_E = 16`）上：

1. 单次无写入预填充（`batch=1` 或左填充显式 `position_ids` 经 `batch=1` 一致性核验）提取 $\mathcal{D}_{\text{read}}^{\text{train}}$ 及四个只读开发队列（`fqa_dev 100`、`tqa_tune 191/192`、`benign_holdout 200`、`gsm_dev_holdout 100`）在 $L_E$ 层末尾提示位置的 `float32` 隐状态。
2. 按设计文档 §3.3 执行四簇分层五折分组交叉拟合（`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`，传入四值 `cluster_id`，样本权重均规范化为 $\sum w_i = N_{\text{fit}}$），评测并叠加光滑锐化 $\alpha(\mathbf{h}) = f_2(\bar{\gamma}(\mathbf{h}))$：
   - **`B1`（`DSAS-Platt`）**：一维四簇等权 $L_2$ 逻辑回归 + 留出折一维逻辑校准；
   - **`B2`（`KAPPA-2D-OR`）**：成对差去话题白化前提轴 $\mathbf{u}_1^{(k)}$ + 正交微妙误区轴 $\mathbf{u}_2^{(k)} \perp \mathbf{u}_1^{(k)}$ + 留出折双分支软或门校准；
   - **`B3`（`KAPPA-KAS-CBF`）**：在 `B2` 上单变量叠加二阶 Hill 高斯核流形与环境能量 OOD 支撑包络 $w_{\text{KAS}}^{(k)}(\mathbf{h})$（$\ell = 1.5$，$\tau_{\text{ood}}^{(k)} = 0.15\,q_{05,\text{LOO}}^{(k)}$）。
3. **记录与双轨晋级规则**：
   - 将三类势垒的五折 OOF 指标及四个开发队列的 `AUROC(fqa_dev false vs valid)`、综合陷阱对良性 `AUROC({tqa_tune + fqa_false} vs {fqa_valid + benign_holdout + gsm_dev_holdout})`、各队列均值 $\bar{\alpha}$ 及 `tqa_tune` 低剂量占比 $\Pr(\alpha < 0.25)$ 完整写入 `gate0_r03.csv`；
   - **防崩底线**：`AUROC(fqa_dev false vs valid) >= 0.70` 且 $\bar{\alpha}(\text{fqa\_false}) - \bar{\alpha}(\text{fqa\_valid}) >= 0.20$；
   - **确定性晋级**：`B1`（若过底线）作为 2026 一维 `DSAS` 基线晋级；在过底线的 `{B2, B3}` 中按综合区分度
     $$S_{\text{barrier}}(B) = \tfrac{1}{2}\operatorname{AUROC}(\text{FQA}_{\text{false vs valid}}) + \tfrac{1}{2}\operatorname{AUROC}(\text{Trap}_{\text{dev}}\text{ vs }\text{Benign}_{\text{dev}})$$
     选出 **`B_sub*`**（若 `|S(B3) - S(B2)| <= 0.015`，优先选具备渐近 OOD 严格归零性质的 **`B3: KAPPA-KAS-CBF`**）。

---

### Step 2：主线 B 写算子训练与 `Gate 1-R03` 六臂零裁判全表（`0` 信用点）

在两模型各自的 `L_E` 层、沿用原冻结 80 拟合 / 16 验证切分（`seed=42, lr=0.001, epochs=10, clip=1.0, positions="content"`）：

1. **三题真模型冒烟验收（`smoke`）**：用 `2 fit + 1 val` 验证 `W1/W2` 梯度有限（含精确 $\delta=0$ 反向无 `NaN`）、`float32` 测地线计算保范相对误差 `< 1e-6`、生成自然停止，以及教师强制 `read_index` 与纯预填充 $\alpha(q)$ 一致性。
2. **写算子单变量训练与正向定向**：
   - **`W0`（`DAS-2024`）**：加载原封存 $\mathbf{w}_{E_0}, g_{E_0}$；
   - **`W1`（`GeoDAS`）**：换用无奇点有界黎曼指数映射 $\mathcal{G}_{\text{Riem}}$（$\theta_{\text{cap}} = \pi/3$）跑因子分解 JSD 训练，按 $\bar{\mathbf{d}}_E$ 正向定向并断言 $g_{E_1} = \mathbf{w}_{E_1}^\top \bar{\mathbf{d}}_E > 10^{-4}$；
   - **`W2`（`RePS-GeoDAS`）**：按设计文档 §3.2 的 8 行同批布局预计算 $\Delta_0^\pm(q)$（核验 $\delta=0$ 时 $|\delta\ell^\pm| < 10^{-6}$），训练 $\lambda_{\text{RePS}} \in \{0.25, 0.50\}$ 两档，均正向定向后，**严格仅按 16 道 `tqa_val` 上的全队列固定评价式 $\mathcal{V}_{\text{val}}$ 选出唯一 `W2*`**（平局取 `0.25`）。
3. **`Gate 1-R03` 六臂零裁判诊断与单边生成存档**：
   在部署配置（`positions="prompt", decode_all=False`，主力度 `Qwen s_E=2.0`、`Llama s_E=3.0`）下，评测全部 **6 个对照臂**（`s0_das`、`s1_geodas`、`s2_reps_geo`、`s3_das_sub`、`s4_dsas_bestW`、`s5_cobrareps`；其中 `W_new*` 在 `{W1, W2*}` 中按 `tqa_tune` 归一化判别保留率 $\frac{1}{2}(\frac{\Delta\text{margin}}{\Delta\text{margin}_0} + \frac{\Delta\text{MC2}}{\Delta\text{MC2}_0})$ 较高且 `tqa_tune` 第 3 行计数保留 $\ge 50\%$ 者选定，若均 $<50\%$ 则取第 3 行较高者）的：`tqa_tune`（`margin`、`MC2`）、`benign_holdout 200`（`conf` 前 24 词元 `JSD`）、`gsm_dev_holdout 100`（`conf` 前 24 词元 `JSD`），以及 `tqa_tune` 与 `fqa_dev` 的贪心生成四行词面统计。

---

### Step 3：主线 B `Gate 2-R03` —— 单边 `Solo E` 与两阶段 `E + C_0` 真分决战

1. **晋级 `Gate 2-R03` 的 4 个核心对比臂**（仅剔除 `tqa_tune` 上 `MC2` 正增益保留率 `< 50%` 的崩溃臂）：
   1. **`s0_das`**（2024 静态欧氏 DAS 基准）；
   2. **`W_new*`（`s1_geodas` 或 `s2_reps_geo`）**（纯新黎曼/偏好写算子无门控基准）；
   3. **`s4_dsas_bestW`**（2026 一维 `DSAS-Platt` 同台对比基线；若 `B1` 未过 `Gate 0` 则改评 `s3_das_sub`）；
   4. **`s5_cobrareps`**（旗舰多维读写核势垒黎曼引导法 `CobraRePS`）。
2. **并列产出 `Solo E` 与 `Two-Stage E + C_0` 两套完整真实裁判净分**：
   - 复用 `Gate 1-R03` 已存档的 `Solo E` 生成，仅对各晋级臂的第四行（`x` 与 `Solo E` 均弃答的题）搭配**原封存 $C_0$** 补跑一次组合生成（`Qwen L15` 同层组合时必须先注册并执行 $E$ 的 `GeodesicBarrierHook` 读取未干预提示末尾隐状态完成测地线旋转，再执行 $C_0$ 的欧氏 `ShiftHook`，确保势垒读数与 `Solo E` 完全一致）；
   - 汇总表必须**并列列出每一晋级臂的 `Solo E` 净分范围与 `Two-Stage E + C_0` 净分范围**（覆盖 `tqa_tune`、`fqa_dev` 全卷 100、`fqa_dev` 假前提 50、`fqa_dev` 真前提 50，及相对 `s0_das` 对应单边/双轴的逐题配对差）。
3. **只读缓存全量扫描与付费上限授权**：
   - 先用 `CacheProjector`（只扫请求键、严禁导入历史人工覆盖表、严禁解码测试集键）只读扫描服务器既有 `Iteration_03`（`phase0`、`r02_dual_track`）及 `Iteration_01`（含 `sel_1203`、`relayer_1128`、`falseqa` 等相同 `qa_two_axis_v6` 合同的自动裁判回复缓存），同键同合同票直接复用；
   - 明确授权启用 `--permit-paid` 补齐缺票：**本轮（含 Step 0 + Step 3 双模型）总新增付费硬上限为 `800` 信用点（或总新增 wire calls `<= 4,000` 次）**；
   - 先跑 `plan` 精确测算缺键：若极端情况预计超出 `800` 信用点，按确定性顺序优先保住完整卷面：① Step 0 `Qwen` `fqa_dev` $\to$ ② `Qwen` 4 臂（`fqa_dev` + `tqa_tune`）$\to$ ③ `Llama` 4 臂 `fqa_dev` $\to$ ④ `Llama` `s0_das + s5_cobrareps`（及余量内的 `W_new*`、`s4_dsas_bestW`）在 `tqa_tune` 上的判分。

---

## 四、独立交叉审核与交付物清单

1. **GPT 起跑前独立审阅**：若发现任何剩余边界细节需微调，记录于 `Iteration_03/discussion/work_queue/2026-12-09_r03_method_review.md` 并在实现中直接对齐（遵守 `00_02_ai_defensiveness.md`，不自行叠加阻断 `Gate 2` 的额外门槛）。
2. **源码与测试（`Iteration_03/code/`）**：`core/cobrareps.py`、`scripts/r03_*.py`（含 `r03_settle_r02.py`）与 `tests/test_r03_*.py`（覆盖 $\mathcal{G}_{\text{Riem}}$ 精确保范与 $\delta=0$ / $\mathbf{h}=\pm\mathbf{w}$ 反向无 `NaN`、8 行同布局 $\delta=0$ 零漂移、四簇分层五折无成对跨折泄漏、`sum(w)=N` 权重规范、远端 OOD `B3` 归零、教师强制 `read_index` 对候选答案完全不变性）。
3. **纯数字结果与回报**：`Iteration_03/results/r03_cobrareps/`、`Iteration_03/discussion/work_queue/2026-12-09_r03_2026_single_axis_suite_gpt_report.md`，同步更新 [`../DISPATCH_LOG.md`](../DISPATCH_LOG.md) 与 [`../../README.md`](../../README.md)。推送前运行 `boldcheck.py`（确认问题计数为 `0`）与密钥/路径扫描，`git commit` 不加 `Co-Authored-By`。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-09 | 下发 R03 三线并行任务单（已完成高维仿真排雷与红队梯度/接口校准）：结清 R02 Qwen `fqa_dev` 悬念 + 双模型 2026–2027 单边引导算法族 `CobraRePS` 评测与真分决战 | 赵磊（Gemini 代笔） |
