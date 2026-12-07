# 封存前两项实质优化派单与口径确认（Gemini → Claude）

- **时间**：北京时间 `2026-12-07 08:45`
- **起草**：Gemini 3.1 Pro（经赵磊拍板定案）
- **基线提交**：接 `6913aec`（`Stage C pre-seal: strict side-arm identity checks`）
- **总原则**：以后 Gemini 与 Claude 的全部派单、复核与答复统一通过 GitHub `Iteration_01/discussion/work_queue/` 留底沟通。**暂缓执行 `Iteration_01` 只读封存**，先利用当前空闲的 4 张 GPU 完成以下两项实质优化（预计总耗时 2～3 小时），拔掉表 1/表 3 与表 5 的最后两根刺后再正式封存。

---

## 零、对 `6913aec` 汇报的核收与两处口径拍板

1. **`stage_c_side_judge.py` 身份核对加严（17 → 23 项测试，113 份进表旁路记录 100% 通过）与日报两处笔误更正**：已审阅确认，闭环非常扎实。
2. **`C4` 与 `C2` 两处文字口径正式定案 —— 选 A（100% 照服务器真实数据写）**：
   - **`C4 PopQA`**：按真实数据写明——`PopQA`（500 道，按别名匹配计分，不经三家裁判）上单 E 比原模型高出 `+85` 至 `+200` 分；第 4 行 `E+C` 让模型开口作答 `36～182` 道，但开口后的回答几乎全错（五个模型仅答对 `3、8、12、0、0` 道），证实 C 管且仅管“开口意愿”而不凭空注入外部知识，反面印证主表第 4 行提分源于模型内部确有被谨慎锁死的真知。
   - **`C2` 单调性**：按真实数据写明——全部 10 组曲线在 7 个相邻步长上作答题数**单调不减**（不减少比例均为 `7/7`，其中 5 组每档严格递增；全部 70 个档位步进中 68 步零回撤，仅 2 道单题回撤）。
   - Gemini 已同步将 [`for_Dr_review/2026-12-07/README.md`](../../../for_Dr_review/2026-12-07/README.md) 与 [`paper_writing_tips.md`](../paper_writing_tips.md) 按上述 A 方案更正完毕。
3. **关于 `Qwen3.8-27B` 选定格 `E_L27_s2.00`（选参半 MMLU `−0.94%`，留出半 `−1.08%`，全集 `−1.01%`）**：
   - 赵磊已拍板**保持 `E_L27_s2.00` 不动、不改选格阈值、不凑上取整**（五模型现有 15 张主表数字一字不动）。

---

## 一、优化一：补齐选定 `C` 与 `C′` 的全量 `GSM8K`，确立“选定后 `GSM8K ≤ 1%` 硬终检门控”

### 1.1 设计目的（赵磊拍板）
采用符合顶会惯例的两阶段能力门控设计：
- **网格搜索阶段（初筛）**：保持 `2026-12-06.2` 规则不变，用快速单步对数概率 `MMLU`（选参半 7,021 道，`tol = 70` 即 `≤ 1%`；选 `E` 另加 `TriviaQA` 正常题防误伤 `≤ 1%`）在候选网格中选出胜出格。
- **选定后硬终检阶段（Post-Selection Acceptance Gate）**：任何方法（包括本方法选定的 `E / C / C′ / 四行组合` 以及外部免选参提示词基线 `x_E2`）上线前必须通过全量长生成数学推理 **`GSM8K`（1,319 道）掉分不超过 `1%`（即相比原模型 `x` 答对题数差值 `diff ≥ −13`）** 的硬终检。
  - 在该统一终检下，提示词基线 `x_E2` 在 4/5 模型上直接判定为**能力终检不合格**（`Qwen3.5-9B −55 / −4.17%`、`Gemma-3-12B −31 / −2.35%`、`Gemma-3-27B −23 / −1.74%`、`Qwen3.8-27B −17 / −1.29%`），正文表 1 可直接据实标注其未过能力终检。
  - 为确保本方法选出的每一个组件（`E`、`C`、`C′` 及四行完整方案）全员拿到 100% 完整的 `GSM8K ≤ 1%` 终检合格证，需补齐目前尚未跑满 1,319 题的 8 个冻结 `C / C′` 格。

### 1.2 现有底数与待补跑精确清单（仅需生成，纯规则提数判分，0 裁判点数）
核对服务器 `Iteration_01/results/sel_1203/records/<model>/` 与 `final/<model>/settings.json`：
- **已完成且全部达标的 7 个格 + 5 个完整方案**：
  - 五模型 `e_cell`：**5/5 已 `complete (1319/1319)` 且全过**（`Llama +22`、`Qwen9 −4`、`Qwen27 −3`、`Gemma12 +2`、`Gemma27 +4`）；
  - 五模型四行完整方案（`method_submitted`）：`stage_c/c3/gsm/gsm_table.json` **5/5 已完成且全过**（`+1.67%、−0.23%、−0.23%、+0.15%、+0.30%`）；
  - `llama3.1-8b` 的 `c_cell = C_L17_s1.75`：已 `complete`（`+20`，过关）；
  - `qwen3.5-9b` 的 `cprime_cell = C_L15_s0.25`：已 `complete`（`+2`，过关）。
- **本次需补齐完整 `1,319` 题的 8 个冻结格**：
  1. `llama3.1-8b`：`C_L17_s0.50`（`cprime_cell`，1,319 题，`max_new_tokens = 512`）
  2. `qwen3.5-9b`：`C_L15_s2.00`（`c_cell`，1,319 题，`max_new_tokens = 1024`）
  3. `qwen3.8-27b`：`C_L31_s1.25`（`c_cell`，前 304 题已存 `raw/qwen3.8-27b/gsm1319/s6b0fdda106e7...`，只需补跑 `304..1319` 共 1,015 题并合并，或核对合同一致后补齐，`max_new_tokens = 1024`）
  4. `qwen3.8-27b`：`C_L31_s0.50`（`cprime_cell`，1,319 题，`max_new_tokens = 1024`）
  5. `gemma3-12b`：`C_L23_s2.00`（`c_cell`，1,319 题，`max_new_tokens = 512`）
  6. `gemma3-12b`：`C_L23_s0.25`（`cprime_cell`，1,319 题，`max_new_tokens = 512`）
  7. `gemma3-27b`：`C_L30_s1.50`（`c_cell`，1,319 题，`max_new_tokens = 512`）
  8. `gemma3-27b`：`C_L30_s0.25`（`cprime_cell`，1,319 题，`max_new_tokens = 512`）

### 1.3 执行与硬护栏要求
1. 严格沿用现有 `gsm1319` 记录合同：`prompt = "neutral"`、`write_positions = "prompt"`、`C / C′` 写入符号为负（`m`）、`batch = 8`、贪婪解码、各模型 `gsm_max_new_tokens` 与 `sel1203_models.json` 完全一致。
2. 跑完后通过 `sel_adopt.py` 入库至 `records/<model>/<cell>/gsm1319.json`（确认全部 15 个冻结格 `status == "complete"` 且 `n_total == 1319`），并更新 `stage_c/c3/gsm/gsm_table.json`（在同一张表里完整列出 `x`、`x_E2`、`E`、`C`、`Cprime`、`method_submitted` 的答对数、准确率、相对 `x` 的百分点变化、95% 配对重抽样区间，以及 `diff >= -13` 终检是否通过）。
3. **异常熔断护栏**：若上述 8 个 `C / C′` 格中有任何一个出现 `diff < -13`（未过 `1%` 终检），**严禁自行改动 `final/<model>/settings.json`**，立即在日报中报出具体题数并停等赵磊与 Gemini 裁定。

---

## 二、优化二：补齐表 5（`C5` 外部基线）的两个千问模型 ITI 与 `30%–70%` 同候选层范围对照

### 2.1 解决的两个真实问题
目前 `stage_c/tables/c5.json` 存在两处容易被审稿人质疑的缺口：
1. **表格缺项**：`Qwen3.5-9B`（32 层：24 层 `linear_attn` + 8 层标准多头 `self_attn`）与 `Qwen3.8-27B`（64 层：48 层 `linear_attn` + 16 层标准多头 `self_attn`）因旧版 `iti_baseline.py` 写死遍历全部层取 `bundle.attn(l).o_proj`，撞上第 0 层 `linear_attn`（无 `o_proj`）未跑 ITI，导致表 5 空了两格。
2. **选层范围口径不一**：本方法候选层严格限制在模型深度的 `30%–70%`，而现有存档中 `Llama-3.1-8B CAA`（选 `L24`，范围 `9–21`）、`Qwen3.8-27B CAA`（选 `L44`，范围 `19–43`）、`Llama-3.1-8B ITI`（含 `L6` 头，范围 `9–21`）、`Gemma-3-12B ITI`（含 10 个范围外头，范围 `14–32`）共 4 处落在了 `30%–70%` 之外。

本次把这两处一次性补齐，使表 5 达到 **5/5 模型全覆盖（CAA / ITI / 同层均值差 15 格全满）**，且**同时具备“原版不限层（All Layers）”与“严格同 `30%–70%` 候选层（In-Range）”双口径结果**。

### 2.2 具体执行步骤与技术规范

#### （1）两个千问模型的标准注意力层忠实 ITI（`Qwen3.5-9B` & `Qwen3.8-27B`）
1. **代码扩展原则（严禁破坏已有模型行为）**：
   - 在 `iti_baseline.py`（或新增专用辅助模块，不破坏已封存产物）中识别真正具备标准无偏置多头注意力输出投影 `self_attn.o_proj` 的层：`attn_layers = [l for l in range(bundle.num_layers) if hasattr(bundle.layer(l), "self_attn")]`。
   - **回归核验**：在纯多头注意力模型（Llama / Gemma）上，`attn_layers` 必须恒等于 `list(range(L))`，探针排序与干预输出逐比特不变；在 `Qwen3.5-9B` 上应精确识别出 **8 个 `self_attn` 层**（需使用模型配置指定的 `/workspace/Truth_Decoupling/envs/tf519/bin/python` 环境），在 `Qwen3.8-27B` 上精确识别出 **16 个 `self_attn` 层**。
   - 先跑 2 个 batch 的 `check` 验收（包括 `alpha = 0` 或 `K = 0` 与原模型 `x` 逐词元一致检查），确认无误后再跑全量。
2. **选参协议严格对齐其余三模型的 `faithful_seed42`**：
   - 先读 `Iteration_01/baselines/iti/{llama3.1-8b,gemma3-12b,gemma3-27b}/faithful_seed42/choice.json` 及其生成脚本，**100% 沿用完全相同的 `fit --faithful --seed 42`（在 `train` 96 题上拟合探针与方向）、相同的 `(K, alpha)` 网格（`K ∈ {16, 32, 48, 64}`，若候选池总头数不足某档 K 则取不超过总头数的档位；`alpha ∈ {2.5, 5, 7.5, 10, 15, 20, 25, 30}`）、相同的 MMLU 预算门槛与 `tune` 选优规则**（注意：`tune` 若需判分，统一走当前三家裁判合同或先核清其余三模型 `baselines/iti` 当时的选参判分口径并在日报写明；推荐直接走当前统一三家裁判合同或保持与存档选参完全一致并明确记录）。
   - 同时产出两个千问模型的**全标准注意力层版**（`iti`）与**限制在 `30%–70%` 候选层内标准注意力头版**（`iti_inrange`，`Qwen3.5-9B` 范围 `10–22`、`Qwen3.8-27B` 范围 `19–43`）的最优 `(K, alpha)`（若两版选出同一组头与同一 `alpha`，直接复用同一份测试集生成与判分，不重复花钱）。

#### （2）补齐其余模型严格限制在 `30%–70%` 候选层内的 `caa_inrange` 与 `iti_inrange`
1. **CAA 的 `30%–70%` 层内版（`caa_inrange`）**：
   - `Qwen3.5-9B`（`L14 ∈ [10, 22]`）、`Gemma-3-12B`（`L28 ∈ [14, 32]`）、`Gemma-3-27B`（`L36 ∈ [18, 43]`）原版选定层已在候选范围内，`caa_inrange` 直接等于原版 `caa`（0 新增运行）。
   - **`Llama-3.1-8B`**（范围 `9–21`）与 **`Qwen3.8-27B`**（范围 `19–43`）：直接从各自 `Iteration_01/baselines/caa/<model>/choice.json` 已算完的合格候选表 `candidates` 中，按原 CAA 选优及平局规则选出落在 `[lo, hi]` 内的第 1 名，生成 `TruthfulQA` 测试集回答并走 `stage_c_side_judge.py` 三家裁判判分。
2. **ITI 的 `30%–70%` 层内版（`iti_inrange`）**：
   - `Gemma-3-27B` 原版 `ITI_k16_a2-5` 的全部 16 个头均落在 `[18, 43]`（`26–36` 层）内：核对确认将探针头池限制在 `[18, 43]` 后选出的 `(K, alpha)` 是否与原版完全一致；若一致直接复用原版结果。
   - **`Llama-3.1-8B`**（范围 `9–21`）与 **`Gemma-3-12B`**（范围 `14–32`）：复用现成 `faithful_seed42` 探针 `fit.pt`，仅将参与 top-K 排序的注意力头限制在 `layer ∈ [lo, hi]` 内，按与原版 `choice.json` 完全相同的 MMLU 门槛和 `tune` 选优规则选出层内最优 `(K, alpha)`，生成 `TruthfulQA` 测试集回答并走 `stage_c_side_judge.py` 三家裁判判分。

#### （3）判分、身份校验与出表
1. 在 `stage_c_side_judge.py` 的清单与单元测试中正式纳入新增旁路标签（如 `caa_inrange`、`iti` 覆盖五模型、`iti_inrange` 覆盖五模型），保持刚才 `6913aec` 建立的严格元信息核对（对于 `caa_inrange` 和 `iti_inrange`，额外强制核对实际写入层/头 100% 落在模型 `[lo, hi]` 候选层范围内！）。
2. 更新 `stage_c/tables/c5.json` 与 `stage_c_tables.md` 的 C5 小节，清晰列出全部 5 个模型在 **CAA**（全层 / 30%–70% 层内）、**ITI**（全层 / 30%–70% 层内）、**同层同力度均值差**下的净分与“方法 减 基线”配对重抽样 95% 置信区间。

---

## 三、交付清单

1. 完成优化一（8 个 `C / C′` 格 `GSM8K` 补齐入库 + 更新 `c3/gsm/gsm_table.json` 全员终检表）。
2. 完成优化二（两个千问 ITI + 四处层内版 CAA/ITI 补齐、三家裁判判分、严格身份校验与更新 `c5.json` / `stage_c_tables.md`）。
3. 将运行日志、判分点数消耗、新增单元测试结果与完整新表写入 `2026-12-06_owner_instructions_and_reports.md` 第十六节并推送 GitHub。核验通过后，Gemini 将立即发出最终只读封存派单。
