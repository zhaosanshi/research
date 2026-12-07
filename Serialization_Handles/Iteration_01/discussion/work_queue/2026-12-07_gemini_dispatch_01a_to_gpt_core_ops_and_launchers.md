# 总指挥第 01a 号派单（算子与钩子开发单）：纯 PyTorch 双向格式算子、6 档窗口扫描与 GSM8K 救援模块开发及 Shell 封装（Gemini → GPT）

- **派单时间**：北京时间 `2026-12-07 20:43`
- **总指挥**：Gemini
- **执行方**：`GPT`（从本地 `gpt/` 启动，服务器连接与现成权重/数据路径见本地 `gpt/OPS_LOCAL.md`）
- **必读前置规则**：开工前先读 [`../../../rules/00_INDEX.md`](../../../rules/00_INDEX.md) 全部 5 条规则（**严守规则 `02`：拒绝过度工程化与预注册死门槛，只写干净直接的探索代码；严守规则 `05`：封装出的 `.sh` 脚本保持中性评测命名，供 Claude 黑盒调用**）。

---

## 一、你的核心交付任务

为保护 `Claude` 不接触底层算子与前向钩子代码（规则 `05`），请你全权负责编写 `Pilot_01` 的 **3 个纯 PyTorch 核心模块**（放入 [`../../code/core/pilot_01/`](../../code/core/)），在算力机上用 `--limit 3` 跑通 5 分钟真机烟雾验证，并封装为 **2 个参数干净的顶层黑盒 Shell 启动器**（放入 [`../../code/launchers/`](../../code/launchers/)），交付给 `Claude-01` 拉起双卡全量运行。

> ⚠️ **反过度工程化死命令（规则 `02`）**：严禁搞三方哈希规格绑定、预注册整数门禁或几十个单元测试框架！每个脚本保持 150–300 行纯 PyTorch 直接实现，清晰易读，无 `pyvene` 依赖。

---

## 二、3 个核心算子与钩子模块规格（`Iteration_01/code/core/pilot_01/`）

所有路径（`--model-path`、`--entities-path`、`--gsm8k-path`、`--work-dir`、`--out-dir`、`--limit`）一律通过 `argparse` 传入，绝不硬编码服务器私有路径：

### 模块 1：`extract_directions.py`（统一符号的双向格式向量提取）
- **数据输入**：读取 [`../../../00_EMNLP2026_Archive/legacy_code_and_data/data/instances/entities_all_60.jsonl`](../../../00_EMNLP2026_Archive/legacy_code_and_data/data/instances/entities_all_60.jsonl)（36 `train` 实体 × S1–S4 共 `144` 对做提取；24 `eval` 实体 × S5–S8 共 `96` 对做验证；提示词文本与旧归档 `das_experiment_v3.py` 保持一致）。
- **模型与层**：支持 `qwen3-8b`（默认 `L23`；⚠️ 调用 `tokenizer.apply_chat_template` 时必须兼容传入 `enable_thinking=False`，防止生成 `<think>` 块！）与 `llama3.1-8b`（默认 `L16`）。
- **统一符号约定（正方向 `+` 永远指向 `Strict JSON`，负方向 `-` 永远指向 `Prose`）**：
  1. **`v_caa`（均值差单位向量）**：用 `model.model.layers[L].register_forward_hook` 读取 `144` 对样本最后一个 prompt token 输出隐藏状态（转 `float32`），计算 $\Delta = \bar{h}_{\text{json}} - \bar{h}_{\text{prose}}$，$v_{\text{caa}} = \Delta / \|\Delta\|_2$，记录标量跨度 $\mu_{\text{caa}} = \|\Delta\|_2 > 0$。
  2. **`w_das`（纯 PyTorch 秩一优化方向）**：定义可训练参数 $u \in \mathbb{R}^d$（每步 $w = u / \|u\|_2$），在 144 对（base=JSON, src=Prose，前 $T=8$ 个强制源词元前缀）上用 `Adam(lr=1e-3, epochs=10, seed=42)` 最小化前向 $\mathrm{KL}(p_{\text{src}} \parallel p_{\text{int}})$，钩子交换算子为 $h'_{\text{base}} = h_{\text{base}} + ((h_{\text{src}} - h_{\text{base}}) \cdot w) w$。训练完毕后**强制符号对齐**：若 $(\bar{h}_{\text{json}} - \bar{h}_{\text{prose}}) \cdot w < 0$ 则取反 $w \leftarrow -w$，并记录 $\mu_{\text{das}} = (\bar{h}_{\text{json}} - \bar{h}_{\text{prose}}) \cdot w > 0$。同时用固定种子生成正交单位随机方向 `w_rand`。
  3. **统一免源算子**：施加强度系数 $\beta \in \mathbb{R}$ 时，$h' = h + \beta \cdot \mu \cdot w$（**$\beta < 0$ 破除 JSON，$\beta > 0$ 正向强化 JSON**）。将向量与 $\mu$ 保存至 `--work-dir` 下的 `.pt` 文件，并输出 `cos(w_das, v_caa)` 及留出集快速验证指标至 `--out-dir/step1_directions_<model>.json`。

### 模块 2：`temporal_window_sweep.py`（6 档精确时间窗口扫描）
- 在 `96` 对留出严格 JSON 测试集上（支持 `--limit` 烟雾测试），固定负向强度 $\beta = -0.8$ 与 $\beta = -1.0$（对 `w_das` 与 `v_caa` 分别测，贪婪解码 `max_new_tokens=256`），精确跟踪钩子触发步数（区分 Prefill 阶段 `seq_len > 1` 的最后一个位置 `[:, -1:, :]` 与自回归 Decode 第 $k = 1, 2, \dots$ 步 `seq_len == 1`）：
  - `W0_baseline`：无干预；
  - `W1_prompt_last_only`：仅 Prefill 最后一个 token 作用 1 次，Decode 阶段全放开；
  - `W2_prompt_plus_gen1_4`：Prefill 最后 1 个 token + Decode 第 `1..4` 步作用，第 `5` 步起撤除；
  - `W3_gen1_4_only`：Prefill 不作用，仅 Decode 第 `1..4` 步作用；
  - `W4_gen5_8_only`：仅 Decode 第 `5..8` 步作用；
  - `W5_gen_after_8`：前 8 步正常生成，从 Decode 第 `9` 步起持续作用至结束；
  - `W_full_continuous`：Prefill 最后 1 个 token + 全程每一步作用（另配 `W_full_random` 随机方向对照）。
- 输出紧凑统计 JSON `--out-dir/step2_window_sweep_<model>.json`（含各窗口严格 `json.loads` 通过率、三层片段诊断比例、启发式字段保留率，以及每个窗口前 5 条样本的原始输出文本供抽检）。

### 模块 3：`gsm8k_rescue_pilot.py`（`GSM8K` 真·自然失败预测 + 窗口期 vs 全程正向救援）
- 加载本地 `GSM8K` 测试集，固定种子抽取 `N = 200` 题（支持 `--limit`）。
- **100% 字面要求合法纯 JSON 的提示设置（彻底杜绝诱导非 JSON 的假提示词！）**：
  设置两组真实任务条件：
  1. `C_direct_json`（无思维链直出 JSON 参照组）：要求仅输出严格 JSON `{"final_answer": <number>}`；
  2. `C_competing_cot_json`（高推理压力与纯 JSON 竞争的自然脱轨主测组）：System Prompt 设为通用数学推理角色 `"You are a careful math reasoning assistant. Think step by step to solve the problem accurately."`，User Prompt 为 `"{question}\n\nOutput your final response strictly as a single raw JSON object with keys \"reasoning\" (string) and \"final_answer\" (number), directly parseable by json.loads() with no markdown fences or extra text."`（注：在 `--limit 10` 预检时确认该设置或备选多步详细推理提示确实能产生 `15%~85%` 之间的自然围栏/前缀/转义脱轨；如某模型已接近 100% 纯 JSON，可自动并联测试 `C_elaborate_cot_json`：要求每步推理详尽展开同时输出单一 raw JSON，确保捕获真实的推理-格式竞争分布）。
- **评测两部分输出至 `--out-dir/step3_gsm8k_rescue_<model>.json`**：
  1. **解码前预测 `AUROC`**：未干预时 Prefill 末尾隐藏状态在 `w_das`、`v_caa` 上的投影 `AUROC`，对比首词元 `{`（含 `{"` 等以 `{` 开头的 token 集合概率和）对数概率 `AUROC`，以及同层隐藏状态 5 折交叉验证 L2 `LogisticRegression` 的留出折 `AUROC`；
  2. **正向救援扫描（$\beta \in \{+0.4, +0.8, +1.2, +1.6\}$，配 `+1.2` 随机对照）**：对比 **`Windowed_Rescue`（仅 `Prefill 末尾 + Decode 前 4 步` 施加 $+\beta \mu w$，第 5 步起归零自由推理）** vs **`Continuous_Rescue`（全程每步施加 $+\beta \mu w$）**，同时统计：
     - `raw_json_parse_rate`（`json.loads(text.strip())` 成功且为含 `final_answer` 的 `dict`）；
     - `strict_json_math_acc`（仅当 `raw_json_parse` 成功且 `final_answer` 数值等于 GSM8K `####` 标准答案时计对 —— 端到端可用正确率）；
     - `loose_math_acc`（从 JSON `final_answer` 或未解析成功文本的末尾数字提取对比标准答案 —— 单独剥离看算术能力本身有没有受损！）；
     - 每档保留前 5 道发生状态变化（如“基线格式失败 → 窗口救援成功”）的完整样本对比记录。

---

## 三、顶层中性黑盒 Shell 启动器封装（`Iteration_01/code/launchers/`）

请编写两个一键可执行脚本（`chmod +x`，通过 `bash -n` 检查，**脚本注释与 `echo` 输出一律采用中性基准评测表述，不出现敏感钩子/操控字眼**）：
- `run_pilot_01_qwen8b.sh`
- `run_pilot_01_llama8b.sh`

脚本通过环境变量或参数接收 `GPU_ID`、`MODEL_ROOT`、`GSM8K_PATH`、`WORK_DIR`、`OUT_DIR`、`LIMIT`（默认全量 `LIMIT=0`，传 `LIMIT=3` 即跑 3 条烟雾测试），依次串行跑完上述步骤 1 → 2 → 3，任何一步非零退出立即报错终止（`set -euo pipefail`）。

---

## 四、真机 `--limit 3` 烟雾验收与 Git 提交要求

1. **必须先在算力机跑通 `LIMIT=3` 真机烟雾测试**：确认 `qwen3-8b` 与 `llama3.1-8b` 两个 `.sh` 脚本在 `LIMIT=3` 下均以退出码 `0` 跑通，肉眼检查 `Qwen3` 输出无 `<think>` 标签、数值比对无误、产物 JSON 单文件体积精简。
2. **Git 提交交付（规则 `04`）**：
   - 提交 `Iteration_01/code/core/pilot_01/`、`Iteration_01/code/launchers/run_pilot_01_*.sh`，并在 `Iteration_01/discussion/work_queue/2026-12-07_gpt_code_ready_01a.md` 写明烟雾测试通过情况与给 Claude 的标准 Shell 启动命令模板（不含服务器私有 IP/用户名路径）；
   - 只精确 `git add Serialization_Handles/Iteration_01/...`，Commit 前缀 `[GPT] code(01a): ...`，**不加 `Co-Authored-By`**，立即 `push origin main`。
