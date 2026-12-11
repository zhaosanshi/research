# 总指挥第 01a 号派单（算子与钩子开发单）：纯 PyTorch 双向格式算子、6 档窗口扫描与 GSM8K 救援模块开发及 Shell 封装（Gemini → GPT）

- **派单时间**：北京时间 `2026-12-07 20:43`
- **总指挥**：Gemini
- **执行方**：`GPT`（从本地 `gpt/` 启动，服务器连接与现成权重/数据路径见本地 `gpt/OPS_LOCAL.md`）
- **必读前置规则**：开工前先读 [`../../../rules/00_INDEX.md`](../../../rules/00_INDEX.md) 全部 5 条规则（**严守规则 `02`：拒绝过度工程化与预注册死门槛，只写干净直接的探索代码；严守规则 `05`：封装出的 `.sh` 脚本保持中性评测命名，供 Claude 黑盒调用**）。

---

## 一、你的核心交付任务

为保护 `Claude` 不接触底层算子与前向钩子代码（规则 `05`），请你全权负责编写 `Pilot_01` 的 **4 个纯 PyTorch 核心模块**（放入 [`../../code/core/pilot_01/`](../../code/core/)），在算力机上用 `--limit 3` 跑通 5 分钟真机烟雾验证，并封装为 **2 个参数干净的顶层黑盒 Shell 启动器**（放入 [`../../code/launchers/`](../../code/launchers/)），交付给 `Claude-01` 拉起双卡全量运行。

> ⚠️ **反过度工程化死命令（规则 `02`）**：严禁搞三方哈希规格绑定、预注册整数门禁或几十个单元测试框架！每个脚本保持 150–300 行纯 PyTorch 直接实现，清晰易读，无 `pyvene` 依赖。

---

## 二、4 个核心算子与钩子模块规格（`Iteration_01/code/core/pilot_01/`）

所有路径（`--model-path`、`--base-model-path`、`--entities-path`、`--gsm8k-path`、`--work-dir`、`--out-dir`、`--limit`）一律通过 `argparse` 传入，绝不硬编码服务器私有路径：

### 模块 1：`extract_directions.py`（统一符号的双向格式向量提取 + 原生架构部件三重反证）
- **数据输入**：读取 [`../../../00_EMNLP2026_Archive/legacy_code_and_data/data/instances/entities_all_60.jsonl`](../../../00_EMNLP2026_Archive/legacy_code_and_data/data/instances/entities_all_60.jsonl)（36 `train` 实体 × S1–S4 共 `144` 对做提取；24 `eval` 实体 × S5–S8 共 `96` 对做验证；提示词文本与旧归档 `das_experiment_v3.py` 保持一致）。
- **模型与层**：支持 `qwen3-8b`（默认 `L23`；⚠️ 调用 `tokenizer.apply_chat_template` 时必须兼容传入 `enable_thinking=False`，防止生成 `<think>` 块！）与 `llama3.1-8b`（默认 `L16`）。
- **统一符号约定（正方向 `+` 永远指向 `Strict JSON`，负方向 `-` 永远指向 `Prose`）**：
  1. **`v_caa`（纯被动观测均值差单位向量）**：用 `model.model.layers[L].register_forward_hook` 读取 `144` 对样本最后一个 prompt token 输出隐藏状态（转 `float32`），计算 $\Delta = \bar{h}_{\text{json}} - \bar{h}_{\text{prose}}$，$v_{\text{caa}} = \Delta / \|\Delta\|_2$，记录标量跨度 $\mu_{\text{caa}} = \|\Delta\|_2 > 0$，以及中点投影标量 $c_{\text{mid}} = \frac{1}{2}(\bar{h}_{\text{json}} + \bar{h}_{\text{prose}}) \cdot v_{\text{caa}}$ 与散文均值标量 $c_{\text{prose}} = \bar{h}_{\text{prose}} \cdot v_{\text{caa}}$。
  2. **`w_das`（纯 PyTorch 秩一优化方向）**：定义可训练参数 $u \in \mathbb{R}^d$（每步 $w = u / \|u\|_2$），在 144 对（base=JSON, src=Prose，前 $T=8$ 个强制源词元前缀）上用 `Adam(lr=1e-3, epochs=10, seed=42)` 最小化前向 $\mathrm{KL}(p_{\text{src}} \parallel p_{\text{int}})$，钩子交换算子为 $h'_{\text{base}} = h_{\text{base}} + ((h_{\text{src}} - h_{\text{base}}) \cdot w) w$。训练完毕后**强制符号对齐**：若 $(\bar{h}_{\text{json}} - \bar{h}_{\text{prose}}) \cdot w < 0$ 则取反 $w \leftarrow -w$，并记录 $\mu_{\text{das}} = (\bar{h}_{\text{json}} - \bar{h}_{\text{prose}}) \cdot w > 0$、中点标量与散文/JSON 均值标量。同时用固定种子生成正交单位随机方向 `w_rand`。
  3. **核心算子升级——双稳态寄存器钳制算子（Register Clamping，由 `Qwen3-8B L23` 真机预检实锤！）**：
     - 真机预检发现：目标层天然投影高度对称双稳态分布（例如 `Qwen3-8B L23` 上 $c_{\text{json}} = \bar{h}_{\text{json}} \cdot v_{\text{caa}} \approx +72.92$，$c_{\text{prose}} = \bar{h}_{\text{prose}} \cdot v_{\text{caa}} \approx -72.65$）。若在生成步盲目累加固定偏移 $h + \beta \mu w$，当首词元 `{` 已使激活自然跃迁至 $+73$ 后，继续叠加 $+\mu$ 会将坐标推至 $+220$ 以上引发过饱和括号乱码（`{ "[ { "[`）；反之采用**目标坐标插值钳制（Coordinate Clamping）**则完全不会过冲！
     - **标准免源钳制公式**：记目标模式均值标量为 $c_{\text{target}} \in \{c_{\text{json}},\, c_{\text{prose}},\, c_{\text{mid}}\}$，钳制系数 $\alpha \in [0, 1.5]$（标准全钳制为 $\alpha = 1.0$）：
       $$h' = h + \alpha \cdot \big(c_{\text{target}} - (h \cdot w)\big) \cdot w$$
       （当 $\alpha = 1.0$ 时，无论当前 $h \cdot w$ 在哪里，都精确将其拨到目标寄存器电平 $c_{\text{target}}$，入轨后若 $h \cdot w \approx c_{\text{target}}$ 则修正量自动归零，绝不过饱和！同时保留固定累加 $h + \beta \mu w$ 仅作为过冲退化对照）。
  4. **“证伪外来撬棍假说”与双向控制的三项原生组件铁证测试（在 96 对留出集上对 `w_das` 与 `v_caa` 均测）**：
     - **`N1_prose_to_json_constructive`（纯散文指令 4095 维不变、仅钳制 1 维无中生有造合法 JSON！）**：输入**纯散文系统提示词（严禁结构化格式）**，保持其余 $d-1$ 个正交维度的散文激活不动，分别测试：① 成对精确替换 $c_{\text{target}} = h_{\text{json}} \cdot w$；② **免源单常数钳制** $c_{\text{target}} = c_{\text{json}}$（$\alpha \in \{1.0, 1.2\}$），并分别对比 **`prefill_only`（仅提示词最后 1 个 token 钳制 1 次！）**、**`win4`（提示词末尾 + 前 4 步）** 与 **`cont`（全程钳制）**（另附盲目累加 `shift` 过冲对照与随机方向对照）。统计从纯散文指令无中生有造出的 **`raw_json_parse_rate`** 与实体字段保留率！
     - **`N2_native_self_ablation`（零外部样本注入的原生自消融必要性测试）**：输入正常 JSON 提示词，仅将原模型自身激活在 `w` 方向上的投影免源钳制到中点 $c_{\text{mid}}$ 及散文电平 $c_{\text{prose}}$（$\alpha = 1.0$，测 `prefill_only`、`win4`、`cont`），检验擦除原模型自身在该维度的天然读数后 JSON 合规率是否当场翻转回散文同时保留内容！
     - **`N3_bidirectional_symmetry`（双向对称性汇总）**：在同一根 1 维方向上汇总 `JSON → Prose` 与 `Prose → JSON` 的双向翻转成功率与内容保留率。
  - 将向量与统计量保存至 `--work-dir` 下的 `.pt` 文件，并输出 `cos(w_das, v_caa)` 及 `N1 / N2 / N3` 完整指标与样本记录至 `--out-dir/step1_directions_<model>.json`。

### 模块 2：`temporal_window_sweep.py`（6 档精确时间窗口扫描）
- 在 `96` 对留出严格 JSON 测试集（测钳制至 $c_{\text{prose}}$ 的破坏窗口）**及** `96` 对留出严格散文测试集（测免源钳制至 $c_{\text{json}}$ 的正向生成窗口！）上（支持 `--limit`），使用免源寄存器钳制算子 $h' = h + \alpha (c_{\text{target}} - h \cdot w) w$（$\alpha = 1.0$，对 `w_das` 与 `v_caa` 分别测，贪婪解码 `max_new_tokens=256`），精确跟踪钩子触发步数（区分 Prefill 阶段 `seq_len > 1` 的最后一个位置 `[:, -1:, :]` 与自回归 Decode 第 $k = 1, 2, \dots$ 步 `seq_len == 1`）：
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
  2. **正向寄存器钳制救援（采用免源钳制 $c_{\text{target}} = c_{\text{json}}$，$\alpha \in \{0.7, 1.0, 1.2\}$，配随机方向对照）——同时验证“起跑线承诺窗口”与雨潇提出的“最终答案阶段门控（Answer-Stage Gating）”两种零格式税救援范式**：
     - **场景 I（单段直出 `{"reasoning": "...", "final_answer": <num>}` 的自然脱轨救援）**：对比 **`Prefill_Only_Clamp`（仅提示词最后 1 个 token 钳制 1 次即松手）**、**`Win4_Clamp`（提示词末尾 + 前 4 步钳制后松手自由推理）** 与 **`Continuous_Clamp`（全程每步钳制）**；
     - **场景 II（真实生产 API 无 `reasoning` 字段只收 `{"final_answer": <num>}` 时的“自由推理 → 最终答案阶段门控序列化” · 雨潇方案）**：
       - 对照组 A（`Direct_JSON_Token1`）：从第 1 个 token 起直接要求/钳制输出 `{"final_answer": <num>}`（无自由草稿空间，测量纯格式锁死造成的算术推理“格式税”暴跌）；
       - 对照组 B（`Free_CoT_Then_Unsteered_Answer`）：第一阶段让模型零干预自由生成自然语言推理草稿（限 `256` tokens 或遇到结论行），随后拼接答案触发前缀（如 `"\nFinal Answer:"`）请求最终输出，未加内部寄存器钳制时测量其夹带散文/围栏导致的严格 `json.loads` 失败率；
       - **我方组 C（`Free_CoT_Then_AnswerStage_Clamp` · 最终答案阶段瞬态钳制）**：第一阶段 `100%` 零干预自由散文推理保住最高算术准确率；**仅在切入最终答案生成阶段的边界（`Prefill/Boundary 末尾 + 前 4 步`）将 1 维寄存器钳制至 $c_{\text{json}}$**，直接将推理出的答案无损封装为纯净合法的 `{"final_answer": <num>}`！
     - 统一统计三项硬指标：
       - `raw_json_parse_rate`（最终目标段 `json.loads(text.strip())` 直接成功且为含 `final_answer` 的 `dict`）；
       - **`strict_json_math_acc`（格式与内容同时正确的比例：`raw_json_parse` 成功 $\land$ `final_answer` 数值精确等于标准答案 —— 核心决胜指标！）**；
       - `loose_math_acc`（剥离格式看纯算术正确率）；
       - 每档保留前 5 道发生状态变化的完整样本对比记录。

### 模块 4：`base_transplant_pilot.py`（`Instruct → Base` 零样本跨模型组件移植 —— 兑现 `NwnL` 终极原生部件判据！）
- **算力机本地已就绪同源配对基座权重**（见 `gpt/OPS_LOCAL.md`：`Qwen3-8B-Base` 与 `Llama-3.1-8B-Base`，层数与隐藏维度同 `Instruct` 完全一致！）。
- **实验设计**：**不在 `Base` 模型上做任何训练或重新统计方向！** 直接加载模块 1 从 `Instruct` 模型提取好的 `w_das`、`v_caa` 与标量跨度 $\mu_{\text{instruct}}$，零样本（Zero-Shot）直接挂载到同架构 `Base` 模型的同一层（`Qwen3-8B-Base L23`、`Llama-3.1-8B-Base L16`）！
- **测试输入**：在 `96` 条留出实体评测集上，使用纯文本指令格式（不调 Instruct 专属特殊 Chat Token，直接用简洁清晰的自然指令模板如 `"Instruction: {system_prompt}\nInput: Describe {desc}. Include: {keys}.\nResponse:\n"`，分别测请求 JSON 指令与请求散文指令两种输入）：
  - `B0_base_unmodified`：未挂载任何向量的原生 `Base` 模型输出（记录其自然续写散漫导致的低严格 `json.loads` 通过率）；
  - `B1_transplant_windowed`：使用 `Instruct` 模型的 1 维方向与目标投影电平（免源钳制至 `Base` 自身尺度对齐后的 $c_{\text{json}}$ 或 $+\alpha \cdot \mu \cdot w_{\text{instruct}}$，扫 $\alpha \in \{0.8, 1.0, 1.2\}$）**仅在 `Prefill 末尾` 及 `Prefill + Decode 前 4 步` 零样本移植入 `Base` 模型**；
  - `B2_transplant_continuous`：全程每步零样本移植入 `Base` 模型；
  - `B3_random_control`：等幅度随机正交向量移植入 `Base` 模型。
- **输出至 `--out-dir/step4_base_transplant_<model>.json`**：各条件下的 `raw_json_parse_rate`、三层 JSON 片段率、实体字段启发式保留率及前 5 条完整输出对比样本！（同时计算 `Base` 模型自身在该 144 对提示词上的天然均值差向量 `v_caa_base` 与 `w_instruct` / `v_caa_instruct` 的几何夹角余弦，直接看清后训练是“从零造了这根轴”还是“把预训练已有的潜伏轴强化对齐了”！）

---

## 三、顶层中性黑盒 Shell 启动器封装（`Iteration_01/code/launchers/`）

请编写两个一键可执行脚本（`chmod +x`，通过 `bash -n` 检查，**脚本注释与 `echo` 输出一律采用中性基准评测表述，不出现敏感钩子/操控字眼**）：
- `run_pilot_01_qwen8b.sh`
- `run_pilot_01_llama8b.sh`

脚本通过环境变量或参数接收 `GPU_ID`、`MODEL_ROOT`、`GSM8K_PATH`、`WORK_DIR`、`OUT_DIR`、`LIMIT`（默认全量 `LIMIT=0`，传 `LIMIT=3` 即跑 3 条烟雾测试），依次串行跑完上述步骤 1 → 2 → 3 → 4，任何一步非零退出立即报错终止（`set -euo pipefail`）。

---

## 四、真机 `--limit 3` 烟雾验收与 Git 提交要求

1. **必须先在算力机跑通 `LIMIT=3` 真机烟雾测试**：确认 `qwen3-8b` 与 `llama3.1-8b` 两个 `.sh` 脚本在 `LIMIT=3` 下均以退出码 `0` 跑通，肉眼检查 `Qwen3` 输出无 `<think>` 标签、数值比对无误、产物 JSON 单文件体积精简。
2. **Git 提交交付（规则 `04`）**：
   - 提交 `Iteration_01/code/core/pilot_01/`、`Iteration_01/code/launchers/run_pilot_01_*.sh`，并在 `Iteration_01/discussion/work_queue/2026-12-07_gpt_code_ready_01a.md` 写明烟雾测试通过情况与给 Claude 的标准 Shell 启动命令模板（不含服务器私有 IP/用户名路径）；
   - 只精确 `git add Serialization_Handles/Iteration_01/...`，Commit 前缀 `[GPT] code(01a): ...`，**不加 `Co-Authored-By`**，立即 `push origin main`。
