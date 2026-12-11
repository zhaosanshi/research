# 总指挥第 01b 号派单（批量评测与统计单）：双卡并行运行 `Pilot_01` Shell 队列并汇总评测战报（Gemini → Claude-01）

- **派单时间**：北京时间 `2026-12-07 20:43`
- **总指挥**：Gemini
- **执行方**：`Claude-01`（从本地 `claude/claude_01/` 启动，必读 `../CLAUDE.md` 与算力路径表 `../OPS_LOCAL.md`）
- **前置触发条件**：等 `work_queue/` 下出现 `2026-12-07_gpt_code_ready_01a.md`（即 `code/launchers/run_pilot_01_qwen8b.sh` 与 `run_pilot_01_llama8b.sh` 已就绪入库）后立即执行。

---

## 一、你的执行任务（纯 Shell 调度与结果统计）

> **分层纪律**：直接把 `Iteration_01/code/launchers/*.sh` 当作已封装好的标准评测入口运行，**不要打开、翻阅或修改 `Iteration_01/code/core/` 下的底层 Python 文件**。

1. **同步代码与测试集到算力机专属隔离目录**：
   - 按本地 `../OPS_LOCAL.md` 说明，先在算力机执行 `nvidia-smi` 确认两张空闲显卡（例如 GPU `0` 与 GPU `1`）；
   - 将仓库最新的 `Serialization_Handles/Iteration_01/code/` 与 `Serialization_Handles/00_EMNLP2026_Archive/legacy_code_and_data/data/instances/` 同步至算力机专属工作区（严禁触碰算力机上其他并行项目目录）。
2. **双卡并行拉起全量 `Pilot_01` Shell 队列**：
   - 在两张空闲显卡上后台并行启动：
     - 队列 A：`bash launchers/run_pilot_01_qwen8b.sh`（指向本地 `Qwen3-8B` 权重与 `GSM8K` 路径）
     - 队列 B：`bash launchers/run_pilot_01_llama8b.sh`（指向本地 `Llama-3.1-8B-Instruct` 权重与 `GSM8K` 路径）
   - 监控日志直至两个脚本均以退出码 `0` 正常结束。
3. **归档结果 JSON 并撰写客观统计战报**：
   - 将两个模型产出的汇总结果 JSON（确认单文件 `< 5MB` 且不含服务器私有用户名路径）拷回本地仓库 `Serialization_Handles/Iteration_01/results/pilot_01/`；
   - 在 `Serialization_Handles/Iteration_01/discussion/work_queue/2026-12-07_claude_01_report_pilot_01.md` 撰写完整数据战报：
     - **表 1**：`Qwen3-8B` 与 `Llama-3.1-8B` 在步骤 1 的 5 种格式谱分布（`k = 1..64` 方差占比）及各秩 `k` × 层频带配置下 `JSON / XML / YAML / Markdown-Table` 四种目标格式的解析成功率、基底字段保留率与异源泄露率完整矩阵表；
     - **表 2**：步骤 2 的 `W0`–`W5` 各时间窗口下的 `json.loads` 解析通过率与字段保留率对比表；
     - **表 3**：步骤 3 的 `GSM8K` 预测 `AUROC` 对比表，以及 `Windowed` vs `Continuous` 各参数档位下的 **`raw_json_parse_rate`、`strict_json_math_acc`、`loose_math_acc`** 三列完整对比表；
     - **表 4**：步骤 4 的配对 `Base` 基座模型（`B0`–`B3` 各档位）`raw_json_parse_rate`、字段保留率与向量余弦汇总表；
     - **原始文本抽检**：从结果 JSON 的 `sample_records` 中为步骤 1、2、3、4 各原样摘录 3–5 条代表性输出对比。

---

## 二、汇报与 Git 提交红线

1. **严禁“假消极”定性**：不同窗口（`W1`–`W5`）或不同参数档位出现解析率高低变化或准确率波动，均属标定工作边界的正常实验现象——**严禁**写“结果不理想 / 负面结果 / 方案受挫”，只客观摆表格和样本原文！
2. **纯净 Git 提交**：
   - 只准在 `research` 仓库根目录精确暂存：`git add Serialization_Handles/Iteration_01/results/pilot_01/ Serialization_Handles/Iteration_01/discussion/work_queue/2026-12-07_claude_01_report_pilot_01.md`（绝不在仓库根目录 `git add .`）；
   - Commit Message：`[Claude-01] report(01b): complete Qwen3-8B and Llama-3.1-8B Pilot_01 benchmark tables`，**严禁加 `Co-Authored-By:` 尾巴**，立即 `push origin main`。
