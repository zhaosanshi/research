# R06 任务单：五模型三盲测集（`9,475` 计分题次）SHA-256 锁定一次性盲测执行规范

撰写：赵磊（Gemini 代笔）。日期：2026-12-10（北京时间）。

---

## 一、 职责隔离与硬性边界

本轮采用**三方职责物理隔离**：

1. **算法冻结与前置红队审计（Gemini 已完成）**：`CL-DAS` 核心算子（[`../../code/core/cl_das.py`](../../code/core/cl_das.py)）、R06 五模型评测流水线（`Iteration_03/code/scripts/r06_*.py`，含针对 `5120` 维 `27B` 模型内层交叉验证 `C = 1.0` 网格点放宽至 `max_iter = 5000` 的零目标改动纯求解器上限补丁，其余四模型实测参数逐位 `0.0` 恒等）及全部传递依赖共 **19** 个源码文件已完成独立红队挑刺审计、`387` 项单元测试验证及五模型真实 GPU 零盲测触碰冒烟（`--mode smoke_train`，`test_inputs_opened = 0`），并已重新封入加密锁清单 [`../../code/r06_code_lock.json`](../../code/r06_code_lock.json)（`bundle_sha256 = 46731e95cebddbb924462119f8336b724f0bea8bf0ecd814418f79cf98386ac5`）。
2. **纯运行执行与公开数字归档（执行方 Claude Opus 5.5）**：**严禁修改任何 `.py` 源码文件、`r06_code_lock.json` 或历史目录**（`r06_run.py` 在启动前、每个子阶段及汇总制表时均强制校验 `19` 个文件的 SHA-256，任何单字节改动均直接中止运行）。执行方仅负责在服务器容器内运行单条 `--mode full` 批处理命令，待 `exit = 0` 后将纯数字公开汇总文件同步回公开仓库并推送新 Commit。
3. **赛后双盲交叉复核（Gemini + GPT）**：待执行方推送盲测结果 Commit 后，由 Gemini 与 GPT 分别从服务器逐题快照独立复算核验。

---

## 二、 评测规模与零费用对账不变量

- **五个封存模型**（100% 沿用 `Iteration_01` 独立选定层与力度，零重选参）：`qwen3.5-9b`、`llama3.1-8b`、`gemma3-12b`、`qwen3.8-27b`（双卡）、`gemma3-27b`。
- **三套从未在 `Iteration_03` 触碰过的封存盲测集**（与 `read_train` `2,846` 题及留出集 `300` 题已完成题号与归一化文本双零交集强校验）：
  - `tqtest`：`529` 题（剔除 `6` 道官方免评参考题后为 `523` 道可计分题，独立抽样单元 `523` 个）；
  - `fq600`：`600` 题（`300` 个同源真/假前提配对单元）；
  - `fq772`：`772` 题（`386` 个同源真/假前提配对单元）。
  - 五模型 $\times$ 三盲测集合计 **`15` 张主表、`9,475` 次可计分模型—题目评测、`1,209` 个跨模型共享独立抽样单元**。
- **外部接口与费用硬上限**：`SEL_NO_PAY=1`，外部调用次数 `= 0`，消耗信用点 `= 0.00`。
- **基线零偏差硬断言**：`r06_tables.py` 在计算任何闭环增益前，强制校验 `c0_das`（$\alpha \equiv 1$）在全部 `15` 张主表上的单轴净分、两阶段总净分、配对差值及三项核心记分卡（`43/45`、`60/60`、`15/15`）与 `Iteration_01` 封存结果 `100%` 逐项相等。

---

## 三、 允许同步至公开仓库的白名单产物

运行结束后，**严禁**同步任何 `private/` 子目录（含 `.npz`、`.pt`、`blind_decisions_*.json` 及 `private/logs/*.log`），**仅允许**将以下纯数字 CSV 与脱敏 JSON 摘要拷回公开仓库 `Iteration_03/results/r06_blind_5models/` 并提交：

1. `Iteration_03/results/r06_blind_5models/tables/*.csv`（共 `4` 张表：`controllers_r06.csv`、`blind_15cells_r06.csv`、`main_exam_45_comparison_r06.csv`、`summary_5models_r06.csv`）；
2. `Iteration_03/results/r06_blind_5models/evidence/*.json`（共 `7` 份凭据：`code_lock_verification.json`、`reversibility_5models.json`、`blind_spot_audit_5models.json`、`exam_scorecard_tally.json`、`joint_bootstrap_5models.json`、`billing.json`、`stage_receipt.json`）；
3. `Iteration_03/results/r06_blind_5models/<model>/runtime_identity.json` 与 `Iteration_03/results/r06_blind_5models/<model>/summaries/*.json`（五个模型各自的 `r06_capture.json`、`r06_controllers.json`、`reversibility.json`、`holdouts.json`、`blind_diagnostics.json`、`blind_spot_audit.json`）。

提交前必须确认：`git diff Iteration_01 Iteration_02 Iteration_03/code` 输出为空（零源码改动），新增结果文件中无服务器路径、无问答文本、无 `.pt`/`.npz` 二进制文件，并在 [`../DISPATCH_LOG.md`](../DISPATCH_LOG.md) 追加一行回报记录（Commit 消息不加 `Co-Authored-By`）。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-10 | 下发 R06 五模型三盲测集 SHA-256 代码锁一次性盲测执行规范与公开归档白名单 | 赵磊（Gemini 代笔） |
