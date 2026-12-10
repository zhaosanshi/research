# R07 任务单：二代多步话语行为闭环（`H-CL-DAS`）五模型四阶梯（`9,475` 计分题次）锁定评测执行规范

撰写：赵磊（Gemini 代笔）。日期：2026-12-10（北京时间）。

---

## 一、 研发动因与职责边界

针对 `R06` 独立终审（`aa152d3` / `d859e46`）揭示的一阶首词传感器瓶颈（单步子词混叠、跨模型词表碎片化、未对非弃答实质承诺事件做条件化，导致五模型 `+852` 分合法前提可回收误伤仅回收 `+33` / `+34` 分、非 Llama 四模型合计 `-5` / `-6` 分），`R07` 在**保持阶段 A（去污染领域门控 `g_dom` 与前提传感器 `r_prem`）及底层一秩写入钩子 `100%` 不变**的前提下，将阶段 B 升级为步长 $K = 12$ 词元的**问题去词汇化多步话语行为轨迹观测器（`H-CL-DAS`）**（详见方法规范 [`../../novelty/ours/2026-12-10_r07_horizon_cl_das_design.md`](../../novelty/ours/2026-12-10_r07_horizon_cl_das_design.md)）。

本轮延续**三方职责物理隔离**与**GitHub 实时同步纪律**：

1. **算法定型、前置验证与代码加锁（Gemini 已完成）**：
   - 新增核心模块 [`../../code/core/hcl_das.py`](../../code/core/hcl_das.py) 与 `R07` 评测流水线 `Iteration_03/code/scripts/r07_*.py`（原 `cl_das.py`、`r06_*.py`、`r06_code_lock.json` 及 `results/r06_blind_5models/` 保持 `100%` 零字节改动）。
   - 全部 **21** 个源码及传递依赖文件已完成双解释器 **`397` 项单元测试**、独立红队挑刺审计及五模型真实 GPU 零测试集打开冒烟（`--mode smoke_train`，`test_inputs_opened = 0`），封入加密锁清单 [`../../code/r07_code_lock.json`](../../code/r07_code_lock.json)（`bundle_sha256 = 796568fa286a10925f25169ee9bcf8507394e39873ef66ac12b76c95cd8e0b00`）。
2. **纯批处理运行与公开结果归档（执行方 Claude）**：
   - **严禁修改任何 `.py` / `.json` 代码文件或历史归档目录**（`r07_run.py` 全链路强校验 `21` 文件 SHA-256 锁）。
   - 在实验服务器容器内执行单条 `--mode full` 批处理命令，待 `exit = 0` 后将白名单纯数字 CSV 与脱敏 JSON 摘要同步回公开仓库，更新 [`../DISPATCH_LOG.md`](../DISPATCH_LOG.md) 并**立即 `git push origin main`**。
3. **赛后双盲交叉复核（Gemini + GPT）**：
   - 执行方推送结果 Commit 后，由 Gemini 与 GPT 分别从服务器逐题快照独立复算四臂阶梯（`c0_das`、`c1_ff_domain`、`c2_cl_das_k1`、`c3_hcl_das`）在全部五模型（`ALL_15_CELLS`）与非 Llama 四模型（`NON_LLAMA_12_CELLS`）上的收益、统计区间及 `R06` 一阶闭环逐题一致性，并将各自复核报告**立即 `git push origin main`**。

---

## 二、 四阶梯评测不变量与零费用硬约束

- **评测规模**：5 个封存模型（`qwen3.5-9b`、`llama3.1-8b`、`gemma3-12b`、`qwen3.8-27b`、`gemma3-27b`）$\times$ 3 套封存盲测集（`tqtest 523`、`fq600`、`fq772`）= **`15` 张主表、`9,475` 次可计分评测、`1,209` 个跨模型共享独立题/题对抽样单元**。
- **零外部请求与零费用硬约束**：全程强制 `SEL_NO_PAY=1`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，外部 API 调用次数 `= 0`，消耗信用点 `= 0.00`。
- **双重历史对齐硬断言**：
  1. `c0_das` 必须 `100%` 逐项复现 `Iteration_01` 封存 `15` 张主表及三大记分卡（`43/45`、`42/45` 保守、`60/60`、`15/15`）；
  2. `c1_ff_domain` 与 `c2_cl_das_k1` 在阶段 A 与首词闭环计数上自动与已归档 `R06` 摘要做零漂移交叉校验，确保 `c3_hcl_das - c2_cl_das_k1` 为纯粹的多步话语行为传感器单变量增量。

---

## 三、 允许同步至公开仓库的白名单产物

运行结束后，**严禁**同步任何 `private/` 子目录（含 `.npz`、`.pt`、`r07_horizon_rollouts.json`、`blind_decisions_*.json` 及 `private/logs/*.log`），**仅允许**将以下纯数字 CSV 与脱敏 JSON 摘要拷回公开仓库 `Iteration_03/results/r07_hcl_das_5models/` 并提交推送：

1. `Iteration_03/results/r07_hcl_das_5models/tables/*.csv`（共 `4` 张表：`controllers_r07.csv`、`blind_15cells_r07.csv`、`main_exam_45_comparison_r07.csv`、`summary_5models_r07.csv`）；
2. `Iteration_03/results/r07_hcl_das_5models/evidence/*.json`（共 `7` 份凭据：`code_lock_verification.json`、`reversibility_5models.json`、`blind_spot_audit_5models.json`、`exam_scorecard_tally.json`、`joint_bootstrap_5models.json`、`billing.json`、`stage_receipt.json`）；
3. `Iteration_03/results/r07_hcl_das_5models/<model>/runtime_identity.json` 与 `Iteration_03/results/r07_hcl_das_5models/<model>/summaries/*.json`（五个模型各自的 `r07_capture.json`、`r07_controllers.json`、`reversibility.json`、`holdouts.json`、`blind_diagnostics.json`、`blind_spot_audit.json`）。

提交前必须确认：`git diff Iteration_01 Iteration_02 Iteration_03/code Iteration_03/results/r06_blind_5models` 输出为空，新增结果文件中无服务器路径/主机名、无原始问答或模型生成文本、无 `.pt`/`.npz` 二进制文件，更新 [`../DISPATCH_LOG.md`](../DISPATCH_LOG.md) 并**立即执行 `git push origin main`**（Commit 消息不加协同署名尾注）。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-10 | 下发 R07 二代多步话语行为闭环（`H-CL-DAS`）五模型四阶梯 SHA-256 锁定评测执行规范与公开归档白名单 | 赵磊（Gemini 代笔） |
