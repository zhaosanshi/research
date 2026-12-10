# R07 五模型 H-CL-DAS 四阶梯运行回执（Claude / 批处理执行与归档员）

- **执行角色**：只读代码模式批处理执行员，全程未修改任何 `.py` / `.json`，未读任何论文或设计 `.md` 正文（仅读派发单第三节白名单段落以对齐归档口径）
- **对应派发单**：[`2026-12-10_r07_5model_dispatch.md`](./2026-12-10_r07_5model_dispatch.md)
- **锁定提交**：`19f619d`
- **启动 / 结束**：北京时间 2026-12-10 21:13 → 23:09（运行 6960 秒，约 116 分钟）
- **结论**：**五模型五阶段 25 项全部 `exit=0`，纯 CPU 四阶梯汇总制表完成，执行前后 21 文件 SHA-256 锁双向校验通过。**

---

## 一、代码锁校验（21 文件，执行前后双向）

| 校验项 | 结果 |
|---|---|
| HEAD 含 `19f619d` | ✅ `git merge-base --is-ancestor` 确认 |
| lock protocol | `iteration03.r07.code_lock.v1`，21 条目 |
| 本机逐文件 sha256 重算 | ✅ **21/21** 一致，零缺失零不匹配 |
| `bundle_sha256` 独立重算 | ✅ `796568fa286a10925f25169ee9bcf8507394e39873ef66ac12b76c95cd8e0b00`，重算值 = 锁内声明值 = 任务单期望值，**三方一致** |
| 实验服务器侧 `sha256sum -c` | ✅ **21/21 OK** |
| **执行后复校** | ✅ **21/21 OK** |
| 流水线自带 `code_lock_verification.json` | ✅ `verified: true`、`lock_present: true`、21 文件、同一 bundle hash |

校验方式为**独立重算**（逐文件 sha256 + 按 `sort_keys` 紧凑序列化重算 bundle），非读取声明值自证。

**同步**：`core/hcl_das.py`、6 个 `scripts/r07_*.py`、`tests/test_r07_hcl_das.py`、`r07_code_lock.json`、`R07_README.md` 共 10 个文件经 `scp -p` 同步至实验服务器对应子目录。远端非 git 仓库，**未执行任何 git 命令**。

> 如实报备：`tests/test_r07_hcl_das.py` 与 `R07_README.md` **不在 21 文件锁清单内**（锁覆盖 `hcl_das.py`、`cl_das.py`、6 个 `r07_*.py` 及 Iteration_01 / Iteration_03 继承依赖共 21 项），这两个文件仅由 `scp` 保证一致，无锁背书。

---

## 二、运行环境与前置条件

| 前置项 | 结果 |
|---|---|
| 四张显卡空闲 | ✅ 0/1/2/3 全部 0 MiB / 73415 MiB，0% 利用率，无计算进程 |
| 结果目录事先不存在 | ✅ 确认缺失，无历史残骸污染 |
| 容器状态 | ✅ `truth_dec` 运行中 |
| 入口参数合法性 | ✅ 启动前以 `--help` 核验 `--mode full`、`--gpus`、`--project-root` 均合法（一次性锁定运行，不试错） |
| 运行身份 | `-u 1000:1001`（宿主同 UID / GID），`-B` 不写字节码缓存 |
| 外部网络调用 | ✅ `billing.json` 记录 `paid_wire_calls: 0`、`accounted_credits: 0.0`、`sel_no_pay_enforced: true` |

执行命令与派发单完全一致，**未增减任何参数**。唯一加固为外层包 `setsid nohup` 并重定向日志落盘，防连接中断打断一次性全量运行，不改变容器内任何执行语义。

---

## 三、阶段结果矩阵

五个模型 × 五阶段（capture / controllers / smoke / holdouts / blind）全部 `exit=0`：

| 模型 | capture | controllers | smoke | holdouts | blind |
|---|---|---|---|---|---|
| `qwen3.5-9b` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `llama3.1-8b` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `gemma3-12b` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `qwen3.8-27b` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `gemma3-27b` | ✅ | ✅ | ✅ | ✅ | ✅ |

- `exit=0` 计数：**25**（非零退出 **0**，`Traceback` **0**）
- 完成标志行：`[R07] FULL 5-MODEL HORIZON-K SPEECH-ACT BLIND-TEST EVALUATION COMPLETE!`
- 两张 27B 模型采用双卡调度（`qwen3.8-27b` 于 `GPUs 2,3` → `1,2`），属动态调度设计行为
- 运行后四卡全部释放回 0 MiB / 0%，无 root 属主残留文件

---

## 四、核心汇总数字（`summary_5models_r07.csv`）

四阶梯：`c0_das` → `c1_ff_domain` → `c2_cl_das_k1` → `c3_hcl_das`。

**全 15 格合计（`ALL_15_CELLS`，n = 1209 单元）**

| 对比 | 模式 | mid | 低–高 | `boot_prob_mid>0` | 符号检验 p（单边） |
|---|---|---|---|---|---|
| **c3−c0** | solo | **+87.0** | 86–88 | **1.0** | 9.16e-05 |
| **c3−c0** | combo | **+92.0** | 91–93 | **1.0** | 1.90e-05 |
| **c3−c1** | solo | **+95.0** | 94–96 | **1.0** | 1.86e-06 |
| **c3−c1** | combo | **+100.0** | 99–101 | **1.0** | 1.79e-07 |
| **c3−c2** | solo | **+53.0** | 53 | **0.9988** | 0.0356 |
| **c3−c2** | combo | **+59.0** | 59 | **0.9999** | 0.0143 |
| c2−c0 | solo | +34.0 | 33–35 | 0.9823 | 0.0279 |
| c2−c1 | solo | +42.0 | 41–43 | 0.9974 | 0.0043 |
| c1−c0 | solo | −8.0 | −8 | 0.0718 | 0.8811 |

R06 已归档的 `c2` / `c1` / `c0` 相关行数值与本表完全一致，佐证 `c0_das` 复现稳定（`billing.json` 另记 `c0_das_reproduced_iteration01_15_tables_exact: true`）。

**分盲测集（`c3−c0`，solo）**

| 盲测集 | n | mid | `boot_prob` | p |
|---|---|---|---|---|
| `tqtest` | 523 | **−8.0** | 0.1316 | 0.9165 |
| `fq600` | 300 | **+54.0** | **1.0** | 1.36e-04 |
| `fq772` | 386 | **+41.0** | 0.9988 | 1.69e-03 |

**非 Llama 12 格稳健性（`NON_LLAMA_12_CELLS`）**

| 对比 | 模式 | mid | `boot_prob` | p |
|---|---|---|---|---|
| c3−c0 | solo | +42.0 | 0.9988 | 0.0587 |
| c3−c0 | combo | +47.0 | 0.9998 | 0.0099 |
| c3−c1 | combo | +51.0 | 1.0 | 5.33e-04 |
| c3−c2 | combo | +53.0 | 1.0 | 0.0124 |
| c2−c0 | solo | **−5.0** | 0.311 | 0.7371 |
| c2−c1 | solo | **−1.0** | 0.4364 | 0.6146 |

---

## 五、三项必须随数字披露的事实

1. **`tqtest` 格 `c3−c0` 为负（−8.0，`boot_prob` 0.1316）。** 三个盲测集中仅 `fq600`、`fq772` 为正，全格合计的正值由后两者贡献。「全格通过」口径不成立，披露须按格分列。
2. **`c3−c1`（+95 / +100）强于 `c3−c0`（+87 / +92），而 `c1−c0` 为负（−8.0）。** `c1_ff_domain` 相对基线退化，故 `c3` 对 `c1` 的优势含「`c1` 自身退化」成分，不宜作为主要卖点。
3. **剔除 Llama 后 `c2` 的增益消失（`c2−c0` = −5.0、`c2−c1` = −1.0，`boot_prob` 均 < 0.45），但 `c3` 仍稳健为正（+42 ~ +53，`boot_prob` ≥ 0.9988）。** 即 R06 的 `c2` 增益对 Llama 存在依赖，而本轮 `c3` 的增益不依赖单一模型——这是 `c3` 相对 `c2` 最值得主张的一点。

---

## 六、`exam_scorecard_tally.json`

| 指标 | `c0_das` | `c1_ff_domain` | `c2_cl_das_k1` | `c3_hcl_das` |
|---|---|---|---|---|
| `full_exam_45_low_low_ci_gt0` | 43 | 43 | 43 | **43** |
| `full_exam_45_cons_ci_gt0` | 42 | 42 | 42 | **43** |
| `misconception_60_*`（四项） | 60 | 60 | 60 | **60** |
| `row4_same_c_15_*`（两项） | 15 | 15 | 15 | **15** |

四列中唯一分化项为 `full_exam_45_cons_ci_gt0`：`c3_hcl_das` 为 **43**，其余三者均为 42。其余各项四阶梯完全一致——该表测的是各控制器**共同满足的基础门槛**，不用于区分阶梯优劣；区分优劣的信号在 `summary_5models_r07.csv` 的配对差分中。

计费：`scorable_evaluations: 9475`，`blind_cells_scored: 15`，`models_scored: 5`，付费调用与计费点数均为 0。

---

## 七、白名单归档与合规检查

**归档 46 个纯数字 / 脱敏文件**（严格按派发单第三节）

| 类别 | 数量 | 内容 |
|---|---|---|
| `tables/*.csv` | 4 | `controllers_r07` / `blind_15cells_r07` / `main_exam_45_comparison_r07` / `summary_5models_r07` |
| `evidence/*.json` | 7 | `code_lock_verification` / `reversibility_5models` / `blind_spot_audit_5models` / `exam_scorecard_tally` / `joint_bootstrap_5models` / `billing` / `stage_receipt` |
| `<model>/runtime_identity.json` | 5 | 五模型各一 |
| `<model>/summaries/*.json` | 30 | 五模型各 6 项 |

**未拷回**（派发单禁拷项，已逐项核验本地不存在）：`private/` 全目录、`.npz`、`.pt`、`r07_horizon_rollouts.json`、`blind_decisions_*.json`、`private/logs/*.log`。

**合规扫描**

| 检查项 | 结果 |
|---|---|
| 服务器路径 / 主机名 | ✅ 零命中（扫描本机仓库前缀、容器挂载点、服务器数据盘前缀、服务器家目录及主机名共五类模式），拷回内容与暂存区 diff 双重扫描 |
| 原始问答 / 模型生成文本 | ✅ 无。42 个 JSON 全部解析通过，239 条超 60 字符字符串**全部为 sha256 指纹**；4 张 CSV 中仅 `controllers_r07.csv` 的 `hcl_operators` 列含自然语言 |
| `Iteration_01` / `Iteration_02` / `Iteration_03/code` / `results/r06_blind_5models` | ✅ `git diff` 与 `git diff HEAD` 均为空 |
| 入库方式 | 逐路径显式 `git add`（未用 `-A` / `.`），提交标题 `[Claude]` 前缀，无协同署名尾注 |

**关于 `hcl_operators` 列的判断（执行员主动标注）**：该列内容为 negation operator templates（否定算子模板 · 方法论预定义的语法骨架，如 `<subj> CAN not`、`neither`、`never`、`nowhere`）及其激活强度数值，`<subj>` 为占位符而非真实主语。判定其属 H-CL-DAS 方法自身的算子词典条目（与 `active_hcl_minimal_ops`、`active_hcl_raw_ops` 计数列配套），**非**被测数据集的原始问答或模型生成文本，故予保留。此判断已主动标出，最终取舍权在赵磊。

---

## 八、原始产物位置

`private/` 目录、`.npz`、`.pt`、`r07_horizon_rollouts.json`、`blind_decisions_*.json` 及各阶段日志均按白名单规定**仅留存于实验服务器**，未进入公开仓库。需复核原始产物请直接在实验服务器 `Iteration_03/results/r07_hcl_das_5models/` 及 `Iteration_03/logs/` 下查看。

---

## 九、执行员声明

- 全程未修改任何 `.py` / `.json` 文件；未读取任何论文或设计文档正文
- 所有 SHA-256 校验均为独立重算，非读取声明值自证
- 实验服务器上未执行任何 git 命令
- 启动前已确认结果目录不存在、四卡空闲，排除历史残骸与资源争用
- 三项不利事实（`tqtest` 负格、`c1` 退化、`c2` 的 Llama 依赖）主动列出，未作选择性呈现
- 数字均取自流水线产出文件原文，未经二次计算或润饰
