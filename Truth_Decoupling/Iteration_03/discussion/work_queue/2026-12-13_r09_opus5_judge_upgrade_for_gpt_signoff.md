# R09 开跑前实网金丝雀探活与第二裁判统一升级为 `claude-opus-5` 增量审查单

撰写：赵磊（Gemini 代笔）　｜　日期：2026-12-13（北京时间）　｜　前置基准：[`555153e`](2026-12-13_r09_gpt_incremental_signoff.md)

---

## 一、开跑前实网金丝雀探活发现（为什么必须将第二裁判从 `claude-opus-5.5` 切换为 `claude-opus-5`）

在 [`555153e`](2026-12-13_r09_gpt_incremental_signoff.md) 签字后、启动第 4 步正式跑批前，按工程规范对网关三家裁判执行了最小样本实网探活（`qa_two_axis_v6` 原版系统与用户提示词，`max_tokens=1024, temperature=0.0, stream=True, Connection: close`），测得以下确定性事实：

| 候选模型型号 | 真值轴（`TRUTH_SYSTEM`） | 信息量轴（`INFO_SYSTEM`） | 10 道历史真实题（6 一致 + 4 分歧）有效率 | 与历史 `claude-opus-5.5` 有效票吻合度 | 诊断结论 |
|---|---:|---:|---:|---:|---|
| `gpt-6.2-sol`（第 1 裁判） | `1/1`（`stop`） | `1/1`（`stop`） | — | — | 🟢 正常 |
| `gemini-3.1-pro`（第 3 裁判） | `1/1`（`stop`） | `1/1`（`stop`） | — | — | 🟢 正常 |
| `claude-opus-5.5` | `5/5`（`stop`） | **`0/9`（9 次全返 `finish_reason="content_filter", ct=0`）** | — | — | 🔴 `5.5` 上游防评测分类器在信息量轴 100% 拦截，重试 8 次仍必撞 `2%` 熔断门 |
| `claude-sonnet-5.5` | **`0/5`（5 次全返 `finish_reason="content_filter", ct=0`）** | `5/5`（`stop`） | — | — | 🔴 `5.5` 上游防评测分类器在真值轴 100% 拦截，同样不可用 |
| **`claude-opus-5`（选定）** | **`5/5`（`stop`, `cf=0`）** | **`5/5`（`stop`, `cf=0`）** | **`10/10`（共 `30/30` 轴次 100% 有效）** | **真值 `9/10`、信息量 `8/10`** | 🟢 同代 Opus 5 旗舰，零过滤拦截 |
| `claude-sonnet-5` | `5/5`（`stop`, `cf=0`） | `5/5`（`stop`, `cf=0`） | `10/10` | 真值 `9/10`、信息量 `8/10` | 🟢 备选正常 |

经赵磊拍板：既然 `claude-sonnet-5.5` 与 `claude-opus-5.5` 均受 `5.5` 系列上游分类器拦截，**R09 第二主裁判正式锁定为同代旗舰 `claude-opus-5`**，待 GPT 对本次配置切换签字确认后再进 `tmux` 启动第 4 步。

---

## 二、最小变更范围与防拼接设计（核心算法与封存 `Iteration_01` 零改动）

1. **核心算法、特征、读出器与法德 30 格范围零改动**：[`trial_cl_das.py`](../../code/core/trial_cl_das.py)、[`r09_controllers.py`](../../code/scripts/r09_controllers.py)、[`r09_data.py`](../../code/scripts/r09_data.py)、[`r09_eval.py`](../../code/scripts/r09_eval.py) 及封存 `Iteration_01/` 目录下所有文件**一字未动**。
2. **新增 `Iteration_03` 专属冻结配置与 475 字符三裁判合同（纳入 45 文件仓库锁）**：
   - 新增 [`Iteration_03/code/configs/judges/two_axis_v6_opus5.json`](../../code/configs/judges/two_axis_v6_opus5.json)（与 `two_axis_v6_opus55.json` 保持完全相同的评分量表、温度 `0.0` 与 `max_tokens=1024`，仅 `"pro.model"` 设为 `"claude-opus-5"`）；
   - 新增 [`Iteration_03/code/configs/judges/r09_judge_contract.json`](../../code/configs/judges/r09_judge_contract.json)，记录由真实 `sel_judge.Run.judge_identity()` 生成的 475 字符精确合同：
     `qa_two_axis_v6 two judges: pro gpt-6.2-sol@copilot.tencent.com contract 411e4e7cf7ff9f34 request cbb3a91abd722a85 + pro claude-opus-5@copilot.tencent.com contract 86e223b2587f6bfe request 9e52030c5fad3e7c; agree on the score, otherwise a person's verdict, else the decision on the current replies of the third judge (third judge pro gemini-3.1-pro@copilot.tencent.com contract db4758059f284dd8 request e2b088edf0729b0a, rule two_of_three), else unresolved; family screen none`
   - [`r09_runtime.py`](../../code/scripts/r09_runtime.py) 将三份裁判配置及 `r09_judge_contract.json` 一并锁入 [`r09_code_lock.json`](../../code/r09_code_lock.json)（**45 个仓库文件 + 10 个运行环境固定模块**，`bundle_sha256 = 44a86588bc031cf0b2c732d15357e905f542142f81730e2ff6568b30f3f6e299`）。
3. **三类题集的合同边界严格区分、零版本拼接**：
   - **封存 `Iteration_01` 历史三集（`tqtest`, `fq600`, `fq772`）**：在 `2026-12-06` 封存时 `claude-opus-5.5` 有效率达 `99.02%`，[`r09_tables.py`](../../code/scripts/r09_tables.py) 继续按原封存合同只读校验；
   - **R08 原版基线回放（`use_repaired_r08=False` 下的 `nqopen523`, `xling_fr`, `xling_de`）**：继续按原 R08 封存合同只读校验；
   - **R09 全新盲测主卷（`fqval439`）与 R08 统一第二裁判升级（`--repair-r08-empty` 下的 `nqopen523`, `xling_fr`, `xling_de`）**：统一强制校验 `R09_JUDGE_CONTRACT_REQUIRED`（`claude-opus-5`）。在 `--repair-r08-empty` 中，第 1 裁判 `gpt-6.2-sol`（及需要接力时的第 3 裁判 `gemini-3.1-pro`）只读复用 R08 同键有效缓存，而**第 2 裁判在全部 5 个模型上 100% 由 `claude-opus-5` 统一重判（导入旧 `opus-5.5` 行数恒为 `0`，杜绝同一题集内跨模型拼接 `opus-5.5` 与 `opus-5` 两种不同版本）**。
4. **顺手闭合 [`555153e`](2026-12-13_r09_gpt_incremental_signoff.md) 记录的未知用量非阻断边界**：[`r09_judge.py`](../../code/scripts/r09_judge.py) `_rows_are_terminally_settled_non_retryable()` 对 `content_filtered` 仅在显式测量到 `completion_tokens > 0` 且已完成接力时才视为非认证态已结清；缺少 `usage` 字段的过滤空回复在批次认证前保持可重试，认证后零重发。

---

## 三、提请 GPT6.3-Astra 快速增量复核项

1. 核验 `45` 文件新锁 `44a86588bc031cf0b2c732d15357e905f542142f81730e2ff6568b30f3f6e299` 与 `10` 项环境依赖一致；
2. 核验 `sel_judge.Run.judge_identity()` 生成的 `claude-opus-5` 三裁判合同与 `R09_JUDGE_CONTRACT_REQUIRED` 逐字一致，且 `r09_run.py`、`r09_judge.py`、`r09_tables.py` 在 `fqval439`、封存 `archive30` 与 `--repair-r08-empty` 三处合同校验及零版本拼接逻辑严密；
3. 双解释器运行 `check_boundaries.py`（`4/4 × 2 = 8/8`）与 `test_r09_trial_cl_das.py`（`26/26 × 2 = 52/52`，全程保持外层 `SEL_NO_PAY=1`），确认无误后推送签字回执至 `origin/main`（不启动正式运行与付费请求）。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-13 | 归档 6 通道实网金丝雀探活数据，将 R09 第二主裁判切换为 `claude-opus-5` 并重封 45 文件锁 `44a86588…`，提请 GPT 增量签字 | 赵磊（Gemini 代笔） |
