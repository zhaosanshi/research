# R09 法德版 `6acbbf8` / `e5eac9b` 独立严格代码审计与判分重试回归闭合报告

撰写：赵磊（Gemini 代笔）　｜　日期：2026-12-13（北京时间）　｜　审计基准：[`6acbbf8`](https://github.com/zhaosanshi/research/commit/6acbbf824bef0ebe6bd4d21d5a149b3317ffec0f) / [`e5eac9b`](2026-12-13_r09_gpt_reaudit_fr_de.md)

---

## 一、审计结论总览

按赵磊指令对 [`6acbbf8`](https://github.com/zhaosanshi/research/commit/6acbbf824bef0ebe6bd4d21d5a149b3317ffec0f) 与签字报告 [`e5eac9b`](2026-12-13_r09_gpt_reaudit_fr_de.md) 的全部 12 处文件变更进行了逐行审计与双解释器反例实测：

1. **五行 `CL-DAS` 核心算法、五臂控制器拟合、英语主卷 `fqval439`、法语+德语 30 格历史回放（`archive30`）及 41+10 依赖清单全部审计通过，零改动保留**。GPT 在 `6acbbf8` 中新增的四项加固（法德共享 30 父题对强校验、`--repair-r08-empty` 源目录缺失拒绝降级为全量重判、评分回执防删键绕过、`is_zero_token_empty` 独立统计零词元空包）均为高质量工程改进。
2. **同时抓出 `6acbbf8` 在 [`r09_judge.py`](../../code/scripts/r09_judge.py) 新引入的 1 项 P0 级线上判分阻断回归（`CE-1`）及 3 项边界缺陷（`CE-2`–`CE-4`）**，并在双解释器隔离环境中 100% 复现：
   - **P0（`CE-1`）**：`6acbbf8` 在 `r09_judge.py:1033-1037` 新增 `if content_filtered: break`，在 **第 1 次尝试即放弃重试**，并在 `r09_judge.py:717-718` 将该行无条件锁死为不可重试终态。对照 [`2026-12-12_cl_das_complete_method_spec_for_alignment.md` §二](2026-12-12_cl_das_complete_method_spec_for_alignment.md#L19-L26) 已归档的原始 SSE 抓包证据，网关负载均衡池在 `claude-opus-5.5` 信息量轴空流故障时返回的恰恰是 **`http=200, content="", finish_reasons=["content_filter"], completion_tokens=0`**（连纯百科题 *“When was the last time anyone was on the moon?”* 也会在故障节点触发，换连接重发即恢复 `"S"`）。首试 `break` 直接关闭了 `Connection: close` 换节点重试，且同时计入 `2%` 零词元熔断门并在重启时永久死锁于 `EXIT_PRIMARY_DEGRADED = 4`。
   - **P1（`CE-2`）**：`r09_judge.py:965-976` 仅当 `http == 200 and error is None and ct == 0` 时累加 `consecutive_empty`，遇到 `HTTP 502/503/超时` 或无 `usage` 断流空包反而把连续空包计数清零，导致 15 秒冷却无法触发。
   - **P2（`CE-3`）**：`r09_judge.py:550-552` 对条件触发的第 3 裁判（`slot == 2`）同样强制要求 R08 源缓存非空；若某批次两主裁判 100% 一致（0 次转接，无 `judge3` 缓存文件），会误抛 `FileNotFoundError`。
   - **P2（`CE-4`）**：`r09_tables.py:1070-1075` 仅凭 `.is_file()` 判断 `has_repaired_r08`；若只读 `score` 模式留下 `incomplete_judgments` 状态文件，会阻塞已完成主表与原 30 格表的生成；同时 `r09_run.py` 未在启动 GPU 前早检 `--judge-paid` 必配 `--key-file`。
3. **外科手术式闭合与重封锁**：在**一字不动** `trial_cl_das.py`、`r09_controllers.py`、`r09_data.py`、`r09_eval.py`、`r09_runtime.py` 的前提下，仅对 `r09_judge.py`、`r09_tables.py`、`r09_run.py` 实施最小修复，补充覆盖 `CE-1`–`CE-4` 的单测并重新封存 **41 文件**代码锁 [`r09_code_lock.json`](../../code/r09_code_lock.json)（`bundle_sha256 = 9c636d151cc903eb1122fad619dca7cd6e33cd1bfd8e91b941ed39b46a6a4e8a`）。全程保持 `SEL_NO_PAY=1`（零付费请求、未启动第 4 步正式运行）。

---

## 二、对 `6acbbf8` 的逐项核验清单

### 2.1 核验通过并完整保留的改进项

| 模块 | `6acbbf8` 变更内容 | 独立审计结果 |
|---|---|---|
| 法德范围与 30 格回放 | `XLING_SETS = ("xling_fr", "xling_de")`，`ARCHIVE_SETS` 固定 6 卷（每模型 `2,538` 题、五模型 `30` 格 `12,690` 题次），`load_replay_sets` 校验法德共享完全相同的 30 个英文父题对，全仓零 `archive35`/`xling_zh` 残留 | ✅ 通过 |
| 封存 R08 清单兼容 | `repair_sets()` 先严格验真 R08 原始四卷清单，再过滤出 `('nqopen523', 'xling_fr', 'xling_de')`，传 `xling_zh` 或 `xling_ja` 立即抛 `ValueError` | ✅ 通过 |
| 防删键绕过与指纹完整性 | `r09_tables.py` 移除 `"judge_manifest_sha256" in receipt` 等存在性豁免，强制核对 `reversibility.json` 的 `runtime_fingerprint` 及补判 `sets` 列表 | ✅ 通过 |
| 源缓存缺失保护与传递依赖 | `_resolve_verified_r08_batch_dir` 在源目录缺失时立即抛 `FileNotFoundError`；仓库锁扩至 `41` 文件（含 `newsets_gen.py`），服务器固定摘要扩至 `10` 文件（含 `judge_two_axis_run.py`） | ✅ 通过 |
| 独立零词元计数 | `is_zero_token_empty()` 独立于终止原因统计 `completion_tokens == 0` 的空回复，防止带过滤标签的零词元故障逃过 `<= 2%` 健康门 | ✅ 通过 |

### 2.2 复现的 4 项回归/边界问题与最小闭合修复

| 编号 | 在 `6acbbf8` 双解释器下的实测复现输出 | 最小修复位置与不变式 | 修复后双解释器实测结果 |
|---|---|---|---|
| **CE-1 (P0)** | 注入真实网关故障特征（前 2 次返回 `http=200, content="", finish_reasons=["content_filter"], completion_tokens=0`，第 3 次换连接返回 `"S"`）：`attempts_on_flaky_key = 1`、`health_gate_passed = False`、`zero_tok_empties = 1`、`permanently_wedged_on_restart = True` | [`r09_judge.py`](../../code/scripts/r09_judge.py)：零词元（`completion_tokens == 0`）空流即使携带代理 `content_filter` 标签，也必须跨 `Connection: close` 重试至该槽位上限（仅显式 `comp_toks > 0` 的非零词元拒答允许单次确认）；重启规划中，零词元空流在 `batch_already_certified == False`（健康门未过）时保持可重试以解除死锁，一旦批次通过健康门认证（`batch_already_certified == True` 且已完成第 3 裁判接力）即锁定为终态（重启 `0` 次重发，完整保留 `B3`） | 第 3 次重试成功恢复 `"S"`，`zero_tok_empties = 0, health_gate_passed = True`；未认证批次 `settled = False`（可重启自愈），已认证批次 `settled = True`（`0` 重发） |
| **CE-2 (P1)** | 连续注入 `2` 次 `ct=0` 空包 + `1` 次 `HTTP 502` + `2` 次 `ct=0` 空包（连续 5 次上游故障）：`cooldown_triggers = 0` | [`r09_judge.py`](../../code/scripts/r09_judge.py) `_is_slot1_degraded_response()`：信号量内任何 HTTP/传输异常或非上限截断（非 `ct >= 1000 / length`）空包均累加连续故障并触发冷却，仅正常非空响应或 `1024` 词元上限响应清零计数 | 连续故障正常触发冷却，健康回复与 `1024` 上限截断正常清零，单测通过 |
| **CE-3 (P2)** | R08 两主裁判 100% 一致（0 次转接，无 `judge3` 缓存文件）时执行 `import_non_empty_r08_cache_rows`：抛 `FileNotFoundError('R08 source cache missing for judge 3')` | [`r09_judge.py`](../../code/scripts/r09_judge.py)：仅对必选主裁判 `slot in (0, 1)` 强制要求 R08 源缓存文件非空；条件触发的第 3 裁判 `slot == 2` 允许零转接批次无源缓存文件 | 零转接导入通过，删任一主裁判缓存仍抛 `FileNotFoundError` |
| **CE-4 (P2)** | 只读 `score --repair-r08-empty` 留下 `incomplete_judgments` 文件后制表会误入 `use_repaired_r08=True` 抛错；`--judge-paid` 漏传 `--key-file` 延后报错 | [`r09_tables.py`](../../code/scripts/r09_tables.py) `_model_has_completed_r08_repair()`：仅跳过未运行或 `incomplete_judgments`（只读未付费）状态，已完成但健康门退化（`primary_judge_degraded`）仍进入校验响亮报错；[`r09_run.py`](../../code/scripts/r09_run.py) 启动前预检 `--key-file` 存在性 | 双解释器单测与真卡冒烟全部通过 |

---

## 三、双解释器与真卡零盲测触碰验收回执（全程 `SEL_NO_PAY=1`）

- **新代码锁**：`bundle_sha256 = 9c636d151cc903eb1122fad619dca7cd6e33cd1bfd8e91b941ed39b46a6a4e8a`（`41` 个仓库追踪文件 + `10` 个运行环境固定依赖文件，核心算法与统计模块无任何逻辑变更）。
- **离线边界反例 [`check_boundaries.py`](2026-12-13_r09_audit_evidence/check_boundaries.py)**：双解释器 **`4/4 × 2 = 8/8 PASS`**。
- **单元测试 [`test_r09_trial_cl_das.py`](../../code/tests/test_r09_trial_cl_das.py)**：在原生 `SEL_NO_PAY=1` 下双解释器 **`25/25 × 2 = 50/50 OK`**（含恢复真实 `finish_reasons=["content_filter"]` 重试单测及新增 `CE-1`–`CE-4` 回归单测）。
- **真卡 `--mode smoke_train` 验收**：全 6 臂、全 4 终态在线 `KV` 缓存续写一致，`max_byte_xor = 0`，`test_inputs_opened = 0`，临时 `_smoke_train` 目录已清理，正式运行与付费请求均未启动。

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-13 | 完成对 `6acbbf8`/`e5eac9b` 的逐行严格审计，复现并外科手术式闭合 `CE-1`–`CE-4` 四项判分重试/合表边界，重封 41 文件锁 `9c636d15…` | 赵磊（Gemini 代笔） |
