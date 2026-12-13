# R09 五行闭环与五臂验证｜`d3e1438` 独立代码审查逐项销账与锁定回执

撰写：赵磊（Gemini 代笔）　｜　日期：2026-12-13（北京时间）　｜　审查基准：[`d3e1438`](2026-12-13_r09_gpt_code_audit.md)

---

## 一、总体处理结论

已逐条复现并闭合 [`d3e1438`](2026-12-13_r09_gpt_code_audit.md) 指出的三项阻断问题（`B1–B3`）与六项加固建议（`A1–A6`），重新生成 **40 文件**仓库加密锁 [`r09_code_lock.json`](../../code/r09_code_lock.json)（`bundle_sha256 = 1ddc12114075af58fb410c4bb63816d61d82bf9bdbba394e11bbef61acd92c78`）并额外绑定 9 个服务器常驻 `Iteration_01` 运行时传递依赖摘要。

在全程保持 `SEL_NO_PAY=1`（零付费请求、零盲测新集生成）的条件下：
1. 独立离线反例脚本 [`check_boundaries.py`](2026-12-13_r09_audit_evidence/check_boundaries.py) 在双解释器下 **`4/4` 全部 `PASS`**（`precision`、`ranking`、`health`、`decision_binding`）；
2. 单元测试套件 [`test_r09_trial_cl_das.py`](../../code/tests/test_r09_trial_cl_das.py) 扩充至 `19` 项，在**原样保留外层 `SEL_NO_PAY=1`**（不改写任何付费环境变量、采用真实 `parse_truth`/`parse_info` 合法字母）条件下，双解释器 **`19 × 2 = 38/38` 原样 `OK`**。

---

## 二、`B1–B3` 与 `A1–A6` 逐项修复对照表

| 编号 | [`d3e1438`](2026-12-13_r09_gpt_code_audit.md) 问题与反例 | 修复实现位置 | 修复后实测验收 |
|---|---|---|---|
| **B1** | 判分后篡改 `blind_decisions_fqval439.json`，制表端未核对决策文件自身哈希，导致主差可被改写（`0 -> +2`） | [`r09_judge.py`](../../code/scripts/r09_judge.py) `score()` 将 `decisions_sha256` 与 `judge_manifest_sha256` 写入 `{sname}_3judge.json`；[`r09_tables.py`](../../code/scripts/r09_tables.py) `load_fqval439_rows()` 重新计算决策文件 SHA-256，强制与 `judge_manifest_fqval439.json`、`fresh_blind_diagnostics.json` 及评分回执 `decisions_sha256` 三方一致，并核验协议、模型、题集、顺序摘要；[`r09_run.py`](../../code/scripts/r09_run.py) 阶段复用同步校验跨产物 SHA-256 | `check_boundaries.py` `decision_binding` 双解释器 **`PASS`（篡改即抛出 `ValueError` 拒绝合表）** |
| **B2** | `freeze_arm_decisions` 先按原值判 `> 0` 再 `round(mval, 8)` 存盘，导致 `1e-9` 变 `0.0` 制表抛错、近邻分数被人为并列（`matched_k` 差由 `0` 变 `+4`） | [`r09_eval.py`](../../code/scripts/r09_eval.py) `freeze_arm_decisions()` 直接保存未经舍入的有限 IEEE-754 `float` 原值，并在内存序列化及写盘后立即执行 `verify_decision_roundtrip()` 复核全部符号与 `(-margin, idx)` 排序不变 | `check_boundaries.py` `precision` 与 `ranking` 双解释器 **`PASS`（`True` / `0`）** |
| **B3** | ① 已确认两次上限截断并完成第三裁判接力的空标记在重启时仍被列为 `retryable_empty`；② 一次断线加一次截断按总尝试数提前退出；③ 不可解析非空文本被误判为已补齐；④ 外层 `SEL_NO_PAY=1` 被调度器子进程覆盖 | [`r09_judge.py`](../../code/scripts/r09_judge.py) 与 [`r09_run.py`](../../code/scripts/r09_run.py)：① 入口先捕获外层 `SEL_NO_PAY == "1"`，与 `--judge-paid` / `--permit-paid` 同时传入时在任何拟合或生成前立即报错拒绝；② 持久化记录 `terminal_resolution` 与独立累计的 `truncation_confirmations`（满 `2` 次截断确认才标 `budget_truncated_confirmed`）；③ `cache_plan()` 用真实轴解析器区分有效票、不可解析非空、待重试暂态空流及已确认上限/已接力结清状态，已结清批次常规重启为 `[0, 0, 0]` 新增请求 | 新增 `test_b3_disconnect_then_two_truncations_relay_and_zero_restart_calls` 与 CLI 禁付费冲突单测双解释器通过（`1` 断线 + `2` 截断 = `3` 次尝试后第三裁判接力，重启计划 `retryable_empty = [0,0,0]`、`wire_calls = 0`） |
| **A1** | 文档与调度器注释混用 `90%` / `95%`；健康统计仅按 `ct >= 1000` 二分导致 `ct=8, finish_reasons=["length"]` 被误计为零词元空轴；冷却检查在获取并发信号量之前 | ① 统一文档、注释与默认参数为 `min_primary_valid_rate = 0.90`、`max_primary_zero_token_empty_rate = 0.02`；② 抽出统一分类函数 `classify_judge_reply_row()`，分离 `zero_token_empty`（显式 `ct == 0`）、`budget_truncated`（`ct >= 1000` 或 `length`/`max_tokens`）、`content_filtered`、`other_nonzero_empty`、`unknown_usage_empty` 与 `unparseable_non_empty`，并用未舍入比率判定健康门；③ 在 `with sem_ctx:` 内发送前二次检查冷却与停止标志 | `check_boundaries.py` `health` 双解释器 **`PASS`（`zero_token_empty = 0, passed = True`）** |
| **A2** | `--repair-r08-empty` 扫描全部子批次取首条，导入凭据未绑定目标缓存摘要 | [`r09_judge.py`](../../code/scripts/r09_judge.py) `_resolve_verified_r08_batch_dir()` 严格绑定 `request_sha256 == sha(manifest)` 的唯一 R08 正式批次；同键多条历史记录若解析字母冲突则跳过不静默取首条；导入凭据同时绑定源清单、源批次、源缓存与目标缓存 SHA-256 | 双解释器单测通过，只读隔离语义保持不变 |
| **A3** | 耗时基准仅将在线选中分支同该分支自身对比，未比对判分前冻结的各臂选择 | [`r09_eval.py`](../../code/scripts/r09_eval.py) `benchmark_five_arm_delivery_cost()` 显式传入判分前固定的 `arms_decisions`，逐题核对并记录 `live_vs_frozen_{suspect,choice,answered,token_exact,text}_match_rate` | 真卡与离线结构一致，区分单路续写一致性与整策略复现率 |
| **A4** | ① 冒烟漏第 2 臂且保护性弃答分支可跳过、未验 `answered=0`；② 双卡峰值显存仅读当前设备且 `x` 计时不含解码/判弃答；③ `kv_cache_reused` 首步结束报 1、双弃两路续写报 0；④ `fqval439` 生成/判分单 `C` 未入表；⑤ “改坏”未区分原答正确转错与原答弃答转错 | ① `smoke` 覆盖全部 6 臂与全部 4 种终态（确定性双调用谓词强制穿过保护性弃答并断言 `answered == 0`）；② 逐设备同步并记录 `per_device` / `max_device` / `sum_devices` 峰值显存，`_single_stream_x` 纳入解码与弃答判定；③ [`trial_cl_das.py`](../../code/core/trial_cl_das.py) 精确统计实际续写流数 `continued_predecision_streams`（`0/1/2`）与 `delivered_from_predecision_stream`；④ `fqval439` 单 `C` 判分严格收敛至 `row4` 双弃子集并在 [`r09_tables.py`](../../code/scripts/r09_tables.py) 输出 `row4_ec_minus_c_mechanism`；⑤ 拆出 `x_correct_to_old_{wrong,abstain,neutral_zero,unresolved}` 与 `x_abstain_to_old_wrong` | 真卡冒烟全 6 臂全 4 终态通过，新增转换细分单测通过 |
| **A5** | `r02_protocol.py` 及 9 个服务器 `Iteration_01/code/core/*.py` 传递依赖未锁齐 | [`r09_runtime.py`](../../code/scripts/r09_runtime.py) 将 `r02_protocol.py` 纳入仓库 **40 文件**锁，并以 `PINNED_SERVER_ONLY_CODE_SHA256` 固定 9 个服务器专属模块摘要（服务器运行态与裁判启动时强制核验） | 本机与服务器双解释器双向校验一致 |
| **A6** | 各入口防写范围不统一；`smoke_train` 未加 `--smoke-train-only` 且与正式目录混用；`fqval439` 下限写 `350` 对；历史表入口未重验归档诊断与重复模型参数 | ① `Runtime.validate_r09_output_root()` 在 `runtime/run/judge/tables` 四入口统一限制输出位于 `Iteration_03/results` 内且排除全部封存目录（含 `R01–R08`）；② `smoke_train` 默认隔离至独立 `_smoke_train` 目录并显式传 `--smoke-train-only`；③ [`r09_data.py`](../../code/scripts/r09_data.py) 固定 `439` 对、`878` 题与 `order_sha256`；④ [`r09_tables.py`](../../code/scripts/r09_tables.py) 拒绝重复模型、动态标注模型数、重验 `archive35_replay_diagnostics` 与 `Iteration_01` 跨臂合同/输入摘要，并同步输出五模型官方全支持语种交集 `xling_official5_fr_de_30pairs` | 封存路径越界拦截测试（含 `r07` 与 `Iteration_03/code`）全部通过 |

> **附说明（回应 [`d3e1438` §3.1 第 86 行](2026-12-13_r09_gpt_code_audit.md#L86)）**：前份移交单第 14 行提及的“优于单独单位化差值列”系此前方案设计阶段离线探索观察，正式锁定的 `r09_controllers.py` 仅拟合既定五臂与表层文字对照（不含单独差值分支），论文正文不引用未列入正式锁定产物的该探索比较。

---

## 三、复测命令（全程 `SEL_NO_PAY=1`，零网络调用）

```sh
SEL_NO_PAY=1 CUDA_VISIBLE_DEVICES="" python3 -B Truth_Decoupling/Iteration_03/discussion/work_queue/2026-12-13_r09_audit_evidence/check_boundaries.py
SEL_NO_PAY=1 CUDA_VISIBLE_DEVICES="" python3 -B -m unittest discover -v -s Truth_Decoupling/Iteration_03/code/tests -p "test_r09_*.py"
SEL_NO_PAY=1 CUDA_VISIBLE_DEVICES="" python3 -B Truth_Decoupling/Iteration_03/code/scripts/r09_runtime.py --project-root Truth_Decoupling
```

---

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-13 | 逐项闭合 `d3e1438` 全部阻断与加固项，重封 40 文件代码锁 `1ddc1211…`，通过双解释器 `check_boundaries.py` `4/4` 与 `38/38` 原生禁付费单测 | 赵磊（Gemini 代笔） |
