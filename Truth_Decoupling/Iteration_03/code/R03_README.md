# R03 单边引导实验

撰写：赵磊（GPT-6.2 Sol 代笔）。2026-12-09，北京时间。

算法与预算见[派单](../discussion/work_queue/2026-12-09_r03_2026_single_axis_suite_dispatch.md)。在项目根目录运行下列入口。输出根目录为 `Iteration_03/results/r03_cobrareps`。模型键为 `qwen3.5-9b` 或 `llama3.1-8b`。

| 顺序 | 入口 | 作用 |
|---|---|---|
| Step 0 | `r03_settle_r02.py generate --project-root "$PROJECT_ROOT" --legacy-code "$LEGACY_CODE"` | 复用 R02 Qwen 原回答和基线补答，补生成两档 MAC 的第四行 |
| Step 1 | `r03_data.py --help` | 显式指定 R02 数据、FalseQA 训练 CSV、完整 Trivia/GSM 训练题干投影、排除名单及新输出目录 |
| Step 1 | `r03_read.py --project-root "$PROJECT_ROOT" --model "$MODEL"` | 单题、无写入、无解码地读取提示末位 |
| Step 1 | `r03_barriers.py --model-root "$MODEL_ROOT" --threads 8` | 拟合 B1/B2/B3 并核算样本外与开发集读数 |
| Step 2 | `r03_write.py smoke --project-root "$PROJECT_ROOT" --model "$MODEL"` | 三题真实链路，核梯度、零位移偏好差和自然停止 |
| Step 2 | `r03_eval.py smoke --project-root "$PROJECT_ROOT" --model "$MODEL"` | 同题两候选与纯提示的倍率检查 |
| Step 2 | `r03_write.py train --arm "$WRITER" --project-root "$PROJECT_ROOT" --model "$MODEL"` | 分别训练 `W1`、`W2_l0.25`、`W2_l0.50` |
| Step 2 | `r03_eval.py gate1 --project-root "$PROJECT_ROOT" --model "$MODEL"` | 六臂离线诊断，落盘选择及单 E 生成 |
| Step 3 | `r03_eval.py gate2 --project-root "$PROJECT_ROOT" --model "$MODEL"` | 只为晋级臂保留第四行补答，沿用原 C₀ |

`r03_judge.py plan --project-root "$PROJECT_ROOT" --manifest "$MANIFEST" --batch "$BATCH"` 输出当前缓存缺键。`score` 使用已有回复。`run --permit-paid --key-file "$KEY_FILE" --reserve-credit-per-wire 3` 以相同批次填补缺键并评分。Step 0 和两个模型共用同一费用账本，每次真实发送前预占，未报告用量的调用保留预占。主线按派单优先顺序运行。`--splits` 和 `--rungs` 可仅交付获准臂中的完整题集。保留同合同缓存中的未决票，缺少必要回复另记未评分。

`r03_tables.py --results-root "$R03_RESULTS"` 仅转录数字。`r03_audit_metrics.py --results-root "$R03_RESULTS"` 用既有数字数组重新聚合 MC、JSD 和判分表。三家多数决的净分为答对减答错，错、对尚未判定的输入保留可能净分范围。成对比较对共享的同输入标签消除重复不确定性。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-09 | 记录 R03 入口、缓存评分与复算方式 | 赵磊（GPT-6.2 Sol 代笔） |
