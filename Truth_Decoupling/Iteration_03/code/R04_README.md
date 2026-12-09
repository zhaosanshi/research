# R04 运行入口

撰写：赵磊（GPT-6.2 Sol 代笔）。2026-12-09，北京时间。

从项目服务器的现有 Python 环境运行。旧实验证据作为只读输入。R04 的控制器、日志、训练张量与模型生成写入 `Iteration_03/results/r04_arc_das`。原始数据和裁判缓存保留在服务器。

```bash
python -B Iteration_03/code/scripts/r04_run.py \
  --project-root "$PROJECT_ROOT" --gpus 0 1 \
  --permit-paid --key-file "$JUDGE_KEY_FILE"
```

入口依次准备共用题单、核对已封存控制器、进行三题置零和读出冒烟、训练混合 E、做七臂诊断，再先评两模型 FalseQA、后评 TruthfulQA。逐阶段日志和退出码位于结果目录的 `private/logs`。可在服务器 tmux 内运行。独立入口和参数可用各脚本的 `--help` 查看。

裁判批次共用450信用点及2,200次发送上限。额度预占保留到服务返回用量，无法确认用量则保留预占。只有四格核心批次收齐且累计低于280信用点，才补评开环混合 E。原版基准仅使用缓存。若出现缺票，保留实际缺票计数及净分范围，普适性标记为未完成。两阶段第四行沿用原 C₀。

```bash
python -B -m unittest discover -s Iteration_03/code/tests
python -B Iteration_03/code/scripts/r04_tables.py --results-root "$R04_RESULTS"
```

见[任务单](../discussion/work_queue/2026-12-09_r04_arc_das_rank1_closed_loop_dispatch.md)与[独立审阅](../discussion/work_queue/2026-12-09_r04_method_review.md)。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-09 | 记录 R04 分阶段运行、预算和 CPU 检查 | 赵磊（GPT-6.2 Sol 代笔） |
