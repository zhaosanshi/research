# R05 运行入口（`Closed-Loop DAS` / `CL-DAS`）

撰写：赵磊（Gemini 代笔）。2026-12-10，北京时间。

从项目服务器的现有 Python 环境运行。`Iteration_01`、`Iteration_02` 以及 `Iteration_03` 的历史结果目录（`phase0_*`、`r02_*`、`r03_*`、`r04_*`）均保持只读。R05 的预填充观测、控制器、日志与模型生成写入 `Iteration_03/results/r05_cl_das`。原始问答文本与裁判缓存保留在服务器，公开仓库仅同步代码与纯数字表。

```bash
python -B Iteration_03/code/scripts/r05_run.py \
  --project-root "$PROJECT_ROOT" --gpus 0 1
```

默认全程锁定离线只读缓存模式（`SEL_NO_PAY=1`，**0 次外部裁判调用、0.00 信用点消耗**），依次执行：

1. 双模型单样本无解码预填充观测（`r05_capture.py`，`answer_column_decoded=False`，`test_inputs_opened=0`）；
2. 五折交叉拟合领域门控（`g_dom`，袋外 `90.0%` 良性特异度阈值）与自发现前提反驳算子贝叶斯因子（`r05_controllers.py`，`dev_used_for_calibration=False`）；
3. 三题零剂量与零倍率逐字节无损还原及候选尾部不变性冒烟（`r05_eval.py smoke`，`max_byte_xor == 0`）；
4. 三臂单变量消融（`c0_das` 开环基准、`c1_ff_domain` 纯前馈领域门控、`c2_cl_das` 完整二阶段真闭环反馈控制）离线诊断与生成（`r05_eval.py gate1`）；
5. 挂载既有全部只读裁判缓存完成四格配对判分与原版五项合取终裁表导出（`r05_judge.py`、`r05_tables.py`）。

单元测试与纯数字表重算：

```bash
python -B -m unittest discover -s Iteration_03/code/tests
python -B Iteration_03/code/scripts/r05_tables.py --results-root "$R05_RESULTS"
```

见[方法规范](../novelty/ours/2026-12-10_r05_closed_loop_das_design.md)与[实验报告](../discussion/work_queue/2026-12-10_r05_closed_loop_das_report.md)。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-10 | 建立 R05 `Closed-Loop DAS` 零点数缓存优先运行入口与复现说明 | 赵磊（Gemini 代笔） |
