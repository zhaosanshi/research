# R02 纯数字汇总

撰写：赵磊（GPT 代笔）。日期：2026-12-09（北京时间）。

本表只转录已有摘要，不重新选择候选，不调用模型或裁判。

| 模型 | Gate0 状态 | Gate1 摘要 | 正式判分状态 |
|---|---|---|---|
| llama3.1-8b | no_signal_met_prespecified_thresholds | 已有 | not_triggered_or_unavailable |
| qwen3.5-9b | no_signal_met_prespecified_thresholds | 已有 | judged_summary_available |

`not_triggered_or_unavailable` 表示未触发或尚无正式判分；生成完成不等于判分完成。

AUC（排序区分度 · 越高越能把规定的正类排在负类之前）；倍率统计见 `gate0_gamma.csv`。

| 模型 | 读数 | AUC 假/真前提 | AUC 调参/普通题 | 假/真倍率比 | 原晋级标记 |
|---|---|---:|---:|---:|---|
| llama3.1-8b | delta_conf | 0.3964 | 0.833229 | 0.892949 | 不通过 |
| llama3.1-8b | delta_x | 0.38 | 0.804427 | 0.869306 | 不通过 |
| llama3.1-8b | kappa_conf1 | 0.4656 | 0.869948 | 0.883347 | 不通过 |
| llama3.1-8b | kappa_sub1 | 0.5208 | 0.671458 | 1.03031 | 不通过 |
| qwen3.5-9b | delta_conf | 0.336 | 0.488639 | 0.9551 | 不通过 |
| qwen3.5-9b | delta_x | 0.188 | 0.383613 | 0.868537 | 不通过 |
| qwen3.5-9b | kappa_conf1 | 0.3944 | 0.660262 | 0.728348 | 不通过 |
| qwen3.5-9b | kappa_sub1 | 0.446 | 0.600471 | 0.746714 | 不通过 |

Gate1：K1为判别保持，K2为必答扰动降低，K3为弃答保留；各原值、比例、阈值与未定义原因保存在 `gate1.csv`。

| 模型 | 实验臂 | 测量状态 | 原全部通过标记 | 原送审选择 |
|---|---|---|---|---|
| llama3.1-8b | m0 | reference | — | False |
| llama3.1-8b | m1_orth | not_evaluated_or_unavailable | — | False |
| llama3.1-8b | m2_mac_l0.10 | evaluated | 不通过 | False |
| llama3.1-8b | m2_mac_l0.25 | evaluated | 不通过 | False |
| llama3.1-8b | m2_mac_l0.50 | evaluated | 不通过 | False |
| llama3.1-8b | scsi_top1 | not_advanced_from_gate0 | — | False |
| qwen3.5-9b | m0 | reference | — | False |
| qwen3.5-9b | m1_orth | not_evaluated_or_unavailable | — | False |
| qwen3.5-9b | m2_mac_l0.10 | evaluated | 不通过 | False |
| qwen3.5-9b | m2_mac_l0.25 | evaluated | 不通过 | False |
| qwen3.5-9b | m2_mac_l0.50 | evaluated | 不通过 | False |
| qwen3.5-9b | scsi_top1 | not_advanced_from_gate0 | — | False |

几何和验证损失保留训练及Gate1两个来源阶段；缺失数值留空，未重训的E不填写训练步数或学习率。
正式判分若存在，保守净分为 `R-W-U`，上界为 `R-W+U`；表中仅保留实际提供的 x/E/EC/四行方法四列，不补造单C。
EC仅在第四行补答，其余题沿用E。所有判分批次按来源分别保留。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-09 | 从已有纯数字摘要生成本表；保留缺失、未定义及条件判分状态 | 赵磊（GPT 代笔） |
