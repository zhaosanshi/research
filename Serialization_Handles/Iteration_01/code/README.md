# Iteration_01 / code

`Iteration_01` 主会重构的唯一权威代码目录（严禁直接修改 `00_EMNLP2026_Archive/` 下的旧代码充当新实验）。

## 规划模块
- `configs/`：跨模型统一提示词、任务 Schema 与超参配置（彻底杜绝不同模型私自硬编码不同提示词）；
- `steering_and_rescue/`：免源正向格式救援（Source-Free Positive Format Rescue）、时间承诺窗口干预（Temporal Window Schedule）与 `XGrammar`/`Outlines` 外部语法约束解码对比评测；
- `attribution/`：峰值层及前序层的归因修补（Attribution Patching）与格式路由注意力头（Format-Routing Heads）定位；
- `probes/`：严格纯 JSON 自然失败分布下的解码前风险预测与同层正则化 Linear Probe 强基线；
- `paper_export/`：从 `../results/` 自动校验并直出 LaTeX 表格与逐字定性样例的构建脚本（不一致即 Hard Fail）。

## 铁律
- 绝不在代码或脚本中硬编码任何 API Key、服务器 IP 或密码（一律走环境变量）；
- 任何新脚本先在 1–3 条最小样本上跑通并人工核查原始生成文本后，再投递服务器批量队列。
