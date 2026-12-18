# AC-Steer 正式评测代码（`ACL2027_Sprint/code`）

本目录包含 **AC-Steer**（Abstention-Conditioned Two-Axis Steering）的独立推理、外部基线适配、三裁判评测、通用能力评测、确定性统计汇总与自动化测试代码。

## 目录结构

| 路径 | 职责 |
|---|---|
| `configs/` | 五模型锁定超参、冻结读出指纹、外部基线指纹与私有路径模板（`paths.example.json`） |
| `protocol/` | 正式评测协议（`PROTOCOL.md`）与分块顺序校验清单（`split_manifest.json`） |
| `src/runtime.py` | 配置加载、SHA-256 校验、模型与冻结方向/读出加载 |
| `src/engine.py` | 紧凑键值缓存续写引擎（`PrefixGate`、`run_ac_steer`、`run_fixed`、随机正交方向生成、前向计量） |
| `src/datasets.py` | 开发集、开发排除集（`heldout`）、剩余尾部（`devtail`）、`PopQA`、`MMLU`、`GSM8K` 读取与顺序校验 |
| `src/baselines.py` | `CAA`、`ITI` 与同层等位移均值差基线适配器 |
| `src/run_qa.py` | 自由问答单卡推理主入口（支持逐臂断点续跑与 `--smoke`） |
| `src/run_capability.py` | `PopQA`、`MMLU`、`GSM8K` 通用能力与边界评测入口（支持 `--shard` 分片与续跑） |
| `src/judge_eval.py` | 三裁判异源多数决并发打分与缓存校验入口（`SEL_NO_PAY=1` 默认拦截付费调用） |
| `src/stats_export.py` | 匿名统计汇总导出（净分上下界、父题聚类配对自助法、Holm 校正、同前缀筛选、同作答数对照、主裁一致率与最坏差值区间） |
| `src/mechanism_audit.py` | 正式结果深层机制补充统计导出（跨 8 基准动作分流、已决正误 AUROC、`MMLU` 选项覆盖与配对准确率、`GSM8K` 警告退化原因计数与一致翻盘题号索引） |
| `tests/test_ac_steer.py` | CPU 单元测试与五模型开发集逐词元 GPU 回归校验 |
| `manifests/RUNBOOK.md` | 三卡并行正式评测操作手册（GPU 1–3） |

## 代码规范

- 本目录下全部 `.py` 文件严格保持**零注释与零文档字符串**，由 `qa_checks/check_acl2027_preflight.py` 通过 `tokenize` 与 `ast` 自动核验。
- 所有私有路径、密钥、题干、生成答文与逐票缓存均通过服务器侧 `paths.json` 注入，不纳入本仓库。

新增测试覆盖分块排重、缓存和续跑校验、能力题分片与截断、同候选统计、精确配对检验和匿名导出完整性。执行顺序见[运行手册](manifests/RUNBOOK.md)。
