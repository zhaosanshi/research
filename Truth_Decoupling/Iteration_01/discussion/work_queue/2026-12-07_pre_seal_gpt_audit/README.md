# 封存前只读审计附件

撰写：赵磊（GPT-6 Astra 代笔）。2026-12-07，北京时间。仓库基线：`1e7b266`。

主件：[三项审计报告](../2026-12-07_pre_seal_gpt_audit.md)。本目录是新建的审计交付，不改任何原始代码、汇报文档或正在运行的文件。

## 文件索引

| 文件 | 用途 |
|---|---|
| `code_audit.md` | Stage C四点核查、七种误标反例及正常目录隔离 |
| `source_manifest.json`、`snapshot_verification.json` | 只读源码及正式表的来源指纹；指定提交尚未包含side脚本，用服务器读取快照明确区分 |
| `tests.txt`、`check_side_math.json`、`repro_arm_validation.json` | 本地单测与独立合成核查输出，无模型/裁判调用 |
| `numbers_audit.md`、`table_audit_summary.json` | 文档逐格对账范围与结论 |
| `document_cell_checks.csv` | 2590项字段/算术检查账本，逐项给实际值和期望值 |
| `independent_recompute_summary.json`、`independent_record_checks.json` | 逐题独立重建15表、350个区间、465项核对；长题号数组只留数量和摘要 |
| `independent_recomputed_tables.json` | 独立重算后的聚合结果，不包含原问答文本 |
| `main_table_check.csv`、`expanded_table_check.csv` | 15主表及35个整集/半集的紧凑读表底稿 |
| `cost_check.csv`、`normal_cost_breakdown.csv` | 15个生成次数、10个正常题成本分解 |
| `s11_bootstrap_comparison.json`、`single_E_equal_count.json` | S11区间口径核对和单E严格同交卷数补充，不自动替换正式实验表 |
| `s11_s1_supplement.json`、`s11_s1_checks.json` | 第十四节170项补核：S11独立算术/AUROC复算，S1存档打印精度核对 |
| `core_metadata.md`、`core_metadata.json` | 32条核心/直接相关文献的标准元数据及官方来源 |
| `citation_corrections.md` | 年份、会名、作者版本及原论文方法误引的更正建议 |

## 复算方法

`audit_document_tables.py`只读指定Git提交的两份文档及15个正式JSON；`recompute_from_records.py`另外从已判分记录独立重写路由与统计，不导入项目的路由/抽样函数，需要NumPy。`--out`必须指向独立本地输出目录，不指向服务器运行结果。

```bash
python3 audit_document_tables.py --repo /path/to/repo --snapshot /path/to/read_only_snapshot --out /tmp/doc_audit
python3 recompute_from_records.py --snapshot /path/to/read_only_snapshot --out /tmp/item_audit
python3 s11_resampling.py --snapshot /path/to/read_only_snapshot --out /tmp/s11_audit
python3 e_equal_count.py --snapshot /path/to/read_only_snapshot --out /tmp/s11_audit
python3 check_s11_s1.py --repo /path/to/repo --snapshot /path/to/read_only_snapshot --out /tmp/s11_audit
```

输入副本结构：

```text
snapshot/
  tables/final_tables_1206/rule1206_<model>_<set>.json
  final/<model>/settings.json
  final/<model>/records/<set>/<cell>/answers.json
  final/<model>/records/<set>/<cell>/scores.json
  falseqa_ids.json
  confidence_minimal_raw.txt
```

后两份只保留单题ID、源题对/前提类型或每词对数概率，没有问题、参考答案或模型回答文本。原始逐题文件没有上传到本审计附件；持有同一只读副本的人可复算，源SHA在附件中。

`check_s11_s1.py`还读取只读副本的`tables/s11.json`、`tables/s11b.json`、`tables/s1_dircos_qwen9_E2.txt`，用于比对存档输出及显示精度。

Stage C合成检查需要**本次SHA对应的本地select源码副本**（包括未入Git的`stage_c_side_judge.py`及其测试）。它们只构造临时合成数据，不调用服务器脚本的run/发送子命令：

```bash
python3 -I -B check_side_math.py --select-dir /path/to/audit_copy/code/select
python3 -I -B repro_arm_validation.py --select-dir /path/to/audit_copy/code/select
```

这些脚本默认的含义是审核基线：误标反例修复后应变成拒绝，不应为了保持旧断言成功而恢复校验缺口。只读审计未对模型的原始答案重新作真假判定，也未复现引文论文的全部实验。

## 变更记录

| 日期（北京时间） | 内容 | 修改人 |
|---|---|---|
| 2026-12-07 | 建立三项只读审计附件索引与复算说明 | 赵磊（GPT-6 Astra 代笔） |
