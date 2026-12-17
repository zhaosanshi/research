# SS-DAS 五模型复核与补充实验

撰写人　赵磊（GPT-6 代笔）　｜　2026-12-17　｜　[报告](../../discussion/work_queue/2026-12-17_ss_das_gpt_report.md) · [附表](../../discussion/work_queue/2026-12-17_ss_das_gpt_tables.md) · [新旧证据对照](../../discussion/work_queue/2026-12-17_ss_das_gpt_evidence_plan.md)

## 从本仓库离线复算

在 `Truth_Decoupling` 目录运行。前两项只需要 Python 3.10 或以上的标准库，保留断言。最后一项按需运行，用 Matplotlib 3.9.4 绘制两张矢量图。

```bash
set -eu
D=Iteration_03/code/2026-12-17_ss_das_gpt
python3 -B "$D/analysis.py"
python3 -B "$D/tables.py" | diff - Iteration_03/discussion/work_queue/2026-12-17_ss_das_gpt_tables.md
python3 -B "$D/figures.py"
```

[匿名数字](../../results/2026-12-17_ss_das_gpt/numbered.json)按模型、题集、原顺序记录。各行的 v 按 arm_names 指向从 1 开始编号的判票，0 为弃答，−1 为未测。每个判票依次为净分下界、上界、两主裁分数是否相同、两主裁完整票是否相同、两主裁是否都有效。用匿名整数去重，无原输入、原回答和密钥。每行 a 按联合、单 E、单 C、两者均关的顺序编码，0 为按第一路生成，1 为按第二路生成，2 为直接交空。r 按联合、必须作答加 E、原模型、全题 E+C、等规则单 E、等规则单 C、普通单 E 的顺序记录组内名次，0 为弃答，两个普通题集不取名次。w 是短试探与最终输出的词元数。change 是固定批次后文字是否变化，type 的 0 和 1 只用于区分 (QA)² 两个子集。

复算脚本同时检查此前两份机器结果的指纹及分数。使用稀疏检出时还应包含 `results/2026-12-17_efirst_gpt/dev.json` 和 `results/2026-12-17_ss_das_gemini/ss_das_summary.json`。重新生成数字汇总用 `analysis.py --write`，默认只读验证。匿名包可以重算各项统计。原始置信值、答文与判票只留在私有环境。复跑得到的新数据包需要独立记录校验值，现有分析固定核对本次发布的原始指纹。

## 有原始归档时复跑

五模型共用同一程序。保留 `b9061b3` 的运行环境和导入依赖，使用原评测容器内的项目根目录。在同一 GPU 上一次只跑一个模型。原实验目录名为 `Iteration_03/results/ss_audit_b9061b3_20261217`，其中仅 `supplement_votes.json` 是新增的去重裁判缓存。复跑时使用独立输出目录，保留 `b9061b3` 及此前的全部输入。不要将私有工作目录直接入库。

1. `audit_stream.py` 先以 `--smoke` 跑三道，再按原始顺序跑五模型，分别调用同一个函数做四路消融，并做同决策固定批次对照。`pad_only.py` 在临时目录将原脚本最终生成的索引替换一行，对三个出现关键变分的模型再验证，忽略空答占位结果。源文件指纹严格核对，原脚本保持不变。
2. `confidence_curve.py` 重放联合版、原模型和全题 E+C，生成必须作答加 E，采集按词元平均的对数概率，重跑八档 C。剂量取训练投影间距的倍数，不用曲线选档。`ablation_confidence.py` 补两种等规则单项和满档 E 的置信度，核对答文逐字一致。所有模型脚本共用 `--model --source --prev --gemini --out`，分别指定模型、开发题根目录、两步实验存档、Gemini 的脚本及原始输出目录、新的私有运行目录。输出目录含 `code` 子目录，其中放置本次运行的 Python 源码。
3. `score_development.py --archives … --source … --out …` 默认只检查，分别指定迭代三结果父目录、开发题目录、本次私有运行目录。复用原项目缓存并按题面、参考答案、错误答案及实答构造去重键。需补判时才显式启用 `--send`、`--key-file`、`--cap` 和项目的付费环境开关。只送匿名问答判分，不送模型名、实验条件或讨论材料。原始生成、运行日志及裁判缓存均不进入此公开包。全部分数齐备后用 `--export` 输出私有中间表。`anonymous.py --run …` 产生可复算的数字包。
4. `split_check.py --source … --orders …` 对照开发题记录与冻结题序，核验训练近重复与配对题。原始顺序取 R09 的 `blind_decisions_*.json`。仅读取清单和排重所需资料，没有生成或者评分留出卷。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-17 | 增加同规则消融、强制作答、置信度对照、八档曲线及数值复算 | 赵磊（GPT-6 代笔） |
