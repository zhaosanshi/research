# 纠错专用候选的复算入口

撰写人　赵磊（GPT-6 代笔）　｜　2026-12-17　｜　[复核单](../../discussion/work_queue/2026-12-17_efirst_gpt_report.md) · [逐模型对照](../../discussion/work_queue/2026-12-17_efirst_gpt_tables.md) · [匿名数据](../../results/2026-12-17_efirst_gpt/)

## 只读复算

从 `Truth_Decoupling` 目录执行。只依赖 Python 标准库，保留断言。无需下载模型或访问裁判服务。

```bash
set -eu
D=Iteration_03/code/2026-12-17_efirst_gpt
python3 -B "$D/verify.py"
python3 -B "$D/diagnostics.py"
```

- `verify.py` 核对 `efirst.py` 与 `dev.json` 的文件指纹，逐题复算决策、对照分数和按题配对的区间，与 `metrics.json` 比较。
- `diagnostics.py` 读取 `checks.json`，复算首词、四词元、完整答文弃答标志和弱 C 稳定性检验，与 `diagnostics.json` 比较。输出依次为四种分数、首词与四词元的双弃误判数、弱 C 损失的正确补答、避免的错误补答及取消补答总数。
- 行序为该模型该题集原始顺序。每路分数三元组依次为下界、上界、是否实答。匿名包只含决策标志与判分结果，无法仅据此重判原文或重估隐状态。独立估计需要服务器存档。

## 服务器原始实验

本轮私有输出目录为 `Iteration_03/results/efirst_98ffb4f_20261217`。从该目录读取原始题次时只做对照，不覆盖已有结果。归档依赖与 `98ffb4f` 相同。主生成、四词元、弱 C 三个脚本均保留实跑版本。旧加载器要求能读取两步实验文件，实际使用的两条写入方向来自迭代一。

1. `efirst.py` 加载同模型的冻结参数，先用 `--smoke` 检查 3 道开发题，再用独立的 `--out` 目录复跑。参数说明见[逐模型对照第 7 节](../../discussion/work_queue/2026-12-17_efirst_gpt_tables.md)。
2. `probe4.py` 采集首词和四词元对照，`weaker.py` 仅读取已选中的额外补答，试探较弱的 C。后者需要主脚本的输出。两项都没有再做最终完整生成。
3. `export_dev.py` 用 `--archives` 指向迭代三的结果目录，`--source` 指向原始开发存档，`--run` 指向私有运行目录，`--output` 指向其中的 `dev.json`。它还会核对上一版分数与裁判记录。把 `build_checks.py` 的副本放入同一私有目录执行，按题号校验后生成 `checks.json`。请勿将私有目录中的题目、原答或裁判缓存上传。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-17 | 记录离线复算和私有存档依赖 | 赵磊（GPT-6 代笔） |
