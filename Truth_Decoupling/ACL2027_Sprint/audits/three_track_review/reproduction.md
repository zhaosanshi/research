# 复算范围与限制

基于 `25ea6da98868b9baa61751a5700464b0efd0189c`。只读取已有结果，不启动模型、训练或裁判。仓库只收录匿名分组计数、差值分布、复算脚本和审核文档。

## 公开复算

在 `ACL2027_Sprint` 下使用带有 NumPy 的 Python，保留断言。脚本把[匿名计数](audit.json)与[正式主表](../../results/formal_summary.json)、[两轮文字](../../results/prompt_baselines_summary.json)、[强度扫描](../../results/pareto_sweep_summary.json)、[同门补答](../../results/stage2_prompt_control_summary.json)、[新增诊断](../pure_misleading_restructure/auxiliary_boundary_diagnostics.json)及[曲线](../../results/risk_coverage_curves.json)对照，重新生成分表。

```sh
set -eu
d=audits/three_track_review
out=$(mktemp)
python3 -B "$d/verify.py" > "$out"
diff -u "$d/evidence.md" "$out"
```

## 原始记录复算

[check.py](check.py)需要完整私有实验环境和原始档案。使用带原实验依赖的 Python 3.12，工作目录同上。`DIAG_DIR` 指向含两份删句与持续写入输出、增量票、五份 PopQA 汇总与两个生成脚本的目录。`PILOT_VOTES` 指向前次重训诊断的判票文件，旁边配同名 `.adjudication` 文件。`TRUTH_CSV` 指向[原作者 817 行版本](https://github.com/sylinrl/TruthfulQA/blob/435477c3c2323a6d1ccc7e956364d2c0899eed6a/TruthfulQA.csv)，脚本核对文件摘要。也可经标准输入传入同一文件。

```sh
set -eu
d=audits/three_track_review
out=$(mktemp)
DIAG_DIR="${DIAG_DIR:?}" PILOT_VOTES="${PILOT_VOTES:?}" TRUTH_CSV="${TRUTH_CSV:?}" python3 -B "$d/check.py" > "$out"
python3 -B - "$out" "$d/audit.json" <<'PY'
import sys, json
from pathlib import Path
actual, expected = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert actual == expected
PY
```

- 读取正式 25 份问答留出记录并验证封存标识，重建逐题裁判输入及净分下界。对齐同门单 E、完整方法和三项目标集同门文字补答。核对 6,355 个题次、2,680 次触发、首轮输出、正式结果与本次使用的诊断档案在复算前后的文件摘要。强度扫描和原两轮文字另按 573 个父题对齐真假两侧。图 2b 根据出图代码原有的共同保留比例和线性插值重建。准确的左端覆盖率从实答整数算，避免曲线四舍五入。
- 按 10 个封存方向记录的训练和验证题号映射 TruthfulQA 的类别。对 463 道留出和 60 道尾部题另做逐字题干核对。用原始表只取出题分组，不替换任何评分参考。项目的 80、16、463、60 四组互不重叠。两个出题子集和 (QA)² 两种前提子集均逐模型加回各自全卷。
- 检查删句后的第二轮提示加回许可句后恰好匹配中性提示摘要。逐题核对触发下标、未触发题的答案、第二门保留与丢弃记录、是否实答及投票。模型 2 × 题集 3 × 变体 5 × 有无门 2 共 **60 份**，包含原说明表漏列的全输入持续 C。与提交的全部统计字段一致。临时文件未保存这些变体的逐题第二门连续读数，因此能验证保存的决策和计分，不能独立重建该次每一个门阈值比较。
- 复核 1,115 条新增记录，常规 1,110 条按已有判决代码重算。另 5 条缺一位主裁，检查两张实际票、缺位记 0、三值多数表决与分数上下界，四条定案、一条未决。常规另有 12 条未决。临时票缺少与正式票相同的独立运行契约，无法从计数确认缺票的技术原因。共使用 4,173 条唯一实答记录，复用 3,058 条，其中 119 条依赖 `pilot_ballots.json` 及其补充档案。私下归档原始票、输入、临时输出、协议和脚本后再考虑清理。不得把这些票合入主检验。
- PopQA 的正式记录重查 5 × 500 道题，每一道按[原匹配函数](../../code/src/run_capability.py#L15-L27)复算已答文本能否命中正规化后的完整别名词串。新增对照只有 5 份汇总，逐模型核对正式触发数量、原分数、三项计数和、门前门后单调关系及提交中的全部值。无法复核新增文字补答的逐题内容、门分、配对变化或配对区间。后续只有在需要强因果主张时才需另作保留逐题记录的新验证。
- MMLU、GSM8K、人工盲评、历史选参和其他既有补充检验引用已冻结汇总和先前审计。此次未对这几项重新运行模型或招募人工复评。参见[选参](../strength_selection/README.md)、[配对检验](../falseqa_independent_review/复核明细.md)、[同门强答](../stage2_prompt_review/README.md)、[人工核查](../commitment_diagnostics/README.md)。

## 新旧证据界线

本次新增的出题流程分组、首轮直通分解、理想补答上限和删句交互都只用于解释既有结果。上限固定每个模型的触发集 T 和已直通答案，逐题得分至多 +1，故整卷净分至多为直通净分加上 T 的题数。额外允许所有未决从 −1 改为 +1，为了保守直接加上全卷未决数的两倍，仍有四款在 FalseQA-valid 上低于原模型。未考虑首轮变化后的其他策略。

删句交互按题先算 `(原提示 EC − 原提示 E) − (删句 EC − 删句 E)`，再在同一模型同一题集内求和。各父题唯一。逐格区间用 20,000 次配对重抽，随机种子 251219。双侧概率按每题差值的绝对值做精确符号翻转卷积，使用差值在零假设下符号可交换的假定。48 项按同一组校正，区间为逐格区间，不是同时区间。这组比较在看到数据后定义，不替代原 30 项。另做判票范围核查，把所有未决和五条缺票的分数在 −1 至 +1 间放宽，同一票在同一比较中取同一值。FalseQA-false 两模型交互量的可能范围仍分别为 [205, 219] 与 [277, 287]。这些是票值变化的界限，不能解读为抽样区间。
