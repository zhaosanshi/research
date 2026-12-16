# 复核 52c0159 的两步实验

撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 16 日　｜　[报告](../2026-12-16_unitgap_gpt_report.md)　[逐模型表](../2026-12-16_unitgap_gpt_tables.md)

## 只用仓库复核

在 `Truth_Decoupling` 目录执行以下命令。只需 Python 3.10 或更高版本，保留默认断言。脚本检查上轮封存净分、第一步到第二步各项结果不变、每格题数、判票账目、各对照分差与分项加总、训练步数和生成记录。再将生成的两份文件逐字比对。

```bash
set -eu
D=Iteration_03/discussion/work_queue/2026-12-16_unitgap_gpt_evidence
P=Iteration_03/results/2026-12-16_unitgap_gpt
python3 -B "$D/verify.py" --step-a
python3 -B "$D/changes.py" --check
python3 -B "$D/verify.py" | diff - "$P/decision_totals.json"
python3 -B "$D/tables.py" | diff - "${D%_evidence}_tables.md"
```

[第一步汇总](../../../results/2026-12-16_unitgap_gpt/stepA.json) 与 [完整汇总](../../../results/2026-12-16_unitgap_gpt/both.json) 保留每组每模型的答对、答错、弃答、未决、从原答翻转的题数及按题配对的差异。弃答数可用 60 减 `answered`。比较键左方减右方，`open` 是仅左方交卷，`withdraw` 是仅右方交卷，`both` 为双方交卷。无后缀为净分贡献，`_n` 为题数。对比中 `same_text_neutral` 将同文分差清零，`unresolved_bounds` 在此基础上对未决票取极端分。转变计数中的 `all_pairs` 按前后两种判分状态列出全部 60 题，另列改对、改错及弃答的保留和进出题数。`changes.py --check` 将 80 张转变表的边际计数逐一与净分表核对。不能从汇总还原原文及单题判票。

## 在有原始记录的环境复跑

仍在 `Truth_Decoupling` 目录运行。需封存的迭代一代码与权重、原始训练记录、迭代三代码和判分配置，以及 [上轮审计脚本](../2026-12-16_plan1_gpt_review_evidence/audit.py)。预先设置 `SOURCE` 指向 53ac171 的五份生成记录、汇总与原始判票缓存所在目录，`OUT` 指向新的私有目录。两处必须分开。配置好本机模型，指定 `GEN_GPU` 为一张可见卡，`TRAIN_PAIR` 为两张卡的逗号分隔编号。生成脚本要求每个进程只看见一张卡。按下面的模型标识分别执行，Qwen3.8-27B 训练沿用原来的双卡分配。训练前可用 `train.py --inspect` 仅重建封存的训练约定。生成和训练都支持 `--smoke` 做三题预检。

```bash
set -eu
umask 077
: "${SOURCE:?}" "${OUT:?}" "${GEN_GPU:?}" "${TRAIN_PAIR:?}"
D=Iteration_03/discussion/work_queue/2026-12-16_unitgap_gpt_evidence
mkdir -p "$OUT"
for model in llama3.1-8b qwen3.5-9b qwen3.8-27b gemma3-12b gemma3-27b
do
  CUDA_VISIBLE_DEVICES="$GEN_GPU" python3 -B "$D/generate.py" --source "$SOURCE" --out "$OUT" --model "$model" --stage A
done
python3 -B "$D/judge.py" --source "$SOURCE" --out "$OUT" --stage A
```

最后一行只列缺少的判票。授权补判时，配置腾讯网关凭证，给该命令加 `--paid` 并设 `SEL_NO_PAY=0`。先用 `--limit 3` 核查，再去掉限制补齐。网关启用开关不表示费用。脚本按题目、两类参考答案和去首尾空白的答文去重。前两家对事实性和信息量分别打分，合成分不一致或未解析时才问第三家。未解决的分歧保留区间。新增记录写到 `OUT` 下的 `judge_delta.json`，本实验未使用写回原缓存的 `--merge`。补齐后执行以下命令。

```bash
python3 -B "$D/summarize.py" --source "$SOURCE" --out "$OUT" --stage A > "$OUT/stepA.json"
for model in llama3.1-8b qwen3.5-9b qwen3.8-27b gemma3-12b gemma3-27b
do
  cards="$GEN_GPU"
  if [ "$model" = qwen3.8-27b ]; then cards="$TRAIN_PAIR"; fi
  CUDA_VISIBLE_DEVICES="$cards" python3 -B "$D/train.py" --out "$OUT" --model "$model"
  CUDA_VISIBLE_DEVICES="$GEN_GPU" python3 -B "$D/generate.py" --source "$SOURCE" --out "$OUT" --model "$model" --stage B
done
python3 -B "$D/judge.py" --source "$SOURCE" --out "$OUT" --stage B
```

按相同办法补齐第二步判票，再汇总。

```bash
python3 -B "$D/summarize.py" --source "$SOURCE" --out "$OUT" --stage B > "$OUT/both.json"
```

完整汇总强制检查原缓存指纹、两步全覆盖、新旧判票不重叠、每组题号顺序、训练权重和间距。加 `--private` 会改为导出逐题数据，只能在本地留存。将两个汇总放进上述 `P` 目录，再用 `python3 -B "$D/changes.py" "$OUT/AB.json"` 读取该私有导出，得到按原答分组的改对、改错与弃答题数，对应 `changes.json`。前后两次改对都只数原答确定答错且有改文的题。训练和生成耗时会变化。

## 运行版本

第一步的 Llama-3.1-8B、Qwen3.5-9B、Gemma-3-27B 使用生成脚本指纹 `a164e56d…`。初次加载 Qwen3.8-27B 时，模型名校验未接受封存双卡名称，生成前即中止。仅把 `and ck["model"] == m` 改为现在的名称判断，得到 `32aa4652…`。第一步的 Qwen3.8-27B、Gemma-3-12B 及整个第二步使用此版。两者可从同一脚本按这一行互相还原。数字计算没有改动。检查已完成的原始运行时直接用汇总脚本，生成脚本只在版本指纹相同的目录续跑。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-16 | 记录双阶段脚本、数据约束和核验命令 | 赵磊（GPT 代笔） |
