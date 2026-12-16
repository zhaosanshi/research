# 复核首词选择与 E 的方向

撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 17 日　｜　[报告](../2026-12-17_first_token_gpt_report.md)　[逐格表](../2026-12-17_first_token_gpt_tables.md)　[汇总](../../../results/2026-12-17_first_token_gpt/review.json)

## 在公开仓库复核

在 `Truth_Decoupling` 下执行，使用保留断言的 Python 3.10 或更高版本。只读公开汇总，检查两次提交、20 格逐项分差、上下界、路由数、候选上限和回退对照，重新生成表格。

```bash
set -eu
D=Iteration_03/discussion/work_queue/2026-12-17_first_token_gpt_evidence
J=Iteration_03/results/2026-12-17_first_token_gpt/review.json
python3 -B "$D/tables.py" | diff - "${D%_evidence}_tables.md"
```

## 数据与代码

| 汇总键 | 含义 |
|---|---|
| `x` | 193ebe2 的统一裁判原答 |
| `p1e / p1` | 9911377 的旧读数零下限，单 E / 在线 |
| `r3e / r3` | 9911377 的本层读数零下限，单 E / 在线 |
| `e / f` | 6a908ca 的满档，仅 E / 在线 |
| `u / z / n` | 6a908ca 的一倍起、零起、严格版，三者均为在线 |
| `low` | 仅低区按首次分歧支持度选原答或满档单 E 的回放 |
| `main / mixed` | 首词 A / 首词 B 的在线生成 |
| `sim / mixed_sim` | 用原始各方法完整答文还原 A / B 的短前缀决策，只用于回放 |
| `main_neutral / mixed_neutral` | 各自选原答时换回同一历史原答，排除回退时重跑引入的变化 |
| `control / mixed_control` | 各自选原答时保留本次实际原答，其他题用历史原答。只作回退差异检查 |
| `mixed_nocheck` | 在备选回放中去掉额外策略判断，原本需自检的题一律退回原答 |
| `self / no_prefix / margin` | 只用单字母判断、只用两个读题量、只用首处分歧分差的诊断回放 |
| `open_both` | 在 B 的双弃回退行使用上版在线存档答案，仅作反向对照 |
| `aligned` | 仅 Llama-3.1-8B，以实际写入方向做普通题保护后，按满档条件生成 |

`paired` 的比较键左边减右边，按题对齐。分数区间基于每组 60 道题的配对分差，复用仓库的精确离散卷积。另列的 `worst / best` 按两边未决票的极端取值计算，同文差异清零。`upper` 是看完判分后逐题选取固定候选的最好可能分差，不用于推理。`decision` 包含开关与分支计数。`used_self_check` 只统计 B 在线额外判断的题数。

## 原始环境复跑

需要原始模型、权重、开发题、封存方向和当时的代码环境。沿用源脚本对项目目录和缓存位置的要求。下列变量通过环境指定。除 `OUT` 外其余目录都为只读。原始 80 道纠偏题、80 道普通题和检查题沿用 6a908ca 的版本。

- `SOURCE` 为 53ac171 生成、读题系数和 1,729 份缓存。
- `PREV` 为 480d19b 的重训、代码和 222 份缓存，含当时的 `audit.py` 与 `judge.py`。
- `R2`、`REV` 为 a4e76a7 生成及 193ebe2 复核目录，分别含 329 和 30 份缓存。需要 `R2` 下的深层原始读数及 [run_round2.py](../2026-12-16_gemini_ec_gate_and_teacher_evidence/run_round2.py)。
- `R3`、`BN` 为 9911377、6a908ca 的生成、评测、权重和 53、191 份判票，使用[原始脚本](../2026-12-16_gemini_zerofloor_and_benign_isolation)。
- `OUT` 为新的私有工作目录。原始环境有 R09 的 TriviaQA 题号顺序，仅读题号查重。两个 Qwen 使用原 Transformers 5.19.0 环境，其他模型用 4.57.1。按以下流程分别运行五个模型，标识为 `llama3.1-8b`、`qwen3.5-9b`、`qwen3.8-27b`、`gemma3-12b`、`gemma3-27b`。

```bash
set -eu
umask 077
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 SEL_NO_PAY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
one_model=("--model" "$MODEL" "--source" "$SOURCE" "--prev" "$PREV" "--r2" "$R2" "--r3" "$R3" "--bn" "$BN" "--out" "$OUT")
python3 -B "$D/prefix.py" "${one_model[@]}" --smoke
for s in prefix orientation internal online alternative
do
  python3 -B "$D/$s.py" "${one_model[@]}"
done
if [ "$MODEL" = llama3.1-8b ] || [ "$MODEL" = qwen3.5-9b ] || [ "$MODEL" = gemma3-12b ]; then
  python3 -B "$D/sign_replay.py" --model "$MODEL" --bn "$BN" --out "$OUT"
fi
if [ "$MODEL" = llama3.1-8b ]; then
  python3 -B "$D/aligned.py" --model "$MODEL" --bn "$BN" --out "$OUT/aligned"
  python3 -B "$D/aligned_eval.py" "${one_model[@]}"
fi
```

[规则](rules.py)由 [online.py](online.py) 和 [alternative.py](alternative.py) 调用。在线分支都按原始批宽先读原答和一条 E 候选，各最多两个词元，之后在同一批内按行决定写入量，重新处理输入并只完整生成一次。没有把完整答文、判票或题库名送给选择函数。原始干净读数复用旧文件，在新题上仍需另做底座读题。本轮不提供端到端提速数字。

[prefix.py](prefix.py) 单独为多个对照采集前缀，不是部署时全都运行。[internal.py](internal.py) 独立采集两个选项顺序下的首位置分数作对照。A 完全不需要它。B 仅在特定双弃题调用同模型的 `choose`，在两次顺序相反的短提示中分别读一个位置的两个分数。按同一问题先后试跑不同实验，是为了比较独立方案。

[sign_replay.py](sign_replay.py) 保持原优化流程，在最后确定正向前额外记录训练向量。[aligned.py](aligned.py) 检查源文件指纹，在独立目录生成仅替换普通题保护向量的训练副本，保留原始模型、方向文件和训练配置。[aligned_eval.py](aligned_eval.py) 只测同一满档。符号回归检查只在复训权重与发布权重逐元素相同的 Llama-3.1-8B 上做。

## 判票与私有聚合

```bash
common=("--source" "$SOURCE" "--prev" "$PREV" "--rev" "$REV" "--r2" "$R2" "--r3" "$R3" "--bn" "$BN" "--out" "$OUT")
python3 -B "$D/online_scores.py" "${common[@]}"
python3 -B "$D/archive.py" "${common[@]}" --prefix --orientation > "$OUT/dev.json"
python3 -B "$D/controls.py" --bn "$BN" --out "$OUT" > "$OUT/more.json"
python3 -B "$D/online_scores.py" "${common[@]}" --private > "$OUT/online.json"
python3 -B "$D/analysis.py" "$OUT" > "$OUT/review.json"
```

首行盘点命令不会发送请求。本次新增票在 `new_votes.json`，复核时直接复用。只有重新补票且已获授权时才对 `online_scores.py` 设置 `SEL_NO_PAY=0` 并传 `--paid`，先加 `--limit 3` 预检，再补齐。私有输出包含原始答文与题号，不能公开。公开版只含统计、规则、训练度量与内容指纹。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-17 | 记录原始结果复核、三次符号复训、两种在线选择及判票复算 | 赵磊（GPT 代笔） |
