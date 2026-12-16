# 复核 a4e76a7 的方法与结果

撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 16 日　｜　[报告](../2026-12-16_round2_gpt_review.md)　[逐模型表](../2026-12-16_round2_gpt_review_tables.md)　[汇总](../../../results/2026-12-16_round2_gpt_review/recheck.json)

## 从公开数据复算

在 `Truth_Decoupling` 目录下运行。保留 Python 断言，仅需标准库。第一条核对 Gemini 的汇总，第二条核对本次答对、答错、弃答、同题分差、末位、在线触发数、题单交集和两组正常题丢分位置，最后逐字比较发表的表。

```bash
set -eu
W=Iteration_03/discussion/work_queue
D="$W/2026-12-16_round2_gpt_review_evidence"
python3 -B "$W/2026-12-16_gemini_ec_gate_and_teacher_evidence/verify_round2.py"
python3 -B "$D/tables.py" | diff - "${D%_evidence}_tables.md"
```

`recheck.json` 的 `datasets` 按测试集和模型列出结果。原方法各自的净分来自 [round2_summary.json](../../../results/2026-12-16_round2_gemini/round2_summary.json)。`new_scores` 中 `original_rescored` 是原答同判，`live_*` 是在线实现的得分，`skip_below_midpoint` 是读数低于 0.5 时保留原答的开发题诊断。比较键左边减右边，`ci95` 是同一组 60 题的配对区间。`preservation` 拆开原答正确后是否在仅 E 时丢失，开 C 后有无恢复。`gate` 的 `tp`、`fp`、`fn`、`tn` 分别表示命中弃答、误开、漏开、正确保持关闭，缺项为零。判定依据是原来的弃答规则。

## 用原始运行记录验证

需要原始模型和训练数据、迭代一代码、迭代三代码及其原有依赖。从服务器上的项目根目录启动。以下变量均指向已有存档，只有 `OUT` 指向新建的私有工作目录。

- `SOURCE` 是 53ac171 的五份生成记录、原裁判缓存和原始 [run_plan1_4gpu.py](../2026-12-16_gemini_dsfc_3judge_evidence/run_plan1_4gpu.py)。
- `PREV` 指 480d19b 的模型目录、重训权重、判票增量及当时的 `code`，包含 [judge.py](../2026-12-16_unitgap_gpt_evidence/judge.py) 和 [audit.py](../2026-12-16_plan1_gpt_review_evidence/audit.py)。
- `ROUND` 指 a4e76a7 的 [run_round2.py](../2026-12-16_gemini_ec_gate_and_teacher_evidence/run_round2.py)、五份生成、五份探针、判票增量和汇总。`ORDERS` 指已封存的 R09 题单记录，只使用五份 `blind_decisions` 的题号顺序。
- 选用该模型原本的 Python 环境，每进程只显示一张显卡。`MODEL` 依次取 `llama3.1-8b`、`qwen3.5-9b`、`qwen3.8-27b`、`gemma3-12b`、`gemma3-27b`。运行环境、读数层、批内输入宽度及原始文件指纹均在汇总内。两个 Qwen 沿用 Transformers 5.19.0，其余使用 4.57.1。

```bash
umask 077
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES="$GPU" python -B "$D/live.py" --source "$SOURCE" --previous "$PREV" --round2 "$ROUND" --out "$OUT" --model "$MODEL" --smoke
CUDA_VISIBLE_DEVICES="$GPU" python -B "$D/live.py" --source "$SOURCE" --previous "$PREV" --round2 "$ROUND" --out "$OUT" --model "$MODEL"
```

`live.py` 根据封存的 80 题重新建立读数方向和阈值。分别生成两个和三个词元，记录实际前向次数，单独测量真取两个生成位置状态时的决策。按 53ac171 的原批次顺序重建干净读数。在线路径只看本题第一个生成词元的状态。若未触发，在同一次生成中保持缓存。触发时该行在第二次选择处结束，随后只取触发题重读 E+C。不会在带 E 的缓存上直接追加 C。批中首步即结束的行如有可读状态仍按阈值判断。若整批首步即结束，无可读状态时本实现回退到 E+C，该分支不曾用于本次正式复核。模型在原生大小的批次上复核，不能拿三题预检所得的浮点读数替代原始批次。

```bash
SEL_NO_PAY=1 python -B "$D/paired.py" --source "$SOURCE" --previous "$PREV" --round2 "$ROUND" --live "$OUT"
python -B "$D/recheck.py" --source "$SOURCE" --previous "$PREV" --round2 "$ROUND" --live "$OUT" --orders "$ORDERS" > "$OUT/recheck.json"
```

`paired.py` 默认只盘点判票。本次的 30 条补票另存 `OUT` 目录下的 `review_votes.json`。复算应复用这份缓存。只有需重新补判且已获授权时才用 `SEL_NO_PAY=0`、`--paid`，先用 `--limit 3` 确认。补判端锁定为本批 30 条的规模，不支持拿来批量跑正式试卷。原三份缓存保持原样。

`recheck.py` 再次从各家事实性、信息量投票到最终判定复核，按 53ac171 的题号校验三轮记录，以每条原始答文重建全部方法和分组。S2 旧文件只有顺序，本次另用真机逐题重算两个候选的读数。第二轮文件中的其他门控配置只做存档复算。默认只输出汇总，`--private` 供本地逐题审阅使用，不能公开。原始生成内容、逐题判票和权重均不在仓库。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-16 | 记录两种候选的在线复核、重新判分和公开数据复算方法 | 赵磊（GPT 代笔） |
