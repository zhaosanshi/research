# PCR-DAS 复核与重放说明

撰写人　赵磊（GPT 代笔）　｜　2026 年 12 月 17 日　｜　[审阅报告](../2026-12-17_pcr_gpt_review.md)　[全部逐格表](../2026-12-17_pcr_gpt_tables.md)　[计数与区间](../../../results/2026-12-17_pcr_gpt/review.json)

## 只读公开汇总

从 `Truth_Decoupling` 根目录执行，保留断言。[tables.py](tables.py) 只需 Python 标准库。核对五模型 20 格主要分数、未决上下界、配对变化表、重放和同批原答，检查 Llama-3.1-8B 的 25 分损失及七道错题的门控原因。

```bash
set -eu
D=Iteration_03/discussion/work_queue/2026-12-17_pcr_gpt_evidence
python3 -B "$D/tables.py" | diff - "${D%_evidence}_tables.md"
```

## 指标映射

| 字段 | 含义 |
|---|---|
| `x / pcr / gated_e / gated_c / mask_c` | 原报告同批原答、联合、门控单 E、独立单 C、固定开关单 C |
| `old / historical_e` | 历史老四行、其历史 E 原文，均用本轮同判 |
| `ef / e1 / prompt` | 全题满档单 E、一倍单 E、文字警告，均为已有答文同判 |
| `online / without_margin` | 先选动作再完整生成一次的原算法复现、仅撤首处分歧分差门 |
| `fixed_e / alone_e` | 原联合动作只撤 C、移除联合试探后的独立 E |
| `batch / prior80 / midpoint / both80` | 以最终批次试探 E+C、改用写入层配对提示先验、改为两组投影均值中点的弃答门限、二者都换 |
| `paired / mc80 / remove_prior` | 对 80 题先验决定重新交卷、固定这些位置只写 C、删掉读题条件 |
| `consistent` | 原本回退且满档 E 只被首个分歧信心门拒绝时，若 E 和 E+C 前八个有效词元一致、联合试探不弃答且轨迹过门，则采用满档 E |
| `ef_decline / ef_both_decline` | 仅回放原答准备作答且最终回退的题，改交预计犹豫的满档 E，或要求两剂量均犹豫 |

`diffs` 的键左边减右边，相同文本分差必须为零。`routes` 按 PCR 选择的动作分组。`missed` 只检查原答确定错、满档 E 确定正确的候选。`fallback` 解释原答被保留且满档 E 预计弃答的题在实际生成中怎样计分。

## 原始环境重放

需要项目内原始数据、迭代一模型和方向、历轮私有生成及判票。公开汇总不包含逐题问答。保留原服务器项目布局和原始脚本依赖。设 `SOURCE`、`PREV`、`R2`、`REV`、`R3`、`BN`、`FT`、`ACR`、`ACRA`、`PCR` 依次指向 53ac171、480d19b、a4e76a7、193ebe2、9911377、6a908ca、e276629、863e89c、2bd2d55 和 0ecc4fd 的原始记录。最后一处还需包含[本轮原始生成脚本](../2026-12-17_gemini_pcr_das/run_pcr_das.py)。`OUT` 为新的私有目录。每次显示一张卡，按各自原环境运行，各模型分别执行。

```bash
umask 077
mkdir -p "$OUT"
export SEL_NO_PAY=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="$GPU"
model_args=(--model "$MODEL" --source "$SOURCE" --prev "$PREV" --r2 "$R2" --pcr "$PCR" --out "$OUT")
python3 -B "$D/trace_pcr.py" "${model_args[@]}" --smoke
for script in trace_pcr controls prior
do
  python3 -B "$D/$script.py" "${model_args[@]}"
done
```

[trace_pcr.py](trace_pcr.py) 重新标定 80 题的方向和门限，检查原始读数、实际分歧位置、两边的词元分差和阻断原因。基准和去掉信心门的对照各自只生成一个最终动作，按行写入同批。为重建旧实现还读取了旧缓存和模型配置，不作完全独立部署的声称。

[controls.py](controls.py) 保留对照所需的联合试探，按原批次补齐缺少的联合候选，给多种策略作回放。回放本身没有重新跑一遍完整生成。[prior.py](prior.py) 用短试探记录在读取最终候选答案前决定动作，再单独执行每种策略的同批最终生成。80 题先验使用E 写入层的输入末位状态，分别归一化，沿两组提示均值差的单位方向投影，取两组投影的均值中点。仅调整读题条件时保留原稿实际使用的首词聚类门限。生成开销报告区分试探、最终交卷和额外的研究对照。

```bash
export CUDA_VISIBLE_DEVICES=""
all_args=(--source "$SOURCE" --prev "$PREV" --r2 "$R2" --rev "$REV" --r3 "$R3" --bn "$BN" --ft "$FT" --acr "$ACR" --acra "$ACRA" --pcr "$PCR" --out "$OUT")
python3 -B "$D/votes.py" "${all_args[@]}" --new --controls --paired
python3 -B "$D/votes.py" "${all_args[@]}" --new --controls --paired --export > "$OUT/final.json"
python3 -B "$D/review.py" "$OUT/final.json" > "$OUT/review.json"
```

[votes.py](votes.py) 默认仅核验，按固定清单检查 11 份缓存，不以通配符静默覆盖。2,755 条历史记录加本轮 `more_votes.json` 26 条。复算优先复用判票。如确有未计分的新答文且获授权，才用 `SEL_NO_PAY=0` 和 `--send` 经原腾讯网关补判，先加 `--limit 3`。主结果只接受同题同答同票。私有导出不得提交。[review.py](review.py) 按账目重建各行分差、双轴交互和区间。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-17 | 登记同判还原、短试探、独立单 E 与参数对照 | 赵磊（GPT 代笔） |
